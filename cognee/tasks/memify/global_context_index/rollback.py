"""Take back what an index build wrote when its run does not finish.

``build_document_index`` writes a changed summary over the stored one. A
summary's id derives from the dataset and the document, so the node keeps its
id and gets the new text, and its stored vector is deleted before the new text
is embedded. A build that stops in between leaves nodes whose text is new and
whose vector is gone: the readers of the index cannot find them, and a later
build takes them for unchanged, because it compares text.

A run that fails with its process alive is rolled back by ``IndexBuildRollback``.
The build records what it is about to overwrite (``record``) before its first
such write, and its pipeline run gets ``undo`` as its rollback handler, the way
a cognify run gets ``cognify_rollback_handler``. A summary the build replaced
gets its stored text and vector back, and a summary it added is removed. The
vector is the stored one, written back as it was, so the rollback makes no
embedding call: a failed embedding call is the likeliest reason the build
stopped.

A run whose process was killed left no record, and the stored vectors of the
summaries it was replacing are gone with it. Startup recovery rolls it back
with ``undo_abandoned_index_build``: the summaries left without a vector are
removed, and the next build writes them anew. ``undo`` ends with the same step,
so a failed build also clears what an earlier killed one left.

Not undone: the index nodes a build deleted because the dataset no longer has
their document. No build wants them back.
"""

from __future__ import annotations

import inspect
from typing import Any

from cognee.infrastructure.databases.unified import get_unified_engine
from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError
from cognee.modules.pipelines.models import PipelineContext
from cognee.shared.logging_utils import get_logger
from cognee.tasks.storage.add_data_points import SEARCH_INDEXED_IDS
from cognee.tasks.summarization.models import GlobalContextSummary

from .constants import GLOBAL_CONTEXT_SUMMARY_COLLECTION
from .persist import delete_context_index_nodes, persist_context_summaries

logger = get_logger("global_context_index")


class IndexBuildRollback:
    """What one index build overwrites and adds, and how to take it back.

    One per build: the build task fills it (``record``) and empties it when the
    build is complete (``complete``); the pipeline run calls ``undo`` when it
    fails.
    """

    def __init__(self) -> None:
        # The summaries the build replaces, each with the text the index stored.
        self.replaced: list[GlobalContextSummary] = []
        # Their rows in the index's vector collection, by id, vector included.
        self.stored_rows: dict[str, dict] = {}
        # The ids of the summaries the build adds.
        self.added_ids: list[str] = []
        # The build's pipeline context: the rollback writes with the same source ref.
        self.ctx: PipelineContext | None = None

    async def record(
        self,
        vector_engine: Any,
        existing_texts: dict[str, str],
        changed: list[GlobalContextSummary],
        ctx: PipelineContext | None,
    ) -> None:
        """Record what the build is about to write over; call it before that first write.

        ``existing_texts`` is the index as stored (node id -> text) and
        ``changed`` the summaries the build will write.
        """
        self.ctx = ctx
        self.added_ids = [
            str(summary.id) for summary in changed if str(summary.id) not in existing_texts
        ]
        self.replaced = [
            summary.model_copy(update={"text": existing_texts[str(summary.id)]})
            for summary in changed
            if str(summary.id) in existing_texts
        ]
        self.stored_rows = await _stored_vector_rows(
            vector_engine, [str(summary.id) for summary in self.replaced]
        )

    def complete(self) -> None:
        """The build wrote everything: nothing is left to take back."""
        self.replaced = []
        self.stored_rows = {}
        self.added_ids = []

    async def undo(self, *, dataset: Any, **_run: Any) -> None:
        """Take back what the build wrote. The rollback handler of the build's run.

        A summary the build added is removed. A replaced summary whose stored
        vector row is held gets its text and that row back. Whatever is then
        still without a vector is removed (``remove_summaries_without_vector``):
        a replaced summary with no row to put back, and what an earlier build
        left when its process was killed.
        """
        restored = [summary for summary in self.replaced if str(summary.id) in self.stored_rows]
        if self.added_ids or restored:
            unified_engine = await get_unified_engine()
            await delete_context_index_nodes(unified_engine, self.added_ids)
        if restored:
            # The node before its vector: a rollback that stops between the two
            # leaves the stored text, which the next build compares as changed.
            ctx = self.ctx or PipelineContext()
            # The stored vectors go back below, so these nodes are not embedded.
            ctx.extras.setdefault(SEARCH_INDEXED_IDS, set()).update(
                str(summary.id) for summary in restored
            )
            await persist_context_summaries(restored, ctx)
            await unified_engine.vector.upsert_raw_vectors(
                GLOBAL_CONTEXT_SUMMARY_COLLECTION,
                [
                    {
                        "id": summary.id,
                        "vector": self.stored_rows[str(summary.id)]["vector"],
                        "payload": {
                            key: value
                            for key, value in self.stored_rows[str(summary.id)].items()
                            if key != "vector"
                        },
                    }
                    for summary in restored
                ],
            )
        unembedded = await remove_summaries_without_vector(dataset.id)
        if self.added_ids or restored or unembedded:
            logger.warning(
                "A global context index build of dataset %s failed and was rolled back: "
                "%d summary(ies) put back as stored, %d added one(s) removed, %d without a "
                "vector removed.",
                dataset.id,
                len(restored),
                len(self.added_ids),
                len(unembedded),
            )
        self.complete()


async def undo_abandoned_index_build(*, dataset: Any, **_run: Any) -> None:
    """Take back what an index build left when its process was killed.

    The rollback handler startup recovery runs for a run nothing closed. No
    record of the build survives its process, so the summaries it left are
    told by their state: a node without a vector. They are removed; the next
    build finds them missing and writes them, embedded.
    """
    unembedded = await remove_summaries_without_vector(dataset.id)
    if unembedded:
        logger.warning(
            "An unfinished global context index build of dataset %s left %d summary(ies) "
            "without a vector; they were removed.",
            dataset.id,
            len(unembedded),
        )


async def remove_summaries_without_vector(dataset_id: Any) -> list[str]:
    """Remove the dataset's index nodes that have no row in the index's vector collection.

    Such a node is what a build leaves when it stops between the node write and
    the embedding. Returns the ids removed. Nothing is removed on a store that
    writes a node and its vector in one call: there the state cannot arise.
    Runs in the dataset's database context.
    """
    unified_engine = await get_unified_engine()
    if unified_engine.is_hybrid:
        return []
    nodes, _edges = await unified_engine.graph.get_filtered_graph_data(
        attribute_filters=[{"type": ["GlobalContextSummary"]}]
    )
    # A shared graph holds every dataset's index; this one's nodes name it.
    ids = [
        str(node_id)
        for node_id, properties in nodes
        if str(properties.get("dataset_id")) == str(dataset_id)
    ]
    if not ids:
        return []
    try:
        rows = await unified_engine.vector.retrieve(GLOBAL_CONTEXT_SUMMARY_COLLECTION, ids)
    except CollectionNotFoundError:
        rows = []
    embedded = {str(row.id) for row in rows}
    unembedded = [node_id for node_id in ids if node_id not in embedded]
    await delete_context_index_nodes(unified_engine, unembedded)
    return unembedded


async def _stored_vector_rows(vector_engine: Any, ids: list[str]) -> dict[str, dict]:
    """The index's vector rows of ``ids``, by id, each with its vector under ``"vector"``.

    Empty for a store that cannot hand back a stored vector: ``retrieve`` takes
    ``include_vector`` only on the adapters that can.
    """
    # The engine handle forwards a call through a wrapper that hides the
    # adapter's signature; the adapter itself is behind ``__wrapped__``.
    adapter = getattr(vector_engine, "__wrapped__", vector_engine)
    if not ids or "include_vector" not in inspect.signature(adapter.retrieve).parameters:
        return {}
    try:
        rows = await vector_engine.retrieve(
            GLOBAL_CONTEXT_SUMMARY_COLLECTION, ids, include_vector=True
        )
    except CollectionNotFoundError:
        return {}
    return {str(row.id): row.payload for row in rows}
