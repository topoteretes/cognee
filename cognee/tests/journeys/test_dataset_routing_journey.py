"""Journey: dataset routing on real local stores.

Two datasets, each remembered from its own slice of the golden corpus. The
automatic improve after each remember builds the global context index and
mirrors it into the routing collection of the default vector store, and an
unscoped recall is then searched in the datasets whose documents match the
query: one of them for a query that quotes one dataset, both for a query that
quotes a document of each.

Mock mode embeds a hashed bag of words, so a query that quotes a document is
closest to that document's bucket; that is enough to prove the mechanics
(rows written, scored by derived id, the search narrowed to the matches).
"""

from __future__ import annotations

import pytest

import cognee
from cognee.modules.data.methods import get_data_ids_by_dataset, get_dataset_data
from cognee.modules.search.dataset_routing import (
    DATASET_ROUTE_COLLECTION,
    dataset_route_ids,
    get_dataset_route_engine,
    get_dataset_routing_config,
    route_datasets,
)
from cognee.tests.journeys import _support

DATASET_A = "journey_routing_a"
DATASET_B = "journey_routing_b"


@pytest.mark.journey
@pytest.mark.asyncio
async def test_unscoped_recall_is_routed_to_the_dataset_holding_the_answer(
    clean_env, default_user, corpus
):
    first, second = corpus[:3], corpus[3:6]

    result_a = await cognee.remember([d.text for d in first], dataset_name=DATASET_A)
    result_b = await cognee.remember([d.text for d in second], dataset_name=DATASET_B)
    assert result_a.status == "completed" and result_b.status == "completed"
    await cognee.wait_for_background_tasks()
    dataset_a, dataset_b = (
        _support.as_uuid(result_a.dataset_id),
        _support.as_uuid(result_b.dataset_id),
    )

    # The improve after each remember mirrored every dataset's index into the
    # routing collection: its root plus one bucket per document, by derived id.
    engine = await get_dataset_route_engine()
    documents = await get_data_ids_by_dataset([dataset_a, dataset_b])
    for dataset_id, slice_ in ((dataset_a, first), (dataset_b, second)):
        assert len(documents[dataset_id]) == len(slice_)
        row_ids = dataset_route_ids(dataset_id, documents[dataset_id])
        rows = {
            str(row.id): row.payload
            for row in await engine.retrieve(DATASET_ROUTE_COLLECTION, row_ids)
        }
        assert set(rows) == set(row_ids), f"routing rows missing for {dataset_id}: {rows.keys()}"
        # Each row is the dataset's own index row, copied as stored: the root
        # names no single document, a bucket carries the document it summarizes.
        assert rows[row_ids[0]]["document_id"] is None
        assert [rows[row_id]["document_id"] for row_id in row_ids[1:]] == [
            str(document_id) for document_id in documents[dataset_id]
        ]

    # A query quoting one of B's documents routes to B alone: A is beyond the
    # distance cutoff, so the default top_k of 3 does not bring it in.
    target = second[1]
    config = get_dataset_routing_config()
    decision = await route_datasets(
        target.text,
        [dataset_a, dataset_b],
        config.top_k,
        config.distance_cutoff,
        config.tie_margin,
    )
    assert decision.routed == (dataset_b,)
    assert decision.unindexed == ()
    assert decision.scores[dataset_b] < decision.scores[dataset_a]

    # And an unscoped recall is searched only there.
    results = await cognee.recall(target.text)
    assert results, "recall returned nothing"
    assert {entry.dataset_id for entry in results} == {str(dataset_b)}

    # A query quoting a document of each dataset is within the cutoff of both:
    # the default routes up to three datasets, so the recall is searched in both,
    # and its results come back best match first.
    both = f"{first[0].text}\n\n{second[0].text}"
    decision = await route_datasets(
        both,
        [dataset_a, dataset_b],
        config.top_k,
        config.distance_cutoff,
        config.tie_margin,
    )
    assert decision.routed == (dataset_b, dataset_a)
    results = await cognee.recall(both)
    assert list(dict.fromkeys(entry.dataset_id for entry in results)) == [
        str(dataset_b),
        str(dataset_a),
    ]
    # The same query capped at one routed dataset for this call is searched only
    # in the best match, B.
    results = await cognee.recall(both, max_routed_datasets=1)
    assert results, "recall returned nothing"
    assert {entry.dataset_id for entry in results} == {str(dataset_b)}

    async def stored(dataset_id, document_ids):
        rows = await engine.retrieve(
            DATASET_ROUTE_COLLECTION, dataset_route_ids(dataset_id, document_ids)
        )
        return {str(row.id) for row in rows}

    # Forgetting one of B's documents removes its bucket row at once (its id can
    # no longer be derived once the Data row is gone); the other buckets stay.
    # B's root row, whose text named the document, is written again from the
    # documents that remain, so a broad question keeps routing to B before any
    # improve runs, and the forgotten document's name is nowhere in it.
    names = {row.id: row.name for row in await get_dataset_data(dataset_b)}
    gone, *kept = documents[dataset_b]
    await cognee.forget(data_id=gone, dataset_id=dataset_b)
    root_id, *kept_buckets = dataset_route_ids(dataset_b, kept)
    assert await stored(dataset_b, documents[dataset_b]) == {root_id, *kept_buckets}
    [root_row] = await engine.retrieve(DATASET_ROUTE_COLLECTION, [root_id])
    assert root_row.payload["document_id"] is None
    assert names[gone] not in root_row.payload["text"]
    assert all(names[document_id] in root_row.payload["text"] for document_id in kept)
    # The row mirrors the root the dataset's own index now holds.
    assert root_row.payload["text"].lower() in await _support.vector_texts(
        dataset_b, default_user, "GlobalContextSummary_text"
    )
    decision = await route_datasets(
        root_row.payload["text"],
        [dataset_a, dataset_b],
        config.top_k,
        config.distance_cutoff,
        config.tie_margin,
    )
    # B is the best match. A's root is built from the same summary wording, so
    # it is within the cutoff too and routed after B.
    assert decision.routed == (dataset_b, dataset_a)

    # Dropping A's memory alone (its files stay) removes every row of A.
    await cognee.forget(dataset_id=dataset_a, memory_only=True)
    assert await stored(dataset_a, documents[dataset_a]) == set()

    # Deleting B removes the rest.
    await cognee.forget(dataset_id=dataset_b)
    assert await stored(dataset_b, documents[dataset_b]) == set()

    # And a prune drops the collection itself, so a later embedding model
    # change starts from a table of the new width.
    await cognee.prune.prune_system(metadata=False)
    assert await engine.has_collection(DATASET_ROUTE_COLLECTION) is False
