"""Decide what one review run covers, and in which batches, before any fact is read.

``plan_review`` is the run's first task. It reads the conflicts already stored, takes
the candidate entities from the evidence table, orders them so that entities a claim
links follow each other, and packs them into batches by how much evidence names them.
The reviewer then reads, reviews and writes one batch at a time (``review_batches``),
so a run holds the facts of the batches in flight, not of the whole graph.
"""

from collections import deque
from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID

from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.modules.graph.utils.fact_conflicts import CONFLICT_ABOUT
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.provenance.edge_evidence.lookup import (
    get_entity_evidence,
    get_evidence_endpoints,
)
from cognee.shared.logging_utils import get_logger

from .models import ConflictsToFinalize, ReviewScope
from .read_facts import (
    StoredConflicts,
    _get_dataset_id,
    read_batch_facts,
    read_dataset_node_ids,
    read_nodes_in_pages,
    read_stored_conflicts,
)

logger = get_logger("review_conflicts")


@dataclass
class ReviewBatch:
    """The entities one review reads, reviews and writes together."""

    index: int
    entity_ids: list[str]
    # Drop a merged subject's conflicts where all of its moved facts are read together.
    conflict_ids_to_drop: list[str] = field(default_factory=list)
    # Earlier batches sharing a stored conflict or a live fact with this one.
    waits_for: set[int] = field(default_factory=set)


@dataclass
class ReviewPlan:
    """One run's batches, in the order they are reviewed, and what every batch reads against."""

    dataset_id: str
    since: datetime | None
    dataset_node_ids: set[str] | None
    # Read once. A finished batch's changes are kept here for the batches after it.
    stored_conflicts: StoredConflicts
    batches: list[ReviewBatch]
    batch_of: dict[str, int]  # entity id -> the index of its batch
    cleanup_only: set[str] = field(default_factory=set)

    async def read_batch(self, batch: ReviewBatch) -> ReviewScope:
        """Read the batch's facts as the graph holds them now."""
        scope = await read_batch_facts(
            batch.entity_ids,
            dataset_id=self.dataset_id,
            dataset_node_ids=self.dataset_node_ids,
            since=self.since,
            stored_conflicts=self.stored_conflicts,
            conflict_ids_to_drop=batch.conflict_ids_to_drop,
        )
        # A scoped run may need these facts solely to remove obsolete marks. Do not
        # send another subject to the LLM just because its facts needed cleanup.
        for entity_id in scope.entities.keys() & self.cleanup_only:
            del scope.entities[entity_id]
        return scope

    def keep_conflict_changes(self, scope: ReviewScope, finalized: ConflictsToFinalize) -> None:
        """Show later batches the conflicts a finished batch wrote or dropped.

        Only the conflicts this batch changed are copied. Its scope may also hold another
        batch's conflict, read before that batch rewrote it.
        """
        changed = {str(accepted.conflict.id) for accepted in finalized.accepted_conflicts}
        changed.update(finalized.dropped_conflict_ids)
        for conflict_id in changed:
            if conflict_id in scope.conflicts:
                self.stored_conflicts.by_id[conflict_id] = scope.conflicts[conflict_id]
            else:
                self.stored_conflicts.by_id.pop(conflict_id, None)


def _order_linked_together(entity_ids: Collection[str], linked: dict[str, set[str]]) -> list[str]:
    """The ids ordered so that entities a claim links follow each other.

    Breadth-first from each id in turn, ids and neighbours sorted, so the order is the
    same on every run. Linked entities then mostly share a batch: fewer facts are read by
    two batches, and fewer batches have to wait for each other.
    """
    ordered: list[str] = []
    seen: set[str] = set()
    for start in sorted(entity_ids):
        if start in seen:
            continue
        seen.add(start)
        queue = deque([start])
        while queue:
            current = queue.popleft()
            ordered.append(current)
            for other in sorted(linked.get(current, ())):
                if other in entity_ids and other not in seen:
                    seen.add(other)
                    queue.append(other)
    return ordered


def _pack_batches(
    ordered: list[str], rows: dict[str, int], evidence_rows_per_batch: int
) -> list[list[str]]:
    """Cut the ordered ids into batches of at most ``evidence_rows_per_batch`` evidence rows.

    The size sets how many facts a run holds at once, and drops none: an entity named
    by more rows is a batch alone, because a conflict is judged with all of its
    subject's facts in view. An entity without evidence counts as one row, so a batch
    never holds more entities than rows.
    """
    batches: list[list[str]] = []
    batch: list[str] = []
    used = 0
    for entity_id in ordered:
        size = max(rows.get(entity_id, 0), 1)
        if batch and used + size > evidence_rows_per_batch:
            batches.append(batch)
            batch, used = [], 0
        batch.append(entity_id)
        used += size
    if batch:
        batches.append(batch)
    return batches


async def _moved_entities(
    graph_engine,
    dataset_id: str,
    rows: dict[str, int],
    evidence_rows_per_batch: int,
    merged_subjects: dict[str, str],
) -> dict[str, str]:
    """Recover current endpoints when consolidation removed an evidence endpoint.

    A merge keeps the original edge id and citations. Look up the other end of
    those edges (including the citing chunk for statements) only for missing ids.
    Ordinary runs need only paged existence checks, with no neighborhoods here.
    """
    # A stored conflict can already identify the survivor. Only other missing
    # endpoints need a search through the neighborhoods of their values.
    missing = set(rows)
    missing.difference_update(merged_subjects)
    async for node in read_nodes_in_pages(graph_engine, list(missing)):
        missing.discard(node["id"])

    moved = dict(merged_subjects)
    for group in _pack_batches(sorted(missing), rows, evidence_rows_per_batch):
        endpoints = await get_evidence_endpoints(UUID(dataset_id), group)
        anchors = {
            merged_subjects.get(node, node) for pair in endpoints.values() for node in pair
        } - missing
        for page in _pack_batches(sorted(anchors), rows, evidence_rows_per_batch):
            _, edges = await graph_engine.get_neighborhood(page, depth=1)
            for source, target, _, properties in edges:
                original = endpoints.get(str(properties.get("edge_object_id")))
                if original is None:
                    continue
                for old, current in zip(original, (source, target)):
                    if old in missing:
                        moved[old] = str(current)
    return moved


async def _merged_subjects(
    graph_engine, stored: StoredConflicts, evidence_rows_per_batch: int
) -> dict[str, str]:
    """Follow repointed subject links even if both ends of a claim were merged.

    The conflict's about_id stays unchanged. Its conflict_about link moves with
    its facts, including facts that no evidence row points to anymore.
    """
    merged = {}
    for page in _pack_batches(stored.ids_to_drop, {}, evidence_rows_per_batch):
        _, links = await graph_engine.get_neighborhood(page, depth=1, edge_types=[CONFLICT_ABOUT])
        requested = set(page)
        for source, target, relationship, _ in links:
            if relationship != CONFLICT_ABOUT or str(source) not in requested:
                continue
            old = str(stored.by_id[str(source)]["about_id"])
            if old != str(target):
                merged[old] = str(target)
    return merged


def _order_conflict_repairs(
    batches: list[ReviewBatch],
    batch_of: dict[str, int],
    stored: StoredConflicts,
    moved: dict[str, str],
) -> None:
    """Keep the owner and each value of an existing conflict in plan order.

    A value's prompt mentions the conflict even after its linking fact disappears.
    The earlier batch must finish before the later one reads, whichever owns the
    conflict. A drop belongs to the surviving subject, or to batch zero when
    no facts survived. The writer clears the marks before deleting the node.
    """
    dropping = set(stored.ids_to_drop)
    for conflict_id, conflict in stored.by_id.items():
        subject = str(conflict["about_id"])
        if conflict_id in dropping:
            owner = batch_of.get(moved.get(subject, subject), 0)
            batches[owner].conflict_ids_to_drop.append(conflict_id)
            continue
        owner = batch_of.get(subject)
        if owner is None:
            continue
        for value_id in conflict["values"]:
            value = batch_of.get(str(value_id))
            if value is not None and value != owner:
                batches[max(owner, value)].waits_for.add(min(owner, value))


async def plan_review(
    data,
    entity_ids=None,
    since=None,
    *,
    evidence_rows_per_batch: int,
    ctx: PipelineContext | None = None,
) -> ReviewPlan:
    """Choose the entities this run reviews and cut them into batches.

    ``entity_ids=None`` reviews every entity that can be a subject: one that evidence
    names, since a value group or a statement pair needs cited facts, or one that owns a
    stored conflict. The ids are candidates, as a claim's target may be a Timestamp; the
    read of each batch keeps the reviewable entities. The subjects of conflicts to repair
    are always added.
    """
    dataset_id = _get_dataset_id(ctx)
    graph_engine = await get_graph_engine()
    dataset_node_ids = await read_dataset_node_ids(graph_engine, dataset_id)
    stored_conflicts = await read_stored_conflicts(graph_engine, dataset_id, dataset_node_ids)
    repair_subject_ids = stored_conflicts.collect_subject_ids_to_review()
    dropped_subjects = {
        str(stored_conflicts.by_id[cid]["about_id"]) for cid in stored_conflicts.ids_to_drop
    }
    merged = await _merged_subjects(graph_engine, stored_conflicts, evidence_rows_per_batch)
    # A run that names its entities reads evidence for the subjects it repairs too, so
    # they are sized and ordered like the rest: a large one is a batch alone.
    evidence_ids = None
    if entity_ids is not None:
        evidence_ids = {
            *map(str, entity_ids),
            *repair_subject_ids,
            *dropped_subjects,
            *merged.values(),
        }
    evidence = await get_entity_evidence(UUID(dataset_id), evidence_ids)

    moved = await _moved_entities(
        graph_engine, dataset_id, evidence.rows, evidence_rows_per_batch, merged
    )
    if entity_ids is None:
        selected = set(evidence.rows)
        selected.update(str(conflict["about_id"]) for conflict in stored_conflicts.by_id.values())
    else:
        selected = {str(entity_id) for entity_id in entity_ids}
    rows = evidence.rows
    if moved:
        selected = {moved.get(node, node) for node in selected}
        rows = dict(rows)
        for old, current in moved.items():
            rows[current] = rows.get(current, 0) + rows.pop(old, 0)
    selected |= repair_subject_ids
    cleanup_only = {moved[old] for old in dropped_subjects if old in moved} - selected
    selected |= cleanup_only
    if dataset_node_ids is not None:
        selected &= dataset_node_ids

    groups = _pack_batches(
        _order_linked_together(selected, evidence.linked), rows, evidence_rows_per_batch
    )
    if stored_conflicts.ids_to_drop and not groups:
        # Nothing to review, but the conflicts of deleted subjects still have to go.
        groups = [[]]
    batches = [ReviewBatch(index, group) for index, group in enumerate(groups)]
    batch_of = {entity_id: batch.index for batch in batches for entity_id in batch.entity_ids}
    if batches:
        _order_conflict_repairs(batches, batch_of, stored_conflicts, moved)
    logger.info(
        "Conflict review planned %d entities in %d batches for dataset %s",
        len(selected),
        len(batches),
        dataset_id,
    )
    return ReviewPlan(
        dataset_id=dataset_id,
        since=since,
        dataset_node_ids=dataset_node_ids,
        stored_conflicts=stored_conflicts,
        batches=batches,
        batch_of=batch_of,
        cleanup_only=cleanup_only,
    )
