"""Dataset-scoped reads from the append-only edge evidence sidecar."""

from collections import defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import and_, exists, func, or_, select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.models import Data
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.shared.logging_utils import get_logger

from .models import ProvenanceEdgeEvidence

logger = get_logger("provenance.lookup")
_EDGE_SOURCE_BATCH_SIZE = 500


@dataclass(frozen=True, slots=True)
class EdgeEvidenceRecord:
    edge_id: UUID
    data_id: UUID
    chunk_id: UUID
    chunk_index: int | None
    document_name: str | None
    external_metadata: dict | None = None
    observed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class EdgeSupportRecord:
    edge_id: UUID
    chunk_id: UUID
    evidence_kind: str
    confidence: float | None


def _only_active(statement, dataset_id: UUID, edge_ids: list[UUID]):
    """Restrict an evidence query to the dataset's rows for ``edge_ids`` that
    count: written without a run, or by a run with a completed record."""
    return statement.outerjoin(
        PipelineRun,
        and_(
            PipelineRun.pipeline_run_id == ProvenanceEdgeEvidence.pipeline_run_id,
            PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
        ),
    ).where(
        ProvenanceEdgeEvidence.dataset_id == dataset_id,
        ProvenanceEdgeEvidence.edge_id.in_(edge_ids),
        or_(ProvenanceEdgeEvidence.pipeline_run_id.is_(None), PipelineRun.id.is_not(None)),
    )


def _active_support(dataset_id: UUID, edge_ids: list[UUID]):
    # A row counts once its run completes and is observed then, the clock
    # get_touched_entity_ids selects by; a row without a run is observed when written.
    return (
        _only_active(
            select(
                ProvenanceEdgeEvidence.edge_id,
                ProvenanceEdgeEvidence.data_id,
                ProvenanceEdgeEvidence.chunk_id,
                ProvenanceEdgeEvidence.chunk_index,
                func.min(ProvenanceEdgeEvidence.created_at).label("first_seen_at"),
                func.max(
                    func.coalesce(PipelineRun.created_at, ProvenanceEdgeEvidence.created_at)
                ).label("observed_at"),
            ),
            dataset_id,
            edge_ids,
        )
        .group_by(
            ProvenanceEdgeEvidence.edge_id,
            ProvenanceEdgeEvidence.data_id,
            ProvenanceEdgeEvidence.chunk_id,
            ProvenanceEdgeEvidence.chunk_index,
        )
        .subquery()
    )


async def get_edge_evidence_records(
    edge_ids: Iterable[UUID],
    dataset_id: UUID,
    *,
    per_edge_limit: int = 5,
    total_limit: int = 50,
) -> list[EdgeEvidenceRecord]:
    """Return active source chunks for graph edges in one indexed query.

    Append-only observations are considered active when they have no run id or
    their pipeline run has a completed terminal record. Failed/rolled-back runs
    therefore need no delete-side mutation; the rollback detaches the rows of
    the documents such a run completed, which it keeps
    (``keep_completed_items_evidence``).
    """
    unique_edge_ids = list(dict.fromkeys(edge_ids))
    if not unique_edge_ids or per_edge_limit <= 0 or total_limit <= 0:
        return []

    distinct_support = _active_support(dataset_id, unique_edge_ids)
    ranked_support = select(
        distinct_support,
        func.row_number()
        .over(
            partition_by=distinct_support.c.edge_id,
            order_by=distinct_support.c.first_seen_at,
        )
        .label("support_rank"),
    ).subquery()
    statement = (
        select(
            ranked_support.c.edge_id,
            ranked_support.c.data_id,
            ranked_support.c.chunk_id,
            ranked_support.c.chunk_index,
            Data.name,
        )
        .join(
            Data,
            and_(
                Data.id == ranked_support.c.data_id,
                Data.dataset_id == dataset_id,
            ),
        )
        .where(ranked_support.c.support_rank <= per_edge_limit)
        .order_by(ranked_support.c.edge_id, ranked_support.c.support_rank)
        .limit(total_limit)
    )

    try:
        engine = get_relational_engine()
        async with engine.get_async_session() as session:
            rows = (await session.execute(statement)).all()
    except Exception as error:
        # References are optional and existing databases may briefly serve
        # traffic before their migration completes. Never fail the answer.
        logger.debug("Unable to resolve graph edge evidence: %s", error, exc_info=True)
        return []

    counts: dict[UUID, int] = {}
    seen: set[tuple[UUID, UUID, UUID]] = set()
    records: list[EdgeEvidenceRecord] = []
    for edge_id, data_id, chunk_id, chunk_index, document_name in rows:
        key = (edge_id, data_id, chunk_id)
        if key in seen or counts.get(edge_id, 0) >= per_edge_limit:
            continue
        seen.add(key)
        counts[edge_id] = counts.get(edge_id, 0) + 1
        records.append(
            EdgeEvidenceRecord(
                edge_id=edge_id,
                data_id=data_id,
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                document_name=document_name,
            )
        )
        if len(records) >= total_limit:
            break
    return records


async def get_edge_sources(dataset_id: UUID, edge_ids: Iterable[UUID]) -> list[EdgeEvidenceRecord]:
    """Read every active support with its document date and latest observation.

    Review requires complete evidence, so unlike optional answer citations this
    read has no result limit and propagates storage errors. Batch edge IDs to
    stay below relational drivers' bind-parameter limits.
    """
    # Sorting before batching preserves the query's global edge/chunk ordering.
    edge_ids = sorted(set(edge_ids))
    if not edge_ids:
        return []
    records: dict[tuple[UUID, UUID, UUID], EdgeEvidenceRecord] = {}
    async with get_relational_engine().get_async_session() as session:
        for start in range(0, len(edge_ids), _EDGE_SOURCE_BATCH_SIZE):
            support = _active_support(dataset_id, edge_ids[start : start + _EDGE_SOURCE_BATCH_SIZE])
            statement = (
                select(
                    support.c.edge_id,
                    support.c.data_id,
                    support.c.chunk_id,
                    support.c.chunk_index,
                    Data.name,
                    Data.external_metadata,
                    support.c.observed_at,
                )
                .join(Data, and_(Data.id == support.c.data_id, Data.dataset_id == dataset_id))
                .order_by(support.c.edge_id, support.c.chunk_id)
            )
            for row in (await session.execute(statement)).all():
                record = EdgeEvidenceRecord(*row)
                key = (record.edge_id, record.data_id, record.chunk_id)
                previous = records.get(key)
                if previous is None or record.observed_at > previous.observed_at:
                    records[key] = record
    return list(records.values())


async def get_edge_support(dataset_id: UUID, edge_ids: Iterable[UUID]) -> list[EdgeSupportRecord]:
    """Every active support of the edges: its chunk, how the edge came from it
    (``extracted`` or ``structural``) and the highest confidence recorded.

    Complete like :func:`get_edge_sources` (an export states all of it), so no
    result limit and storage errors propagate.
    """
    edge_ids = sorted(set(edge_ids))
    records: list[EdgeSupportRecord] = []
    async with get_relational_engine().get_async_session() as session:
        for start in range(0, len(edge_ids), _EDGE_SOURCE_BATCH_SIZE):
            batch = edge_ids[start : start + _EDGE_SOURCE_BATCH_SIZE]
            statement = (
                _only_active(
                    select(
                        ProvenanceEdgeEvidence.edge_id,
                        ProvenanceEdgeEvidence.chunk_id,
                        ProvenanceEdgeEvidence.evidence_kind,
                        func.max(ProvenanceEdgeEvidence.confidence),
                    ),
                    dataset_id,
                    batch,
                )
                .group_by(
                    ProvenanceEdgeEvidence.edge_id,
                    ProvenanceEdgeEvidence.chunk_id,
                    ProvenanceEdgeEvidence.evidence_kind,
                )
                .order_by(ProvenanceEdgeEvidence.edge_id, ProvenanceEdgeEvidence.chunk_id)
            )
            rows = (await session.execute(statement)).all()
            records.extend(EdgeSupportRecord(*row) for row in rows)
    return records


def _names_an_entity():
    """Rows whose target can be an Entity: an extracted claim, or a chunk containing it."""
    evidence = ProvenanceEdgeEvidence
    return or_(
        evidence.evidence_kind == "extracted",
        and_(evidence.evidence_kind == "structural", evidence.relationship_name == "contains"),
    )


async def get_touched_entity_ids(dataset_id: UUID, since: datetime) -> set[str]:
    """Return candidate Entity endpoints observed by a completed write since the stamp."""
    evidence = ProvenanceEdgeEvidence
    completed_since = exists(
        select(PipelineRun.id).where(
            PipelineRun.pipeline_run_id == evidence.pipeline_run_id,
            PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
            PipelineRun.created_at > since,
        )
    )
    statement = select(
        evidence.source_node_id,
        evidence.destination_node_id,
        evidence.evidence_kind,
    ).where(
        evidence.dataset_id == dataset_id,
        _names_an_entity(),
        or_(
            completed_since,
            and_(evidence.pipeline_run_id.is_(None), evidence.created_at > since),
        ),
    )
    async with get_relational_engine().get_async_session() as session:
        rows = (await session.execute(statement)).all()
    touched = set()
    for source, target, kind in rows:
        touched.add(str(target))
        if kind == "extracted":
            touched.add(str(source))
    return touched


async def get_evidence_endpoints(
    dataset_id: UUID, entity_ids: Collection[str]
) -> dict[str, tuple[str, str]]:
    """Original ends of cited edges touching these entities, keyed by stable edge id.

    Consolidation can change either end in the graph. A chunk's contains edge
    also identifies its original entity when no other claim connects it.
    """
    evidence = ProvenanceEdgeEvidence
    source, target = evidence.source_node_id, evidence.destination_node_id
    ids = [UUID(node_id) for node_id in entity_ids]
    endpoints = {}
    async with get_relational_engine().get_async_session() as session:
        for start in range(0, len(ids), _EDGE_SOURCE_BATCH_SIZE):
            batch = ids[start : start + _EDGE_SOURCE_BATCH_SIZE]
            for column in (source, target):
                statement = (
                    select(evidence.edge_id, source, target)
                    .where(evidence.dataset_id == dataset_id, _names_an_entity(), column.in_(batch))
                    .distinct()
                )
                for edge_id, first, second in (await session.execute(statement)).all():
                    endpoints[str(edge_id)] = (str(first), str(second))
    return endpoints


@dataclass(frozen=True, slots=True)
class EntityEvidence:
    """What the evidence table says of candidate Entity endpoints, read without a graph node."""

    rows: dict[str, int]  # node id -> the evidence rows that name it
    linked: dict[str, set[str]]  # node id -> the nodes an extracted claim links it to


async def get_entity_evidence(
    dataset_id: UUID, entity_ids: Collection[str] | None = None
) -> EntityEvidence:
    """How much evidence names each candidate Entity endpoint, and which claims link two of them.

    ``entity_ids=None`` answers for every endpoint in the dataset, otherwise for those
    ids and the claims between two of them. As in ``get_touched_entity_ids`` an endpoint
    is a candidate: the target of a claim may be a Timestamp. Rows count whatever became
    of their run, because a caller sizes and orders its work by this and reads the facts
    themselves from the graph.
    """
    evidence = ProvenanceEdgeEvidence
    in_dataset = evidence.dataset_id == dataset_id
    extracted = evidence.evidence_kind == "extracted"
    source, target = evidence.source_node_id, evidence.destination_node_id
    wanted = None if entity_ids is None else sorted({UUID(str(node_id)) for node_id in entity_ids})
    # None stands for "no id filter"; ids are batched below relational drivers' bind limits.
    id_batches = (
        [None]
        if wanted is None
        else [
            wanted[start : start + _EDGE_SOURCE_BATCH_SIZE]
            for start in range(0, len(wanted), _EDGE_SOURCE_BATCH_SIZE)
        ]
    )
    rows: dict[str, int] = defaultdict(int)
    linked: dict[str, set[str]] = defaultdict(set)
    known = None if wanted is None else set(wanted)
    async with get_relational_engine().get_async_session() as session:
        for id_batch in id_batches:
            for column, kinds in ((target, _names_an_entity()), (source, extracted)):
                counted = select(column, func.count()).where(in_dataset, kinds).group_by(column)
                if id_batch is not None:
                    counted = counted.where(column.in_(id_batch))
                for node_id, count in (await session.execute(counted)).all():
                    rows[str(node_id)] += count
            # With ids, a claim is found from either end; without, one read has them all.
            for column in (source, target) if id_batch is not None else (None,):
                linking = select(source, target).where(in_dataset, extracted).distinct()
                if column is not None:
                    linking = linking.where(column.in_(id_batch))
                # A full review can have many more claims than subjects. Stream
                # each page straight into the neighbor sets, which also deduplicate
                # pairs found from both ends of a scoped read.
                pairs = await session.stream(
                    linking.execution_options(yield_per=_EDGE_SOURCE_BATCH_SIZE)
                )
                async for page in pairs.partitions():
                    for claim_source, claim_target in page:
                        if claim_source == claim_target:
                            continue
                        if known is not None and (
                            claim_source not in known or claim_target not in known
                        ):
                            continue
                        left, right = str(claim_source), str(claim_target)
                        linked[left].add(right)
                        linked[right].add(left)
    return EntityEvidence(dict(rows), dict(linked))
