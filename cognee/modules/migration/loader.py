"""Translate COGX records into Cognee ingestion inputs.

Two targets, selected by the source's import mode:

- **data items** (``re-derive``): textual records become :class:`DataItem`s
  with deterministic ``data_id``s, fed through the normal ``add + cognify``
  path so Cognee's own extraction builds the graph.
- **graph batches** (``preserve``/``hybrid``): entity and fact records become
  native :class:`Entity` DataPoints plus custom edge tuples, stored directly
  via the ``add_data_points`` task with zero LLM calls. Temporal validity from
  the source (``valid_at``/``invalid_at``) is preserved as edge properties.
"""

import dataclasses
import json
from collections.abc import AsyncIterable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.infrastructure.databases.provenance import data_item_id
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.migration.cogx import (
    COGXDocument,
    COGXEntity,
    COGXEpisode,
    COGXFact,
    COGXRawNode,
    COGXRecord,
    external_data_id,
    omp_header_of,
)
from cognee.modules.migration.omp import OMPMemory
from cognee.modules.migration.snapshot import rehydrate_node
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.data_item import DataItem

logger = get_logger("migration.loader")

FACTS_PER_DIGEST = 200
# Target node count per graph batch: keeps each add_data_points call (gather,
# dedup, deep copies, relational transaction) bounded on bulk imports.
BATCH_NODE_TARGET = 2000


@dataclass
class TranslationResult:
    data_items: list[DataItem] = field(default_factory=list)
    graph_batches: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    # Facts dropped because a subject/object UUID reference could not be
    # resolved to any exported node (never fabricated as UUID-named entities).
    skipped_facts: int = 0
    # False in preserve mode: data items are stored raw, without cognify.
    cognify_data_items: bool = True


def record_data_id(record: COGXRecord) -> UUID:
    """Deterministic data id so re-importing the same record is idempotent."""
    return external_data_id(record.external_system, record.external_id)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _record_external_metadata(record: COGXRecord) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "external_system": record.external_system,
        "external_id": record.external_id,
    }
    scope = record.scope.model_dump(exclude_none=True)
    if scope:
        metadata["scope"] = scope
    if record.created_at:
        metadata["external_created_at"] = _iso(record.created_at)
    if record.updated_at:
        metadata["external_updated_at"] = _iso(record.updated_at)
    if record.metadata:
        metadata.update(record.metadata)
    header = omp_header_of(record)
    if header:
        # OMP header (COGX 0.2): the export of the chunks cognified from this
        # item reads it back, so origin, evidence and confidence travel again.
        metadata["omp_header"] = header
    return metadata


def render_episode(episode: COGXEpisode) -> str:
    """Render an episode as a timestamped transcript."""
    lines = []
    if episode.title:
        lines.append(f"# {episode.title}")
    turns = sorted(
        episode.turns,
        key=lambda turn: turn.occurred_at.timestamp() if turn.occurred_at else float("-inf"),
    )
    for turn in turns:
        timestamp = f" [{_iso(turn.occurred_at)}]" if turn.occurred_at else ""
        lines.append(f"{turn.role}{timestamp}: {turn.content}")
    return "\n".join(lines)


def _render_fact_line(fact: COGXFact) -> str:
    line = fact.fact_text or f"{fact.subject_ref} {fact.predicate} {fact.object_ref}"
    qualifiers = []
    if fact.valid_at:
        qualifiers.append(f"valid from {_iso(fact.valid_at)}")
    if fact.invalid_at:
        qualifiers.append(f"invalid since {_iso(fact.invalid_at)}")
    if qualifiers:
        line = f"{line} ({', '.join(qualifiers)})"
    return line


def _data_item_for(record: COGXRecord, content: str, label: str | None = None) -> DataItem:
    # Imported content is text the provider stored, never a path or URL for
    # this server to resolve (see DataItem.literal_text).
    return DataItem(
        data=content,
        literal_text=True,
        label=label,
        external_metadata=_record_external_metadata(record),
        data_id=record_data_id(record),
    )


def _looks_like_uuid(value: str) -> bool:
    try:
        UUID(str(value))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _record_text(record: COGXRecord) -> tuple[str, str | None] | None:
    """The stored text and the label of a content-bearing record; None for graph records."""
    if record.kind == "document":
        return record.content, record.title
    if record.kind == "episode":
        return render_episode(record), record.title
    if record.kind == "memory":
        content = record.content
        if record.categories:
            content = f"{content}\nCategories: {', '.join(record.categories)}"
        return content, None
    if record.kind == "memory_block":
        return f"{record.label}:\n{record.value}", record.label
    return None


def data_item_from_record(record: COGXRecord) -> DataItem | None:
    """Translate a content-bearing record into a DataItem; None for graph records."""
    text = _record_text(record)
    if text is None:
        return None
    return _data_item_for(record, *text)


# COGX 0.2 header field -> OMP memory field, where one exists.
_OMP_FIELDS = {
    "content_type": "media_type",
    "tags": "tags",
    "created_at": "created_at",
    "updated_at": "updated_at",
    "valid_from": "valid_from",
    "valid_to": "valid_until",
    "version": "version",
}
# COGX 0.2 header fields OMP has no field for: carried as ``cognee.<name>``.
_COGNEE_FIELDS = (
    "content_hash",
    "subject",
    "semantic_kind",
    "confidence",
    "ai_involvement",
    "invalidated_by",
)
# COGX 0.2 contributor role -> OMP provenance contribution.
_CONTRIBUTIONS = {"initiator": "instructed", "author": "authored", "approver": "approved"}
EXTERNAL_ID_FIELD = "cognee.external_id"
EXTERNAL_METADATA_FIELD = "cognee.external_metadata"


def memory_from_record(record: COGXRecord) -> OMPMemory | None:
    """Translate a content-bearing COGX record into an OMP memory; None for graph records.

    The memory belongs to origin ``source:<external_system>`` and is named by
    the record's deterministic data id, with the source's own id under
    ``cognee.external_id``. It has no ``rev`` and no checksum: the receiver
    mints the first and the 0.2 checksum covers another layout. Contributors
    of a known kind become provenance; the others stay under
    ``cognee.contributors``.
    """
    text = _record_text(record)
    if text is None:
        return None
    body, title = text
    header = record.model_dump(mode="json", exclude_none=True)
    memory: dict[str, Any] = {
        "identifier": str(record_data_id(record)),
        "origin": f"source:{record.external_system}",
        "body": body,
        EXTERNAL_ID_FIELD: record.external_id,
        EXTERNAL_METADATA_FIELD: _record_external_metadata(record),
    }
    if title:
        memory["title"] = title

    def stated(key: str) -> bool:
        return header.get(key) not in (None, [], {})

    for key, omp_field in _OMP_FIELDS.items():
        if stated(key):
            memory[omp_field] = header[key]
    for key in _COGNEE_FIELDS:
        if stated(key):
            memory[f"cognee.{key}"] = header[key]

    provenance, contributors = [], []
    for contributor in header.get("contributors", []):
        contribution = _CONTRIBUTIONS.get(contributor["role"])
        if contribution is None or contributor["kind"] == "unknown":
            contributors.append(contributor)
            continue
        entry = {
            "id": contributor["actor"],
            "kind": contributor["kind"],
            "contribution": contribution,
        }
        if "at" in contributor:
            entry["at"] = contributor["at"]
        provenance.append(entry)
    if provenance:
        memory["provenance"] = provenance
    if contributors:
        memory["cognee.contributors"] = contributors
    return OMPMemory.model_validate(memory)


def digest_documents(entities: list[COGXEntity], facts: list[COGXFact]) -> list[COGXDocument]:
    """A source's entities and facts as text documents, for a re-derive import.

    Cognify re-extracts the graph from them, so the source's derived knowledge
    is not lost: one document of entity descriptions, and one per
    ``FACTS_PER_DIGEST`` facts.
    """
    documents = []
    described = [entity for entity in entities if entity.description]
    if described:
        documents.append(
            COGXDocument(
                external_system=described[0].external_system,
                external_id="entities-digest",
                title="Imported entity descriptions",
                content="\n".join(f"{entity.name}: {entity.description}" for entity in described),
            )
        )
    for start in range(0, len(facts), FACTS_PER_DIGEST):
        chunk = facts[start : start + FACTS_PER_DIGEST]
        documents.append(
            COGXDocument(
                external_system=chunk[0].external_system,
                external_id=f"facts-digest-{start // FACTS_PER_DIGEST}",
                title="Imported facts",
                content="\n".join(_render_fact_line(fact) for fact in chunk),
            )
        )
    return documents


async def digest_memories(records: AsyncIterable[COGXRecord]) -> list[OMPMemory]:
    """The memories a re-derive import lands in place of the source's graph records."""
    entities, facts = [], []
    async for record in records:
        if record.kind == "entity":
            entities.append(record)
        elif record.kind == "fact":
            facts.append(record)
    return [memory_from_record(document) for document in digest_documents(entities, facts)]


def data_item_from_memory(memory: OMPMemory, data_id: UUID) -> DataItem:
    """The DataItem that lands a received memory's body in the Data row ``data_id``.

    ``title`` becomes the label, ``tags`` the item's node set, ``weight`` its
    importance weight and ``cognee.external_metadata`` the external metadata.
    Every other field stays in the revision's envelope.
    """
    external_metadata = (memory.model_extra or {}).get(EXTERNAL_METADATA_FIELD)
    return DataItem(
        data=memory.body,
        # The body is text another store wrote, never a path or URL to resolve.
        literal_text=True,
        label=memory.title,
        external_metadata=external_metadata if isinstance(external_metadata, dict) else None,
        node_set=memory.tags,
        data_id=data_id,
        importance_weight=memory.weight,
    )


def _fact_edge_properties(fact: COGXFact) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "relationship_name": fact.predicate,
        "source_system": fact.external_system,
        "source_external_id": fact.external_id,
    }
    if fact.fact_text:
        properties["edge_text"] = fact.fact_text
    if fact.valid_at:
        properties["valid_at"] = _iso(fact.valid_at)
    if fact.invalid_at:
        properties["invalid_at"] = _iso(fact.invalid_at)
    header = omp_header_of(fact)
    if header:
        properties["omp_header"] = json.dumps(header)
    if fact.confidence is not None and fact.confidence.score is not None:
        # Retrieval reads the numeric score from the edge itself.
        properties["confidence"] = fact.confidence.score
    return properties


def _register_entity(
    record: COGXEntity,
    *,
    entity_types: dict[str, EntityType],
    by_node_id: dict[UUID, Any],
    by_external_id: dict[str, Any],
    first_external_id: dict[UUID, str],
    preserve_source_ids: bool = False,
) -> Any:
    """Register an entity record.

    ``preserve_source_ids`` (cognee-origin archives): the record's external_id
    IS the source node's UUID — keep it, so the imported graph is an exact
    copy (same-named-but-distinct source entities stay distinct, and edge keys
    survive verbatim). Source UUIDs are themselves deterministic
    ``Entity.id_for(<llm identity>)`` values, so re-cognifying the same
    content on the target still converges on the same nodes.

    Otherwise (cross-provider archives): derive class-namespaced ids exactly
    as cognee's own extraction does (``Entity.id_for`` via identity_fields),
    merging same-named records into one node.
    """

    def _entity_type_for(name: str) -> EntityType:
        key = name.lower()
        if key not in entity_types:
            entity_types[key] = EntityType(id=EntityType.id_for(name), name=name, description=name)
        return entity_types[key]

    if preserve_source_ids and _looks_like_uuid(record.external_id):
        node_id = UUID(record.external_id)
    else:
        node_id = Entity.id_for(record.name)
    description = record.description or record.name
    if record.aliases:
        description = f"{description} Also known as: {', '.join(record.aliases)}."
    existing = by_node_id.get(node_id)
    if existing is not None:
        # Same-named source records merge into one node: combine their
        # descriptions/aliases instead of keeping only the first.
        if description and description not in (getattr(existing, "description", "") or ""):
            merged = getattr(existing, "description", None)
            existing.description = f"{merged}\n{description}" if merged else description
        if getattr(existing, "is_a", None) is None and record.entity_type:
            existing.is_a = _entity_type_for(record.entity_type)
        logger.info(
            "Merged same-named entity %r: external_ids %r and %r",
            record.name,
            first_external_id.get(node_id),
            record.external_id,
        )
        by_external_id[record.external_id] = existing
        return existing
    header = omp_header_of(record)
    entity = Entity(
        id=node_id,
        name=record.name,
        description=description,
        is_a=_entity_type_for(record.entity_type) if record.entity_type else None,
        omp_header=json.dumps(header) if header else None,
    )
    by_node_id[node_id] = entity
    first_external_id[node_id] = record.external_id
    by_external_id[record.external_id] = entity
    return entity


def _build_graph_batches(
    entities: list[COGXEntity],
    facts: list[COGXFact],
    raw_nodes: list[COGXRawNode],
    preserve_source_ids: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Map entity/fact/raw-node records onto bounded graph batches.

    Entity ids come from ``Entity.id_for(name)`` — the class-namespaced scheme
    cognify uses — so preserved facts merge into the existing graph vocabulary
    instead of forming a disconnected parallel graph. Raw nodes are rehydrated
    back into DataPoint instances (keeping their original ids) so facts
    referencing them stay resolvable. Facts whose subject/object UUID reference
    cannot be resolved are skipped — never fabricated as UUID-named entities.

    Nodes are split into batches of ~``BATCH_NODE_TARGET``; each fact lands in
    a batch containing one of its endpoints, with the other endpoint included
    as a (deterministic-id, hence idempotent) duplicate where batches split.

    Returns the batches plus the count of skipped facts.
    """
    if not entities and not facts and not raw_nodes:
        return [], 0

    entity_types: dict[str, EntityType] = {}
    by_external_id: dict[str, Any] = {}
    by_node_id: dict[UUID, Any] = {}
    first_external_id: dict[UUID, str] = {}

    for record in raw_nodes:
        properties = record.properties or {}
        node = rehydrate_node(properties)
        node = by_node_id.setdefault(node.id, node)
        external_id = properties.get("id")
        if external_id:
            by_external_id[str(external_id)] = node

    for record in entities:
        _register_entity(
            record,
            entity_types=entity_types,
            by_node_id=by_node_id,
            by_external_id=by_external_id,
            first_external_id=first_external_id,
            preserve_source_ids=preserve_source_ids,
        )

    batches: list[dict[str, Any]] = []
    batch_index_of: dict[UUID, int] = {}
    ordered_nodes = list(entity_types.values()) + list(by_node_id.values())
    for start in range(0, len(ordered_nodes), BATCH_NODE_TARGET):
        chunk = ordered_nodes[start : start + BATCH_NODE_TARGET]
        batches.append({"nodes": list(chunk), "edges": []})
        for node in chunk:
            batch_index_of[node.id] = len(batches) - 1

    def _resolve_ref(ref: str) -> Any | None:
        node = by_external_id.get(ref)
        if node is not None:
            return node
        node = by_node_id.get(Entity.id_for(ref))
        if node is not None:
            return node
        if _looks_like_uuid(ref):
            # A UUID pointing at a node the archive does not contain: skip the
            # fact rather than fabricate an Entity literally named by a UUID.
            return None
        # Plain-name reference (cross-provider archives): treat it as an
        # entity name and create the entity.
        entity = Entity(id=Entity.id_for(ref), name=ref, description=ref)
        by_node_id[entity.id] = entity
        return entity

    duplicated_in_batch: dict[int, set[UUID]] = {}
    skipped_facts = 0
    # Same resolved-key dedup as the streaming path (first fact wins): distinct
    # refs can resolve to one edge key, and re-MERGEing duplicates crashes
    # Ladybug's rel-update row lookup during fresh bulk imports.
    seen_edge_keys: set[tuple[UUID, UUID, str]] = set()
    deduped_edges = 0

    for fact in facts:
        subject = _resolve_ref(fact.subject_ref)
        target = _resolve_ref(fact.object_ref)
        if subject is None or target is None:
            skipped_facts += 1
            unresolved = [
                ref
                for ref, node in ((fact.subject_ref, subject), (fact.object_ref, target))
                if node is None
            ]
            logger.warning(
                "Skipping fact %r (%s): unresolved UUID reference(s) %s",
                fact.external_id,
                fact.predicate,
                ", ".join(unresolved),
            )
            continue

        edge_key = (subject.id, target.id, fact.predicate)
        if edge_key in seen_edge_keys:
            deduped_edges += 1
            continue
        seen_edge_keys.add(edge_key)

        index = batch_index_of.get(subject.id)
        if index is None:
            index = batch_index_of.get(target.id)
        if index is None:
            if not batches:
                batches.append({"nodes": [], "edges": []})
            index = len(batches) - 1
        for node in (subject, target):
            if node.id not in batch_index_of:
                # Newly created name-stub entity: place it with this fact.
                batches[index]["nodes"].append(node)
                batch_index_of[node.id] = index
            elif batch_index_of[node.id] != index:
                # Endpoint lives in another batch: include a duplicate so the
                # edge's batch is self-contained (deterministic ids merge).
                duplicated = duplicated_in_batch.setdefault(index, set())
                if node.id not in duplicated:
                    batches[index]["nodes"].append(node)
                    duplicated.add(node.id)

        batches[index]["edges"].append(
            (subject.id, target.id, fact.predicate, _fact_edge_properties(fact))
        )

    if deduped_edges:
        logger.info("Deduplicated %d facts that resolved to already-seen edge keys.", deduped_edges)
    batches = [batch for batch in batches if batch["nodes"] or batch["edges"]]
    return batches, skipped_facts


class _RecordTranslator:
    """Incremental record translator shared by the sync and async entry points."""

    def __init__(self, mode: str, preserve_source_ids: bool = False):
        self.mode = mode
        self.preserve_source_ids = preserve_source_ids
        self.result = TranslationResult(cognify_data_items=mode != "preserve")
        self.entities: list[COGXEntity] = []
        self.facts: list[COGXFact] = []
        self.raw_nodes: list[COGXRawNode] = []

    def add(self, record: COGXRecord) -> None:
        result = self.result
        result.counts[record.kind] = result.counts.get(record.kind, 0) + 1

        data_item = data_item_from_record(record)
        if data_item is not None:
            result.data_items.append(data_item)
        elif record.kind == "entity":
            self.entities.append(record)
        elif record.kind == "fact":
            self.facts.append(record)
        elif record.kind == "raw_node":
            # Graph-fidelity payload: only meaningful for preserve/hybrid.
            self.raw_nodes.append(record)

    def finish(self) -> TranslationResult:
        result, entities, facts = self.result, self.entities, self.facts
        if self.mode == "re-derive":
            # Render the source's derived knowledge as digest documents so it
            # is not lost, and let cognify re-extract it. Raw nodes carry no
            # standalone text and are intentionally dropped in this mode.
            result.data_items.extend(
                data_item_from_record(document) for document in digest_documents(entities, facts)
            )
        else:
            batches, skipped_facts = _build_graph_batches(
                entities, facts, self.raw_nodes, preserve_source_ids=self.preserve_source_ids
            )
            result.graph_batches.extend(batches)
            result.skipped_facts = skipped_facts
        return result


def translate_records(
    records: Iterable[COGXRecord], mode: str, preserve_source_ids: bool = False
) -> TranslationResult:
    """Translate COGX records according to the import fidelity mode."""
    translator = _RecordTranslator(mode, preserve_source_ids=preserve_source_ids)
    for record in records:
        translator.add(record)
    return translator.finish()


async def translate_record_stream(
    records: AsyncIterable[COGXRecord], mode: str, preserve_source_ids: bool = False
) -> TranslationResult:
    """Translate an async record stream without first materializing it as a list."""
    translator = _RecordTranslator(mode, preserve_source_ids=preserve_source_ids)
    async for record in records:
        translator.add(record)
    return translator.finish()


def wrap_graph_batch(batch: dict[str, Any], source_system: str, index: int) -> DataItem:
    """Wrap a graph batch in a DataItem with a deterministic data_id.

    The pipeline runtime treats DataItems with a stable ``data_id`` as
    first-class data items: no file storage, idempotent re-run bookkeeping.
    """
    fingerprint = "|".join(
        sorted(str(node.id) for node in batch["nodes"])
        + sorted(f"{s}-{r}-{t}" for s, t, r, _ in batch["edges"])
    )
    return DataItem(
        data=batch,
        label=f"migration-graph-batch-{index}",
        external_metadata={"external_system": source_system, "kind": "graph_batch"},
        data_id=uuid5(NAMESPACE_OID, f"cogx-graph:{source_system}:{fingerprint}"),
    )


def _provenance_ctx(ctx):
    """Adapt the pipeline context for add_data_points.

    add_data_points stamps ledger provenance from ``ctx.data_item.id``, which
    exists on Data ORM records but not on raw ingestion DataItems. Substitute
    the DataItem's deterministic ``data_id`` so provenance still lands.

    Only ``data_item`` is replaced; every other PipelineContext field is
    carried over via ``dataclasses.replace`` so consumers that read ctx
    attributes (e.g. ``add_data_points`` reads ``ctx.pipeline_run_id``) never
    see a field-stripped context — a hand-copied field list here silently
    drops any parameter later added to PipelineContext.
    """
    if ctx is None:
        return None
    data_item = getattr(ctx, "data_item", None)
    if data_item is None or hasattr(data_item, "id"):
        return ctx
    data_id = getattr(data_item, "data_id", None)
    return dataclasses.replace(ctx, data_item=SimpleNamespace(id=data_id) if data_id else None)


class GraphAttribution:
    """Which landed memories own the graph elements an import brings.

    A graph record names the memories it was derived from
    (``cognee.derived_from``). Its element is stored as owned by the Data rows
    those memories landed in, so forgetting a memory removes what only it
    produced.

    Args:
        landed: The Data row of every landed head, by
            ``(origin, identifier, rev)``.
        default_origin: The origin of a reference that names none.
    """

    def __init__(self, landed: dict[tuple[str, str, str], UUID], default_origin: str):
        self._by_revision = landed
        self._by_memory: dict[tuple[str, str], list[UUID]] = {}
        for (origin, identifier, _rev), data_id in landed.items():
            self._by_memory.setdefault((origin, identifier), []).append(data_id)
        self._default_origin = default_origin

    def owners(self, record: COGXRecord) -> list[UUID] | None:
        """The Data rows owning the record's element.

        Empty when the record names no memory: the element stays with the
        import itself. ``None`` when it names memories and none of them is a
        landed head (rejected, stale or forgotten): the element is not imported.
        """
        if not record.derived_from:
            return []
        owners: list[UUID] = []
        for reference in record.derived_from:
            origin = reference.origin or self._default_origin
            if reference.rev is None:
                data_ids = self._by_memory.get((origin, reference.identifier), [])
            else:
                data_id = self._by_revision.get((origin, reference.identifier, reference.rev))
                data_ids = [] if data_id is None else [data_id]
            owners.extend(data_id for data_id in data_ids if data_id not in owners)
        return owners or None


# Edge batches can run larger than node batches: edges are small tuples and
# add_data_points' per-node work (model traversal, embedding) does not apply.
EDGE_BATCH_TARGET = 2 * BATCH_NODE_TARGET


async def stream_graph_from_source(
    source,
    stats: dict[str, int],
    ctx=None,
    graph_only: bool = False,
    attribution: GraphAttribution | None = None,
) -> dict[str, int]:
    """Two-pass streaming graph import for replayable preserve-mode sources.

    Pass 1 streams the records once: raw nodes are rehydrated and flushed to
    storage in bounded batches (only an id registry is kept), while entity
    records buffer until the pass ends so same-name merging stays complete,
    then flush in bounded batches too. Pass 2 streams the records again,
    resolving each fact against the slim id registry and flushing edge
    batches. Endpoint nodes are guaranteed to exist in the graph store by the
    time edges arrive, so edges reference node ids without re-shipping nodes.

    Peak memory is the entity set plus one in-flight batch — instead of every
    rehydrated node and fact in the archive. ``stats`` (graph_nodes,
    graph_edges, skipped_facts) is mutated in place so the caller can report
    progress even when this task runs inside a background pipeline.

    With ``attribution`` every element is stored as owned by the landed
    memories its record names. A record whose memories did not land is not
    imported (``stats["graph_skipped"]``); a record naming none stays owned by
    the import's own data item (``stats["graph_unattributed"]``), as every
    element does without ``attribution``. Entities created for a fact's
    plain-name reference always stay with the import. A fact dropped as a
    duplicate of an already written edge adds no owner to it.
    """
    from cognee.tasks.storage.add_data_points import add_data_points

    ctx = _provenance_ctx(ctx)

    # Cognee-origin archives keep the source node UUIDs verbatim (exact graph
    # copy); other systems get class-namespaced ids (see _register_entity).
    preserve_source_ids = source.keeps_node_ids

    entity_types: dict[str, EntityType] = {}
    by_external_id: dict[str, Any] = {}
    by_node_id: dict[UUID, Any] = {}
    first_external_id: dict[UUID, str] = {}
    known_node_ids: set[UUID] = set()
    external_to_node_id: dict[str, UUID] = {}

    # The import's own data item owns what names no memory. It is listed as an
    # owner so an element two records produce keeps both.
    import_item_id = data_item_id(getattr(ctx, "data_item", None))

    def owners_of(record: COGXRecord) -> list[UUID] | None:
        """The data items owning the record's element; None when it is not imported."""
        owners = attribution.owners(record)
        if owners is None:
            stats["graph_skipped"] += 1
        elif not owners:
            stats["graph_unattributed"] += 1
            if import_item_id is not None:
                owners = [import_item_id]
        return owners

    async def flush(
        nodes: list[Any], edges: list[tuple] | None = None, owner_map: dict | None = None
    ) -> None:
        if not nodes and not edges:
            return
        await add_data_points(
            list(nodes),
            custom_edges=list(edges) if edges else None,
            ctx=ctx,
            graph_only=graph_only,
            owner_map=owner_map,
        )
        stats["graph_nodes"] += len(nodes)
        stats["graph_edges"] += len(edges or [])
        logger.info("Streamed graph batch: %d nodes, %d edges", len(nodes), len(edges or []))

    # Pass 1: raw nodes stream straight to storage; entities buffer for merging.
    batch: list[Any] = []
    # Owners of the in-flight batch, and of the buffered entities by node id.
    batch_owners: dict | None = None if attribution is None else {}
    entity_owners: dict[UUID, list[UUID]] = {}
    async for record in source.records():
        if record.kind not in ("raw_node", "entity"):
            continue
        owners = owners_of(record) if attribution is not None else []
        if owners is None:
            continue
        if record.kind == "raw_node":
            properties = record.properties or {}
            node = rehydrate_node(properties)
            if node.id in known_node_ids:
                continue
            known_node_ids.add(node.id)
            external_id = properties.get("id")
            if external_id:
                external_to_node_id[str(external_id)] = node.id
            batch.append(node)
            if attribution is not None:
                batch_owners[str(node.id)] = owners
            if len(batch) >= BATCH_NODE_TARGET:
                await flush(batch, owner_map=batch_owners)
                batch = []
                batch_owners = None if attribution is None else {}
        else:
            entity = _register_entity(
                record,
                entity_types=entity_types,
                by_node_id=by_node_id,
                by_external_id=by_external_id,
                first_external_id=first_external_id,
                preserve_source_ids=preserve_source_ids,
            )
            # Same-named records merge into one node, owned by all their memories.
            merged = entity_owners.setdefault(entity.id, [])
            merged.extend(owner for owner in owners if owner not in merged)
    await flush(batch, owner_map=batch_owners)

    # An entity's type node and its ``is_a`` edge exist because the entity
    # does: the type is owned by every memory owning one of its entities.
    node_owners: dict[UUID, list[UUID]] = dict(entity_owners)
    if attribution is not None:
        for entity in by_node_id.values():
            if entity.is_a is not None:
                type_owners = node_owners.setdefault(entity.is_a.id, [])
                type_owners.extend(
                    owner for owner in entity_owners[entity.id] if owner not in type_owners
                )

    ordered_nodes = list(entity_types.values()) + list(by_node_id.values())
    for start in range(0, len(ordered_nodes), BATCH_NODE_TARGET):
        chunk = ordered_nodes[start : start + BATCH_NODE_TARGET]
        chunk_owners = None
        if attribution is not None:
            chunk_owners = {str(node.id): node_owners[node.id] for node in chunk}
            for node in chunk:
                if getattr(node, "is_a", None) is not None:
                    chunk_owners[(str(node.id), str(node.is_a.id), "is_a")] = node_owners[node.id]
                    # The write reaches the type through is_a, also in a chunk
                    # the type is not in: name its owners here too.
                    chunk_owners[str(node.is_a.id)] = node_owners[node.is_a.id]
        await flush(chunk, owner_map=chunk_owners)
    known_node_ids.update(node.id for node in ordered_nodes)
    for external_id, node in by_external_id.items():
        external_to_node_id[external_id] = node.id
    # Release the node objects; only the slim id registry survives into pass 2.
    entity_types, by_node_id, by_external_id, ordered_nodes = {}, {}, {}, []
    entity_owners, node_owners = {}, {}

    # Pass 2: facts resolve against the slim registry and flush as edge batches.
    stub_batch: list[Any] = []
    edge_batch: list[tuple] = []
    stubbed: set[UUID] = set()
    # Distinct fact refs can RESOLVE to the same (source, target, relationship)
    # edge key (entities merge by name), so dedupe at the resolved level —
    # first fact wins. Re-MERGEing a duplicate is not only wasteful: the
    # resulting ON MATCH SET rel update crashes Ladybug's committed-in-memory
    # row lookup (csr_node_group.cpp KU_UNREACHABLE) during fresh bulk imports.
    seen_edge_keys: set[tuple[UUID, UUID, str]] = set()
    edge_owners: dict | None = None if attribution is None else {}

    def resolve(ref: str) -> tuple[UUID | None, Any | None]:
        """Resolve a fact ref to a node id; returns (id, new_stub_entity_or_None)."""
        node_id = external_to_node_id.get(ref)
        if node_id is not None:
            return node_id, None
        candidate = Entity.id_for(ref)
        if candidate in known_node_ids or candidate in stubbed:
            return candidate, None
        if _looks_like_uuid(ref):
            return None, None
        # Plain-name reference (cross-provider archives): create the entity.
        return candidate, Entity(id=candidate, name=ref, description=ref)

    async for record in source.records():
        if record.kind != "fact":
            continue
        owners = owners_of(record) if attribution is not None else []
        if owners is None:
            continue
        subject_id, subject_stub = resolve(record.subject_ref)
        object_id, object_stub = resolve(record.object_ref)
        if subject_id is None or object_id is None:
            stats["skipped_facts"] += 1
            unresolved = [
                ref
                for ref, node_id in (
                    (record.subject_ref, subject_id),
                    (record.object_ref, object_id),
                )
                if node_id is None
            ]
            logger.warning(
                "Skipping fact %r (%s): unresolved UUID reference(s) %s",
                record.external_id,
                record.predicate,
                ", ".join(unresolved),
            )
            continue
        edge_key = (subject_id, object_id, record.predicate)
        if edge_key in seen_edge_keys:
            stats["deduped_edges"] += 1
            continue
        seen_edge_keys.add(edge_key)
        for stub in (subject_stub, object_stub):
            if stub is not None and stub.id not in stubbed:
                stub_batch.append(stub)
                stubbed.add(stub.id)
        edge_batch.append((subject_id, object_id, record.predicate, _fact_edge_properties(record)))
        if attribution is not None:
            edge_owners[(str(subject_id), str(object_id), record.predicate)] = owners
        if len(edge_batch) >= EDGE_BATCH_TARGET or len(stub_batch) >= BATCH_NODE_TARGET:
            await flush(stub_batch, edge_batch, edge_owners)
            stub_batch, edge_batch = [], []
            edge_owners = None if attribution is None else {}
    await flush(stub_batch, edge_batch, edge_owners)

    return stats


async def store_imported_graph(batches, ctx=None, graph_only: bool = False):
    """Pipeline task: persist translated graph batches via add_data_points."""
    from cognee.tasks.storage.add_data_points import add_data_points

    ctx = _provenance_ctx(ctx)
    if isinstance(batches, (dict, DataItem)):
        batches = [batches]

    for batch in batches:
        if isinstance(batch, DataItem):
            batch = batch.data
        await add_data_points(
            batch["nodes"],
            custom_edges=batch["edges"] or None,
            ctx=ctx,
            graph_only=graph_only,
        )
        logger.info(
            "Stored imported graph batch: %d nodes, %d edges",
            len(batch["nodes"]),
            len(batch["edges"]),
        )
    return batches
