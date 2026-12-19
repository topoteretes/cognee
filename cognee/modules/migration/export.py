"""Export a Cognee dataset's knowledge graph to portable formats.

The ``cogx`` formats round-trip: ``cognee.remember(open_archive_source(path))``
restores one into another Cognee store, for backup or for moving memory between
stores. The other formats hand the graph to Python code or external graph tools.

Formats:

- ``pydantic`` — a :class:`GraphSnapshot` of typed DataPoint instances (the
  Pydantic-native export: real ``Entity``/``DocumentChunk``/custom-model
  objects, losslessly serializable via ``model_dump_json``)
- ``cogx``    — a COGX 1.0 bundle directory: an Open Memory Protocol export
  payload (the dataset's memories and forget tombstones) with the graph
  beside it as a Cognee extension; re-importable via
  :func:`cognee.modules.migration.sources.omp.open_archive_source`
- ``cogx_inline`` — the same memories and tombstones as one JSON file, the
  inline form of an Open Memory Protocol export; no graph travels with it
- ``json``    — full-fidelity nodes/edges JSON
- ``graphml`` — Gephi/yEd/NetworkX interop
- ``cypher`` — MERGE script loadable into any Neo4j-compatible database
"""

import asyncio
import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.migration.cogx import (
    COGX_VERSION,
    DERIVED_FROM_FIELD,
    MANIFEST_FILE,
    PERMISSIONS_FILE,
    RAW_NODES_FILE,
    RECORD_FILES,
    COGXArchiveWriter,
    COGXConfidence,
    COGXContributor,
    COGXEntity,
    COGXEvidence,
    COGXFact,
    COGXMemoryRef,
    COGXOrigin,
    header_from_graph_properties,
    parse_omp_header,
    parse_timestamp,
    write_social_layer,
)
from cognee.modules.migration.formats import write_cypher, write_graphml, write_json
from cognee.modules.migration.omp import (
    DEFAULT_MEDIA_TYPE,
    OMP_PROTOCOL_VERSION,
    SUPERSEDES,
    OMPManifest,
    OMPMemory,
    OMPTombstone,
    OMPWithdrawal,
    flatten_imported,
    mark_dangling,
    memory_checksum,
)
from cognee.modules.migration.omp_bundle import GRAPH_DIRECTORY, OMPBundleWriter, OMPInlineWriter
from cognee.modules.migration.snapshot import GraphSnapshot, build_snapshot
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

logger = get_logger("migration.export")

EXPORT_FORMATS = ("pydantic", "cogx", "cogx_inline", "json", "graphml", "cypher")
# The formats that carry the dataset's memories as an OMP export payload.
_OMP_FORMATS = ("cogx", "cogx_inline")

_FORMAT_SUFFIX = {"json": ".json", "graphml": ".graphml", "cypher": ".cypher"}


@dataclass
class ExportResult:
    """What a file or directory export wrote: where, for which dataset, and how many records."""

    format: str
    destination: str
    dataset_name: str
    dataset_id: str
    num_nodes: int
    num_edges: int
    # ``cogx`` and ``cogx_inline`` only: the memories, forget tombstones and
    # withdrawal records the export carries.
    num_memories: int = 0
    num_tombstones: int = 0
    num_withdrawals: int = 0

    def __repr__(self):
        return (
            f"ExportResult(format={self.format!r}, destination={self.destination!r}, "
            f"dataset={self.dataset_name!r}, nodes={self.num_nodes}, edges={self.num_edges}, "
            f"memories={self.num_memories}, tombstones={self.num_tombstones}, "
            f"withdrawals={self.num_withdrawals})"
        )


def _user_payload(user_row) -> dict[str, Any]:
    return {
        "email": user_row.email,
        "hashed_password": user_row.hashed_password,
        "is_active": user_row.is_active,
        "is_superuser": user_row.is_superuser,
        "is_verified": user_row.is_verified,
    }


async def _gather_social_layer(dataset_obj) -> dict[str, Any]:
    """The dataset's owner and ACL grants, including user credentials.

    Emails, password hashes, and account flags are included so a
    cognee-to-cognee restore can recreate functional accounts — which makes
    an archive carrying this payload a SECRET. Only gathered on explicit
    request (``include_permissions=True``).
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.models import ACL, Permission, User

    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        owner = await session.get(User, dataset_obj.owner_id)
        rows = (
            await session.execute(
                select(User, Permission.name)
                .join(ACL, ACL.principal_id == User.id)
                .join(Permission, Permission.id == ACL.permission_id)
                .where(ACL.dataset_id == dataset_obj.id)
            )
        ).all()

    grants: dict[str, dict[str, Any]] = {}
    for user_row, permission_name in rows:
        grant = grants.setdefault(
            user_row.email, {"user": _user_payload(user_row), "permissions": []}
        )
        grant["permissions"].append(permission_name)
    return {
        "owner": _user_payload(owner) if owner else None,
        "grants": sorted(grants.values(), key=lambda g: g["user"]["email"]),
    }


async def _stored_migration_revision(dataset_id) -> str | None:
    """The source store's stamped data-migration revision, for the manifest.

    Per-dataset bookkeeping with backend access control on, the global row
    with it off. None (no row / never migrated / bookkeeping unreadable)
    means "unknown" — the importer then keeps its own stamp.
    """
    from cognee.context_global_variables import backend_access_control_enabled
    from cognee.infrastructure.databases.relational import get_relational_engine

    try:
        db_engine = get_relational_engine()
        if backend_access_control_enabled():
            from cognee.modules.users.models import DatasetDatabase

            async with db_engine.get_async_session() as session:
                record = await session.get(DatasetDatabase, dataset_id)
            return record.migration_revision if record else None

        from cognee.modules.migrations.models import (
            GLOBAL_DATABASE_VERSION_ROW_ID,
            GlobalDatabaseVersion,
        )

        async with db_engine.get_async_session() as session:
            record = await session.get(GlobalDatabaseVersion, GLOBAL_DATABASE_VERSION_ROW_ID)
        return record.global_migration_revision if record else None
    except Exception as error:  # — manifest metadata is best effort
        logger.debug(
            "Could not determine migration revision for manifest: %s", error, exc_info=True
        )
        return None


# What the cognee exporter can state for each header field of a graph record
# (the entities and facts of the bundle's graph extension). Declared in the
# manifest so an importer never mistakes an absent field for a negative.
COGX_EXPORT_COVERAGE = {
    "origin": "the origin an entity or fact was imported with; otherwise the cognee node or edge id",
    "content_hash": "sha256 of each record body",
    "subject": "a fact's endpoints; entity records name themselves",
    "semantic_kind": "node property only; no classification is performed",
    "validity": "valid_from/valid_to and invalidated_by read from node and edge properties when present",
    "evidence": "facts: the chunks the edge evidence records (inferred if extracted, observed if structural); entities: the chunks containing them; no source spans",
    "confidence": "facts: the conflict review verdict (contradicted, corrected, confirmed) with the edge's confidence score; otherwise as imported, or the score alone",
    "version": "DataPoint version from node properties",
    "content_type": "text/plain for every body",
    "checksum": "sha256 over each exported record, header and body",
    "tags": "node property only",
    "contributors": "pipeline, task and user stamps on the node (source_pipeline, source_task, source_user); the user's kind is human or agent",
    "accountable": "the stamped user, or the owner of a stamped agent; otherwise not stated",
    "ai_involvement": "entities: full if cognify extracted them; facts: from their recorded evidence; otherwise as imported or not stated",
}


def _contributors(properties: dict, actors: dict[str, "Actor"]) -> dict:
    """Provenance list and accountable human from a node's pipeline stamps."""
    header: dict = {}
    contributors = []
    label = properties.get("source_user")
    if label:
        actor = actors.get(str(label))
        contributors.append(
            COGXContributor(
                role="initiator", actor=str(label), kind=actor.kind if actor else "unknown"
            )
        )
        if actor is not None:
            header["accountable"] = actor.accountable
    pipeline = properties.get("source_pipeline") or properties.get("source_task")
    if pipeline:
        contributors.append(
            COGXContributor(role="system", actor=f"cognee:{pipeline}", kind="agent")
        )
    if contributors:
        header["contributors"] = contributors
    return header


def _element_header(
    properties: dict, element_id: str, actors: dict[str, "Actor"], imported: dict
) -> dict:
    """OMP header for one node or edge.

    ``imported`` is the header the element arrived with (its ``omp_header``)
    and wins; cognee's own properties and
    pipeline stamps fill the rest, and the origin defaults to cognee itself.
    """
    header = dict(imported)
    derived = {**header_from_graph_properties(properties), **_contributors(properties, actors)}
    for key, value in derived.items():
        header.setdefault(key, value)
    header.setdefault("origin", COGXOrigin(system="cognee", id=element_id))
    return header


EdgeKey = tuple[str, str, str]


@dataclass(frozen=True)
class EdgeSupport:
    """One chunk the edge evidence sidecar records as supporting an edge."""

    chunk_id: str
    kind: str  # "extracted" by the LLM, or "structural" (built without one)
    confidence: float | None


@dataclass(frozen=True)
class Actor:
    """The user a ``source_user`` stamp names: a human, or an agent whose
    owning human is the accountable one."""

    kind: str  # "human" or "agent"
    accountable: str


@dataclass
class ExportFacts:
    """What the COGX export reads outside the graph, loaded before writing."""

    # Recorded edge evidence, by fact external id (``source:relationship:target``).
    edge_support: dict[str, list["EdgeSupport"]]
    # Who each ``source_user`` stamp names, by the stamped label.
    actors: dict[str, "Actor"]
    # The exported memories each node and edge was derived from, by node id
    # and by (source id, target id, relationship name). An element in neither
    # was produced by no exported memory.
    node_memories: dict[str, list[COGXMemoryRef]] = field(default_factory=dict)
    edge_memories: dict[EdgeKey, list[COGXMemoryRef]] = field(default_factory=dict)
    # Elements produced only by data items the export leaves out (a forgotten
    # or superseded item not erased yet, a body still landing): not exported.
    withheld_nodes: set[str] = field(default_factory=set)
    withheld_edges: set[EdgeKey] = field(default_factory=set)


@dataclass
class GraphOwners:
    """The Data rows that own each graph element of a dataset, first owner first."""

    nodes: dict[str, list[UUID]] = field(default_factory=dict)
    edges: dict[EdgeKey, list[UUID]] = field(default_factory=dict)


async def _load_graph_owners(graph_engine, dataset_id: UUID) -> GraphOwners:
    """Read which Data rows produced each node and edge of the dataset.

    A graph that stores its provenance holds the owners as source refs on the
    elements; any other graph has them in the relational ledger, where an edge
    row names one owner. Call it with the dataset's graph in context.
    """
    from cognee.infrastructure.databases.provenance import parse_source_ref_key
    from cognee.infrastructure.databases.provenance.markers import stores_provenance_in_graph

    owners = GraphOwners()

    def add(owned: dict, element, data_id: UUID) -> None:
        held = owned.setdefault(element, [])
        if data_id not in held:
            held.append(data_id)

    if await stores_provenance_in_graph(graph_engine):
        node_refs = await graph_engine.find_node_source_refs_by_dataset(str(dataset_id))
        for node_id, keys in node_refs.items():
            for key in keys:
                add(owners.nodes, str(node_id), parse_source_ref_key(key).data_id)
        edge_refs = await graph_engine.find_edge_source_refs_by_dataset(str(dataset_id))
        for edge, keys in edge_refs.items():
            element = (str(edge.source_id), str(edge.target_id), str(edge.relationship_name))
            for key in keys:
                add(owners.edges, element, parse_source_ref_key(key).data_id)
        return owners

    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.graph.models import Edge, Node

    async with get_relational_engine().get_async_session() as session:
        for node_id, data_id in await session.execute(
            select(Node.slug, Node.data_id).where(Node.dataset_id == dataset_id)
        ):
            add(owners.nodes, str(node_id), data_id)
        # ``label`` is the relationship name; ``relationship_name`` holds the
        # edge text of a ``contains`` edge.
        for source_id, target_id, relationship, data_id in await session.execute(
            select(Edge.source_node_id, Edge.destination_node_id, Edge.label, Edge.data_id).where(
                Edge.dataset_id == dataset_id
            )
        ):
            add(owners.edges, (str(source_id), str(target_id), str(relationship)), data_id)
    return owners


def _without_context_index(nodes, edges) -> tuple[list, list]:
    """Drop the dataset's global context index nodes, and the edges touching them.

    The index (``GlobalContextSummary``: a root and one bucket per document) is
    not exported. Its ids and ``document_id`` derive from this dataset and its
    Data rows, while an import keeps the source's document node ids and gives
    the memories new Data rows, so the receiver's index code would not match
    the copies to any document. Carried anyway, they would name no memory: a
    forgotten memory's summary would come back with an older export, and no
    forget would remove them. The receiver has no index until it builds one.
    """
    dropped = {
        str(node_id)
        for node_id, properties in nodes
        if (properties or {}).get("type") == "GlobalContextSummary"
    }
    kept_nodes = [node for node in nodes if str(node[0]) not in dropped]
    kept_edges = [edge for edge in edges if not {str(edge[0]), str(edge[1])} & dropped]
    return kept_nodes, kept_edges


async def _load_export_facts(
    dataset_id: UUID,
    nodes,
    edges,
    owners: GraphOwners,
    memory_of: dict[UUID, COGXMemoryRef],
    left_out: set[UUID],
) -> ExportFacts:
    """Load the edge evidence and the stamped users a COGX export states.

    ``memory_of`` names the exported memory each Data row holds and
    ``left_out`` holds the dataset's Data rows that are not exported. An
    element all of whose owners are left out is withheld: its content belongs
    to data the export does not carry (SPEC.md 3.3.4). An owner that is no
    Data row (the item of a graph import) names no memory.
    """

    def memories(owned: dict) -> dict:
        named = {
            element: [memory_of[data_id] for data_id in data_ids if data_id in memory_of]
            for element, data_ids in owned.items()
        }
        return {element: refs for element, refs in named.items() if refs}

    def withheld(owned: dict) -> set:
        return {
            element
            for element, data_ids in owned.items()
            if data_ids and left_out.issuperset(data_ids)
        }

    return ExportFacts(
        edge_support=await _load_edge_support(dataset_id, edges),
        actors=await _load_actors(nodes),
        node_memories=memories(owners.nodes),
        edge_memories=memories(owners.edges),
        withheld_nodes=withheld(owners.nodes),
        withheld_edges=withheld(owners.edges),
    )


async def _load_edge_support(dataset_id: UUID, edges) -> dict[str, list[EdgeSupport]]:
    """The recorded evidence of every edge, keyed by its fact external id."""
    from cognee.modules.engine.utils import generate_edge_object_id
    from cognee.modules.provenance.edge_evidence.lookup import get_edge_support

    fact_ids = {
        UUID(generate_edge_object_id(source, target, relationship)): (
            f"{source}:{relationship}:{target}"
        )
        for source, target, relationship, _properties in edges
    }
    support: dict[str, list[EdgeSupport]] = {}
    for record in await get_edge_support(dataset_id, fact_ids):
        support.setdefault(fact_ids[record.edge_id], []).append(
            EdgeSupport(str(record.chunk_id), record.evidence_kind, record.confidence)
        )
    return support


async def _load_actors(nodes) -> dict[str, Actor]:
    """Resolve the users named by the nodes' ``source_user`` stamps (an email,
    or the user id when it has none). Labels matching no user are left out."""
    from sqlalchemy import or_, select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.models import User

    labels = {str(p["source_user"]) for _id, p in nodes if p and p.get("source_user")}
    if not labels:
        return {}
    ids = [UUID(label) for label in labels if _is_uuid(label)]
    async with get_relational_engine().get_async_session() as session:
        users = (
            await session.scalars(select(User).where(or_(User.email.in_(labels), User.id.in_(ids))))
        ).all()
        owner_ids = {user.parent_user_id for user in users if user.parent_user_id}
        owners = {
            owner.id: owner
            for owner in await session.scalars(select(User).where(User.id.in_(owner_ids)))
        }
    actors: dict[str, Actor] = {}
    for user in users:
        actor = _actor_for(user, owners)
        actors[user.email] = actor
        actors[str(user.id)] = actor
    return actors


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
    except ValueError:
        return False
    return True


def _actor_for(user, owners: dict) -> Actor:
    """A human answers for itself; an agent's owning human answers for it."""
    if user.parent_user_id is None:
        return Actor(kind="human", accountable=user.email)
    owner = owners.get(user.parent_user_id)
    return Actor(kind="agent", accountable=owner.email if owner else str(user.parent_user_id))


@dataclass
class _Topology:
    """What a record's header reads from the rest of the graph."""

    names: dict[str, str]  # node id -> name, for fact subjects
    chunks_of_entity: dict[str, list[str]]  # entity id -> ids of the chunks containing it

    @classmethod
    def of(cls, nodes, edges) -> "_Topology":
        by_id = {str(node_id): properties or {} for node_id, properties in nodes}
        names = {node_id: str(p["name"]) for node_id, p in by_id.items() if p.get("name")}
        topology = cls(names=names, chunks_of_entity={})
        for source, target, relationship, _properties in edges:
            source, target = str(source), str(target)
            if (
                relationship == "contains"
                and by_id.get(source, {}).get("type") == "DocumentChunk"
                and by_id.get(target, {}).get("type") == "Entity"
            ):
                topology.chunks_of_entity.setdefault(target, []).append(source)
        return topology


def _entity_record(
    node_id: str, properties: dict, topology: _Topology, facts: ExportFacts
) -> COGXEntity:
    imported = parse_omp_header(properties.get("omp_header"))
    header = _element_header(properties, node_id, facts.actors, imported)
    header.setdefault("subject", [properties["name"]])
    header.setdefault(
        "evidence",
        [
            COGXEvidence(role="derived", ref=chunk_id)
            for chunk_id in topology.chunks_of_entity.get(node_id, [])
        ],
    )
    if properties.get("source_pipeline") == COGNIFY_PIPELINE_NAME:
        header.setdefault("ai_involvement", "full")  # extracted by a model
    return COGXEntity(
        external_system="cognee",
        external_id=node_id,
        name=properties["name"],
        # The import fills a missing description with the name; doing the
        # same here keeps the body, and so content_hash, stable on re-export.
        description=properties.get("description") or properties["name"],
        created_at=parse_timestamp(properties.get("created_at")),
        updated_at=parse_timestamp(properties.get("updated_at")),
        derived_from=facts.node_memories.get(node_id),
        **header,
    )


_EVIDENCE_ROLES = {"extracted": "inferred", "structural": "observed"}


def _fact_record(
    source: str,
    target: str,
    relationship: str,
    properties: dict,
    topology: _Topology,
    facts: ExportFacts,
) -> COGXFact:
    external_id = f"{source}:{relationship}:{target}"
    imported = parse_omp_header(properties.get("omp_header"))
    header = _element_header(properties, external_id, facts.actors, imported)
    support = facts.edge_support.get(external_id, [])
    header.setdefault(
        "evidence",
        [
            COGXEvidence(role=_EVIDENCE_ROLES[s.kind], ref=s.chunk_id, confidence=s.confidence)
            for s in support
            if s.kind in _EVIDENCE_ROLES
        ],
    )
    involvement = _ai_involvement(support)
    if involvement is not None:
        header.setdefault("ai_involvement", involvement)
    header.setdefault(
        "subject", [topology.names.get(source, source), topology.names.get(target, target)]
    )
    reviewed = _reviewed_confidence(properties)
    if reviewed is not None:
        header["confidence"] = reviewed  # a review is newer than anything imported
    return COGXFact(
        external_system="cognee",
        external_id=external_id,
        subject_ref=source,
        predicate=relationship,
        object_ref=target,
        fact_text=properties.get("edge_text"),
        valid_at=parse_timestamp(properties.get("valid_at")),
        invalid_at=parse_timestamp(properties.get("invalid_at")),
        derived_from=facts.edge_memories.get((source, target, relationship)),
        **header,
    )


def _ai_involvement(support: list[EdgeSupport]) -> str | None:
    """How much a model took part in an edge, from how its support was recorded;
    None (not stated) when nothing was recorded."""
    kinds = {s.kind for s in support}
    if not kinds:
        return None
    if kinds == {"extracted"}:
        return "full"
    if kinds == {"structural"}:
        return "none"
    return "mixed"


# Conflict review's verdict on a fact, as an OMP confidence outcome and verifier.
_REVIEW_OUTCOMES = {
    "conflicting": ("contradicted", "automatic"),
    "superseded": ("corrected", "automatic"),
    "current": ("confirmed", "automatic"),
    "accepted by user": ("confirmed", "human"),
}


def _reviewed_confidence(properties: dict) -> COGXConfidence | None:
    """The confidence conflict review states for a fact edge; None if unreviewed."""
    from cognee.modules.graph.utils.fact_conflicts import fact_status

    verdict = _REVIEW_OUTCOMES.get(fact_status(properties))
    if verdict is None:
        return None
    score = header_from_graph_properties(properties).get("confidence")
    return COGXConfidence(
        outcome=verdict[0],
        verified_by=verdict[1],
        score=score.score if score is not None else None,
    )


def _write_graph(
    nodes, edges, directory: Path, facts: ExportFacts
) -> tuple[dict[str, int], int, int]:
    """Write a dataset's graph as the graph extension of a bundle.

    Entities and edges become typed COGX records; every other node is kept
    raw, with all its properties. Each record names the exported memories it
    was derived from (``cognee.derived_from``); one that names none belongs to
    no memory. A withheld element (``ExportFacts.withheld_nodes``) is not
    written, nor is an edge that ends in a withheld node. Returns the record
    count per kind, the number of records naming no memory and the number of
    elements withheld. Blocking file I/O: call it off the event loop.
    """
    written_nodes = [node for node in nodes if str(node[0]) not in facts.withheld_nodes]
    written_edges = [
        edge
        for edge in edges
        if (str(edge[0]), str(edge[1]), str(edge[2])) not in facts.withheld_edges
        and str(edge[0]) not in facts.withheld_nodes
        and str(edge[1]) not in facts.withheld_nodes
    ]
    withheld = len(nodes) - len(written_nodes) + len(edges) - len(written_edges)
    nodes, edges = written_nodes, written_edges
    topology = _Topology.of(nodes, edges)
    unattributed = 0
    writer = COGXArchiveWriter(directory, source_system="cognee")
    try:
        for node_id, properties in nodes:
            properties = properties or {}
            node_id = str(node_id)
            derived_from = facts.node_memories.get(node_id)
            if derived_from is None:
                unattributed += 1
            if properties.get("type") == "Entity" and properties.get("name"):
                writer.write(_entity_record(node_id, properties, topology, facts))
                continue
            node = {"id": node_id, **properties}
            if derived_from is not None:
                node[DERIVED_FROM_FIELD] = [
                    ref.model_dump(exclude_none=True) for ref in derived_from
                ]
            writer.write_raw_node(node)

        for source, target, relationship, properties in edges:
            fact = _fact_record(
                str(source), str(target), str(relationship), properties or {}, topology, facts
            )
            if fact.derived_from is None:
                unattributed += 1
            writer.write(fact)
    finally:
        # The bundle's manifest describes the extension; it has none of its own.
        writer.close(write_manifest=False)
    return dict(writer.counts), unattributed, withheld


# The file of each record kind of the graph extension.
_GRAPH_FILES = {
    "entity": RECORD_FILES["entity"],
    "fact": RECORD_FILES["fact"],
    "raw_node": RAW_NODES_FILE,
}
# Memory fields of a runtime answer or of this store alone: never exported.
_NEVER_EXPORTED = ("auditable", "session_id")
# Bodies read, hashed and written per batch.
MEMORIES_PER_WRITE = 200


def _row_fields(data_row) -> dict[str, Any]:
    """The memory fields a Data row states (the store's own field map)."""
    from cognee.modules.migration.loader import EXTERNAL_METADATA_FIELD

    fields: dict[str, Any] = {"media_type": data_row.mime_type or DEFAULT_MEDIA_TYPE}
    title = data_row.label or data_row.name
    if title:
        fields["title"] = title
    tags = data_row.node_set
    if isinstance(tags, str):  # stored as a JSON string
        tags = json.loads(tags)
    if tags:
        fields["tags"] = tags
    if data_row.importance_weight is not None:
        fields["weight"] = data_row.importance_weight
    if data_row.external_metadata:
        fields[EXTERNAL_METADATA_FIELD] = data_row.external_metadata
    return fields


def _ancestors(head, lineage: dict[str, tuple[list[str], list[str] | None]]) -> list[str]:
    """The revs a head supersedes, nearest first.

    A received list is emitted as it arrived. Otherwise the closure is walked
    from the head's parents through the revisions the store holds of the
    memory, taking over the received list of any revision that has one.
    """
    if head.ancestors is not None:
        return head.ancestors
    reached: list[str] = []
    seen = {head.rev}
    queue = deque(head.parents)
    while queue:
        rev = queue.popleft()
        if rev in seen:
            continue
        seen.add(rev)
        reached.append(rev)
        parents, ancestors = lineage.get(rev, ([], None))
        queue.extend([*parents, *(ancestors or [])])
    return reached


@dataclass
class _MemoryExport:
    """What every memory of one export is built from."""

    store_origin: str
    # ``{scope, access}`` of a memory served in the exported dataset.
    local_access: dict[str, Any]
    # ``(origin, identifier)`` of every exported memory.
    exported: set[tuple[str, str]]
    # Per memory: rev -> (parents, received ancestors) of every held revision.
    lineage: dict[tuple[str, str], dict[str, tuple[list[str], list[str] | None]]]


def revision_fields(
    head,
    data_row,
    body: bytes,
    store_origin: str,
    lineage: dict[str, tuple[list[str], list[str] | None]],
) -> dict[str, Any]:
    """The fields of one content-holding revision that belong to the memory itself.

    A revision this store received is replayed as it arrived: it is another
    origin's, and a revision does not change (RUNTIME.md 3.2). For one this
    store minted, or adopted from a pre-1.0 import, the Data row states the
    fields the envelope does not. The revision graph (``rev``, ``ancestors``,
    the ``supersedes`` links) and ``origin`` come from the store.

    Without ``scope``, ``access`` and ``checksum``: an export adds them
    (:func:`_build_memory`) and a runtime read never returns them
    (RUNTIME.md 1.2). ``lineage`` is the memory's entry of ``list_lineage``.
    """
    # The receiving rule sets ``minted_access`` on every row it writes, ``{}``
    # included; a local mint and an adopted row have none.
    received = head.minted_access is not None
    record: dict[str, Any] = {} if received else _row_fields(data_row)
    record.update(head.envelope or {})
    for key in (*_NEVER_EXPORTED, "origin", "ancestors", "checksum", "scope", "access"):
        record.pop(key, None)
    # Required on the wire (SPEC.md 1.2); a checksum hashes an absent one as this.
    record.setdefault("media_type", DEFAULT_MEDIA_TYPE)

    record["identifier"] = head.identifier
    record["rev"] = head.rev
    if head.origin != store_origin:
        record["origin"] = head.origin
    ancestors = _ancestors(head, lineage)
    if ancestors:
        record["ancestors"] = ancestors
    links = list(record.get("links") or [])
    linked = {
        link.get("rev")
        for link in links
        if link.get("rel") == SUPERSEDES and link.get("target") == head.identifier
    }
    links.extend(
        {"rel": SUPERSEDES, "target": head.identifier, "rev": parent}
        for parent in head.parents
        if parent not in linked
    )
    if links:
        record["links"] = links
    if head.consent is not None:
        record["consent"] = head.consent
    if head.risk is not None:
        record["risk"] = head.risk
    try:
        record["body"] = body.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"The stored text of data item {data_row.id} is not UTF-8.") from error
    return record


def _build_memory(head, data_row, body: bytes, export: _MemoryExport) -> OMPMemory:
    """One head as the memory object an export carries.

    :func:`revision_fields`, with ``scope`` and ``access`` of the exported
    dataset; on a revision this store received, the ones the minting origin
    set travel unchanged under ``access.imported`` and stay the ones the
    checksum covers (RUNTIME.md 5.2 rule 5). This store computes the checksum
    of a revision it minted.

    Hashing: call it off the event loop.
    """
    imported = head.imported_at is not None
    record = revision_fields(
        head,
        data_row,
        body,
        export.store_origin,
        export.lineage.get((head.origin, head.identifier), {}),
    )

    record["scope"] = export.local_access["scope"]
    record["access"] = dict(export.local_access["access"])
    if imported:
        record["access"]["imported"] = flatten_imported(head.minted_access or {})
        if head.checksum is not None:
            record["checksum"] = head.checksum

    memory = OMPMemory.model_validate(record)
    mark_dangling(memory, export.exported, head.origin)
    if not imported:
        memory.checksum = memory_checksum(memory)
    return memory


def _space_access(space, acl_version: int) -> dict[str, Any]:
    """``scope`` and ``access`` of a memory served in a dataset (RUNTIME.md 5.2).

    The scope is the dataset's space and ``access.acl`` its grant list at the
    version it has now. ``access.promotion`` is ``private`` in an agent or
    user space; Cognee does not record how a memory reached a team or org
    space, so there it states none.
    """
    access: dict[str, Any] = {
        "owner": space.owner,
        "acl": {"ref": space.name, "version": acl_version},
    }
    if space.is_private:
        access["promotion"] = {"status": "private"}
    return {"scope": [space.name], "access": access}


async def _held_permissions(dataset, user, permissions: tuple[str, ...]) -> set[str]:
    """Which of ``permissions`` the user holds on the dataset."""
    from cognee.modules.users.methods import get_user
    from cognee.modules.users.permissions.methods import get_all_user_permission_datasets

    user = await get_user(user.id)
    held = set()
    for permission in permissions:
        datasets = await get_all_user_permission_datasets(user, permission)
        if any(candidate.id == dataset.id for candidate in datasets):
            held.add(permission)
    return held


def _clear_destination(directory: Path) -> None:
    """Remove what an earlier export left in the destination, of any COGX version."""
    directory.mkdir(parents=True, exist_ok=True)
    for file_name in (*RECORD_FILES.values(), RAW_NODES_FILE, MANIFEST_FILE, PERMISSIONS_FILE):
        (directory / file_name).unlink(missing_ok=True)


async def read_body(location: str) -> bytes:
    """A stored body, byte for byte: no newline translation, no decoding."""
    from cognee.infrastructure.files.utils.open_data_file import open_data_file

    async with open_data_file(location, mode="rb") as file:
        return await asyncio.to_thread(file.read)


async def content_rows(dataset_id: UUID, data_ids: list[UUID] | None = None) -> dict[UUID, Any]:
    """What a memory object needs of the dataset's Data rows, by id.

    Every row of the dataset, or with ``data_ids`` only those.
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    columns = (
        Data.id,
        Data.label,
        Data.name,
        Data.mime_type,
        Data.node_set,
        Data.external_metadata,
        Data.system_metadata,
        Data.importance_weight,
        Data.raw_data_location,
        Data.original_data_location,
    )
    async with get_relational_engine().get_async_session() as session:
        query = select(*columns).where(Data.dataset_id == dataset_id)
        if data_ids is not None:
            query = query.where(Data.id.in_(data_ids))
        return {row.id: row for row in await session.execute(query)}


async def _sync_for_export(dataset, user) -> bool:
    """Bring the dataset's revisions in line with its Data rows before an export.

    Local changes become revisions (:func:`sync_local_revisions`), so every
    memory has an identifier and a ``rev`` and an edited one a new ``rev``.
    Data rows the pass finds waiting to be erased are erased when the caller
    holds ``delete``. Run it before the graph is read: an erased row takes
    its graph elements with it. Returns whether the caller holds ``share``.
    """
    from cognee.modules.migration.import_source import _sync_local

    held = await _held_permissions(dataset, user, ("share", "delete"))
    await _sync_local(dataset.id, None, user if "delete" in held else None)
    return "share" in held


async def _export_bundle(
    dataset,
    user,
    nodes,
    edges,
    owners: GraphOwners,
    destination: Path,
    include_permissions: bool,
    can_share: bool,
    inline: bool = False,
) -> tuple[int, int, int]:
    """Write a dataset as a COGX 1.0 bundle: an OMP export payload plus the graph.

    With ``inline`` the payload is one JSON file instead of a directory: the
    manifest's fields, then the tombstones, then the memories. Steps 3 and 5
    do not apply to it: no graph and no ``permissions.json`` travel inline.

    The caller has run :func:`_sync_for_export` and read the graph after it.
    In order:

    1. ``tombstones.jsonl``: every forget tombstone the dataset holds. Then
       ``withdrawals.jsonl``, when the dataset holds withdrawal records: each
       as it was received. They are a list of their own, so a reader that
       does not know them cannot take one for a tombstone.
    2. ``memories.jsonl``: one memory per head that holds content
       (:func:`_build_memory`). A memory this store minted takes its body
       from the stored text; one it received takes it from the file the body
       was stored in, read in binary.
    3. ``cognee/graph/``: the graph, each element naming the exported memories
       it was derived from (:func:`_write_graph`). An element produced only by
       data items that are not exported is left out and counted in
       ``cognee.graph_withheld``.
    4. ``manifest.json``: the OMP manifest, whose ``files`` list the two
       record files, with Cognee's own keys flat beside the protocol's
       (``cogx_version``, ``cognee.*``). ``grants`` is the dataset's grant
       list, stated only with ``can_share`` (the caller holds ``share``).
    5. ``permissions.json``, on request: accounts and grants with credentials,
       a Cognee file outside the protocol.

    Never exported: ``auditable``, ``session_id`` and this store's own record
    of an import. A row with a pipeline route stamp (a DLT or code source)
    travels as the plain text stored for it.

    Returns the number of memories, of tombstones and of withdrawals written.
    """
    from cognee.modules.memory_revisions.get_store_origin import get_store_origin
    from cognee.modules.memory_revisions.identity import timestamp
    from cognee.modules.memory_revisions.queries import (
        list_heads,
        list_lineage,
        list_tombstones,
    )
    from cognee.modules.memory_revisions.withdrawals import list_withdrawals
    from cognee.modules.migration.sources.omp import MIGRATION_REVISION_FIELD
    from cognee.modules.users.permissions.methods import get_dataset_grants, get_dataset_space

    store_origin = await get_store_origin()
    data_rows = await content_rows(dataset.id)
    # A head holds content once its body landed and until a tombstone empties
    # it; a Data row deleted since the sync takes its memory out of the export.
    heads = [
        head
        for head in await list_heads(dataset.id)
        if head.landed and not head.emptied and head.data_id in data_rows
    ]
    tombstones = [
        OMPTombstone.model_validate(tombstone.to_wire())
        for tombstone in await list_tombstones(dataset.id)
    ]
    # One snapshot of the grant list and its version names the space, versions
    # every memory and fills the manifest, whatever grants change meanwhile.
    grant_list = await get_dataset_grants(dataset.id)
    space = await get_dataset_space(dataset, grant_list.grants)
    export = _MemoryExport(
        store_origin=store_origin,
        local_access=_space_access(space, grant_list.version),
        exported={(head.origin, head.identifier) for head in heads},
        lineage=await list_lineage(dataset.id),
    )

    withdrawals = [
        OMPWithdrawal.model_validate(record) for record in await list_withdrawals(dataset.id)
    ]

    if inline:
        writer = await asyncio.to_thread(OMPInlineWriter, destination)
    else:
        await asyncio.to_thread(_clear_destination, destination)
        writer = await asyncio.to_thread(OMPBundleWriter, destination)
    await asyncio.to_thread(writer.write_tombstones, tombstones)
    await asyncio.to_thread(writer.write_withdrawals, withdrawals)

    media_types: set[str] = set()

    def write_memories(batch: list[tuple[Any, bytes]]) -> None:
        memories = [
            _build_memory(head, data_rows[head.data_id], body, export) for head, body in batch
        ]
        media_types.update(memory.media_type for memory in memories)
        writer.write_memories(memories)

    for start in range(0, len(heads), MEMORIES_PER_WRITE):
        batch = []
        for head in heads[start : start + MEMORIES_PER_WRITE]:
            data_row = data_rows[head.data_id]
            location = (
                data_row.raw_data_location
                if head.imported_at is None
                else data_row.original_data_location
            )
            batch.append((head, await read_body(location)))
        await asyncio.to_thread(write_memories, batch)

    graph_keys: dict[str, Any] = {}
    if not inline:
        memory_of = {
            head.data_id: COGXMemoryRef(
                identifier=head.identifier,
                origin=head.origin if head.origin != store_origin else None,
                rev=head.rev,
            )
            for head in heads
        }
        facts = await _load_export_facts(
            dataset.id, nodes, edges, owners, memory_of, set(data_rows) - set(memory_of)
        )
        graph_counts, unattributed, withheld = await asyncio.to_thread(
            _write_graph, nodes, edges, destination / GRAPH_DIRECTORY, facts
        )
        graph_keys = {
            MIGRATION_REVISION_FIELD: await _stored_migration_revision(dataset.id),
            "cognee.files": [
                {
                    "path": f"{GRAPH_DIRECTORY}/{file_name}",
                    "kind": kind,
                    "count": graph_counts[kind],
                }
                for kind, file_name in _GRAPH_FILES.items()
                if kind in graph_counts
            ],
            "cognee.graph_unattributed": unattributed,
            "cognee.graph_withheld": withheld,
            "cognee.coverage": COGX_EXPORT_COVERAGE,
        }

    embedding_model = None
    try:
        from cognee.infrastructure.databases.vector.embeddings.config import (
            get_embedding_context_config,
        )

        embedding_model = get_embedding_context_config().embedding_model
    except Exception as error:  # — manifest metadata is best effort
        logger.debug("Could not determine embedding model for manifest: %s", error, exc_info=True)

    manifest: dict[str, Any] = {
        "protocol_version": OMP_PROTOCOL_VERSION,
        "origin": store_origin,
        "origin_name": "cognee",
        "exported_at": timestamp(datetime.now(timezone.utc)),
        "selection": "snapshot",
        "intent": "copy",
        "media_types": sorted(media_types),
        "cogx_version": COGX_VERSION,
        "cognee.dataset_name": dataset.name,
        "cognee.embedding_model": embedding_model,
        "cognee.route_stamps_dropped": sum(
            1 for head in heads if data_rows[head.data_id].system_metadata
        ),
        **graph_keys,
    }
    manifest = {key: value for key, value in manifest.items() if value is not None}
    if can_share:
        manifest["grants"] = [
            {
                "space": space.name,
                "version": grant_list.version,
                "grants": [
                    {"principal": principal, "permission": permission}
                    for principal, permission in grant_list.grants
                ],
            }
        ]
    await asyncio.to_thread(writer.close, OMPManifest.model_validate(manifest))

    if include_permissions:
        write_social_layer(destination, await _gather_social_layer(dataset))
    return len(heads), len(tombstones), len(withdrawals)


async def export_dataset(
    dataset: str | UUID = DEFAULT_DATASET_NAME,
    format: str = "pydantic",
    destination: str | Path | None = None,
    user=None,
    link_relations: bool = False,
    include_permissions: bool = False,
) -> ExportResult | GraphSnapshot:
    """Export an authorized dataset. Requires read permission.

    ``format="cogx"`` writes a COGX 1.0 bundle (see :func:`_export_bundle`):
    the dataset's memories and forget tombstones as an Open Memory Protocol
    export payload, with the graph beside them. Exporting turns the dataset's
    local changes into revisions first, so it writes to the revision store.
    ``format="cogx_inline"`` writes the same memories and tombstones as one
    JSON file (the inline form of an OMP export), without the graph.

    ``cognee.remember(open_archive_source(destination))`` restores either
    form into a target dataset. A ``preserve`` import (the default) restores
    a bundle's graph without running extraction. A graph record that names
    the memories it was derived from is owned by those memories on the
    receiver, so forgetting a memory there removes the elements only it
    produced; a record none of whose memories landed is not imported.

    ``include_permissions`` (cogx only): additionally write the dataset's
    social layer — owner and ACL grants WITH user credentials — into
    ``permissions.json`` so a cognee-to-cognee restore recreates functional
    accounts and grants (``OMPSource(path, apply_permissions=True)``). The
    bundle then contains password hashes: treat it as a secret.

    ``format="pydantic"`` returns a :class:`GraphSnapshot` (typed DataPoint
    instances, in memory; pass ``destination`` to also persist it as JSON).
    All other formats write a file and return an :class:`ExportResult`.
    ``link_relations`` (pydantic only) re-attaches edges as object references
    on declared relation fields, e.g. ``entity.is_a``.

    Without ``destination``, file formats write ``<dataset>_export.<ext>``,
    ``cogx`` the directory ``<dataset>_cogx`` and ``cogx_inline`` the file
    ``<dataset>_cogx.json``, in the working directory.

    Raises ``ValueError`` for an unknown format or for ``include_permissions``
    with ``cogx_inline``, ``DatasetNotFoundError`` when a dataset name matches
    no dataset the user owns, and ``PermissionDeniedError`` when the user
    cannot read a dataset given by id.
    """
    if format not in EXPORT_FORMATS:
        raise ValueError(f"Unknown export format {format!r}. Expected one of {EXPORT_FORMATS}.")
    if include_permissions and format == "cogx_inline":
        raise ValueError(
            "An inline export cannot carry permissions.json; use format='cogx' for that."
        )

    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.users.methods import get_default_user

    if user is None:
        user = await get_default_user()

    datasets = await get_authorized_existing_datasets([dataset], "read", user)
    if not datasets:
        raise DatasetNotFoundError(message=f"Dataset not found or not readable: {dataset}")
    dataset_obj = datasets[0]

    can_share = False
    if format in _OMP_FORMATS:
        can_share = await _sync_for_export(dataset_obj, user)

    nodes, edges, owners = [], [], GraphOwners()
    if format != "cogx_inline":  # an inline export carries no graph
        async with set_database_global_context_variables(dataset_obj.id, dataset_obj.owner_id):
            graph_engine = await get_graph_engine()
            nodes, edges = await graph_engine.get_graph_data()
            if format == "cogx":
                owners = await _load_graph_owners(graph_engine, dataset_obj.id)
                nodes, edges = _without_context_index(nodes, edges)

    # Ladybug's get_graph_data() synthesizes "SELF" self-loops when a graph
    # has no edges; they are not real relationships, so no emitter sees them.
    edges = [edge for edge in edges if not (edge[2] == "SELF" and edge[0] == edge[1])]

    if format == "pydantic":
        snapshot = build_snapshot(
            nodes,
            edges,
            dataset_name=dataset_obj.name,
            dataset_id=str(dataset_obj.id),
            link_relations=link_relations,
        )
        if destination is not None:
            snapshot.save(destination)
        logger.info(
            "Exported dataset %s as GraphSnapshot: %d nodes, %d edges",
            dataset_obj.name,
            len(snapshot.nodes),
            len(snapshot.edges),
        )
        return snapshot

    if destination is None:
        suffix = _FORMAT_SUFFIX.get(format, "")
        destination = f"{dataset_obj.name}_export{suffix}" if suffix else f"{dataset_obj.name}_cogx"
        if format == "cogx_inline":
            destination = f"{dataset_obj.name}_cogx.json"
    destination = Path(destination)

    num_memories = num_tombstones = num_withdrawals = 0
    if format in _OMP_FORMATS:
        num_memories, num_tombstones, num_withdrawals = await _export_bundle(
            dataset_obj,
            user,
            nodes,
            edges,
            owners,
            destination,
            include_permissions,
            can_share,
            inline=format == "cogx_inline",
        )
    elif format == "json":
        write_json(nodes, edges, destination)
    elif format == "graphml":
        write_graphml(nodes, edges, destination)
    elif format == "cypher":
        write_cypher(nodes, edges, destination)

    logger.info(
        "Exported dataset %s: %d nodes, %d edges, %d memories, %d tombstones -> %s (%s)",
        dataset_obj.name,
        len(nodes),
        len(edges),
        num_memories,
        num_tombstones,
        destination,
        format,
    )

    return ExportResult(
        format=format,
        destination=str(destination),
        dataset_name=dataset_obj.name,
        dataset_id=str(dataset_obj.id),
        num_nodes=len(nodes),
        num_edges=len(edges),
        num_memories=num_memories,
        num_tombstones=num_tombstones,
        num_withdrawals=num_withdrawals,
    )
