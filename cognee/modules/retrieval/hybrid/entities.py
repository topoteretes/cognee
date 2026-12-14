import asyncio
from collections.abc import Sequence
from typing import Any, NamedTuple
from uuid import UUID

from cognee.infrastructure.databases.unified import EngineCapability
from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult
from cognee.modules.chunking.models.DltRow import DltRow
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.engine.models.DltColumn import DltColumn
from cognee.modules.engine.models.Entity import Entity
from cognee.modules.graph.utils.edge_distance import (
    CONTAINS_RELATIONSHIP,
    edge_distance,
    relation_text_matches,
)
from cognee.modules.graph.utils.fact_conflicts import (
    CONFLICT_ABOUT,
    CONFLICT_VALUE,
    fact_status,
    is_conflict_edge,
    is_rejected_fact,
    status_label,
    user_selected_facts,
)
from cognee.modules.ontology.models import ONTOLOGY_CLASS_CATEGORY
from cognee.modules.ontology.query_grounding import GroundedConcept
from cognee.modules.ontology.schema_alignment import REALIZES_RELATIONSHIP
from cognee.modules.retrieval.hybrid.chunks import search_collection, search_collections
from cognee.modules.retrieval.hybrid.facts import connection_edge_type_id, leading_fact_bullets
from cognee.modules.retrieval.hybrid.results import payload_matches_node_filter
from cognee.modules.retrieval.utils.node_edge_vector_search import engine_supports_id_scoring
from cognee.modules.retrieval.utils.resolved_context import drop_rejected_facts
from cognee.modules.retrieval.utils.results import (
    display_value,
    first_display_value,
    payload,
    result_id,
)
from cognee.shared.logging_utils import get_logger
from cognee.tasks.schema.models import SchemaRelationship, SchemaTable

logger = get_logger("HybridRetriever")

# The vector collection of each node type a neighbourhood edge is scored from: the types the
# entity and chunk lanes search.
NODE_VECTOR_COLLECTIONS = {
    Entity.__name__: Entity.vector_collection(),
    DltColumn.__name__: DltColumn.vector_collection(),
    SchemaTable.__name__: SchemaTable.vector_collection("name"),
    SchemaRelationship.__name__: SchemaRelationship.vector_collection("name"),
    DocumentChunk.__name__: DocumentChunk.vector_collection(),
    DltRow.__name__: DltRow.vector_collection(),
}


# An entity with more relations than this is a hub: hybrid search does not read its whole
# one-hop neighbourhood, whose cost grows with its relations, but only its type edges and
# its relations to the nodes nearest the question (``_hub_neighborhood``). Up to here a full read costs little next to the rest
# of a search. What a hub no longer shows: a relation whose other end is not among those
# nearest nodes, also when the relation's own text carries the question's words.
HUB_RELATIONS = 1_000

# A hub's relations are read toward the nodes nearest the question, in one of two ways
# (``_hub_neighborhood``).
#
# Where one statement can join the graph's edges to the stored vectors (a Postgres graph
# and pgvector in one database, ``EngineCapability.HYBRID_SEARCH``), an unscoped search
# takes the hub's own neighbours nearest the question, read from the hub's edges: of
# each scored type, as many per hub as the relation candidates the search can show
# (``facts_reach``). Each type has its own places because every chunk that mentions a
# hub is near a question about it: under one limit for all types the chunks took a
# median of 52 of a hub's 55 places. Measured locally with this statement on a
# simulated graph of 960,000 nodes with one hub of 80,000 relations, 19 questions with
# known answers: 79 right answers, median search about 230 ms; the read below gave 47
# and about 185 ms, a whole read 131 and 4.8 s. With 19,000 chunks that mention the
# hub: 76 right answers and about 310 ms; the read below gave 46 and about 210 ms.
# Taking the floor below (1,000) of each type per hub gave 80 right answers at about
# 280 ms, so the limit stays at what the search can show.
#
# Everywhere else, and for a search scoped to a node set, the nearest nodes of the whole
# dataset are taken, connected to the hub or not: of each scored collection (entities,
# chunks, and the DLT ones when they exist), twice the relation candidates the search
# can show, and never fewer than this floor, so a hub's edge bullets and the related
# facts are filled from them. 1,000 is the most a vector search serves through its
# index, so a default search reads that many. Measured locally on a simulated graph of
# 960,000 nodes and 1.15 million edges (a company with 80,000 relations, roles and
# cities with about 3,000 each), 13 questions with known answers, default answer: 321
# right answers in the context at 1,000, 299 at 200 and 298 at 500 or without the
# bound; median search 1.24 s, 0.73 s, 0.86 s and 34.5 s.
#
# Either way a node farther than these is not reached from a hub; a search that asks
# for a larger answer reads more.
HUB_NEAREST_NODES_FLOOR = 1_000


def hub_nearest_nodes(facts_reach: int | None) -> int:
    """The nodes of each scored collection a hub's relations are read to when they are
    the nearest of the whole dataset (see above).

    Without ``facts_reach`` (a caller that does not cut the fact candidates) it is the
    floor.
    """
    if facts_reach is None:
        return HUB_NEAREST_NODES_FLOOR
    return max(2 * facts_reach, HUB_NEAREST_NODES_FLOOR)


def entity_collections(include_dlt_rows: bool) -> tuple[str, ...]:
    """The entity lane's collections: entities, plus the DLT table, relationship and
    cell-value nodes when the dataset has DLT rows."""
    collections = (Entity.vector_collection(),)
    if include_dlt_rows:
        collections += (
            DltColumn.vector_collection(),
            SchemaTable.vector_collection("name"),
            SchemaRelationship.vector_collection("name"),
        )
    return collections


async def search_entities(
    vector_engine: Any,
    query: str,
    top_k: int,
    node_name: list[str] | None,
    node_name_filter_operator: str,
    query_vector: list[float],
    collections: tuple[str, ...] = entity_collections(include_dlt_rows=False),
) -> list[Any]:
    """Hits over ``collections``, or empty if the search fails (a missing
    collection is an empty channel)."""
    try:
        return await search_collections(
            vector_engine,
            collections,
            query,
            top_k,
            node_name,
            node_name_filter_operator,
            query_vector=query_vector,
        )
    except Exception as error:
        logger.warning(
            "Entity search failed; continuing without entities: %s", error, exc_info=True
        )
        return []


def pin_grounded_entities(entity_hits: list[Any], concepts: list[GroundedConcept]) -> list[Any]:
    """Put the ontology nodes a query resolved to at the head of the entity hits.

    Each grounded concept becomes an exact-score hit (0.0) carrying the payload the
    entity formatter reads (``name``, ``type``); a node the vector search already
    returned is moved up rather than duplicated. Pinned entities come first and count
    against ``entities_top_k``; ``build_entities`` drops one that has no connection in
    the graph.
    """
    pinned: list[Any] = []
    for concept in concepts:
        if concept.category == ONTOLOGY_CLASS_CATEGORY:
            concept_type = "ontology class"
        else:
            concept_type = concept.parents[0] if concept.parents else "ontology individual"
        pinned.append(
            ScoredResult(
                id=UUID(concept.node_id),
                score=0.0,
                payload={
                    "id": concept.node_id,
                    "name": concept.canonical_name,
                    "type": concept_type,
                },
            )
        )

    pinned_ids = {concept.node_id for concept in concepts}
    return pinned + [hit for hit in entity_hits if result_id(hit) not in pinned_ids]


async def build_entities(
    graph_engine: Any,
    entity_hits: list[Any],
    max_edges_per_entity: int,
    node_name: list[str] | None = None,
    node_name_filter_operator: str = "OR",
    pinned_ids: frozenset[str] | set[str] = frozenset(),
    pinned_class_ids: frozenset[str] | set[str] = frozenset(),
    *,
    vector_engine: Any,
    query: str,
    query_vector: list[float],
    facts_reach: int | None = None,
    resolutions: Sequence[dict] = (),
    unified_engine: Any = None,
) -> tuple[list[dict], list[dict]]:
    """Entities for the hits with their one-hop edges as bullets, and the related-fact candidates.

    Edges come from the graph and are ranked by ``edge_distance``: from the vectors already
    stored for their endpoints (``score_neighborhood``) and from the share of the query's
    words their own text carries, weighed over every edge read here. Within an entity, type
    edges come first, then scored edges nearest first, then edges no stored vector scores,
    in graph order.

    The fact candidates are the edges of the neighbourhood read for the hits, one bullet
    each, nearest first: the entities' own edges and the edges between their neighbours,
    which no entity lists, minus those a user decision (``resolutions``) rejected. The
    caller drops those an entity it shows already lists. With ``facts_reach`` only the
    candidates fact selection can reach are returned (``_fact_bullets``).

    A pinned entity (an ontology node the query names, ``pin_grounded_entities``) is
    dropped when it has no connection left: the dataset's graph does not hold it, and
    showing it would invent an entity and make an empty context look non-empty.

    A pinned class (``pinned_class_ids``) is read with its ``realizes`` edges only, the
    tables that realize it. Its other neighbours are every entity of its type, which a
    search that names a common class would otherwise read in full on every call.

    A hub (more than ``HUB_RELATIONS`` relations, found by ``count_relations``) is read
    with its type edges and its relations to the nodes nearest the question only
    (``_hub_neighborhood``); every other hit's neighbourhood is read whole, as one read.
    ``unified_engine`` is the stores' unified engine when the caller has one: where it
    can join the graph to the vectors, a hub is read from its own edges. None means the
    stores cannot join.
    """
    if not entity_hits:
        return [], []

    entities = [_entity_from_result(result) for result in entity_hits]
    scoped = bool(node_name)
    entity_ids = [entity["id"] for entity in entities if entity["id"]]
    if not entity_ids:
        return entities, []

    class_ids = [entity_id for entity_id in entity_ids if entity_id in pinned_class_ids]
    other_ids = [entity_id for entity_id in entity_ids if entity_id not in pinned_class_ids]
    try:
        hub_ids = await _hub_ids(graph_engine, other_ids)
        plain_ids = [entity_id for entity_id in other_ids if entity_id not in hub_ids]
        reads = []
        if plain_ids:
            reads.append(graph_engine.get_neighborhood(plain_ids, depth=1))
        if hub_ids:
            reads.append(
                _hub_neighborhood(
                    graph_engine,
                    vector_engine,
                    sorted(hub_ids),
                    query_vector,
                    facts_reach,
                    node_name,
                    node_name_filter_operator,
                    unified_engine,
                )
            )
        if class_ids:
            reads.append(
                graph_engine.get_neighborhood(
                    class_ids, depth=1, edge_types=[REALIZES_RELATIONSHIP]
                )
            )
        neighborhoods = await asyncio.gather(*reads)
        nodes = [node for read_nodes, _ in neighborhoods for node in read_nodes]
        edges = [edge for _, read_edges in neighborhoods for edge in read_edges]
        if hub_ids:
            # A hub's bounded read and a neighbour's full one can return the same edge.
            edges = list({(str(edge[0]), str(edge[1]), edge[2]): edge for edge in edges}.values())
    except Exception as error:
        logger.warning(
            "Graph neighborhood retrieval failed; returning entities without edges: %s",
            error,
            exc_info=True,
        )
        return [entity for entity in entities if entity["id"] not in pinned_ids], []

    partitioned, between_neighbours = _partition_neighborhood(entity_ids, nodes, edges)
    connections_by_entity_id = _keep_scoped_connections(
        partitioned, node_name, node_name_filter_operator, pinned_ids
    )
    between_neighbours = _between_kept_neighbours(between_neighbours, connections_by_entity_id)
    entities = [
        entity
        for entity in entities
        if entity["id"] not in pinned_ids or connections_by_entity_id.get(entity["id"])
    ]
    distances = await score_neighborhood(
        vector_engine, entity_hits, connections_by_entity_id, query_vector
    )
    every_edge = [
        triple for triples in connections_by_entity_id.values() for triple in triples
    ] + between_neighbours
    edge_bullets = _rank_edges(query, every_edge, distances)
    for entity in entities:
        connections = connections_by_entity_id.get(entity["id"], [])
        _hydrate_entity(entity, connections, scoped=scoped)
        entity["edges"] = _edge_bullets_from_connections(
            connections,
            max_edges_per_entity,
            edge_bullets,
            entity["id"] if entity["id"] in pinned_class_ids else None,
        )
    return entities, _fact_bullets(every_edge, edge_bullets, facts_reach, resolutions)


async def _hub_ids(graph_engine: Any, entity_ids: list[str]) -> set[str]:
    """The entities with more than ``HUB_RELATIONS`` relations, found by a count that
    stops just past it."""
    if not entity_ids:
        return set()
    counts = await graph_engine.count_relations(entity_ids, at_most=HUB_RELATIONS + 1)
    return {entity_id for entity_id in entity_ids if counts.get(entity_id, 0) > HUB_RELATIONS}


async def _hub_neighborhood(
    graph_engine: Any,
    vector_engine: Any,
    hub_ids: list[str],
    query_vector: list[float],
    facts_reach: int | None,
    node_name: list[str] | None,
    node_name_filter_operator: str,
    unified_engine: Any,
) -> tuple[list, list]:
    """What is read of hubs instead of their whole one-hop neighbourhood.

    Their type edges; their relations to the nodes nearest the question; and the edges
    between the neighbours that leaves, the fact candidates a full read would have
    between them.

    Where the stores can join (``EngineCapability.HYBRID_SEARCH``), the nearest nodes
    of an unscoped search are the hubs' own neighbours: ``facts_reach`` of each scored
    type per hub, read from the hub's edges by one statement each. A failure of that
    read is raised, not replaced by the read below.

    Otherwise they are the ``hub_nearest_nodes`` nodes of each scored collection nearest
    the question in the whole dataset (index searches, so the read does not grow with
    the hub or the graph). A search scoped to a node set takes the nearest nodes of that
    node set: a neighbour outside it is dropped afterwards (``_keep_scoped_connections``),
    so it must not take the place of one inside it.
    """
    hubs = set(hub_ids)
    joins = (
        unified_engine is not None
        and not node_name
        and unified_engine.has_capability(EngineCapability.HYBRID_SEARCH)
    )
    if joins:
        limit = facts_reach if facts_reach is not None else hub_nearest_nodes(None)
        found = await unified_engine.nearest_neighbors(
            hub_ids, query_vector, NODE_VECTOR_COLLECTIONS, limit
        )
        nearest = [node_id for node_id in found if node_id not in hubs]
    else:
        searches = await asyncio.gather(
            *(
                search_collection(
                    vector_engine,
                    collection,
                    None,
                    hub_nearest_nodes(facts_reach),
                    node_name,
                    node_name_filter_operator,
                    query_vector=query_vector,
                )
                for collection in sorted(set(NODE_VECTOR_COLLECTIONS.values()))
            )
        )
        nearest = list(
            dict.fromkeys(
                node_id
                for hits in searches
                for hit in hits
                if (node_id := result_id(hit)) and node_id not in hubs
            )
        )
    (type_nodes, type_edges), (nodes, edges) = await asyncio.gather(
        graph_engine.get_neighborhood(hub_ids, depth=1, edge_types=["is_a"]),
        graph_engine.get_edges_between(hub_ids, nearest),
    )
    neighbours = list(
        dict.fromkeys(str(end) for edge in edges for end in edge[:2] if str(end) not in hubs)
    )
    between_nodes, between = (
        await graph_engine.get_edges_between(neighbours, neighbours) if neighbours else ([], [])
    )
    return type_nodes + nodes + between_nodes, type_edges + edges + between


class _EdgeRanking(NamedTuple):
    """What an edge is ranked by: the query distances of nodes, by id, and the share of
    the query's words each relation text carries, by text."""

    distances: dict[str, float]
    text_matches: dict[str, float]


def _rank_edges(
    query: str, connections: list[tuple[dict, dict, dict]], distances: dict[str, float]
) -> dict[int, "_EdgeBullet | None"]:
    """The ranked edge of each connection, by the connection's ``id``; None for a
    connection that shows no bullet (a review edge, no text, a rejected fact).

    An edge two matched entities share is one connection in both their lists, so each
    edge is read once. Its words are weighed over every relation text among
    ``connections`` (``relation_text_matches``).
    """
    texts: dict[int, str | None] = {}
    for connection in connections:
        if id(connection) not in texts:
            source, edge, target = connection
            texts[id(connection)] = _relation_text(source, edge, target)
    distinct = list(dict.fromkeys(text for text in texts.values() if text))
    ranking = _EdgeRanking(distances, dict(zip(distinct, relation_text_matches(query, distinct))))
    ranked: dict[int, _EdgeBullet | None] = {}
    for connection in connections:
        key = id(connection)
        if key in ranked:
            continue
        unpacked = _unpack_connection(connection)
        text = texts[key]
        if (
            unpacked is None
            or not text
            or is_conflict_edge(unpacked[1].get("relationship_name") or "")
        ):
            ranked[key] = None
            continue
        ranked[key] = _edge_bullet(*unpacked, text, ranking)
    return ranked


def _between_kept_neighbours(
    between_neighbours: list[tuple[dict, dict, dict]],
    connections_by_entity_id: dict[str, list[tuple[dict, dict, dict]]],
) -> list[tuple[dict, dict, dict]]:
    """The edges between two neighbours that the entities' kept connections still reach."""
    kept = {
        display_value(node.get("id"))
        for triples in connections_by_entity_id.values()
        for source, _edge, target in triples
        for node in (source, target)
    }
    return [
        triple
        for triple in between_neighbours
        if display_value(triple[0].get("id")) in kept and display_value(triple[2].get("id")) in kept
    ]


async def score_neighborhood(
    vector_engine: Any,
    entity_hits: list[Any],
    connections_by_entity_id: dict[str, list[tuple[dict, dict, dict]]],
    query_vector: list[float],
) -> dict[str, float]:
    """Query distance of the entities and of every scorable neighbour, by node id.

    The entity hits bring their search distance. Neighbours of a type in
    ``NODE_VECTOR_COLLECTIONS`` are scored by id against the vectors already stored; nothing
    is embedded. A neighbour without a stored vector is left out (its edges rank unscored)
    and logged. A vector store that cannot score by id leaves every neighbour out, and so
    does a failed scoring call, which is logged.
    """
    distances = {
        hit_id: float(score)
        for hit in entity_hits
        if (hit_id := result_id(hit)) and (score := getattr(hit, "score", None)) is not None
    }
    ids_by_collection: dict[str, set[str]] = {}
    for triples in connections_by_entity_id.values():
        for source, _edge, target in triples:
            for node in (source, target):
                node_id = display_value(node.get("id"))
                collection = NODE_VECTOR_COLLECTIONS.get(display_value(node.get("type")) or "")
                if node_id and collection and node_id not in distances:
                    ids_by_collection.setdefault(collection, set()).add(node_id)
    if not ids_by_collection:
        return distances
    if not engine_supports_id_scoring(vector_engine):
        logger.debug("Vector store cannot score by id; neighbourhood edges are ranked unscored")
        return distances

    collections = sorted(ids_by_collection)
    try:
        scored = await asyncio.gather(
            *(
                vector_engine.score_by_ids(
                    collection_name=collection,
                    data_point_ids=sorted(ids_by_collection[collection]),
                    query_vector=query_vector,
                )
                for collection in collections
            )
        )
    except Exception as error:
        logger.warning(
            "Scoring the neighbourhood failed; its edges are ranked unscored: %s",
            error,
            exc_info=True,
        )
        return distances

    for collection, hits in zip(collections, scored):
        found = {str(hit.id): float(hit.score) for hit in hits}
        distances.update(found)
        missing = ids_by_collection[collection] - found.keys()
        if missing:
            logger.warning(
                "%d connected node(s) have no vector in %s; their edges are ranked unscored",
                len(missing),
                collection,
            )
    return distances


def _hydrate_entity(
    entity: dict, connections: list[tuple[dict, dict, dict]], *, scoped: bool
) -> None:
    """Fill the fields the one-hop neighborhood supplies: type and conflicts."""
    entity["type"] = _type_from_connections(entity["id"], entity["type"], connections)
    # A node-name-scoped search answers about the named nodes. Conflict
    # explanations belong to the whole-graph answer.
    if scoped:
        return
    conflicts = _conflict_explanations(connections)
    if conflicts:
        entity["conflicts"] = conflicts


def _type_from_connections(
    entity_id: str, current_type: Any, connections: list[tuple[dict, dict, dict]]
) -> Any:
    """The last ``is_a`` target that names a type; an unnamed one keeps what we had."""
    for source, edge, target in connections:
        if _is_type_relationship(edge["relationship_name"]) and str(source.get("id")) == entity_id:
            current_type = display_value(target.get("name")) or current_type
    return current_type


def _conflict_explanations(connections: list[tuple[dict, dict, dict]]) -> list[str]:
    """Explanations from the FactConflict nodes attached to this entity."""
    texts = {
        display_value(source.get("text"))
        for source, edge, _ in connections
        if edge["relationship_name"] in {CONFLICT_ABOUT, CONFLICT_VALUE}
        and source.get("type") == "FactConflict"
    }
    texts.update(
        text
        for _, edge, _ in connections
        for text in user_selected_facts(edge.get("properties") or {})
    )
    return sorted(text for text in texts if text)


def _partition_neighborhood(
    entity_ids: list[str], nodes: list[Any], edges: list[Any]
) -> tuple[dict[str, list[tuple[dict, dict, dict]]], list[tuple[dict, dict, dict]]]:
    """Rebuild per-entity (source, edge, target) connection triples from the flat one-hop
    subgraph returned by get_neighborhood, and the edges between two neighbours apart."""
    nodes_by_id = {}
    for node in nodes or []:
        if isinstance(node, (list, tuple)) and len(node) == 2 and isinstance(node[1], dict):
            nodes_by_id[str(node[0])] = {"id": str(node[0]), **node[1]}

    connections = {entity_id: [] for entity_id in entity_ids}
    between_neighbours = []
    for edge in edges or []:
        if not isinstance(edge, (list, tuple)) or len(edge) < 3:
            continue
        source_id, target_id = str(edge[0]), str(edge[1])
        properties = edge[3] if len(edge) > 3 and isinstance(edge[3], dict) else {}
        triple = (
            nodes_by_id.get(source_id, {"id": source_id}),
            {"relationship_name": edge[2], "properties": properties},
            nodes_by_id.get(target_id, {"id": target_id}),
        )
        if source_id in connections:
            connections[source_id].append(triple)
        if target_id in connections and target_id != source_id:
            connections[target_id].append(triple)
        if source_id not in connections and target_id not in connections:
            between_neighbours.append(triple)
    return connections, between_neighbours


def _keep_scoped_connections(
    connections_by_entity_id: dict[str, list[tuple[dict, dict, dict]]],
    node_name: list[str] | None,
    node_name_filter_operator: str,
    pinned_ids: frozenset[str] | set[str],
) -> dict[str, list[tuple[dict, dict, dict]]]:
    """Drop 1-hop neighbours that are not in the requested node set.

    A vector hit's ``is_a`` type edges stay: the hit passed the filter itself, and
    EntityType nodes usually have no ``belongs_to_set``. A pinned entity did not pass
    it, so every one of its neighbours must be in the node set. Unscoped searches are
    unchanged.
    """
    if not node_name:
        return connections_by_entity_id
    return {
        entity_id: [
            triple
            for triple in triples
            if _connection_in_scope(
                entity_id, triple, node_name, node_name_filter_operator, entity_id in pinned_ids
            )
        ]
        for entity_id, triples in connections_by_entity_id.items()
    }


def _connection_in_scope(
    entity_id: str,
    triple: tuple[dict, dict, dict],
    node_name: list[str],
    node_name_filter_operator: str,
    pinned: bool,
) -> bool:
    source, edge, target = triple
    if not pinned and _is_type_relationship(display_value(edge.get("relationship_name"))):
        return True
    neighbor = target if display_value(source.get("id")) == entity_id else source
    return payload_matches_node_filter(neighbor, node_name, node_name_filter_operator)


def format_entities(entities: list[dict]) -> str:
    blocks = []
    for entity in entities or []:
        block = _format_entity(entity)
        if block:
            blocks.append(block)
    if not blocks:
        return ""
    return "## Relevant entities\n" + "\n\n".join(blocks)


def _entity_from_result(result: Any) -> dict:
    result_payload = payload(result)
    entity_id = result_id(result) or ""
    # No description: each chunk that names the entity overwrites it, and each
    # chunk's own description of the entity is on its "contains" edge.
    return {
        "id": entity_id,
        "name": first_display_value(
            result_payload.get("name"), result_payload.get("text"), entity_id
        )
        or "",
        "type": _entity_type(result_payload),
        "edges": [],
    }


def _format_entity(entity: dict) -> str:
    name = display_value(entity.get("name"))
    if not name:
        return ""

    entity_type = _entity_type(entity)
    header = f"### {name} ({entity_type})" if entity_type else f"### {name}"

    lines = [header]

    for edge in entity.get("edges", []):
        edge_text = display_value(edge.get("text"))
        if edge_text:
            lines.append(f"- {edge_text}")

    return "\n".join(lines)


def _entity_type(result_payload: dict) -> str | None:
    for value in (result_payload.get("is_a"), result_payload.get("type")):
        entity_type = display_value(value)
        if entity_type and entity_type not in {"IndexSchema"}:
            return entity_type
    return None


def _edge_bullets_from_connections(
    connections: list[Any],
    max_edges: int,
    edge_bullets: dict[int, "_EdgeBullet | None"],
    pinned_class_id: str | None = None,
) -> list[dict]:
    if max_edges <= 0:
        return []

    ranked = _deduplicated_bullets(connections, edge_bullets)
    ranked.sort(key=lambda edge_bullet: _edge_sort_key(edge_bullet, pinned_class_id))
    # One chunk mention per text: every chunk that mentions an entity has a contains edge
    # with the same text ("Document chunk mentions <name>: <description>"), and repeating it
    # would fill the window with one fact. The nearest of them is kept. Other relations are
    # kept even when they share a text: they name different nodes.
    selected = []
    shown_mentions = set()
    for edge_bullet in ranked:
        if edge_bullet.relationship == CONTAINS_RELATIONSHIP:
            if edge_bullet.text in shown_mentions:
                continue
            shown_mentions.add(edge_bullet.text)
        selected.append(edge_bullet)
        if len(selected) == max_edges:
            break
    # Inside the window a superseded fact sinks below the ones that still hold.
    # The sort is stable, so everything else keeps the rank order above.
    selected.sort(key=lambda edge_bullet: edge_bullet.superseded)
    return [edge_bullet.bullet() for edge_bullet in selected]


def _fact_bullets(
    connections: list[tuple[dict, dict, dict]],
    edge_bullets: dict[int, "_EdgeBullet | None"],
    reach: int | None,
    resolutions: Sequence[dict],
) -> list[dict]:
    """Every edge of ``connections`` once, nearest to the query first, unscored last, minus
    those a user decision rejected; with ``reach``, only as far as fact selection can go.

    Fact selection (``select_facts``) takes candidates in this order and skips a short
    text, an id it already took and the ids the shown entities list as edges. So it never
    passes the ``reach``-th candidate with a long enough text and an id no earlier such
    candidate has, when ``reach`` is its budget plus the most edge ids the shown entities
    can list (``leading_fact_bullets``); the bullets after it are not built.
    """
    ranked = _deduplicated_bullets(connections, edge_bullets)
    ranked.sort(key=_distance_key)
    bullets = drop_rejected_facts((edge_bullet.bullet() for edge_bullet in ranked), resolutions)
    if reach is None:
        return list(bullets)
    return leading_fact_bullets(bullets, reach)


def _deduplicated_bullets(
    connections: Any, edge_bullets: dict[int, "_EdgeBullet | None"]
) -> list["_EdgeBullet"]:
    """One bullet per distinct connection (``_rank_edges``), in the given order; review
    edges and edges without a bullet left out."""
    bullets: list[_EdgeBullet] = []
    seen_keys = set()
    seen_texts = set()
    for connection in connections or []:
        edge_bullet = edge_bullets.get(id(connection))
        if not edge_bullet:
            continue

        dedupe_key = edge_bullet.dedupe_key()
        if dedupe_key and dedupe_key in seen_keys:
            continue
        if not dedupe_key and edge_bullet.text in seen_texts:
            continue

        if dedupe_key:
            seen_keys.add(dedupe_key)
        else:
            seen_texts.add(edge_bullet.text)
        bullets.append(edge_bullet)
    return bullets


def _distance_key(edge_bullet: "_EdgeBullet") -> tuple[int, float]:
    """Scored edges first, nearest first; unscored edges after them, in their given order."""
    if edge_bullet.distance is None:
        return (1, 0.0)
    return (0, edge_bullet.distance)


def _edge_sort_key(
    edge_bullet: "_EdgeBullet", pinned_class_id: str | None = None
) -> tuple[int, float, int]:
    """Type edges first, then edges by query distance, then unscored edges in graph order.

    For a pinned class (``pinned_class_id``) the ``is_a`` edges pointing into it come
    last: they are its members, which say the least about the class. Within each group
    an edge from an authoritative source (a ``realizes`` edge stamped ``authoritative``
    by schema alignment) sorts before the others, so when several tables realize one
    concept the system of record survives the edge cap.
    """
    authority = 0 if edge_bullet.authoritative else 1
    if _is_type_edge({"relationship": edge_bullet.relationship, "text": edge_bullet.text}):
        source_id = display_value(edge_bullet.source.get("id"))
        is_member = pinned_class_id is not None and source_id != pinned_class_id
        return (3 if is_member else 0, 0.0, authority)
    group, distance = _distance_key(edge_bullet)
    return (1 + group, distance, authority)


def _unpack_connection(connection: Any) -> tuple[dict, dict, dict] | None:
    if not isinstance(connection, (list, tuple)) or len(connection) != 3:
        return None
    source, edge, target = connection
    if not isinstance(source, dict) or not isinstance(edge, dict) or not isinstance(target, dict):
        return None
    return source, edge, target


class _EdgeBullet(NamedTuple):
    """An edge with its shown text and the signals it is ranked by.

    The bullet itself (``bullet``) is built only for the edges a caller keeps: a hub's
    neighbourhood holds many more edges than reach the context.
    """

    source: dict
    edge: dict
    target: dict
    text: str
    relationship: str | None
    authoritative: bool
    superseded: bool
    distance: float | None

    def dedupe_key(self) -> tuple[str, str, str] | None:
        """(source id, relationship, target id), the key ``_edge_dedupe_key`` gives its bullet."""
        source_id = display_value(self.source.get("id"))
        target_id = display_value(self.target.get("id"))
        if source_id and self.relationship and target_id:
            return source_id, self.relationship, target_id
        return None

    def bullet(self) -> dict:
        properties = self.edge.get("properties") or {}
        return {
            "text": self.text,
            "source": _node_label(self.source),
            "target": _node_label(self.target),
            "source_id": display_value(self.source.get("id")),
            "relationship": self.relationship,
            "target_id": display_value(self.target.get("id")),
            "edge_type_id": connection_edge_type_id(self.edge),
            "edge_object_id": display_value(properties.get("edge_object_id")),
            "authoritative": self.authoritative,
        }


def _relation_text(source: dict, edge: dict, target: dict) -> str | None:
    """The text an edge is shown and matched by: its own, or one made from its ends."""
    text = first_display_value(edge.get("edge_text"), _nested_edge_text(edge))
    source_label = _node_label(source)
    relationship = display_value(edge.get("relationship_name"))
    target_label = _node_label(target)
    if not text and source_label and relationship and target_label:
        text = f"{source_label} -- {relationship} -- {target_label}"
    return text


def _edge_bullet(
    source: dict, edge: dict, target: dict, text: str, ranking: _EdgeRanking
) -> _EdgeBullet | None:
    """The ranked edge of a connection whose relation text is ``text``; None for a fact a
    user decision rejected."""
    relationship = display_value(edge.get("relationship_name"))
    text_match = ranking.text_matches[text]
    properties = edge.get("properties") or {}
    if is_rejected_fact(properties):
        return None
    label = status_label(properties)
    if label:
        text = f"{text} {label}"

    authoritative = bool(properties.get("authoritative"))
    owner = display_value(properties.get("owner"))
    qualifiers = ["authoritative source"] if authoritative else []
    if owner:
        qualifiers.append(f"owner: {owner}")
    if qualifiers:
        text = f"{text} ({', '.join(qualifiers)})"

    return _EdgeBullet(
        source,
        edge,
        target,
        text,
        relationship,
        authoritative,
        fact_status(properties) == "superseded",
        edge_distance(
            # A chunk's contains edge is ranked like any other edge here (the mean of its
            # ends), not by the chunk's distance: every chunk about the entity is near a
            # question about it, so the chunk's distance would rank those mentions above
            # the entity's own relations. The facts are ordered by this distance too, so
            # a relation goes before a mention there as well.
            None if relationship == CONTAINS_RELATIONSHIP else relationship,
            display_value(source.get("type")),
            ranking.distances.get(display_value(source.get("id")) or ""),
            ranking.distances.get(display_value(target.get("id")) or ""),
            text_match,
        ),
    )


def _edge_dedupe_key(edge: dict) -> tuple[str, str, str] | None:
    source_id = display_value(edge.get("source_id"))
    relationship = display_value(edge.get("relationship"))
    target_id = display_value(edge.get("target_id"))
    if source_id and relationship and target_id:
        return source_id, relationship, target_id
    return None


def _is_type_relationship(relationship: str | None) -> bool:
    if not relationship:
        return False
    normalized = relationship.lower().replace("_", " ").replace("-", " ").strip()
    return normalized == "is a"


def _is_type_edge(edge: dict) -> bool:
    if _is_type_relationship(display_value(edge.get("relationship"))):
        return True
    text = display_value(edge.get("text"))
    return bool(text and " is a " in f" {text.lower()} ")


def _nested_edge_text(edge: dict) -> str | None:
    properties = edge.get("properties")
    if not isinstance(properties, dict):
        return None
    return display_value(properties.get("edge_text"))


def _node_label(node: dict) -> str | None:
    return first_display_value(node.get("name"), node.get("id"))
