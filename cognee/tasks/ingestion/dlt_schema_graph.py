"""Shared emitter for DLT schema graph structure.

Builds and persists SchemaTable/SchemaRelationship nodes, SchemaColumn anchors
(``is_column_of`` their table, ``has_value`` each of their values) and row-level
edges for DLT-sourced relational data. Used by both extract_dlt_source_edges
(the manifest pipeline).
"""

import json
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional
from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.infrastructure.databases.provenance import (
    graph_provenance_write_kwargs,
    make_chunk_source_ref_key,
    parse_source_ref_key,
)
from cognee.modules.engine.models import DltColumn
from cognee.modules.engine.utils.timestamp_from_text import timestamp_from_text
from cognee.modules.ontology.base_ontology_resolver import BaseOntologyResolver
from cognee.modules.ontology.schema_alignment import align_tables_with_ontology
from cognee.shared.logging_utils import get_logger
from cognee.tasks.schema.models import SchemaColumn, SchemaRelationship, SchemaTable
from cognee.tasks.storage.index_data_points import index_data_points

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("dlt_schema_graph")


def _table_node_id(table_name: str, scope: str = ""):
    """Deterministic node id for a DLT SchemaTable, shared by nodes and edges.

    ``scope`` is the source document the table came from, so two sources with a
    table of one name get a table node each instead of overwriting one.
    """
    return uuid5(NAMESPACE_OID, name=f"dlt:{scope}:{table_name}" if scope else f"dlt:{table_name}")


def column_value_node_id(table_name: str, column: str, value) -> UUID:
    """Deterministic node id of the value one column of one table holds. It names no
    source: two sources that stage a table of one name share the node of a value both hold,
    each owning it."""
    return uuid5(NAMESPACE_OID, name=f"dlt:colval:{table_name}:{column}:{value}")


async def _add_edges_with_their_owners(
    graph_engine, edges: list, row_ids: set[str], provenance_kwargs: dict
) -> None:
    """Write edges, each owned by the row it starts at or, for any other edge, the source.

    A row owns its node (``chunk_ownership``) and what starts at it: its edge to its table,
    its foreign-key edges and its edges to value and time nodes. They go when the row
    does, and nothing else of the source is touched. Tables, columns, value and time nodes
    stay the source's, so a value many rows share carries one owner, not one per row.
    """
    source_ref_key = provenance_kwargs["source_ref_key"]
    if source_ref_key is None:
        # The graph keeps no ownership in it (a ledger graph): written as before.
        await graph_engine.add_edges(edges, **provenance_kwargs)
        return

    source = parse_source_ref_key(source_ref_key)

    def owner(edge) -> str:
        start = str(edge[0])
        if start not in row_ids:
            return source_ref_key
        return make_chunk_source_ref_key(source.dataset_id, source.data_id, UUID(start))

    run_id = provenance_kwargs["pipeline_run_id"]
    if getattr(graph_engine, "supports_per_row_source_refs", False):
        owners = {(str(edge[0]), str(edge[1]), str(edge[2])): owner(edge) for edge in edges}
        await graph_engine.add_edges(edges, source_ref_key=owners, pipeline_run_id=run_id)
        return
    by_owner: dict[str, list] = {}
    for edge in edges:
        by_owner.setdefault(owner(edge), []).append(edge)
    for key, owned in by_owner.items():
        await graph_engine.add_edges(owned, source_ref_key=key, pipeline_run_id=run_id)


def _column_node_id(table_name: str, column: str, scope: str = "") -> UUID:
    return column_node_id_of_table(_table_node_id(table_name, scope), column)


def column_node_id_of_table(table_node_id, column: str) -> UUID:
    """The node of one column of the table whose node is ``table_node_id``."""
    return uuid5(NAMESPACE_OID, name=f"dlt:column:{table_node_id}:{column}")


def relationship_node_id(
    table_name: str, column: str, ref_table: str, ref_column: str, scope: str = ""
) -> UUID:
    """The node of one foreign key of a table, scoped to its source document like the
    table (``_table_node_id``)."""
    name = f"{table_name}:{column}->{ref_table}:{ref_column}"
    return uuid5(NAMESPACE_OID, name=f"dlt:{scope}:{name}" if scope else f"dlt:{name}")


# The edge from a row to its table. It is the last thing written for a row, after its
# node, its vector and every other edge of the batch it is written in, so a row that has
# it was written whole (``purge_stale_dlt_source_artifacts`` skips only such rows).
ROW_OF_TABLE_EDGE = "is_row_of"


async def emit_dlt_schema_graph(
    tables: dict,
    row_records: list[dict],
    ctx: Optional["PipelineContext"] = None,
    emitted_value_node_ids: set | None = None,
    emitted_column_node_ids: set | None = None,
    emitted_has_value_edges: set | None = None,
    ontology_resolver: BaseOntologyResolver | None = None,
    authoritative_sources: dict[str, str | None] | None = None,
) -> None:
    """Build and persist the DLT schema graph for the given tables and rows.

    Args:
        tables: {key: {"schema_info", "foreign_keys", "primary_key", "row_count"}}, each
            optionally with "name" (the table name, else the key), "scope" (its
            source document id, see ``_table_node_id``; the table gets an
            ``is_table_of`` edge to that document) and "source_label" (the database
            it was read from, named in its description)
        row_records: [{"source_id": str, "table_name": str, "scope": str, "fk_references": [...],
            "column_values": {column: value}, "timestamps": {column: str}}] —
            column_values produces one shared ColumnValue node
            per unique (table, column, value) with a column-named edge from the
            row, so rows sharing a value connect through the same node.
            timestamps is optional too: each normalized time string (see
            ``dlt_temporal``) becomes a column-named edge from the row to the
            ``Timestamp`` node for that instant — the same node LLM-extracted
            dates resolve to — which is what temporal search anchors on.
            ``fk_only`` marks a row an earlier batch wrote: only its FK edges
            are emitted.
        ctx: optional pipeline context for provenance/ledger registration.
        emitted_value_node_ids: set shared across batches of one pipeline run
            (mirrors ``emitted_schema_docs``). Value nodes already in the set
            are not re-persisted or re-embedded — only their row edges are
            emitted — so each unique value costs one embedding per run instead
            of one per batch.
        emitted_column_node_ids: same run-scoped bookkeeping for SchemaColumn
            anchors. Each column with materialized values has a ``table:column``
            name, an ``is_column_of`` edge to its source-scoped table, and
            ``has_value`` edges to every emitted DltColumn or Timestamp value.
        emitted_has_value_edges: same run-scoped bookkeeping for ``has_value``
            edges, keyed ``(column_id, value_id, "has_value")``, so a value that
            recurs in later batches does not write its column edge again.
        ontology_resolver: the ontology each table name is aligned with (see
            ``schema_alignment``); None writes no ``realizes`` edges. The environment
            is not read here: the caller resolves both ontology arguments.
        authoritative_sources: table name to owner, stamped on ``realizes`` edges.

    Creates SchemaTable nodes (deterministic uuid5 ids, so re-emitting is an
    idempotent upsert), SchemaRelationship nodes with has_foreign_key /
    references_table edges, SchemaColumn nodes with is_column_of / has_value
    edges, is_row_of edges from each row to its table node, and FK-based edges
    between rows from fk_references.

    On a ledger graph the writes are registered in the relational rollback
    ledger; on a graph-provenance graph they are stamped in-graph instead
    (mirrors add_data_points — no dual tracking).
    """
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine

    if not tables and not row_records:
        return

    graph_engine = await get_graph_engine()
    provenance_kwargs = await graph_provenance_write_kwargs(graph_engine, ctx)

    schema_nodes = []
    schema_edges = []
    fk_row_edges = []
    row_table_edges = []  # each row's edge to its table, written last
    seen_row_edges = set()
    fk_defs_seen = set()  # (scope, table, column, ref_table, ref_column) for dedup
    column_value_nodes = {}  # node id -> ColumnValue, deduped across rows
    column_nodes = {}
    timestamp_nodes = {}  # node id -> Timestamp, deduped across rows and columns
    has_value_edge_keys = set()  # has_value edges written by this call

    def link_column_value(table_name: str, column: str, scope: str, value_id: UUID) -> None:
        column_id = _column_node_id(table_name, column, scope)
        already_persisted = (
            emitted_column_node_ids is not None and column_id in emitted_column_node_ids
        )
        if not already_persisted and column_id not in column_nodes:
            column_nodes[column_id] = SchemaColumn(
                id=column_id,
                name=f"{table_name}:{column}",
                table_name=table_name,
                column_name=column,
                description=f"Column '{column}' in DLT-ingested table '{table_name}'.",
            )
            table_id = _table_node_id(table_name, scope)
            schema_edges.append(
                (
                    column_id,
                    table_id,
                    "is_column_of",
                    {
                        "source_node_id": str(column_id),
                        "target_node_id": str(table_id),
                        "relationship_name": "is_column_of",
                    },
                )
            )
        edge_key = (str(column_id), str(value_id), "has_value")
        already_linked = emitted_has_value_edges is not None and edge_key in emitted_has_value_edges
        if not already_linked and edge_key not in seen_row_edges:
            seen_row_edges.add(edge_key)
            has_value_edge_keys.add(edge_key)
            schema_edges.append(
                (
                    column_id,
                    value_id,
                    "has_value",
                    {
                        "source_node_id": str(column_id),
                        "target_node_id": str(value_id),
                        "relationship_name": "has_value",
                    },
                )
            )

    # SchemaTable nodes for each source table
    table_node_ids = {}
    # The names the ontology alignment matches authoritative sources against: qualified
    # by the source's database when it names one ("crm.customers"), so two sources'
    # tables of one name can be told apart.
    aligned_table_names = {}
    for table_key, table_meta in tables.items():
        table_name = table_meta.get("name", table_key)
        scope = table_meta.get("scope", "")
        source_label = table_meta.get("source_label")
        schema_info = table_meta["schema_info"]
        columns_str = (
            json.dumps(schema_info, default=str) if isinstance(schema_info, (list, dict)) else "[]"
        )
        fk_str = json.dumps(table_meta["foreign_keys"], default=str)

        table_node = SchemaTable(
            id=_table_node_id(table_name, scope),
            name=table_name,
            columns=columns_str,
            primary_key=table_meta["primary_key"],
            foreign_keys=fk_str,
            sample_rows="[]",
            row_count_estimate=table_meta["row_count"],
            description=(
                f"Relational table '{table_name}'"
                + (f" from {source_label}" if source_label else "")
                + f" with {table_meta['row_count']} rows, loaded through dlt."
            ),
        )
        schema_nodes.append(table_node)
        table_node_ids[(scope, table_name)] = table_node.id
        aligned_table_names[table_node.id] = (
            f"{source_label}.{table_name}" if source_label else table_name
        )
        # The table belongs to the source document (the database) it was read from.
        if scope:
            schema_edges.append(
                (
                    table_node.id,
                    UUID(scope),
                    "is_table_of",
                    {
                        "source_node_id": str(table_node.id),
                        "target_node_id": scope,
                        "relationship_name": "is_table_of",
                    },
                )
            )

    # Business-to-technical mapping: with an ontology configured, each table node
    # realizes the ontology class its name is the key of (see schema_alignment).
    entity_types, alignment_edges = align_tables_with_ontology(
        aligned_table_names, ontology_resolver, authoritative_sources
    )
    schema_nodes.extend(entity_types)
    schema_edges.extend(alignment_edges)

    # SchemaRelationship nodes for each FK definition
    relationship_count = 0
    for table_key, table_meta in tables.items():
        table_name = table_meta.get("name", table_key)
        scope = table_meta.get("scope", "")
        for fk in table_meta["foreign_keys"]:
            fk_col = fk.get("column", "")
            ref_table = fk.get("ref_table", "")
            ref_col = fk.get("ref_column", "")

            if not fk_col or not ref_table:
                continue

            fk_key = (scope, table_name, fk_col, ref_table, ref_col)
            if fk_key in fk_defs_seen:
                continue
            fk_defs_seen.add(fk_key)

            rel_name = f"{table_name}:{fk_col}->{ref_table}:{ref_col}"
            relationship = SchemaRelationship(
                id=relationship_node_id(table_name, fk_col, ref_table, ref_col, scope),
                name=rel_name,
                source_table=table_name,
                target_table=ref_table,
                relationship_type="foreign_key",
                source_column=fk_col,
                target_column=ref_col,
                description=(f"Foreign key: {table_name}.{fk_col} -> {ref_table}.{ref_col}"),
            )
            schema_nodes.append(relationship)
            relationship_count += 1

            source_table_id = table_node_ids.get((scope, table_name))
            target_table_id = table_node_ids.get((scope, ref_table))

            # Edge tuples carry UUID node ids (slots 0/1), matching the
            # get_graph_from_model contract that upsert_edges relies on;
            # the JSON attributes keep string copies.
            if source_table_id:
                schema_edges.append(
                    (
                        source_table_id,
                        relationship.id,
                        "has_foreign_key",
                        {
                            "source_node_id": str(source_table_id),
                            "target_node_id": str(relationship.id),
                            "relationship_name": "has_foreign_key",
                        },
                    )
                )
            if target_table_id:
                schema_edges.append(
                    (
                        relationship.id,
                        target_table_id,
                        "references_table",
                        {
                            "source_node_id": str(relationship.id),
                            "target_node_id": str(target_table_id),
                            "relationship_name": "references_table",
                        },
                    )
                )

    # Row-level edges: is_row_of to the table node, plus FK edges between rows.
    # Tuple slots 0/1 carry UUIDs (see the schema-edge comment above); dedup
    # keys and JSON attributes use their string forms.
    for record in row_records:
        source_id = record["source_id"]
        source_uuid = UUID(source_id)
        table_name = record.get("table_name", "")

        # Table node ids are deterministic, so the edge target is valid even
        # when the table node was emitted by an earlier batch (tables omitted).
        if table_name and not record.get("fk_only"):
            table_node_id = _table_node_id(table_name, record.get("scope", ""))
            row_table_edges.append(
                (
                    source_uuid,
                    table_node_id,
                    ROW_OF_TABLE_EDGE,
                    {
                        "source_node_id": source_id,
                        "target_node_id": str(table_node_id),
                        "relationship_name": ROW_OF_TABLE_EDGE,
                    },
                )
            )

        for ref in record.get("fk_references", []):
            target_node_id = ref.get("target_node_id")
            relationship_name = ref.get("relationship_name", "references")

            if not target_node_id:
                continue

            edge_key = (source_id, target_node_id, relationship_name)
            if edge_key in seen_row_edges:
                continue
            seen_row_edges.add(edge_key)

            fk_row_edges.append(
                (
                    source_uuid,
                    UUID(target_node_id),
                    relationship_name,
                    {
                        "source_node_id": source_id,
                        "target_node_id": target_node_id,
                        "relationship_name": relationship_name,
                        "edge_text": relationship_name.replace("_", " "),
                        "source_table": table_name,
                        "target_table": ref.get("target_table", ""),
                        "fk_column": ref.get("column", ""),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            )

        # Cell-level nodes: one shared ColumnValue node per unique
        # (table, column, value), edge named after the column. Deterministic
        # ids make rows sharing a value connect through the same node. A node
        # already persisted by an earlier batch of this run (tracked in
        # emitted_value_node_ids) is skipped — its edge below is still emitted.
        for column, value in record.get("column_values", {}).items():
            value_node_id = column_value_node_id(table_name, column, value)
            link_column_value(table_name, column, record.get("scope", ""), value_node_id)
            already_persisted = (
                emitted_value_node_ids is not None and value_node_id in emitted_value_node_ids
            )
            if not already_persisted and value_node_id not in column_value_nodes:
                column_value_nodes[value_node_id] = DltColumn(
                    id=value_node_id,
                    name=f"{table_name}:{column}:{value}",
                    properties=f"{column} {value} {table_name}",
                    description=(
                        f"Value '{value}' of column '{column}' "
                        f"in DLT-ingested table '{table_name}'."
                    ),
                )

            edge_key = (source_id, str(value_node_id), column)
            if edge_key in seen_row_edges:
                continue
            seen_row_edges.add(edge_key)
            fk_row_edges.append(
                (
                    source_uuid,
                    value_node_id,
                    column,
                    {
                        "source_node_id": source_id,
                        "target_node_id": str(value_node_id),
                        "relationship_name": column,
                        "edge_text": f"{column} {value}",
                        "source_table": table_name,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            )

        # Temporal cells: an edge named after the column into the Timestamp for
        # the instant the cell states. Timestamps are not embedded (no index
        # fields) and MERGE on their deterministic id, so re-adding one an
        # earlier batch wrote is a no-op — no cross-batch bookkeeping needed.
        for column, timestamp_str in record.get("timestamps", {}).items():
            timestamp = timestamp_from_text(timestamp_str)
            if timestamp is None:
                continue
            timestamp_nodes.setdefault(timestamp.id, timestamp)
            link_column_value(table_name, column, record.get("scope", ""), timestamp.id)
            edge_key = (source_id, str(timestamp.id), column)
            if edge_key in seen_row_edges:
                continue
            seen_row_edges.add(edge_key)
            fk_row_edges.append(
                (
                    source_uuid,
                    timestamp.id,
                    column,
                    {
                        "source_node_id": source_id,
                        "target_node_id": str(timestamp.id),
                        "relationship_name": column,
                        "edge_text": f"{column} {timestamp.timestamp_str}",
                        "source_table": table_name,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
            )

    # Persist to graph
    nodes_to_add = (
        schema_nodes
        + list(column_nodes.values())
        + list(column_value_nodes.values())
        + list(timestamp_nodes.values())
    )
    if nodes_to_add:
        await graph_engine.add_nodes(nodes_to_add, **provenance_kwargs)
        await index_data_points(nodes_to_add)
        logger.info(
            "Added %d nodes to graph (%d tables, %d relationships, %d columns, %d column values, "
            "%d timestamps).",
            len(nodes_to_add),
            len(table_node_ids),
            relationship_count,
            len(column_nodes),
            len(column_value_nodes),
            len(timestamp_nodes),
        )

    # Mark value nodes as persisted only after the graph/vector writes above
    # succeeded, so a failed batch cannot cause later batches to skip them.
    if emitted_value_node_ids is not None:
        emitted_value_node_ids.update(column_value_nodes.keys())

    all_edges = schema_edges + fk_row_edges + row_table_edges
    stamped_in_graph = provenance_kwargs["source_ref_key"] is not None
    row_ids = {record["source_id"] for record in row_records}
    # Where rows own their output, each row's edge to its table goes in a write of its
    # own after every other edge: a run that stops before it leaves the row without it,
    # and the next run writes the row again instead of taking it for written. A graph
    # that keeps no ownership in it rebuilds a changed source whole, so there the edges
    # go in one write as before.
    edge_writes = (
        [schema_edges + fk_row_edges, row_table_edges] if stamped_in_graph else [all_edges]
    )
    for edges in edge_writes:
        if edges:
            await _add_edges_with_their_owners(graph_engine, edges, row_ids, provenance_kwargs)
    if all_edges:
        logger.info(
            "Added %d edges to graph (%d schema edges, %d FK row edges, %d row-of-table edges).",
            len(all_edges),
            len(schema_edges),
            len(fk_row_edges),
            len(row_table_edges),
        )

    # Register the schema nodes and FK edges in the relational rollback ledger
    # so the cognify rollback handler can find and remove them on failure or
    # startup recovery. When the writes were stamped in-graph, provenance lives
    # in the graph and the ledger is skipped (mirrors add_data_points — no dual
    # tracking). Skipped when no pipeline context is available (e.g. direct
    # task invocation).
    if (
        not stamped_in_graph
        and (nodes_to_add or all_edges)
        and ctx is not None
        and getattr(ctx, "user", None) is not None
        and getattr(ctx, "dataset", None) is not None
        and getattr(ctx, "data_item", None) is not None
        and getattr(ctx, "pipeline_run_id", None) is not None
    ):
        from cognee.modules.graph.methods import upsert_edges, upsert_nodes

        if nodes_to_add:
            await upsert_nodes(
                nodes_to_add,
                tenant_id=ctx.user.tenant_id,
                user_id=ctx.user.id,
                dataset_id=ctx.dataset.id,
                data_id=ctx.data_item.id,
                pipeline_run_id=ctx.pipeline_run_id,
            )
        if all_edges:
            await upsert_edges(
                all_edges,
                tenant_id=ctx.user.tenant_id,
                user_id=ctx.user.id,
                data_id=ctx.data_item.id,
                dataset_id=ctx.dataset.id,
                pipeline_run_id=ctx.pipeline_run_id,
            )

    if emitted_column_node_ids is not None:
        emitted_column_node_ids.update(column_nodes)
    if emitted_has_value_edges is not None:
        emitted_has_value_edges.update(has_value_edge_keys)
