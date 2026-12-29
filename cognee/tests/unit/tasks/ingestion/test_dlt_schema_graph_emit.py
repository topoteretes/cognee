"""emit_dlt_schema_graph: dual-provenance writes and UUID edge tuples.

Behaviors formerly pinned through the removed legacy per-row task — they
belong to the shared emitter, which the manifest pipeline
(extract_dlt_source_edges) drives:

- graph-provenance graphs get writes stamped with the source ref and the
  relational rollback ledger is skipped;
- ledger graphs record nodes/edges in the ledger with the run's id;
- edge tuples carry UUIDs in slots 0/1 — upsert_edges inserts them into
  UUID-typed columns, so stringified ids crash the ledger.
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

import cognee.modules.graph.methods as graph_methods
import cognee.tasks.ingestion.dlt_schema_graph as schema_graph_module
from cognee.infrastructure.databases.provenance import (
    make_chunk_source_ref_key,
    make_source_ref_key,
    parse_source_ref_key,
)
from cognee.modules.pipelines.models import PipelineContext
from cognee.tasks.ingestion.dlt_schema_graph import emit_dlt_schema_graph

graph_engine_module = importlib.import_module(
    "cognee.infrastructure.databases.graph.get_graph_engine"
)


def _tables():
    return {
        "orders": {
            "schema_info": [{"name": "id", "data_type": "bigint"}],
            "foreign_keys": [
                {"column": "customer_id", "ref_table": "customers", "ref_column": "id"}
            ],
            "primary_key": "id",
            "row_count": 1,
        }
    }


def _row_records():
    return [
        {
            "source_id": str(uuid4()),
            "table_name": "orders",
            "fk_references": [
                {
                    "target_node_id": str(uuid4()),
                    "relationship_name": "references_customers",
                    "target_table": "customers",
                    "column": "customer_id",
                }
            ],
            "column_values": {"status": "active"},
        }
    ]


def _ctx():
    return PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        dataset=SimpleNamespace(id=uuid4()),
        data_item=SimpleNamespace(id=uuid4()),
        pipeline_run_id=uuid4(),
    )


def _wire(monkeypatch, graph, provenance_kwargs):
    monkeypatch.setattr(schema_graph_module, "index_data_points", AsyncMock())
    monkeypatch.setattr(
        schema_graph_module,
        "graph_provenance_write_kwargs",
        AsyncMock(return_value=provenance_kwargs),
    )
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=graph))
    upsert_nodes = AsyncMock()
    upsert_edges = AsyncMock()
    monkeypatch.setattr(graph_methods, "upsert_nodes", upsert_nodes)
    monkeypatch.setattr(graph_methods, "upsert_edges", upsert_edges)
    return upsert_nodes, upsert_edges


def _owners(source_key, records):
    """(the source's key, the key of the one row in ``records``)."""
    source = parse_source_ref_key(source_key)
    row_key = make_chunk_source_ref_key(
        source.dataset_id, source.data_id, UUID(records[0]["source_id"])
    )
    return source_key, row_key


@pytest.mark.asyncio
async def test_emit_stamps_writes_and_skips_ledger_on_graph_provenance(monkeypatch):
    """Nodes are the source's. An edge is owned by the row it starts at, so it goes when
    the row does, and by the source otherwise."""
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    source_key = make_source_ref_key(uuid4(), uuid4())
    upsert_nodes, upsert_edges = _wire(
        monkeypatch, graph, {"source_ref_key": source_key, "pipeline_run_id": "run-id"}
    )
    records = _row_records()
    source_key, row_key = _owners(source_key, records)

    await emit_dlt_schema_graph(_tables(), records, _ctx())

    graph.add_nodes.assert_awaited_once()
    assert graph.add_nodes.await_args.kwargs == {
        "source_ref_key": source_key,
        "pipeline_run_id": "run-id",
    }
    written: dict[str, set] = {}
    for call in graph.add_edges.await_args_list:
        written.setdefault(call.kwargs["source_ref_key"], set()).update(
            edge[2] for edge in call.args[0]
        )
    assert all(
        call.kwargs["pipeline_run_id"] == "run-id" for call in graph.add_edges.await_args_list
    )
    assert written[row_key] == {"is_row_of", "references_customers", "status"}
    assert {"has_value", "is_column_of", "has_foreign_key"} <= written[source_key]
    assert not written[row_key] & written[source_key]
    upsert_nodes.assert_not_awaited()
    upsert_edges.assert_not_awaited()


@pytest.mark.asyncio
async def test_emit_writes_every_edge_in_one_call_where_the_graph_takes_an_owner_per_edge(
    monkeypatch,
):
    graph = SimpleNamespace(
        add_nodes=AsyncMock(), add_edges=AsyncMock(), supports_per_row_source_refs=True
    )
    source_key = make_source_ref_key(uuid4(), uuid4())
    _wire(monkeypatch, graph, {"source_ref_key": source_key, "pipeline_run_id": "run-id"})
    records = _row_records()
    source_key, row_key = _owners(source_key, records)

    await emit_dlt_schema_graph(_tables(), records, _ctx())

    # Two writes: every edge but a row's edge to its table, then those.
    assert graph.add_edges.await_count == 2
    by_relationship = {
        edge[2]: owner
        for call in graph.add_edges.await_args_list
        for edge, owner in call.kwargs["source_ref_key"].items()
    }
    assert by_relationship["is_row_of"] == by_relationship["status"] == row_key
    assert by_relationship["has_value"] == source_key


@pytest.mark.asyncio
@pytest.mark.parametrize("per_row_source_refs", [False, True])
async def test_a_rows_edge_to_its_table_is_written_after_every_other_edge(
    monkeypatch, per_row_source_refs
):
    """It is what tells a later run the row was written whole, so a run that stops
    before it leaves the row to be written again."""
    graph = SimpleNamespace(
        add_nodes=AsyncMock(),
        add_edges=AsyncMock(),
        supports_per_row_source_refs=per_row_source_refs,
    )
    source_key = make_source_ref_key(uuid4(), uuid4())
    _wire(monkeypatch, graph, {"source_ref_key": source_key, "pipeline_run_id": "run-id"})

    await emit_dlt_schema_graph(_tables(), _row_records(), _ctx())

    writes = [{edge[2] for edge in call.args[0]} for call in graph.add_edges.await_args_list]
    assert writes[-1] == {"is_row_of"}
    assert not any("is_row_of" in names for names in writes[:-1])
    assert {"references_customers", "status", "has_value"} <= set().union(*writes[:-1])


@pytest.mark.asyncio
async def test_a_graph_that_keeps_no_ownership_takes_every_edge_in_one_write(monkeypatch):
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})

    await emit_dlt_schema_graph(_tables(), _row_records(), _ctx())

    graph.add_edges.assert_awaited_once()
    assert "is_row_of" in {edge[2] for edge in graph.add_edges.await_args.args[0]}


@pytest.mark.asyncio
async def test_emit_writes_ledger_on_ledger_graph(monkeypatch):
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    upsert_nodes, upsert_edges = _wire(
        monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None}
    )
    ctx = _ctx()

    await emit_dlt_schema_graph(_tables(), _row_records(), ctx)

    assert graph.add_nodes.await_args.kwargs == {
        "source_ref_key": None,
        "pipeline_run_id": None,
    }
    upsert_nodes.assert_awaited_once()
    assert upsert_nodes.await_args.kwargs["pipeline_run_id"] == ctx.pipeline_run_id
    upsert_edges.assert_awaited_once()
    assert upsert_edges.await_args.kwargs["pipeline_run_id"] == ctx.pipeline_run_id


@pytest.mark.asyncio
async def test_emit_passes_uuid_node_ids_in_edge_tuples(monkeypatch):
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _, upsert_edges = _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})

    await emit_dlt_schema_graph(_tables(), _row_records(), _ctx())

    graph_edges = graph.add_edges.await_args.args[0]
    ledger_edges = upsert_edges.await_args.args[0]
    assert graph_edges and ledger_edges
    for source_id, target_id, _name, _attrs in [*graph_edges, *ledger_edges]:
        assert isinstance(source_id, UUID), f"str source id would crash the ledger: {source_id!r}"
        assert isinstance(target_id, UUID), f"str target id would crash the ledger: {target_id!r}"


@pytest.mark.asyncio
async def test_tables_of_one_name_from_two_sources_are_separate_nodes(monkeypatch):
    """Each source's table node keeps its own keys, names its database, links to
    that database's source document, and its rows point at it."""
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})
    shop, crm = str(uuid4()), str(uuid4())
    orders = _tables()["orders"]
    tables = {
        f"{shop}:orders": {
            **orders,
            "name": "orders",
            "scope": shop,
            "source_label": "shop.sqlite",
        },
        f"{crm}:orders": {
            **orders,
            "name": "orders",
            "scope": crm,
            "source_label": "crm",
            "foreign_keys": [],
        },
    }
    shop_row, crm_row = str(uuid4()), str(uuid4())
    row_records = [
        {"source_id": shop_row, "table_name": "orders", "scope": shop, "fk_references": []},
        {"source_id": crm_row, "table_name": "orders", "scope": crm, "fk_references": []},
    ]

    await emit_dlt_schema_graph(tables, row_records, _ctx())

    nodes = graph.add_nodes.await_args.args[0]
    table_nodes = {node.id: node for node in nodes if type(node).__name__ == "SchemaTable"}
    shop_table = schema_graph_module._table_node_id("orders", shop)
    crm_table = schema_graph_module._table_node_id("orders", crm)
    assert set(table_nodes) == {shop_table, crm_table}
    assert table_nodes[shop_table].foreign_keys != table_nodes[crm_table].foreign_keys
    assert table_nodes[shop_table].description == (
        "Relational table 'orders' from shop.sqlite with 1 rows, loaded through dlt."
    )
    assert "from crm with" in table_nodes[crm_table].description

    edges = graph.add_edges.await_args.args[0]
    row_of = {(str(source), target) for source, target, name, _ in edges if name == "is_row_of"}
    assert row_of == {(shop_row, shop_table), (crm_row, crm_table)}
    table_of = {(source, str(target)) for source, target, name, _ in edges if name == "is_table_of"}
    assert table_of == {(shop_table, shop), (crm_table, crm)}


@pytest.mark.asyncio
async def test_ontology_alignment_sees_each_table_under_its_database_qualified_name(monkeypatch):
    """Tables are keyed ``"{source}:{name}"`` and their node ids by ``(scope, name)``;
    the ontology alignment must be handed every table's own node id (regression:
    KeyError on scoped tables), named by its database when the source names one."""
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})
    seen = []

    def fake_align(table_names, resolver, authoritative_sources):
        seen.extend(table_names.items())
        return [], []

    monkeypatch.setattr(schema_graph_module, "align_tables_with_ontology", fake_align)
    shop, crm = str(uuid4()), str(uuid4())
    orders = _tables()["orders"]
    tables = {
        f"{shop}:orders": {**orders, "name": "orders", "scope": shop},
        f"{crm}:orders": {**orders, "name": "orders", "scope": crm, "source_label": "crm"},
    }

    await emit_dlt_schema_graph(tables, [], _ctx())

    assert seen == [
        (schema_graph_module._table_node_id("orders", shop), "orders"),
        (schema_graph_module._table_node_id("orders", crm), "crm.orders"),
    ]


def _order_resolver():
    """An ontology whose only class is ``Order``."""
    from rdflib import OWL, RDF, Graph, Namespace

    from cognee.modules.ontology.rdf_xml.RDFLibOntologyResolver import RDFLibOntologyResolver

    ontology = Graph()
    ontology.add((Namespace("http://example.org/shop#").Order, RDF.type, OWL.Class))
    resolver = RDFLibOntologyResolver(ontology_file=None)
    resolver.graph = ontology
    resolver.build_lookup()
    return resolver


@pytest.mark.asyncio
async def test_the_given_resolver_and_sources_align_the_tables(monkeypatch):
    """The DLT path uses the ontology arguments it is handed and reads no environment."""
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})

    await emit_dlt_schema_graph(
        _tables(),
        [],
        _ctx(),
        ontology_resolver=_order_resolver(),
        authoritative_sources={"orders": "ops"},
    )

    edges = graph.add_edges.await_args.args[0]
    realizes = [props for _, _, name, props in edges if name == "realizes"]
    assert [(props["authoritative"], props["owner"]) for props in realizes] == [(True, "ops")]


@pytest.mark.asyncio
async def test_a_database_qualified_source_marks_only_that_databases_table(monkeypatch):
    """Two databases both hold ``orders``; ``crm.orders`` names one of them."""
    graph = SimpleNamespace(add_nodes=AsyncMock(), add_edges=AsyncMock())
    _wire(monkeypatch, graph, {"source_ref_key": None, "pipeline_run_id": None})
    shop, crm = str(uuid4()), str(uuid4())
    orders = _tables()["orders"]
    tables = {
        f"{shop}:orders": {**orders, "name": "orders", "scope": shop, "source_label": "shop.db"},
        f"{crm}:orders": {**orders, "name": "orders", "scope": crm, "source_label": "crm"},
    }

    await emit_dlt_schema_graph(
        tables,
        [],
        _ctx(),
        ontology_resolver=_order_resolver(),
        authoritative_sources={"crm.orders": "ops"},
    )

    edges = graph.add_edges.await_args.args[0]
    authority = {
        source: (props["authoritative"], props["owner"])
        for source, _, name, props in edges
        if name == "realizes"
    }
    assert authority == {
        schema_graph_module._table_node_id("orders", shop): (False, None),
        schema_graph_module._table_node_id("orders", crm): (True, "ops"),
    }


@pytest.mark.asyncio
async def test_dlt_tasks_hand_cognifys_ontology_to_the_edge_task():
    from cognee.api.v1.cognify.cognify import get_dlt_tasks

    resolver = object()
    tasks = await get_dlt_tasks(
        config={
            "ontology_config": {
                "ontology_resolver": resolver,
                "authoritative_sources": {"orders": None},
            }
        }
    )

    edge_task = next(t for t in tasks if t.executable.__name__ == "extract_dlt_source_edges")
    assert edge_task.default_params["kwargs"]["ontology_resolver"] is resolver
    assert edge_task.default_params["kwargs"]["authoritative_sources"] == {"orders": None}
