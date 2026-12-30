"""The Neo4j adapter's reads leave the provenance lists out inside the query.

A node's provenance lists grow with the documents that mention it, and a projection
returns a node once per edge it has, so a read that asked for ``properties(n)`` in
full received the lists of a much-mentioned node once per edge.
"""

import re
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("neo4j")

from cognee.infrastructure.databases.graph.neo4j_driver.adapter import (
    PROVENANCE_COLUMNS,
    Neo4jAdapter,
    _properties_without_provenance,
)
from cognee.infrastructure.databases.provenance.delete_data import EdgeIdentity


class NodeSet:
    """Stands in for the model class whose name is the label to match."""


EDGE_ROW = {"properties": {"source_node_id": "a", "target_node_id": "b"}, "type": "linked_to"}

# (method, arguments, the rows each of its queries gets)
READS = [
    ("extract_nodes", (["a"],), [[]]),
    ("get_node", ("a",), [[]]),
    ("get_nodes", (["a"],), [[]]),
    ("get_neighbors", ("a",), [[]]),
    ("get_connections", ("a",), [[], []]),
    ("get_graph_data", (), [[], []]),
    ("get_neighborhood", (["a"],), [[], [], []]),
    ("get_edges_between", (["a"], ["b"]), [[EDGE_ROW], []]),
    ("get_id_filtered_graph_data", (["a"],), [[]]),
    ("get_nodeset_subgraph", (NodeSet, ["x"]), [[]]),
    ("get_nodeset_subgraph", (NodeSet, ["x"], "AND"), [[]]),
    ("get_filtered_graph_data", ([{"type": ["Entity"]}],), [[], []]),
    ("get_node_delete_data", (["a"],), [[]]),
    ("get_edge_delete_data", ([EdgeIdentity("a", "b", "linked_to")],), [[]]),
]

# get_connections returns each relationship's own properties whole, as it always has.
WHOLE_BY_DESIGN = {"relation"}


def test_the_property_map_drops_exactly_the_provenance_lists():
    assert _properties_without_provenance("n") == (
        "apoc.map.removeKeys(properties(n), "
        "['source_ref_keys', 'source_dataset_ids', 'source_run_ids', 'source_run_refs'])"
    )
    assert set(PROVENANCE_COLUMNS) == {
        "source_ref_keys",
        "source_dataset_ids",
        "source_run_ids",
        "source_run_refs",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("method, arguments, rows", READS)
async def test_a_read_never_asks_for_a_whole_property_map(method, arguments, rows):
    adapter = Neo4jAdapter("bolt://unused", graph_database_allow_anonymous=True, driver=object())
    adapter.query = AsyncMock(side_effect=rows)

    await getattr(adapter, method)(*arguments)

    queries = [call.args[0] for call in adapter.query.await_args_list]
    assert len(queries) == len(rows)
    asked = [
        (bool(removed), alias)
        for query in queries
        for removed, alias in re.findall(r"(apoc\.map\.removeKeys\()?properties\((\w+)\)", query)
    ]
    assert any(removed for removed, _ in asked)
    assert [alias for removed, alias in asked if not removed and alias not in WHOLE_BY_DESIGN] == []
