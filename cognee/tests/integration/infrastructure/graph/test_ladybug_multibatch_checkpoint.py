from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from cognee.infrastructure.databases.provenance import EdgeIdentity, make_chunk_source_ref_key

try:
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    HAS_LADYBUG = True
except ModuleNotFoundError:
    HAS_LADYBUG = False


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not HAS_LADYBUG, reason="ladybug not installed"),
]


async def test_multibatch_chunk_refs_survive_checkpoints_and_reopen(tmp_path):
    graph_path = tmp_path / "multibatch.lbug"
    dataset_id = UUID("9882ca2f-9742-563f-a31a-40b36aaeab90")
    data_id = uuid4()
    graph = LadybugAdapter(str(graph_path))
    try:
        node_ids = []
        edges = []
        for batch in range(20):
            nodes = []
            node_refs = {}
            batch_edges = []
            edge_refs = {}
            for chunk in range(16):
                chunk_id = uuid4()
                node_id = str(uuid4())
                node_ids.append(node_id)
                nodes.append(
                    SimpleNamespace(id=node_id, name=f"node-{batch}-{chunk}", type="Entity")
                )
                ref_key = make_chunk_source_ref_key(dataset_id, data_id, chunk_id)
                node_refs[node_id] = ref_key

                target_id = str(uuid4())
                node_ids.append(target_id)
                nodes.append(
                    SimpleNamespace(id=target_id, name=f"target-{batch}-{chunk}", type="Entity")
                )
                node_refs[target_id] = ref_key

                edge_identity = EdgeIdentity(node_id, target_id, "KNOWS")
                edges.append(edge_identity)
                batch_edges.append(
                    (node_id, target_id, "KNOWS", {"edge_text": "synthetic fixture"})
                )
                edge_refs[(node_id, target_id, "KNOWS")] = ref_key

            await graph.add_nodes(nodes, source_ref_key=node_refs, pipeline_run_id=str(uuid4()))
            await graph.add_edges(
                batch_edges,
                source_ref_key=edge_refs,
                pipeline_run_id=str(uuid4()),
            )
    finally:
        await graph.close()

    reopened = LadybugAdapter(str(graph_path))
    try:
        node_delete_data = await reopened.get_node_delete_data(node_ids)
        edge_delete_data = await reopened.get_edge_delete_data(edges)
        assert len(node_delete_data) == len(set(node_ids))
        assert len(edge_delete_data) == len(edges)
        assert all(row.source_ref_keys for row in node_delete_data.values())
        assert all(row.source_ref_keys for row in edge_delete_data.values())
    finally:
        await reopened.close()
