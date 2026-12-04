"""Related facts come from the graph, on real local stores with no edge-text vectors.

Hybrid, hybrid decomposition and temporal all read the edges around the matched
entities from the graph and rank them with the node vectors already stored. Only the
embeddings and the LLM are deterministic fakes.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import (
    IndexSchema,
    LanceDBAdapter,
)
from cognee.infrastructure.engine import DataPoint
from cognee.modules.engine.models import Entity
from cognee.modules.retrieval.hybrid_decomposition_retriever import HybridDecompositionRetriever
from cognee.modules.retrieval.hybrid_retriever import HybridRetriever
from cognee.modules.retrieval.temporal_hybrid_retriever import TemporalHybridRetriever
from cognee.modules.retrieval.utils.query_decomposition import QueryDecomposition

QUESTION = "Who does Acme work with?"
# Acme is the nearest entity; Initech is nearer the question than Globex, and Hooli has
# no stored vector, so its edge takes Acme's distance alone.
VECTORS = {
    QUESTION: [1.0, 0.0, 0.0],
    "Acme": [0.9, 0.4359, 0.0],
    "Initech": [0.6, 0.8, 0.0],
    "Globex": [0.2, 0.9798, 0.0],
}
INITECH_EDGE = "Acme supplies parts to Initech"
GLOBEX_EDGE = "Acme shares an office with Globex"
HOOLI_EDGE = "Acme competes with Hooli"


class Embeddings:
    def get_vector_size(self):
        return 3

    async def embed_text(self, texts):
        return [VECTORS[text] for text in texts]


@pytest.mark.asyncio
async def test_hybrid_types_return_related_facts_read_from_the_graph(tmp_path):
    graph = LadybugAdapter(db_path=str(tmp_path / "graph"))
    vector = LanceDBAdapter(
        url=str(tmp_path / "vectors"), api_key=None, embedding_engine=Embeddings()
    )
    unified = SimpleNamespace(graph=graph, vector=vector)
    acme, initech, globex, hooli = (
        Entity(name=name, description="") for name in ("Acme", "Initech", "Globex", "Hooli")
    )
    try:
        for node in (acme, initech, globex, hooli):
            await graph.add_node(node)
        for target, relationship, text in (
            (hooli, "competes_with", HOOLI_EDGE),
            (globex, "shares_office", GLOBEX_EDGE),
            (initech, "supplies", INITECH_EDGE),
        ):
            await graph.add_edge(str(acme.id), str(target.id), relationship, {"edge_text": text})
        await vector.create_collection("Entity_name", payload_schema=IndexSchema)
        await vector.create_data_points(
            "Entity_name",
            [
                IndexSchema(id=str(node.id), text=name)
                for node, name in ((acme, "Acme"), (initech, "Initech"), (globex, "Globex"))
            ],
        )
        options = {
            "chunks_top_k": 0,
            "entities_top_k": 1,
            "facts_top_k": 5,
            "max_edges_per_entity": 1,
            "text_summaries_top_k": 0,
        }
        with (
            patch(
                "cognee.modules.retrieval.hybrid_retriever.get_unified_engine",
                AsyncMock(return_value=unified),
            ),
            patch(
                "cognee.modules.retrieval.temporal_hybrid_retriever.get_unified_engine",
                AsyncMock(return_value=unified),
            ),
            patch(
                "cognee.modules.retrieval.utils.query_decomposition.LLMGateway.acreate_structured_output",
                AsyncMock(return_value=QueryDecomposition(subqueries=[QUESTION])),
            ),
            patch(
                "cognee.modules.retrieval.temporal_hybrid_retriever.extract_query_interval",
                AsyncMock(return_value=(None, None, "no_time_constraint")),
            ),
        ):
            results = {
                "hybrid": await HybridRetriever(**options).get_retrieved_objects(query=QUESTION),
                "decomposition": await HybridDecompositionRetriever(
                    **options
                ).get_retrieved_objects(query=QUESTION),
                "temporal": await TemporalHybridRetriever(
                    top_k=1, max_edges_per_entity=1, text_summaries_top_k=0
                ).get_retrieved_objects(query=QUESTION),
            }

        assert not await vector.has_collection("EdgeType_relationship_name")
        # Edge distances: Hooli 0.1 (Acme's only), Initech (0.1 + 0.4) / 2, Globex (0.1 + 0.8) / 2.
        # The nearest edge is Acme's bullet; the others are related facts, nearest first.
        for name in ("hybrid", "decomposition"):
            result = results[name]
            assert [entity["name"] for entity in result["entities"]] == ["Acme"], name
            assert [edge["text"] for edge in result["entities"][0]["edges"]] == [HOOLI_EDGE], name
            assert [fact["text"] for fact in result["facts"]] == [INITECH_EDGE, GLOBEX_EDGE], name
        # Temporal shows top_k (1) entity and fact.
        temporal = results["temporal"]
        assert [entity["name"] for entity in temporal["entities"]] == ["Acme"]
        assert [edge["text"] for edge in temporal["entities"][0]["edges"]] == [HOOLI_EDGE]
        assert [fact["text"] for fact in temporal["facts"]] == [INITECH_EDGE]
    finally:
        await vector.close()
        await graph.close()
