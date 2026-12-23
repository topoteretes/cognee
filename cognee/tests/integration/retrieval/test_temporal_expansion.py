"""Temporal search fills its expansion budget with eligible chunks, on real local stores.

Only the embeddings and the extracted time window are deterministic fakes.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
import pytest_asyncio

from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity
from cognee.modules.engine.models.FactConflict import FactConflict
from cognee.modules.engine.utils.timestamp_from_text import timestamp_from_text
from cognee.modules.graph.utils.fact_conflicts import CONFLICT_CITES
from cognee.modules.retrieval.temporal_hybrid_retriever import TemporalHybridRetriever

QUESTION = "What was approved on 2 October 2026?"


class Embeddings:
    """Undated chunks are nearest to the question, so similarity never finds the dated ones."""

    def get_vector_size(self):
        return 2

    async def embed_text(self, texts):
        near = (QUESTION, "undated")
        return [[1.0, 0.0] if text.startswith(near) else [0.0, 1.0] for text in texts]


DOCUMENT = TextDocument(
    id=UUID(int=1),
    name="approvals.txt",
    raw_data_location="approvals.txt",
    external_metadata=None,
    mime_type="text/plain",
)


def _chunks(first_id, text, node_set):
    """Four chunks with consecutive ids: attached nodes are read in id order."""
    return [
        DocumentChunk(
            id=UUID(int=first_id + n),
            text=f"{text} {n}",
            chunk_size=2,
            chunk_index=n,
            cut_type="paragraph_end",
            is_part_of=DOCUMENT,
            belongs_to_set=[node_set],
        )
        for n in range(4)
    ]


async def _write_graph(graph, day, dated, undated):
    """``dated`` hang off ``day``; a stored conflict cites the last four's first chunk."""
    conflict = FactConflict(
        dataset_id="d",
        about_id="a",
        attribute="approved_on",
        kind="fixed",
        status="unresolved",
        text="Two approval dates compete",
    )
    for node in (day, conflict, *dated, *undated):
        await graph.add_node(node)
    for node in dated:
        await graph.add_edge(str(node.id), str(day.id), "approved_on", {})
    await graph.add_edge(str(conflict.id), str(dated[-4].id), CONFLICT_CITES, {})


@pytest_asyncio.fixture
async def stores(tmp_path, monkeypatch):
    graph = LadybugAdapter(db_path=str(tmp_path / "graph"))
    vector = LanceDBAdapter(
        url=str(tmp_path / "vectors"), api_key=None, embedding_engine=Embeddings()
    )
    window = (
        datetime(2026, 10, 2, tzinfo=timezone.utc),
        datetime(2026, 10, 3, tzinfo=timezone.utc),
        None,
    )
    module = "cognee.modules.retrieval.temporal_hybrid_retriever."
    unified = SimpleNamespace(graph=graph, vector=vector)
    monkeypatch.setattr(module + "get_unified_engine", AsyncMock(return_value=unified))
    monkeypatch.setattr(module + "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(module + "extract_query_interval", AsyncMock(return_value=window))
    yield graph, vector
    await vector.close()
    await graph.close()


@pytest.mark.asyncio
async def test_expansion_budget_goes_to_eligible_chunks_with_their_conflicts(stores):
    graph, vector = stores
    entities = [Entity(id=UUID(int=10 + n), name=f"Team {n}", description="") for n in range(4)]
    off_scope = _chunks(20, "approved elsewhere", "other")
    eligible = _chunks(30, "approved contract", "mine")
    undated = _chunks(40, "undated contract", "mine")
    day = timestamp_from_text("2026-10-02")
    await _write_graph(graph, day, [*entities, *off_scope, *eligible], undated)
    await vector.create_vector_index("DocumentChunk", "text")
    await vector.index_data_points("DocumentChunk", "text", [*off_scope, *eligible, *undated])

    retriever = TemporalHybridRetriever(
        top_k=4, candidate_top_k=4, text_summaries_top_k=0, node_name=["mine"]
    )
    result = await retriever.get_retrieved_objects(query=QUESTION)
    context = await retriever.get_context_from_objects(query=QUESTION, retrieved_objects=result)

    expected = [str(chunk.id) for chunk in eligible]
    assert retriever.last_expansion == set(expected)
    assert [str(chunk.id) for chunk in result["chunks"]] == expected
    assert "Two approval dates compete" in context
