"""
Unit Tests: summaries a graph context leaves out

A summary is left out of a graph context only when the chunk it was written from is in the
context with its text, and the edge between them is the one summarization writes. Anything
less certain keeps the summary.
"""

import pytest

from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.utils.resolve_edges_to_text import resolve_edges_to_text
from cognee.modules.graph.utils.restated_summaries import (
    SUMMARIZED_NODE_TYPE,
    SUMMARY_NODE_TYPE,
    SUMMARY_SOURCE_RELATIONSHIP,
    summaries_restating_their_chunk,
)
from cognee.tasks.summarization.models import TextSummary

CHUNK_TEXT = "Alice joined Acme in March 2021 as a platform engineer and later moved to Berlin."
SUMMARY_TEXT = "Alice is a platform engineer at Acme."


def _chunk(node_id: str = "chunk-1", text: str | None = CHUNK_TEXT) -> Node:
    return Node(node_id, {"type": "DocumentChunk", "text": text})


def _summary(node_id: str = "summary-1") -> Node:
    return Node(node_id, {"type": "TextSummary", "text": SUMMARY_TEXT})


def _entity(name: str) -> Node:
    return Node(name, {"type": "Entity", "name": name, "description": f"About {name}."})


def _edge(source: Node, target: Node, relationship: str) -> Edge:
    return Edge(source, target, attributes={"relationship_type": relationship})


def _uncertain_edges() -> dict[str, list[Edge]]:
    """Edge lists that look like a summary beside its chunk, each short of certain."""
    summary = _summary()
    return {
        "a relation between entities that extraction named made_from": [
            _edge(_entity("Bronze"), _entity("Copper"), "made_from")
        ],
        "a node made from a chunk that is not a summary": [
            _edge(_entity("Report"), _chunk(), "made_from")
        ],
        "a summary made from a node that is not a chunk": [
            _edge(summary, Node("row-1", {"type": "DltRow", "text": CHUNK_TEXT}), "made_from")
        ],
        "a chunk whose text is not loaded": [_edge(summary, _chunk(text=None), "made_from")],
        "node types that are not loaded": [
            _edge(
                Node("summary-1", {"text": SUMMARY_TEXT}),
                Node("chunk-1", {"text": CHUNK_TEXT}),
                "made_from",
            )
        ],
        "another relation between a summary and a chunk": [
            _edge(summary, _chunk(), "mentioned_in")
        ],
        "a summary another edge starts from": [
            _edge(summary, _chunk(), "made_from"),
            _edge(summary, _entity("Global summary"), "summarized_in"),
        ],
        "a summary another edge points at": [
            _edge(summary, _chunk(), "made_from"),
            _edge(_entity("Alice"), summary, "described_by"),
        ],
    }


def test_the_names_are_those_of_the_summary_model():
    assert SUMMARY_NODE_TYPE == TextSummary.__name__
    assert TextSummary.model_fields[SUMMARY_SOURCE_RELATIONSHIP].annotation is DocumentChunk
    assert SUMMARIZED_NODE_TYPE == DocumentChunk.__name__


def test_a_summary_beside_its_chunk_restates_it():
    edges = [_edge(_summary(), _chunk(), "made_from")]

    assert summaries_restating_their_chunk(edges) == {"summary-1"}


def test_the_edge_is_known_by_its_stored_name_too():
    edge = Edge(_summary(), _chunk(), attributes={"relationship_name": "made_from"})

    assert summaries_restating_their_chunk([edge]) == {"summary-1"}


@pytest.mark.parametrize("case", _uncertain_edges())
def test_anything_less_certain_keeps_the_summary(case):
    assert summaries_restating_their_chunk(_uncertain_edges()[case]) == frozenset()


def test_each_summary_is_decided_on_its_own():
    kept, restating = _summary("summary-kept"), _summary("summary-restating")
    edges = [
        _edge(restating, _chunk("chunk-1"), "made_from"),
        _edge(kept, _chunk("chunk-2"), "made_from"),
        _edge(kept, _entity("Global summary"), "summarized_in"),
    ]

    assert summaries_restating_their_chunk(edges) == {"summary-restating"}


@pytest.mark.asyncio
async def test_the_context_shows_the_chunk_without_its_summary():
    alice, acme = _entity("Alice"), _entity("Acme")
    edges = [_edge(_summary(), _chunk(), "made_from"), _edge(alice, acme, "works_for")]

    context = await resolve_edges_to_text(edges)

    assert context == (
        "Nodes:\n"
        "Node: Alice joined Acme in March 2021 as... [alice, joined, acme]\n"
        f"__node_content_start__\n{CHUNK_TEXT}\n__node_content_end__\n"
        "\n"
        "Node: Alice\n__node_content_start__\nAbout Alice.\n__node_content_end__\n"
        "\n"
        "Node: Acme\n__node_content_start__\nAbout Acme.\n__node_content_end__\n"
        "\n\n"
        "Connections:\n"
        "Alice --[works_for]--> Acme"
    )


@pytest.mark.asyncio
async def test_a_context_of_summaries_and_their_chunks_shows_the_chunks():
    edges = [
        _edge(_summary("summary-1"), _chunk("chunk-1"), "made_from"),
        _edge(
            _summary("summary-2"), _chunk("chunk-2", "Bob founded Initech in 1999."), "made_from"
        ),
    ]

    context = await resolve_edges_to_text(edges)

    assert context.count(CHUNK_TEXT) == 1
    assert "Bob founded Initech in 1999." in context
    assert SUMMARY_TEXT not in context
    assert "made_from" not in context
    assert context.endswith("Connections:")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", _uncertain_edges())
async def test_anything_less_certain_is_shown_as_before(case):
    edges = _uncertain_edges()[case]

    context = await resolve_edges_to_text(edges)

    connections = context.split("Connections:\n", 1)[1].splitlines()
    assert len(connections) == len(edges)
    for edge in edges:
        for node in (edge.node1, edge.node2):
            shown = node.attributes.get("text") or node.attributes.get("description")
            assert shown is None or shown in context
