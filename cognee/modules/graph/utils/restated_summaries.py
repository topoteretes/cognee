"""Summaries a graph context can do without: the chunk they were written from is in it.

Summarization writes one ``TextSummary`` per chunk, from that chunk alone, and links the two
with a ``made_from`` edge (``TextSummary.made_from``). A graph context renders both ends of
every edge it is given, so wherever that edge is retrieved the chunk's whole text is in the
context next to a summary of it.

A summary is left out only when that is certain, and kept in every other case:

- the edge is the one summarization writes, told by the types of its two nodes as well as
  its name: extraction may name a relation between two entities ``made_from`` too;
- the chunk's text is loaded, so the context shows the chunk in full;
- no other edge of the context touches the summary, so no connection is left pointing at a
  node the context does not show.
"""

from collections.abc import Iterable

from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node

# ``TextSummary`` and its ``made_from`` field (cognee.tasks.summarization.models), by name:
# the summarization tasks import the graph utilities, so the model cannot be imported here.
SUMMARY_NODE_TYPE = "TextSummary"
SUMMARY_SOURCE_RELATIONSHIP = "made_from"
SUMMARIZED_NODE_TYPE = DocumentChunk.__name__


def summaries_restating_their_chunk(edges: Iterable[Edge]) -> frozenset[str]:
    """Ids of the summary nodes whose only part in ``edges`` is the edge to their chunk.

    Rendering ``edges`` without these nodes, and without their edges, loses nothing: each
    one's chunk stays in the context with its full text.
    """
    summaries: set[str] = set()
    touched_by_another_edge: set[str] = set()
    for edge in edges:
        if _links_a_summary_to_its_chunk(edge):
            summaries.add(edge.node1.id)
        else:
            touched_by_another_edge.add(edge.node1.id)
            touched_by_another_edge.add(edge.node2.id)
    return frozenset(summaries - touched_by_another_edge)


def _links_a_summary_to_its_chunk(edge: Edge) -> bool:
    relationship = edge.attributes.get("relationship_type") or edge.attributes.get(
        "relationship_name"
    )
    return (
        relationship == SUMMARY_SOURCE_RELATIONSHIP
        and _node_type(edge.node1) == SUMMARY_NODE_TYPE
        and _node_type(edge.node2) == SUMMARIZED_NODE_TYPE
        and bool(edge.node2.attributes.get("text"))
    )


def _node_type(node: Node) -> str | None:
    return node.attributes.get("type")
