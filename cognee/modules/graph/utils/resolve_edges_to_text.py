import string
from collections import Counter

from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge
from cognee.modules.graph.utils.fact_conflicts import (
    fact_status,
    is_rejected_fact,
    status_label,
    user_selected_facts,
)
from cognee.modules.graph.utils.restated_summaries import summaries_restating_their_chunk
from cognee.modules.retrieval.utils.stop_words import DEFAULT_STOP_WORDS
from cognee.shared.logging_utils import get_logger

logger = get_logger()


def _get_top_n_frequent_words(
    text: str, stop_words: set | None = None, top_n: int = 3, separator: str = ", "
) -> str:
    """Concatenates the top N frequent words in text."""
    if stop_words is None:
        stop_words = DEFAULT_STOP_WORDS

    words = [word.lower().strip(string.punctuation) for word in text.split()]
    words = [word for word in words if word and word not in stop_words]

    top_words = [word for word, freq in Counter(words).most_common(top_n)]
    return separator.join(top_words)


def _create_title_from_text(text: str, first_n_words: int = 7, top_n_words: int = 3) -> str:
    """Creates a title by combining first words with most frequent words from the text."""
    first_words = text.split()[:first_n_words]
    top_words = _get_top_n_frequent_words(text, top_n=top_n_words)
    return f"{' '.join(first_words)}... [{top_words}]"


def _extract_nodes_from_edges(
    retrieved_edges: list[Edge], left_out: frozenset[str] = frozenset()
) -> dict:
    """Creates a dictionary of nodes with their names and content, without ``left_out``."""

    logger.debug(
        "Extracting nodes from retrieved edges",
        extra={"edge_count": len(retrieved_edges)},
    )

    nodes = {}

    for edge in retrieved_edges:
        for node in (edge.node1, edge.node2):
            if node.id in nodes or node.id in left_out:
                continue

            text = node.attributes.get("text")
            if text:
                name = _create_title_from_text(text)
                content = text
            else:
                name = node.attributes.get("name", "Unnamed Node")
                content = node.attributes.get("description", name)

            nodes[node.id] = {"node": node, "name": name, "content": content}

    return nodes


def _superseded_last(edge: Edge) -> bool:
    """A superseded fact still belongs in the context, but after the one that replaced it.

    sorted() is stable, so every other edge keeps the retriever's ranking.
    """
    return fact_status(edge.attributes) == "superseded"


async def resolve_edges_to_text(retrieved_edges: list[Edge]) -> str:
    """Converts retrieved graph edges into a human-readable string format.

    Both nodes of every edge are shown, then the edges. A summary whose chunk is among the
    nodes is not shown (``summaries_restating_their_chunk``).
    """
    if not retrieved_edges:
        return ""

    # A rejected claim is dropped and its decision's accepted fact restated below, unless
    # the selected edge is in the context, where its label states the user's choice.
    rejected = [edge for edge in retrieved_edges if is_rejected_fact(edge.attributes)]
    retrieved_edges = [edge for edge in retrieved_edges if not is_rejected_fact(edge.attributes)]
    stated = {text for edge in retrieved_edges for text in user_selected_facts(edge.attributes)}
    accepted = sorted(
        {text for edge in rejected for text in user_selected_facts(edge.attributes)} - stated
    )
    # A summary next to the chunk it was written from repeats the chunk. The chunk stays in
    # the context; the summary and its edge to the chunk are not rendered.
    restated_summaries = summaries_restating_their_chunk(retrieved_edges)
    nodes = _extract_nodes_from_edges(retrieved_edges, left_out=restated_summaries)

    node_section = "\n".join(
        f"Node: {info['name']}\n__node_content_start__\n{info['content']}\n__node_content_end__\n"
        for info in nodes.values()
    )

    connections = []

    logger.debug(
        "Resolving edges to text",
        extra={"edge_count": len(retrieved_edges)},
    )

    for edge in sorted(retrieved_edges, key=_superseded_last):
        if edge.node1.id in restated_summaries:
            continue
        source_name = nodes[edge.node1.id]["name"]
        target_name = nodes[edge.node2.id]["name"]
        edge_label = (
            edge.attributes.get("relationship_type")
            or edge.attributes.get("relationship_name")
            or edge.attributes.get("edge_text")
        )

        line = f"{source_name} --[{edge_label}]--> {target_name}"

        description = edge.attributes.get("edge_text")
        if description and description != edge_label:
            line += f"  ({description})"

        status = status_label(edge.attributes)
        if status:
            line += f" {status}"

        connections.append(line)

    connection_section = "\n".join(connections)

    logger.info(
        "Completed resolving edges to text",
        extra={
            "node_count": len(nodes),
            "connection_count": len(connections),
            "restated_summary_count": len(restated_summaries),
        },
    )

    rendered = (
        f"Nodes:\n{node_section}\n\nConnections:\n{connection_section}" if retrieved_edges else ""
    )
    if accepted:
        rendered += "\n\n## Accepted facts (user resolved)\n" + "\n".join(accepted)
    return rendered.strip()
