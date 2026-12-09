"""A vector row's text, kept in the graph instead of the row (``VECTOR_PAYLOAD_SOURCE``).

An index row stores the text it embeds: an entity's name, a chunk's or a summary's
text. When the row is for a node the graph holds, that text is the node's own field, so
it is stored twice. With ``VECTOR_PAYLOAD_SOURCE=graph`` the row keeps the field's name
(``TEXT_FIELD``) and a hash of the text (``TEXT_HASH``, which tells a write whether the
row must be embedded again) instead, and a read takes the text from the node.

Only a writer that has just written the nodes to the graph marks its rows so
(``index_data_points(..., text_in_graph=True)``); every other row keeps its text. Which
store holds a row's text is therefore written on the row itself, and a read never
guesses: a row with ``TEXT_FIELD`` is read from the graph, any other row is read as it is.

The graph is read through the graph interface (``get_nodes``), so this works with every
graph store, one read per search for all its hits.
"""

import hashlib
from typing import Any

from cognee.shared.logging_utils import get_logger

from .models.ScoredResult import ScoredResult

logger = get_logger("payload_text_from_graph")

# The name of the node field the row's text is read from.
TEXT_FIELD = "text_field"
# The hash of the text the row was embedded from.
TEXT_HASH = "text_hash"


class VectorTextNotInGraphError(RuntimeError):
    """A vector row's node is in the graph but lacks the field its text is read from."""


def text_hash(text: Any) -> str:
    """A short, stable hash of a row's embedded text."""
    return hashlib.sha256(str(text).encode()).hexdigest()[:16]


def without_text(payload: dict, field_name: str) -> dict:
    """The payload a row keeps when its text is read from the node's ``field_name``."""
    kept = {key: value for key, value in payload.items() if key != "text"}
    kept[TEXT_FIELD] = field_name
    kept[TEXT_HASH] = text_hash(payload.get("text"))
    return kept


def _node_text(value: Any) -> Any:
    """The text as the row was embedded from it (``DataPoint.get_embeddable_data``)."""
    return value.strip() if isinstance(value, str) else value


async def fill_text_from_graph(results: list[ScoredResult]) -> list[ScoredResult]:
    """``results`` with each marked row's text read from its node, in the same order.

    A row whose node is no longer in the graph is left out: the node was deleted after
    the vector search read the row (a delete removes the vectors first, then the graph),
    and the row goes with it. A node that is there without the row's text field raises
    ``VectorTextNotInGraphError``: the two stores disagree about that node.
    """
    marked = [result for result in results if result.payload and TEXT_FIELD in result.payload]
    if not marked:
        return results

    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes = {
        str(node["id"]): node
        for node in await graph_engine.get_nodes([str(result.id) for result in marked])
    }

    filled = []
    left_out = 0
    for result in results:
        payload = result.payload
        if not payload or TEXT_FIELD not in payload:
            filled.append(result)
            continue
        node = nodes.get(str(result.id))
        if node is None:
            left_out += 1
            continue
        field_name = payload[TEXT_FIELD]
        if field_name not in node:
            raise VectorTextNotInGraphError(
                f"Node {result.id} is in the graph without the field {field_name!r} that "
                "its vector row's text is read from."
            )
        text = {key: value for key, value in payload.items() if key not in (TEXT_FIELD, TEXT_HASH)}
        text["text"] = _node_text(node[field_name])
        filled.append(result.model_copy(update={"payload": text}))
    if left_out:
        logger.info("%d vector hit(s) left out: their nodes were deleted from the graph", left_out)
    return filled
