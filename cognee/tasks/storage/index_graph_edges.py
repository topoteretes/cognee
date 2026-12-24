import warnings
from typing import Any

from cognee.infrastructure.databases.graph.graph_db_interface import EdgeData


async def index_graph_edges(
    edges_data: list[EdgeData] | list[tuple[str, str, str, dict[str, Any] | None]] | None = None,
    vector_engine=None,
    budget=None,
) -> None:
    """Deprecated and does nothing; removed in the next release.

    Edges are no longer embedded: search reads them from the graph and ranks them with the
    vectors of the nodes they join, so there is no edge-text index to write.
    """
    warnings.warn(
        "index_graph_edges() is deprecated and does nothing: edges are no longer embedded. "
        "Drop the call; it will be removed in the next release.",
        FutureWarning,
        stacklevel=2,
    )
