import importlib
from unittest.mock import AsyncMock, patch

import pytest

from cognee.tasks.storage import index_graph_edges


@pytest.mark.asyncio
async def test_index_graph_edges_is_deprecated_and_writes_nothing():
    """Edges are no longer embedded: the old entry point warns and touches no store."""
    vector_engine = AsyncMock()
    # The module is fetched by name: "cognee.tasks.storage.index_data_points" as a patch
    # target can resolve to the function the package re-exports under the same name.
    index_module = importlib.import_module("cognee.tasks.storage.index_data_points")
    with (
        patch.object(index_module, "index_data_points") as index,
        pytest.warns(FutureWarning, match="index_graph_edges"),
    ):
        await index_graph_edges(
            [("a", "b", "works_at", {"edge_text": "A works at B."})], vector_engine=vector_engine
        )

    index.assert_not_called()
    assert vector_engine.mock_calls == []


def test_index_graph_edges_stays_patchable_on_the_add_data_points_module():
    module = importlib.import_module("cognee.tasks.storage.add_data_points")
    assert module.index_graph_edges is index_graph_edges
