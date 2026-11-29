"""Helpers for tests of the streamed code graph load."""

import importlib
from unittest.mock import AsyncMock
from uuid import UUID

from cognee.tasks.code_graph.extract_code_graph import (
    _SnapshotEnd,
    extract_code_graph,
    load_code_graph,
)
from cognee.tasks.code_graph.models import CodeRepository


async def extracted_points(*args, **kwargs) -> list:
    """Every DataPoint ``extract_code_graph`` streams, repository nodes first.

    The order ``map_facts_to_data_points`` returns; an unchanged snapshot,
    which streams nothing, gives [].
    """
    points = []
    async for item in extract_code_graph(*args, **kwargs):
        if not isinstance(item, _SnapshotEnd):
            points.extend(item)
    return [point for point in points if isinstance(point, CodeRepository)] + [
        point for point in points if not isinstance(point, CodeRepository)
    ]


async def load_with_node_writes_mocked(monkeypatch, **kwargs) -> AsyncMock:
    """Run ``load_code_graph`` with ``add_data_points`` replaced by a mock, which is returned.

    What is left is the graph read, the edges, the sweep, the detag and the
    stamp, against whatever graph engine the test installed.
    """
    write = AsyncMock()
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", write)
    await load_code_graph(**kwargs)
    return write


def fact_node_id_of(facts, repo, kind, name) -> UUID:
    """The node id of the fact of that repo, kind and name among ``facts``.

    A node's identity includes the fact's file, which a test rarely cares about:
    it is read off the fact. A name no fact carries (a node the snapshot does not
    hold) has none.
    """
    from cognee.tasks.code_graph.extract_code_graph import _fact_file, fact_node_id

    for fact in facts:
        if (fact.get("kind"), fact.get("name")) == (kind, name) and fact.get("repo", repo) == repo:
            return fact_node_id(repo, kind, name, _fact_file(fact))
    return fact_node_id(repo, kind, name)
