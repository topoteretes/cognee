"""update() with a node set: the stored one keeps the chunk-level path (SDK-542).

Callers that tag every write with the document's node set used to get the full
rebuild on every update. Now the chunk-level path runs when the node set passed
equals the stored one (compared as a set), and the fresh chunks and entities are
tagged like the ones cognify wrote. A different node set is refused with a typed
reason and applied by the full rebuild. Runs on the mocked-LLM incremental
fixture, no keys needed.
"""

import asyncio
import contextvars

import pytest

from cognee.tests.e2e.incremental_update.backend_env import reset_backend_state
from cognee.tests.e2e.incremental_update.test_incremental_update import (
    CHUNK_TOKENS,
    _doc_chunk_nodes,
    _paragraph,
)
from cognee.tests.e2e.incremental_update.test_incremental_update import (
    incremental_env as _incremental_env,
)

# Reuse the module-scoped fixture (scratch roots, env, LLM mock) under its own name.
incremental_env = _incremental_env


async def _stored_node_set(data_id):
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    async with get_relational_engine().get_async_session() as session:
        return (await session.get(Data, data_id)).node_set


async def _graph():
    """Nodes by id, and for each node the names of the node sets it has an edge to."""
    from cognee.infrastructure.databases.graph import get_graph_engine

    nodes, edges = await (await get_graph_engine()).get_graph_data()
    nodes = {str(node_id): props for node_id, props in nodes}
    memberships: dict[str, set[str]] = {}
    for source_id, target_id, relationship_name, _props in edges:
        if relationship_name == "belongs_to_set":
            name = nodes[str(target_id)]["name"]
            memberships.setdefault(str(source_id), set()).add(name)
    return nodes, memberships


def _entity_id(nodes, name):
    return next(
        node_id
        for node_id, props in nodes.items()
        if props.get("type") == "Entity" and str(props.get("name", "")).lower() == name
    )


@pytest.mark.asyncio
async def test_update_with_the_stored_node_set_is_incremental_and_a_change_rebuilds(
    incremental_env,
):
    await reset_backend_state()
    import cognee
    from cognee.api.v1.update.incremental import RefusalReason
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.modules.data.methods import get_datasets
    from cognee.modules.data.methods.get_dataset_data import get_dataset_data
    from cognee.modules.users.methods import get_default_user

    pristine = contextvars.copy_context()

    async def update(*args, **kwargs):
        # Like an API request: a fresh context per call, so dataset context vars
        # set by one update never leak into the next.
        loop = asyncio.get_running_loop()
        return await loop.create_task(cognee.update(*args, **kwargs), context=pristine.copy())

    paragraphs = [_paragraph(i) for i in range(6)]
    text_v1 = "".join(paragraphs)
    await cognee.add(text_v1, dataset_name="node_set_update", node_set=["a"])
    user = await get_default_user()
    dataset = next(d for d in await get_datasets(user.id) if d.name == "node_set_update")
    await cognee.cognify(datasets=[dataset.id], chunk_size=CHUNK_TOKENS)
    data_id = (await get_dataset_data(dataset.id))[0].id

    async with set_database_global_context_variables(dataset.id, user.id):
        pass  # graph/vector configs persist for this task's inspections

    old_chunk_ids = {str(node["id"]) for node in await _doc_chunk_nodes(data_id, text_v1)}

    # --- The stored node set, passed again: chunk-level, tagged like cognify's --- #
    text_v2 = text_v1.replace("ENTP3", "ENTFRESH")
    result = await update(data_id, text_v2, dataset.id, user, node_set=["a"])
    assert result["status"] == "incremental", f"chunk-level path did not run: {result}"
    assert result["fallback"] is None
    assert await _stored_node_set(data_id) == '["a"]'

    chunks = await _doc_chunk_nodes(data_id, text_v2)
    assert "".join(node["text"] for node in chunks) == text_v2
    kept = [node for node in chunks if str(node["id"]) in old_chunk_ids]
    fresh = [node for node in chunks if str(node["id"]) not in old_chunk_ids]
    assert kept and fresh, "the edit must replace some chunks and keep others"

    nodes, memberships = await _graph()
    cognified_chunk = nodes[str(kept[0]["id"])]
    for node in fresh:
        fresh_chunk = nodes[str(node["id"])]
        assert fresh_chunk.get("belongs_to_set") == cognified_chunk.get("belongs_to_set")
        assert fresh_chunk.get("source_node_set") == cognified_chunk.get("source_node_set") == "a"
        assert memberships.get(str(node["id"])) == {"a"}
    assert memberships.get(str(kept[0]["id"])) == {"a"}

    fresh_entity, cognified_entity = _entity_id(nodes, "entfresh"), _entity_id(nodes, "entp0")
    assert nodes[fresh_entity].get("belongs_to_set") == nodes[cognified_entity].get(
        "belongs_to_set"
    )
    assert memberships.get(fresh_entity) == memberships.get(cognified_entity) == {"a"}

    # --- A different node set: refused with a typed reason, applied by the rebuild --- #
    text_v3 = text_v2.replace("ENTP1", "ENTLATER")
    result = await update(data_id, text_v3, dataset.id, user, node_set=["a", "b"])
    assert result["status"] == "full_rebuild", f"the node set change was not rebuilt: {result}"
    assert result["fallback"]["reason"] == RefusalReason.UNSUPPORTED_METADATA
    assert "node set" in result["fallback"]["detail"]
    assert await _stored_node_set(data_id) == '["a", "b"]'

    chunks = await _doc_chunk_nodes(data_id, text_v3)
    assert "".join(node["text"] for node in chunks) == text_v3
    nodes, memberships = await _graph()
    for node in chunks:
        assert memberships.get(str(node["id"])) == {"a", "b"}
    assert memberships.get(_entity_id(nodes, "entlater")) == {"a", "b"}

    # --- The same node set in another order is the same node set --- #
    text_v4 = text_v3.replace("ENTP4", "ENTLAST")
    result = await update(data_id, text_v4, dataset.id, user, node_set=["b", "a"])
    assert result["status"] == "incremental", f"order counted as a change: {result}"
    assert await _stored_node_set(data_id) == '["a", "b"]'
    nodes, memberships = await _graph()
    assert memberships.get(_entity_id(nodes, "entlast")) == {"a", "b"}
