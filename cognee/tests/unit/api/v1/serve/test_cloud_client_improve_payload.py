"""CloudClient.improve must put every improve() option on the wire.

improve()'s remote path forwards all options to the client; the drop the
orchestration tests couldn't see lived here, in the payload the client
actually POSTs. These tests pin that layer.
"""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.api.v1.serve.cloud_client import CloudClient


class _FakeResponse:
    status = 200

    async def json(self):
        return {"stages": []}

    async def text(self):
        return ""


class _FakePost:
    def __init__(self, recorder, url, json):
        recorder.append((url, json))

    async def __aenter__(self):
        return _FakeResponse()

    async def __aexit__(self, *exc):
        return False


def _client_with_recorder():
    client = CloudClient.__new__(CloudClient)
    client.service_url = "http://server"
    posts = []
    session = type(
        "FakeSession", (), {"post": lambda self, url, json: _FakePost(posts, url, json)}
    )()
    client._get_session = AsyncMock(return_value=session)
    return client, posts


@pytest.mark.asyncio
async def test_improve_forwards_every_option():
    client, posts = _client_with_recorder()

    await client.improve(
        "docs",
        session_ids=["s1", "s2"],
        build_global_context_index=True,
        build_truth_subspace=True,
        review_conflicts=True,
        feedback_alpha=0.4,
        review_conflicts_config={"concurrent_batches": 4},
        distillation_mode="default",
        run_in_background=True,
    )

    url, payload = posts[0]
    assert url == "http://server/api/v1/improve"
    assert payload == {
        "dataset_name": "docs",
        "session_ids": ["s1", "s2"],
        "build_global_context_index": True,
        "build_truth_subspace": True,
        "review_conflicts": True,
        "feedback_alpha": 0.4,
        "review_conflicts_config": {"concurrent_batches": 4},
        "distillation_mode": "default",
        "run_in_background": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [None, {}, 0, "", []])
async def test_improve_leaves_validation_of_explicit_review_options_to_the_server(config):
    client, posts = _client_with_recorder()

    await client.improve("docs", review_conflicts_config=config)

    payload = posts[0][1]
    if config is None:
        assert "review_conflicts_config" not in payload
    else:
        assert payload["review_conflicts_config"] == config


@pytest.mark.asyncio
async def test_improve_sends_an_explicit_review_conflicts_false():
    """False must reach the server, or its on-by-default review would run anyway."""
    client, posts = _client_with_recorder()

    await client.improve("docs", review_conflicts=False)

    assert posts[0][1]["review_conflicts"] is False


@pytest.mark.asyncio
async def test_improve_defaults_send_only_the_dataset():
    client, posts = _client_with_recorder()
    dataset_id = uuid4()

    await client.improve(dataset_id)

    _, payload = posts[0]
    assert payload == {"dataset_id": str(dataset_id)}


@pytest.mark.asyncio
async def test_improve_forwards_deprecated_custom_task_names():
    """Deprecated for one release (SDK-1115): registry names, data and node_name cross the wire."""
    client, posts = _client_with_recorder()

    await client.improve(
        "docs",
        extraction_tasks=["extract_subgraph_chunks"],
        enrichment_tasks=["index_data_points"],
        data="seed text",
        node_name=["n1"],
    )

    _url, payload = posts[0]
    assert payload["extraction_tasks"] == ["extract_subgraph_chunks"]
    assert payload["enrichment_tasks"] == ["index_data_points"]
    assert payload["data"] == "seed text"
    assert payload["node_name"] == ["n1"]


@pytest.mark.asyncio
async def test_improve_refuses_options_that_cannot_cross_the_wire():
    """Task objects and the db-config overrides have no wire form; a loud
    error beats the server silently running without them."""
    client, posts = _client_with_recorder()

    with pytest.raises(ValueError, match="registry task names"):
        await client.improve("docs", extraction_tasks=[lambda: None])
    with pytest.raises(ValueError, match="node_type"):
        await client.improve("docs", node_type=object())
    assert posts == []


@pytest.mark.asyncio
async def test_improve_sends_the_index_config_only_when_given():
    client, posts = _client_with_recorder()

    await client.improve("docs", global_context_index_config={"documents_per_page": 10})
    await client.improve("docs")

    assert posts[0][1]["global_context_index_config"] == {"documents_per_page": 10}
    assert "global_context_index_config" not in posts[1][1]
