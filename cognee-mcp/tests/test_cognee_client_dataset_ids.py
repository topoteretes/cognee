"""API-mode recall and search send dataset IDs so read-only users can reach shared datasets."""

import json

import httpx
import pytest
from src.cognee_client import CogneeClient

OWNED = {"id": "11111111-1111-1111-1111-111111111111", "name": "team_docs"}
SHARED = {"id": "22222222-2222-2222-2222-222222222222", "name": "shared_docs"}
VISIBLE = [OWNED, SHARED]


def make_client(visible=VISIBLE):
    """A client whose API is a mock transport; returns (client, posted bodies)."""
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/datasets/":
            return httpx.Response(200, json=visible)
        posted.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=[])

    client = CogneeClient(api_url="http://test", api_token="key")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, posted


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["recall", "search"])
async def test_no_datasets_sends_every_visible_id(method):
    client, posted = make_client()
    args = {"query_text": "q"} | ({"query_type": "CHUNKS"} if method == "search" else {})
    await getattr(client, method)(**args)
    _, body = posted[0]
    assert body["dataset_ids"] == [OWNED["id"], SHARED["id"]]
    assert "datasets" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["recall", "search"])
async def test_explicit_names_resolve_to_ids(method):
    client, posted = make_client()
    args = {"query_text": "q", "datasets": ["shared_docs"]}
    if method == "search":
        args["query_type"] = "CHUNKS"
    await getattr(client, method)(**args)
    _, body = posted[0]
    assert body["dataset_ids"] == [SHARED["id"]]
    assert "datasets" not in body


@pytest.mark.asyncio
async def test_unknown_name_is_sent_as_name_so_the_server_reports_it():
    client, posted = make_client()
    await client.recall("q", datasets=["shared_docs", "missing"])
    _, body = posted[0]
    assert body["datasets"] == ["shared_docs", "missing"]
    assert "dataset_ids" not in body


@pytest.mark.asyncio
async def test_duplicate_names_give_each_id_once():
    client, posted = make_client()
    await client.recall("q", datasets=["team_docs", "team_docs"])
    assert posted[0][1]["dataset_ids"] == [OWNED["id"]]


@pytest.mark.asyncio
async def test_same_name_owned_and_shared_sends_both_ids():
    other = {"id": "33333333-3333-3333-3333-333333333333", "name": "team_docs"}
    client, posted = make_client([OWNED, other])
    await client.recall("q", datasets=["team_docs"])
    assert posted[0][1]["dataset_ids"] == [OWNED["id"], other["id"]]


@pytest.mark.asyncio
async def test_session_only_recall_stays_unscoped_and_skips_listing():
    client, posted = make_client()
    await client.recall("q", session_id="s1")
    _, body = posted[0]
    assert "datasets" not in body
    assert "dataset_ids" not in body
    assert body["session_id"] == "s1"


@pytest.mark.asyncio
async def test_nothing_visible_sends_no_scope():
    client, posted = make_client([])
    await client.recall("q")
    _, body = posted[0]
    assert "datasets" not in body
    assert "dataset_ids" not in body


@pytest.mark.asyncio
async def test_dataset_without_id_falls_back_to_names():
    client, posted = make_client([{"name": "team_docs"}])
    await client.recall("q")
    _, body = posted[0]
    assert body["datasets"] == ["team_docs"]
