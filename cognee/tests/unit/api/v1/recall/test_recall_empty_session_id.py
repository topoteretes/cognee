"""A blank session_id is no session (CLO-1780).

Passed on as it was, it reached the session layer, which rejected it on every call
and logged it as a failure. The plugins sent one on every graph-only recall.
"""

import importlib
import types
from uuid import uuid4

import pytest

from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.session.session_id import normalize_session_id
from cognee.modules.search.types import SearchType


@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_a_blank_session_id_is_no_session(session_id):
    assert normalize_session_id(session_id) is None


def test_a_real_session_id_is_kept():
    assert normalize_session_id("s1") == "s1"


@pytest.mark.parametrize("session_id", [123, uuid4()])
def test_a_session_id_that_is_not_a_string_is_refused(session_id):
    with pytest.raises(CogneeValidationError) as error:
        normalize_session_id(session_id)
    assert error.value.name == "InvalidSessionIdError"
    assert error.value.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["", "   "])
async def test_recall_with_a_blank_session_id_searches_without_a_session(monkeypatch, session_id):
    recall_mod = importlib.import_module("cognee.api.v1.recall.recall")
    captured = {}

    async def no_user_context(_user):
        return None

    async def fake_search(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(recall_mod, "set_session_user_context_variable", no_user_context)
    monkeypatch.setattr(
        importlib.import_module("cognee.api.v1.serve.state"), "get_remote_client", lambda: None
    )
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.search.methods.search"),
        "authorized_search",
        fake_search,
    )

    await recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        session_id=session_id,
        user=types.SimpleNamespace(id=uuid4(), tenant_id=None),
    )

    assert captured["session_id"] is None


@pytest.mark.asyncio
async def test_search_with_a_blank_session_id_searches_without_a_session(monkeypatch):
    search_mod = importlib.import_module("cognee.api.v1.search.search")
    captured = {}

    async def no_user_context(_user):
        return None

    async def fake_search(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(search_mod, "set_session_user_context_variable", no_user_context)
    monkeypatch.setattr(search_mod, "search_function", fake_search)

    await search_mod.search(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        user=types.SimpleNamespace(id=uuid4(), tenant_id=None),
        dataset_ids=[uuid4()],
        session_id="",
    )

    assert captured["session_id"] is None
