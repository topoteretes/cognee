import types
from uuid import NAMESPACE_OID, uuid4, uuid5

import pytest

from cognee.exceptions import CogneeValidationError
from cognee.modules.search.types import SearchType


def _make_user(user_id: str = "u1", tenant_id=None):
    return types.SimpleNamespace(id=user_id, tenant_id=tenant_id)


def _make_dataset(*, name="ds", tenant_id="t1", dataset_id=None, owner_id=None):
    return types.SimpleNamespace(
        id=dataset_id or uuid5(NAMESPACE_OID, name),
        name=name,
        tenant_id=uuid5(NAMESPACE_OID, tenant_id),
        owner_id=owner_id or uuid4(),
    )


@pytest.fixture
def api_search_mod():
    import importlib

    return importlib.import_module("cognee.api.v1.search.search")


@pytest.mark.asyncio
async def test_api_graph_search_passes_feedback_influence_to_search_function(
    monkeypatch, api_search_mod
):
    user = _make_user()
    dataset = _make_dataset()

    async def dummy_set_session_user_context_variable(_user):
        return None

    async def dummy_search_function(**kwargs):
        assert kwargs["feedback_influence"] == 0.4
        return ["ok"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", dummy_search_function)

    out = await api_search_mod.search(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        user=user,
        dataset_ids=[dataset.id],
        feedback_influence=0.4,
    )

    assert out == ["ok"]


@pytest.mark.asyncio
async def test_api_graph_search_omits_unspecified_triplet_penalty(monkeypatch, api_search_mod):
    user = _make_user()
    dataset = _make_dataset()

    async def dummy_set_session_user_context_variable(_user):
        return None

    async def dummy_search_function(**kwargs):
        assert kwargs["triplet_distance_penalty"] is None
        return ["ok"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", dummy_search_function)

    out = await api_search_mod.search(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        user=user,
        dataset_ids=[dataset.id],
    )

    assert out == ["ok"]


@pytest.mark.asyncio
async def test_api_code_search_merges_code_query_into_retriever_config(monkeypatch, api_search_mod):
    user = _make_user()
    dataset = _make_dataset()

    async def dummy_set_session_user_context_variable(_user):
        return None

    async def dummy_search_function(**kwargs):
        assert kwargs["retriever_specific_config"] == {
            "existing": True,
            "operation": "find_path",
            "target": "PaymentStore",
        }
        return [{"found": True}]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", dummy_search_function)

    result = await api_search_mod.search(
        query_text="CheckoutService",
        query_type=SearchType.CODE,
        user=user,
        dataset_ids=[dataset.id],
        retriever_specific_config={"existing": True},
        code_query={"operation": "find_path", "target": "PaymentStore"},
    )

    assert result == [{"found": True}]


@pytest.mark.asyncio
async def test_api_code_query_rejects_non_code_search(api_search_mod):
    with pytest.raises(CogneeValidationError, match="code_query requires"):
        await api_search_mod.search(
            query_text="CheckoutService",
            query_type=SearchType.CHUNKS,
            user=_make_user(),
            code_query={"operation": "explore"},
        )


def test_search_dto_carries_session_id_in_both_casings():
    """/v1/search previously dropped the session_id the cloud client already sends."""
    from cognee.api.v1.search.routers.get_search_router import SearchPayloadDTO

    assert SearchPayloadDTO(query="q", sessionId="s1").session_id == "s1"
    assert SearchPayloadDTO(query="q", session_id="s1").session_id == "s1"
    assert SearchPayloadDTO(query="q").session_id is None


@pytest.mark.asyncio
async def test_api_remote_search_forwards_session_id(monkeypatch, api_search_mod):
    """Remote branch of search() must forward session_id to the cloud client."""
    recorded = {}

    class DummyClient:
        async def search(self, query_text, **kwargs):
            recorded.update(kwargs)
            return ["ok"]

    import importlib

    serve_state = importlib.import_module("cognee.api.v1.serve.state")
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: DummyClient())

    out = await api_search_mod.search(
        query_text="q",
        query_type=SearchType.CHUNKS,
        user=_make_user(),
        session_id="s1",
    )

    assert out == ["ok"]
    assert recorded["session_id"] == "s1"
