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
async def test_api_search_passes_max_routed_datasets_to_search_function(
    monkeypatch, api_search_mod
):
    async def dummy_set_session_user_context_variable(_user):
        return None

    async def dummy_search_function(**kwargs):
        assert kwargs["dataset_ids"] is None
        assert kwargs["max_routed_datasets"] == 2
        return ["ok"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", dummy_search_function)

    out = await api_search_mod.search(
        query_text="q",
        query_type=SearchType.CHUNKS,
        user=_make_user(),
        max_routed_datasets=2,
    )

    assert out == ["ok"]


def _refuse_remote(monkeypatch):
    """A connected remote client that must never be reached: refusals happen first."""
    import importlib

    state_mod = importlib.import_module("cognee.api.v1.serve.state")

    class NeverCalled:
        async def search(self, *_args, **_kwargs):
            raise AssertionError("an invalid call must not reach the remote instance")

    monkeypatch.setattr(state_mod, "get_remote_client", lambda: NeverCalled())


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -3])
async def test_api_search_refuses_a_non_positive_max_routed_datasets(
    monkeypatch, api_search_mod, value
):
    _refuse_remote(monkeypatch)

    with pytest.raises(CogneeValidationError, match="positive integer"):
        await api_search_mod.search(
            query_text="q", query_type=SearchType.CHUNKS, max_routed_datasets=value
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope", [{"datasets": ["docs"]}, {"dataset_ids": [uuid4()]}, {"datasets": "docs"}]
)
async def test_api_search_refuses_max_routed_datasets_with_a_dataset_scope(
    monkeypatch, api_search_mod, scope
):
    _refuse_remote(monkeypatch)

    with pytest.raises(CogneeValidationError, match="no dataset"):
        await api_search_mod.search(
            query_text="q", query_type=SearchType.CHUNKS, max_routed_datasets=1, **scope
        )


@pytest.mark.asyncio
async def test_api_search_remote_client_forwards_max_routed_datasets(monkeypatch, api_search_mod):
    import importlib

    captured = {}

    class Remote:
        async def search(self, query_text, **kwargs):
            captured.update(kwargs)
            return []

    state_mod = importlib.import_module("cognee.api.v1.serve.state")
    monkeypatch.setattr(state_mod, "get_remote_client", lambda: Remote())

    await api_search_mod.search(query_text="q", query_type=SearchType.CHUNKS, max_routed_datasets=2)

    assert captured["max_routed_datasets"] == 2


@pytest.mark.asyncio
async def test_api_search_timeout_raises_when_exceeded(monkeypatch, api_search_mod):
    import asyncio

    async def dummy_set_session_user_context_variable(_user):
        return None

    async def slow_search_function(**_kwargs):
        await asyncio.sleep(1.0)
        return ["late"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", slow_search_function)

    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await api_search_mod.search(
            query_text="q",
            query_type=SearchType.CHUNKS,
            user=_make_user(),
            timeout=0.02,
        )


@pytest.mark.asyncio
async def test_api_search_timeout_from_env_var(monkeypatch, api_search_mod):
    import asyncio

    monkeypatch.setenv("COGNEE_SEARCH_TIMEOUT_SECONDS", "0.02")

    async def dummy_set_session_user_context_variable(_user):
        return None

    async def slow_search_function(**_kwargs):
        await asyncio.sleep(1.0)
        return ["late"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", slow_search_function)

    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await api_search_mod.search(
            query_text="q",
            query_type=SearchType.CHUNKS,
            user=_make_user(),
        )


@pytest.mark.asyncio
async def test_api_search_timeout_succeeds_within_bound(monkeypatch, api_search_mod):
    async def dummy_set_session_user_context_variable(_user):
        return None

    async def fast_search_function(**_kwargs):
        return ["ok"]

    monkeypatch.setattr(
        api_search_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    monkeypatch.setattr(api_search_mod, "search_function", fast_search_function)

    out = await api_search_mod.search(
        query_text="q",
        query_type=SearchType.CHUNKS,
        user=_make_user(),
        timeout=2.0,
    )

    assert out == ["ok"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_timeout", [0, -1, True, "not-a-number", float("nan"), float("inf")])
async def test_api_search_rejects_invalid_timeout(monkeypatch, api_search_mod, bad_timeout):
    _refuse_remote(monkeypatch)

    with pytest.raises(CogneeValidationError, match="positive number"):
        await api_search_mod.search(
            query_text="q",
            query_type=SearchType.CHUNKS,
            timeout=bad_timeout,
        )


@pytest.mark.asyncio
async def test_api_search_remote_client_respects_timeout(monkeypatch, api_search_mod):
    import asyncio
    import importlib

    class SlowRemote:
        async def search(self, _query_text, **_kwargs):
            await asyncio.sleep(1.0)
            return []

    state_mod = importlib.import_module("cognee.api.v1.serve.state")
    monkeypatch.setattr(state_mod, "get_remote_client", lambda: SlowRemote())

    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await api_search_mod.search(
            query_text="q",
            query_type=SearchType.CHUNKS,
            timeout=0.02,
        )
