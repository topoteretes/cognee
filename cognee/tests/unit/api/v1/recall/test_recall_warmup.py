"""Tests for recall's graph-lane warm-up short-circuit."""

import importlib
import types
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from cognee.modules.recall.config import RecallConfig
from cognee.modules.recall.types.RecallResponse import RecallResponse, ResponseMarkerEntry
from cognee.modules.search.types import SearchType


def _make_user(user_id=None, tenant_id=None):
    return types.SimpleNamespace(id=user_id or uuid4(), tenant_id=tenant_id)


@pytest.fixture
def api_recall_mod():
    return importlib.import_module("cognee.api.v1.recall.recall")


@pytest.fixture
def graph_warmup_mod():
    return importlib.import_module("cognee.modules.recall.methods.graph_warmup")


@pytest.fixture
def recall_config_mod():
    return importlib.import_module("cognee.modules.recall.config")


@pytest.fixture
def no_remote_client(monkeypatch):
    serve_state = importlib.import_module("cognee.api.v1.serve.state")
    monkeypatch.setattr(serve_state, "get_remote_client", lambda: None)


@pytest.fixture(autouse=True)
def no_build_running(monkeypatch, api_recall_mod):
    """The empty-graph marker asks the memory status whether a build runs; none does."""

    async def idle(dataset_ids):
        return {}

    monkeypatch.setattr(api_recall_mod, "get_memory_status", idle)


@pytest.fixture
def stub_dataset_auth(monkeypatch):
    """Stub the pre-probe dataset authorization; returns the spy call list."""
    permission_methods = importlib.import_module("cognee.modules.users.permissions.methods")
    calls = []

    async def fake_get_specific_user_permission_datasets(user_id, permission_type, dataset_ids):
        calls.append((user_id, permission_type, dataset_ids))
        return [types.SimpleNamespace(id=dataset_id) for dataset_id in dataset_ids]

    monkeypatch.setattr(
        permission_methods,
        "get_specific_user_permission_datasets",
        fake_get_specific_user_permission_datasets,
    )
    return calls


@pytest.fixture
def stubbed_graph_lane(monkeypatch, api_recall_mod):
    """Stub everything downstream of the guard; returns the spy call list."""
    search_methods = importlib.import_module("cognee.modules.search.methods.search")
    search_operations = importlib.import_module("cognee.modules.search.operations")

    calls = []

    async def spy_authorized_search(**kwargs):
        calls.append(kwargs)
        return []

    async def dummy_log_search_history(*args, **kwargs):
        return None

    async def dummy_set_session_user_context_variable(_user):
        return None

    monkeypatch.setattr(search_methods, "authorized_search", spy_authorized_search)
    monkeypatch.setattr(search_operations, "log_search_history", dummy_log_search_history)
    monkeypatch.setattr(
        api_recall_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )
    return calls


def _use_config(monkeypatch, recall_config_mod, **overrides):
    config = RecallConfig(_env_file=None, **overrides)
    monkeypatch.setattr(recall_config_mod, "get_recall_config", lambda: config)


def _stub_count(monkeypatch, graph_warmup_mod, value):
    """Stub the build-status probe with count semantics: 0 = cold, >0 = warm."""
    calls = []

    async def counting_stub(user, dataset_ids):
        calls.append((user, dataset_ids))
        if isinstance(value, Exception):
            raise value
        if value and value > 0:
            return graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_WARM, value)
        return graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_NEVER_BUILT, 0)

    monkeypatch.setattr(graph_warmup_mod, "get_graph_build_status", counting_stub)
    return calls


def _stub_probe(monkeypatch, graph_warmup_mod, probe):
    """Stub the build-status probe with an explicit WarmupProbe."""
    calls = []

    async def probe_stub(user, dataset_ids):
        calls.append((user, dataset_ids))
        return probe

    monkeypatch.setattr(graph_warmup_mod, "get_graph_build_status", probe_stub)
    return calls


def test_shortcircuit_is_enabled_by_default():
    # The guard must be on for fresh installs with no env vars set; every
    # other test injects an explicit config, so only this pins the default.
    config = RecallConfig(_env_file=None)
    assert config.recall_warmup_shortcircuit is True
    assert config.recall_warmup_threshold == 1
    assert config.recall_warmup_cache_ttl == 60.0


class TestResponseUnion:
    def test_marker_entry_round_trips_through_union(self):
        adapter = TypeAdapter(list[RecallResponse])
        entries = adapter.validate_python(
            [
                {
                    "source": "system",
                    "status": "memory_warming_up",
                    "text": "memory still warming up, no graph data yet",
                    "datapoint_count": 0,
                    "threshold": 1,
                }
            ]
        )
        assert isinstance(entries[0], ResponseMarkerEntry)
        assert entries[0].status == "memory_warming_up"
        assert entries[0].datapoint_count == 0


@pytest.mark.asyncio
async def test_empty_graph_returns_marker_and_skips_search(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 0)
    search_methods = importlib.import_module("cognee.modules.search.methods.search")
    search_operations = importlib.import_module("cognee.modules.search.operations")

    authorized_calls = []
    history_calls = []

    async def spy_authorized_search(**kwargs):
        authorized_calls.append(kwargs)
        return []

    async def spy_log_search_history(*args, **kwargs):
        history_calls.append(args)

    async def dummy_set_session_user_context_variable(_user):
        return None

    monkeypatch.setattr(search_methods, "authorized_search", spy_authorized_search)
    monkeypatch.setattr(search_operations, "log_search_history", spy_log_search_history)
    monkeypatch.setattr(
        api_recall_mod,
        "set_session_user_context_variable",
        dummy_set_session_user_context_variable,
    )

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert len(out) == 1
    marker = out[0]
    assert isinstance(marker, ResponseMarkerEntry)
    assert marker.source == "system"
    assert marker.status == "memory_warming_up"
    assert marker.datapoint_count == 0
    assert marker.threshold == 1
    assert authorized_calls == []
    # No search ran, and the question memory could not answer is still logged,
    # with no results, so memory gaps can name it.
    assert [(call[0], call[1], call[3]) for call in history_calls] == [
        ("q", "GRAPH_COMPLETION", [])
    ]
    # The guard authorized the caller-supplied ids before probing.
    assert len(stub_dataset_auth) == 1


@pytest.mark.asyncio
async def test_warm_graph_runs_normal_search(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
    stub_dataset_auth,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 5)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert out == []
    assert len(stubbed_graph_lane) == 1


@pytest.mark.asyncio
async def test_probe_failure_fails_open(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
    stub_dataset_auth,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, RuntimeError("probe broke"))

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert out == []
    assert len(stubbed_graph_lane) == 1


@pytest.mark.asyncio
async def test_kill_switch_off_runs_search_even_when_cold(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
):
    _use_config(monkeypatch, recall_config_mod, recall_warmup_shortcircuit=False)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 0)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert out == []
    assert len(stubbed_graph_lane) == 1
    assert probe_calls == []


@pytest.mark.asyncio
async def test_cold_verdicts_are_never_cached(monkeypatch, graph_warmup_mod, recall_config_mod):
    # A cold verdict must not stick: a graph populated right after a cold
    # probe has to be searchable on the very next recall.
    _use_config(monkeypatch, recall_config_mod)
    probes = iter(
        [
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_NEVER_BUILT, 0),
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_WARM, 5),
        ]
    )
    probe_calls = []

    async def counting_stub(user, dataset_ids):
        probe_calls.append((user, dataset_ids))
        return next(probes)

    monkeypatch.setattr(graph_warmup_mod, "get_graph_build_status", counting_stub)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()
    dataset_ids = [uuid4()]

    assert await graph_warmup_mod.is_memory_warm(user, dataset_ids) == (False, 0)
    # Second call re-probes (no cached cold verdict) and sees the new data.
    assert await graph_warmup_mod.is_memory_warm(user, dataset_ids) == (True, 5)
    assert len(probe_calls) == 2


@pytest.mark.asyncio
async def test_ttl_cache_caches_warm_verdicts_too(monkeypatch, graph_warmup_mod, recall_config_mod):
    _use_config(monkeypatch, recall_config_mod)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 7)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    assert await graph_warmup_mod.is_memory_warm(user, None) == (True, 7)
    assert await graph_warmup_mod.is_memory_warm(user, None) == (True, 7)
    assert len(probe_calls) == 1


@pytest.mark.asyncio
async def test_a_staging_only_warm_is_not_cached_so_a_started_build_is_seen(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    """Staged data reads warm through the fail-safe; once cognify starts, the next recall must see it.

    A cached fail-safe warm would answer "run cognify" for the length of the TTL
    while the build is already running.
    """
    _use_config(monkeypatch, recall_config_mod)
    probes = iter(
        [
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_WARM, 5, staged_only=True),
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_NEVER_BUILT, 0),
        ]
    )

    async def probe_stub(user, dataset_ids):
        return next(probes)

    monkeypatch.setattr(graph_warmup_mod, "get_graph_build_status", probe_stub)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    first = await graph_warmup_mod.assess_memory_readiness(user, None)
    second = await graph_warmup_mod.assess_memory_readiness(user, None)

    assert first.is_warm and first.staged_only
    assert second.state == graph_warmup_mod.STATE_NEVER_BUILT


@pytest.mark.asyncio
async def test_expired_ttl_re_queries(monkeypatch, graph_warmup_mod, recall_config_mod):
    # TTL of 0 makes every cached (warm) verdict already expired.
    _use_config(monkeypatch, recall_config_mod, recall_warmup_cache_ttl=0.0)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 7)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    await graph_warmup_mod.is_memory_warm(user, None)
    await graph_warmup_mod.is_memory_warm(user, None)
    assert len(probe_calls) == 2


@pytest.mark.asyncio
async def test_empty_dataset_list_does_not_share_all_datasets_cache_key(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    # dataset_ids=[] and dataset_ids=None must map to distinct cache keys.
    _use_config(monkeypatch, recall_config_mod)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 7)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    assert await graph_warmup_mod.is_memory_warm(user, None) == (True, 7)
    # [] must not hit the cached "__all__" verdict.
    assert await graph_warmup_mod.is_memory_warm(user, []) == (True, 7)
    assert len(probe_calls) == 2


@pytest.mark.asyncio
async def test_threshold_above_probe_cap_is_clamped(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    # The probe is binary and reports at most _WARM_COUNT; a larger
    # threshold must not read every populated graph as cold.
    _use_config(monkeypatch, recall_config_mod, recall_warmup_threshold=2**40)
    _stub_count(monkeypatch, graph_warmup_mod, graph_warmup_mod._WARM_COUNT)
    graph_warmup_mod.clear_warmup_cache()

    warm, count = await graph_warmup_mod.is_memory_warm(_make_user(), None)
    assert warm is True
    assert count == graph_warmup_mod._WARM_COUNT


@pytest.mark.asyncio
async def test_unparseable_config_fails_the_graph_lane(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
):
    """The setting decides whether an empty graph answers or raises, so a value
    that does not parse fails the recall and names the field."""
    from pydantic import ValidationError

    monkeypatch.setenv("RECALL_WARMUP_THRESHOLD", "abc")
    monkeypatch.setattr(
        recall_config_mod, "get_recall_config", lambda: RecallConfig(_env_file=None)
    )
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 0)

    with pytest.raises(ValidationError, match="recall_warmup_threshold"):
        await api_recall_mod.recall(
            query_text="q",
            query_type=SearchType.GRAPH_COMPLETION,
            dataset_ids=[uuid4()],
            auto_route=False,
            user=_make_user(),
        )

    assert stubbed_graph_lane == []
    assert probe_calls == []


@pytest.mark.asyncio
async def test_unparseable_config_raises_from_the_readiness_probe(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    """The probe fails open on its own errors only; a config error is not one."""
    from pydantic import ValidationError

    monkeypatch.setenv("RECALL_WARMUP_THRESHOLD", "abc")
    monkeypatch.setattr(
        recall_config_mod, "get_recall_config", lambda: RecallConfig(_env_file=None)
    )
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 7)
    graph_warmup_mod.clear_warmup_cache()

    with pytest.raises(ValidationError, match="recall_warmup_threshold"):
        await graph_warmup_mod.assess_memory_readiness(_make_user(), None)

    assert probe_calls == []


@pytest.mark.asyncio
async def test_unparseable_config_stops_the_server_start(monkeypatch, recall_config_mod):
    """Fail the boot, not every later recall: a running server would answer each
    graph-lane POST /api/v1/recall with the route's generic 409, and only the server
    log would name the field."""
    from pydantic import ValidationError

    client_module = importlib.import_module("cognee.api.client")

    async def _noop(*args, **kwargs):
        return None

    # Packages re-export these names, shadowing the submodules; lifespan imports
    # them from the submodules at call time.
    for module_name, attr in (
        ("cognee.run_migrations", "run_migrations"),
        ("cognee.modules.users.methods", "get_default_user"),
        ("cognee.modules.cognify.recovery", "recover_stale_pipeline_runs_on_startup"),
        ("cognee.shared.utils", "flush_telemetry"),
    ):
        monkeypatch.setattr(importlib.import_module(module_name), attr, _noop)
    monkeypatch.setenv("RECALL_WARMUP_THRESHOLD", "abc")
    recall_config_mod.get_recall_config.cache_clear()

    started = False
    with pytest.raises(ValidationError, match="recall_warmup_threshold"):
        async with client_module.lifespan(client_module.app):
            started = True

    # Raised before the server serves, not when it stops.
    assert not started


@pytest.mark.asyncio
async def test_unauthorized_dataset_ids_raise_before_probe(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
):
    from cognee.modules.users.exceptions import PermissionDeniedError

    _use_config(monkeypatch, recall_config_mod)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 0)
    permission_methods = importlib.import_module("cognee.modules.users.permissions.methods")

    async def deny(user_id, permission_type, dataset_ids):
        raise PermissionDeniedError("no read permission")

    monkeypatch.setattr(permission_methods, "get_specific_user_permission_datasets", deny)

    with pytest.raises(PermissionDeniedError):
        await api_recall_mod.recall(
            query_text="q",
            query_type=SearchType.GRAPH_COMPLETION,
            dataset_ids=[uuid4()],
            auto_route=False,
            user=_make_user(),
        )

    assert probe_calls == []
    assert stubbed_graph_lane == []


@pytest.mark.asyncio
async def test_only_context_skips_guard(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
    stub_dataset_auth,
):
    _use_config(monkeypatch, recall_config_mod)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 0)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        only_context=True,
        user=_make_user(),
    )

    assert out == []
    assert len(stubbed_graph_lane) == 1
    assert probe_calls == []


@pytest.mark.asyncio
async def test_multi_source_cold_graph_returns_the_marker_after_the_merge(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stubbed_graph_lane,
    stub_dataset_auth,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 0)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        scope=["session", "graph"],
        user=_make_user(),
    )

    # The cold graph answers nothing, so the merge stays empty for the tools
    # "on_empty" fallback; the marker is appended after it, so the caller still
    # learns that the graph was not searched.
    assert [entry.source for entry in out] == ["system"]
    assert out[0].status == "memory_warming_up"
    assert stubbed_graph_lane == []


@pytest.mark.asyncio
async def test_probe_failure_verdict_is_not_cached(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    _use_config(monkeypatch, recall_config_mod)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, RuntimeError("boom"))
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    warm, count = await graph_warmup_mod.is_memory_warm(user, [uuid4()])
    assert warm is True
    assert count >= 1
    assert len(probe_calls) == 1


class TestGlobalConfigWiring:
    """cognee.config exposes the warm-up settings as runtime setters that
    mutate the same cached RecallConfig instance the guard reads."""

    def test_set_recall_config_updates_cached_instance(self):
        from cognee.api.v1.config.config import config as global_config
        from cognee.modules.recall.config import get_recall_config

        cfg = get_recall_config()
        original = cfg.to_dict()
        try:
            # String payloads (the CLI contract) must coerce to real types.
            global_config.set_recall_config(
                {
                    "recall_warmup_shortcircuit": "false",
                    "recall_warmup_threshold": "5",
                    "recall_warmup_cache_ttl": "1.5",
                }
            )
            assert cfg.recall_warmup_shortcircuit is False
            assert cfg.recall_warmup_threshold == 5
            assert cfg.recall_warmup_cache_ttl == 1.5
            # The guard reads the same lru_cached instance the setter mutated.
            assert get_recall_config() is cfg
        finally:
            global_config.set_recall_config(original)

    def test_generic_set_and_get_cover_warmup_keys(self):
        from cognee.api.v1.config.config import config as global_config
        from cognee.modules.recall.config import get_recall_config

        original = get_recall_config().to_dict()
        try:
            global_config.set("recall_warmup_shortcircuit", "true")
            global_config.set("recall_warmup_threshold", 3)
            global_config.set("recall_warmup_cache_ttl", "30")
            assert global_config.get("recall_warmup_shortcircuit") is True
            assert global_config.get("recall_warmup_threshold") == 3
            assert global_config.get("recall_warmup_cache_ttl") == 30.0
            assert global_config.get_all()["recall_warmup_shortcircuit"] is True
        finally:
            global_config.set_recall_config(original)

    def test_invalid_values_are_rejected(self):
        from cognee.api.v1.config.config import config as global_config
        from cognee.modules.recall.config import get_recall_config

        original = get_recall_config().to_dict()
        try:
            with pytest.raises(ValueError):
                global_config.set_recall_warmup_shortcircuit("not-a-bool")
            with pytest.raises(ValueError):
                global_config.set_recall_warmup_threshold(0)
            with pytest.raises(ValueError):
                global_config.set_recall_warmup_cache_ttl(-1)
            assert get_recall_config().to_dict() == original
        finally:
            global_config.set_recall_config(original)


@pytest.mark.asyncio
async def test_build_failed_returns_diagnostic_marker(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """A failed build yields a build_failed marker carrying the classified cause.

    Previously an ERRORED run read as 'warm' and recall returned empty results
    with no explanation — the exact dead end that turns a failed first cognify
    into churn.
    """
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(
        monkeypatch,
        graph_warmup_mod,
        graph_warmup_mod.WarmupProbe(
            graph_warmup_mod.STATE_BUILD_FAILED,
            0,
            error_class="AuthenticationError",
            error_message="invalid api key",
        ),
    )
    graph_warmup_mod.clear_warmup_cache()

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert len(out) == 1
    marker = out[0]
    assert marker.status == "build_failed"
    assert marker.error_class == "AuthenticationError"
    assert "AuthenticationError: invalid api key" in marker.text
    assert stubbed_graph_lane == []


@pytest.mark.asyncio
async def test_nothing_added_returns_the_empty_marker_without_waiting_text(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """A fresh install or an empty dataset says memory_empty, not warming up.

    Nothing is building there, so a client that waits on ``memory_warming_up``
    would wait forever; the marker says to add data and run cognify.
    """
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(
        monkeypatch, graph_warmup_mod, graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_EMPTY, 0)
    )
    graph_warmup_mod.clear_warmup_cache()

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert len(out) == 1
    assert out[0].status == "memory_empty"
    assert "nothing has been added" in out[0].text
    assert "warming up" not in out[0].text
    assert stubbed_graph_lane == []


@pytest.mark.asyncio
async def test_cold_states_are_not_cached_but_warm_is(
    monkeypatch, graph_warmup_mod, recall_config_mod
):
    _use_config(monkeypatch, recall_config_mod)
    probes = iter(
        [
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_BUILD_FAILED, 0, error_class="X"),
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_WARM, 9),
            # Would be returned on a third probe call — must never be reached,
            # because the warm verdict above is cached.
            graph_warmup_mod.WarmupProbe(graph_warmup_mod.STATE_NEVER_BUILT, 0),
        ]
    )
    calls = []

    async def probe_stub(user, dataset_ids):
        calls.append(1)
        return next(probes)

    monkeypatch.setattr(graph_warmup_mod, "get_graph_build_status", probe_stub)
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    first = await graph_warmup_mod.assess_memory_readiness(user, None)
    assert first.state == graph_warmup_mod.STATE_BUILD_FAILED
    second = await graph_warmup_mod.assess_memory_readiness(user, None)
    assert second.state == graph_warmup_mod.STATE_WARM
    third = await graph_warmup_mod.assess_memory_readiness(user, None)
    assert third.state == graph_warmup_mod.STATE_WARM
    assert len(calls) == 2


# --- partially built memory (SDK-397) ---------------------------------------


def _partial_probe(graph_warmup_mod, memory_state, **kwargs):
    return graph_warmup_mod.WarmupProbe(
        graph_warmup_mod.STATE_PARTIAL,
        0,
        memory_state=memory_state,
        message=f"Memory is {memory_state}.",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_a_graph_search_on_indexed_chunks_becomes_a_chunk_completion(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """Recall's own pick needs the graph, which has nothing yet: it answers from the chunks
    the indexing pipeline stored, and says so."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "extracting"))
    graph_warmup_mod.clear_warmup_cache()
    router = importlib.import_module("cognee.api.v1.recall.query_router")
    monkeypatch.setattr(
        router,
        "route_query",
        lambda query, constraints=None: types.SimpleNamespace(
            search_type=SearchType.GRAPH_COMPLETION,
            rule="relational",
            only_context=False,
            retriever_config=None,
        ),
    )

    out = await api_recall_mod.recall(query_text="q", dataset_ids=[uuid4()], user=_make_user())

    assert stubbed_graph_lane[0]["query_type"] == SearchType.RAG_COMPLETION
    marker = out[-1]
    assert isinstance(marker, ResponseMarkerEntry)
    assert marker.status == "memory_extracting"
    assert "chunk-level search" in marker.text
    assert "Memory is extracting." in marker.text


@pytest.mark.asyncio
async def test_without_an_llm_the_chunk_completion_returns_its_context(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """The chunk-level fallback is a completion type: with no LLM it runs with
    only_context=True, as the router runs every completion type then."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "extracting"))
    graph_warmup_mod.clear_warmup_cache()
    router = importlib.import_module("cognee.api.v1.recall.query_router")
    monkeypatch.setattr(
        router.RoutingConstraints,
        "from_config",
        classmethod(
            lambda cls, llm_config=None, node_type=None, node_name=None: cls(llm_available=False)
        ),
    )
    monkeypatch.setattr(
        router,
        "route_query",
        lambda query, constraints=None: types.SimpleNamespace(
            search_type=SearchType.GRAPH_COMPLETION,
            rule="relational",
            only_context=False,
            retriever_config=None,
        ),
    )

    await api_recall_mod.recall(query_text="q", dataset_ids=[uuid4()], user=_make_user())

    assert stubbed_graph_lane[0]["query_type"] == SearchType.RAG_COMPLETION
    assert stubbed_graph_lane[0]["only_context"] is True


@pytest.mark.asyncio
async def test_a_chunk_level_pick_is_kept_on_partial_memory(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "indexed"))
    graph_warmup_mod.clear_warmup_cache()

    out = await api_recall_mod.recall(
        query_text="q", dataset_ids=[uuid4()], auto_route=False, user=_make_user()
    )

    assert stubbed_graph_lane[0]["query_type"] in api_recall_mod._CHUNK_LEVEL_TYPES
    assert out[-1].status == "memory_indexed"


@pytest.mark.asyncio
async def test_an_explicit_query_type_is_honoured_on_partial_memory(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "extracting"))
    graph_warmup_mod.clear_warmup_cache()

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        user=_make_user(),
    )

    assert stubbed_graph_lane[0]["query_type"] == SearchType.GRAPH_COMPLETION
    assert out[-1].status == "memory_extracting"


@pytest.mark.asyncio
async def test_a_search_with_nothing_to_read_returns_the_marker(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(
        monkeypatch,
        graph_warmup_mod,
        _partial_probe(
            graph_warmup_mod,
            "extraction_failed",
            error_class="AuthenticationError",
            error_message="invalid api key",
        ),
    )
    graph_warmup_mod.clear_warmup_cache()
    search_methods = importlib.import_module("cognee.modules.search.methods.search")

    async def _no_data(**kwargs):
        raise NoDataError("nothing stored")

    monkeypatch.setattr(search_methods, "authorized_search", _no_data)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        user=_make_user(),
    )

    assert len(out) == 1
    assert out[0].status == "memory_extraction_failed"
    assert out[0].error_class == "AuthenticationError"


@pytest.mark.asyncio
async def test_partial_verdicts_are_never_cached(monkeypatch, graph_warmup_mod, recall_config_mod):
    _use_config(monkeypatch, recall_config_mod)
    calls = _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "indexed"))
    graph_warmup_mod.clear_warmup_cache()
    user = _make_user()

    first = await graph_warmup_mod.assess_memory_readiness(user, None)
    second = await graph_warmup_mod.assess_memory_readiness(user, None)

    assert first.state == second.state == graph_warmup_mod.STATE_PARTIAL
    assert len(calls) == 2


# --- CLO-1781: the search, not the probe, finds every searched graph empty ---


def _search_finds_no_memory(monkeypatch, graphs_empty, data_item_count=0):
    """authorized_search over datasets whose retrievers raise NoDataError.

    The outcomes go through the real ``_collect_dataset_results``; only the
    per-dataset retrieval is faked. ``graphs_empty`` holds one flag per dataset:
    an empty knowledge graph, or a populated graph whose retriever found nothing
    to search (RAG's missing chunk collection). Returns the spy call list.
    """
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    search_methods = importlib.import_module("cognee.modules.search.methods.search")
    calls = []

    async def no_memory_search(**kwargs):
        calls.append(kwargs)
        outcomes = [
            search_methods.DatasetNoDataError(
                types.SimpleNamespace(name=f"agent_sessions_{index}", id=uuid4(), tenant_id=None),
                NoDataError("The knowledge graph is empty.")
                if empty
                else NoDataError("No data found in the system, please add data first."),
                graph_is_empty=empty,
                data_item_count=data_item_count,
            )
            for index, empty in enumerate(graphs_empty)
        ]
        return search_methods._collect_dataset_results(
            outcomes,
            query_type=kwargs["query_type"],
            query_text=kwargs["query_text"],
            only_context=kwargs["only_context"],
        )

    monkeypatch.setattr(search_methods, "authorized_search", no_memory_search)
    return calls


@pytest.mark.asyncio
async def test_only_context_on_an_empty_graph_returns_nothing_instead_of_404(
    monkeypatch,
    api_recall_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    caplog,
):
    """The agent plugins' per-prompt call: only_context skips the probe, so the
    search finds the empty graph. Plugins inject every item's text as memory, so
    they get no marker; recall's log says what it answered instead."""
    _use_config(monkeypatch, recall_config_mod)
    calls = _search_finds_no_memory(monkeypatch, [True])

    with caplog.at_level("INFO"):
        out = await api_recall_mod.recall(
            query_text="q",
            query_type=SearchType.GRAPH_COMPLETION,
            dataset_ids=[uuid4()],
            auto_route=False,
            only_context=True,
            user=_make_user(),
        )

    assert out == []
    assert len(calls) == 1
    assert any(
        record.name == "recall"
        and "every searched knowledge graph empty" in record.getMessage()
        and "no graph results" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_graph_the_probe_calls_warm_but_the_search_finds_empty_returns_the_marker(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """Staged data with no cognify: the probe sees only staging runs and calls the
    memory warm, the search finds the graph empty. Same state as the cold path, so
    the same marker, with the search's reason as its text."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 1)
    graph_warmup_mod.clear_warmup_cache()
    _search_finds_no_memory(monkeypatch, [True], data_item_count=3)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert len(out) == 1
    marker = out[0]
    assert isinstance(marker, ResponseMarkerEntry)
    assert marker.source == "system"
    assert marker.status == "memory_staged"
    assert marker.datapoint_count == 0
    assert marker.text.startswith("No searchable memory in dataset 'agent_sessions_0'")
    assert "holds 3 data item(s)" in marker.text
    assert "run cognify" in marker.text


@pytest.mark.asyncio
async def test_a_search_that_finds_nothing_added_returns_the_empty_status(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """Nothing was added: no cognify will build anything, so the marker says
    ``memory_empty``, the state the memory status endpoint reports, not a wait."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 1)
    graph_warmup_mod.clear_warmup_cache()
    _search_finds_no_memory(monkeypatch, [True], data_item_count=0)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        user=_make_user(),
    )

    assert [marker.status for marker in out] == ["memory_empty"]


def test_the_empty_graph_status_is_staged_when_any_searched_dataset_holds_data(api_recall_mod):
    """One dataset with data that was never built is enough to say run cognify; no
    dataset at all, or only datasets with nothing added, is empty."""

    def searched(*item_counts):
        from cognee.modules.retrieval.exceptions.exceptions import NoDataError

        search_mod = importlib.import_module("cognee.modules.search.methods.search")
        return search_mod.NoSearchableMemoryError(
            [
                search_mod.DatasetNoDataError(
                    types.SimpleNamespace(name=f"d{index}", id=uuid4(), tenant_id=None),
                    NoDataError("The knowledge graph is empty."),
                    graph_is_empty=True,
                    data_item_count=count,
                )
                for index, count in enumerate(item_counts)
            ]
        )

    assert api_recall_mod._empty_graph_status(searched()) == "memory_empty"
    assert api_recall_mod._empty_graph_status(searched(0, 0)) == "memory_empty"
    assert api_recall_mod._empty_graph_status(searched(0, 4)) == "memory_staged"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("states", "status"),
    [
        pytest.param(["ready"], "memory_staged", id="nothing-running-is-staged"),
        pytest.param(["extracting"], "memory_warming_up", id="a-build-runs"),
        pytest.param(["indexing", "ready"], "memory_warming_up", id="one-of-two-builds"),
    ],
)
async def test_the_empty_graph_marker_says_wait_when_any_searched_dataset_builds(
    monkeypatch, api_recall_mod, states, status
):
    """The memory status of the searched datasets decides wait against run cognify."""
    from cognee.modules.cognify.memory_status import MemoryStatus
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    search_mod = importlib.import_module("cognee.modules.search.methods.search")
    datasets = [types.SimpleNamespace(name=f"d{i}", id=uuid4(), tenant_id=None) for i in states]
    error = search_mod.NoSearchableMemoryError(
        [
            search_mod.DatasetNoDataError(
                dataset,
                NoDataError("The knowledge graph is empty."),
                graph_is_empty=True,
                data_item_count=1,
            )
            for dataset in datasets
        ]
    )

    async def memory_status(dataset_ids):
        assert dataset_ids == [dataset.id for dataset in datasets]
        return {
            str(dataset.id): MemoryStatus(state=state, search_level="none", message="")
            for dataset, state in zip(datasets, states)
        }

    monkeypatch.setattr(api_recall_mod, "get_memory_status", memory_status)

    marker = await api_recall_mod._empty_graph_marker(error, RecallConfig(_env_file=None))

    assert marker.status == status
    assert ("run cognify" in marker.text) == (status == "memory_staged")


@pytest.mark.asyncio
@pytest.mark.parametrize("sources", [["graph"], ["session", "graph"]])
async def test_only_context_on_an_empty_graph_does_not_read_the_memory_status(
    monkeypatch,
    api_recall_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    sources,
):
    """An only_context caller gets no marker, so recall never asks the memory
    status for one; a failing status read cannot fail the per-prompt call."""
    _use_config(monkeypatch, recall_config_mod)
    _search_finds_no_memory(monkeypatch, [True])
    status_reads = []

    async def failing_status(dataset_ids):
        status_reads.append(dataset_ids)
        raise RuntimeError("relational read failed")

    monkeypatch.setattr(api_recall_mod, "get_memory_status", failing_status)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        only_context=True,
        scope=sources,
        user=_make_user(),
    )

    assert out == []
    assert status_reads == []


@pytest.mark.asyncio
async def test_only_context_multi_source_on_an_empty_graph_gets_no_marker(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """Agent plugins call recall with only_context and inject every item they get."""
    _use_config(monkeypatch, recall_config_mod)
    graph_warmup_mod.clear_warmup_cache()
    _search_finds_no_memory(monkeypatch, [True])

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        only_context=True,
        scope=["session", "graph"],
        user=_make_user(),
    )

    assert out == []


@pytest.mark.asyncio
async def test_multi_source_recall_on_an_empty_graph_keeps_the_session_hits(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    """The graph lane adds no results and no longer raises, so the session lane's
    hits reach the caller instead of being lost to a 404, and the marker says
    the graph was empty."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 1)
    graph_warmup_mod.clear_warmup_cache()
    calls = _search_finds_no_memory(monkeypatch, [True])
    session_hit = api_recall_mod.ResponseQAEntry(
        time="2026-01-01T00:00:00+00:00",
        question="q",
        context="",
        answer="from the session",
        source="session",
    )

    async def one_session_hit(**kwargs):
        return [session_hit]

    monkeypatch.setattr(api_recall_mod, "_search_session", one_session_hit)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        auto_route=False,
        session_id="s",
        scope=["session", "graph"],
        user=_make_user(),
    )

    assert out[0] == session_hit
    assert [entry.source for entry in out] == ["session", "system"]
    assert out[1].status == "memory_empty"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_multi_source_recall_on_partial_memory_with_nothing_to_read_gets_the_marker(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
):
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "indexed"))
    graph_warmup_mod.clear_warmup_cache()
    search_methods = importlib.import_module("cognee.modules.search.methods.search")

    async def _no_data(**kwargs):
        raise NoDataError("nothing stored")

    monkeypatch.setattr(search_methods, "authorized_search", _no_data)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        scope=["session", "graph"],
        user=_make_user(),
    )

    assert [(entry.source, entry.status) for entry in out] == [("system", "memory_indexed")]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [["graph"], ["session", "graph"]])
async def test_partial_memory_with_an_empty_search_result_gets_the_marker_in_every_scope(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    scope,
):
    """A search that returns nothing (no raise) on a partially built memory says why."""
    _use_config(monkeypatch, recall_config_mod)
    _stub_probe(monkeypatch, graph_warmup_mod, _partial_probe(graph_warmup_mod, "indexed"))
    graph_warmup_mod.clear_warmup_cache()
    search_methods = importlib.import_module("cognee.modules.search.methods.search")

    async def _nothing(**kwargs):
        return []

    monkeypatch.setattr(search_methods, "authorized_search", _nothing)

    out = await api_recall_mod.recall(
        query_text="q",
        query_type=SearchType.GRAPH_COMPLETION,
        dataset_ids=[uuid4()],
        scope=scope,
        user=_make_user(),
    )

    assert [(entry.source, entry.status) for entry in out] == [("system", "memory_indexed")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "graphs_empty",
    [
        pytest.param([False], id="populated-graph-without-a-collection"),
        pytest.param([True, False], id="populated-graph-without-a-collection-beside-an-empty-one"),
    ],
)
@pytest.mark.parametrize("only_context", [False, True])
async def test_a_populated_graph_the_retriever_cannot_search_still_raises(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    graphs_empty,
    only_context,
):
    """Nothing to build there: the graph exists and a collection is missing, so the
    404 that names the dataset and the retriever's reason stays."""
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 1)
    graph_warmup_mod.clear_warmup_cache()
    _search_finds_no_memory(monkeypatch, graphs_empty)

    with pytest.raises(NoDataError) as raised:
        await api_recall_mod.recall(
            query_text="q",
            query_type=SearchType.GRAPH_COMPLETION,
            dataset_ids=[uuid4()],
            auto_route=False,
            only_context=only_context,
            user=_make_user(),
        )

    assert raised.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("only_context", [False, True])
async def test_kill_switch_off_keeps_the_404_on_an_empty_graph(
    monkeypatch,
    api_recall_mod,
    graph_warmup_mod,
    recall_config_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    only_context,
):
    from cognee.modules.retrieval.exceptions.exceptions import NoDataError

    _use_config(monkeypatch, recall_config_mod, recall_warmup_shortcircuit=False)
    probe_calls = _stub_count(monkeypatch, graph_warmup_mod, 0)
    _search_finds_no_memory(monkeypatch, [True])

    with pytest.raises(NoDataError):
        await api_recall_mod.recall(
            query_text="q",
            query_type=SearchType.GRAPH_COMPLETION,
            dataset_ids=[uuid4()],
            auto_route=False,
            only_context=only_context,
            user=_make_user(),
        )

    assert probe_calls == []


@pytest.mark.parametrize("only_context", [False, True])
@pytest.mark.parametrize("empty_graph", [False, True])
def test_empty_graph_http_contract_through_real_exception_handler(
    monkeypatch,
    recall_config_mod,
    graph_warmup_mod,
    no_remote_client,
    stub_dataset_auth,
    stubbed_graph_lane,
    only_context,
    empty_graph,
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cognee.api.client import exception_handler
    from cognee.exceptions import CogneeApiError

    _use_config(monkeypatch, recall_config_mod)
    _stub_count(monkeypatch, graph_warmup_mod, 1)
    graph_warmup_mod.clear_warmup_cache()
    _search_finds_no_memory(monkeypatch, [empty_graph], data_item_count=1)
    router_mod = importlib.import_module("cognee.api.v1.recall.routers.get_recall_router")
    app = FastAPI()
    app.add_exception_handler(CogneeApiError, exception_handler)
    app.include_router(router_mod.get_recall_router(), prefix="/api/v1/recall")
    app.dependency_overrides[router_mod.get_authenticated_user] = _make_user
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/recall",
            json={
                "query": "What do you remember?",
                "scope": ["graph"],
                "search_type": "GRAPH_COMPLETION",
                "dataset_ids": [str(uuid4())],
                "only_context": only_context,
            },
        )
    if not empty_graph:
        assert response.status_code == 404
        assert "NoDataError" in response.json()["detail"]
    else:
        assert response.status_code == 200, response.text
        if only_context:
            assert response.json() == []
        else:
            marker = response.json()[0]
            assert marker["source"] == "system"
            assert marker["status"] == "memory_staged"
            assert "run cognify" in marker["text"]
