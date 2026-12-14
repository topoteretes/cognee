import asyncio
import importlib
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

from cognee.api.v1.session import SessionQAEntry
from cognee.exceptions import CogneeValidationError
from cognee.modules.recall.types.RecallResponse import ResponseQAEntry
from cognee.modules.retrieval.broad_retriever import BroadLimitError, BroadNoTextError
from cognee.modules.retrieval.broad_store import BroadQueryError
from cognee.modules.retrieval.code_retriever import CodeGraphUnavailableError, CodeSeedNotFoundError
from cognee.modules.retrieval.exceptions.exceptions import NoDataError
from cognee.modules.search.models.SearchResultPayload import SearchResultPayload
from cognee.modules.search.types import SearchType

# Datasets in this module are stand-ins that exist in no database; entering their
# database context (which remember's session writes now do) is stubbed, and so is
# reserving the runs of a permanent remember.
pytestmark = pytest.mark.usefixtures("stub_dataset_context", "stub_run_reservation")

# Import actual modules via importlib to avoid __init__.py name shadowing.
# Several __init__.py files re-export functions with the same name as their
# module (e.g., `from .get_session_manager import get_session_manager`),
# which causes mock.patch()'s getattr-based resolution to find the function
# instead of the submodule on Python ≤3.12.
_mod_sm = importlib.import_module("cognee.infrastructure.session.get_session_manager")
_pkg_improve = importlib.import_module("cognee.api.v1.improve")
_mod_query_router = importlib.import_module("cognee.api.v1.recall.query_router")
_mod_search_methods = importlib.import_module("cognee.modules.search.methods.search")


@contextmanager
def _patch_remember_startup():
    with (
        patch("cognee.modules.migrations.startup.run_migrations_and_block", new=AsyncMock()),
        patch("cognee.modules.engine.operations.setup.setup", new=AsyncMock()),
    ):
        yield


def _get_remember_module():
    return importlib.import_module("cognee.api.v1.remember.remember")


def _get_improve_module():
    return importlib.import_module("cognee.api.v1.improve")


def _get_query_router_module():
    return importlib.import_module("cognee.api.v1.recall.query_router")


# ---------------------------------------------------------------------------
# remember() passes session_ids to improve()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remember_passes_session_ids_to_improve():
    """When self_improvement=True and session_ids given, improve() receives them."""
    improve_calls = []

    async def mock_improve(**kwargs):
        improve_calls.append(kwargs)

    mock_user = MagicMock()
    mock_user.id = "u1"

    with (
        _patch_remember_startup(),
        patch("cognee.api.v1.add.add", AsyncMock()),
        patch("cognee.api.v1.cognify.cognify", AsyncMock(return_value={"status": "ok"})),
        patch.object(_pkg_improve, "improve", mock_improve),
        patch(
            "cognee.modules.users.methods.get_default_user",
            AsyncMock(return_value=mock_user),
        ),
        patch.object(
            _get_remember_module(),
            "resolve_authorized_user_datasets",
            AsyncMock(return_value=(mock_user, "")),
        ),
    ):
        from cognee.api.v1.remember.remember import remember

        await remember(
            "test data",
            dataset_name="test_ds",
            self_improvement=True,
            session_ids=["s1", "s2"],
        )

    assert len(improve_calls) == 1
    assert improve_calls[0]["session_ids"] == ["s1", "s2"]
    assert improve_calls[0]["dataset"] == "test_ds"


@pytest.mark.asyncio
async def test_remember_no_session_ids_skips_in_improve():
    """When session_ids not provided, improve() is called without them."""
    improve_calls = []

    async def mock_improve(**kwargs):
        improve_calls.append(kwargs)

    mock_user = MagicMock()
    mock_user.id = "u1"

    with (
        _patch_remember_startup(),
        patch("cognee.api.v1.add.add", AsyncMock()),
        patch("cognee.api.v1.cognify.cognify", AsyncMock(return_value={"status": "ok"})),
        patch.object(_pkg_improve, "improve", mock_improve),
        patch(
            "cognee.modules.users.methods.get_default_user",
            AsyncMock(return_value=mock_user),
        ),
        patch.object(
            _get_remember_module(),
            "resolve_authorized_user_datasets",
            AsyncMock(return_value=(mock_user, "")),
        ),
    ):
        from cognee.api.v1.remember.remember import remember

        await remember("test data", self_improvement=True)

    assert len(improve_calls) == 1
    assert "session_ids" not in improve_calls[0]


# ---------------------------------------------------------------------------
# RememberResult
# ---------------------------------------------------------------------------


class TestRememberResult:
    def test_repr_basic(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="test")
        assert "completed" in repr(r)
        assert "test" in repr(r)

    def test_repr_includes_elapsed(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="test")
        r.elapsed_seconds = 4.2
        assert "elapsed=4.2s" in repr(r)

    def test_repr_includes_error(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="errored", dataset_name="test")
        r.error = "something broke"
        assert "something broke" in repr(r)

    def test_bool_completed_is_true(self):
        from cognee.api.v1.remember.remember import RememberResult

        assert bool(RememberResult(status="completed", dataset_name="x"))
        assert bool(RememberResult(status="session_stored", dataset_name="x"))

    def test_bool_running_is_false(self):
        from cognee.api.v1.remember.remember import RememberResult

        assert not bool(RememberResult(status="running", dataset_name="x"))
        assert not bool(RememberResult(status="errored", dataset_name="x"))

    def test_done_without_task(self):
        from cognee.api.v1.remember.remember import RememberResult

        assert RememberResult(status="completed", dataset_name="x").done is True
        assert RememberResult(status="errored", dataset_name="x").done is True
        assert RememberResult(status="running", dataset_name="x").done is False

    def test_done_with_task(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="x")
        mock_task = MagicMock()
        mock_task.done.return_value = False
        r._task = mock_task
        assert r.done is False

        mock_task.done.return_value = True
        assert r.done is True

    @pytest.mark.asyncio
    async def test_await_completed_returns_self(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x")
        result = await r
        assert result is r

    @pytest.mark.asyncio
    async def test_await_background_task(self):
        """Awaiting a result with a background task waits for the task."""
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="x")
        completed = False

        async def background():
            nonlocal completed
            await asyncio.sleep(0.01)
            r.status = "completed"
            completed = True

        r._task = asyncio.create_task(background())
        assert not completed
        result = await r
        assert result is r
        assert completed
        assert r.status == "completed"

    def test_resolve_extracts_pipeline_info(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="test")

        mock_run_info = MagicMock()
        mock_run_info.status = "PipelineRunCompleted"
        mock_run_info.pipeline_run_id = UUID("12345678-1234-1234-1234-123456789abc")

        ds_id = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        r._resolve({ds_id: mock_run_info})

        assert r.status == "completed"
        assert r.dataset_id == str(ds_id)
        assert r.pipeline_run_id == str(mock_run_info.pipeline_run_id)
        assert r.raw_result is not None
        assert r.elapsed_seconds is not None
        assert r.elapsed_seconds >= 0

    def test_resolve_extracts_item_info(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="test")

        mock_data_item = MagicMock()
        mock_data_item.id = UUID("11111111-2222-3333-4444-555555555555")
        mock_data_item.name = "einstein.txt"
        mock_data_item.content_hash = "abc123"
        mock_data_item.token_count = 42
        mock_data_item.mime_type = "text/plain"
        mock_data_item.data_size = 1024

        mock_run_info = MagicMock()
        mock_run_info.status = "PipelineRunCompleted"
        mock_run_info.pipeline_run_id = UUID("12345678-1234-1234-1234-123456789abc")
        mock_run_info.payload = [mock_data_item]

        ds_id = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        r._resolve({ds_id: mock_run_info})

        assert r.items_processed == 1
        assert r.content_hash == "abc123"
        assert r.items[0]["name"] == "einstein.txt"
        assert r.items[0]["token_count"] == 42
        assert r.items[0]["mime_type"] == "text/plain"
        assert r.items[0]["data_size"] == 1024
        assert "items=1" in repr(r)
        assert "abc123" in repr(r)

    def test_resolve_detects_error(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="test")

        mock_run_info = MagicMock()
        mock_run_info.status = "PipelineRunErrored"

        r._resolve({UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"): mock_run_info})
        assert r.status == "errored"

    def test_fail_sets_error_and_elapsed(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="running", dataset_name="test")
        r._fail(ValueError("test error"))
        assert r.status == "errored"
        assert r.error == "test error"
        assert r.elapsed_seconds is not None

    @pytest.mark.asyncio
    async def test_remember_returns_remember_result(self):
        """Blocking remember() returns a properly resolved RememberResult."""
        from cognee.api.v1.remember.remember import RememberResult

        mock_user = MagicMock()
        mock_user.id = "u1"

        with (
            _patch_remember_startup(),
            patch("cognee.api.v1.add.add", AsyncMock()),
            patch(
                "cognee.api.v1.cognify.cognify",
                AsyncMock(return_value={}),
            ),
            patch.object(_pkg_improve, "improve", AsyncMock()),
            patch(
                "cognee.modules.users.methods.get_default_user",
                AsyncMock(return_value=mock_user),
            ),
            patch.object(
                _get_remember_module(),
                "resolve_authorized_user_datasets",
                AsyncMock(return_value=(mock_user, "")),
            ),
        ):
            from cognee.api.v1.remember.remember import remember

            result = await remember("test data")

        assert isinstance(result, RememberResult)
        assert result.status == "completed"
        assert result.dataset_name == "main_dataset"
        assert result.elapsed_seconds is not None
        assert result.elapsed_seconds >= 0

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("stub_session_dataset")
    async def test_session_result_has_elapsed(self):
        """Session-stored result also tracks elapsed time."""
        mock_user = MagicMock()
        mock_user.id = "u1"

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.add_qa = AsyncMock()

        with (
            _patch_remember_startup(),
            patch(
                "cognee.modules.users.methods.get_default_user",
                AsyncMock(return_value=mock_user),
            ),
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
            patch.object(
                _get_remember_module(),
                "resolve_authorized_user_datasets",
                AsyncMock(return_value=(mock_user, "")),
            ),
        ):
            from cognee.api.v1.remember.remember import RememberResult, remember

            result = await remember("test data", session_id="s1", self_improvement=False)

        assert isinstance(result, RememberResult)
        assert result.status == "session_stored"
        assert result.session_id == "s1"
        assert result.session_ids == ["s1"]
        assert result.elapsed_seconds is not None


# ---------------------------------------------------------------------------
# RememberResult session_id / session_ids unification
# ---------------------------------------------------------------------------


class TestRememberResultSessions:
    def test_session_id_property_single(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x", session_ids=["s1"])
        assert r.session_id == "s1"
        assert r.session_ids == ["s1"]

    def test_session_id_property_multiple(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x", session_ids=["s1", "s2"])
        assert r.session_id is None
        assert r.session_ids == ["s1", "s2"]

    def test_session_id_property_none(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x")
        assert r.session_id is None
        assert r.session_ids is None

    def test_repr_single_session(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x", session_ids=["s1"])
        assert "session_id='s1'" in repr(r)
        assert "session_ids" not in repr(r)

    def test_repr_multiple_sessions(self):
        from cognee.api.v1.remember.remember import RememberResult

        r = RememberResult(status="completed", dataset_name="x", session_ids=["s1", "s2"])
        assert "session_ids=" in repr(r)

    @pytest.mark.asyncio
    async def test_remember_permanent_carries_session_ids(self):
        """Permanent remember() with session_ids carries them in result."""
        mock_user = MagicMock()
        mock_user.id = "u1"

        with (
            _patch_remember_startup(),
            patch("cognee.api.v1.add.add", AsyncMock()),
            patch("cognee.api.v1.cognify.cognify", AsyncMock(return_value={})),
            patch.object(_pkg_improve, "improve", AsyncMock()),
            patch(
                "cognee.modules.users.methods.get_default_user",
                AsyncMock(return_value=mock_user),
            ),
            patch.object(
                _get_remember_module(),
                "resolve_authorized_user_datasets",
                AsyncMock(return_value=(mock_user, "")),
            ),
        ):
            from cognee.api.v1.remember.remember import remember

            result = await remember("test data", session_ids=["s1", "s2"], self_improvement=True)

        assert result.session_ids == ["s1", "s2"]
        assert result.session_id is None  # multiple → None


# ---------------------------------------------------------------------------
# _search_session — word boundary matching
# ---------------------------------------------------------------------------


class TestSearchSession:
    @pytest.mark.asyncio
    async def test_word_boundary_matching(self):
        """'graph' should NOT match 'paragraph'."""
        from cognee.api.v1.recall.recall import _search_session

        mock_user = MagicMock()
        mock_user.id = "u1"

        entries = [
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="What is a paragraph?",
                context="",
                answer="A block of text.",
            ),
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="What is a graph?",
                context="",
                answer="Nodes and edges.",
            ),
        ]

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.get_session = AsyncMock(return_value=entries)

        with (
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
        ):
            results = await _search_session("graph", "s1", user=mock_user)

        assert len(results) == 1
        assert "graph" in results[0].question.lower()

    @pytest.mark.asyncio
    async def test_multiple_word_ranking(self):
        """Entries matching more query words rank higher."""
        from cognee.api.v1.recall.recall import _search_session

        mock_user = MagicMock()
        mock_user.id = "u1"

        entries = [
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="Tell me about cats",
                context="",
                answer="Cats are animals.",
            ),
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="Tell me about cats and dogs",
                context="",
                answer="Both are pets.",
            ),
        ]

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.get_session = AsyncMock(return_value=entries)

        with (
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
        ):
            results = await _search_session("cats dogs", "s1", user=mock_user)

        # Entry with both "cats" and "dogs" should rank first
        assert len(results) == 2
        assert "dogs" in results[0].question.lower()

    @pytest.mark.asyncio
    async def test_source_tagging(self):
        """Session results should have _source='session'."""
        from cognee.api.v1.recall.recall import _search_session

        mock_user = MagicMock()
        mock_user.id = "u1"

        entries = [
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="What is Einstein?",
                context="",
                answer="A physicist.",
            ),
        ]

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.get_session = AsyncMock(return_value=entries)

        with (
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
        ):
            results = await _search_session("Einstein", "s1", user=mock_user)

        assert results[0].source == "session"

    @pytest.mark.asyncio
    async def test_empty_session(self):
        """Empty session returns empty list."""
        from cognee.api.v1.recall.recall import _search_session

        mock_user = MagicMock()
        mock_user.id = "u1"

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.get_session = AsyncMock(return_value=[])

        with (
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
        ):
            results = await _search_session("anything", "s1", user=mock_user)

        assert results == []

    @pytest.mark.asyncio
    async def test_short_words_ignored(self):
        """Single-character words like 'a' and 'I' are skipped."""
        from cognee.api.v1.recall.recall import _search_session

        mock_user = MagicMock()
        mock_user.id = "u1"

        entries = [
            SessionQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="I have a cat",
                context="",
                answer="Nice.",
            ),
        ]

        mock_sm = MagicMock()
        mock_sm.is_available = True
        mock_sm.get_session = AsyncMock(return_value=entries)

        with (
            patch.object(
                _mod_sm,
                "get_session_manager",
                return_value=mock_sm,
            ),
        ):
            # Query with only short words → no matches
            results = await _search_session("a I", "s1", user=mock_user)

        assert results == []


# ---------------------------------------------------------------------------
# recall() session-only vs graph fallthrough
# ---------------------------------------------------------------------------


def _get_recall_module():
    """Import the recall module by full path to avoid __init__.py name collision."""
    import importlib

    return importlib.import_module("cognee.api.v1.recall.recall")


@pytest.fixture(autouse=True)
def _stub_search_history():
    """These tests mock recall/search internals (users, routed query types), and
    the history write would bind those mocks into a real INSERT. History is not
    under test here — it has its own coverage in test_recall_logs_query_history.py
    — so stub it at its source module (recall imports it inside the function)."""
    with patch("cognee.modules.search.operations.log_search_history", AsyncMock()):
        yield


class TestRecallSessionMode:
    @pytest.fixture(autouse=True)
    def _disable_telemetry(self, monkeypatch):
        monkeypatch.setattr("cognee.shared.utils.send_telemetry", lambda *args, **kwargs: None)

    @pytest.mark.asyncio
    async def test_session_only_when_no_datasets_no_type(self):
        """recall(session_id=X) without datasets/type searches session."""
        recall_mod = _get_recall_module()

        session_entries = [
            ResponseQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="test",
                context="",
                answer="result",
                source="session",
            )
        ]

        with patch.object(
            recall_mod,
            "_search_session",
            AsyncMock(return_value=session_entries),
        ):
            results = await recall_mod.recall("test", session_id="s1")

        assert len(results) == 1
        assert results[0].source == "session"

    @pytest.mark.asyncio
    async def test_fallthrough_to_graph_when_session_empty(self):
        """When session search returns nothing, falls through to graph."""
        recall_mod = _get_recall_module()

        mock_user = MagicMock()
        mock_user.id = uuid4()
        mock_payload = SearchResultPayload(
            result_object="graph result", search_type=SearchType.GRAPH_COMPLETION
        )

        with (
            patch.object(
                recall_mod,
                "_search_session",
                AsyncMock(return_value=[]),
            ),
            patch.object(
                _mod_search_methods,
                "authorized_search",
                AsyncMock(return_value=[mock_payload]),
            ),
            patch.object(
                _mod_query_router,
                "route_query",
                return_value=MagicMock(search_type=MagicMock()),
            ),
        ):
            results = await recall_mod.recall("test", session_id="s1", user=mock_user)

        # Should get graph results since session was empty
        assert len(results) == 1
        assert results[0].source == "graph"
        assert results[0].text == "graph result"

    @pytest.mark.asyncio
    async def test_explicit_query_type_skips_session_search(self):
        """When query_type is explicit, session search is skipped."""
        mock_payload = SearchResultPayload(
            result_object="graph result", search_type=SearchType.GRAPH_COMPLETION
        )
        mock_user = MagicMock()
        mock_user.id = uuid4()

        recall_mod = _get_recall_module()

        with (
            patch.object(
                _mod_search_methods,
                "authorized_search",
                AsyncMock(return_value=[mock_payload]),
            ),
        ):
            results = await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                session_id="s1",
                user=mock_user,
            )

        assert len(results) == 1
        assert results[0].source == "graph"
        assert results[0].text == "graph result"

    @pytest.mark.asyncio
    async def test_graph_recall_resolves_default_user(self):
        """Graph recall without an explicit user should use the default user."""
        mock_user = MagicMock()
        mock_user.id = uuid4()
        mock_payload = SearchResultPayload(
            result_object="graph result", search_type=SearchType.GRAPH_COMPLETION
        )

        recall_mod = _get_recall_module()

        with (
            patch.object(recall_mod, "get_default_user", AsyncMock(return_value=mock_user)),
            patch.object(
                recall_mod,
                "set_session_user_context_variable",
                AsyncMock(),
            ) as set_user_context,
            patch.object(
                _mod_search_methods,
                "authorized_search",
                AsyncMock(return_value=[mock_payload]),
            ) as authorized_search,
        ):
            results = await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
            )

        authorized_search.assert_awaited_once()
        assert authorized_search.await_args.kwargs["user"] is mock_user
        set_user_context.assert_awaited_once_with(mock_user)
        assert len(results) == 1
        assert results[0].source == "graph"
        assert results[0].text == "graph result"

    @pytest.mark.asyncio
    async def test_api_style_recall_kwargs_forward_search_options_once(self):
        """API recall kwargs should not duplicate or leak into authorized_search."""
        recall_mod = _get_recall_module()
        user = MagicMock()
        user.id = uuid4()
        dataset_id = uuid4()
        captured_kwargs = {}
        mock_payload = SearchResultPayload(
            result_object="graph result", search_type=SearchType.GRAPH_COMPLETION
        )

        async def dummy_authorized_search(**kwargs):
            captured_kwargs.update(kwargs)
            return [mock_payload]

        with patch.object(
            _mod_search_methods,
            "authorized_search",
            dummy_authorized_search,
        ):
            results = await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                user=user,
                datasets=["ignored-when-ids-exist"],
                dataset_ids=[dataset_id],
                system_prompt="Use concise answers.",
                node_name=["ImportantNode"],
                top_k=4,
                verbose=True,
                only_context=True,
                session_id="s1",
            )

        assert len(results) == 1
        assert captured_kwargs["user"] is user
        assert captured_kwargs["dataset_ids"] == [dataset_id]
        assert captured_kwargs["system_prompt"] == "Use concise answers."
        assert captured_kwargs["node_name"] == ["ImportantNode"]
        assert captured_kwargs["top_k"] == 4
        assert captured_kwargs["only_context"] is True
        assert captured_kwargs["session_id"] == "s1"
        assert "verbose" not in captured_kwargs

    @pytest.mark.asyncio
    async def test_session_with_dataset_ids_also_runs_graph_search(self):
        """dataset_ids should count as graph scope, same as datasets by name."""
        recall_mod = _get_recall_module()
        user = MagicMock()
        user.id = uuid4()
        dataset_id = uuid4()

        session_entries = [
            ResponseQAEntry(
                time=datetime.now(timezone.utc).isoformat(),
                question="test",
                context="",
                answer="session result",
                source="session",
            )
        ]
        mock_payload = SearchResultPayload(
            result_object="graph result", search_type=SearchType.GRAPH_COMPLETION
        )

        with (
            patch.object(
                recall_mod,
                "_search_session",
                AsyncMock(return_value=session_entries),
            ),
            patch.object(
                _mod_search_methods,
                "authorized_search",
                AsyncMock(return_value=[mock_payload]),
            ) as authorized_search_mock,
            patch.object(
                _mod_query_router,
                "route_query",
                return_value=MagicMock(search_type=SearchType.GRAPH_COMPLETION),
            ),
        ):
            results = await recall_mod.recall(
                "test",
                session_id="s1",
                dataset_ids=[dataset_id],
                user=user,
            )

        assert [result.source for result in results] == ["session", "graph"]
        assert authorized_search_mock.await_args.kwargs["dataset_ids"] == [dataset_id]


class TestRecallResponseModelParam:
    """recall(response_model=...) folds into retriever_specific_config."""

    @pytest.fixture(autouse=True)
    def _disable_telemetry(self, monkeypatch):
        monkeypatch.setattr("cognee.shared.utils.send_telemetry", lambda *args, **kwargs: None)

    @staticmethod
    def _fake_model():
        from pydantic import BaseModel

        class Facts(BaseModel):
            name: str

        return Facts

    @staticmethod
    def _patched_graph_recall(recall_mod, authorized_search_mock):
        user = MagicMock()
        user.id = uuid4()
        return (
            patch.object(recall_mod, "get_default_user", AsyncMock(return_value=user)),
            patch.object(recall_mod, "set_session_user_context_variable", AsyncMock()),
            patch.object(_mod_search_methods, "authorized_search", authorized_search_mock),
        )

    @pytest.mark.asyncio
    async def test_response_model_forwards_into_retriever_config(self):
        recall_mod = _get_recall_module()
        model = self._fake_model()
        authorized_search = AsyncMock(return_value=[])

        p1, p2, p3 = self._patched_graph_recall(recall_mod, authorized_search)
        with p1, p2, p3:
            await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                response_model=model,
            )

        forwarded = authorized_search.await_args.kwargs["retriever_specific_config"]
        assert forwarded == {"response_model": model}

    @pytest.mark.asyncio
    async def test_response_model_merges_without_mutating_caller_config(self):
        recall_mod = _get_recall_module()
        model = self._fake_model()
        caller_config = {"facts_top_k": 3}
        authorized_search = AsyncMock(return_value=[])

        p1, p2, p3 = self._patched_graph_recall(recall_mod, authorized_search)
        with p1, p2, p3:
            await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                retriever_specific_config=caller_config,
                response_model=model,
            )

        forwarded = authorized_search.await_args.kwargs["retriever_specific_config"]
        assert forwarded == {"facts_top_k": 3, "response_model": model}
        assert caller_config == {"facts_top_k": 3}

    @pytest.mark.asyncio
    async def test_conflicting_response_models_raise(self):
        recall_mod = _get_recall_module()
        model = self._fake_model()
        other_model = self._fake_model()

        with pytest.raises(CogneeValidationError):
            await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                retriever_specific_config={"response_model": other_model},
                response_model=model,
            )

    @pytest.mark.asyncio
    async def test_same_model_in_both_places_is_allowed(self):
        recall_mod = _get_recall_module()
        model = self._fake_model()
        authorized_search = AsyncMock(return_value=[])

        p1, p2, p3 = self._patched_graph_recall(recall_mod, authorized_search)
        with p1, p2, p3:
            await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                retriever_specific_config={"response_model": model},
                response_model=model,
            )

        forwarded = authorized_search.await_args.kwargs["retriever_specific_config"]
        assert forwarded == {"response_model": model}

    @pytest.mark.asyncio
    async def test_response_model_forwarded_as_schema_in_remote_mode(self):
        """Remote mode sends model_json_schema(), not the class."""
        recall_mod = _get_recall_module()
        model = self._fake_model()
        serve_state = importlib.import_module("cognee.api.v1.serve.state")

        remote_client = MagicMock()
        remote_client.recall = AsyncMock(return_value=[])

        user = MagicMock()
        user.id = uuid4()
        with (
            patch.object(recall_mod, "get_default_user", AsyncMock(return_value=user)),
            patch.object(recall_mod, "set_session_user_context_variable", AsyncMock()),
            patch.object(serve_state, "get_remote_client", MagicMock(return_value=remote_client)),
        ):
            await recall_mod.recall(
                "test",
                query_type=SearchType.GRAPH_COMPLETION,
                response_model=model,
            )

        sent = remote_client.recall.await_args.kwargs["response_schema"]
        assert sent == model.model_json_schema()

    @pytest.mark.asyncio
    async def test_no_response_model_sends_no_schema_in_remote_mode(self):
        recall_mod = _get_recall_module()
        serve_state = importlib.import_module("cognee.api.v1.serve.state")

        remote_client = MagicMock()
        remote_client.recall = AsyncMock(return_value=[])

        user = MagicMock()
        user.id = uuid4()
        with (
            patch.object(recall_mod, "get_default_user", AsyncMock(return_value=user)),
            patch.object(recall_mod, "set_session_user_context_variable", AsyncMock()),
            patch.object(serve_state, "get_remote_client", MagicMock(return_value=remote_client)),
        ):
            await recall_mod.recall("test", query_type=SearchType.GRAPH_COMPLETION)

        assert remote_client.recall.await_args.kwargs["response_schema"] is None


class TestRecallRoutedConfig:
    """A route's retriever config reaches the routed search."""

    @staticmethod
    async def _routed_recall(query: str, routed=(), **recall_kwargs) -> tuple[list, list[dict]]:
        """recall()'s results and the kwargs of every search it ran.

        The routed search returns ``routed``'s payloads, or raises ``routed`` when
        it is an exception; the HYBRID retry answers with ``_hybrid_payload``.
        """
        recall_mod = _get_recall_module()
        user = MagicMock()
        user.id = uuid4()

        async def search(**kwargs):
            if kwargs["query_type"] is SearchType.HYBRID_COMPLETION:
                return [TestRecallRoutedConfig._hybrid_payload()]
            if isinstance(routed, Exception):
                raise routed
            return list(routed)

        authorized_search = AsyncMock(side_effect=search)
        with (
            patch("cognee.shared.utils.send_telemetry", lambda *args, **kwargs: None),
            patch.object(
                _mod_query_router.RoutingConstraints,
                "from_config",
                return_value=_mod_query_router.RoutingConstraints(),
            ),
            patch.object(recall_mod, "get_default_user", AsyncMock(return_value=user)),
            patch.object(recall_mod, "set_session_user_context_variable", AsyncMock()),
            patch.object(_mod_search_methods, "authorized_search", authorized_search),
        ):
            results = await recall_mod.recall(query, **recall_kwargs)
        return results, [call.kwargs for call in authorized_search.await_args_list]

    @staticmethod
    async def _recall_through_search(
        query: str,
        failures: dict,
        monkeypatch,
        datasets,
        *,
        access_control: bool = True,
        empty_graphs=(),
    ) -> list:
        """recall()'s results over the real search fan-out, stubbed only at its boundaries.

        A dataset's routed search raises its entry in ``failures`` or answers;
        without access control one search reads the shared graph and raises when
        every dataset has a failure. Every HYBRID search answers with
        ``_hybrid_payload``. ``empty_graphs`` names the datasets whose graph is
        empty; the shared graph is empty when every searched dataset's is. The
        readiness probe calls the memory built, so the search finds the empty graph.
        """
        search_datasets = [
            SimpleNamespace(id=uuid4(), name=name, tenant_id=uuid4(), owner_id=uuid4())
            for name in datasets
        ]
        names_by_id = {dataset.id: dataset.name for dataset in search_datasets}
        # Per task, as in the real context: the datasets are searched concurrently.
        searching = ContextVar("searching")

        async def get_retriever_output(query_type, dataset, **_kwargs):
            if query_type is SearchType.HYBRID_COMPLETION:
                return TestRecallRoutedConfig._hybrid_payload()
            searched = [dataset] if dataset is not None else search_datasets
            if all(each.name in failures for each in searched):
                raise failures[searched[0].name]
            return SearchResultPayload(
                completion="routed answer",
                search_type=query_type,
                dataset_name=dataset.name if dataset is not None else None,
            )

        @asynccontextmanager
        async def dataset_context(dataset_id, *_args, **_kwargs):
            # No dataset id: access control off over several datasets, one graph.
            searching.set(
                [names_by_id[dataset_id]] if dataset_id in names_by_id else list(datasets)
            )
            yield

        class _Graph:
            async def is_empty(self):
                return all(name in empty_graphs for name in searching.get())

        search = _mod_search_methods
        monkeypatch.setattr(
            search, "get_authorized_existing_datasets", AsyncMock(return_value=search_datasets)
        )
        monkeypatch.setattr(search, "set_database_global_context_variables", dataset_context)
        monkeypatch.setattr(search, "get_graph_engine", AsyncMock(return_value=_Graph()))
        monkeypatch.setattr(search, "get_retriever_output", get_retriever_output)
        monkeypatch.setattr(search, "send_telemetry", lambda *args, **kwargs: None)
        monkeypatch.setattr(search, "backend_access_control_enabled", lambda: access_control)
        data_methods = importlib.import_module("cognee.modules.data.methods")
        monkeypatch.setattr(data_methods, "count_dataset_data", AsyncMock(return_value=1))
        monkeypatch.setattr(
            data_methods,
            "count_datasets_data",
            AsyncMock(side_effect=lambda dataset_ids: dict.fromkeys(dataset_ids, 1)),
        )
        graph_warmup = importlib.import_module("cognee.modules.recall.methods.graph_warmup")
        monkeypatch.setattr(
            graph_warmup,
            "get_graph_build_status",
            AsyncMock(return_value=graph_warmup.WarmupProbe(graph_warmup.STATE_WARM, 1)),
        )

        recall_mod = _get_recall_module()
        monkeypatch.setattr("cognee.shared.utils.send_telemetry", lambda *args, **kwargs: None)
        constraints = _mod_query_router.RoutingConstraints
        monkeypatch.setattr(constraints, "from_config", MagicMock(return_value=constraints()))
        monkeypatch.setattr(
            recall_mod, "get_default_user", AsyncMock(return_value=MagicMock(id=uuid4()))
        )
        monkeypatch.setattr(recall_mod, "set_session_user_context_variable", AsyncMock())
        return await recall_mod.recall(query)

    @staticmethod
    def _ask_payload(dataset: str, seeds=()) -> SearchResultPayload:
        result = {"operation": "ask", "seeds": list(seeds)}
        return SearchResultPayload(
            result_object=result,
            completion=result,
            search_type=SearchType.CODE,
            dataset_name=dataset,
        )

    @staticmethod
    def _no_code_graph_marker(dataset: str) -> SearchResultPayload:
        """The payload search reports for a dataset without a code graph."""
        error = "This dataset has no code graph."
        return SearchResultPayload(
            completion={"seed_not_found": True, "error": error, "code": "no_code_graph"},
            error=error,
            search_type=SearchType.CODE,
            dataset_name=dataset,
        )

    @staticmethod
    def _hybrid_payload() -> SearchResultPayload:
        """The answer of the HYBRID retry."""
        return SearchResultPayload(
            completion="hybrid answer",
            search_type=SearchType.HYBRID_COMPLETION,
            dataset_name="docs",
        )

    @pytest.mark.asyncio
    async def test_code_route_runs_ask(self):
        _, searches = await self._routed_recall("What calls parse_config?")

        assert searches[0]["query_type"] is SearchType.CODE
        assert searches[0]["retriever_specific_config"] == {
            "operation": "ask",
            "question": "parse_config",
        }

    @pytest.mark.asyncio
    async def test_caller_config_wins_over_the_route(self):
        _, searches = await self._routed_recall(
            "What calls parse_config?",
            retriever_specific_config={"question": "where is config parsed"},
        )

        assert searches[0]["retriever_specific_config"] == {
            "operation": "ask",
            "question": "where is config parsed",
        }

    @pytest.mark.asyncio
    async def test_code_route_returns_only_datasets_with_seeds(self):
        results, searches = await self._routed_recall(
            "What calls parse_config?",
            [self._ask_payload("hit", seeds=[{"name": "parse_config"}]), self._ask_payload("miss")],
        )

        assert [result.dataset_name for result in results] == ["hit"]
        assert len(searches) == 1

    @pytest.mark.asyncio
    async def test_code_route_retries_as_hybrid_when_no_dataset_has_a_code_graph(self):
        markers = [self._no_code_graph_marker("docs"), self._no_code_graph_marker("notes")]
        results, searches = await self._routed_recall("What calls parse_config?", markers)

        assert [search["query_type"] for search in searches] == [
            SearchType.CODE,
            SearchType.HYBRID_COMPLETION,
        ]
        assert [result.text for result in results] == ["hybrid answer"]

    @pytest.mark.asyncio
    async def test_code_route_miss_beside_a_missing_graph_retries_as_hybrid(self):
        results, _ = await self._routed_recall(
            "What calls parse_config?",
            [self._no_code_graph_marker("docs"), self._ask_payload("code")],
        )

        assert [result.text for result in results] == ["hybrid answer"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "query, error",
        [
            ("What calls parse_config?", CodeGraphUnavailableError("no code graph")),
            ("What calls parse_config?", CodeSeedNotFoundError("no such symbol")),
            ("How many invoices were paid?", BroadQueryError("no working query")),
            ("How many invoices were paid?", BroadLimitError("document too large")),
            ("How many invoices were paid?", BroadNoTextError("no document text")),
        ],
    )
    async def test_routed_lane_failure_retries_as_hybrid(self, query, error):
        results, _ = await self._routed_recall(query, error)

        assert [result.text for result in results] == ["hybrid answer"]

    @pytest.mark.asyncio
    async def test_code_question_on_a_docs_only_dataset_answers_with_hybrid(self, monkeypatch):
        failures = {"docs": CodeGraphUnavailableError("This dataset has no code graph.")}
        results = await self._recall_through_search(
            "What calls parse_config?", failures, monkeypatch, datasets=("docs",)
        )

        assert [result.text for result in results] == ["hybrid answer"]

    @pytest.mark.asyncio
    async def test_broad_failure_in_one_of_several_datasets_answers_with_hybrid(self, monkeypatch):
        failures = {"sales": BroadQueryError("BROAD could not write a working query.")}
        results = await self._recall_through_search(
            "How many invoices were paid?", failures, monkeypatch, datasets=("sales", "support")
        )

        assert [result.text for result in results] == ["hybrid answer", "hybrid answer"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "access_control", [True, False], ids=["access-control-on", "access-control-off"]
    )
    @pytest.mark.parametrize(
        "datasets", [("sales",), ("sales", "support")], ids=["one-dataset", "two-datasets"]
    )
    async def test_broad_without_document_text_answers_with_hybrid(
        self, monkeypatch, access_control, datasets
    ):
        """The search reports each dataset's BroadNoTextError inside
        NoSearchableMemoryError; the graph holds data (custom DataPoints), so HYBRID
        answers from it."""
        failures = {
            name: BroadNoTextError("BROAD found no document text in this dataset.")
            for name in datasets
        }
        results = await self._recall_through_search(
            "How many invoices were paid?",
            failures,
            monkeypatch,
            datasets=datasets,
            access_control=access_control,
        )

        searches = len(datasets) if access_control else 1
        assert [result.text for result in results] == ["hybrid answer"] * searches

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "access_control", [True, False], ids=["access-control-on", "access-control-off"]
    )
    async def test_broad_on_empty_graphs_answers_with_the_memory_marker(
        self, monkeypatch, access_control
    ):
        """No search type can answer from an empty graph, so the routed BROAD is not
        retried and recall answers with the memory's state."""
        datasets = ("sales", "support")
        failures = {
            name: BroadNoTextError("BROAD found no document text in this dataset.")
            for name in datasets
        }
        results = await self._recall_through_search(
            "How many invoices were paid?",
            failures,
            monkeypatch,
            datasets=datasets,
            access_control=access_control,
            empty_graphs=datasets,
        )

        assert [(result.source, result.status) for result in results] == [
            ("system", "memory_warming_up")
        ]

    @pytest.mark.asyncio
    async def test_broad_without_text_beside_an_empty_graph_answers_with_hybrid(self, monkeypatch):
        """With access control on every dataset has its own graph: the populated one
        may still answer HYBRID even though the other dataset's graph is empty."""
        datasets = ("sales", "support")
        failures = {
            name: BroadNoTextError("BROAD found no document text in this dataset.")
            for name in datasets
        }
        results = await self._recall_through_search(
            "How many invoices were paid?",
            failures,
            monkeypatch,
            datasets=datasets,
            empty_graphs=("sales",),
        )

        assert [result.text for result in results] == ["hybrid answer", "hybrid answer"]

    def test_broad_retry_needs_missing_text_in_every_dataset(self):
        """A routed BROAD raises only BroadNoTextError today; the rule still reads
        every dataset's error, so another reason for no data keeps the 404."""
        recall_mod = _get_recall_module()

        def dataset_error(name, error):
            dataset = SimpleNamespace(id=uuid4(), name=name, tenant_id=None)
            return _mod_search_methods.DatasetNoDataError(dataset, error, graph_is_empty=False)

        error = _mod_search_methods.NoSearchableMemoryError(
            [
                dataset_error("sales", BroadNoTextError("no document text")),
                dataset_error("support", NoDataError("No data found in the system.")),
            ]
        )

        assert recall_mod._broad_found_no_text(error) is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "access_control", [True, False], ids=["access-control-on", "access-control-off"]
    )
    async def test_routed_search_a_populated_graph_cannot_serve_still_raises(
        self, monkeypatch, access_control
    ):
        """Only BROAD's missing document text retries; another routed type whose
        populated graph cannot serve it keeps the 404 that names each dataset."""
        datasets = ("sales", "support")
        failures = {
            name: NoDataError("No data found in the system, please add data first.")
            for name in datasets
        }

        with pytest.raises(NoDataError) as raised:
            await self._recall_through_search(
                '"paid invoices"',
                failures,
                monkeypatch,
                datasets=datasets,
                access_control=access_control,
            )

        assert raised.value.status_code == 404

    @pytest.mark.asyncio
    async def test_routed_no_data_is_not_retried(self):
        with pytest.raises(NoDataError):
            await self._routed_recall("How many invoices were paid?", NoDataError("empty graph"))


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [None, False, True])
@pytest.mark.parametrize("background", [False, True])
async def test_self_improvement_opt_out_keeps_permanent_ingestion(flag, background):
    user = MagicMock()
    user.id = "u1"
    add, cognify, improve = AsyncMock(), AsyncMock(return_value={"status": "ok"}), AsyncMock()
    with (
        _patch_remember_startup(),
        patch("cognee.api.v1.add.add", add),
        patch("cognee.api.v1.cognify.cognify", cognify),
        patch.object(_pkg_improve, "improve", improve),
        patch("cognee.modules.users.methods.get_default_user", AsyncMock(return_value=user)),
        patch.object(
            _get_remember_module(),
            "resolve_authorized_user_datasets",
            AsyncMock(return_value=(user, "")),
        ),
    ):
        kwargs = {} if flag is None else {"self_improvement": flag}
        result = await _get_remember_module().remember(
            "memory", run_in_background=background, **kwargs
        )
        if result._task is not None:
            await result._task
    add.assert_awaited_once()
    assert add.call_args.kwargs["data"] == "memory"
    cognify.assert_awaited_once()
    assert improve.await_count == (0 if flag is False else 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_session_dataset")
@pytest.mark.parametrize("flag", [None, False, True])
async def test_self_improvement_controls_session_bridge_without_skipping_cache(flag):
    user = MagicMock(id="u1")
    store, improve = AsyncMock(), AsyncMock()
    with (
        _patch_remember_startup(),
        patch.object(_get_remember_module(), "_add_to_session", store),
        patch.object(_pkg_improve, "improve", improve),
    ):
        kwargs = {} if flag is None else {"self_improvement": flag}
        result = await _get_remember_module().remember(
            "memory", session_id="s1", dataset_id=uuid4(), user=user, **kwargs
        )
        if result._task is not None:
            await result._task
    # The session write carries the dataset it is bound to, so its vectors land in
    # that dataset's store; the id itself is whatever the resolver minted here.
    store.assert_awaited_once_with("s1", "memory", user, node_set=None, dataset_id=ANY)
    assert improve.await_count == (0 if flag is False else 1)
    assert result.status == "session_stored"


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [None, False, True])
async def test_typed_api_session_entry_never_runs_automatic_improvement(flag):
    from cognee.memory import QAEntry

    user = MagicMock(id=uuid4())
    dataset = MagicMock(id=uuid4())
    dataset.name = "main_dataset"
    manager = MagicMock(is_available=True)
    manager.add_qa = AsyncMock(return_value="qa1")
    improve = AsyncMock()
    with (
        _patch_remember_startup(),
        patch.object(_mod_sm, "get_session_manager", return_value=manager),
        patch.object(_pkg_improve, "improve", improve),
        patch.object(
            _get_remember_module(),
            "resolve_authorized_user_datasets",
            AsyncMock(return_value=(user, [dataset])),
        ),
        patch("cognee.modules.session_lifecycle.metrics.ensure_and_touch_session", AsyncMock()),
        patch(
            "cognee.modules.session_lifecycle.metrics.get_session_row",
            AsyncMock(return_value=MagicMock(dataset_id=dataset.id)),
        ),
        patch(
            "cognee.modules.data.methods.get_authorized_dataset", AsyncMock(return_value=dataset)
        ),
    ):
        kwargs = {} if flag is None else {"self_improvement": flag}
        result = await _get_remember_module().remember(
            QAEntry(question="", answer="memory", context=""), session_id="s1", user=user, **kwargs
        )
    manager.add_qa.assert_awaited_once()
    assert manager.add_qa.call_args.kwargs["answer"] == "memory"
    improve.assert_not_awaited()
    assert result._task is None
    assert result.status == "session_stored"
