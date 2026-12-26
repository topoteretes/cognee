import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cognee.exceptions import CogneeSystemError
from cognee.infrastructure.databases.cache.models import SessionQAEntry
from cognee.modules.users.models import User
from cognee.tasks.memify.extract_user_sessions import extract_user_sessions

# Get the actual module object (not the function) for patching
extract_user_sessions_module = sys.modules["cognee.tasks.memify.extract_user_sessions"]


@pytest.fixture
def mock_user():
    """Create a mock user."""
    user = MagicMock(spec=User)
    user.id = "test-user-123"
    return user


@pytest.fixture
def mock_qa_data():
    """Create mock Q&A data as SessionQAEntry objects (same as SessionManager.get_session(formatted=False))."""
    return [
        SessionQAEntry(
            question="What is cognee?",
            context="context about cognee",
            answer="Cognee is a knowledge graph solution",
            time="2025-01-01T12:00:00",
        ),
        SessionQAEntry(
            question="How does it work?",
            context="how it works context",
            answer="It processes data and creates graphs",
            time="2025-01-01T12:05:00",
        ),
    ]


def _make_mock_session_manager(entries_or_empty, is_available: bool = True):
    """Create a mock SessionManager with get_session, watermark APIs and is_available."""
    mock_sm = MagicMock()
    mock_sm.is_available = is_available
    mock_sm.get_session = AsyncMock(side_effect=AssertionError("full session read"))
    mock_sm.get_qa_count = AsyncMock(return_value=len(entries_or_empty))
    mock_sm.get_qa_entries_range = AsyncMock(
        side_effect=lambda **kw: entries_or_empty[kw["start"] : kw["end"]]
    )
    # Watermark storage surface: no stored state means nothing persisted yet.
    mock_sm.get_session_context_entries = AsyncMock(return_value=[])
    mock_sm.update_session_context_entry = AsyncMock(return_value=True)
    mock_sm.create_session_context_entry = AsyncMock(return_value=True)
    return mock_sm


@pytest.mark.asyncio
async def test_extract_user_sessions_success(mock_user, mock_qa_data):
    """Test successful extraction of sessions via SessionManager."""
    mock_session_manager = _make_mock_session_manager(mock_qa_data)

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions([{}], session_ids=["test_session"]):
            sessions.append(session)

        assert len(sessions) == 1
        assert "Session ID: test_session" in sessions[0].text
        assert "Question: What is cognee?" in sessions[0].text
        assert "Answer: Cognee is a knowledge graph solution" in sessions[0].text
        assert "Question: How does it work?" in sessions[0].text
        assert "Answer: It processes data and creates graphs" in sessions[0].text
        assert sessions[0].session_id == "test_session"
        assert sessions[0].user_id == "test-user-123"
        assert sessions[0].persisted_qa_count == 2
        assert sessions[0].last_entry_time == mock_qa_data[-1].time
        mock_session_manager.get_qa_entries_range.assert_called_once_with(
            user_id="test-user-123",
            session_id="test_session",
            start=0,
            end=2,
        )


@pytest.mark.asyncio
async def test_extract_user_sessions_multiple_sessions(mock_user, mock_qa_data):
    """Test extraction of multiple sessions."""
    mock_session_manager = _make_mock_session_manager(mock_qa_data)

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions([{}], session_ids=["session1", "session2"]):
            sessions.append(session)

        assert len(sessions) == 2
        assert mock_session_manager.get_qa_entries_range.call_count == 2


@pytest.mark.asyncio
async def test_extract_user_sessions_no_data(mock_user, mock_qa_data):
    """Test extraction handles empty data parameter."""
    mock_session_manager = _make_mock_session_manager(mock_qa_data)

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions(None, session_ids=["test_session"]):
            sessions.append(session)

        assert len(sessions) == 1


@pytest.mark.asyncio
async def test_extract_user_sessions_no_session_ids(mock_user):
    """Test extraction handles no session IDs provided."""
    mock_session_manager = _make_mock_session_manager([])

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions([{}], session_ids=None):
            sessions.append(session)

        assert len(sessions) == 0
        mock_session_manager.get_qa_entries_range.assert_not_called()


@pytest.mark.asyncio
async def test_extract_user_sessions_empty_qa_data(mock_user):
    """Test extraction handles empty Q&A data (SessionManager returns empty list)."""
    mock_session_manager = _make_mock_session_manager([])

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions([{}], session_ids=["empty_session"]):
            sessions.append(session)

        assert len(sessions) == 0


@pytest.mark.asyncio
async def test_extract_user_sessions_session_manager_unavailable(mock_user):
    """Test extraction raises when SessionManager is not available."""
    mock_session_manager = _make_mock_session_manager("", is_available=False)

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        with pytest.raises(CogneeSystemError) as exc_info:
            async for _ in extract_user_sessions([{}], session_ids=["test_session"]):
                pass

        assert "SessionManager not available" in str(exc_info.value)


@pytest.mark.asyncio
async def test_extract_user_sessions_session_manager_error_handling(mock_user, mock_qa_data):
    """Test extraction continues on SessionManager error for specific session."""
    mock_session_manager = _make_mock_session_manager(mock_qa_data)
    mock_session_manager.get_qa_entries_range.side_effect = [
        mock_qa_data,
        Exception("SessionManager error"),
        mock_qa_data,
    ]

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user

        sessions = []
        async for session in extract_user_sessions(
            [{}], session_ids=["session1", "session2", "session3"]
        ):
            sessions.append(session)

        assert len(sessions) == 2


@pytest.mark.asyncio
async def test_window_carries_the_sessions_pinned_node_set(mock_user, mock_qa_data):
    """A session with a pinned node_set yields windows carrying it (SDK-336)."""
    from cognee.infrastructure.session.session_node_set import (
        SESSION_NODE_SET_STATE_ID,
        SESSION_NODE_SET_STATE_KIND,
    )

    mock_session_manager = _make_mock_session_manager(mock_qa_data)
    mock_session_manager.get_session_context_entries = AsyncMock(
        return_value=[
            {
                "id": SESSION_NODE_SET_STATE_ID,
                "kind": SESSION_NODE_SET_STATE_KIND,
                "node_set": ["project-b", "project-a"],
            }
        ]
    )

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user
        windows = [w async for w in extract_user_sessions([{}], session_ids=["test_session"])]

    assert [w.node_set for w in windows] == [("project-a", "project-b")]


@pytest.mark.asyncio
async def test_an_unreadable_pin_skips_the_session_instead_of_bridging_it_untagged(
    mock_user, mock_qa_data
):
    """A failed node-set read skips the session this run; it is retried next improve()."""
    mock_session_manager = _make_mock_session_manager(mock_qa_data)
    mock_session_manager.get_session_context_entries = AsyncMock(
        side_effect=ConnectionError("cache read failed")
    )

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user
        windows = [w async for w in extract_user_sessions([{}], session_ids=["test_session"])]

    assert windows == []


@pytest.mark.asyncio
async def test_strict_snapshot_after_range_serves_the_watermark_and_the_pin(
    mock_user, mock_qa_data
):
    """The post-range context snapshot supplies both the watermark and node-set pin."""
    from cognee.infrastructure.session.session_node_set import (
        SESSION_NODE_SET_STATE_ID,
        SESSION_NODE_SET_STATE_KIND,
    )
    from cognee.infrastructure.session.session_persist_watermark import (
        SESSION_PERSIST_STATE_ID,
        SESSION_PERSIST_STATE_KIND,
    )

    mock_session_manager = _make_mock_session_manager(mock_qa_data)
    mock_session_manager.get_session_context_entries = AsyncMock(
        return_value=[
            {
                "id": SESSION_PERSIST_STATE_ID,
                "kind": SESSION_PERSIST_STATE_KIND,
                "persisted_qa_count": 1,
            },
            {
                "id": SESSION_NODE_SET_STATE_ID,
                "kind": SESSION_NODE_SET_STATE_KIND,
                "node_set": ["project-a"],
            },
        ]
    )

    with (
        patch.object(extract_user_sessions_module, "session_user") as mock_session_user,
        patch.object(
            extract_user_sessions_module,
            "get_session_manager",
            return_value=mock_session_manager,
        ),
    ):
        mock_session_user.get.return_value = mock_user
        windows = [w async for w in extract_user_sessions([{}], session_ids=["test_session"])]

    assert len(windows) == 1
    assert "How does it work?" in windows[0].text
    assert "What is cognee?" not in windows[0].text, "entries below the watermark are skipped"
    assert windows[0].node_set == ("project-a",)
    assert mock_session_manager.get_session_context_entries.await_count == 2
    assert mock_session_manager.get_session_context_entries.await_args.kwargs["raise_on_error"]
