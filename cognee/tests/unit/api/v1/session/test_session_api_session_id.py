"""The session API and improve() read session ids like recall and remember (CLO-1780)."""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.exceptions import CogneeValidationError

session_module = importlib.import_module("cognee.api.v1.session.session")
improve_module = importlib.import_module("cognee.api.v1.improve.improve")
delete_module = importlib.import_module("cognee.modules.session_lifecycle.delete_session")

USER = SimpleNamespace(id=uuid4())


class _Manager:
    dataset_id = uuid4()

    def __init__(self):
        self.calls = []

    async def get_session(self, **kwargs):
        self.calls.append(("get_session", kwargs))
        return []

    async def add_feedback(self, **kwargs):
        self.calls.append(("add_feedback", kwargs))
        return True

    async def delete_feedback(self, **kwargs):
        self.calls.append(("delete_feedback", kwargs))
        return True


@pytest.fixture
def manager(monkeypatch):
    manager = _Manager()

    async def resolve_user(_user):
        return USER

    monkeypatch.setattr(session_module, "_resolve_user", resolve_user)
    monkeypatch.setattr(session_module, "get_session_manager", lambda **_: manager)
    return manager


@pytest.mark.asyncio
async def test_get_session_reads_the_trimmed_id(manager):
    await session_module.get_session(session_id=" s1 ")
    assert manager.calls == [
        (
            "get_session",
            {"user_id": str(USER.id), "session_id": "s1", "last_n": None, "formatted": False},
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["", "   "])
async def test_get_session_reads_a_blank_id_as_the_default_session(manager, session_id):
    await session_module.get_session(session_id=session_id)
    assert manager.calls[0][1]["session_id"] is None


@pytest.mark.asyncio
async def test_feedback_uses_the_trimmed_id(manager):
    await session_module.add_feedback(session_id=" s1 ", qa_id="q", feedback_score=5)
    await session_module.delete_feedback(session_id=" s1 ", qa_id="q")
    assert [call[1]["session_id"] for call in manager.calls] == ["s1", "s1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        lambda: session_module.add_feedback(session_id="  ", qa_id="q"),
        lambda: session_module.delete_feedback(session_id="", qa_id="q"),
        lambda: session_module.delete_session(session_id="  "),
    ],
)
async def test_an_operation_without_a_default_refuses_a_blank_id(manager, call):
    with pytest.raises(CogneeValidationError) as error:
        await call()
    assert error.value.name == "InvalidSessionIdError"
    assert manager.calls == []


@pytest.mark.asyncio
async def test_delete_session_deletes_the_trimmed_id(manager, monkeypatch):
    deleted = []

    async def delete_everywhere(user_id, session_id):
        deleted.append(session_id)
        return True

    monkeypatch.setattr(delete_module, "delete_session", delete_everywhere)

    await session_module.delete_session(session_id=" s1 ")

    assert deleted == ["s1"]


class _Stop(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_ids,expected",
    [(["   ", ""], []), ([" s1 ", "s2"], ["s1", "s2"])],
)
async def test_improve_reads_session_ids_like_recall(monkeypatch, session_ids, expected):
    seen = []

    def stop_at_telemetry(dataset, ids, **kwargs):
        seen.append(ids)
        raise _Stop

    monkeypatch.setattr(improve_module, "_send_improve_telemetry", stop_at_telemetry)

    with pytest.raises(_Stop):
        await improve_module.improve(dataset="ds", session_ids=session_ids)

    assert seen == [expected]
