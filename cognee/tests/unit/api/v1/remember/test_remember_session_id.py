"""remember() reads session_id like recall and search: blank is no session (CLO-1780)."""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.improve.config import ImproveConfig

pytestmark = pytest.mark.usefixtures(
    "stub_dataset_context", "stub_session_dataset", "stub_run_reservation"
)

remember_module = importlib.import_module("cognee.api.v1.remember.remember")
debounce_module = importlib.import_module("cognee.api.v1.remember.auto_improve_debounce")
improve_pkg = importlib.import_module("cognee.api.v1.improve")


@pytest.fixture(autouse=True)
def _no_db_setup(monkeypatch):
    async def _noop_setup():
        return None

    async def no_improve(**kwargs):
        return None

    monkeypatch.setattr("cognee.modules.engine.operations.setup.setup", _noop_setup)
    monkeypatch.setattr(debounce_module, "get_improve_config", lambda: ImproveConfig())
    monkeypatch.setattr(improve_pkg, "improve", no_improve)


@pytest.fixture
def permanent_pipeline(monkeypatch):
    """add()/cognify() stubbed so the permanent path runs without databases."""

    async def fake_add(*args, **kwargs):
        return None

    async def fake_cognify(*args, **kwargs):
        return {}

    monkeypatch.setattr("cognee.api.v1.add.add", fake_add)
    monkeypatch.setattr("cognee.api.v1.cognify.cognify", fake_cognify)


@pytest.mark.asyncio
async def test_a_padded_session_id_is_stored_under_the_trimmed_id(monkeypatch):
    stored = []

    async def fake_add_to_session(session_id, data, user, node_set=None, dataset_id=None):
        stored.append(session_id)

    monkeypatch.setattr(remember_module, "_add_to_session", fake_add_to_session)

    result = await remember_module.remember(
        "note", dataset_id=uuid4(), session_id=" s1 ", user=SimpleNamespace(id=uuid4())
    )
    await result

    assert stored == ["s1"]


@pytest.mark.asyncio
async def test_a_blank_session_id_is_a_permanent_remember(monkeypatch, permanent_pipeline):
    async def no_session_write(*args, **kwargs):
        raise AssertionError("a blank session_id reached the session path")

    monkeypatch.setattr(remember_module, "_add_to_session", no_session_write)

    result = await remember_module.remember(
        "note", dataset_id=uuid4(), session_id="   ", user=SimpleNamespace(id=uuid4())
    )

    assert result.status == "completed"
