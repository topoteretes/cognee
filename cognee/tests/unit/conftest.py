"""Create the relational database once, before any unit test runs.

A number of unit directories open the SQLite database directly and none of
them creates it: api/ (test_live_events), modules/agents, modules/agent_memory
and modules/session_lifecycle at the time of writing. In a full-suite run the
first of them to execute created the database and the rest rode on it; the
moment the suite is sharded across jobs, a shard that starts with any of the
others fails with ``sqlite3.OperationalError: unable to open database file``
or ``no such table``. api/test_live_events fails even alone on a clean
checkout. One session-scoped fixture here makes every shard self-sufficient
by construction, instead of one copy per directory that happens to need it.

Cheap: SQLite in .cognee_system, migrations run in well under a second.
Tests that never touch the relational database are unaffected.
"""

import asyncio
import logging
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import pytest_asyncio

from cognee.tests.utils.keyless_gate_targets import KEYLESS_GATE_PATCH_TARGETS

logger = logging.getLogger(__name__)


@pytest.fixture(autouse=True, scope="session")
def _relational_db_for_unit_tests():
    async def _run():
        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.run_migrations import run_migrations

        try:
            await run_migrations()
        except Exception:
            logger.debug("Ignoring exception in _relational_db_for_unit_tests._run", exc_info=True)
            db_engine = get_relational_engine()
            await db_engine.create_database()
            await run_migrations()

    asyncio.run(_run())
    # The engine built above is process-global (@lru_cache) and bound to the
    # event loop asyncio.run() just closed. Drop the cache so per-test loops
    # get a fresh engine -- otherwise async tests that share it hit "Event
    # loop is closed" (GeneratorExit on Linux/macOS, a hang on Windows).
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )

    create_relational_engine.cache_clear()


@pytest.fixture(autouse=True)
def _operation_origin_starts_as_the_sdk():
    from cognee.modules.operations.origin import ORIGIN_SDK, operation_origin_scope

    with operation_origin_scope(ORIGIN_SDK):
        yield


@pytest.fixture(autouse=True)
def _no_throttling_carries_over(monkeypatch):
    """Each test starts with no LLM or embedding throttling.

    The two overload policies are process-wide and throttling lasts 900 s (LLM) or
    60 s (embeddings), so a test that sends a 429 through a real engine would
    otherwise throttle the tests after it.
    """
    from cognee.infrastructure.databases.vector.embeddings.config import (
        embedding_overload_policy,
    )
    from cognee.infrastructure.llm.config import llm_overload_policy

    for policy in (llm_overload_policy, embedding_overload_policy):
        monkeypatch.setattr(policy, "_paced_until", 0.0)


@pytest.fixture(autouse=True)
def _keyless_gates_see_a_usable_llm():
    """Unit tests mock the LLM call itself; the keyless gates must not skip it.

    CI has no key, so tests that mock the downstream LLM call would otherwise
    take the keyless branch. A meta-test keeps this target list synchronized
    with module-level ``llm_available`` imports.
    """
    with ExitStack() as stack:
        for target in KEYLESS_GATE_PATCH_TARGETS:
            stack.enter_context(patch(target, return_value=True))
        yield


@pytest.fixture(autouse=True)
def _no_background_task_outlives_its_test():
    """Fail a test that leaves a registered background task unfinished.

    The registry is process-wide and each test gets its own event loop, so a task the
    test leaves behind can never finish once that loop closes: it stays counted by
    ``pending_background_tasks()`` and breaks whichever test later counts it, on
    whatever CI shard the split happens to put them together. Fail where it starts,
    and drop the task so it does not reach the next test. Drain the task in the test
    (``wait_for_background_tasks()``) or cancel it.
    """
    from cognee.infrastructure.background_tasks import _BACKGROUND_TASKS

    before = {task for task in _BACKGROUND_TASKS if not task.done()}
    yield
    leaked = {task for task in _BACKGROUND_TASKS if not task.done()} - before
    if leaked:
        _BACKGROUND_TASKS.difference_update(leaked)
        names = ", ".join(sorted(task.get_coro().__qualname__ for task in leaked))
        pytest.fail(f"Test left registered background task(s) unfinished: {names}")


@pytest_asyncio.fixture
async def enola_serve_sandbox(monkeypatch, tmp_path):
    """Let a test run real ``enola serve`` processes without leaving anything behind.

    The system folder and the home folder point into ``tmp_path``, the server
    reads local paths, and every process is stopped after the test.
    """
    import importlib

    from cognee.base_config import get_base_config
    from cognee.tasks.code_graph import enola_serve

    storage_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")

    monkeypatch.setattr(get_base_config(), "system_root_directory", str(tmp_path / "system"))
    # enola takes the home folder from HOME, and on Windows from USERPROFILE.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", True)

    yield
    await enola_serve.stop()


@pytest.fixture
def presidio_spacy_model(monkeypatch):
    for dependency in ("faker", "presidio_analyzer"):
        pytest.importorskip(dependency, reason="needs the capture-scrub extra")
    spacy = pytest.importorskip("spacy", reason="needs the capture-scrub extra")

    from cognee.modules.observability.llm_calls.scrubber import _get_scrubber

    model = spacy.blank("en")
    model.add_pipe("entity_ruler").add_patterns(
        [
            {"label": "PERSON", "pattern": name}
            for name in ("John Smith", "Jane Doe", "June Brown", "Will Smith")
        ]
    )
    monkeypatch.setattr(spacy, "load", lambda _: model)
    _get_scrubber.cache_clear()
    yield
    _get_scrubber.cache_clear()


@pytest.fixture
def stub_run_reservation(monkeypatch):
    """Reserve a permanent ``remember()``'s add and cognify runs without databases.

    The permanent path passes the migration gate, write-checks its dataset and
    records both runs as started before it calls add() and cognify()
    (``reserve_pipeline_run``). For tests whose users and datasets are stand-ins
    and whose add() and cognify() are stubs, the dataset resolves to the passed
    ``dataset_id`` (or a fresh id) under the passed name, and the reserved runs
    are stand-ins that count as continued, so nothing is written and nothing is
    left to close. Tests of the reservation itself must not request it.
    """
    import importlib
    from types import SimpleNamespace
    from uuid import uuid4

    remember_module = importlib.import_module("cognee.api.v1.remember.remember")

    async def no_migrations(datasets, user):
        return None

    async def resolve(dataset_name, dataset_id=None, user=None):
        return user, SimpleNamespace(id=dataset_id or uuid4(), name=dataset_name)

    async def reserve(pipeline_name, dataset_id, user):
        return SimpleNamespace(
            pipeline_run_id=uuid4(),
            pipeline_name=pipeline_name,
            dataset_id=dataset_id,
            continued=True,
        )

    monkeypatch.setattr("cognee.modules.migrations.startup.run_migrations_and_block", no_migrations)
    monkeypatch.setattr(remember_module, "resolve_authorized_user_dataset", resolve)
    monkeypatch.setattr(remember_module, "reserve_pipeline_run", reserve)
