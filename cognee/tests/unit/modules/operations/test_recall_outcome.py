"""What a recall or search found is kept on its operation record.

``recall_outcome`` writes under ``run_info["recall_outcome"]`` of the innermost
``recall`` or ``search`` operation. The helpers only touch the operation context; the one database is
the temporary SQLite file of the search-history test at the end.
"""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.modules.operations import recall_outcome
from cognee.modules.operations.recall_outcome import (
    MISS_NO_MATCH,
    RECALL_OUTCOME_KEY,
    current_recall_operation_id,
    note_dataset_routing_widened,
    note_recall_entries,
    note_search_results,
    note_searched_datasets,
)
from cognee.modules.search.models.Query import Query

record_operation_mod = importlib.import_module("cognee.modules.operations.record_operation")
log_query_mod = importlib.import_module("cognee.modules.search.operations.log_query")


@pytest.fixture
def operation():
    """Run the test body inside an operation of the given name; yields a factory."""
    tokens = []

    def start(name: str):
        context = record_operation_mod.OperationContext(operation_name=name)
        tokens.append(record_operation_mod._current_operation.set(context))
        return context

    yield start

    for token in reversed(tokens):
        record_operation_mod._current_operation.reset(token)


def payload(retrieved: bool):
    return SimpleNamespace(retrieved_nothing=lambda: not retrieved)


def entry(source: str, status: str | None = None):
    return SimpleNamespace(source=source, status=status)


def outcome_of(context) -> dict:
    return (context.run_info or {}).get(RECALL_OUTCOME_KEY, {})


def test_a_search_that_retrieved_from_a_dataset_is_a_hit(operation):
    context = operation("search")

    note_search_results([payload(True), payload(False)])

    assert outcome_of(context) == {
        "datasets_searched": 2,
        "datasets_answered": 1,
        "hit": True,
        "miss_cause": None,
    }


def test_a_search_whose_datasets_all_retrieved_nothing_is_a_no_match_miss(operation):
    context = operation("search")

    note_search_results([payload(False)])

    assert outcome_of(context)["hit"] is False
    assert outcome_of(context)["miss_cause"] == MISS_NO_MATCH


def test_a_recall_decides_only_once_its_sources_are_merged(operation):
    context = operation("recall")

    note_search_results([payload(False)])
    assert "hit" not in outcome_of(context)

    # The graph lane returned a completion written over an empty context.
    note_recall_entries([entry("graph")])

    assert outcome_of(context)["sources"] == {"graph": 1}
    assert outcome_of(context)["hit"] is False
    assert outcome_of(context)["miss_cause"] == MISS_NO_MATCH


def test_a_recall_answered_by_a_dataset_is_a_hit(operation):
    context = operation("recall")

    note_search_results([payload(True)])
    note_recall_entries([entry("graph"), entry("graph")])

    assert outcome_of(context)["hit"] is True
    assert outcome_of(context)["miss_cause"] is None


def test_a_recall_answered_from_the_session_is_a_hit_without_a_graph_search(operation):
    context = operation("recall")

    note_recall_entries([entry("session")])

    assert outcome_of(context) == {"sources": {"session": 1}, "hit": True, "miss_cause": None}


def test_a_memory_state_marker_names_the_cause_of_the_miss(operation):
    context = operation("recall")

    note_recall_entries([entry("system", status="build_failed")])

    assert outcome_of(context) == {"sources": {}, "hit": False, "miss_cause": "build_failed"}


def test_widening_is_kept_with_what_is_noted_after_it(operation):
    context = operation("recall")

    note_dataset_routing_widened()
    note_search_results([payload(True)])

    assert outcome_of(context)["widened"] is True
    assert outcome_of(context)["datasets_answered"] == 1


def test_an_entry_that_names_no_source_is_counted_and_never_fails_the_recall(operation):
    context = operation("recall")

    note_recall_entries([SimpleNamespace(text="from the session")])

    assert outcome_of(context) == {"sources": {"unknown": 1}, "hit": True, "miss_cause": None}


def test_a_recall_over_exactly_one_dataset_is_bound_to_it(operation):
    context = operation("recall")
    dataset_id = uuid4()

    note_searched_datasets([dataset_id])

    assert context.dataset_id == dataset_id


@pytest.mark.parametrize("dataset_ids", [None, [], [uuid4(), uuid4()]])
def test_a_recall_over_no_single_dataset_stays_without_one(operation, dataset_ids):
    context = operation("recall")

    note_searched_datasets(dataset_ids)

    assert context.dataset_id is None


def test_an_entry_whose_source_is_none_is_counted_as_unknown(operation):
    context = operation("recall")

    note_recall_entries([SimpleNamespace(source=None)])

    assert outcome_of(context)["sources"] == {"unknown": 1}


class _RaisingSource:
    @property
    def source(self):
        raise RuntimeError("source cannot be read")


@pytest.mark.parametrize(
    "entries",
    [[SimpleNamespace(source=["not", "hashable"])], [_RaisingSource()]],
    ids=["unhashable source", "source that raises"],
)
def test_a_note_that_fails_is_logged_and_does_not_fail_the_recall(operation, entries, monkeypatch):
    context = operation("recall")
    warnings = []
    monkeypatch.setattr(
        recall_outcome.logger, "warning", lambda *args, **kwargs: warnings.append(args)
    )

    note_recall_entries(entries)

    assert outcome_of(context) == {}
    assert len(warnings) == 1 and warnings[0][1] == "note_recall_entries"


def test_a_search_note_that_fails_does_not_fail_the_search(operation):
    context = operation("search")

    note_search_results([SimpleNamespace()])

    assert outcome_of(context) == {}


@pytest.mark.parametrize("name", [None, "improve", "remember"])
def test_nothing_is_recorded_outside_a_recall_or_search(operation, name):
    context = operation(name) if name else None

    note_dataset_routing_widened()
    note_search_results([payload(True)])
    note_recall_entries([entry("session")])

    assert recall_outcome._recorded_operation() is None
    assert current_recall_operation_id() is None
    if context is not None:
        assert context.run_info is None


@pytest_asyncio.fixture
async def history_engine(tmp_path, monkeypatch):
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="recall_outcome.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )

    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all, tables=[Query.__table__])

    monkeypatch.setattr(log_query_mod, "get_relational_engine", lambda: engine)
    monkeypatch.setenv("COGNEE_LOG_SEARCH_HISTORY", "true")

    yield engine

    await engine.engine.dispose()


async def _stored_operation_id(engine, query_id):
    async with engine.get_async_session() as session:
        return await session.scalar(select(Query.operation_id).where(Query.id == query_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("name, linked", [("search", True), ("improve", False), (None, False)])
async def test_a_logged_question_carries_the_id_of_its_recall_or_search(
    history_engine, name, linked
):
    # Set and reset in the test body: an async test runs in its own context,
    # so the ``operation`` fixture's token could not be reset from teardown.
    context = record_operation_mod.OperationContext(operation_name=name) if name else None
    token = record_operation_mod._current_operation.set(context)
    try:
        query = await log_query_mod.log_query("q?", "CHUNKS", uuid4())
    finally:
        record_operation_mod._current_operation.reset(token)

    stored = await _stored_operation_id(history_engine, query.id)
    assert stored == (context.operation_id if linked else None)
