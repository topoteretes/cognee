"""Tests for GET /activity/pipeline-runs (SDK-399 operation records).

Two things are checked, and both are needed:

1. **Serialization** — the SDK-399 columns reach the client with their
   NULL/0 distinction intact, and the derived ``kind`` field separates
   pipeline rows from operation rows.
2. **The statement the router built** — the fake session replays its canned
   rows for any statement, so row-level assertions alone cannot tell a correct
   query from a broken one. The visibility predicate, the ordering tiebreaker
   and the ``pipeline_name`` filter are therefore asserted on the generated
   SQLAlchemy constructs, which is what actually fails when the logic regresses.
"""

import importlib
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from sqlalchemy.sql import operators

from cognee.exceptions import CogneeApiError
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.users.exceptions import PermissionDeniedError

# The routers package re-exports the factory under the module's own name, so
# ``from ... import get_activity_router`` yields the function, not the module
# whose attributes these tests monkeypatch.
router_module = importlib.import_module("cognee.api.v1.activity.routers.get_activity_router")
run_visibility_module = importlib.import_module("cognee.modules.operations.run_visibility")
run_sessions_module = importlib.import_module("cognee.modules.pipelines.operations.run_sessions")


def _run(**overrides) -> PipelineRun:
    """A ``pipeline_runs`` row shaped like an operation record.

    Column defaults are applied on INSERT, so an unpersisted instance gets
    every attribute the router reads set explicitly here — otherwise a missing
    key would surface as an ORM ``None`` and hide a real serialization bug.
    """
    fields = {
        "id": uuid4(),
        "created_at": datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        "status": None,
        "pipeline_run_id": None,
        "pipeline_name": None,
        "dataset_id": None,
        "user_id": None,
        "operation_name": None,
        "started_at": None,
        "ended_at": None,
        "outcome": None,
        "error_class": None,
        "error_message": None,
        "tokens_in": None,
        "tokens_out": None,
        "embedding_tokens": None,
        "origin": None,
        "parent_operation_id": None,
        "background": None,
    }
    fields.update(overrides)
    return PipelineRun(**fields)


def _joined(run: PipelineRun, ds_name=None, owner_id=None, owner_email=None):
    """One result row of the pipeline_runs → datasets → users outer join."""
    return (run, ds_name, owner_id, owner_email)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeSession:
    def __init__(self, rows, statements):
        self._rows = rows
        self._statements = statements

    async def execute(self, statement):
        self._statements.append(statement)
        return _FakeResult(self._rows)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False


class _FakeEngine:
    def __init__(self, rows, statements):
        self._rows = rows
        self._statements = statements

    def get_async_session(self):
        return _FakeSession(self._rows, self._statements)


def _stub_engine(monkeypatch, rows, sessions=None) -> list:
    """Swap the router's lazily imported engine for the fake one.

    ``sessions`` maps a row id to the sessions the session lookup reports for
    it (none by default). Returns the list every executed statement is
    appended to.
    """
    from cognee.infrastructure.databases import relational as relational_module

    statements = []
    monkeypatch.setattr(
        relational_module, "get_relational_engine", lambda: _FakeEngine(rows, statements)
    )

    async def fake_session_ids(row_ids):
        return {row_id: sessions[row_id] for row_id in row_ids if row_id in (sessions or {})}

    monkeypatch.setattr(run_sessions_module, "get_run_session_ids", fake_session_ids)
    return statements


def _stub_visibility(monkeypatch, *, visible_user_ids, permitted_dataset_ids):
    async def fake_visible_user_ids(_user_id):
        return list(visible_user_ids)

    async def fake_permitted_dataset_ids(_user_id):
        return list(permitted_dataset_ids)

    monkeypatch.setattr(run_visibility_module, "get_visible_user_ids", fake_visible_user_ids)
    monkeypatch.setattr(
        run_visibility_module, "get_permitted_dataset_ids", fake_permitted_dataset_ids
    )


def _client(user_id) -> TestClient:
    app = FastAPI()
    app.include_router(router_module.get_activity_router(), prefix="/activity")
    app.dependency_overrides[router_module.get_authenticated_user] = lambda: SimpleNamespace(
        id=user_id, tenant_id=None, email="me@example.com"
    )

    # The real app registers this in cognee/api/client.py. Without it a
    # CogneeApiError escapes TestClient as a bare Python exception, and a test
    # asserting only that it propagates would pass even if callers never got
    # the documented status code.
    @app.exception_handler(CogneeApiError)
    async def _cognee_error_handler(_request, exc: CogneeApiError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": f"{exc.message} [{exc.name}]"},
        )

    return TestClient(app)


def _where_terms(statement) -> dict:
    """Map column name -> operator for the top-level terms of a WHERE clause."""
    clauses = getattr(statement.whereclause, "clauses", [statement.whereclause])
    return {clause.left.name: clause.operator for clause in clauses}


# --------------------------------------------------------------------------- #
# Visibility
# --------------------------------------------------------------------------- #


def test_operation_row_without_dataset_is_visible_to_its_own_user(monkeypatch):
    """recall/prune records carry no dataset_id, so a dataset-only predicate
    would drop them. The response must contain the row *and* the query must
    actually be OR-ed over user_id — the fake session replays rows regardless,
    so only the statement assertion proves the predicate."""
    user_id = uuid4()
    run = _run(user_id=user_id, operation_name="recall", origin="sdk", outcome="succeeded")
    statements = _stub_engine(monkeypatch, [_joined(run)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[uuid4()])

    response = _client(user_id).get("/activity/pipeline-runs")

    assert response.status_code == 200
    body = response.json()
    assert [row["id"] for row in body] == [str(run.id)]
    assert body[0]["dataset_id"] is None
    assert body[0]["user_id"] == str(user_id)

    where = statements[0].whereclause
    assert where.operator is operators.or_
    assert _where_terms(statements[0]) == {
        "user_id": operators.in_op,
        "dataset_id": operators.in_op,
    }


def test_an_improve_row_carries_its_lessons_only_for_a_readable_dataset(monkeypatch):
    """SDK-2023: the lessons an improve run stored and rejected are the dataset's
    content, so they follow the dataset's read permission."""
    user_id, readable, unreadable = uuid4(), uuid4(), uuid4()
    lessons = {
        "stored": [
            {"session_id": "s", "data_id": "d", "statement": "Use `x`.", "lesson_type": "other"}
        ],
        "rejected": [{"session_id": "s", "statement": "y", "reason": "names_nothing"}],
    }
    run_info = {"distill_sessions_lessons": lessons}
    shown = _run(user_id=user_id, operation_name="improve", dataset_id=readable, run_info=run_info)
    hidden = _run(
        user_id=user_id, operation_name="improve", dataset_id=unreadable, run_info=run_info
    )
    plain = _run(user_id=user_id, operation_name="improve", dataset_id=readable, run_info=None)
    other = _run(user_id=user_id, operation_name="recall", dataset_id=readable, run_info=run_info)
    _stub_engine(monkeypatch, [_joined(run) for run in (shown, hidden, plain, other)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[readable])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["lessons"] == lessons
    assert "lessons" not in body[1]
    assert body[2]["lessons"] is None
    assert "lessons" not in body[3]


def test_a_first_lessons_row_carries_its_lessons_only_for_a_readable_dataset(monkeypatch):
    """The lessons written after cognify() are listed on their own run, as an improve
    run's are, so the inspector can show them (cognee-integrations #687)."""
    user_id, readable, unreadable = uuid4(), uuid4(), uuid4()
    lessons = {
        "stored": [
            {
                "data_id": "d",
                "statement": "Run `make lint` before a commit, because CI runs it.",
                "lesson_type": "convention",
                "source_file": "CLAUDE.md",
            }
        ],
        "rejected": [{"statement": "The shop sells things.", "reason": "names_nothing"}],
    }
    run_info = {"first_lessons": {"repo": "r", "project": [], "lessons": lessons}}
    shown = _run(
        user_id=user_id, operation_name="first_lessons", dataset_id=readable, run_info=run_info
    )
    hidden = _run(
        user_id=user_id, operation_name="first_lessons", dataset_id=unreadable, run_info=run_info
    )
    skipped = _run(
        user_id=user_id,
        operation_name="first_lessons",
        dataset_id=readable,
        run_info={"first_lessons": {"repo": "r", "project": [], "skipped": "cloned_from_url"}},
    )
    _stub_engine(monkeypatch, [_joined(run) for run in (shown, hidden, skipped)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[readable])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["lessons"] == lessons
    assert "lessons" not in body[1]
    assert body[2]["lessons"] is None


def test_own_row_on_an_unreadable_dataset_hides_the_dataset_join_fields(monkeypatch):
    """The user_id term can surface a row whose dataset_id the caller cannot
    read (write-only permission, or a since-revoked read grant) — the row
    itself must still show, since it is the caller's own operation, but the
    joined dataset_name/owner_id/owner_email are read-gated information the
    join alone must not leak just because the row passed the OR predicate."""
    user_id = uuid4()
    unreadable_dataset_id = uuid4()
    owner_id = uuid4()
    run = _run(
        user_id=user_id,
        operation_name="cognify",
        dataset_id=unreadable_dataset_id,
    )
    _stub_engine(monkeypatch, [_joined(run, "secret-dataset", owner_id, "owner@example.com")])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[uuid4()])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["dataset_id"] == str(unreadable_dataset_id)
    assert body[0]["dataset_name"] is None
    assert body[0]["owner_id"] is None
    assert body[0]["owner_email"] is None


def test_a_failed_row_carries_its_error_message(monkeypatch):
    """A failed run says why, not only which exception class: an enola
    failure is a timeout, a crash, a bad path, a missing facts.jsonl or an
    unsupported format, and only the message tells them apart."""
    user_id = uuid4()
    dataset_id = uuid4()
    message = "enola timed out after 600.0 seconds on '/Users/[user]/repo'."
    run = _run(
        user_id=user_id,
        pipeline_name="code_graph",
        dataset_id=dataset_id,
        outcome="failed",
        error_class="EnolaSnapshotError",
        error_message=message,
    )
    no_dataset = _run(
        user_id=user_id, operation_name="recall", outcome="failed", error_message="boom"
    )
    _stub_engine(monkeypatch, [_joined(run, "repo"), _joined(no_dataset)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[dataset_id])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["error_class"] == "EnolaSnapshotError"
    assert body[0]["error_message"] == message
    assert body[1]["error_message"] == "boom"


def test_own_row_on_an_unreadable_dataset_hides_its_error_message(monkeypatch):
    """The message can name the dataset's content, so it is read-gated like
    dataset_name; the class stays, as it names no content."""
    user_id = uuid4()
    run = _run(
        user_id=user_id,
        pipeline_name="code_graph",
        dataset_id=uuid4(),
        outcome="failed",
        error_class="EnolaSnapshotError",
        error_message="Repository path '/secret/repo' is not a directory.",
    )
    _stub_engine(monkeypatch, [_joined(run, "secret-dataset")])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[uuid4()])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["error_class"] == "EnolaSnapshotError"
    assert body[0]["error_message"] is None


def test_visibility_is_user_only_when_no_dataset_is_readable(monkeypatch):
    """With no readable datasets there is no dataset term to OR in, and the
    predicate must stay a plain user_id filter rather than an ``IN ()`` that
    matches nothing."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    response = _client(user_id).get("/activity/pipeline-runs")

    assert response.status_code == 200
    assert response.json() == []
    assert _where_terms(statements[0]) == {"user_id": operators.in_op}


def test_unreadable_dataset_id_returns_403(monkeypatch):
    """An explicit dataset the caller cannot read is a 403 through the global
    CogneeApiError handler, not an empty feed and not an unhandled exception."""
    user_id = uuid4()
    _stub_engine(monkeypatch, [])

    async def denied(_user_id, _permission, _dataset_ids):
        raise PermissionDeniedError("User does not have read permission on dataset")

    monkeypatch.setattr(run_visibility_module, "get_specific_user_permission_datasets", denied)

    response = _client(user_id).get("/activity/pipeline-runs", params={"dataset_id": str(uuid4())})

    assert response.status_code == 403
    assert "read permission" in response.json()["detail"]


# --------------------------------------------------------------------------- #
# Serialization of the SDK-399 columns
# --------------------------------------------------------------------------- #


def test_zero_tokens_serialize_as_zero_not_null(monkeypatch):
    """NULL means "not measured" and 0 means "measured zero" (see
    PipelineRun.py). A truthiness check would collapse the two."""
    user_id = uuid4()
    run = _run(
        user_id=user_id, operation_name="search", tokens_in=0, tokens_out=0, embedding_tokens=0
    )
    _stub_engine(monkeypatch, [_joined(run)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["tokens_in"] == 0
    assert body[0]["tokens_out"] == 0
    assert body[0]["embedding_tokens"] == 0


def test_legacy_row_returns_every_new_column_as_null(monkeypatch):
    """Pre-SDK-399 rows were not backfilled, so every operation column is
    NULL. They must still be present as keys instead of erroring or vanishing."""
    user_id = uuid4()
    dataset_id = uuid4()
    owner_id = uuid4()
    run = _run(
        created_at=datetime(2025, 6, 1, tzinfo=timezone.utc),
        status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
        pipeline_run_id=uuid4(),
        pipeline_name="cognify_pipeline",
        dataset_id=dataset_id,
    )
    _stub_engine(monkeypatch, [_joined(run, "docs", owner_id, "owner@example.com")])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[dataset_id])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["status"] == "DATASET_PROCESSING_COMPLETED"
    assert body[0]["dataset_name"] == "docs"
    assert body[0]["owner_email"] == "owner@example.com"
    for column in (
        "operation_name",
        "origin",
        "outcome",
        "background",
        "error_class",
        "error_message",
        "tokens_in",
        "tokens_out",
        "embedding_tokens",
        "started_at",
        "ended_at",
        "user_id",
        "parent_operation_id",
    ):
        assert body[0][column] is None, column
    assert body[0]["session_ids"] == []


def test_kind_distinguishes_pipeline_rows_from_operation_rows(monkeypatch):
    """pipeline_name is the only reliable marker: operation_name is set on both
    kinds, so clients need the derived field."""
    user_id = uuid4()
    pipeline_run = _run(
        user_id=user_id, pipeline_name="cognify_pipeline", operation_name="cognify_pipeline"
    )
    operation_run = _run(user_id=user_id, operation_name="recall")
    _stub_engine(monkeypatch, [_joined(pipeline_run), _joined(operation_run)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert [row["kind"] for row in body] == ["pipeline", "operation"]
    assert body[1]["pipeline_name"] is None
    # Same operation_name on both kinds — that is why kind is derived.
    assert body[0]["operation_name"] == "cognify_pipeline"


def test_background_row_keeps_its_outcome(monkeypatch):
    """background=True makes outcome="succeeded" mean accepted-and-started.
    The router documents that ambiguity rather than dropping the field, so
    callers can still deduplicate and audit those rows."""
    user_id = uuid4()
    run = _run(
        user_id=user_id,
        operation_name="cognify",
        background=True,
        outcome="succeeded",
        origin="api",
    )
    _stub_engine(monkeypatch, [_joined(run)])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    body = _client(user_id).get("/activity/pipeline-runs").json()

    assert body[0]["background"] is True
    assert body[0]["outcome"] == "succeeded"


# --------------------------------------------------------------------------- #
# Paging and filtering
# --------------------------------------------------------------------------- #


def test_limit_and_offset_are_forwarded_with_a_stable_tiebreaker(monkeypatch):
    """created_at alone orders equal timestamps arbitrarily, so OFFSET paging
    over a table that gains a row per operation re-serves rows the client
    already saw. id must be part of the ORDER BY."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    response = _client(user_id).get("/activity/pipeline-runs", params={"limit": 10, "offset": 20})

    assert response.status_code == 200
    # _limit/_offset are SQLAlchemy internals, but they are the only way to read
    # back the values without a live database.
    assert (statements[0]._limit, statements[0]._offset) == (10, 20)
    assert "ORDER BY pipeline_runs.created_at DESC, pipeline_runs.id DESC" in str(statements[0])


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 501}, {"offset": -1}],
    ids=["limit-0", "limit-501", "offset-negative"],
)
def test_out_of_range_pagination_is_rejected(monkeypatch, params):
    """ge/le bounds keep a caller from asking for a whole-table scan (or an
    empty page) instead of the endpoint silently clamping."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    response = _client(user_id).get("/activity/pipeline-runs", params=params)

    assert response.status_code == 422
    assert statements == []


def test_pipeline_name_filters_by_exact_match(monkeypatch):
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    response = _client(user_id).get(
        "/activity/pipeline-runs", params={"pipeline_name": "cognify_pipeline"}
    )

    assert response.status_code == 200
    # The filter is AND-ed on top of the visibility predicate, so the
    # top-level clause list carries both.
    name_terms = [
        clause
        for clause in statements[0].whereclause.clauses
        if getattr(clause, "left", None) is not None and clause.left.name == "pipeline_name"
    ]
    assert len(name_terms) == 1
    assert name_terms[0].operator is operators.eq
    assert name_terms[0].right.value == "cognify_pipeline"


def test_no_pipeline_name_leaves_the_filter_out(monkeypatch):
    """Operation records have no pipeline_name, so an always-applied filter
    would hide them entirely."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    _client(user_id).get("/activity/pipeline-runs")

    assert "pipeline_name" not in _where_terms(statements[0])


def test_session_id_filters_through_the_session_table(monkeypatch):
    """The session page asks for one session's improve runs (CLO-1105), including
    runs of an improve over several sessions: the filter is row id IN the rows
    pipeline_run_sessions lists for that session, not an equality on session_id."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    response = _client(user_id).get(
        "/activity/pipeline-runs",
        params={"pipeline_name": "memify_pipeline", "session_id": "chat_1"},
    )

    assert response.status_code == 200
    id_terms = [
        clause
        for clause in statements[0].whereclause.clauses
        if getattr(clause, "left", None) is not None and clause.left.name == "id"
    ]
    assert len(id_terms) == 1
    assert id_terms[0].operator is operators.in_op
    compiled = str(id_terms[0].right.compile(compile_kwargs={"literal_binds": True}))
    assert "FROM pipeline_run_sessions" in compiled
    assert "pipeline_run_sessions.session_id = 'chat_1'" in compiled
    assert "session_id" not in _where_terms(statements[0])


def test_rows_list_every_session_they_belong_to(monkeypatch):
    user_id = uuid4()
    two = _run(user_id=user_id)
    one = _run(user_id=user_id)
    none = _run(user_id=user_id)
    _stub_engine(
        monkeypatch,
        [_joined(two), _joined(one), _joined(none)],
        sessions={two.id: ["chat_1", "chat_2"], one.id: ["chat_1"]},
    )
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    rows = _client(user_id).get("/activity/pipeline-runs").json()

    assert [r["session_ids"] for r in rows] == [["chat_1", "chat_2"], ["chat_1"], []]
    assert all("session_id" not in r for r in rows)


def test_no_session_id_leaves_the_filter_out(monkeypatch):
    """Most rows carry no session id, so an always-applied filter would hide them."""
    user_id = uuid4()
    statements = _stub_engine(monkeypatch, [])
    _stub_visibility(monkeypatch, visible_user_ids=[user_id], permitted_dataset_ids=[])

    _client(user_id).get("/activity/pipeline-runs")

    assert "session_id" not in _where_terms(statements[0])
