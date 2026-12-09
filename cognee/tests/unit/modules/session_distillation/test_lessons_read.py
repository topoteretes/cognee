"""Unit tests for the lessons request, the use count, stored-lesson judging and
first lessons (SDK-2023). Rows, the vector store, enola and the LLM are faked."""

import importlib
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.session_distillation import first_lessons, lessons, stored_lessons
from cognee.modules.session_distillation.first_lessons import (
    MARKDOWN_SOURCE,
    MAX_FIRST_LESSONS,
    FirstLesson,
    write_first_lessons,
)
from cognee.modules.session_distillation.lesson_gate import (
    GATE_FAILED,
    GATE_PASSED,
    GATE_UNJUDGED,
    REASON_STARTS_WITH_LABEL,
    GateCheck,
    is_one_sentence,
    starts_with_label,
)
from cognee.modules.session_distillation.lessons import (
    increase_use_counts,
    lesson_statement,
    read_lessons,
)
from cognee.modules.session_distillation.stored_lessons import judge_stored_lessons

DATASET = SimpleNamespace(id=uuid4(), name="agent_sessions", owner_id=uuid4())
PROJECT = ["repo:shop"]
OTHER_PROJECT = ["repo:docs"]


def _lesson(statement, project=PROJECT, **metadata):
    return SimpleNamespace(
        id=uuid4(),
        statement=statement,
        node_set=[SESSION_LEARNINGS_NODE_SET, *project],
        system_metadata={"lesson_type": "convention", "session_id": "s-1", **metadata},
        external_metadata={},
        raw_data_location="",
    )


def _patch_rows(monkeypatch, rows, summaries=()):
    async def fake_rows(dataset_id):
        return list(rows)

    async def fake_statement(row):
        return row.statement

    async def fake_summaries(dataset_id):
        return [SimpleNamespace(system_metadata=summary) for summary in summaries]

    for module in (lessons, stored_lessons, first_lessons):
        monkeypatch.setattr(module, "lesson_rows", fake_rows)
    monkeypatch.setattr(lessons, "read_statement", fake_statement)
    monkeypatch.setattr(stored_lessons, "read_statement", fake_statement)
    monkeypatch.setattr(lessons, "summary_rows", fake_summaries)


def _patch_updates(monkeypatch, rows):
    """Apply metadata changes to the fake rows, as the row-locked write does."""

    async def fake_update(dataset_id, changes):
        updated = []
        for row in rows:
            if row.id in changes and row.system_metadata.get("lesson_type"):
                for key, value in changes[row.id].items():
                    stored = row.system_metadata.get(key)
                    row.system_metadata[key] = value(stored) if callable(value) else value
                updated.append(row.id)
        return updated

    for module in (lessons, stored_lessons):
        monkeypatch.setattr(module, "update_lesson_metadata", fake_update)


# -- The lessons request ----------------------------------------------------------


def test_the_statement_is_the_text_below_the_headers_and_the_title():
    text = "Lesson-Type: pitfall\nState-Key: pitfall:x\n# Session learning (session s)\n\nDo X.\n"
    assert lesson_statement(text) == "Do X."
    assert lesson_statement("Lesson-Type: convention\n# Project lesson (CLAUDE.md)\n\nDo Y.\n") == (
        "Do Y."
    )


@pytest.mark.asyncio
async def test_a_projects_lessons_come_back_most_used_first_without_the_failed_ones(monkeypatch):
    """SDK-2023, acceptance criterion 5: a failed lesson is absent from the default list."""
    used = _lesson("Use A.", use_count=3, gate_status=GATE_PASSED)
    newer = _lesson("Use B.", session_date="2026-12-02")
    older = _lesson("Use C.", session_date="2026-12-01")
    failed = _lesson("Solution: D.", gate_status=GATE_FAILED, gate_reason=REASON_STARTS_WITH_LABEL)
    elsewhere = _lesson("Use E.", project=OTHER_PROJECT)
    _patch_rows(monkeypatch, [older, failed, newer, elsewhere, used])

    answer = await read_lessons(DATASET, PROJECT)

    assert [lesson["statement"] for lesson in answer["lessons"]] == ["Use A.", "Use B.", "Use C."]
    assert [lesson["gate_status"] for lesson in answer["lessons"]] == [
        GATE_PASSED,
        GATE_UNJUDGED,
        GATE_UNJUDGED,
    ]
    assert answer["lessons"][0]["use_count"] == 3 and answer["lessons"][1]["use_count"] == 0
    assert answer["stamps_checked"] is False and "stamp_status" not in answer["lessons"][0]
    assert all("distance" not in lesson for lesson in answer["lessons"])

    with_failed = await read_lessons(DATASET, PROJECT, include_failed=True)
    failed_lesson = next(
        lesson for lesson in with_failed["lessons"] if lesson["gate_status"] == GATE_FAILED
    )
    assert failed_lesson["gate_reason"] == REASON_STARTS_WITH_LABEL


@pytest.mark.asyncio
async def test_a_query_returns_a_distance_for_every_lesson_nearest_first(monkeypatch):
    """SDK-2023, acceptance criterion 6."""
    near = _lesson("Use A.")
    far = _lesson("Use B.")
    stamped_elsewhere = _lesson("Use C.", project=OTHER_PROJECT, stamps=[{"kind": "file"}])
    unstamped_elsewhere = _lesson("Use D.", project=OTHER_PROJECT)
    rows = [far, unstamped_elsewhere, near, stamped_elsewhere]
    _patch_rows(monkeypatch, rows)
    scores = {near.id: 0.1, stamped_elsewhere.id: 0.2, far.id: 0.3, unstamped_elsewhere.id: 0.4}

    async def fake_distances(dataset, query):
        assert query == "how do I send a batch?"
        return {str(row_id): score for row_id, score in scores.items()}

    monkeypatch.setattr(lessons, "lesson_distances", fake_distances)

    answer = await read_lessons(DATASET, PROJECT, query="how do I send a batch?")
    assert [(lesson["statement"], lesson["distance"]) for lesson in answer["lessons"]] == [
        ("Use A.", 0.1),
        ("Use C.", 0.2),
        ("Use B.", 0.3),
        ("Use D.", 0.4),
    ]

    filtered = await read_lessons(
        DATASET, PROJECT, query="how do I send a batch?", only_stamped_from_other_projects=True
    )
    assert [lesson["statement"] for lesson in filtered["lessons"]] == ["Use A.", "Use C.", "Use B."]


@pytest.mark.asyncio
async def test_distances_are_read_per_lesson_from_its_nearest_chunk(monkeypatch):
    lesson_id = uuid4()
    results = [
        SimpleNamespace(score=0.4, payload={"document_id": str(lesson_id)}),
        SimpleNamespace(score=0.2, payload={"document_id": str(lesson_id)}),
        SimpleNamespace(score=0.1, payload={}),
    ]
    seen = {}

    class FakeEngine:
        async def search(self, collection, **kwargs):
            seen.update(collection=collection, **kwargs)
            return results

    class FakeContext:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    async def fake_engine():
        return FakeEngine()

    monkeypatch.setattr(lessons, "set_database_global_context_variables", lambda *a: FakeContext())
    monkeypatch.setattr(lessons, "get_vector_engine_async", fake_engine)

    assert await lessons.lesson_distances(DATASET, "q") == {str(lesson_id): 0.2}
    assert seen["collection"] == "DocumentChunk_text"
    assert seen["limit"] is None and seen["node_name"] == [SESSION_LEARNINGS_NODE_SET]


@pytest.mark.asyncio
async def test_with_a_checkout_each_lesson_of_the_project_gets_one_stamp_status(monkeypatch):
    symbol = {"kind": "symbol", "id": "1", "name": "queue.send_batch", "body_hash": "h"}
    file = {"kind": "file", "file": "queue.py", "content_hash": "c"}
    stamped = _lesson("Use A.", stamps=[symbol, file])
    bare = _lesson("Use B.")
    elsewhere = _lesson("Use C.", project=OTHER_PROJECT, stamps=[file])
    _patch_rows(monkeypatch, [stamped, bare, elsewhere])

    async def fake_distances(dataset, query):
        return {}

    async def fake_statuses(checkout, stamps):
        assert checkout == "/work/shop" and stamps == [symbol, file]
        return [{**symbol, "status": "unchanged"}, {**file, "status": "changed"}]

    monkeypatch.setattr(lessons, "lesson_distances", fake_distances)
    monkeypatch.setattr(lessons, "stamp_statuses", fake_statuses)
    monkeypatch.setattr(lessons.enola_serve, "resolve_checkout_path", lambda checkout: checkout)

    answer = await read_lessons(DATASET, PROJECT, query="q", checkout="/work/shop")
    by_statement = {lesson["statement"]: lesson for lesson in answer["lessons"]}
    assert answer["stamps_checked"] is True
    assert by_statement["Use A."]["stamp_status"] == "changed"
    assert [stamp["status"] for stamp in by_statement["Use A."]["stamps"]] == [
        "unchanged",
        "changed",
    ]
    assert by_statement["Use B."]["stamps"] == [] and "stamp_status" not in by_statement["Use B."]
    # A lesson of another project cannot be checked against this checkout.
    assert "stamps" not in by_statement["Use C."]
    assert by_statement["Use C."]["distance"] is None


@pytest.mark.asyncio
async def test_no_stamp_status_when_enola_cannot_read_the_checkout(monkeypatch):
    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[{"kind": "file", "file": "a.py"}])])

    def unavailable(checkout):
        raise lessons.enola_serve.EnolaUnavailableError("no local paths")

    monkeypatch.setattr(lessons.enola_serve, "resolve_checkout_path", unavailable)
    answer = await read_lessons(DATASET, PROJECT, checkout="/work/shop")
    assert answer["stamps_checked"] is False and "stamps" not in answer["lessons"][0]


@pytest.mark.asyncio
async def test_todo_items_are_the_open_ones_of_the_named_branch(monkeypatch):
    def summary(session_id, updated_at, opened, closed=()):
        return {
            "summary_type": "session_summary",
            "session_id": session_id,
            "updated_at": updated_at,
            "project_node_sets": PROJECT,
            "opened_items": opened,
            "closed_items": list(closed),
        }

    first = summary(
        "s-1",
        "2026-12-01T10:00:00+00:00",
        [
            {"id": "a", "text": "Add a retry test", "git_branch": "feature/queue"},
            {"id": "b", "text": "Update the README", "git_branch": "feature/queue"},
            {"id": "c", "text": "Rename the flag", "git_branch": "main"},
        ],
    )
    second = summary("s-2", "2026-12-02T10:00:00+00:00", [], closed=["a"])
    other = {
        **summary(
            "s-3", "2026-12-03T10:00:00+00:00", [{"id": "d", "text": "x", "git_branch": "main"}]
        ),
        "project_node_sets": OTHER_PROJECT,
    }
    _patch_rows(monkeypatch, [], summaries=[first, second, other])

    on_branch = await read_lessons(DATASET, PROJECT, git_branch="feature/queue")
    assert on_branch["todo_items"] == [
        {
            "id": "b",
            "text": "Update the README",
            "git_branch": "feature/queue",
            "session_id": "s-1",
            "updated_at": "2026-12-01T10:00:00+00:00",
        }
    ]
    every_branch = await read_lessons(DATASET, PROJECT)
    assert [item["id"] for item in every_branch["todo_items"]] == ["b", "c"]


# -- Use count --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_named_lesson_gets_one_more_use_and_unknown_ids_are_reported(monkeypatch):
    used = _lesson("Use A.", use_count=2)
    fresh = _lesson("Use B.")
    document = SimpleNamespace(id=uuid4(), system_metadata={}, external_metadata={})
    missing = uuid4()
    _patch_updates(monkeypatch, [used, fresh, document])

    answer = await increase_use_counts(
        DATASET.id, [used.id, fresh.id, used.id, document.id, missing]
    )

    assert answer == {
        "increased": [str(used.id), str(fresh.id)],
        "unknown": [str(document.id), str(missing)],
    }
    assert used.system_metadata["use_count"] == 3 and fresh.system_metadata["use_count"] == 1


# -- Stored lessons ---------------------------------------------------------------


class _FakeGate:
    """A gate whose first part runs the real label and sentence tests."""

    checkout = "/work/shop"
    markdown = {"CLAUDE.md": "Run the tests.", "README.md": "A shop."}

    def __init__(self):
        self.checked = []

    async def check_statement(self, statement, *, has_source, from_markdown=False):
        self.checked.append((statement, has_source, from_markdown))
        if starts_with_label(statement):
            return GateCheck(REASON_STARTS_WITH_LABEL)
        if not is_one_sentence(statement):
            return GateCheck("not_one_sentence")
        if not has_source:
            return GateCheck("no_source")
        return GateCheck(None, [{"kind": "file", "file": "queue.py", "content_hash": "c"}])


def _patch_stage(monkeypatch, module, gate, judged=None):
    async def fake_open(checkout):
        return gate

    async def fake_judge(statement):
        return (judged or {}).get(statement)

    monkeypatch.setattr(module, "open_gate", fake_open)
    monkeypatch.setattr(module, "judge_statement", fake_judge)


@pytest.mark.asyncio
async def test_stored_lessons_of_the_sessions_project_are_marked_passed_or_failed(monkeypatch):
    """SDK-2023, acceptance criterion 5: a stored lesson that starts with "Solution:" fails."""
    labelled = _lesson("Solution: call `send_batch` once.")
    good = _lesson("Call `send_batch` in queue.py once, because it retries. (seen in 3 sessions)")
    fact = _lesson("`send_batch` lives in queue.py.")
    judged_before = _lesson("Use A.", gate_status=GATE_PASSED)
    elsewhere = _lesson("Solution: use B.", project=OTHER_PROJECT)
    rows = [labelled, good, fact, judged_before, elsewhere]
    _patch_rows(monkeypatch, rows)
    _patch_updates(monkeypatch, rows)
    gate = _FakeGate()
    _patch_stage(
        monkeypatch, stored_lessons, gate, {"`send_batch` lives in queue.py.": "not_an_instruction"}
    )

    async def fake_project(user_id, session_ids):
        return PROJECT

    monkeypatch.setattr(stored_lessons, "sessions_project", fake_project)

    counts = await judge_stored_lessons(DATASET.id, "user", ["s-9"], "/work/shop")

    assert counts == {"passed": 1, "failed": 2, "errors": 0}
    assert labelled.system_metadata["gate_status"] == GATE_FAILED
    assert labelled.system_metadata["gate_reason"] == REASON_STARTS_WITH_LABEL
    assert fact.system_metadata["gate_reason"] == "not_an_instruction"
    assert good.system_metadata["gate_status"] == GATE_PASSED and good.system_metadata["stamps"]
    # The session count of a pitfall is not part of the sentence that is judged.
    assert ("Call `send_batch` in queue.py once, because it retries.", True, False) in gate.checked
    assert "gate_status" not in elsewhere.system_metadata
    assert len(gate.checked) == 3

    _patch_rows(monkeypatch, rows)
    answer = await read_lessons(DATASET, PROJECT)
    assert labelled.statement not in [lesson["statement"] for lesson in answer["lessons"]]


@pytest.mark.asyncio
async def test_stored_lessons_are_not_judged_without_enola_or_across_projects(monkeypatch):
    unjudged = _lesson("Solution: x.")
    _patch_rows(monkeypatch, [unjudged])

    async def one_project(user_id, session_ids):
        return PROJECT

    async def several_projects(user_id, session_ids):
        return None

    async def no_gate(checkout):
        return None

    monkeypatch.setattr(stored_lessons, "open_gate", no_gate)
    monkeypatch.setattr(stored_lessons, "sessions_project", one_project)
    assert await judge_stored_lessons(DATASET.id, "u", ["s"], "/x") == {
        "skipped": "enola_unavailable"
    }
    monkeypatch.setattr(stored_lessons, "sessions_project", several_projects)
    assert await judge_stored_lessons(DATASET.id, "u", ["s", "t"], "/x") == {
        "skipped": "sessions_of_several_projects"
    }
    assert "gate_status" not in unjudged.system_metadata


# -- First lessons ----------------------------------------------------------------


class _FakeOperation:
    """Stands in for the operation record of a first-lessons run."""

    def __init__(self, records):
        self.records = records
        self.run_info = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, error_type, error, traceback):
        if error is None:
            self.records.append(self.run_info)
        return False

    def merge_run_info(self, run_info):
        self.run_info = run_info


def _patch_first_lessons(monkeypatch, gate, proposals, existing=(), judged=None, known=None):
    """``known`` are the Markdown hashes the last recorded run read (None: no run yet).
    The fourth value returned collects the record of each run that completes."""
    stored, deleted, calls, records = [], [], [], []
    rows = list(existing)
    _patch_rows(monkeypatch, rows)
    _patch_updates(monkeypatch, rows)
    _patch_stage(monkeypatch, first_lessons, gate, judged)
    monkeypatch.setattr(first_lessons, "coding_distillation_enabled", lambda: True)
    monkeypatch.setattr(first_lessons, "llm_available", lambda: True)

    async def fake_propose(files):
        calls.append(sorted(files))
        return list(proposals)

    async def fake_store(dataset, user, scope, passed, hashes):
        stored.extend(
            (proposal.statement, proposal.source_file, stamps) for proposal, stamps in passed
        )

    async def fake_delete(*, dataset_id, data_id, user, delete_dataset_if_empty):
        deleted.append(data_id)

    monkeypatch.setattr(first_lessons, "propose_first_lessons", fake_propose)
    monkeypatch.setattr(first_lessons, "_store_first_lessons", fake_store)
    from cognee.api.v1.datasets.datasets import datasets

    monkeypatch.setattr(datasets, "delete_data", fake_delete)

    async def fake_known(dataset_id, scope):
        assert scope == PROJECT
        return known

    operations = importlib.import_module("cognee.modules.operations")
    monkeypatch.setattr(first_lessons, "last_markdown_hashes", fake_known)
    monkeypatch.setattr(
        operations, "record_operation", lambda name, **kwargs: _FakeOperation(records)
    )
    return stored, deleted, calls, records


@pytest.mark.asyncio
async def test_an_indexed_repository_gets_at_most_twenty_first_lessons_that_pass_the_gate(
    monkeypatch,
):
    """SDK-2023, acceptance criterion 4."""
    proposals = [
        FirstLesson(statement="Note: read the README first.", source_file="README.md"),
        FirstLesson(statement="The shop sells things.", source_file="README.md"),
        FirstLesson(statement="Invent a rule, because why not.", source_file="NOTES.md"),
        *(
            FirstLesson(
                statement=f"Run `make test-{number}` before a commit, because CI runs it.",
                source_file="CLAUDE.md",
                lesson_type="convention",
            )
            for number in range(MAX_FIRST_LESSONS + 5)
        ),
    ]
    gate = _FakeGate()
    stored, _deleted, calls, records = _patch_first_lessons(
        monkeypatch, gate, proposals, judged={"The shop sells things.": "not_an_instruction"}
    )
    in_progress_while_storing = []
    store = first_lessons._store_first_lessons

    async def watching_store(*args):
        in_progress_while_storing.append(first_lessons._run_in_progress.get())
        await store(*args)

    monkeypatch.setattr(first_lessons, "_store_first_lessons", watching_store)

    result = await write_first_lessons("/work/shop", DATASET, None, PROJECT)

    assert in_progress_while_storing == [True] and not first_lessons._run_in_progress.get()

    assert result == {"stored": MAX_FIRST_LESSONS, "deleted": 0, "kept": 0}
    assert calls == [["CLAUDE.md", "README.md"]]
    assert records == [{"first_lessons": {"project": PROJECT, "markdown_hashes": _hashes(gate)}}]
    assert [statement for statement, _file, _stamps in stored] == [
        f"Run `make test-{number}` before a commit, because CI runs it."
        for number in range(MAX_FIRST_LESSONS)
    ]
    assert all(stamps for _statement, _file, stamps in stored)
    # The copy test is off for them, and a proposal from a file it was not given has no source.
    assert all(from_markdown for _statement, _has_source, from_markdown in gate.checked)
    assert ("Invent a rule, because why not.", False, True) in gate.checked


def _hashes(gate):
    return {file: first_lessons.compute_content_hash(text) for file, text in gate.markdown.items()}


def _first_lesson_row(source_file, hashes, statement="Run `make test` first, because CI does."):
    return _lesson(
        statement,
        source=MARKDOWN_SOURCE,
        source_file=source_file,
        source_hash=hashes[source_file],
        gate_status=GATE_PASSED,
    )


@pytest.mark.asyncio
async def test_unchanged_markdown_files_cost_no_llm_call(monkeypatch):
    gate = _FakeGate()
    hashes = _hashes(gate)
    existing = [_first_lesson_row("CLAUDE.md", hashes), _first_lesson_row("README.md", hashes)]
    stored, deleted, calls, records = _patch_first_lessons(
        monkeypatch, gate, [], existing, known=hashes
    )

    result = await write_first_lessons("/work/shop", DATASET, None, PROJECT)

    assert result == {"stored": 0, "deleted": 0, "kept": 2}
    assert calls == [] and stored == [] and deleted == [] and records == []


@pytest.mark.asyncio
async def test_a_run_that_stored_no_lesson_is_recorded_and_not_repeated(monkeypatch):
    gate = _FakeGate()
    proposals = [FirstLesson(statement="The shop sells things.", source_file="README.md")]
    judged = {"The shop sells things.": "not_an_instruction"}
    stored, _deleted, calls, records = _patch_first_lessons(
        monkeypatch, gate, proposals, judged=judged
    )

    first = await write_first_lessons("/work/shop", DATASET, None, PROJECT)

    assert first == {"stored": 0, "deleted": 0, "kept": 0} and stored == []
    assert records == [{"first_lessons": {"project": PROJECT, "markdown_hashes": _hashes(gate)}}]

    # The next run finds that record and asks nothing.
    _stored, _deleted, later_calls, later_records = _patch_first_lessons(
        monkeypatch, gate, proposals, judged=judged, known=_hashes(gate)
    )
    again = await write_first_lessons("/work/shop", DATASET, None, PROJECT)
    assert again == {"stored": 0, "deleted": 0, "kept": 0}
    assert len(calls) == 1 and later_calls == [] and later_records == []


@pytest.mark.asyncio
async def test_a_failed_run_is_not_recorded(monkeypatch):
    gate = _FakeGate()
    _stored, _deleted, _calls, records = _patch_first_lessons(monkeypatch, gate, [])

    async def failing(files):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(first_lessons, "propose_first_lessons", failing)
    with pytest.raises(RuntimeError, match="LLM down"):
        await write_first_lessons("/work/shop", DATASET, None, PROJECT)
    assert records == []


@pytest.mark.asyncio
async def test_the_lessons_of_a_changed_or_removed_markdown_file_are_replaced(monkeypatch):
    gate = _FakeGate()
    hashes = _hashes(gate)
    old_hashes = {**hashes, "CLAUDE.md": "old-hash", "AGENTS.md": "gone-hash"}
    changed = _first_lesson_row("CLAUDE.md", old_hashes)
    removed = _first_lesson_row("AGENTS.md", old_hashes)
    kept = _first_lesson_row("README.md", old_hashes)
    proposals = [
        FirstLesson(
            statement="Run `make lint` before a commit, because CI runs it.",
            source_file="CLAUDE.md",
        )
    ]
    stored, deleted, calls, records = _patch_first_lessons(
        monkeypatch, gate, proposals, [changed, removed, kept], known=old_hashes
    )

    result = await write_first_lessons("/work/shop", DATASET, None, PROJECT)

    assert result == {"stored": 1, "deleted": 2, "kept": 1}
    assert calls == [["CLAUDE.md"]]
    assert sorted(deleted, key=str) == sorted([changed.id, removed.id], key=str)
    assert stored[0][:2] == ("Run `make lint` before a commit, because CI runs it.", "CLAUDE.md")
    assert records[0]["first_lessons"]["markdown_hashes"] == hashes


@pytest.mark.asyncio
async def test_no_first_lessons_without_coding_mode_an_llm_or_enola(monkeypatch):
    _stored, _deleted, calls, _records = _patch_first_lessons(monkeypatch, _FakeGate(), [])

    async def no_gate(checkout):
        return None

    monkeypatch.setattr(first_lessons, "open_gate", no_gate)
    assert await write_first_lessons("/work/shop", DATASET, None, PROJECT) is None
    monkeypatch.setattr(first_lessons, "llm_available", lambda: False)
    assert await write_first_lessons("/work/shop", DATASET, None, PROJECT) is None
    monkeypatch.setattr(first_lessons, "coding_distillation_enabled", lambda: False)
    assert await write_first_lessons("/work/shop", DATASET, None, PROJECT) is None
    assert calls == []


@pytest.mark.asyncio
async def test_each_repository_of_the_running_pipelines_dataset_gets_first_lessons(
    monkeypatch, tmp_path
):
    cluster = importlib.import_module("cognee.tasks.code_graph.cluster")
    data_methods = importlib.import_module("cognee.modules.data.methods")
    repo = tmp_path / "shop"
    repo.mkdir()
    repo_row = SimpleNamespace(
        system_metadata={"source": "code_repo", "repo_path": str(repo)},
        external_metadata={"node_set": PROJECT},
    )
    gone_row = SimpleNamespace(
        system_metadata={"source": "code_repo", "repo_path": str(tmp_path / "gone")},
        external_metadata=None,
    )
    permissions, written = [], []

    async def fake_repo_rows(dataset_id):
        return [repo_row, gone_row]

    async def fake_authorized(dataset_ids, permission, user):
        permissions.append(permission)
        return [DATASET]

    async def fake_write(repo_path, dataset, user, node_set):
        written.append((repo_path, dataset, user, node_set))
        return {"stored": 1, "deleted": 0, "kept": 0}

    monkeypatch.setattr(cluster, "dataset_code_repo_rows", fake_repo_rows)
    monkeypatch.setattr(data_methods, "get_authorized_existing_datasets", fake_authorized)
    monkeypatch.setattr(first_lessons, "write_first_lessons", fake_write)
    monkeypatch.setattr(first_lessons, "coding_distillation_enabled", lambda: True)
    user = SimpleNamespace(id=uuid4())

    # A run does not start inside the cognify run that stores its own lessons.
    dataset_token = first_lessons.current_dataset_id.set(DATASET.id)
    run_token = first_lessons._run_in_progress.set(True)
    try:
        await first_lessons.write_first_lessons_of_current_dataset(user)
    finally:
        first_lessons._run_in_progress.reset(run_token)
        first_lessons.current_dataset_id.reset(dataset_token)
    assert written == []

    # Outside a pipeline run there is no dataset, and nothing is written.
    await first_lessons.write_first_lessons_of_current_dataset(user)
    assert written == []

    token = first_lessons.current_dataset_id.set(DATASET.id)
    try:
        await first_lessons.write_first_lessons_of_current_dataset(user)
        assert permissions == ["write"]
        assert written == [(repo, DATASET, user, PROJECT)]

        # Outside coding distillation nothing is read or written.
        monkeypatch.setattr(first_lessons, "coding_distillation_enabled", lambda: False)
        await first_lessons.write_first_lessons_of_current_dataset(user)
        assert len(written) == 1 and permissions == ["write"]
    finally:
        first_lessons.current_dataset_id.reset(token)
