"""Tests of judging stored coding lessons (SDK-2023): which lessons are judged, what a
verdict records, what becomes of a failed lesson's memory, and how errors are counted.
Rows, enola and the LLM are faked; the gate itself is real."""

import importlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.session_distillation import lesson_gate, lessons, stored_lessons
from cognee.modules.session_distillation.lesson_gate import (
    GATE_FAILED,
    GATE_PASSED,
    REASON_NAMES_NOTHING,
    REASON_NOT_AN_INSTRUCTION,
    REASON_STARTS_WITH_LABEL,
    LessonGate,
    build_markdown_index,
)
from cognee.modules.session_distillation.lessons import read_lessons
from cognee.modules.session_distillation.stored_lessons import (
    REASON_CHECKOUT_OF_ANOTHER_PROJECT,
    REASON_ENOLA_UNAVAILABLE,
    REASON_SEVERAL_PROJECTS,
    checkout_is_of_project,
    judge_stored_lessons,
    needs_judgement,
)

USER = SimpleNamespace(id=uuid4())
DATASET = SimpleNamespace(id=uuid4(), name="agent_sessions", owner_id=USER.id)
PROJECT = ["repo:shop"]
OTHER_PROJECT = ["repo:docs"]
CHECKOUT = Path("/work/shop")
COMMIT = "c0ffee"
STAMP = {"kind": "symbol", "id": "1", "name": "send_batch", "file": "queue.py", "body_hash": "h"}


def _lesson(statement, project=PROJECT, **metadata):
    return SimpleNamespace(
        id=uuid4(),
        statement=statement,
        node_set=[SESSION_LEARNINGS_NODE_SET, *project],
        system_metadata={"lesson_type": "convention", "session_id": "s-1", **metadata},
        external_metadata={},
        raw_data_location="",
    )


class _Stage:
    """What the stage touches outside the gate: the lesson rows, the judge, the
    project of the sessions, and the memory of the dataset. ``found`` are the names
    enola finds in the checkout."""

    def __init__(self, monkeypatch, rows, judged=None, found=("send_batch",)):
        self.rows = rows
        self.found = set(found)
        self.judged = dict(judged or {})
        self.judge_calls: list[str] = []
        self.forgotten: list = []
        self.reset: list = []
        self.cognified: list = []
        self.cognify_error: Exception | None = None

        async def fake_rows(dataset_id, file=None):
            return list(self.rows)

        async def fake_statement(row):
            return row.statement

        async def fake_update(dataset_id, changes):
            for row in self.rows:
                if row.id in changes:
                    row.system_metadata.update(changes[row.id])
            return list(changes)

        async def fake_symbols(root, names, files):
            return [{**STAMP, "name": name} for name in names if name in self.found]

        async def fake_files(root, files):
            return []

        async def fake_judge(statement):
            self.judge_calls.append(statement)
            answer = self.judged.get(statement)
            if isinstance(answer, Exception):
                raise answer
            return answer

        async def fake_project(user_id, session_ids):
            return PROJECT

        async def of_project(dataset_id, project, root):
            return True

        async def fake_delete(dataset_id, data_id, user):
            assert dataset_id == DATASET.id and user is USER
            self.forgotten.append(data_id)

        async def fake_reset(dataset_id, data_id):
            assert dataset_id == DATASET.id
            self.reset.append(data_id)

        async def fake_cognify(*, datasets, data, user):
            assert datasets == [DATASET.id] and user is USER
            if self.cognify_error is not None:
                raise self.cognify_error
            self.cognified.append(list(data))

        for module in (lessons, stored_lessons):
            monkeypatch.setattr(module, "lesson_rows", fake_rows)
            monkeypatch.setattr(module, "read_statement", fake_statement)
        monkeypatch.setattr(stored_lessons, "update_lesson_metadata", fake_update)
        monkeypatch.setattr(lesson_gate, "stamp_symbols", fake_symbols)
        monkeypatch.setattr(lesson_gate, "stamp_files", fake_files)
        monkeypatch.setattr(stored_lessons, "judge_statement", fake_judge)
        monkeypatch.setattr(stored_lessons, "sessions_project", fake_project)
        monkeypatch.setattr(stored_lessons, "checkout_is_of_project", of_project)
        monkeypatch.setattr(stored_lessons, "_git_answer", lambda root, *args: COMMIT)
        forget_module = importlib.import_module("cognee.api.v1.forget.forget")
        monkeypatch.setattr(forget_module, "delete_data_memory", fake_delete)
        monkeypatch.setattr(forget_module, "reset_memory_status", fake_reset)
        monkeypatch.setattr(
            importlib.import_module("cognee.api.v1.cognify"), "cognify", fake_cognify
        )

    @property
    def gate(self) -> LessonGate:
        return LessonGate(
            root=CHECKOUT,
            markdown_index=build_markdown_index({}),
            known_words=frozenset(),
            command_words=frozenset(),
        )

    async def run(self) -> dict:
        return await judge_stored_lessons(DATASET.id, USER, ["s-9"], self.gate)


@pytest.mark.asyncio
async def test_stored_lessons_of_the_sessions_project_are_marked_passed_or_failed(monkeypatch):
    """SDK-2023, acceptance criterion 5: a stored lesson that starts with "Solution:" fails."""
    labelled = _lesson("Solution: call `send_batch` once.")
    good = _lesson("Call `send_batch` once, because it retries. (seen in 3 sessions)")
    fact = _lesson("`send_batch` retries on its own.")
    judged_before = _lesson("Use A.", gate_status=GATE_PASSED)
    elsewhere = _lesson("Solution: use B.", project=OTHER_PROJECT)
    stage = _Stage(
        monkeypatch,
        [labelled, good, fact, judged_before, elsewhere],
        judged={"`send_batch` retries on its own.": REASON_NOT_AN_INSTRUCTION},
    )

    assert await stage.run() == {"passed": 1, "failed": 2, "errors": 0}

    assert labelled.system_metadata["gate_status"] == GATE_FAILED
    assert labelled.system_metadata["gate_reason"] == REASON_STARTS_WITH_LABEL
    assert fact.system_metadata["gate_reason"] == REASON_NOT_AN_INSTRUCTION
    assert good.system_metadata["gate_status"] == GATE_PASSED
    assert good.system_metadata["stamps"] == [STAMP]
    # A verdict records the checkout and the commit it was made against.
    for row in (labelled, good, fact):
        assert row.system_metadata["gate_checkout"] == str(CHECKOUT)
        assert row.system_metadata["gate_commit"] == COMMIT
    # The session count of a pitfall is not part of the sentence that is judged, and
    # a lesson the first part rejects costs no LLM call.
    assert stage.judge_calls.count("Call `send_batch` once, because it retries.") == 1
    assert len(stage.judge_calls) == 2
    assert "gate_status" not in elsewhere.system_metadata
    assert "gate_checkout" not in judged_before.system_metadata


@pytest.mark.asyncio
async def test_a_failed_lesson_loses_its_memory_and_keeps_its_row(monkeypatch):
    """Recall and search do not read the gate's verdict, so a failed lesson's memory
    is deleted. Its row stays, for ``include_failed``."""
    labelled = _lesson("Solution: call `send_batch` once.")
    good = _lesson("Call `send_batch` once, because it retries.")
    stage = _Stage(monkeypatch, [labelled, good])

    async def no_summaries(dataset_id):
        return []

    monkeypatch.setattr(lessons, "summary_rows", no_summaries)

    await stage.run()

    # The failed lesson's memory is deleted but its cognify status is kept, so no later
    # cognify of the dataset brings it back.
    assert stage.forgotten == [labelled.id] and stage.reset == [] and stage.cognified == []
    default = await read_lessons(DATASET, PROJECT)
    assert [lesson["statement"] for lesson in default["lessons"]] == [good.statement]
    with_failed = await read_lessons(DATASET, PROJECT, include_failed=True)
    failed = next(
        lesson for lesson in with_failed["lessons"] if lesson["gate_status"] == GATE_FAILED
    )
    assert failed["statement"] == labelled.statement
    assert failed["gate_reason"] == REASON_STARTS_WITH_LABEL


@pytest.mark.asyncio
async def test_a_verdict_that_depends_on_the_checkout_is_judged_again_on_another_commit(
    monkeypatch,
):
    """``names_nothing`` was right for the commit it was made against. On another
    commit the function exists, so the lesson passes and gets its memory back."""
    earlier = {"gate_status": GATE_FAILED, "gate_checkout": str(CHECKOUT), "gate_commit": "old"}
    now_found = _lesson(
        "Call `send_batch` once, because it retries.", gate_reason=REASON_NAMES_NOTHING, **earlier
    )
    still_missing = _lesson(
        "Call `old_sender` once, because it retries.", gate_reason=REASON_NAMES_NOTHING, **earlier
    )
    # A verdict that does not depend on the checkout is final.
    not_an_instruction = _lesson(
        "`send_batch` retries on its own.", gate_reason=REASON_NOT_AN_INSTRUCTION, **earlier
    )
    # So is a verdict made against this checkout and commit.
    same_commit = _lesson(
        "Call `send_batch` twice, because it retries.",
        gate_reason=REASON_NAMES_NOTHING,
        **{**earlier, "gate_commit": COMMIT},
    )
    stage = _Stage(monkeypatch, [now_found, still_missing, not_an_instruction, same_commit])

    assert await stage.run() == {"passed": 1, "failed": 1, "errors": 0}

    assert now_found.system_metadata["gate_status"] == GATE_PASSED
    assert now_found.system_metadata["gate_reason"] is None
    assert now_found.system_metadata["gate_commit"] == COMMIT
    assert still_missing.system_metadata["gate_status"] == GATE_FAILED
    assert still_missing.system_metadata["gate_commit"] == COMMIT
    assert not_an_instruction.system_metadata["gate_commit"] == "old"
    assert same_commit.system_metadata["gate_status"] == GATE_FAILED
    # Only the lesson that passes now has its status cleared and is cognified again,
    # once for the run. The one that failed before has no memory left to delete.
    assert stage.reset == [now_found.id] and stage.cognified == [[now_found.id]]
    assert stage.forgotten == []


@pytest.mark.asyncio
async def test_a_lesson_that_passes_again_stays_failed_when_its_memory_is_not_back(
    monkeypatch,
):
    """Its ``passed`` verdict is written only once the cognify that brings its memory
    back succeeded, so it is never a passed lesson with no memory."""
    earlier = {"gate_status": GATE_FAILED, "gate_checkout": str(CHECKOUT), "gate_commit": "old"}
    now_found = _lesson(
        "Call `send_batch` once, because it retries.", gate_reason=REASON_NAMES_NOTHING, **earlier
    )
    stage = _Stage(monkeypatch, [now_found])
    stage.cognify_error = RuntimeError("cognify failed")

    with pytest.raises(RuntimeError, match="cognify failed"):
        await stage.run()

    assert now_found.system_metadata["gate_status"] == GATE_FAILED
    assert now_found.system_metadata["gate_commit"] == "old"


def test_which_stored_lessons_are_judged():
    run = {"gate_checkout": "/work/shop", "gate_commit": "c1"}
    failed = {"gate_status": GATE_FAILED, "gate_reason": REASON_NAMES_NOTHING, **run}
    assert needs_judgement({"lesson_type": "pitfall"}, run)
    assert not needs_judgement({"gate_status": GATE_PASSED}, run)
    assert not needs_judgement(failed, run)
    assert needs_judgement({**failed, "gate_commit": "c0"}, run)
    assert needs_judgement({**failed, "gate_checkout": "/work/fork"}, run)
    assert not needs_judgement(
        {**failed, "gate_reason": REASON_STARTS_WITH_LABEL, "gate_commit": "c0"}, run
    )


@pytest.mark.asyncio
async def test_stored_lessons_are_not_judged_without_enola_or_across_projects(monkeypatch):
    unjudged = _lesson("Solution: x.")
    stage = _Stage(monkeypatch, [unjudged])

    assert await judge_stored_lessons(DATASET.id, USER, ["s"], None) == {
        "skipped": REASON_ENOLA_UNAVAILABLE
    }

    async def several_projects(user_id, session_ids):
        return None

    monkeypatch.setattr(stored_lessons, "sessions_project", several_projects)
    assert await stage.run() == {"skipped": REASON_SEVERAL_PROJECTS}
    assert "gate_status" not in unjudged.system_metadata and stage.forgotten == []


@pytest.mark.asyncio
async def test_a_checkout_of_another_project_leaves_the_lessons_unjudged(monkeypatch):
    """Judged against the wrong repository, every lesson would fail ``names_nothing``."""
    unjudged = _lesson("Call `send_batch` once, because it retries.")
    stage = _Stage(monkeypatch, [unjudged], found=())

    async def another_project(dataset_id, project, root):
        assert (dataset_id, project, root) == (DATASET.id, PROJECT, CHECKOUT)
        return False

    monkeypatch.setattr(stored_lessons, "checkout_is_of_project", another_project)

    assert await stage.run() == {"skipped": REASON_CHECKOUT_OF_ANOTHER_PROJECT}
    assert "gate_status" not in unjudged.system_metadata
    assert stage.judge_calls == [] and stage.forgotten == []


@pytest.mark.asyncio
async def test_the_checkout_is_the_projects_by_its_folder_or_its_git_remote(monkeypatch, tmp_path):
    cluster = importlib.import_module("cognee.tasks.code_graph.cluster")
    checkout = (tmp_path / "shop").resolve()
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "remote", "add", "origin", "git@github.com:acme/shop.git"],
        check=True,
    )

    def repo(repo_path, node_set=PROJECT, repo_url=None):
        metadata = {"source": "code_repo", "repo_path": str(repo_path)}
        if repo_url:
            metadata["repo_url"] = repo_url
        return SimpleNamespace(
            system_metadata=metadata, external_metadata={"node_set": node_set} if node_set else None
        )

    async def is_of_project(rows, project=PROJECT):
        async def fake_repo_rows(dataset_id):
            return rows

        monkeypatch.setattr(cluster, "dataset_code_repo_rows", fake_repo_rows)
        return await checkout_is_of_project(DATASET.id, project, checkout)

    # A project with no repository in the dataset cannot be compared.
    assert await is_of_project([])
    assert await is_of_project([repo(tmp_path / "docs", node_set=OTHER_PROJECT)])
    # The repository was added from this folder.
    assert await is_of_project([repo(tmp_path / "docs"), repo(checkout)])
    # The server cloned the repository the checkout is a clone of.
    clone = tmp_path / "clones" / "shop"
    assert await is_of_project([repo(clone, repo_url="https://github.com/Acme/shop")])
    # The project's repository is another one.
    assert not await is_of_project([repo(tmp_path / "docs")])
    assert not await is_of_project([repo(clone, repo_url="https://github.com/acme/docs")])
    # Sessions with no pinned node set are compared with the repositories that have none.
    assert not await is_of_project([repo(tmp_path / "docs", node_set=None)], project=[])
    assert await is_of_project([repo(tmp_path / "docs")], project=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("judge down"), LLMPaymentRequiredError("402")])
async def test_a_judgement_that_fails_leaves_the_lesson_as_it_was(monkeypatch, error):
    """A failed call is counted and the lesson stays unjudged for the next run. An
    exhausted budget ends the run, and the lessons judged before it keep their verdict."""
    labelled = _lesson("Solution: call `send_batch` once.")
    unlucky = _lesson("Call `send_batch` once, because it retries.")
    stage = _Stage(monkeypatch, [labelled, unlucky], judged={unlucky.statement: error})

    if isinstance(error, LLMPaymentRequiredError):
        with pytest.raises(LLMPaymentRequiredError, match="budget exhausted"):
            await stage.run()
    else:
        assert await stage.run() == {"passed": 0, "failed": 1, "errors": 1}

    assert labelled.system_metadata["gate_status"] == GATE_FAILED
    assert labelled.system_metadata["gate_reason"] == REASON_STARTS_WITH_LABEL
    assert "gate_status" not in unlucky.system_metadata
    assert "gate_checkout" not in unlucky.system_metadata
    assert stage.forgotten == [labelled.id]
