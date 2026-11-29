"""The memory-file import end to end over fakes: anchors chosen, lessons stored in the
lesson store's format, and re-imports that converge."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.session.coding_turns import turn_symbols
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.memory_files.import_memory_files import (
    MemoryFilesImportError,
    import_memory_files,
    memory_lesson_id,
    statement_key,
)
from cognee.modules.memory_files.judge import (
    JUDGE_STATEMENTS_PER_CALL,
    MemoryFileJudgementError,
    StatementJudgement,
    deterministic_lesson_type,
)
from cognee.modules.session_distillation.lesson_store import lessons_in_scope
from cognee.modules.session_distillation.models import LESSON_TYPES
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.tests.unit.modules.memory_files import import_env
from cognee.tests.unit.modules.memory_files.import_env import CODE_DATASET, DATASET, USER

CLAMP = "shop/pricing/discounts.clamp_discount"
ORDER_CANCEL = "shop/orders/service.OrderService.cancel"
REFUND_CANCEL = "shop/orders/refunds.RefundService.cancel"

CLAUDE_MD = """# Shop

## Pricing

- Discount percentages are clamped between 0 and 50.
- `OrderService.place_order()` is the only way to place an order.
- `cancel()` returns the id it was given.
- Refunds go through `OrderService.refund_order`, see `shop/pricing/legacy.py`.

## Workflow

- Commit messages use the imperative mood.
- See the links below.
"""


@pytest.fixture
def env(monkeypatch):
    return import_env.install(monkeypatch)


async def _import(files, **kwargs):
    kwargs.setdefault("code_dataset", CODE_DATASET.id)
    kwargs.setdefault("project_node_sets", ["repo:shop"])
    return await import_memory_files(
        dataset=DATASET.id,
        files=[{"path": path, "content": content} for path, content in files.items()],
        user=USER,
        **kwargs,
    )


def _by_statement(result):
    return {lesson.statement: lesson for lesson in result.lessons}


# -- Anchors, the judge and what is stored ---------------------------------------------


@pytest.mark.asyncio
async def test_each_statement_becomes_a_lesson_with_its_anchors_and_evidence(env):
    def judge(number, statement, candidates):
        if statement.startswith("See the links"):
            return StatementJudgement(number=number, usable=False, about_codebase=False)
        if statement.startswith("Commit messages"):
            return StatementJudgement(
                number=number, usable=True, about_codebase=False, lesson_type="convention"
            )
        if statement.startswith("`cancel()`"):
            refund = next(line.split(" | ")[0] for line in candidates if REFUND_CANCEL in line)
            return StatementJudgement(
                number=number,
                usable=True,
                about_codebase=True,
                lesson_type="location",
                anchors=[refund],
            )
        return StatementJudgement(
            number=number,
            usable=True,
            about_codebase=True,
            lesson_type="constraint",
            anchors=["c1"] if candidates else [],
        )

    env.judge = judge
    result = await _import({"CLAUDE.md": CLAUDE_MD})

    assert (result.stamped, result.llm_enabled, result.llm_calls) == (True, True, 1)
    assert (result.repo, result.code_dataset_id) == ("shop", CODE_DATASET.id)
    assert env.graph_context == CODE_DATASET.id
    lessons = _by_statement(result)
    assert len(lessons) == 5

    searched = lessons["Discount percentages are clamped between 0 and 50."]
    assert [(a.kind, a.name, a.evidence, a.stamp) for a in searched.anchors] == [
        ("symbol", CLAMP, "searched", "stamped")
    ]
    assert searched.lesson_type == "constraint"
    assert searched.files == ["shop/pricing/discounts.py"]
    assert [stamp["name"] for stamp in searched.symbols] == [CLAMP]

    explicit = lessons["`OrderService.place_order()` is the only way to place an order."]
    assert [(a.name, a.evidence, a.matched, a.ambiguous) for a in explicit.anchors] == [
        (
            "shop/orders/service.OrderService.place_order",
            "explicit_symbol",
            "OrderService.place_order()",
            False,
        )
    ]

    ambiguous = lessons["`cancel()` returns the id it was given."]
    assert [(a.name, a.evidence, a.ambiguous) for a in ambiguous.anchors] == [
        (REFUND_CANCEL, "explicit_symbol", True)
    ]
    assert ambiguous.lesson_type == "location"
    assert ambiguous.ambiguous == []

    stale = lessons["Refunds go through `OrderService.refund_order`, see `shop/pricing/legacy.py`."]
    assert [item["reference"] for item in stale.unresolved] == [
        "shop/pricing/legacy.py",
        "OrderService.refund_order",
    ]
    assert stale.files[-1] == "shop/pricing/legacy.py"
    # The search offered pricing symbols and the judge took the first; the missing
    # references themselves are stamped by nothing.
    assert all(anchor.evidence == "searched" for anchor in stale.anchors)

    workflow = lessons["Commit messages use the imperative mood."]
    assert (workflow.lesson_type, workflow.anchors, workflow.symbols) == ("convention", [], [])

    (report,) = result.files
    assert (report.found, report.stored, report.unchanged, report.removed) == (6, 5, 0, 0)
    assert [(d.reason, d.text, d.lines) for d in report.dropped] == [
        ("not_a_lesson", "See the links below.", (13, 13))
    ]
    assert result.totals.model_dump() == {
        "files": 1,
        "found": 6,
        "stored": 5,
        "replaced": 0,
        "relocated": 0,
        "unchanged": 0,
        "duplicates": 0,
        "dropped": 1,
        "removed": 0,
        "lessons": 5,
        "stamped_lessons": 4,
        "stamps": 4,
        "unresolved": 2,
    }


@pytest.mark.asyncio
async def test_the_judge_sees_each_statement_with_its_section_and_candidates(env):
    await _import({"CLAUDE.md": CLAUDE_MD})

    (text,) = env.llm_inputs
    assert text.startswith("REPOSITORY: shop")
    assert "[1] FILE: CLAUDE.md | SECTION: Shop > Pricing" in text
    assert (
        "  c1 | symbol function | shop/pricing/discounts.clamp_discount | "
        "shop/pricing/discounts.py | found by: search | doc: Clamp a discount percentage"
    ) in text
    # An accepted explicit anchor is shown as settled, not offered.
    assert "ANCHORS: shop/orders/service.OrderService.place_order (symbol)" in text
    assert f"| {REFUND_CANCEL} | shop/orders/refunds.py | found by: ambiguous name" in text
    assert "[5] FILE: CLAUDE.md | SECTION: Shop > Workflow\nSTATEMENT: Commit messages" in text
    assert "CANDIDATES: (none)" in text


@pytest.mark.asyncio
async def test_the_answer_is_held_to_the_candidates_offered(env):
    def judge(number, statement, candidates):
        # c9 was never offered; a statement not about the codebase keeps no anchor.
        return StatementJudgement(
            number=number,
            usable=True,
            about_codebase=not statement.startswith("Discount"),
            lesson_type="other",
            anchors=["c9", "c1", "c1", "shop/orders/service.OrderService"],
        )

    env.judge = judge
    result = await _import(
        {
            "CLAUDE.md": "- Discount percentages are clamped between 0 and 50.\n"
            "- `cancel()` returns the id it was given.\n"
        }
    )

    lessons = _by_statement(result)
    assert lessons["Discount percentages are clamped between 0 and 50."].anchors == []
    assert lessons["Discount percentages are clamped between 0 and 50."].symbols == []
    assert [a.name for a in lessons["`cancel()` returns the id it was given."].anchors] == [
        REFUND_CANCEL
    ]


@pytest.mark.asyncio
async def test_none_is_an_answer_and_the_open_name_is_recorded(env):
    env.judge = lambda number, statement, candidates: StatementJudgement(
        number=number, usable=True, about_codebase=True, lesson_type="pitfall", anchors=[]
    )
    result = await _import({"CLAUDE.md": "- `cancel()` returns the id it was given.\n"})

    (lesson,) = result.lessons
    assert (lesson.anchors, lesson.symbols, lesson.lesson_type) == ([], [], "pitfall")
    assert lesson.ambiguous == [
        {"reference": "cancel()", "candidates": [REFUND_CANCEL, ORDER_CANCEL]}
    ]


@pytest.mark.asyncio
async def test_a_name_the_graph_lacks_is_unresolved_when_the_judge_says_it_is_code(env):
    env.judge = lambda number, statement, candidates: StatementJudgement(
        number=number,
        usable=True,
        about_codebase=True,
        lesson_type="change",
        missing_names=["legacy_bulk_discount", "apply_discount", "invented"],
    )
    result = await _import(
        {"CLAUDE.md": "- Bulk orders call `legacy_bulk_discount` before `apply_discount`.\n"}
    )

    assert "UNKNOWN NAMES: legacy_bulk_discount\n" in env.llm_inputs[0]
    (lesson,) = result.lessons
    # Only the name that was listed as unknown; `apply_discount` is in the graph.
    assert lesson.unresolved == [
        {
            "reference": "legacy_bulk_discount",
            "kind": "symbol",
            "reason": "named as code of the repository, not in the code graph",
        }
    ]
    assert [anchor.name for anchor in lesson.anchors] == ["shop/pricing/discounts.apply_discount"]

    env.rows.clear()
    silent = await _import(
        {"CLAUDE.md": "- Bulk orders call `legacy_bulk_discount` before `apply_discount`.\n"},
        use_llm=False,
    )
    assert silent.lessons[0].unresolved == []


@pytest.mark.asyncio
async def test_an_answer_that_skips_a_statement_writes_nothing(env):
    env.judge = lambda number, statement, candidates: StatementJudgement(
        number=1, usable=True, about_codebase=True
    )

    with pytest.raises(MemoryFileJudgementError):
        await _import({"CLAUDE.md": CLAUDE_MD})
    assert (env.rows, env.added, env.deleted, env.cognified) == ({}, [], [], 0)


@pytest.mark.asyncio
async def test_statements_are_judged_in_batches(env):
    content = "".join(f"- Rule number {n} holds for everything.\n" for n in range(45))
    result = await _import({"CLAUDE.md": content})

    assert result.llm_calls == 3 == len(env.llm_inputs)
    assert JUDGE_STATEMENTS_PER_CALL == 20
    assert result.totals.stored == 45


@pytest.mark.asyncio
async def test_with_the_model_off_only_explicit_unambiguous_anchors_are_kept(env):
    result = await _import({"CLAUDE.md": CLAUDE_MD}, use_llm=False)

    assert (result.llm_enabled, result.llm_calls, env.llm_inputs) == (False, 0, [])
    lessons = _by_statement(result)
    assert len(lessons) == 6  # nothing is dropped as not a lesson without the model
    assert lessons["Discount percentages are clamped between 0 and 50."].anchors == []
    explicit = lessons["`OrderService.place_order()` is the only way to place an order."]
    assert [a.evidence for a in explicit.anchors] == ["explicit_symbol"]
    assert explicit.lesson_type == "constraint"  # "only"
    ambiguous = lessons["`cancel()` returns the id it was given."]
    assert ambiguous.anchors == [] and ambiguous.ambiguous[0]["reference"] == "cancel()"
    assert lessons["Commit messages use the imperative mood."].lesson_type == "convention"
    assert result.totals.stamped_lessons == 1


def test_the_deterministic_type_reads_the_wording():
    assert deterministic_lesson_type("The suite is flaky on macOS.", False) == "pitfall"
    assert deterministic_lesson_type("Reserve first; if the charge fails, never retry.", False) == (
        "constraint"
    )
    assert deterministic_lesson_type("Never import from `shop.pricing`.", True) == "constraint"
    assert deterministic_lesson_type("Discount rules live in `discounts.py`.", True) == "location"
    assert deterministic_lesson_type("Discount rules live in the cloud.", False) == "convention"
    assert deterministic_lesson_type("Use uv.", False) == "convention"
    assert {"pitfall", "constraint", "location", "convention"} <= set(LESSON_TYPES)


@pytest.mark.asyncio
async def test_without_a_code_dataset_lessons_are_stored_unstamped_and_say_so(env):
    result = await _import(
        {"CLAUDE.md": "- `clamp_discount` lives in `shop/pricing/discounts.py`.\n"},
        code_dataset=None,
    )

    assert (result.stamped, result.code_dataset_id, result.repo) == (False, None, None)
    (lesson,) = result.lessons
    assert (lesson.files, lesson.anchors, lesson.symbols) == (["shop/pricing/discounts.py"], [], [])
    (row,) = env.rows.values()
    assert row.system_metadata["anchor_basis"] == {
        "code_dataset_id": None,
        "repo": None,
        "llm": True,
    }
    assert "REPOSITORY: (no code graph was given)" in env.llm_inputs[0]

    # Importing again with the code graph stamps it: the basis changed.
    again = await _import(
        {"CLAUDE.md": "- `clamp_discount` lives in `shop/pricing/discounts.py`.\n"}
    )
    assert again.lessons[0].status == "replaced"
    assert [stamp["name"] for stamp in again.lessons[0].symbols] == [CLAMP]


# -- The stored row ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rows_are_coding_lessons_in_the_lesson_stores_format(env):
    result = await _import(
        {
            "shop/pricing/AGENTS.md": "## Rules\n\nClamp with `clamp_discount`:\n\n```python\nclamp_discount(70)\n```\n"
        }
    )

    (row,) = env.rows.values()
    (lesson,) = result.lessons
    assert row.text == (
        "Lesson-Type: convention\n# Project memory\n\n"
        "Clamp with `clamp_discount`:\n\n```python\nclamp_discount(70)\n```\n"
    )
    assert env.add_kwargs == {
        "dataset_id": DATASET.id,
        "user": USER,
        "node_set": ["session_learnings", "repo:shop"],
        # add skips a row it has completed when either is set; a relocated lesson is one.
        "incremental_loading": False,
        "data_cache": False,
    }
    assert env.cognified == 1
    metadata = row.system_metadata
    assert row.external_metadata == metadata
    assert metadata == {
        "lesson_type": "convention",
        "state_key": "",
        "session_id": "",
        "session_date": "",
        "git_commit": "",
        "git_branch": "",
        "files": ["shop/pricing/discounts.py"],
        "symbols": [
            {
                "repo": "shop",
                "file": "shop/pricing/discounts.py",
                "name": CLAMP,
                "kind": "function",
                "body_hash": "body-1111",
                "id": "1" * 32,
                "symbol_kind": "function",
                "inner_hash": "inner-1111",
            }
        ],
        "project_node_sets": ["repo:shop"],
        "source": "memory_file",
        "source_file": "shop/pricing/AGENTS.md",
        "source_lines": [3, 3],
        "sources": [{"file": "shop/pricing/AGENTS.md", "lines": [3, 3], "section": ["Rules"]}],
        "statement": "Clamp with `clamp_discount`:",
        "context": "```python\nclamp_discount(70)\n```",
        "statement_key": statement_key("Clamp with `clamp_discount`:"),
        "content_hash": metadata["content_hash"],
        "about_codebase": False,
        "anchors": [
            {
                "kind": "symbol",
                "name": CLAMP,
                "file": "shop/pricing/discounts.py",
                "evidence": "explicit_symbol",
                "matched": "clamp_discount",
                "ambiguous": False,
                "stamp": "stamped",
            },
            {
                "kind": "scope",
                "name": "shop/pricing",
                "file": "shop/pricing",
                "evidence": "scope",
                "matched": "file_location",
                "ambiguous": False,
                "stamp": "none",
            },
        ],
        "unresolved": [],
        "ambiguous": [],
        "anchor_basis": {"code_dataset_id": str(CODE_DATASET.id), "repo": "shop", "llm": True},
    }
    # The stamps are what a session lesson stores, and a row the lesson store reads.
    assert turn_symbols({"symbols": metadata["symbols"]}) == metadata["symbols"]
    assert lessons_in_scope([row], ["session_learnings", "repo:shop"]) == [row]
    assert lessons_in_scope([row], ["session_learnings", "repo:other"]) == []
    assert (
        lesson.id
        == row.id
        == memory_lesson_id(DATASET.id, ("repo:shop",), metadata["statement_key"])
    )


# -- Re-import ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unchanged_file_writes_nothing_and_asks_the_model_nothing(env):
    first = await _import({"CLAUDE.md": CLAUDE_MD})
    writes = (list(env.added), env.cognified, len(env.llm_inputs))
    rows = {row_id: json.dumps(row.system_metadata) for row_id, row in env.rows.items()}

    second = await _import({"CLAUDE.md": CLAUDE_MD})

    assert (list(env.added), env.cognified, len(env.llm_inputs)) == writes
    assert env.deleted == []
    assert {row_id: json.dumps(row.system_metadata) for row_id, row in env.rows.items()} == rows
    assert [lesson.status for lesson in second.lessons] == ["unchanged"] * 6
    assert [lesson.id for lesson in second.lessons] == [lesson.id for lesson in first.lessons]
    assert second.lessons[0].anchors == first.lessons[0].anchors
    assert (second.files[0].unchanged, second.files[0].stored, second.llm_calls) == (6, 0, 0)


@pytest.mark.asyncio
async def test_an_edited_statement_is_another_statement_and_a_removed_one_goes(env):
    first = await _import({"CLAUDE.md": "- Use uv for everything.\n- Keep handlers thin.\n"})
    old_ids = {lesson.statement: lesson.id for lesson in first.lessons}

    second = await _import({"CLAUDE.md": "- Use uv for every command.\n"})

    assert [(lesson.statement, lesson.status) for lesson in second.lessons] == [
        ("Use uv for every command.", "stored")
    ]
    assert sorted(env.deleted, key=str) == sorted(old_ids.values(), key=str)
    assert sorted(removed.statement for removed in second.removed) == [
        "Keep handlers thin.",
        "Use uv for everything.",
    ]
    (report,) = second.files
    assert (report.found, report.stored, report.removed) == (1, 1, 2)
    assert second.totals.removed == 2
    assert list(env.rows) == [second.lessons[0].id]


@pytest.mark.asyncio
async def test_a_moved_statement_keeps_its_row_and_only_its_places_are_rewritten(env):
    first = await _import({"CLAUDE.md": "## A\n\n- Keep handlers thin.\n"})
    stamped_at = env.rows[first.lessons[0].id].system_metadata["content_hash"]

    second = await _import(
        {"CLAUDE.md": "## B\n\nA new line above it.\n\n- keep handlers  **thin**\n"}
    )

    moved = next(lesson for lesson in second.lessons if lesson.id == first.lessons[0].id)
    assert moved.statement == "keep handlers  **thin**"
    # Case, spacing and emphasis aside it is the same statement; its content changed, so
    # it is replaced under the same id.
    assert moved.id == first.lessons[0].id
    assert moved.status == "replaced"

    third = await _import(
        {"CLAUDE.md": "## C\n\n\n\nA new line above it.\n\n- keep handlers  **thin**\n"}
    )
    moved = next(lesson for lesson in third.lessons if lesson.id == first.lessons[0].id)
    assert moved.status == "relocated"
    assert moved.sources[0].model_dump() == {"file": "CLAUDE.md", "lines": (7, 7), "section": ["C"]}
    row = env.rows[moved.id]
    assert row.system_metadata["source_lines"] == [7, 7]
    assert row.system_metadata["content_hash"] != stamped_at
    # Rewritten through add with the same id and text; nothing deleted, no cognify, no model.
    assert env.added[-1] == [row.id for row in env.rows.values()]
    assert (len(env.deleted), env.cognified, len(env.llm_inputs)) == (1, 2, 2)
    assert (third.files[0].relocated, third.totals.relocated) == (2, 2)


@pytest.mark.asyncio
async def test_a_changed_context_block_replaces_the_lesson_under_its_id(env):
    first = await _import({"CLAUDE.md": "Run the tests with:\n\n```\npytest\n```\n"})
    second = await _import({"CLAUDE.md": "Run the tests with:\n\n```\nuv run pytest\n```\n"})

    assert second.lessons[0].id == first.lessons[0].id
    assert second.lessons[0].status == "replaced"
    assert env.deleted == [first.lessons[0].id]
    assert "uv run pytest" in env.rows[first.lessons[0].id].text
    assert (second.files[0].replaced, second.totals.removed, second.removed) == (1, 0, [])


@pytest.mark.asyncio
async def test_the_same_statement_in_two_files_is_one_lesson_listing_both(env):
    result = await _import(
        {
            "CLAUDE.md": "## Style\n\n- Keep handlers thin.\n- Use uv.\n",
            "AGENTS.md": "- keep handlers thin\n- Keep handlers thin!\n- Prefer small modules.\n",
        }
    )

    lessons = _by_statement(result)
    assert sorted(lessons) == ["Prefer small modules.", "Use uv.", "keep handlers thin"]
    shared = lessons["keep handlers thin"]
    assert [(source.file, source.lines) for source in shared.sources] == [
        ("AGENTS.md", (1, 1)),
        ("AGENTS.md", (2, 2)),
        ("CLAUDE.md", (3, 3)),
    ]
    assert len(env.rows) == 3
    by_path = {report.path: report for report in result.files}
    assert (by_path["CLAUDE.md"].stored, by_path["CLAUDE.md"].duplicates) == (1, 1)
    assert (by_path["AGENTS.md"].stored, by_path["AGENTS.md"].duplicates) == (2, 1)
    assert result.totals.duplicates == 2

    # Gone from one file, the lesson stays for the other; gone from both, it is removed.
    partly = await _import({"CLAUDE.md": "## Style\n\n- Use uv.\n"})
    assert partly.removed == [] and partly.files[0].removed == 1
    kept = next(lesson for lesson in partly.lessons if lesson.id == shared.id)
    assert kept.status == "relocated"
    assert [source.file for source in kept.sources] == ["AGENTS.md", "AGENTS.md"]
    assert (
        env.rows[shared.id].text
        == "Lesson-Type: convention\n# Project memory\n\nkeep handlers thin\n"
    )

    gone = await _import({"AGENTS.md": "- Prefer small modules.\n"})
    assert [removed.id for removed in gone.removed] == [shared.id]
    assert shared.id not in env.rows


@pytest.mark.asyncio
async def test_other_sources_scopes_and_files_are_never_touched(env):
    session_lesson = SimpleNamespace(
        id=uuid4(),
        node_set='["session_learnings", "repo:shop"]',
        external_metadata={},
        system_metadata={"lesson_type": "pitfall", "state_key": "pitfall:x", "session_id": "s1"},
    )
    planted = SimpleNamespace(
        id=uuid4(),
        node_set='["session_learnings", "repo:shop"]',
        # A user's own document: lesson keys in the user-writable field only.
        external_metadata={
            "lesson_type": "convention",
            "source": "memory_file",
            "statement_key": statement_key("Use uv."),
            "sources": [{"file": "CLAUDE.md", "lines": [1, 1], "section": []}],
        },
        system_metadata=None,
    )
    env.rows.update({session_lesson.id: session_lesson, planted.id: planted})
    await _import({"NOTES.md": "- Notes stay.\n"})
    await _import({"CLAUDE.md": "- Use uv.\n"}, project_node_sets=["repo:other"])
    before = set(env.rows)

    result = await _import({"CLAUDE.md": "- Use uv.\n"})
    assert result.lessons[0].status == "stored"  # the planted row is no lesson of this file
    result = await _import({"CLAUDE.md": "- Use pip.\n"})

    assert result.totals.removed == 1
    assert before <= set(env.rows) | set(env.deleted)
    assert env.deleted == [memory_lesson_id(DATASET.id, ("repo:shop",), statement_key("Use uv."))]
    assert {session_lesson.id, planted.id} <= set(env.rows)
    statements = sorted(
        row.system_metadata["statement"]
        for row in env.rows.values()
        if (row.system_metadata or {}).get("source") == "memory_file"
    )
    assert statements == ["Notes stay.", "Use pip.", "Use uv."]  # "Use uv." of repo:other


# -- Requests and permissions ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_request_is_validated_before_anything_runs(env):
    with pytest.raises(MemoryFilesImportError):
        await _import({})
    with pytest.raises(MemoryFilesImportError):
        await import_memory_files(
            dataset=DATASET.id,
            files=[{"path": "CLAUDE.md", "content": "a"}, {"path": "./CLAUDE.md", "content": "b"}],
            user=USER,
        )
    with pytest.raises(MemoryFilesImportError):
        await _import({"CLAUDE.md": "- Use uv.\n"}, code_dataset=None, repo="shop")
    with pytest.raises(MemoryFilesImportError):
        await _import({"CLAUDE.md": "- Use uv.\n"}, project_node_sets=[""])
    assert env.rows == {}


@pytest.mark.asyncio
async def test_writing_needs_write_on_the_dataset_and_read_on_the_code_dataset(env):
    env.permissions[DATASET.id] = {"read"}
    with pytest.raises(DatasetNotFoundError):
        await _import({"CLAUDE.md": "- Use uv.\n"})

    env.permissions[DATASET.id] = {"read", "write"}
    env.permissions[CODE_DATASET.id] = set()
    with pytest.raises(DatasetNotFoundError):
        await _import({"CLAUDE.md": "- Use uv.\n"})
    assert env.rows == {}


@pytest.mark.asyncio
async def test_removing_a_lesson_needs_delete_permission_and_fails_before_writing(env):
    env.permissions[DATASET.id] = {"read", "write"}
    await _import({"CLAUDE.md": "- Use uv.\n"})  # storing needs no delete permission
    added = list(env.added)

    with pytest.raises(PermissionDeniedError):
        await _import({"CLAUDE.md": "- Use pip.\n"})
    assert (env.added, env.deleted, len(env.rows)) == (added, [], 1)
