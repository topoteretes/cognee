"""Unit tests for the coding unit-of-work extraction (DISTILLATION_MODE=coding, SDK-1335).

Fake session manager and fake LLM throughout: the tests cover the rendered trace lines,
the repeated-error grouping and its pitfall keys, the section layout and limits of the
extraction input, and the once-per-unit guarantee (watermark plus lock).
"""

import asyncio
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cognee.exceptions import CogneeTransientError
from cognee.infrastructure.session import coding_unit_extraction as cue
from cognee.infrastructure.session.agent_context_extraction import (
    TRACE_EXTRACTION_STATE_ID,
    TRACE_EXTRACTION_STATE_KIND,
)
from cognee.infrastructure.session.coding_turns import Turn
from cognee.infrastructure.session.coding_unit_extraction import (
    FAILURE_CANDIDATE_CONFIDENCE,
    MAX_INPUT_CHARS,
    MAX_TRACE_INPUT_CHARS,
    PITFALL_KEY_MAX_CHARS,
    UnitOfWork,
    build_extraction_inputs,
    build_failure_candidates,
    extract_coding_unit_context,
    group_repeated_errors,
    pitfall_key,
    relative_path,
    render_trace_input,
    render_trace_line,
    shell_program,
)
from cognee.infrastructure.session.session_context_models import (
    CodingAgentContextExtraction,
    SessionContextEntry,
)

REPO = "/Users/dev/projects/acme"
_COUNTER = iter(range(1, 100_000))


def _trace(tool, status="success", params=None, error="", output=None, feedback="", time=""):
    return SimpleNamespace(
        trace_id=f"t{next(_COUNTER)}",
        origin_function=tool,
        status=status,
        method_params=params or {},
        method_return_value=output,
        error_message=error,
        session_feedback=feedback,
        time=time,
    )


def _qa(question="q", answer="a", context="", qa_id="", time="", prompt_time=""):
    return SimpleNamespace(
        qa_id=qa_id or f"qa{next(_COUNTER)}",
        question=question,
        answer=answer,
        context=context,
        time=time,
        prompt_time=prompt_time,
    )


def _edit_failure(path=f"{REPO}/src/app.py"):
    return _trace(
        "Edit",
        status="error",
        params={"file_path": path, "old_string": "foo", "new_string": "foo"},
        error="No changes to make: old_string and new_string are exactly the same",
    )


def _lesson_entry(content, created_at, section="success_patterns"):
    return {
        "id": f"e-{content}",
        "kind": "context",
        "context_profile": "agent",
        "section": section,
        "content": content,
        "normalized_content": content.lower(),
        "confidence": 0.9,
        "created_at": created_at,
    }


class FakeSessionManager:
    """In-memory trace store, Q&A store and context-entry CRUD."""

    def __init__(self, traces=(), qa=None, store=None, rows=None):
        self.traces = list(traces)
        self.rows = list(rows) if rows is not None else ([qa] if qa is not None else [])
        self.store = list(store or [])

    async def get_agent_trace_count(self, *, user_id, session_id):
        return len(self.traces)

    async def get_agent_trace_session(
        self, *, user_id, session_id, last_n=None, start=None, end=None
    ):
        if start is not None:
            return list(self.traces[start:end])
        return list(self.traces[-last_n:]) if last_n else list(self.traces)

    async def get_session(self, *, user_id, session_id, last_n=None, formatted=False):
        return list(self.rows)

    async def get_session_context_entries(self, *, user_id, session_id, raise_on_error=False):
        return list(self.store)

    async def create_session_context_entry(self, *, user_id, session_id, entry_dump):
        self.store.append(dict(entry_dump))
        return True

    async def update_session_context_entry(self, *, user_id, session_id, entry_id, merge):
        for row in self.store:
            if row.get("id") == entry_id:
                row.update(merge)
                return True
        return False

    def watermark(self):
        for row in self.store:
            if row.get("id") == TRACE_EXTRACTION_STATE_ID:
                return row.get("processed_trace_count")
        return None

    def lessons(self):
        return [row for row in self.store if row.get("kind") == "context"]


def _llm(monkeypatch, lessons=(), *, delay=0.0):
    """Fake structured-output call; records every input it was given."""
    calls = []

    async def fake(*, text_input, system_prompt, response_model):
        calls.append(text_input)
        if delay:
            await asyncio.sleep(delay)
        assert response_model is CodingAgentContextExtraction
        return CodingAgentContextExtraction(
            lessons=[item if "lesson" in item else {"turn": 1, "lesson": item} for item in lessons]
        )

    monkeypatch.setattr(cue.LLMGateway, "acreate_structured_output", fake)
    monkeypatch.setattr(cue, "llm_available", lambda: True)
    monkeypatch.setattr(cue, "read_query_prompt", lambda name: "coding prompt")
    return calls


# -- Rendering ----------------------------------------------------------------


class TestRenderTraceInput:
    def test_paths_are_repo_relative_and_edit_snippets_are_short(self):
        entry = _trace(
            "Edit",
            params={"file_path": f"{REPO}/src/app.py", "old_string": "a" * 90, "new_string": "b"},
        )
        rendered = render_trace_input(entry, REPO)
        assert rendered.startswith("src/app.py ")
        assert REPO not in rendered
        assert "a" * 61 not in rendered

    def test_home_directory_is_stripped_without_a_repo_root(self):
        assert relative_path("/home/alice/proj/x.py", "") == "proj/x.py"
        assert relative_path("relative/x.py", REPO) == "relative/x.py"

    def test_command_is_clipped_and_input_capped(self):
        entry = _trace("Bash", params={"command": "pytest " + "x" * 500})
        rendered = render_trace_input(entry, REPO)
        assert len(rendered) <= MAX_TRACE_INPUT_CHARS
        assert rendered.startswith("pytest xxx")

    def test_secrets_are_redacted_from_inputs_and_outputs(self):
        entry = _trace(
            "Bash",
            params={"command": "curl -H 'Authorization: Bearer abc.def.ghi' https://x"},
            output={"token": "eyJabc.eyJdef.sig"},
        )
        line = render_trace_line(entry, REPO)
        assert "abc.def.ghi" not in line
        assert "eyJabc" not in line
        assert line.startswith("- Bash curl")

    def test_a_secret_past_the_clip_is_still_redacted(self):
        # The command is clipped at 160 chars; a token the clip cut short would no longer
        # match the redaction rule, so redaction runs on the whole value first.
        token = "eyJ" + "a" * 60 + ".eyJ" + "b" * 60 + ".sig" + "c" * 60
        entry = _trace("Bash", params={"command": f"curl -H 'Authorization: Bearer {token}' x"})
        rendered = render_trace_input(entry, REPO)
        assert "eyJ" not in rendered and "aaaa" not in rendered
        jwt_only = _trace("Bash", params={"command": "echo " + "x" * 120 + " " + token})
        assert "eyJ" not in render_trace_input(jwt_only, REPO)

    def test_request_answer_and_turn_header_are_redacted(self):
        turn = _turn(
            [_trace("Read")],
            request="Call the API with Authorization: Bearer sk-live-abcdef123456",
            answer="Done; set api_key=sk-live-abcdef123456 in the config.",
        )
        header = cue.turn_header(1, turn)
        block = cue.final_message_block(1, turn)
        assert "sk-live" not in header and "sk-live" not in block
        assert "Agent's final answer: Done; set api_key=" in block

    def test_line_has_tool_input_status_and_error(self):
        line = render_trace_line(_edit_failure(), REPO)
        assert line.startswith(
            "- Edit src/app.py 'foo' -> 'foo' [error] | error: No changes to make"
        )

    def test_shell_program_skips_setup_words(self):
        assert shell_program("cd /x && pytest -q") == "pytest"
        assert shell_program("FOO=1 sudo make all") == "make"
        assert shell_program("echo hi") == ""

    def test_shell_program_is_the_first_word_by_its_basename(self):
        # No runner is unwrapped: the program is the first word.
        assert shell_program("uv run pytest tests/a.py") == "uv"
        assert shell_program("npm run lint") == "npm"
        assert shell_program(".venv/bin/python a.py") == "python"
        assert shell_program("/Users/bob/proj/.venv/bin/python a.py") == "python"
        # A chain operator inside quotes does not split the command.
        assert shell_program('git commit -m "fix; ruff && pytest"') == "git"


# -- Repeated errors ----------------------------------------------------------


class TestRepeatedErrors:
    def test_six_edit_failures_fixed_by_a_script_make_one_group_and_one_candidate(self):
        traces = [_edit_failure() for _ in range(6)]
        traces.append(
            _trace(
                "Bash",
                params={"command": f"python - <<'EOF'\nopen('{REPO}/src/app.py','w')...\nEOF"},
            )
        )
        groups = group_repeated_errors(traces)
        assert len(groups) == 1
        assert len(groups[0].failures) == 6
        assert groups[0].fixed and groups[0].fixes[0].origin_function == "Bash"
        assert pitfall_key(groups[0]) == "pitfall:Edit:no-changes-to-make:py"

        candidates = build_failure_candidates(groups, REPO)
        assert len(candidates) == 1
        source_id, candidate = candidates[0]
        assert source_id == traces[0].trace_id
        assert candidate.section == "failure_lessons"
        assert candidate.confidence == FAILURE_CANDIDATE_CONFIDENCE
        assert candidate.content.startswith("[state-key: pitfall:Edit:no-changes-to-make:py] ")
        assert "→ Bash python" in candidate.content
        # The observation it rests on, for the agent-profile evidence gate.
        assert candidate.evidence.startswith('Edit failed 6 times with "no changes to make')
        assert "fixed by: Bash python" in candidate.evidence
        assert len(candidate.evidence) <= 280
        # Deterministic: a second run over the same unit renders the same content.
        assert build_failure_candidates(groups, REPO)[0][1].content == candidate.content

    def test_bash_error_key_uses_the_program_as_qualifier(self):
        failing = {"command": "cat -x notes.txt"}
        traces = [
            _trace("Bash", status="error", params=failing, error="cat: illegal option -- x"),
            _trace("Bash", status="error", params=failing, error="cat: illegal option -- x"),
            _trace("Bash", params={"command": "cat notes.txt"}),
        ]
        (group,) = group_repeated_errors(traces)
        assert pitfall_key(group) == "pitfall:Bash:cat-illegal-option:cat"
        assert group.fixed

    def test_single_unfixed_failure_is_not_a_group(self):
        assert group_repeated_errors([_edit_failure()]) == []

    def test_single_failure_fixed_by_the_same_tool_is_a_group(self):
        path = f"{REPO}/src/app.py"
        traces = [_edit_failure(path), _trace("Edit", params={"file_path": path})]
        assert len(group_repeated_errors(traces)) == 1

    def test_a_read_of_the_file_is_not_a_fix(self):
        path = f"{REPO}/src/app.py"
        traces = [_edit_failure(path), _trace("Read", params={"file_path": path})]
        assert group_repeated_errors(traces) == []

    def test_a_shell_command_that_only_reads_the_file_is_not_a_fix(self):
        path = f"{REPO}/src/app.py"
        look = _trace("Bash", params={"command": "grep -n foo src/app.py | head -5"})
        show = _trace("Bash", params={"command": f"cat {path} && git status"})
        fix = _trace("Edit", params={"file_path": path})
        (group,) = group_repeated_errors([_edit_failure(path), look, show, fix])
        assert group.fixes == [fix]
        assert group_repeated_errors([_edit_failure(path), look, show]) == []

    def test_a_shell_command_that_rewrites_the_file_is_a_fix(self):
        path = f"{REPO}/src/app.py"
        for command in (
            "sed -i '' 's/a/b/' src/app.py",
            "cd src && printf x > ./app.py",
            f"python rewrite.py {path}",
        ):
            rewrite = _trace("Bash", params={"command": command})
            (group,) = group_repeated_errors([_edit_failure(path), rewrite])
            assert group.fixes == [rewrite], command

    def test_a_file_whose_name_contains_the_failed_files_name_is_not_a_fix(self):
        path = f"{REPO}/src/app.py"
        for command in ("sed -i '' 's/a/b/' tests/test_app.py", "printf x > other/app.py"):
            other = _trace("Bash", params={"command": command})
            assert group_repeated_errors([_edit_failure(path), other]) == [], command

    def test_a_long_problem_and_error_leave_room_for_the_fix(self):
        path = f"{REPO}/src/services/billing/invoice_renderer.py"
        failing = {"file_path": path, "old_string": "a" * 300, "new_string": "b" * 300}
        fix = "sed -i '' 's/render_total/render_sum/' src/services/billing/invoice_renderer.py"
        long_error = "String not found: " + "x" * 400
        traces = [
            _trace("Edit", status="error", params=failing, error=long_error),
            _trace("Bash", params={"command": fix}),
        ]
        ((_, candidate),) = build_failure_candidates(group_repeated_errors(traces), REPO)
        assert len(candidate.content) <= cue.MAX_CONTEXT_CONTENT_CHARS
        assert candidate.content.startswith("[state-key: pitfall:Edit:string-not-found:py] Edit ")
        # Each of the three long parts keeps its start; none takes the room of another.
        assert ' failed with "string not found: x' in candidate.content
        assert "\" → Bash sed -i '' 's/render_total/render_sum/' src/services/" in candidate.content

    def test_fit_parts_shares_the_room_and_keeps_short_parts_whole(self):
        assert cue.fit_parts(["ab", "c" * 50, "d" * 50], 42) == [
            "ab",
            "c" * 19 + "…",
            "d" * 19 + "…",
        ]
        assert cue.fit_parts(["ab", "cd"], 10) == ["ab", "cd"]
        assert cue.fit_parts(["abc", "def"], 0) == ["", ""]

    def test_unfixed_repeated_group_produces_no_candidate(self):
        groups = group_repeated_errors([_edit_failure(), _edit_failure()])
        assert len(groups) == 1 and not groups[0].fixed
        assert build_failure_candidates(groups, REPO) == []

    def test_the_same_program_on_another_target_is_not_a_fix(self):
        failed = {"command": "python broken.py"}
        failures = [
            _trace("Bash", status="error", params=failed, error="NameError: x") for _ in range(2)
        ]
        unrelated = _trace("Bash", params={"command": "python --version"})
        (group,) = group_repeated_errors([*failures, unrelated])
        assert not group.fixed

        rerun = _trace("Bash", params={"command": "cd src && python broken.py -v"})
        (group,) = group_repeated_errors([*failures, rerun])
        assert group.fixes == [rerun]

    def test_a_bare_program_rerun_matches_a_bare_failure(self):
        failed = {"command": "pytest -q"}
        traces = [
            _trace("Bash", status="error", params=failed, error="FAILED tests/test_a.py"),
            _trace("Bash", params={"command": "pytest -q -x"}),
        ]
        (group,) = group_repeated_errors(traces)
        assert group.fixed

    def test_fail_edit_pass_names_the_edit_not_the_rerun(self):
        command = {"command": "pytest tests/test_a.py -x"}
        failure = _trace("Bash", status="error", params=command, error="FAILED tests/test_a.py")
        edit = _trace("Edit", params={"file_path": f"{REPO}/src/a.py", "old_string": "1"})
        traces = [failure, edit, _trace("Bash", params=command)]
        (group,) = group_repeated_errors(traces)
        assert group.fixes == [edit]
        ((_, candidate),) = build_failure_candidates([group], REPO)
        assert '" → Edit src/a.py' in candidate.content
        assert "→ Bash pytest" not in candidate.content

    def test_the_identical_rerun_with_nothing_changed_is_no_fix(self):
        command = {"command": "pytest tests/test_a.py -x"}
        failure = _trace("Bash", status="error", params=command, error="FAILED tests/test_a.py")
        assert group_repeated_errors([failure, _trace("Bash", params=command)]) == []

    def test_another_program_behind_the_same_runner_is_no_fix(self):
        failure = _trace(
            "Bash", status="error", params={"command": "uv run pytest a"}, error="FAILED a"
        )
        other = _trace("Bash", params={"command": "uv run ruff check ."})
        assert group_repeated_errors([failure, other]) == []

        # The same command behind the runner, flags aside, is the rerun.
        edit = _trace("Edit", params={"file_path": f"{REPO}/src/a.py"})
        rerun = _trace("Bash", params={"command": "uv run --frozen pytest a -x"})
        (group,) = group_repeated_errors([failure, edit, rerun])
        assert group.fixes == [edit]

    def test_a_venv_path_and_the_bare_program_are_one_program(self):
        failure = _trace(
            "Bash",
            status="error",
            params={"command": ".venv/bin/python a.py"},
            error="NameError: name 'x' is not defined",
        )
        edit = _trace("Edit", params={"file_path": f"{REPO}/a.py"})
        (group,) = group_repeated_errors(
            [failure, edit, _trace("Bash", params={"command": "python a.py"})]
        )
        assert group.fixes == [edit]

    def test_tracebacks_that_end_differently_have_their_own_keys(self):
        # No error format is parsed: the first line of every traceback is the same, so
        # the last line is what tells a KeyError from an ImportError.
        def traceback(last_line):
            return (
                "Traceback (most recent call last):\n"
                '  File "a.py", line 3, in <module>\n    main()\n' + last_line
            )

        command = {"command": "python a.py"}
        traces = [
            _trace("Bash", status="error", params=command, error=traceback("KeyError: 'id'")),
            _trace("Bash", status="error", params=command, error=traceback("KeyError: 'id'")),
            _trace("Bash", status="error", params=command, error=traceback("ImportError: no x")),
            _trace("Bash", status="error", params=command, error=traceback("ImportError: no x")),
        ]
        groups = group_repeated_errors(traces)
        assert [len(group.failures) for group in groups] == [2, 2]
        assert [group.detail_line for group in groups] == ["keyerror: 'id'", "importerror: no x"]
        keys = [pitfall_key(group) for group in groups]
        assert len(set(keys)) == 2
        for key in keys:
            assert re.fullmatch(
                r"pitfall:Bash:traceback-most-recent-call-last-[0-9a-f]{8}:python", key
            )
        # The same error gives the same key in another session.
        again = group_repeated_errors(traces[:2])
        assert pitfall_key(again[0]) == keys[0]

    def test_unrelated_failures_of_one_runner_each_keep_their_fix(self):
        # Both open with "Exit code 1" under `uv`: as one group, the second failure hid
        # the fix of the first and neither became a pitfall.
        auth = _trace("Edit", params={"file_path": f"{REPO}/src/auth.py"})
        migration = _trace("Write", params={"file_path": f"{REPO}/alembic/001_users.py"})
        traces = [
            _trace(
                "Bash",
                status="error",
                params={"command": "uv run pytest tests/test_auth.py"},
                error="Exit code 1\nFAILED tests/test_auth.py::test_login - AssertionError",
            ),
            auth,
            _trace("Bash", params={"command": "uv run pytest tests/test_auth.py"}),
            _trace(
                "Bash",
                status="error",
                params={"command": "uv run alembic upgrade head"},
                error="Exit code 1\nsqlalchemy.exc.OperationalError: no such table: users",
            ),
            migration,
            _trace("Bash", params={"command": "uv run alembic upgrade head"}),
        ]
        groups = group_repeated_errors(traces)
        assert [group.fixes for group in groups] == [[auth], [migration]]
        keys = [pitfall_key(group) for group in groups]
        assert len(set(keys)) == 2
        assert all(key.startswith("pitfall:Bash:exit-code-") for key in keys)
        contents = [candidate.content for _, candidate in build_failure_candidates(groups, REPO)]
        assert "no such table: users" in contents[1]
        assert "src/auth.py" in contents[0] and "alembic/001_users.py" in contents[1]

    def test_a_one_line_error_keeps_its_plain_key(self):
        assert cue.last_error_line("No changes to make: same string") == ""
        assert cue.last_error_line("Exit code 1\n\n  exit CODE   1 \n") == ""
        failure = _trace(
            "Edit",
            status="error",
            params={"file_path": f"{REPO}/src/app.py"},
            error="No changes to make: old_string and new_string are the same",
        )
        (group,) = group_repeated_errors([failure, failure])
        assert pitfall_key(group) == "pitfall:Edit:no-changes-to-make:py"

    def test_a_hashed_key_stays_within_its_bounds(self):
        error = "word " * 40 + ": head\nlast line"
        failure = _trace(
            "T" * 80, status="error", params={"command": "p" * 80 + " run"}, error=error
        )
        (group,) = group_repeated_errors([failure, failure])
        key = pitfall_key(group)
        assert len(key) <= cue.PITFALL_KEY_MAX_CHARS
        _tool, slug, qualifier = key.split(":")[1:]
        assert len(slug) <= cue.PITFALL_SLUG_MAX_CHARS
        assert re.search(r"-[0-9a-f]{8}$", slug) and qualifier

    def test_the_error_line_is_the_first_line(self):
        error = "Exit code 1\ncat: illegal option -- x"
        assert cue.normalized_error_line(error) == "exit code 1"

    def test_a_venv_python_and_bare_python_give_one_key(self):
        error = "ModuleNotFoundError: No module named 'x'"
        fixed = _trace("Edit", params={"file_path": f"{REPO}/req.txt"})
        keys = set()
        for command in ("/Users/bob/proj/.venv/bin/python a.py", "python a.py"):
            failure = _trace("Bash", status="error", params={"command": command}, error=error)
            (group,) = group_repeated_errors(
                [failure, fixed, _trace("Bash", params={"command": command})]
            )
            keys.add(pitfall_key(group))
        assert keys == {"pitfall:Bash:modulenotfounderror-no-module-named:python"}
        assert all("/" not in key for key in keys)

    def test_an_over_long_error_still_stores_problem_error_and_fix(self):
        error = "E" + "x" * 500 + "_" + "y" * 500 + ": failed"
        failure = _trace(
            "Bash", status="error", params={"command": "mytool" + "z" * 300 + " run"}, error=error
        )
        edit = _trace("Edit", params={"file_path": f"{REPO}/src/a.py"})
        rerun = _trace("Bash", params={"command": "mytool" + "z" * 300 + " run"})
        (group,) = group_repeated_errors([failure, edit, rerun])
        assert len(pitfall_key(group)) <= PITFALL_KEY_MAX_CHARS
        ((_, candidate),) = build_failure_candidates([group], REPO)
        assert len(candidate.content) <= cue.MAX_CONTEXT_CONTENT_CHARS
        assert ' failed with "e' in candidate.content
        assert '" → Edit src/a.py' in candidate.content

    def test_candidates_cover_every_fixed_group_beyond_the_rendered_ten(self):
        traces = []
        for index in range(12):
            path = f"{REPO}/src/m{index}.py"
            traces.append(
                _trace("Edit", status="error", params={"file_path": path}, error=f"Error {index}")
            )
            traces.append(_trace("Edit", params={"file_path": path}))
        groups = group_repeated_errors(traces)
        assert len(groups) == 12
        assert cue.render_error_groups(groups, REPO).count("Edit failed 1x") == 10
        assert len(build_failure_candidates(groups, REPO)) == 12


# -- Extraction input -----------------------------------------------------------


def _turn(traces, request="Fix the bug", answer="Done.", qa_id="qa-1", context=None):
    return Turn(
        qa_id=qa_id,
        request=request,
        final_answer=answer,
        qa_context=context or {},
        start=None,
        end=None,
        traces=list(traces),
    )


def _unit(traces, request="Fix the bug", answer="Done.", repo_root=REPO):
    return UnitOfWork(turns=[_turn(traces, request, answer)], repo_root=repo_root)


class TestExtractionInput:
    def test_sections_appear_in_order(self):
        traces = [_edit_failure(), _trace("Edit", params={"file_path": f"{REPO}/src/app.py"})]
        existing = [
            SessionContextEntry(
                id="e1",
                section="tool_rules",
                context_profile="agent",
                content="Known rule.",
                confidence=0.9,
                created_at="2026-01-01T00:00:00+00:00",
            )
        ]
        (text,) = build_extraction_inputs(
            _unit(traces),
            existing,
            group_repeated_errors(traces),
            memory_lessons=["Edit on identical strings fails → use a script."],
        )
        positions = [
            text.index("EXISTING LESSONS"),
            text.index("LESSONS ALREADY IN MEMORY"),
            text.index("TRACES (part 1 of 1, phase change)"),
            text.index("REPEATED ERRORS AND WHAT WORKED"),
            text.index("FINAL MESSAGE"),
        ]
        assert positions == sorted(positions)
        assert "User request: Fix the bug" in text
        assert "Agent's final answer: Done." in text
        assert "What worked: Edit src/app.py" in text

    def test_request_and_answer_are_capped(self):
        unit = _unit([_trace("Read")], request="r" * 5_000, answer="a" * 20_000)
        (text,) = build_extraction_inputs(unit, [], [])
        assert "r" * 1_200 not in text
        assert "a" * 6_000 not in text
        assert len(text) < 10_000

    def test_long_units_are_split_with_every_section_in_each_part(self):
        traces = [
            _trace("Bash", params={"command": "x" * 150}, output="o" * 600) for _ in range(300)
        ]
        inputs = build_extraction_inputs(_unit(traces), [], [], max_chars=60_000)
        assert len(inputs) > 1
        for index, text in enumerate(inputs, start=1):
            assert len(text) <= 60_000
            assert "TRACES (part 1 of 1, phase verify)" in text  # one part, many chunks
            assert "FINAL MESSAGE" in text
        del index
        rendered_lines = sum(text.count("\n- Bash") for text in inputs)
        assert rendered_lines == 300

    def test_a_turn_costs_only_the_chunks_that_show_it(self):
        # 40 turns with long answers: FINAL MESSAGE for all of them is far over the input
        # limit, but each chunk carries only the turns of its traces, so the window is cut
        # by its text into a few inputs, not one per trace.
        turns = [
            _turn(
                [_trace("Read", params={"file_path": f"{REPO}/f{index}.py"})],
                request=f"task {index}",
                answer="z" * 6_000,  # not hex: a long hex run is redacted as a secret
                qa_id=f"qa-{index}",
            )
            for index in range(40)
        ]
        inputs = build_extraction_inputs(UnitOfWork(turns=turns, repo_root=REPO), [], [])
        assert 1 < len(inputs) <= 5
        for text in inputs:
            assert len(text) <= MAX_INPUT_CHARS
            shown = text.count("\n-- turn ")
            assert shown > 1 and text.count("\nUser request: task ") == shown
        assert sum(text.count("\n- Read") for text in inputs) == 40

    @pytest.mark.asyncio
    async def test_existing_lessons_show_the_40_most_recent(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        rows = [
            _lesson_entry(f"lesson {index:02d}", (start + timedelta(minutes=index)).isoformat())
            for index in range(41)
        ]
        manager = FakeSessionManager(store=list(reversed(rows)))  # storage order is not time order
        shown = await cue.recent_agent_lessons(manager, "u", "s")
        assert len(shown) == 40
        assert shown[0].content == "lesson 01"
        assert shown[-1].content == "lesson 40"


# -- Once per unit ------------------------------------------------------------


def _unit_manager(trace_count=3):
    traces = [_trace("Read", params={"file_path": f"{REPO}/a{i}.py"}) for i in range(trace_count)]
    qa = _qa("Add tests", "Added them.", f'{{"cwd": "{REPO}", "date": "2026-11-03"}}')
    return FakeSessionManager(traces=traces, qa=qa)


def _candidate(content, evidence="Seen in the Read traces of this turn."):
    return {
        "section": "success_patterns",
        "content": content,
        "confidence": 0.9,
        "evidence": evidence,
    }


@pytest.mark.asyncio
async def test_extracts_the_unit_once_and_seals_the_watermark(monkeypatch):
    manager = _unit_manager()
    calls = _llm(monkeypatch, [_candidate("Tests live in tests/.")])

    touched = await extract_coding_unit_context(
        session_manager=manager, user_id="u", session_id="s"
    )

    assert len(touched) == 1
    assert len(calls) == 1
    assert "TRACES (part 1 of 1, phase explore)" in calls[0]
    assert "LESSONS ALREADY IN MEMORY" not in calls[0]  # no dataset given
    assert "a0.py" in calls[0] and REPO not in calls[0]
    assert "User request: Add tests" in calls[0]
    assert manager.watermark() == 3
    assert [row["content"] for row in manager.lessons()] == ["Tests live in tests/."]


@pytest.mark.asyncio
async def test_second_sequential_trigger_makes_no_llm_call(monkeypatch):
    manager = _unit_manager()
    calls = _llm(monkeypatch, [_candidate("Tests live in tests/.")])

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    again = await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert again == []
    assert len(calls) == 1
    assert len(manager.lessons()) == 1


@pytest.mark.asyncio
async def test_concurrent_triggers_extract_once(monkeypatch):
    manager = _unit_manager()
    calls = _llm(monkeypatch, [_candidate("Tests live in tests/.")], delay=0.01)

    results = await asyncio.gather(
        extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s"),
        extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s"),
    )

    assert sorted(len(result) for result in results) == [0, 1]
    assert len(calls) == 1
    assert len(manager.lessons()) == 1


@pytest.mark.asyncio
async def test_a_lesson_without_evidence_or_reason_is_not_stored(monkeypatch):
    """Coding lessons pass the same evidence gate as the default extraction's."""
    manager = _unit_manager()
    _llm(
        monkeypatch,
        [
            _candidate("Tests live in tests/.", evidence=""),
            _candidate("Routes live in api/."),
        ],
    )

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert [row["content"] for row in manager.lessons()] == ["Routes live in api/."]
    assert manager.watermark() == 3


@pytest.mark.asyncio
async def test_new_traces_after_the_watermark_form_the_next_unit(monkeypatch):
    manager = _unit_manager(trace_count=2)
    calls = _llm(monkeypatch)
    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    manager.traces.append(_trace("Read", params={"file_path": f"{REPO}/later.py"}))

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert len(calls) == 2
    assert "later.py" in calls[1] and "a0.py" not in calls[1]
    assert manager.watermark() == 3


@pytest.mark.asyncio
async def test_failure_candidates_are_stored_once_across_runs(monkeypatch):
    path = f"{REPO}/src/app.py"
    traces = [_edit_failure(path) for _ in range(6)]
    traces.append(_trace("Bash", params={"command": f"python rewrite.py {path}"}))
    manager = FakeSessionManager(traces=traces, qa=_qa())
    _llm(monkeypatch)

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    manager.traces.append(_trace("Read", params={"file_path": path}))
    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    pitfalls = [row for row in manager.lessons() if row["section"] == "failure_lessons"]
    assert len(pitfalls) == 1
    assert pitfalls[0]["content"].startswith("[state-key: pitfall:Edit:no-changes-to-make:py]")
    assert pitfalls[0]["source_trace_ids"] == [traces[0].trace_id]
    assert pitfalls[0]["source_qa_ids"] == [manager.rows[0].qa_id]


@pytest.mark.asyncio
async def test_llm_error_leaves_the_watermark_untouched(monkeypatch):
    manager = _unit_manager()
    _llm(monkeypatch)

    async def boom(*, text_input, system_prompt, response_model):
        raise RuntimeError("llm down")

    monkeypatch.setattr(cue.LLMGateway, "acreate_structured_output", boom)
    with pytest.raises(RuntimeError):
        await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    assert manager.watermark() is None


class RejectingOnceSessionManager(FakeSessionManager):
    """Answers the first lesson write with False, as SessionManager does on a cache failure."""

    rejected = False

    async def create_session_context_entry(self, *, user_id, session_id, entry_dump):
        if entry_dump.get("kind") == "context" and not self.rejected:
            self.rejected = True
            return False
        return await super().create_session_context_entry(
            user_id=user_id, session_id=session_id, entry_dump=entry_dump
        )


@pytest.mark.asyncio
async def test_a_lesson_the_cache_does_not_store_leaves_the_watermark_untouched(monkeypatch):
    unit = _unit_manager()
    manager = RejectingOnceSessionManager(traces=unit.traces, rows=unit.rows)
    calls = _llm(monkeypatch, [_candidate("Tests live in tests/.")])

    with pytest.raises(CogneeTransientError):
        await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    assert manager.watermark() is None
    assert manager.lessons() == []

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    assert manager.watermark() == 3
    assert [row["content"] for row in manager.lessons()] == ["Tests live in tests/."]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_no_usable_llm_extracts_nothing(monkeypatch):
    manager = _unit_manager()
    calls = _llm(monkeypatch)
    monkeypatch.setattr(cue, "llm_available", lambda: False)

    assert (
        await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
        == []
    )
    assert calls == [] and manager.watermark() is None


@pytest.mark.asyncio
async def test_a_backlog_is_walked_in_windows_of_400_oldest_first(monkeypatch):
    manager = _unit_manager(trace_count=450)
    calls = _llm(monkeypatch)

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert manager.watermark() == 450
    # One explore block per window, each short enough for one input: two calls.
    assert len(calls) == 2
    assert "a0.py" in calls[0] and "a399.py" in calls[0] and "a400.py" not in calls[0]
    assert "a400.py" in calls[1] and "a449.py" in calls[1] and "a399.py" not in calls[1]


@pytest.mark.asyncio
async def test_a_failure_in_a_later_window_keeps_the_earlier_window_sealed(monkeypatch):
    manager = _unit_manager(trace_count=450)
    calls = []

    async def fake(*, text_input, system_prompt, response_model):
        calls.append(text_input)
        if "a400.py" in text_input:
            raise RuntimeError("llm down")
        return CodingAgentContextExtraction(lessons=[])

    monkeypatch.setattr(cue.LLMGateway, "acreate_structured_output", fake)
    monkeypatch.setattr(cue, "llm_available", lambda: True)
    monkeypatch.setattr(cue, "read_query_prompt", lambda name: "coding prompt")

    with pytest.raises(RuntimeError):
        await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    assert manager.watermark() == 400

    retried = _llm(monkeypatch)
    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
    assert manager.watermark() == 450
    assert len(retried) == 1 and "a400.py" in retried[0] and "a399.py" not in retried[0]


def test_state_row_names_match_the_shared_trace_watermark():
    assert TRACE_EXTRACTION_STATE_KIND == "agent_context_extraction_state"
    assert cue.TRACE_EXTRACTION_WATERMARK.state_id == TRACE_EXTRACTION_STATE_ID


# -- Phase parts and memory lessons in the extraction -----------------------------


@pytest.mark.asyncio
async def test_phase_parts_become_separate_inputs_in_order(monkeypatch):
    traces = [_trace("Read", params={"file_path": f"{REPO}/a.py"}) for _ in range(6)]
    traces += [_trace("Edit", params={"file_path": f"{REPO}/a.py"}) for _ in range(6)]
    traces += [_trace("Bash", params={"command": "pytest -q"}) for _ in range(6)]
    manager = FakeSessionManager(traces=traces, qa=_qa())
    calls = _llm(monkeypatch)

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    headers = [line for text in calls for line in text.splitlines() if line.startswith("TRACES")]
    assert headers == [
        "TRACES (part 1 of 3, phase explore):",
        "TRACES (part 2 of 3, phase change):",
        "TRACES (part 3 of 3, phase verify):",
    ]
    assert calls[1].count("\n- Edit") == 6 and "- Read" not in calls[1].split("TRACES")[1]


@pytest.mark.asyncio
async def test_memory_lessons_are_searched_per_part_and_rendered_second(monkeypatch):
    dataset = SimpleNamespace(id="d", owner_id="o")
    queries, projects = [], []

    async def fake_search(dataset_arg, session_id, query, project):
        queries.append(query)
        projects.append(project)
        return ["Stored lesson about a.py."]

    monkeypatch.setattr(cue, "_search_memory_lessons", fake_search)
    traces = [_trace("Read", params={"file_path": f"{REPO}/a.py"}) for _ in range(3)]
    manager = FakeSessionManager(
        traces=traces,
        qa=_qa(context=f'{{"cwd": "{REPO}"}}'),
    )

    # The session's pinned node set: the project whose lessons the search may show.
    async def pinned(session_manager, user_id, session_id):
        return ("proj:acme",)

    monkeypatch.setattr(cue, "get_session_node_set", pinned)
    calls = _llm(monkeypatch)

    await extract_coding_unit_context(
        session_manager=manager, user_id="u", session_id="s", dataset=dataset
    )

    assert queries == ["a.py"] and projects == [("proj:acme",)]
    text = calls[0]
    assert text.index("LESSONS ALREADY IN MEMORY") < text.index("TRACES (part")
    assert "- Stored lesson about a.py." in text


@pytest.mark.asyncio
async def test_memory_search_timeout_or_failure_leaves_the_section_out(monkeypatch):
    dataset = SimpleNamespace(id="d", owner_id="o")

    async def slow(dataset_arg, session_id, query, project):
        await asyncio.sleep(1)
        return ["late"]

    monkeypatch.setattr(cue, "_search_memory_lessons", slow)
    monkeypatch.setattr(cue, "MEMORY_SEARCH_TIMEOUT_SECONDS", 0.01)
    traces = [_trace("Read", params={"file_path": f"{REPO}/a.py"})]
    manager = FakeSessionManager(traces=traces, qa=_qa())
    calls = _llm(monkeypatch)

    await extract_coding_unit_context(
        session_manager=manager, user_id="u", session_id="s", dataset=dataset
    )
    assert "LESSONS ALREADY IN MEMORY" not in calls[0]
    assert manager.watermark() == 1  # the extraction itself still ran

    async def broken(dataset_arg, session_id, query, project):
        raise RuntimeError("vector store down")

    monkeypatch.setattr(cue, "_search_memory_lessons", broken)
    manager.traces.append(_trace("Read", params={"file_path": f"{REPO}/b.py"}))
    await extract_coding_unit_context(
        session_manager=manager, user_id="u", session_id="s", dataset=dataset
    )
    assert "LESSONS ALREADY IN MEMORY" not in calls[1]


def test_memory_search_query_names_paths_errors_commands_and_patterns():
    traces = [
        _trace("Read", params={"file_path": f"{REPO}/src/a.py"}),
        _trace(
            "Bash", status="error", params={"command": "pytest -q"}, error="E   assert 1 == 2\nmore"
        ),
        _trace("Grep", params={"pattern": "def parse"}),
        _trace("Read", params={"file_path": f"{REPO}/src/a.py"}),  # duplicate
    ]
    query = cue.memory_search_query(traces, REPO)
    assert query.splitlines() == ["src/a.py", "e assert 1 == 2", "pytest -q", "def parse"]


def test_memory_lessons_session_first_deduplicated_and_capped():
    session = ["Lesson A", "Lesson B"]
    dataset = ["lesson a", "Lesson C"] + [f"Lesson {index}" for index in range(10)]
    chosen = cue.select_memory_lessons(session, dataset)
    assert chosen[:3] == ["Lesson A", "Lesson B", "Lesson C"]
    assert len(chosen) == cue.MEMORY_LESSONS_SHOWN

    long = ["x" * 1_000, "y" * 600, "z" * 400]
    assert cue.select_memory_lessons(long, []) == ["x" * 1_000, "z" * 400]  # 1,500 chars in all


# -- Several turns in one pass ------------------------------------------------------


def _two_turn_manager():
    """Two turns; the first one's last trace (a background subagent) lands after the
    second turn's first trace and after the first answer."""
    first = [
        _trace("Read", params={"file_path": f"{REPO}/a.py"}, time="2026-11-05T10:01:00+00:00"),
    ]
    late = _trace("Grep", params={"pattern": "late"}, time="2026-11-05T10:05:30+00:00")
    second = [
        _trace("Read", params={"file_path": f"{REPO}/b.py"}, time="2026-11-05T10:07:00+00:00"),
    ]
    waiting = _trace("Read", params={"file_path": f"{REPO}/c.py"}, time="2026-11-05T10:20:00+00:00")
    rows = [
        _qa(
            "Add a route",
            "Route added.",
            '{"end_commit": "one"}',
            qa_id="q1",
            time="2026-11-05T10:05:00+00:00",
            prompt_time="2026-11-05T10:00:00+00:00",
        ),
        _qa(
            "Add tests",
            "Tests added.",
            '{"end_commit": "two"}',
            qa_id="q2",
            time="2026-11-05T10:09:00+00:00",
            prompt_time="2026-11-05T10:06:00+00:00",
        ),
    ]
    return FakeSessionManager(traces=[*first, *second, late, waiting], rows=rows)


@pytest.mark.asyncio
async def test_one_pass_covers_several_turns_labelled_and_linked(monkeypatch):
    manager = _two_turn_manager()
    calls = _llm(
        monkeypatch,
        [
            {"turn": 1, "lesson": _candidate("Routes live in api/.")},
            {"turn": 2, "lesson": _candidate("Tests live in tests/.")},
            {"turn": 9, "lesson": _candidate("Out of range goes to the newest turn.")},
        ],
    )

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert len(calls) == 1  # one explore part for both turns: one call
    text = calls[0]
    assert text.index("-- turn 1: Add a route --") < text.index("a.py")
    assert text.index("a.py") < text.index("late") < text.index("-- turn 2: Add tests --")
    assert text.index("-- turn 2: Add tests --") < text.index("b.py")
    assert "c.py" not in text  # no answer yet: waits
    final = text[text.index("FINAL MESSAGE") :]
    assert final.index("Turn 1:\nUser request: Add a route") < final.index(
        "Turn 2:\nUser request: Add tests"
    )
    assert "Agent's final answer: Route added." in final
    by_content = {row["content"]: row["source_qa_ids"] for row in manager.lessons()}
    assert by_content == {
        "Routes live in api/.": ["q1"],
        "Tests live in tests/.": ["q2"],
        "Out of range goes to the newest turn.": ["q2"],
    }
    assert manager.watermark() == 3  # the waiting trace stays pending


@pytest.mark.asyncio
async def test_a_turn_split_across_two_windows_carries_its_request_in_both(monkeypatch):
    rows = [
        _qa("Only turn", "Done.", qa_id="q1", time="2026-11-05T10:09:00+00:00"),
    ]
    traces = [
        _trace("Read", params={"file_path": f"{REPO}/a{i}.py"}, time="2026-11-05T10:01:00+00:00")
        for i in range(450)
    ]
    manager = FakeSessionManager(traces=traces, rows=rows)
    calls = _llm(monkeypatch)

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    assert len(calls) == 2
    assert all("-- turn 1: Only turn --" in text for text in calls)
    assert all("User request: Only turn" in text for text in calls)
    assert manager.watermark() == 450


@pytest.mark.asyncio
async def test_traces_without_an_answer_wait_and_nothing_is_sealed(monkeypatch):
    traces = [
        _trace("Read", params={"file_path": f"{REPO}/a.py"}, time="2026-11-05T10:01:00+00:00")
    ]
    manager = FakeSessionManager(traces=traces, rows=[])
    calls = _llm(monkeypatch)

    assert (
        await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")
        == []
    )
    assert calls == [] and manager.watermark() is None


# -- LLM failure candidates link the errored traces of their turn ---------------------


def _failure_candidate(content):
    return {
        "section": "failure_lessons",
        "content": content,
        "confidence": 0.9,
        "evidence": "The Edit trace of this turn failed with this error.",
    }


@pytest.mark.asyncio
async def test_an_llm_failure_candidate_links_the_errored_traces_of_its_turn(monkeypatch):
    """The distillation keeps a writer-typed pitfall only when a ``failure_lessons``
    member links an errored trace; an LLM candidate used to link nothing, so every such
    pitfall became a change."""
    failed = _edit_failure()
    traces = [_trace("Read", params={"file_path": f"{REPO}/src/app.py"}), failed]
    manager = FakeSessionManager(traces=traces, qa=_qa())
    _llm(
        monkeypatch,
        [
            _failure_candidate("Edit rejects identical old/new strings; change the replacement."),
            _candidate("The app entry point is src/app.py."),
        ],
    )

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    rows = {row["section"]: row for row in manager.lessons()}
    assert rows["failure_lessons"]["source_trace_ids"] == [failed.trace_id]
    assert rows["success_patterns"]["source_trace_ids"] == []
    assert rows["failure_lessons"]["source_qa_ids"] == [manager.rows[0].qa_id]


@pytest.mark.asyncio
async def test_a_failure_candidate_without_an_errored_trace_stays_unlinked(monkeypatch):
    traces = [_trace("Read", params={"file_path": f"{REPO}/src/app.py"})]
    manager = FakeSessionManager(traces=traces, qa=_qa())
    _llm(monkeypatch, [_failure_candidate("A failing test means the parser is wrong.")])

    await extract_coding_unit_context(session_manager=manager, user_id="u", session_id="s")

    (row,) = manager.lessons()
    assert row["section"] == "failure_lessons" and row["source_trace_ids"] == []


@pytest.mark.asyncio
async def test_traces_written_after_the_count_wait_for_the_next_backlog(monkeypatch):
    # Trace writes take no lock: one landing between the count and the read must not
    # push the oldest pending trace out of the backlog the watermark then seals.
    sm = FakeSessionManager(traces=[_trace(f"tool-{i}") for i in range(5)])
    sm.store.append({"id": TRACE_EXTRACTION_STATE_ID, "kind": "state", "processed_trace_count": 2})
    read_traces = sm.get_agent_trace_session

    async def append_then_read(**kwargs):
        sm.traces.append(_trace("late"))
        return await read_traces(**kwargs)

    sm.get_agent_trace_session = append_then_read
    monkeypatch.setattr(cue, "settled_traces", lambda traces, turns: list(traces))

    backlog = await cue.load_pending_backlog(sm, "u", "s")

    assert [trace.origin_function for trace in backlog.traces] == ["tool-2", "tool-3", "tool-4"]
