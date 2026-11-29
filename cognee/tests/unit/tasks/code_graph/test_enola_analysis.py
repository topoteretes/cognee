"""The enola analyses: what reaches the command line, and what never does."""

import importlib
import shutil
import subprocess
from pathlib import Path

import pytest

from cognee.tasks.code_graph.analysis import (
    ANALYSES,
    CLUSTER,
    REPOSITORY,
    CodeAnalysisError,
    build_analysis,
    changed_rule_files,
    require_full_history,
    run_cluster_analysis,
    run_repository_analysis,
)
from cognee.tasks.code_graph.enola import EnolaCommandError, EnolaCommandResult

analysis_module = importlib.import_module("cognee.tasks.code_graph.analysis")

STAMP = {"id": "0123456789abcdef0123456789abcdef", "body_hash": "1368c9acf2ac0281", "name": "a.b"}

# name, params, the arguments built for them (scratch files as <scratch>/name).
ARGUMENT_CASES = [
    ("check", {"base": "main"}, ["check", "-format=json", "-base=main"]),
    (
        "check",
        {
            "base": "origin/main",
            "fail_on": ["cycles", "layers"],
            "max_spillover": 0,
            "min_confidence": 0.8,
            "warn_only": True,
            "target": "internal/auth",
            "expected": ["pkg/a", "pkg/b"],
            "focus": "SessionStore",
            "reviewers": True,
            "author": "Ada Lovelace",
            "reviewer_window": 200,
        },
        [
            "check",
            "-format=json",
            "-base=origin/main",
            "-fail-on=cycles,layers",
            "-max-spillover=0",
            "-min-confidence=0.8",
            "-warn-only",
            "-target=internal/auth",
            "-expected=pkg/a,pkg/b",
            "-focus=SessionStore",
            "-reviewers",
            "-author=Ada Lovelace",
            "-reviewer-window=200",
        ],
    ),
    (
        "locate",
        {"locations": ["src/app.ts:120", "src/app.ts:3-9"], "names": ["nodeFor", "Graph.nodeFor"]},
        ["locate", "-json", "-names=nodeFor,Graph.nodeFor", "src/app.ts:120", "src/app.ts:3-9"],
    ),
    (
        "locate",
        {"diff": "--- a/x\n+++ b/x\n", "side": "old", "at": "abc123~1"},
        ["locate", "-json", "-diff=<scratch>/change.diff", "-side=old", "-at=abc123~1"],
    ),
    ("locate", {"stamps": [STAMP]}, ["locate", "-json", "-stamps=<scratch>/stamps.jsonl"]),
    ("touched", {}, ["touched", "-json"]),
    (
        "touched",
        {
            "rev": "main..HEAD",
            "since": "2024-06-01",
            "until": "2 weeks ago",
            "subject": "(?i)^fix\\b",
            "exclude": "revert",
            "first_parent": True,
            "grain": "declaration",
            "max_symbols": 15,
            "top": 0,
        },
        [
            "touched",
            "-json",
            "-rev=main..HEAD",
            "-since=2024-06-01",
            "-until=2 weeks ago",
            "-subject=(?i)^fix\\b",
            "-exclude=revert",
            "-first-parent",
            "-grain=declaration",
            "-max-symbols=15",
            "-top=0",
        ],
    ),
    (
        "impact",
        {"target": "kind:symbol Alpha", "include_forward": True, "max_depth": 2, "max_nodes": 50},
        [
            "impact",
            "-json",
            "-include-forward",
            "-max-depth=2",
            "-max-nodes=50",
            "kind:symbol Alpha",
        ],
    ),
    (
        "plan",
        {"paths": ["internal/auth", "a.yaml"], "symbols": ["pkg.Alpha"], "no_radius": True},
        ["plan", "-json", "-no-radius", "-paths=internal/auth,a.yaml", "-symbols=pkg.Alpha"],
    ),
    ("plan", {"patch": "diff --git a/x b/x\n"}, ["plan", "-json", "-patch=<scratch>/change.diff"]),
    (
        "coverage",
        {"repo": "billing", "unresolved": True},
        ["coverage", "-json", "-repo=billing", "-unresolved"],
    ),
    (
        "flows",
        {"show": "cmd/server.main", "through": "SessionStore", "top": 50},
        ["flows", "-json", "-show=cmd/server.main", "-through=SessionStore", "-top=50"],
    ),
    (
        "endpoint",
        {"endpoint": "GET /v1/users", "max_routes": 5},
        ["endpoint", "-json", "-max-routes=5", "GET /v1/users"],
    ),
    ("constraints_lint", {}, ["constraints", "lint"]),
    (
        "constraints_lint",
        {"declaration": "constraints: {}\n", "fail_empty": True},
        ["constraints", "lint", "-declaration=<scratch>/declaration.yaml", "-fail-empty"],
    ),
    (
        "constraints_mine",
        {
            "min_confidence": 0.98,
            "min_support": 3,
            "max_exceptions": 5,
            "include_tautologies": True,
        },
        [
            "constraints",
            "mine",
            "-jsonl=<scratch>/report.jsonl",
            "-min-confidence=0.98",
            "-min-support=3",
            "-max-exceptions=5",
            "-include-tautologies",
        ],
    ),
    (
        "constraints_explain",
        {"subject": "internal/auth/session.go", "no_radius": True},
        ["constraints", "explain", "-json", "-no-radius", "internal/auth/session.go"],
    ),
    ("constraints_ledger", {}, ["constraints", "ledger", "-json"]),
    ("baseline_show", {}, ["baseline", "show"]),
    (
        "log",
        {"n": 0, "since": "72h", "all": True, "stat": True},
        ["log", "-json", "-n=0", "-since=72h", "-all", "-stat"],
    ),
    ("show", {}, ["show", "-json"]),
    (
        "show",
        {"revision": "HEAD~3", "focus": "internal/auth"},
        ["show", "-json", "-focus=internal/auth", "HEAD~3"],
    ),
    ("diff", {"from_revision": "v1.2.0"}, ["diff", "-json", "v1.2.0.."]),
    (
        "diff",
        {"from_revision": "HEAD~10", "to_revision": "sha256:ab12", "focus": "pkg"},
        ["diff", "-json", "-focus=pkg", "HEAD~10..sha256:ab12"],
    ),
    (
        "blame",
        {"pattern": "internal/auth", "findings": True, "first": True, "all": True, "n": 0},
        ["blame", "-json", "-findings", "-first", "-all", "-n=0", "internal/auth"],
    ),
    ("summary", {}, ["--explain", "--summary", "--json"]),
]


@pytest.mark.parametrize(("name", "params", "expected"), ARGUMENT_CASES)
def test_analysis_builds_its_arguments(tmp_path, name, params, expected):
    arguments = build_analysis(name, params).arguments(tmp_path)

    assert [argument.replace(str(tmp_path), "<scratch>") for argument in arguments] == expected


def test_every_analysis_has_an_argument_case():
    assert {name for name, _params, _expected in ARGUMENT_CASES} == set(ANALYSES)


def test_registry_holds_the_supported_analyses():
    assert set(ANALYSES) == {
        "check",
        "locate",
        "touched",
        "impact",
        "plan",
        "coverage",
        "flows",
        "endpoint",
        "constraints_lint",
        "constraints_mine",
        "constraints_explain",
        "constraints_ledger",
        "baseline_show",
        "log",
        "show",
        "diff",
        "blame",
        "summary",
    }
    # Nothing that writes, installs or serves is an analysis.
    assert all(model.name == name for name, model in ANALYSES.items())


def test_scopes_follow_what_enola_runs_on_a_cluster():
    cluster_only = {name for name, model in ANALYSES.items() if model.scopes == {CLUSTER}}
    repository_only = {name for name, model in ANALYSES.items() if model.scopes == {REPOSITORY}}

    assert cluster_only == {"coverage"}
    assert repository_only == {
        "check",
        "touched",
        "plan",
        "constraints_explain",
        "constraints_ledger",
        "baseline_show",
        "log",
        "show",
        "diff",
        "blame",
    }


def test_text_inputs_are_written_to_the_scratch_directory(tmp_path):
    build_analysis("locate", {"diff": "the diff", "stamps": [STAMP]}).arguments(tmp_path)
    build_analysis("constraints_lint", {"declaration": "draft: 1\n"}).arguments(tmp_path)

    assert (tmp_path / "change.diff").read_text() == "the diff"
    assert (tmp_path / "declaration.yaml").read_text() == "draft: 1\n"
    assert (tmp_path / "stamps.jsonl").read_text() == (
        '{"id": "0123456789abcdef0123456789abcdef", "body_hash": "1368c9acf2ac0281", '
        '"name": "a.b"}\n'
    )


def test_camel_case_parameters_are_accepted():
    request = build_analysis("check", {"base": "main", "failOn": ["cycles"], "maxSpillover": 1})

    assert request.fail_on == ["cycles"] and request.max_spillover == 1


# name, params, the field the refusal names.
REFUSED = [
    # A value enola (or git behind it) would read as an option.
    ("check", {"base": "--output=/x"}, "base"),
    ("check", {"base": "-base"}, "base"),
    ("check", {"base": "main", "target": "--write"}, "target"),
    ("check", {"base": "main", "author": "-x"}, "author"),
    ("check", {"base": "main", "expected": ["ok", "--write"]}, "expected.1"),
    ("impact", {"target": "-list"}, "target"),
    ("endpoint", {"endpoint": "--json"}, "endpoint"),
    ("blame", {"pattern": "-store=/x"}, "pattern"),
    ("show", {"revision": "--focus=x"}, "revision"),
    ("touched", {"rev": "--output=/x"}, "rev"),
    ("touched", {"since": "--exec=x"}, "since"),
    ("locate", {"names": ["-facts=/etc"]}, "names.0"),
    ("locate", {"locations": ["-facts:1"]}, "locations.0"),
    ("flows", {"show": "-through"}, "show"),
    ("constraints_explain", {"subject": "--json"}, "subject"),
    # Not a revision.
    ("check", {"base": ""}, "base"),
    ("check", {"base": "main branch"}, "base"),
    ("check", {"base": "a..b"}, "base"),
    ("check", {"base": "main@{1}"}, "base"),
    ("check", {"base": "ref*"}, "base"),
    ("check", {"base": "/etc/passwd"}, "base"),
    ("check", {"base": "main\n--write"}, "base"),
    ("diff", {"from_revision": "a..b", "to_revision": "c"}, "from_revision"),
    ("touched", {"rev": ".."}, "rev"),
    ("touched", {"rev": "a..b..c"}, "rev"),
    # A path outside the repository.
    ("plan", {"paths": ["../other/main.py"]}, "paths.0"),
    ("plan", {"paths": ["src/../../etc/passwd"]}, "paths.0"),
    ("plan", {"paths": ["/etc/passwd"]}, "paths.0"),
    ("plan", {"paths": ["~/secrets"]}, "paths.0"),
    ("plan", {"paths": ["C:\\Windows\\system.ini"]}, "paths.0"),
    ("plan", {"paths": ["a.py,/etc/passwd"]}, "paths.0"),
    ("locate", {"locations": ["../other.py:3"]}, "locations.0"),
    ("locate", {"locations": ["/etc/passwd:1"]}, "locations.0"),
    ("locate", {"locations": ["src/app.py"]}, "locations.0"),
    # A list entry that would split into two.
    ("check", {"base": "main", "expected": ["a,b"]}, "expected.0"),
    ("plan", {"symbols": ["a,b"]}, "symbols.0"),
    # Values outside what the command takes.
    # Not the shape of an explainer name (which names exist is enola's to say).
    ("check", {"base": "main", "fail_on": ["Cycles"]}, "fail_on.0"),
    ("check", {"base": "main", "fail_on": ["cycles,layers"]}, "fail_on.0"),
    ("check", {"base": "main", "fail_on": ["-write"]}, "fail_on.0"),
    ("check", {"base": "main", "fail_on": ["dead code"]}, "fail_on.0"),
    ("check", {"base": "main", "fail_on": ["god-class\n"]}, "fail_on.0"),
    ("check", {"base": "main", "fail_on": [""]}, "fail_on.0"),
    ("check", {"base": "main", "min_confidence": 0}, "min_confidence"),
    ("check", {"base": "main", "max_spillover": -1}, "max_spillover"),
    ("impact", {"target": "x", "max_depth": 11}, "max_depth"),
    ("impact", {"target": "x", "max_nodes": 501}, "max_nodes"),
    ("flows", {"top": 0}, "top"),
    ("locate", {"names": ["a"], "side": "both"}, "side"),
    ("locate", {"stamps": [{"id": "../x", "body_hash": "a", "name": "b"}]}, "stamps.0.id"),
    # Nothing to do, and options the registry does not offer.
    ("locate", {}, "params"),
    ("plan", {}, "params"),
    ("diff", {}, "params"),
    ("check", {}, "base"),
    ("check", {"base": "main", "write": True}, "write"),
    ("check", {"base": "main", "baseline": "/tmp/x"}, "baseline"),
    ("check", {"base": "main", "format": "sarif"}, "format"),
    ("locate", {"names": ["a"], "facts": "/etc"}, "facts"),
    ("constraints_mine", {"scaffold_eslint": "/tmp/x"}, "scaffold_eslint"),
    ("constraints_mine", {"jsonl": "/tmp/x"}, "jsonl"),
    ("log", {"backfill": True}, "backfill"),
    ("blame", {"pattern": "x", "store": "/tmp/x"}, "store"),
    ("plan", {"paths": ["a.py"], "patch": "  "}, "patch"),
]


@pytest.mark.parametrize(("name", "params", "field"), REFUSED)
def test_invalid_parameters_are_refused(name, params, field):
    with pytest.raises(CodeAnalysisError) as exc_info:
        build_analysis(name, params)

    assert exc_info.value.error_code == "invalid_argument"
    assert exc_info.value.error_param == field
    assert exc_info.value.status_code == 422


@pytest.mark.parametrize(
    "name", ["generate", "--generate", "baseline_pin", "serve", "install", "", None, "CHECK"]
)
def test_unknown_analysis_is_refused(name):
    with pytest.raises(CodeAnalysisError) as exc_info:
        build_analysis(name, {})

    assert exc_info.value.error_code == "unknown_analysis"
    assert exc_info.value.error_param == "analysis"


def _capture_runs(monkeypatch, returncode=0, stdout="{}", on_run=None):
    """Replace the enola runner; record each call and what the scratch files held."""
    calls = []

    async def fake_run_enola_command(
        arguments, cwd, timeout, subject, answer_exit_codes=frozenset(), stdin_data=None
    ):
        scratch_files = {}
        for argument in arguments:
            _flag, _separator, value = argument.partition("=")
            if value and Path(value).is_file():
                scratch_files[Path(value).name] = Path(value).read_text()
        calls.append(
            {
                "arguments": arguments,
                "cwd": cwd,
                "timeout": timeout,
                "answer_exit_codes": answer_exit_codes,
                "stdin_data": stdin_data,
                "scratch_files": scratch_files,
            }
        )
        if on_run is not None:
            on_run(arguments)
        return EnolaCommandResult(returncode=returncode, stdout=stdout)

    monkeypatch.setattr(analysis_module, "run_enola_command", fake_run_enola_command)
    return calls


@pytest.mark.asyncio
async def test_repository_analysis_targets_the_repository_last_and_runs_inside_it(
    monkeypatch, tmp_path
):
    calls = _capture_runs(monkeypatch, stdout='{"target": "pkg.Alpha"}')

    answer = await run_repository_analysis(
        build_analysis("impact", {"target": "Alpha"}), tmp_path, timeout=30.0
    )

    assert answer.exit_code == 0 and answer.output == {"target": "pkg.Alpha"}
    (call,) = calls
    assert call["arguments"] == ["impact", "-json", "Alpha", str(tmp_path)]
    assert call["cwd"] == tmp_path
    assert call["timeout"] == 30.0
    assert call["stdin_data"] is None


@pytest.mark.asyncio
async def test_scratch_files_exist_while_enola_runs_and_are_removed_after(monkeypatch, tmp_path):
    calls = _capture_runs(monkeypatch)

    await run_repository_analysis(build_analysis("plan", {"patch": "the patch"}), tmp_path)

    (call,) = calls
    assert call["scratch_files"] == {"change.diff": "the patch"}
    patch_path = Path(call["arguments"][2].partition("=")[2])
    assert not patch_path.exists() and not patch_path.parent.exists()
    # Never inside the repository.
    assert tmp_path not in patch_path.parents


@pytest.mark.asyncio
async def test_scratch_files_are_removed_when_enola_fails(monkeypatch, tmp_path):
    seen = []

    def fail(arguments):
        seen.append(Path(arguments[2].partition("=")[2]))
        raise EnolaCommandError(message="enola exited with code 2")

    _capture_runs(monkeypatch, on_run=fail)

    with pytest.raises(EnolaCommandError):
        await run_repository_analysis(build_analysis("plan", {"patch": "p"}), tmp_path)

    assert seen and not seen[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "params", "codes"),
    [
        ("check", {"base": "main"}, {1, 3}),
        ("constraints_lint", {}, {1}),
        ("baseline_show", {}, {3}),
        ("impact", {"target": "x"}, set()),
    ],
)
async def test_only_graded_exit_codes_are_answers(monkeypatch, tmp_path, name, params, codes):
    calls = _capture_runs(monkeypatch, stdout="{}")
    monkeypatch.setattr(analysis_module, "require_full_history", _no_history_check)

    await run_repository_analysis(build_analysis(name, params), tmp_path)

    assert calls[0]["answer_exit_codes"] == codes


async def _no_history_check(repo_path):
    return None


@pytest.mark.asyncio
async def test_a_graded_exit_code_is_returned_with_its_verdict(monkeypatch, tmp_path):
    _capture_runs(monkeypatch, returncode=3, stdout='{"status": "incomparable"}')
    monkeypatch.setattr(analysis_module, "require_full_history", _no_history_check)

    answer = await run_repository_analysis(build_analysis("check", {"base": "main"}), tmp_path)

    assert answer.exit_code == 3 and answer.output == {"status": "incomparable"}


@pytest.mark.asyncio
async def test_text_analyses_return_the_text(monkeypatch, tmp_path):
    _capture_runs(monkeypatch, returncode=1, stdout="repo: 2 problems\n")

    answer = await run_repository_analysis(build_analysis("constraints_lint", {}), tmp_path)

    assert answer.exit_code == 1 and answer.output == "repo: 2 problems\n"


@pytest.mark.asyncio
async def test_constraints_mine_returns_the_jsonl_report_enola_wrote(monkeypatch, tmp_path):
    def write_report(arguments):
        Path(arguments[2].partition("=")[2]).write_text(
            '{"type": "mining-report", "candidates": 1}\n\n{"type": "candidate", "rank": 1}\n'
        )

    _capture_runs(monkeypatch, stdout="Mined 1 candidate\n", on_run=write_report)

    answer = await run_repository_analysis(build_analysis("constraints_mine", {}), tmp_path)

    assert answer.output == [
        {"type": "mining-report", "candidates": 1},
        {"type": "candidate", "rank": 1},
    ]


@pytest.mark.asyncio
async def test_unparseable_output_is_an_error_not_an_answer(monkeypatch, tmp_path):
    _capture_runs(monkeypatch, stdout="not json")

    with pytest.raises(EnolaCommandError) as exc_info:
        await run_repository_analysis(build_analysis("flows", {}), tmp_path)

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_cluster_analysis_pipes_the_config_and_runs_outside_the_repositories(
    monkeypatch, tmp_path
):
    calls = _capture_runs(monkeypatch, stdout="[]")

    answer = await run_cluster_analysis(
        build_analysis("coverage", {}), "repos: []\n", "the cluster", timeout=40.0
    )

    assert answer.output == []
    (call,) = calls
    assert call["arguments"] == ["coverage", "-json", "/dev/stdin"]
    assert call["stdin_data"] == b"repos: []\n"
    assert call["cwd"] != tmp_path and call["timeout"] == 40.0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["check", "touched", "plan", "constraints_ledger", "log"])
async def test_repository_analyses_are_refused_on_a_cluster(monkeypatch, name):
    calls = _capture_runs(monkeypatch)
    params = {"check": {"base": "main"}, "plan": {"paths": ["a.py"]}}.get(name, {})

    with pytest.raises(CodeAnalysisError) as exc_info:
        await run_cluster_analysis(build_analysis(name, params), "repos: []\n", "the cluster")

    assert exc_info.value.error_code == "multi_repository_dataset"
    assert "not supported for a multi-repository dataset" in exc_info.value.message
    assert calls == []


@pytest.mark.asyncio
async def test_coverage_is_refused_on_a_single_repository(monkeypatch, tmp_path):
    calls = _capture_runs(monkeypatch)

    with pytest.raises(CodeAnalysisError) as exc_info:
        await run_repository_analysis(build_analysis("coverage", {}), tmp_path)

    assert exc_info.value.error_code == "single_repository_dataset"
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "params", "path", "param"),
    [
        # A branch called docs beside a docs/ directory, a tag named like a file.
        ("show", {"revision": "docs"}, "docs/", "revision"),
        ("show", {"revision": "release/v1"}, "release/v1/", "revision"),
        ("show", {"revision": "VERSION"}, "VERSION", "revision"),
        ("show", {"revision": "."}, "", "revision"),
        ("diff", {"from_revision": "docs"}, "docs..", "from_revision"),
        ("diff", {"to_revision": "docs"}, "..docs", "to_revision"),
        ("diff", {"from_revision": "a", "to_revision": "b"}, "a..b/", "from_revision"),
    ],
)
async def test_a_revision_enola_would_read_as_a_path_is_refused(
    monkeypatch, tmp_path, name, params, path, param
):
    """enola takes a bare argument naming an existing path as the repository, not the revision."""
    if path.endswith("/"):
        (tmp_path / path).mkdir(parents=True)
    elif path:
        (tmp_path / path).write_text("x")
    calls = _capture_runs(monkeypatch)

    with pytest.raises(CodeAnalysisError) as exc_info:
        await run_repository_analysis(build_analysis(name, params), tmp_path)

    assert exc_info.value.error_code == "invalid_argument"
    assert exc_info.value.error_param == param
    assert "reads such an argument as the repository" in exc_info.value.message
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "params", "argument"),
    [
        ("show", {"revision": "docs"}, "docs"),
        ("show", {}, None),
        ("diff", {"from_revision": "docs", "to_revision": "main"}, "docs..main"),
        # Not a revision argument: a path here is a subject, and enola reads it as one.
        ("impact", {"target": "docs"}, "docs"),
        ("blame", {"pattern": "docs"}, "docs"),
        ("constraints_explain", {"subject": "docs"}, "docs"),
    ],
)
async def test_a_revision_that_names_no_path_reaches_enola(
    monkeypatch, tmp_path, name, params, argument
):
    # docs/ exists only for the analyses that pass no revision argument.
    if name not in ("show", "diff"):
        (tmp_path / "docs").mkdir()
    calls = _capture_runs(monkeypatch)

    await run_repository_analysis(build_analysis(name, params), tmp_path)

    (call,) = calls
    assert call["arguments"][-1] == str(tmp_path)
    if argument is not None:
        assert call["arguments"][-2] == argument


def test_fail_on_takes_any_name_of_the_shape_and_keeps_no_list_of_its_own():
    """A name a later enola adds needs no cognee change; enola refuses the ones it does not know."""
    request = build_analysis("check", {"base": "main", "fail_on": ["cycles", "a-new-explainer2"]})

    assert request.arguments(Path("/scratch"))[-1] == "-fail-on=cycles,a-new-explainer2"
    assert not hasattr(analysis_module, "FAIL_ON_EXPLAINERS")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _git_repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    (path / "main.py").write_text("def main():\n    return 1\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-q", "-m", "init")
    return path


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@needs_git
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "params"), [("check", {"base": "HEAD"}), ("touched", {"rev": "HEAD"})]
)
async def test_history_analyses_are_refused_on_a_shallow_clone(monkeypatch, tmp_path, name, params):
    origin = _git_repo(tmp_path / "origin")
    (origin / "main.py").write_text("def main():\n    return 2\n")
    _git(origin, "commit", "-q", "-am", "second")
    _git(tmp_path, "clone", "-q", "--depth", "1", origin.as_uri(), "shallow")
    calls = _capture_runs(monkeypatch)

    with pytest.raises(CodeAnalysisError) as exc_info:
        await run_repository_analysis(build_analysis(name, params), tmp_path / "shallow")

    assert exc_info.value.error_code == "shallow_clone"
    assert "shallow clone" in exc_info.value.message
    assert calls == []

    # The full repository is analysed.
    await run_repository_analysis(build_analysis(name, params), origin)
    assert len(calls) == 1


@needs_git
@pytest.mark.asyncio
async def test_a_directory_that_is_no_git_repository_cannot_be_checked(monkeypatch, tmp_path):
    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

    calls = _capture_runs(monkeypatch)
    # Outside any repository: tmp_path itself may sit under one on a developer machine.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))

    with pytest.raises(CodeRepositoryError):
        await require_full_history(tmp_path)
    assert calls == []


@needs_git
@pytest.mark.asyncio
async def test_changed_rule_files_lists_committed_uncommitted_and_untracked_ones(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    (repo / "mcp-arch.yaml").write_text("ignore: []\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "feature")

    assert await changed_rule_files(repo, "main") == []

    # Committed on the branch, edited in the working tree, and never added.
    (repo / "enola-intent.yaml").write_text("version: 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "intent")
    (repo / "mcp-arch.yaml").write_text("ignore: [vendor]\n")
    (repo / "enola" / "constraints").mkdir(parents=True)
    (repo / "enola" / "constraints" / "billing.yaml").write_text("rules: []\n")
    # Not rule files: other code, and a look-alike elsewhere in the tree.
    (repo / "main.py").write_text("def main():\n    return 3\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "enola-intent.yaml").write_text("version: 1\n")

    assert await changed_rule_files(repo, "main") == [
        "enola-intent.yaml",
        "enola/constraints/billing.yaml",
        "mcp-arch.yaml",
    ]
