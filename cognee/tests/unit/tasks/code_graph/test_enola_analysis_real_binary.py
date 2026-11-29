"""The enola analyses against the real binary (a core dependency) and a real git repository.

The pinned fixture is copied, committed and indexed; a new import is then
added to the working tree. ``check`` must name that edge, and every other
analysis must answer in the shape its command documents, without writing
anything into the repository. enola's own state (its history under
``~/.enola``) goes to a temporary home.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from cognee.tasks.code_graph.analysis import (
    ANALYSES,
    CodeAnalysisError,
    build_analysis,
    run_cluster_analysis,
    run_repository_analysis,
)
from cognee.tasks.code_graph.enola import (
    EnolaCommandError,
    EnolaNotInstalledError,
    enola_version,
    find_enola_binary,
    render_cluster_config,
    run_enola_cluster,
    run_enola_command,
    run_enola_generate,
)

FIXTURE_DIR = Path(__file__).parents[3] / "test_data" / "code_repo_fixture"
NEW_IMPORT = "\nfrom inventory import store as _store\n"


def _enola_available() -> bool:
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


pytestmark = [
    pytest.mark.skipif(not _enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _committed_fixture(root: Path, name: str) -> Path:
    repo = root / name
    shutil.copytree(FIXTURE_DIR, repo)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _tree_state(repo: Path) -> dict[str, str]:
    """Every file of the repository outside .git, by content hash."""
    return {
        str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(repo.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(repo).parts
    }


@pytest.fixture
def enola_home(monkeypatch, tmp_path):
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home


async def _run(repo: Path, name: str, params: dict | None = None):
    return await run_repository_analysis(build_analysis(name, params), repo)


@pytest.mark.asyncio
async def test_check_names_the_edge_a_new_import_adds(enola_home, tmp_path):
    repo = _committed_fixture(tmp_path, "checked_repo")
    await run_enola_generate(repo)
    with open(repo / "inventory" / "pricing.py", "a") as pricing:
        pricing.write(NEW_IMPORT)
    before = _tree_state(repo)

    answer = await _run(repo, "check", {"base": "HEAD"})

    assert answer.exit_code == 0
    verdict = answer.output
    assert verdict["status"] == "clean"
    assert verdict["edges_added"] == 1 and verdict["facts_added"] == 1
    assert verdict["edge_kinds_added"] == {"imports": 1}
    assert verdict["diff"]["comparability"] == {"comparable": True}
    assert verdict["diff"]["edges_added"] == [
        {
            "source": "inventory/pricing -> inventory",
            "kind": "imports",
            "target": "inventory",
            "repo": "checked_repo",
        }
    ]
    assert [fact["name"] for fact in verdict["diff"]["facts_added"]] == [
        "inventory/pricing -> inventory"
    ]
    # Graded from the working tree, and nothing written into it.
    assert _tree_state(repo) == before

    # A policy is passed through: the verdict records it.
    answer = await _run(repo, "check", {"base": "HEAD", "fail_on": ["cycles"], "reviewers": True})
    assert answer.output["policy"]["fail_explainers"] == ["cycles"]
    assert "reviewers" in answer.output

    # A ref git does not know is "could not run", with enola's reason.
    with pytest.raises(EnolaCommandError) as exc_info:
        await _run(repo, "check", {"base": "no-such-ref"})
    assert "no such commit or ref" in exc_info.value.message


@pytest.mark.asyncio
async def test_every_repository_analysis_answers_without_writing_into_the_repository(
    enola_home, tmp_path
):
    repo = _committed_fixture(tmp_path, "analysed_repo")
    await run_enola_generate(repo)
    with open(repo / "inventory" / "pricing.py", "a") as pricing:
        pricing.write(NEW_IMPORT)
    diff = _git(repo, "diff")
    before = _tree_state(repo)
    ran = {"check", "coverage"}  # check has its own test; coverage needs a cluster

    async def run(name: str, params: dict | None = None):
        ran.add(name)
        answer = await _run(repo, name, params)
        assert answer.exit_code == 0, (name, answer)
        return answer.output

    located = await run("locate", {"names": ["compute_total"], "locations": ["main.py:7"]})
    (symbol,) = located["names"][0]["symbols"]
    assert symbol["name"] == "inventory/pricing.compute_total" and symbol["body_hash"]
    assert located["locations"][0]["symbols"][0]["name"] == "main.main"
    assert (await run("locate", {"diff": diff}))["diff"]["files"][0]["path"] == (
        "inventory/pricing.py"
    )
    stamp = {key: symbol[key] for key in ("id", "body_hash", "name")}
    assert (await run("locate", {"stamps": [stamp]}))["stamps"][0]["status"] == "current"

    touched = await run("touched", {"rev": "HEAD"})
    assert [commit["subject"] for commit in touched["commits"]] == ["init"]

    impact = await run("impact", {"target": "compute_total", "max_depth": 2})
    assert impact["target"] == "inventory/pricing.compute_total"
    assert "inventory/pricing.apply_discount" in {
        dependent["name"] for dependent in impact["by_depth"]["1"]
    }

    plan = await run("plan", {"paths": ["inventory/pricing.py"], "patch": diff})
    assert plan["targets"][0]["target"] == "inventory/pricing.py"
    assert plan["counterfactual"]["patch_files"]

    flows = await run("flows", {"top": 5})
    assert [flow["name"] for flow in flows["flows"]] == ["main.main"]
    assert (await run("flows", {"show": "main.main"}))["name"] == "main.main"

    endpoint = await run("endpoint", {"endpoint": "/v1/users"})
    assert endpoint["query"] == "/v1/users" and endpoint["routes"] is None

    lint = await run("constraints_lint")
    assert isinstance(lint, str) and "analysed_repo" in lint
    draft = await run(
        "constraints_lint", {"declaration": "constraints:\n  components: {}\n", "fail_empty": True}
    )
    assert "linting the draft alone" in draft

    mined = await run("constraints_mine", {"min_support": 1})
    assert mined[0]["type"] == "mining-report" and mined[0]["min_support"] == 1
    candidates = [record for record in mined if record["type"] == "candidate"]
    assert mined[0]["candidates"] == len(candidates) > 0

    explained = await run("constraints_explain", {"subject": "inventory/pricing.py"})
    assert "symbol inventory/pricing.compute_total" in explained["facts"]

    ledger = await run("constraints_ledger")
    assert ledger["summary"]["rules"] == 0

    (revision,) = await run("log")
    assert revision["repo"] == "analysed_repo" and revision["summary"]["fact_count"] > 0
    assert (await run("show"))["receipt"]["snapshot_id"] == revision["id"]
    assert (await run("diff", {"from_revision": "HEAD"}))["comparability"]["comparable"] is True
    blame = await run("blame", {"pattern": "compute_total", "first": True})
    assert blame["Pattern"] == "compute_total" and blame["Events"]

    summary = await run("summary")
    assert summary["about"] and summary["health"]["verdict"]

    # cognee pins no baseline, and enola says so rather than answering.
    ran.add("baseline_show")
    with pytest.raises(EnolaCommandError) as exc_info:
        await _run(repo, "baseline_show")
    assert "No baseline pinned" in exc_info.value.message

    assert ran == set(ANALYSES), f"analyses never run here: {set(ANALYSES) - ran}"
    assert _tree_state(repo) == before


@pytest.mark.asyncio
async def test_cluster_analyses_read_the_cluster_snapshot(enola_home, tmp_path):
    repos = [_committed_fixture(tmp_path, name) for name in ("svc_a", "svc_b")]
    cluster_dir = tmp_path / "cluster"
    await run_enola_cluster(repos, ".enola-dataset", cluster_dir)
    config = render_cluster_config(repos, ".enola-dataset", cluster_dir)
    before = [_tree_state(repo) for repo in repos] + [_tree_state(cluster_dir)]

    async def run(name: str, params: dict | None = None):
        answer = await run_cluster_analysis(build_analysis(name, params), config, "the cluster")
        assert answer.exit_code == 0, (name, answer)
        return answer.output

    coverage = await run("coverage")
    assert [service["service"] for service in coverage] == ["svc_a", "svc_b"]

    flows = await run("flows")
    assert {flow["repo"] for flow in flows["flows"]} == {"svc_a", "svc_b"}

    impact = await run("impact", {"target": "repo:svc_a compute_total"})
    assert impact["target"] == "repo:svc_a inventory/pricing.compute_total"

    located = await run("locate", {"names": ["compute_total"]})
    assert {symbol["repo"] for symbol in located["names"][0]["symbols"]} == {"svc_a", "svc_b"}

    assert (await run("endpoint", {"endpoint": "/v1"}))["routes"] is None
    assert "svc_a" in await run("constraints_lint")
    assert (await run("constraints_mine"))[0]["type"] == "mining-report"
    assert (await run("summary"))["about"]

    with pytest.raises(CodeAnalysisError) as exc_info:
        await run("check", {"base": "HEAD"})
    assert exc_info.value.error_code == "multi_repository_dataset"

    assert [_tree_state(repo) for repo in repos] + [_tree_state(cluster_dir)] == before


@pytest.mark.asyncio
async def test_enola_version_is_the_installed_release(enola_home):
    import importlib.metadata

    assert await enola_version() == importlib.metadata.version("enola-cli")


@pytest.mark.asyncio
async def test_enola_itself_refuses_an_explainer_name_it_does_not_know(enola_home, tmp_path):
    """cognee keeps no list of explainer names: enola refuses one and says which it accepts."""
    repo = _committed_fixture(tmp_path, "analysed_repo")

    with pytest.raises(EnolaCommandError) as exc_info:
        await _run(repo, "check", {"base": "HEAD", "fail_on": ["cycles", "no-such-explainer"]})

    assert exc_info.value.status_code == 422
    assert "exited with code 2" in exc_info.value.message
    assert "names what no explainer is called: no-such-explainer" in exc_info.value.message
    assert "cycles, layers" in exc_info.value.message


@pytest.mark.asyncio
async def test_show_never_answers_for_another_revision_than_the_one_asked(enola_home, tmp_path):
    """A revision named like a directory is refused; enola would answer for the latest one."""
    repo = _committed_fixture(tmp_path, "analysed_repo")
    await run_enola_generate(repo)
    (revision,) = (await _run(repo, "log")).output
    latest = (await _run(repo, "show")).output
    assert latest["receipt"]["snapshot_id"] == revision["id"]

    # What enola does with it: the argument is taken as the repository, the answer is the latest.
    arguments = ["show", "-json", "inventory", str(repo)]
    swallowed = await run_enola_command(arguments, repo, 120.0, "the fixture")
    assert json.loads(swallowed.stdout) == latest

    with pytest.raises(CodeAnalysisError) as exc_info:
        await _run(repo, "show", {"revision": "inventory"})
    assert exc_info.value.error_param == "revision"

    # A revision that is no path still reaches enola, which says it knows none of that name.
    with pytest.raises(EnolaCommandError) as exc_info:
        await _run(repo, "show", {"revision": "no-such-revision"})
    assert 'no revision matches "no-such-revision"' in exc_info.value.message
