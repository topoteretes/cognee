"""What ``constraints_mine`` and ``plan`` leave on the code graph, and how CODE reads it back.

The builders are checked on records of enola's shape, then against the pinned
binary: a small repository with one declared rule is indexed, mined and
planned, and the ``rule_proposals`` and ``rules_for_file`` operations must
return what enola itself answered.
"""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from cognee.modules.retrieval.code_retriever import (
    CodeRetriever,
    invalidate_code_graph_snapshot_cache,
)
from cognee.tasks.code_graph.analysis import build_analysis, run_repository_analysis
from cognee.tasks.code_graph.enola import (
    EnolaNotInstalledError,
    enola_version,
    find_enola_binary,
    run_enola_generate,
)
from cognee.tasks.code_graph.extract_code_graph import fact_node_id
from cognee.tasks.code_graph.rules import build_rule_plan, build_rule_proposals


def _enola_available() -> bool:
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


needs_enola = pytest.mark.skipif(
    not _enola_available() or shutil.which("git") is None,
    reason="the enola binary or git is not installed",
)

MINED = [
    {"type": "mining-report", "candidates": 1, "min_support": 10},
    {"type": "candidate", "rank": 1, "identity": "a", "yaml": "rules: []\n"},
    {"type": "suppressed", "family": "naming", "tautological": 3},
    "not a record",
]
PLAN = {
    "repo": "shop",
    "snapshot": {"generated_at": "2026-11-29T18:27:50Z"},
    "constraints_declared": True,
    "targets": [
        {"target": "app/util.py", "kind": "path", "measured": True, "no_rule_governs": True},
        {"target": "app/util.clean", "kind": "symbol", "measured": True},
    ],
}


def test_rule_proposals_keep_enolas_records_by_type():
    proposals = build_rule_proposals("shop", MINED, "0.5.4", "sha256:loaded")

    assert proposals.id == fact_node_id("shop", "rule_proposals", "shop")
    assert (proposals.repo, proposals.enola_version) == ("shop", "0.5.4")
    assert proposals.graph_snapshot_id == "sha256:loaded"
    assert proposals.report == MINED[0]
    assert proposals.candidates == [MINED[1]] and proposals.suppressed == [MINED[2]]
    # One node per repository: the next mining run replaces this one.
    assert build_rule_proposals("shop", [], "0.5.4", "sha256:next").id == proposals.id


def test_a_rule_plan_keeps_the_path_targets_by_path():
    plan = build_rule_plan("shop", PLAN, "0.5.4", "sha256:loaded")

    assert plan.id == fact_node_id("shop", "rule_plan", "shop")
    assert plan.id != build_rule_proposals("shop", [], "0.5.4", "sha256:loaded").id
    assert plan.constraints_declared is True and plan.snapshot == PLAN["snapshot"]
    assert plan.files == {"app/util.py": {"measured": True, "no_rule_governs": True}}


def test_stored_rule_answers_are_no_enola_facts_so_a_reload_does_not_sweep_them():
    from cognee.tasks.code_graph.extract_code_graph import _code_graph_node_types

    assert not {"CodeRuleProposals", "CodeRulePlan"} & _code_graph_node_types()


FILES = {
    "app/__init__.py": "",
    "app/util.py": (
        "def clean(value):\n    return value.strip()\n\n\n"
        "def lower(value):\n    return clean(value).lower()\n\n\n"
        "def upper(value):\n    return clean(value).upper()\n"
    ),
    "app/service.py": (
        "from app.util import clean, lower\n\n\n"
        "def load(value):\n    return lower(clean(value))\n\n\n"
        "def save(value):\n    return load(value)\n"
    ),
    "main.py": "from app.service import save\n\n\ndef main():\n    print(save('x'))\n",
    "enola/constraints/layers.yaml": (
        "components:\n"
        '  - name: util\n    match: ["app/util.py"]\n'
        '  - name: service\n    match: ["app/service.py"]\n'
        "rules:\n"
        "  - id: util-stays-leaf\n"
        "    forbid: util\n    to: service\n    via: calls\n"
        '    because: "helpers must not know the service layer"\n'
    ),
}


async def _code(records, **config) -> dict:
    nodes = [(str(record.id), record.model_dump(mode="json")) for record in records]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, []))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(config=config).get_retrieved_objects("")
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return result


@pytest.fixture
def repo(monkeypatch, tmp_path) -> Path:
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    repo = tmp_path / "shop"
    for relative, text in FILES.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


@pytest.mark.asyncio
@needs_enola
async def test_rules_for_file_returns_what_enola_plan_answered(repo):
    await run_enola_generate(repo)
    paths = ["app/util.py", "main.py", "app/new_module.py"]
    planned = await run_repository_analysis(
        build_analysis("plan", {"paths": paths, "no_radius": True}), repo
    )
    targets = {target["target"]: target for target in planned.output["targets"]}
    record = build_rule_plan(repo.name, planned.output, await enola_version(), "sha256:loaded")
    assert sorted(record.files) == sorted(paths)

    governed = await _code([record], operation="rules_for_file", file=str(repo / "app/util.py"))
    (plan,) = governed["plans"]
    assert plan["planned"] is True and plan["path"] == "app/util.py"
    assert plan["constraints_declared"] is True and plan["enola_version"] == "0.5.4"
    assert plan["components"] == targets["app/util.py"]["components"]
    assert plan["rules"] == [
        {
            "rule": "util-stays-leaf",
            "statement": "util must not reach service via calls",
            "because": "helpers must not know the service layer",
            "mode": "ratchet",
            "source": "enola/constraints/layers.yaml",
            "components": ["util"],
        }
    ]
    assert plan["no_rule_governs"] is False and plan["measured"] is True
    assert plan["blast_radius"] == targets["app/util.py"]["blast_radius"]

    # A file no rule governs, and one enola has not seen yet (about to be created).
    free = (await _code([record], operation="rules_for_file", file="main.py"))["plans"][0]
    assert (free["planned"], free["rules"], free["no_rule_governs"]) == (True, [], True)
    new = (await _code([record], operation="rules_for_file", file="app/new_module.py"))["plans"]
    assert (new[0]["planned"], new[0]["measured"], new[0]["no_rule_governs"]) == (
        True,
        False,
        True,
    )
    # A file the plan was not asked about: unknown, not ungoverned.
    unknown = (await _code([record], operation="rules_for_file", file="app/service.py"))["plans"]
    assert unknown[0]["planned"] is False and unknown[0]["planned_files"] == 3


@pytest.mark.asyncio
@needs_enola
async def test_rule_proposals_returns_what_enola_mined(repo):
    await run_enola_generate(repo)
    mined = await run_repository_analysis(
        build_analysis("constraints_mine", {"min_support": 3}), repo
    )
    candidates = [record for record in mined.output if record["type"] == "candidate"]
    assert candidates, "the fixture gives enola 0.5.4 something to propose"
    record = build_rule_proposals(repo.name, mined.output, await enola_version(), "sha256:loaded")

    (proposals,) = (await _code([record], operation="rule_proposals"))["proposals"]

    assert proposals["report"] == mined.output[0]
    assert proposals["report"]["min_support"] == 3
    assert proposals["total"] == len(candidates) == len(proposals["candidates"])
    assert [
        {key: value for key, value in candidate.items() if key in mined_candidate}
        for candidate, mined_candidate in zip(proposals["candidates"], candidates)
    ] == candidates
    for candidate in proposals["candidates"]:
        assert candidate["yaml"].startswith("components:") and "rules:" in candidate["yaml"]
        assert candidate["rule_file"] == f"enola/constraints/{candidate['rule_name']}.yaml"
        assert f'id: "{candidate["rule_name"]}"' in candidate["yaml"]
    assert len({candidate["id"] for candidate in proposals["candidates"]}) == len(candidates)
    assert proposals["suppressed"] == [
        record for record in mined.output if record["type"] == "suppressed"
    ]

    # The text a client writes is a declaration enola accepts.
    lint = await run_repository_analysis(
        build_analysis(
            "constraints_lint",
            {"declaration": proposals["candidates"][0]["yaml"], "fail_empty": True},
        ),
        repo,
    )
    assert lint.exit_code == 0, lint.output
