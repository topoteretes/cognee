"""The change and rules diagrams, areas and blind spots over a graph the enola binary indexed.

A small layered shop (FastAPI routes, a service, helpers, tests, two declared
rules and a file of a language enola has no extractor for) is committed, then
changed: a helper is edited and a new helper calls up into the service, which
one of the rules forbids. The changed tree is indexed and checked against
HEAD with the real binary; ``test_plan`` and ``review`` then answer from the
graph mapped from that snapshot and the stored verdict.

The Mermaid text is held to the rules of ``mermaid_check``: no Mermaid parser
runs here, so that a renderer draws it is not verified.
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
from cognee.tasks.code_graph.enola import enola_version, parse_enola_snapshot, run_enola_generate
from cognee.tasks.code_graph.extract_code_graph import (
    map_facts_to_data_points,
    receipt_projection,
    resolve_code_graph_edges,
)
from cognee.tasks.code_graph.review import build_code_review
from cognee.tests.utils.enola_parity import enola_available, use_parity_enola
from cognee.tests.utils.mermaid_check import assert_mermaid_well_formed

pytestmark = [
    pytest.mark.skipif(not enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]

FILES = {
    "app/__init__.py": "",
    "app/util.py": (
        "def clean(value):\n    return value.strip()\n\n\n"
        "def lower(value):\n    return clean(value).lower()\n"
    ),
    "app/service.py": (
        "from app.util import clean, lower\n\n\n"
        "def load(value):\n    return lower(clean(value))\n\n\n"
        "def save(value):\n    return load(value)\n"
    ),
    "app/api.py": (
        "from fastapi import FastAPI\n\n"
        "from app.service import load, save\n\n"
        "app = FastAPI()\n\n\n"
        '@app.get("/items/{name}")\n'
        "def get_item(name: str):\n    return load(name)\n\n\n"
        '@app.post("/saved/{name}")\n'
        "def post_item(name: str):\n    return save(name)\n"
    ),
    "main.py": "from app.service import save\n\n\ndef main():\n    print(save('x'))\n",
    "tests/test_service.py": (
        'from app.service import load\n\n\ndef test_load():\n    assert load(" X ") == "x"\n'
    ),
    "native/fast.zig": "pub fn fast() void {}\n",
    "enola/constraints/layers.yaml": (
        "components:\n"
        '  - name: util\n    match: ["app/util.py"]\n'
        '  - name: service\n    match: ["app/service.py"]\n'
        '  - name: api\n    match: ["app/api.py"]\n'
        "rules:\n"
        "  - id: util-stays-leaf\n"
        "    forbid: util\n    to: service\n    via: calls\n"
        '    because: "helpers must not know the service layer"\n'
        "  - id: service-below-api\n"
        "    forbid: service\n    to: api\n    via: calls\n"
        '    because: "the service must not call its callers"\n'
    ),
}
EDITS = {
    "app/util.py": (
        "def clean(value):\n    return value.strip().strip('-')\n\n\n"
        "def lower(value):\n    return clean(value).lower()\n\n\n"
        "def reload(value):\n"
        "    from app.service import load\n\n"
        "    return load(value)\n"
    ),
    "native/fast.zig": "pub fn fast() void {}\npub fn faster() void {}\n",
}
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]


def _write(repo: Path, files: dict) -> None:
    for relative, text in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


async def _indexed_change(tmp_path: Path, monkeypatch) -> tuple[list, list, str]:
    """Nodes and edges of the changed tree's graph, with its stored verdict, and the diff."""
    use_parity_enola(monkeypatch, tmp_path)
    repo = tmp_path / "shop"
    repo.mkdir()
    _write(repo, FILES)
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    _write(repo, EDITS)
    diff = subprocess.run(
        [*GIT, "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout

    facts, receipt = parse_enola_snapshot(await run_enola_generate(repo))
    edges, _skipped, gaps = resolve_code_graph_edges(facts, repo)
    nodes = []
    for point in map_facts_to_data_points(facts, repo):
        properties = point.model_dump(mode="json", exclude={"part_of"})
        if properties["type"] == "CodeRepository":
            # What a completed load stamps on the repository node.
            properties.update(
                last_snapshot_id=receipt["snapshot_id"],
                last_receipt=receipt_projection(receipt),
                last_relation_gaps=gaps[repo.name],
            )
        nodes.append((str(point.id), properties))
    check = await run_repository_analysis(build_analysis("check", {"base": "HEAD"}), repo)
    review = await build_code_review(
        repo, "HEAD", check.output, check.exit_code, await enola_version(), receipt["snapshot_id"]
    )
    nodes.append((str(review.id), review.model_dump(mode="json")))
    return nodes, [(str(source), str(target), name, {}) for source, target, name, _ in edges], diff


async def _code(graph: tuple, **config) -> dict:
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=graph)
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(config=config).get_retrieved_objects("")
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return result


@pytest.mark.asyncio
async def test_change_and_rules_diagrams_of_an_enola_indexed_change(monkeypatch, tmp_path):
    nodes, edges, diff = await _indexed_change(tmp_path, monkeypatch)
    graph = (nodes, edges)

    plan = await _code(graph, operation="test_plan", diff=diff, diagram="mermaid")

    assert [symbol["name"] for symbol in plan["symbols"]] == ["app/util.clean", "app/util.reload"]
    source = plan["diagram"]["source"]
    counts = assert_mermaid_well_formed(source)
    assert (counts["nodes"], counts["edges"]) == (
        plan["diagram"]["nodes"],
        plan["diagram"]["edges"],
    )
    # clean is reached by the test file through load; nothing references reload.
    assert '(["app/util.clean (changed)"])' in source
    assert '(["app/util.reload (changed, no test)"])' in source
    assert '>"GET /items/{name}"]' in source and '>"POST /saved/{name}"]' in source
    assert '["tests/test_service.py"]' in source
    assert 'subgraph repo1["shop/app"]' in source and 'subgraph repo2["shop/tests"]' in source
    assert plan["diagram"]["drawn"] == {"changed": 2, "endpoints": 2, "tests": 1, "dependents": 2}
    # load and lower call clean; what is further away is counted, per package.
    assert plan["diagram"]["not_drawn"]["beyond_diagram_depth"] == sum(
        entry["count"] for entry in plan["diagram"]["collapsed"]
    )
    assert plan["diagram"]["not_drawn"]["beyond_diagram_depth"] > 0
    assert "Not drawn: " in source

    whole = await _code(
        graph, operation="test_plan", diff=diff, diagram="mermaid", diagram_depth=10
    )
    assert_mermaid_well_formed(whole["diagram"]["source"])
    assert whole["diagram"]["not_drawn"]["nodes"] == 0
    assert '-- "handled_by" -->' in whole["diagram"]["source"]

    # The same picture for the review, which also marks what the verdict's
    # new findings name: the helper that now calls up into the service.
    reviewed = await _code(graph, operation="review", diff=diff, diagram="mermaid")
    assert_mermaid_well_formed(reviewed["diagram"]["source"])
    assert "app/util.reload (changed, no test, " in reviewed["diagram"]["source"]
    assert "classDef finding " in reviewed["diagram"]["source"]

    rules = await _code(graph, operation="review", diagram="mermaid")
    source = rules["diagram"]["source"]
    assert_mermaid_well_formed(source)
    assert (rules["diagram"]["components"], rules["diagram"]["rules"]) == (3, 2)
    assert rules["diagram"]["violated"] == [
        {
            "repo": "shop",
            "rule": "util-stays-leaf",
            "relations": ["app/util.reload -> app/service.load via calls"],
        }
    ]
    assert (
        '== "util-stays-leaf: must not reach via calls VIOLATED: '
        'app/util.reload -#gt; app/service.load via calls" ==x' in source
    )
    assert '-- "service-below-api: must not reach via calls" --x' in source
    assert rules["diagram"]["violations_without_rule"] == []

    dot = await _code(graph, operation="review", diagram="dot", view="rules")
    assert dot["diagram"]["source"].startswith("digraph code_graph {")


@pytest.mark.asyncio
async def test_areas_and_blind_spots_of_an_enola_indexed_change(monkeypatch, tmp_path):
    nodes, edges, diff = await _indexed_change(tmp_path, monkeypatch)

    plan = await _code((nodes, edges), operation="test_plan", diff=diff)

    clean = plan["symbols"][0]
    # main at the root; load, lower, save, the two handlers, the two routes and
    # reload (it calls load) in app; the test file in tests.
    assert clean["dependents_by"]["area"] == {"shop": 1, "shop/app": 8, "shop/tests": 1}
    assert clean["dependents_by"]["kind"] == {"route": 2, "symbol": 7, "test_ref": 1}
    assert sum(clean["dependents_by"]["depth"].values()) == clean["dependents"] == 10
    # reload changed too, so it is no dependent of the change as a whole.
    assert plan["impact"]["dependents_by"]["area"] == {
        "shop": 1,
        "shop/app": 7,
        "shop/tests": 1,
    }

    assert plan["files_without_symbols"] == [{"file": "native/fast.zig", "reason": "not_in_graph"}]
    (repository,) = plan["blind_spots"]["repositories"]
    assert repository["repo"] == "shop"
    assert repository["files"]["not_parsed"] == (
        repository["files"]["seen"] - repository["files"]["parsed"]
    )
    assert repository["excluded_kinds"] == {".zig": 1}
    # The imports of fastapi name no fact of the graph: counted, not linked.
    assert repository["relations"]["unresolved"]["imports"] > 0
    assert plan["blind_spots"]["files"] == [
        {
            "file": "native/fast.zig",
            "repo": "shop",
            "cause": "no_extractor",
            "detail": "enola has no extractor for .zig files (1 in this repository)",
            "statement": "native/fast.zig has no symbols in the graph because enola did not "
            "parse it: enola has no extractor for .zig files (1 in this repository).",
        }
    ]
    where = (await _code((nodes, edges), operation="review", diff=diff))["where_to_look"]
    assert where["blind_spots"] == plan["blind_spots"]
