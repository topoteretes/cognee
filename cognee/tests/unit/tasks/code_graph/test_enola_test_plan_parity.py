"""SearchType.CODE's ``test_plan`` against the pinned enola binary's own answers.

A small repository (FastAPI routes, a class, tests, and one function name two
TypeScript files share) is indexed. For every symbol ``enola impact`` says how
many dependents it has, which test files are among them and at how many hops,
and which endpoints reach it, and ``enola flows --through`` which flows pass
through it; ``test_plan``, reading the graph mapped from the same snapshot,
must say the same, and group the dependents by repository, area, kind and
depth as the ``tally`` of ``enola impact`` does. Two functions share a name: enola gives each the dependents
of both, and cognee the same numbers, marked as resting on an ambiguous
reference. The one place where cognee differs on purpose (a constructor) is
asserted with the reason. A second test holds the symbols ``test_plan`` reads
off a diff to ``enola locate --diff``.

``ENOLA_PARITY_BINARY`` names the enola binary to hold this against (default:
the one the environment pins); CI also runs it with the newest release.
"""

import json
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
    parse_enola_snapshot,
    run_enola_command,
    run_enola_generate,
)
from cognee.tasks.code_graph.extract_code_graph import (
    build_code_graph_edges,
    map_facts_to_data_points,
)
from cognee.tests.utils.enola_parity import enola_available, use_parity_enola

pytestmark = [
    pytest.mark.skipif(not enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]

MAX_DEPTH = 6

FILES = {
    "app/__init__.py": "",
    "app/api.py": (
        "from fastapi import FastAPI\n\n"
        "from app.service import load_order, price_order\n\n"
        "app = FastAPI()\n\n\n"
        '@app.get("/orders/{order_id}")\n'
        "def get_order(order_id: int):\n    return load_order(order_id)\n\n\n"
        '@app.post("/orders/{order_id}/price")\n'
        "def post_price(order_id: int):\n    return price_order(order_id)\n"
    ),
    "app/service.py": (
        "from app.util import normalize, round_price\n\n\n"
        'def fetch(order_id):\n    return {"id": order_id, "total": 10.123}\n\n\n'
        "def load_order(order_id):\n    return normalize(fetch(order_id))\n\n\n"
        "def price_order(order_id):\n"
        "    order = load_order(order_id)\n"
        '    total = order["total"]\n'
        "    return round_price(total)\n\n\n"
        "def orphan(value):\n    return value * 2\n"
    ),
    "app/util.py": (
        "def normalize(order):\n"
        "    return {key.lower(): value for key, value in order.items()}\n\n\n"
        "def round_price(value):\n    return round(value, 2)\n"
    ),
    "app/cart.py": (
        "from app.util import round_price\n\n\n"
        "class Cart:\n"
        "    def __init__(self):\n        self.items = []\n\n"
        "    def add(self, price):\n        self.items.append(price)\n\n"
        "    def total(self):\n        return round_price(sum(self.items))\n\n\n"
        "def checkout(prices):\n"
        "    cart = Cart()\n"
        "    for price in prices:\n        cart.add(price)\n"
        "    return cart.total()\n"
    ),
    "other/util.py": (
        "def normalize(text):\n    return text.strip().lower()\n\n\n"
        'def slug(text):\n    return normalize(text).replace(" ", "-")\n'
    ),
    "main.py": (
        "from app.service import price_order\n\n\n"
        "def main():\n    print(price_order(1))\n\n\n"
        'if __name__ == "__main__":\n    main()\n'
    ),
    "tests/test_service.py": (
        "from app.service import load_order, price_order\n\n\n"
        'def test_load_order():\n    assert load_order(1)["id"] == 1\n\n\n'
        "def test_price_order():\n    assert price_order(1) == 10.12\n"
    ),
    "tests/test_util.py": (
        "from app.util import round_price\n\n\n"
        "def test_round_price():\n    assert round_price(1.234) == 1.23\n"
    ),
    "tests/test_cart.py": (
        "from app.cart import checkout\n\n\n"
        "def test_checkout():\n    assert checkout([1.111, 2.222]) == 3.33\n"
    ),
    # Two functions named web.format: enola names a TypeScript symbol by its directory.
    "web/a.ts": (
        "export function format(value: number): string {\n  return value.toFixed(2);\n}\n\n"
        'export function showPrice(value: number): string {\n  return "$" + format(value);\n}\n'
    ),
    "web/b.ts": (
        "export function format(text: string): string {\n  return text.trim();\n}\n\n"
        "export function showName(text: string): string {\n  return format(text);\n}\n"
    ),
    "web/a.test.ts": (
        'import { showPrice } from "./a";\n\n'
        'test("showPrice", () => {\n  expect(showPrice(1)).toBe("$1.00");\n});\n'
    ),
}

EDITS = {
    # A line replaced in normalize; a function added at the end.
    "app/util.py": (
        "def normalize(order):\n"
        "    return {key.strip().lower(): value for key, value in order.items()}\n\n\n"
        "def round_price(value):\n    return round(value, 2)\n\n\n"
        "def fresh(value):\n    return value\n"
    ),
    # A line removed inside price_order; orphan removed whole.
    "app/service.py": (
        "from app.util import normalize, round_price\n\n\n"
        'def fetch(order_id):\n    return {"id": order_id, "total": 10.123}\n\n\n'
        "def load_order(order_id):\n    return normalize(fetch(order_id))\n\n\n"
        "def price_order(order_id):\n"
        "    order = load_order(order_id)\n"
        '    return round_price(order["total"])\n'
    ),
    # The decorator of get_order, the line above its def.
    "app/api.py": FILES["app/api.py"].replace(
        'get("/orders/{order_id}")', 'get("/order/{order_id}")'
    ),
    "web/a.ts": FILES["web/a.ts"].replace("toFixed(2)", "toFixed(3)"),
    "tests/test_util.py": FILES["tests/test_util.py"] + "\n\ndef test_more():\n    assert True\n",
    "NOTES.md": "notes\n",
}

GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]


def _write(repo: Path, files: dict) -> None:
    for relative, text in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _committed_repository(tmp_path: Path, monkeypatch) -> Path:
    use_parity_enola(monkeypatch, tmp_path)
    repo = tmp_path / "shop"
    repo.mkdir()
    _write(repo, FILES)
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    return repo


async def _test_plan(facts: list[dict], repo: Path, **config) -> dict:
    """``test_plan`` over the graph ingestion maps from ``facts``: nodes and edges."""
    nodes = [
        (str(point.id), point.model_dump(mode="json", exclude={"part_of"}))
        for point in map_facts_to_data_points(facts, repo)
    ]
    edges, _skipped = build_code_graph_edges(facts, repo)
    edges = [(str(source), str(target), relation, {}) for source, target, relation, _ in edges]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(
            config={"operation": "test_plan", "max_depth": MAX_DEPTH, **config}
        ).get_retrieved_objects("")
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return result


async def _enola_impact(repo: Path, fact: dict) -> tuple:
    """(dependents, direct dependents, test files with hops, endpoints) by ``enola impact``."""
    # The target the plugin's test plan sent: scoped to the symbol's own file.
    analysis = build_analysis(
        "impact",
        {
            "target": f"kind:symbol file:{fact['file']} {fact['name']}",
            "max_depth": MAX_DEPTH,
            "max_nodes": 500,
        },
    )
    output = (await run_repository_analysis(analysis, repo)).output
    assert output["target"] == fact["name"]
    tests = sorted(
        (node["file"], node["depth"])
        for nodes in output["by_depth"].values()
        for node in nodes
        if node["kind"] == "test_ref"
    )
    endpoints = sorted(
        (endpoint["method"], endpoint["path"], endpoint["depth"])
        for endpoint in output.get("endpoints") or []
    )
    # Every endpoint of this fixture is reached through calls.
    assert {endpoint["precision"] for endpoint in output.get("endpoints") or []} <= {"call"}
    tally = output["tally"]
    return (
        output["total_dependents"],
        tally["by_depth"].get("1", 0),
        tests,
        endpoints,
        # The whole walk counted, as cognee's dependents_by groups it.
        {
            "repo": tally["by_repo"],
            "area": tally["by_area"],
            "kind": tally["by_kind"],
            "depth": tally["by_depth"],
        },
    )


def _graph_impact(symbol: dict) -> tuple:
    return (
        symbol["dependents"],
        symbol["direct_dependents"],
        sorted((test["file"], test["depth"]) for test in symbol["tests"]),
        sorted(
            (endpoint["method"], endpoint["path"], endpoint["depth"])
            for endpoint in symbol["endpoints"]
        ),
        symbol["dependents_by"],
    )


@pytest.mark.asyncio
async def test_test_plan_counts_tests_and_dependents_as_enola_impact_does(monkeypatch, tmp_path):
    repo = _committed_repository(tmp_path, monkeypatch)
    facts, _receipt = parse_enola_snapshot(await run_enola_generate(repo))
    symbols = [fact for fact in facts if fact["kind"] == "symbol" and fact.get("line")]

    plan = await _test_plan(
        facts,
        repo,
        locations=[
            {"file": fact["file"], "start": fact["line"], "end": fact["line"]} for fact in symbols
        ],
    )
    planned = {(symbol["name"], symbol["file"]): symbol for symbol in plan["symbols"]}
    assert set(planned) == {(fact["name"], fact["file"]) for fact in symbols}

    differences = {}
    # Every symbol's dependents by area, summed: enola's tally and cognee's grouping.
    areas: tuple[dict, dict] = ({}, {})
    for fact in symbols:
        key = (fact["name"], fact["file"])
        enola, graph = await _enola_impact(repo, fact), _graph_impact(planned[key])
        if enola != graph:
            differences[key] = (enola, graph)
        for total, answer in zip(areas, (enola, graph)):
            for area, count in answer[4]["area"].items():
                total[area] = total.get(area, 0) + count
        # The flows through each symbol are the ones `enola flows --through` names.
        through = await run_repository_analysis(
            build_analysis("flows", {"through": fact["name"], "top": 500}), repo
        )
        assert sorted(flow["name"] for flow in planned[key]["flows"]) == sorted(
            flow["name"] for flow in through.output["flows"] or []
        ), key

    # Seventeen of the twenty symbols agree on every number. The others:
    # Nineteen of the twenty symbols agree with enola on every number. The other
    # is a difference cognee keeps on purpose:
    assert differences == {
        # checkout() runs `Cart()`, which runs Cart.__init__, and test_checkout calls
        # checkout: a change to __init__ reaches both. enola records the call as
        # `instantiates Cart`, by the bare class name, and its walk from __init__
        # stops at Cart (1 dependent). cognee resolves the name to the class and
        # goes on to checkout and its test (3), which is who is affected.
        ("app/cart.Cart.__init__", "app/cart.py"): (
            (
                1,
                1,
                [],
                [],
                {
                    "repo": {"shop": 1},
                    "area": {"shop/app": 1},
                    "kind": {"symbol": 1},
                    "depth": {"1": 1},
                },
            ),
            (
                3,
                1,
                [("tests/test_cart.py", 3)],
                [],
                {
                    "repo": {"shop": 3},
                    "area": {"shop/app": 2, "shop/tests": 1},
                    "kind": {"symbol": 2, "test_ref": 1},
                    "depth": {"1": 1, "2": 1, "3": 1},
                },
            ),
        ),
    }
    assert len(symbols) == 20
    # The other nineteen have enola's own tally, group for group. One of them:
    assert planned[("app/util.round_price", "app/util.py")]["dependents_by"] == {
        "repo": {"shop": 11},
        "area": {"shop": 2, "shop/app": 6, "shop/tests": 3},
        "kind": {"file_ref": 1, "route": 1, "symbol": 6, "test_ref": 3},
        "depth": {"1": 4, "2": 4, "3": 3},
    }
    # Over all twenty: 67 dependents by enola, 69 by cognee, the two the
    # constructor's walk goes on to (checkout in app, its test in tests).
    assert areas == (
        {"shop": 11, "shop/app": 33, "shop/other": 1, "shop/tests": 11, "shop/web": 11},
        {"shop": 11, "shop/app": 34, "shop/other": 1, "shop/tests": 12, "shop/web": 11},
    )
    constructor = planned[("app/cart.Cart.__init__", "app/cart.py")]
    assert constructor["ambiguous_dependents"] == 0
    assert [(test["file"], test["ambiguous"]) for test in constructor["tests"]] == [
        ("tests/test_cart.py", False)
    ]

    # Two functions are named web.format. enola keys its graph by name, so each has
    # the dependents of both (5, of which 4 direct, and a test two hops away), and it
    # withholds target_id from the calls to them. cognee stores such a call for each
    # of the two, marked ambiguous: the same numbers, and every one of them said to
    # rest on a reference that may mean the other function.
    shared = [symbol for symbol in plan["symbols"] if symbol["name_shared_by"]]
    assert [
        (
            symbol["name"],
            symbol["file"],
            symbol["dependents"],
            symbol["direct_dependents"],
            symbol["ambiguous_dependents"],
            symbol["ambiguous_direct_dependents"],
            [(test["file"], test["depth"], test["ambiguous"]) for test in symbol["tests"]],
        )
        for symbol in shared
    ] == [
        ("web.format", "web/a.ts", 5, 4, 5, 4, [("web/a.test.ts", 2, True)]),
        ("web.format", "web/b.ts", 5, 4, 5, 4, [("web/a.test.ts", 2, True)]),
    ]
    assert [
        (note["what"], note["symbol"], note["file"], note["ambiguous_dependents"])
        for note in plan["not_determined"]
    ] == [
        ("references", "web.format", "web/a.ts", 5),
        ("references", "web.format", "web/b.ts", 5),
    ]
    # No other symbol's count rests on an ambiguous reference.
    assert {
        (symbol["name"], symbol["file"])
        for symbol in plan["symbols"]
        if symbol["ambiguous_dependents"]
    } == {("web.format", "web/a.ts"), ("web.format", "web/b.ts")}
    # A test that may reference a symbol is not "no test": neither is listed as untested.
    untested = {(symbol["name"], symbol["file"]) for symbol in plan["untested"]}
    assert untested == {
        ("app/api.get_order", "app/api.py"),
        ("app/api.post_price", "app/api.py"),
        ("app/service.orphan", "app/service.py"),
        ("main.main", "main.py"),
        ("other/util.normalize", "other/util.py"),
        ("other/util.slug", "other/util.py"),
        ("web.showName", "web/b.ts"),
    }

    # Nearest first, then the most changed symbols referenced, then the path.
    assert [
        (test["file"], test["depth"], len(test["symbols"]), test["ambiguous"])
        for test in plan["run_first"]
    ] == [
        ("tests/test_cart.py", 1, 6, False),
        ("tests/test_service.py", 1, 5, False),
        # showPrice for certain, and the two web.format it may reach.
        ("web/a.test.ts", 1, 3, False),
        ("tests/test_util.py", 1, 1, False),
    ]
    assert [(endpoint["key"], endpoint["depth"]) for endpoint in plan["endpoints"]] == [
        ("GET /orders/{order_id}", 0),
        ("POST /orders/{order_id}/price", 0),
    ]
    assert {flow["name"] for flow in plan["flows"]} >= {
        "GET /orders/{order_id}",
        "POST /orders/{order_id}/price",
    }


@pytest.mark.asyncio
async def test_test_plan_reads_a_diff_as_enola_locate_does(monkeypatch, tmp_path):
    repo = _committed_repository(tmp_path, monkeypatch)
    _write(repo, EDITS)
    subprocess.run([*GIT, "add", "-N", "NOTES.md"], cwd=repo, check=True)
    diff = subprocess.run(
        [*GIT, "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    # The graph of the tree the diff leads to, as a client indexes before it asks.
    snapshot_dir = await run_enola_generate(repo)
    facts, _receipt = parse_enola_snapshot(snapshot_dir)

    diff_file = tmp_path / "change.diff"
    diff_file.write_text(diff)
    answer = await run_enola_command(
        ["locate", "-json", f"-facts={snapshot_dir}", f"-diff={diff_file}"],
        repo,
        120.0,
        "the test plan parity repository",
    )
    located = json.loads(answer.stdout)["diff"]["files"]
    expected = sorted(
        (symbol["file"], symbol["name"], symbol["lines"])
        for entry in located
        for symbol in entry.get("symbols") or []
    )

    plan = await _test_plan(facts, repo, diff=diff)

    assert expected == [
        # A markdown page is a symbol without an end_line: enola takes the nearest
        # declaration above a line of such a file, cognee matches spans only.
        ("NOTES.md", "NOTES.md", 1),
        ("app/api.py", "app/api.get_order", 1),
        ("app/service.py", "app/service.price_order", 1),
        ("app/util.py", "app/util.fresh", 2),
        ("app/util.py", "app/util.normalize", 1),
        ("web/a.ts", "web.format", 1),
    ]
    assert (
        sorted(
            (symbol["file"], symbol["name"], symbol["changed_lines"]) for symbol in plan["symbols"]
        )
        == expected[1:]
    )
    assert plan["files_without_symbols"] == [
        {"file": "NOTES.md", "reason": "no_symbol_span"},
        {"file": "tests/test_util.py", "reason": "test_file"},
    ]
    assert [entry["path"] for entry in located if not entry.get("symbols")] == [
        "tests/test_util.py"
    ]
    # The function the change adds has no test yet; the removed one is not a symbol.
    assert ("app/util.fresh", "app/util.py") in {
        (symbol["name"], symbol["file"]) for symbol in plan["untested"]
    }
