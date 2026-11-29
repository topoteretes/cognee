"""Revision records and the CODE history operations with the pinned enola binary.

A small git repository is indexed into a real Ladybug graph after each of five
commits: the first index, a function added, a call to it added, the function
moved to another file, another function removed. ``history``, ``revision``,
two-revision ``delta`` and ``blame`` must then answer from the stored records
alone. The two-revision delta is held against ``enola diff`` of the same two
snapshots (enola recorded them under the test's HOME), and every difference
between the two is asserted with its reason. A second test indexes two
repositories as a cluster.
"""

import importlib
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from cognee.modules.retrieval.code_retriever import (
    CodeRetriever,
    invalidate_code_graph_snapshot_cache,
)
from cognee.tasks.code_graph.enola import (
    EnolaNotInstalledError,
    ParsedSnapshot,
    find_enola_binary,
    parse_enola_snapshot,
    run_enola_cluster,
    run_enola_command,
)
from cognee.tasks.code_graph.extract_code_graph import build_code_graph_edges, load_code_graph

extract_module = importlib.import_module("cognee.tasks.code_graph.extract_code_graph")
graph_engine_module = importlib.import_module(
    "cognee.infrastructure.databases.graph.get_graph_engine"
)
code_retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")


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

GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]

PRICING = 'def price(item):\n    """Price of an item."""\n    return len(item) * 2\n'
DISCOUNT = '\n\ndef discount(total):\n    """Ten percent off."""\n    return total * 0.9\n'
ORDERS = (
    "from app.pricing import price\n\n\n"
    "def create_order(item, qty):\n"
    '    """Create an order."""\n'
    '    return {"item": item, "total": price(item) * qty}\n\n\n'
    'def legacy_total(order):\n    return order["total"]\n'
)
ORDERS_CALLING = ORDERS.replace("import price", "import discount, price").replace(
    "price(item) * qty}", "discount(price(item) * qty)}"
)
ORDERS_AFTER_MOVE = ORDERS_CALLING.replace(
    "from app.pricing import discount, price",
    "from app.discounts import discount\nfrom app.pricing import price",
)
ORDERS_WITHOUT_LEGACY = ORDERS_AFTER_MOVE[: ORDERS_AFTER_MOVE.index("\n\ndef legacy_total")] + "\n"

# Each commit after the first index: its message and the files it writes.
COMMITS = [
    ("add discount", {"app/pricing.py": PRICING + DISCOUNT}),
    ("call discount", {"app/orders.py": ORDERS_CALLING}),
    (
        "move discount",
        {
            "app/orders.py": ORDERS_AFTER_MOVE,
            "app/pricing.py": PRICING,
            "app/discounts.py": DISCOUNT.lstrip("\n"),
        },
    ),
    ("remove legacy_total", {"app/orders.py": ORDERS_WITHOUT_LEGACY}),
]


@pytest.fixture(autouse=True)
def clear_code_graph_snapshot_cache():
    invalidate_code_graph_snapshot_cache(all_entries=True)
    yield
    invalidate_code_graph_snapshot_cache(all_entries=True)


def _commit(repo: Path, message: str, files: dict) -> str:
    for relative, text in files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", message], cwd=repo, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _repository(directory: Path, files: dict) -> tuple[Path, str]:
    directory.mkdir(parents=True)
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=directory, check=True)
    return directory, _commit(directory, "init", {".gitignore": ".enola*/\n", **files})


def _graph(tmp_path: Path, monkeypatch):
    """A fresh Ladybug graph the loads write and the retriever reads; HOME is the test's."""
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    monkeypatch.delenv("ENOLA_PATH", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    engine = LadybugAdapter(db_path=str(tmp_path / "graph.lbug"))
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))
    monkeypatch.setattr(code_retriever_module, "get_graph_engine", AsyncMock(return_value=engine))
    return engine


async def _code(**config) -> dict:
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return await CodeRetriever(config=config).get_retrieved_objects("")


def _named(facts) -> set:
    return {(fact["kind"], fact["name"], fact["file"]) for fact in facts}


def _edges(relations) -> set:
    return {
        (edge["source"]["name"], edge["relation"], edge["target"]["name"]) for edge in relations
    }


@pytest.mark.asyncio
async def test_five_commits_are_five_revisions_read_back_without_enola(tmp_path, monkeypatch):
    engine = _graph(tmp_path, monkeypatch)
    repo, first = _repository(
        tmp_path / "shop",
        {"app/__init__.py": "", "app/orders.py": ORDERS, "app/pricing.py": PRICING},
    )
    await load_code_graph(repo_path=repo)
    commits = [first]
    for message, files in COMMITS:
        commits.append(_commit(repo, message, files))
        await load_code_graph(repo_path=repo)
    _c1, c2, c3, c4, c5 = commits

    # --- history: one revision per index that changed the graph, newest first.
    (history,) = (await _code(operation="history"))["repositories"]
    revisions = history["revisions"]
    assert [item["commit"] for item in revisions] == commits[::-1]
    assert [item["baseline"] for item in revisions] == [False, False, False, False, True]
    assert {item["ref"] for item in revisions} == {"main"}
    assert {item["dirty"] for item in revisions} == {False}
    assert {item["enola_version"] for item in revisions} == {revisions[0]["enola_version"]}
    assert revisions[0]["snapshot_id"] == history["current_snapshot_id"]
    assert [item["previous_snapshot_id"] for item in revisions] == [
        item["snapshot_id"] for item in revisions[1:]
    ] + [None]
    # The first index is a baseline: the graph's counts, no list of it.
    assert revisions[-1]["summary"] == {
        "facts": 7,
        "by_kind": {"dependency": 1, "insight": 2, "module": 1, "symbol": 3},
    }
    assert revisions[3]["summary"]["by_kind"] == {"symbol": {"added": 1}}
    assert revisions[1]["summary"]["by_kind"] == {
        "dependency": {"added": 1},
        "symbol": {"moved": 1},
    }

    # --- an unchanged tree, and the same tree under another mapping, add no revision.
    await load_code_graph(repo_path=repo)
    mapping_version = extract_module.CODE_GRAPH_MAPPING_VERSION
    monkeypatch.setattr(extract_module, "CODE_GRAPH_MAPPING_VERSION", mapping_version + 1)
    writes = engine.add_nodes
    engine.add_nodes = AsyncMock(side_effect=writes)
    await load_code_graph(repo_path=repo)
    assert engine.add_nodes.await_count == 2  # it did load again: the nodes, then the stamp
    engine.add_nodes = writes
    monkeypatch.setattr(extract_module, "CODE_GRAPH_MAPPING_VERSION", mapping_version)
    (history,) = (await _code(operation="history"))["repositories"]
    assert history["revision_count"] == 5

    # --- revision: the commit that added the function, then the one that moved it.
    added = await _code(operation="revision", revision=c2[:10])
    assert _named(added["facts_added"]) == {("symbol", "app/pricing.discount", "app/pricing.py")}
    assert _edges(added["relations_added"]) == {("app/pricing.discount", "declares", "app")}
    assert added["findings_added"] == ["Dead code candidate: function app/pricing.discount"]

    moved = await _code(operation="revision", revision=c4)
    assert moved == await _code(operation="revision", revision="latest~1")
    assert moved == await _code(operation="revision", revision=moved["revision"]["snapshot_id"])
    # enola's id covers the file, so the move gave the function a new id; the
    # record pairs the two (one body, one declared name) instead of a removal
    # and an addition.
    (move,) = moved["facts_moved"]
    assert (move["from"]["name"], move["to"]["name"]) == (
        "app/pricing.discount",
        "app/discounts.discount",
    )
    assert move["from"]["id"] != move["to"]["id"]
    assert moved["facts_removed"] == []
    assert _named(moved["facts_added"]) == {
        ("dependency", "app/orders -> app.discounts", "app/orders.py")
    }
    assert _edges(moved["relations_added"]) == {
        ("app/discounts.discount", "declares", "app"),
        ("app/orders.create_order", "calls", "app/discounts.discount"),
    }
    assert _edges(moved["relations_removed"]) == {
        ("app/pricing.discount", "declares", "app"),
        ("app/orders.create_order", "calls", "app/pricing.discount"),
    }

    # --- delta between two revisions, against `enola diff` of the same snapshots.
    delta = await _code(operation="delta", from_revision=c2, to_revision=c5)
    assert [item["commit"] for item in delta["revisions"]] == [c5, c4, c3]
    diff = json.loads(
        (
            await run_enola_command(["diff", "-json", f"{c2}..{c5}", str(repo)], repo, 60.0, "diff")
        ).stdout
    )
    moves = delta["facts_moved"]
    assert _named(diff["facts_added"]) == _named(delta["facts_added"]) | _named(
        move["to"] for move in moves
    )
    assert _named(diff["facts_removed"]) == _named(delta["facts_removed"]) | _named(
        move["from"] for move in moves
    )
    enola_edges_added = {(e["source"], e["kind"], e["target"]) for e in diff["edges_added"]}
    enola_edges_removed = {(e["source"], e["kind"], e["target"]) for e in diff["edges_removed"]}
    # Difference 1: enola lists a relation whose target is no fact (the import
    # of a file that is no module fact); the graph holds no such edge.
    assert enola_edges_added - _edges(delta["relations_added"]) == {
        ("app/orders -> app.discounts", "imports", "app/discounts")
    }
    assert _edges(delta["relations_added"]) <= enola_edges_added
    assert enola_edges_removed == _edges(delta["relations_removed"])
    # Difference 2: enola's diff of two revisions lists no changed fact, though
    # create_order's body differs between them; the records do.
    assert "facts_changed" not in diff
    assert [(fact["name"], fact["changed"]) for fact in delta["facts_changed"]] == [
        ("app/orders.create_order", ["body"])
    ]
    # Difference 3: enola pairs a finding whose evidence moved a line as changed;
    # a record lists findings by title, added or removed.
    assert {finding["title"] for finding in diff["findings_resolved"]} == set(
        delta["findings_removed"]
    )
    assert delta["findings_added"] == []

    # --- blame.
    (discount,) = (await _code(operation="blame", name="discount"))["results"]
    assert discount["subject"]["file"] == "app/discounts.py"
    assert (discount["present"], discount["introduced"]["commit"]) == (True, c2)
    assert [(event["event"], event["revision"]["commit"]) for event in discount["events"]] == [
        ("added", c2),
        ("changed", c3),  # enola's orphan_class prop: the function gained a caller
        ("moved", c4),
    ]
    assert discount["last_changed"]["changed"] == ["props"]
    assert discount["removed"] is None

    stamps = (
        await _code(
            operation="locate", locations=[{"file": "app/discounts.py", "start": 1, "end": 1}]
        )
    )["symbols"]
    (by_stamp,) = (await _code(operation="blame", stamp=stamps[0]))["results"]
    assert by_stamp == discount

    (price,) = (await _code(operation="blame", name="price", file="app/pricing.py"))["results"]
    assert (price["introduced"], price["known_since"]["commit"]) == (None, commits[0])
    assert price["message"] == "present since the first recorded revision"

    (legacy,) = (await _code(operation="blame", name="legacy_total"))["results"]
    assert (legacy["present"], legacy["removed"]["commit"]) == (False, c5)

    (call,) = (
        await _code(operation="blame", source="create_order", target="discount", relation="calls")
    )["results"]
    assert (call["present"], call["introduced"]["commit"], call["removed"]) == (True, c3, None)
    assert [event["event"] for event in call["events"]] == ["added", "moved"]
    (old_call,) = (await _code(operation="blame", source="create_order", target="price"))["results"]
    assert (old_call["introduced"], old_call["present"]) == (None, True)

    # --- a tree indexed with uncommitted changes says so.
    (repo / "app" / "pricing.py").write_text(PRICING + "\n\ndef tax(total):\n    return total\n")
    await load_code_graph(repo_path=repo)
    (history,) = (await _code(operation="history", limit=1))["repositories"]
    assert (history["revision_count"], history["not_shown"]) == (6, 5)
    assert (history["revisions"][0]["commit"], history["revisions"][0]["dirty"]) == (c5, True)


async def _load_cluster(tmp_path: Path, repos: list[Path]) -> dict:
    """Index ``repos`` as one cluster, each member loaded from the shared snapshot."""
    snapshot_dir = await run_enola_cluster(repos, ".enola-cluster", tmp_path / "cluster")
    facts, receipt = parse_enola_snapshot(snapshot_dir)
    edges, _skipped = build_code_graph_edges(facts, repos[0])
    snapshot = ParsedSnapshot(snapshot_dir=snapshot_dir, facts=facts, receipt=receipt, edges=edges)
    for repo in repos:
        await load_code_graph(repo_path=repo, repo_scope=repo.name, snapshot=snapshot)
    return receipt


@pytest.mark.asyncio
async def test_each_member_of_a_cluster_has_its_own_revisions(tmp_path, monkeypatch):
    _graph(tmp_path, monkeypatch)
    shop, shop_commit = _repository(
        tmp_path / "repos" / "shop",
        {"app/__init__.py": "", "app/orders.py": ORDERS, "app/pricing.py": PRICING},
    )
    billing, _first = _repository(
        tmp_path / "repos" / "billing",
        {
            "bill/__init__.py": "",
            "bill/invoice.py": (
                'def invoice(order):\n    return order["total"]\n\n\n'
                "def void(order):\n    return None\n"
            ),
        },
    )
    await _load_cluster(tmp_path, [shop, billing])
    invoice = 'def invoice(order):\n    return order["total"]\n'
    edited_commit = _commit(
        billing,
        "edit void",
        {"bill/invoice.py": invoice + "\n\ndef void(order):\n    return 0\n"},
    )
    await _load_cluster(tmp_path, [shop, billing])

    async def history() -> dict:
        return {
            entry["repo"]: entry["revisions"]
            for entry in (await _code(operation="history"))["repositories"]
        }

    # Only billing changed: shop keeps its baseline alone, with its own commit.
    revisions = await history()
    assert [item["baseline"] for item in revisions["shop"]] == [True]
    assert revisions["shop"][0]["commit"] == shop_commit
    assert [item["baseline"] for item in revisions["billing"]] == [False, True]
    assert revisions["billing"][0]["commit"] == edited_commit
    edited = await _code(operation="revision", repo="billing")
    assert [(fact["name"], fact["changed"]) for fact in edited["facts_changed"]] == [
        ("bill/invoice.void", ["body"])
    ]

    removed_commit = _commit(billing, "drop void", {"bill/invoice.py": invoice})
    await _load_cluster(tmp_path, [shop, billing])

    removed = await _code(operation="revision", repo="billing")
    assert removed["revision"]["commit"] == removed_commit
    assert _named(removed["facts_removed"]) == {("symbol", "bill/invoice.void", "bill/invoice.py")}
    (void,) = (await _code(operation="blame", name="void"))["results"]
    assert (void["present"], void["removed"]["commit"]) == (False, removed_commit)
    assert void["last_changed"]["commit"] == edited_commit
    assert void["message"] == (
        "present since the first recorded revision; removed in a recorded revision"
    )
    # A cluster's insights name no repository, and the graph keeps them under
    # the repository of the snapshot's first fact (shop): the finding that went
    # with void is in shop's history, its only change there.
    shop_revision = await _code(operation="revision", repo="shop")
    assert shop_revision["findings_removed"] == ["Dead code candidate: function bill/invoice.void"]
    assert sum(shop_revision["counts"].values()) == 1
    with pytest.raises(Exception, match="needs one repository"):
        await _code(operation="revision", revision="latest")
