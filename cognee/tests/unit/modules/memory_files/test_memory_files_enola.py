"""The anchor research against a real code graph: a throwaway repository indexed by the
pinned enola binary, a memory file with an explicit path, an explicit symbol, an
implicit statement and an out-of-date reference, and the model faked to pick the first
candidate. The stamps the import stores are enola's own, and enola's stamp check reads
them: current now, rewritten once the code changes.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from cognee.modules.memory_files.import_memory_files import import_memory_files
from cognee.modules.retrieval.code_retriever import _CodeGraphSnapshot, _enola_stamp
from cognee.tasks.code_graph.analysis import check_stamps
from cognee.tasks.code_graph.enola import parse_enola_snapshot, run_enola_generate
from cognee.tasks.code_graph.extract_code_graph import (
    build_code_graph_edges,
    map_facts_to_data_points,
)
from cognee.tests.unit.modules.memory_files import import_env
from cognee.tests.unit.modules.memory_files.import_env import CODE_DATASET, DATASET, USER
from cognee.tests.utils.enola_parity import enola_available, use_parity_enola

pytestmark = [
    pytest.mark.skipif(not enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]

DISCOUNTS = (
    '"""Discount rules."""\n\n\nMAX_DISCOUNT = 50\n\n\n'
    "def clamp_discount(percent):\n"
    '    """Clamp a discount percentage to the allowed range."""\n'
    "    return max(0, min(MAX_DISCOUNT, percent))\n\n\n"
    "def apply_discount(total, percent):\n"
    "    return total * (100 - clamp_discount(percent)) / 100\n"
)
FILES = {
    "shop/__init__.py": "",
    "shop/pricing/__init__.py": "",
    "shop/pricing/discounts.py": DISCOUNTS,
    "shop/orders/__init__.py": "",
    "shop/orders/service.py": (
        "from shop.pricing.discounts import apply_discount\n\n\n"
        "class OrderService:\n"
        '    """Places and cancels orders."""\n\n'
        "    def place_order(self, items, percent=0):\n"
        "        return apply_discount(sum(items), percent)\n\n"
        "    def cancel(self, order_id):\n        return order_id\n"
    ),
    "shop/orders/refunds.py": (
        "class RefundService:\n    def cancel(self, refund_id):\n        return refund_id\n"
    ),
    "tests/test_orders.py": (
        "from shop.orders.service import OrderService\n\n\n"
        "def test_place_order():\n    assert OrderService().place_order([10]) == 10\n"
    ),
}
CLAUDE_MD = """# Shop

## Pricing

- The price math lives in `shop/pricing/discounts.py`.
- Orders are placed through `OrderService.place_order()` and nothing else.
- Discount percentages are clamped between 0 and 50.
- Refunds are issued by `OrderService.refund_order`, kept in `shop/orders/legacy.py`.
"""
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]


async def _index(repo: Path):
    """The repository's facts by the binary, and the graph ingestion maps from them."""
    snapshot_dir = await run_enola_generate(repo)
    facts, _receipt = parse_enola_snapshot(snapshot_dir)
    nodes = [
        (str(point.id), point.model_dump(mode="json", exclude={"part_of"}))
        for point in map_facts_to_data_points(facts, repo)
    ]
    edges, _skipped = build_code_graph_edges(facts, repo)
    graph = _CodeGraphSnapshot(
        nodes, [(str(source), str(target), relation, {}) for source, target, relation, _ in edges]
    )
    return facts, graph, snapshot_dir / "facts.jsonl"


@pytest.mark.asyncio
async def test_imported_lessons_carry_enolas_stamps_and_its_stamp_check_reads_them(
    monkeypatch, tmp_path
):
    use_parity_enola(monkeypatch, tmp_path)
    repo = tmp_path / "shop"
    for relative, text in FILES.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    facts, graph, facts_path = await _index(repo)
    by_name = {fact["name"]: fact for fact in facts if fact["kind"] == "symbol"}
    env = import_env.install(monkeypatch, snapshot=graph)

    result = await import_memory_files(
        dataset=DATASET.id,
        files=[{"path": "CLAUDE.md", "content": CLAUDE_MD}],
        project_node_sets=["repo:shop"],
        code_dataset=CODE_DATASET.id,
        user=USER,
    )

    by_path, by_symbol, implicit, stale = result.lessons
    assert (result.repo, result.totals.stored, result.totals.unresolved) == ("shop", 4, 2)

    # An explicit path: the file is the anchor; the search inside it offered its
    # symbols and the faked model took the first.
    assert by_path.files == ["shop/pricing/discounts.py"]
    assert (by_path.anchors[0].kind, by_path.anchors[0].evidence) == ("file", "explicit_path")
    assert {anchor.file for anchor in by_path.anchors} == {"shop/pricing/discounts.py"}

    # An explicit symbol: stamped as it is, no judgement.
    place = by_name["shop/orders/service.OrderService.place_order"]
    assert [(a.name, a.evidence, a.stamp) for a in by_symbol.anchors] == [
        (place["name"], "explicit_symbol", "stamped")
    ]
    assert by_symbol.symbols == [
        {
            "repo": "shop",
            "file": "shop/orders/service.py",
            "name": place["name"],
            "kind": "method",
            "body_hash": place["props"]["body_hash"],
            "id": place["id"],
            "symbol_kind": "method",
            "inner_hash": place["props"]["inner_hash"],
        }
    ]

    # An implicit statement: found by the code text index, chosen by the model.
    clamp = by_name["shop/pricing/discounts.clamp_discount"]
    assert [(a.name, a.evidence, a.stamp) for a in implicit.anchors] == [
        (clamp["name"], "searched", "stamped")
    ]
    assert implicit.symbols[0]["id"] == clamp["id"]
    assert implicit.symbols[0]["body_hash"] == clamp["props"]["body_hash"]
    assert "c1 | symbol function | shop/pricing/discounts.clamp_discount" in env.llm_inputs[0]

    # An out-of-date reference: stored, recorded as unresolved, stamped onto nothing.
    assert [(item["reference"], item["kind"]) for item in stale.unresolved] == [
        ("shop/orders/legacy.py", "path"),
        ("OrderService.refund_order", "symbol"),
    ]
    assert not any(anchor.evidence.startswith("explicit") for anchor in stale.anchors)
    assert "shop/orders/legacy.py" in stale.files

    # The stored stamps are what the CODE locate check sends to enola: current now ...
    stored = [stamp for lesson in (by_symbol, implicit) for stamp in lesson.symbols]
    asked = [_enola_stamp(stamp, stamp["id"]) for stamp in stored]
    assert [check["status"] for check in await check_stamps(facts_path, asked)] == [
        "current",
        "current",
    ]
    # ... and rewritten for the lesson whose code changed since.
    (repo / "shop/pricing/discounts.py").write_text(DISCOUNTS.replace("max(0,", "max(5,"))
    _facts, _graph, facts_path = await _index(repo)
    assert [check["status"] for check in await check_stamps(facts_path, asked)] == [
        "current",
        "rewritten",
    ]
