"""SearchType.CODE's ``insights`` with ``file``, over a repository the enola binary indexed.

A small repository holds a function nothing references, a database call in a
loop and two packages that import each other. The pinned enola writes its
findings to ``insights.json``; the graph mapped from that snapshot must give
each file the findings that cite it or its module, and no other file's.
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
from cognee.tasks.code_graph.enola import parse_enola_snapshot, run_enola_generate
from cognee.tasks.code_graph.extract_code_graph import (
    build_code_graph_edges,
    map_facts_to_data_points,
)
from cognee.tests.utils.enola_parity import enola_available, use_parity_enola

pytestmark = [
    pytest.mark.skipif(not enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]

GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
ORDERS = "shop/services/orders.py"

FILES = {
    "shop/__init__.py": "",
    "shop/models/__init__.py": "",
    "shop/services/__init__.py": "",
    "shop/util/__init__.py": "",
    "shop/models/cart.py": (
        "from shop.services import billing\n\n\n"
        "class Cart:\n    def __init__(self):\n        self.items = []\n\n"
        "    def total(self):\n        return billing.price(self.items)\n"
    ),
    "shop/models/item.py": (
        "class Item:\n    def __init__(self, name):\n        self.name = name\n\n"
        "    def label(self):\n        return self.name.upper()\n"
    ),
    "shop/services/billing.py": (
        "from shop.models import item\n\n\n"
        "def price(items):\n    return sum(len(str(entry)) for entry in items)\n\n\n"
        "def describe(name):\n    return item.Item(name).label()\n"
    ),
    ORDERS: (
        "import sqlite3\n\n"
        "from shop.models.cart import Cart\n\n\n"
        "class OrderService:\n"
        "    def __init__(self, path):\n        self.db = sqlite3.connect(path)\n\n"
        "    def list_orders(self, customer_ids):\n"
        "        orders = []\n"
        "        for customer_id in customer_ids:\n"
        "            cursor = self.db.execute(\n"
        '                "SELECT id FROM orders WHERE customer_id = ?", (customer_id,)\n'
        "            )\n"
        "            orders.extend(cursor.fetchall())\n"
        "        return orders\n\n"
        "    def checkout(self):\n        return Cart().total()\n\n\n"
        "def legacy_total(orders):\n"
        "    total = 0\n    for order in orders:\n        total += order[1]\n    return total\n"
    ),
    "shop/util/text.py": "def slug(value):\n    return value.strip().lower()\n",
}


async def _insights(facts: list[dict], root: Path, **config) -> dict:
    """``insights`` over the graph ingestion maps from ``facts``: nodes and edges."""
    nodes = [
        (str(point.id), point.model_dump(mode="json", exclude={"part_of"}))
        for point in map_facts_to_data_points(facts, root)
    ]
    edges, _skipped = build_code_graph_edges(facts, root)
    edges = [(str(source), str(target), relation, {}) for source, target, relation, _ in edges]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(
            config={"operation": "insights", "limit": 500, **config}
        ).get_retrieved_objects("")
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return result


@pytest.mark.asyncio
async def test_insights_for_a_file_are_the_findings_enola_wrote_about_it(monkeypatch, tmp_path):
    use_parity_enola(monkeypatch, tmp_path)
    repo = tmp_path / "shop"
    for relative, text in FILES.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    facts, _receipt = parse_enola_snapshot(await run_enola_generate(repo))

    everything = await _insights(facts, repo)
    about_orders = await _insights(facts, repo, file=ORDERS, repo="shop")

    assert about_orders["file"] == ORDERS and "file" not in everything
    assert 0 < about_orders["total"] < everything["total"]
    titles = {insight["name"]: insight for insight in about_orders["insights"]}

    dead = titles["Dead code candidate: function shop/services/orders.legacy_total"]
    assert dead["properties"]["source"] == "dead-code"
    assert dead["properties"]["confidence"] == 0.8
    (legacy,) = dead["evidence"]
    assert (legacy["file"], legacy["line"], legacy["end_line"]) == (ORDERS, 23, 27)

    in_loop = [
        insight
        for insight in about_orders["insights"]
        if insight["properties"]["source"] == "performance"
        and "OrderService.list_orders" in insight["name"]
    ]
    assert in_loop and in_loop[0]["evidence"][0]["line"] == 10

    # The cycle cites the two packages; orders.py is declared in one of them.
    (cycle,) = [
        insight
        for insight in about_orders["insights"]
        if insight["properties"]["source"] == "cycles"
    ]
    assert {fact["name"] for fact in cycle["evidence"]} == {"shop/models", "shop/services"}

    # Every finding kept cites the file or its module, and none kept is about
    # another file only.
    for insight in about_orders["insights"]:
        assert any(
            fact.get("file") == ORDERS or fact["name"] == "shop/services"
            for fact in insight["evidence"]
        ), insight["name"]
    assert not any("shop/util/text.slug" in title for title in titles)

    about_text = await _insights(facts, repo, file="shop/util/text.py")
    assert [insight["name"] for insight in about_text["insights"]] == [
        "Dead code candidate: function shop/util/text.slug"
    ]
    assert (await _insights(facts, repo, file=ORDERS, repo="elsewhere"))["total"] == 0
