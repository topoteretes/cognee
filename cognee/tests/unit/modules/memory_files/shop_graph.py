"""A small code graph for the memory-file tests, mapped from enola-shaped facts
without the binary: the modules and symbols of a ``shop`` repository."""

from pathlib import Path

from cognee.modules.retrieval.code_retriever import _CodeGraphSnapshot
from cognee.tasks.code_graph.extract_code_graph import (
    build_code_graph_edges,
    map_facts_to_data_points,
)

REPO = "shop"


def _symbol(name, file, line, end_line, kind, enola_id, doc=None):
    props = {
        "body_hash": f"body-{enola_id[:4]}",
        "inner_hash": f"inner-{enola_id[:4]}",
        "language": "python",
        "symbol_kind": kind,
    }
    if doc:
        props["doc"] = doc
    return {
        "kind": "symbol",
        "name": name,
        "file": file,
        "line": line,
        "end_line": end_line,
        "repo": REPO,
        "props": props,
        "id": enola_id,
    }


def _module(name, enola_id):
    return {
        "kind": "module",
        "name": name,
        "file": name,
        "repo": REPO,
        "props": {"language": "python"},
        "id": enola_id,
    }


FACTS = [
    _module("shop", "a" * 32),
    _module("shop/orders", "b" * 32),
    _module("shop/pricing", "c" * 32),
    _symbol(
        "shop/pricing/discounts.clamp_discount",
        "shop/pricing/discounts.py",
        7,
        9,
        "function",
        "1" * 32,
        doc="Clamp a discount percentage to the allowed range.",
    ),
    _symbol(
        "shop/pricing/discounts.apply_discount",
        "shop/pricing/discounts.py",
        12,
        13,
        "function",
        "2" * 32,
    ),
    _symbol(
        "shop/orders/service.OrderService",
        "shop/orders/service.py",
        4,
        11,
        "class",
        "3" * 32,
        doc="Places and cancels orders.",
    ),
    _symbol(
        "shop/orders/service.OrderService.place_order",
        "shop/orders/service.py",
        7,
        8,
        "method",
        "4" * 32,
    ),
    _symbol(
        "shop/orders/service.OrderService.cancel",
        "shop/orders/service.py",
        10,
        11,
        "method",
        "5" * 32,
    ),
    {
        "kind": "test_ref",
        "name": "tests/test_orders.test_place_order",
        "file": "tests/test_orders.py",
        "line": 4,
        "repo": REPO,
        "props": {"language": "python"},
        "id": "8" * 32,
    },
    _symbol("shop/orders/refunds.RefundService", "shop/orders/refunds.py", 1, 3, "class", "6" * 32),
    _symbol(
        "shop/orders/refunds.RefundService.cancel",
        "shop/orders/refunds.py",
        2,
        3,
        "method",
        "7" * 32,
    ),
]


def shop_snapshot(facts=None) -> _CodeGraphSnapshot:
    facts = FACTS if facts is None else facts
    repo = Path("/repos") / REPO
    nodes = [
        (str(point.id), point.model_dump(mode="json", exclude={"part_of"}))
        for point in map_facts_to_data_points(facts, repo)
    ]
    edges, _skipped = build_code_graph_edges(facts, repo)
    return _CodeGraphSnapshot(
        nodes, [(str(source), str(target), relation, {}) for source, target, relation, _ in edges]
    )
