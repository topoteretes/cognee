"""The anchor research: where in the code graph a statement belongs, and by what evidence."""

import pytest

from cognee.modules.memory_files.anchors import (
    EXPLICIT_PATH,
    EXPLICIT_SYMBOL,
    SCOPE,
    SEARCHED,
    CodeAnchorIndex,
    code_tokens,
    governed_scope,
    research_statement,
)
from cognee.modules.memory_files.split import split_memory_file
from cognee.modules.retrieval.code_retriever import CodeSearchValidationError
from cognee.tests.unit.modules.memory_files.shop_graph import FACTS, shop_snapshot

CLAMP = "shop/pricing/discounts.clamp_discount"
PLACE = "shop/orders/service.OrderService.place_order"
ORDER_CANCEL = "shop/orders/service.OrderService.cancel"
REFUND_CANCEL = "shop/orders/refunds.RefundService.cancel"


@pytest.fixture(scope="module")
def index():
    return CodeAnchorIndex(shop_snapshot())


def _research(index, text, path="CLAUDE.md", max_candidates=5):
    split = split_memory_file(path, text)
    return research_statement(
        split.statements[-1], index, governed_scope(split, index), max_candidates=max_candidates
    )


def _found(candidates):
    return [(c.kind, c.name, c.evidence) for c in candidates]


def test_an_explicit_path_in_the_graph_is_accepted(index):
    research = _research(index, "- Discount rules are kept in `discounts.py`.")

    assert _found(research.accepted) == [("file", "shop/pricing/discounts.py", EXPLICIT_PATH)]
    assert research.accepted[0].matched == "discounts.py"
    assert research.unresolved == []


def test_explicit_identifiers_resolve_by_qualified_then_short_name(index):
    for token in (
        "`OrderService.place_order`",
        "`place_order()`",
        "`shop.orders.service.OrderService.place_order`",
        "shop/orders/service.OrderService.place_order",
    ):
        research = _research(index, f"- Orders are placed through {token} only.")
        assert _found(research.accepted) == [("symbol", PLACE, EXPLICIT_SYMBOL)], token
        assert research.offered == []


def test_a_module_is_named_with_dots_or_slashes(index):
    research = _research(index, "- `shop.pricing` owns the price math, shop/orders the orders.")

    assert _found(research.accepted) == [
        ("module", "shop/pricing", EXPLICIT_SYMBOL),
        ("module", "shop/orders", EXPLICIT_PATH),
    ]


def test_a_short_name_several_symbols_carry_is_ambiguous_and_only_offered(index):
    research = _research(index, "- `cancel()` returns the id it was given.")

    assert research.accepted == []
    assert _found(research.offered) == [
        ("symbol", REFUND_CANCEL, EXPLICIT_SYMBOL),
        ("symbol", ORDER_CANCEL, EXPLICIT_SYMBOL),
    ]
    assert all(candidate.ambiguous for candidate in research.offered)


def test_a_file_named_beside_an_ambiguous_name_settles_it(index):
    research = _research(index, "- `cancel()` in `shop/orders/refunds.py` is for refunds.")

    assert _found(research.accepted) == [
        ("file", "shop/orders/refunds.py", EXPLICIT_PATH),
        ("symbol", REFUND_CANCEL, EXPLICIT_SYMBOL),
    ]
    assert research.offered == []


def test_an_ambiguous_name_is_accepted_in_every_file_the_statement_names(index):
    research = _research(
        index,
        "- `cancel()` exists twice, in `shop/orders/refunds.py` and `shop/orders/service.py`.",
    )

    assert [c.name for c in research.accepted if c.kind == "symbol"] == [
        REFUND_CANCEL,
        ORDER_CANCEL,
    ]
    assert research.offered == []


def test_a_code_span_the_graph_knows_nothing_of_is_left_to_the_judge(index):
    research = _research(index, "- Bulk orders call `legacy_bulk_discount` with `--dry-run` set.")

    assert research.unknown == ["legacy_bulk_discount"]
    assert research.unresolved == []


def test_a_statement_naming_nothing_is_searched_with_the_code_text_index(index):
    research = _research(index, "- Discount percentages are clamped between 0 and 50.")

    assert research.accepted == []
    assert research.offered[0].name == CLAMP
    assert research.offered[0].evidence == SEARCHED
    assert research.offered[0].score > research.offered[1].score
    assert "clamp" in research.offered[0].matched


def test_the_search_keeps_max_candidates_and_counts_the_rest(index):
    research = _research(index, "- Orders and discounts share pricing.", max_candidates=2)

    assert len(research.offered) == 2
    assert research.omitted > 0


def test_a_statement_with_no_match_gets_no_candidate(index):
    research = _research(index, "- Commit messages use the imperative mood.")

    assert (research.accepted, research.offered, research.unresolved) == ([], [], [])


def test_explicit_references_missing_from_the_graph_are_unresolved_not_anchored(index):
    research = _research(
        index,
        "- Refunds go through `OrderService.refund_order`, see `shop/pricing/legacy.py`.",
    )

    assert research.accepted == []
    assert research.unresolved == [
        {
            "reference": "shop/pricing/legacy.py",
            "kind": "path",
            "reason": "no such file in the code graph",
        },
        {
            "reference": "OrderService.refund_order",
            "kind": "symbol",
            "reason": "the code graph holds its owner but not this name",
        },
    ]


def test_a_test_file_is_a_file_of_the_graph(index):
    research = _research(index, "- Run `tests/test_orders.py` before changing orders.")

    assert _found(research.accepted) == [("file", "tests/test_orders.py", EXPLICIT_PATH)]
    assert research.unresolved == []


def test_names_the_graph_cannot_judge_are_not_called_unresolved(index):
    research = _research(index, "- Run `uv run pytest`, read `README.md`, avoid `os.system`.")

    assert research.unresolved == []
    assert research.files == ["README.md", "os.system"]


def test_a_dotted_symbol_is_not_taken_for_a_file(index):
    # ``mentioned_files`` reads ``OrderService.cancel`` as a file with extension ``cancel``.
    research = _research(index, "- `OrderService.cancel` keeps the order row.")

    assert _found(research.accepted) == [("symbol", ORDER_CANCEL, EXPLICIT_SYMBOL)]
    assert research.files == []


def test_a_nested_memory_file_governs_its_directory(index):
    research = _research(
        index, "- Percentages are clamped between 0 and 50.", path="shop/pricing/AGENTS.md"
    )

    assert [(c.kind, c.name, c.evidence, c.matched) for c in research.scope] == [
        (SCOPE, "shop/pricing", SCOPE, "file_location")
    ]
    assert research.offered and all(
        candidate.file.startswith("shop/pricing") for candidate in research.offered
    )

    elsewhere = _research(
        index, "- Percentages are clamped between 0 and 50.", path="shop/orders/AGENTS.md"
    )
    assert CLAMP not in [candidate.name for candidate in elsewhere.offered]


def test_memory_directories_and_the_root_are_no_scope_and_globs_are(index):
    assert _research(index, "- Keep it small.", path="docs/MEMORY.md").scope == []
    assert _research(index, "- Keep it small.", path="CLAUDE.md").scope == []

    research = _research(
        index,
        '---\nglobs: "shop/orders/**/*.py"\n---\n- Keep it small.\n',
        path=".cursor/rules/orders.mdc",
    )
    assert [(c.name, c.matched) for c in research.scope] == [("shop/orders", "globs")]


def test_a_heading_that_names_code_is_scope_or_a_candidate(index):
    research = _research(index, "## `OrderService`\n\n- Never returns None.\n")
    assert _found(research.offered) == [("symbol", "shop/orders/service.OrderService", SCOPE)]
    assert research.accepted == []

    research = _research(index, "## shop/pricing\n\n- Never returns None.\n")
    assert [(c.name, c.matched) for c in research.scope] == [("shop/pricing", "shop/pricing")]


def test_stamps_have_the_shape_the_session_distillation_stores(index):
    (node_id,) = index.named("clamp_discount")

    assert index.stamps(node_id) == [
        {
            "repo": "shop",
            "file": "shop/pricing/discounts.py",
            "name": CLAMP,
            "kind": "function",
            "body_hash": "body-1111",
            "id": "1" * 32,
            "symbol_kind": "function",
            "inner_hash": "inner-1111",
        }
    ]
    (module_id,) = index.named("shop/pricing")
    assert index.stamps(module_id) == []


def test_code_tokens_keep_code_like_words_only():
    tokens = code_tokens(
        "Use `uv run pytest --no-cache` and OrderService with place_order(), see "
        "https://example.com/a.b and e.g. the `cancel` flag in app.py",
        ["app.py"],
    )

    assert tokens == [
        ("cancel", True),
        ("OrderService", False),
        ("place_order()", False),
        ("e.g", False),
    ]


def test_the_repository_must_be_named_when_the_graph_holds_several():
    other = [{**fact, "repo": "web"} for fact in FACTS[:4]]
    snapshot = shop_snapshot([*FACTS, *other])

    with pytest.raises(CodeSearchValidationError) as error:
        CodeAnchorIndex(snapshot)
    assert error.value.error_param == "repo"
    assert CodeAnchorIndex(snapshot, "web").repo == "web"
    with pytest.raises(CodeSearchValidationError):
        CodeAnchorIndex(snapshot, "nope")
