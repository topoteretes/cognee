"""Unit tests for CodingRulesRetriever.

Covers:
- Default nodeset fallback when None or [] is passed to __init__.
- A bare string is normalised to a one-element list.
- Custom nodeset list is copied (not stored by reference).
- get_retrieved_objects returns a flat list when multiple nodesets are queried.
- get_retrieved_objects returns [] (not None) when rules_nodeset_name is empty.
- get_context_from_objects passes retrieved objects through unchanged.
- get_completion_from_context passes context through unchanged.
"""

from unittest.mock import AsyncMock, patch

import pytest

import cognee.modules.retrieval.coding_rules_retriever as _mod
from cognee.modules.retrieval.coding_rules_retriever import CodingRulesRetriever


# ---------------------------------------------------------------------------
# __init__ — nodeset defaulting
# ---------------------------------------------------------------------------


def test_init_none_uses_default():
    """Passing None falls back to the default nodeset."""
    retriever = CodingRulesRetriever(rules_nodeset_name=None)
    assert retriever.rules_nodeset_name == ["coding_agent_rules"]


def test_init_empty_list_uses_default():
    """Passing an empty list falls back to the default nodeset."""
    retriever = CodingRulesRetriever(rules_nodeset_name=[])
    assert retriever.rules_nodeset_name == ["coding_agent_rules"]


def test_init_custom_list_is_copied():
    """A non-empty list is stored as a copy; mutating the original has no effect."""
    original = ["my_rules", "other_rules"]
    retriever = CodingRulesRetriever(rules_nodeset_name=original)
    assert retriever.rules_nodeset_name == ["my_rules", "other_rules"]
    original.append("sneaky")
    assert retriever.rules_nodeset_name == ["my_rules", "other_rules"]


def test_init_single_item_list_is_preserved():
    """A single-element list is not replaced by the default."""
    retriever = CodingRulesRetriever(rules_nodeset_name=["custom"])
    assert retriever.rules_nodeset_name == ["custom"]


def test_init_bare_string_is_normalised_to_list():
    """A bare string is wrapped in a list rather than iterated character by character."""
    retriever = CodingRulesRetriever(rules_nodeset_name="my_rules")
    assert retriever.rules_nodeset_name == ["my_rules"]


def test_init_empty_string_uses_default():
    """An empty string is falsy and therefore falls back to the default nodeset."""
    retriever = CodingRulesRetriever(rules_nodeset_name="")
    assert retriever.rules_nodeset_name == ["coding_agent_rules"]


# ---------------------------------------------------------------------------
# get_retrieved_objects
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_retrieved_objects_returns_flat_list_from_multiple_nodesets():
    """Rules from multiple nodesets are merged into a single flat list."""
    side_effect_map = {
        "rules_a": ["rule_1", "rule_2"],
        "rules_b": ["rule_3"],
    }

    async def _fake_get_existing_rules(rules_nodeset_name):
        return side_effect_map[rules_nodeset_name]

    retriever = CodingRulesRetriever(rules_nodeset_name=["rules_a", "rules_b"])

    with patch.object(_mod, "get_existing_rules", side_effect=_fake_get_existing_rules):
        result = await retriever.get_retrieved_objects("some query")

    assert result == ["rule_1", "rule_2", "rule_3"]


@pytest.mark.asyncio
async def test_get_retrieved_objects_returns_empty_list_not_none_when_no_nodesets():
    """When rules_nodeset_name is somehow falsy, return [] — not None — to avoid callers crashing."""
    retriever = CodingRulesRetriever.__new__(CodingRulesRetriever)
    retriever.rules_nodeset_name = []

    result = await retriever.get_retrieved_objects("query")

    assert result == []
    assert result is not None


@pytest.mark.asyncio
async def test_get_retrieved_objects_single_nodeset():
    """Single nodeset: rules are returned directly without merging overhead."""
    async def _fake_get_existing_rules(rules_nodeset_name):
        return ["only_rule"]

    retriever = CodingRulesRetriever(rules_nodeset_name=["coding_agent_rules"])

    with patch.object(_mod, "get_existing_rules", side_effect=_fake_get_existing_rules):
        result = await retriever.get_retrieved_objects("does not matter")

    assert result == ["only_rule"]


@pytest.mark.asyncio
async def test_get_retrieved_objects_empty_nodeset_rules():
    """When a nodeset exists but holds no rules, the result is an empty list."""
    async def _fake_get_existing_rules(rules_nodeset_name):
        return []

    retriever = CodingRulesRetriever()

    with patch.object(_mod, "get_existing_rules", side_effect=_fake_get_existing_rules):
        result = await retriever.get_retrieved_objects("query")

    assert result == []


# ---------------------------------------------------------------------------
# get_context_from_objects
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_context_from_objects_passes_through_retrieved_objects():
    """get_context_from_objects returns retrieved_objects unchanged."""
    retriever = CodingRulesRetriever()
    rules = ["rule_1", "rule_2"]

    context = await retriever.get_context_from_objects("query", rules)

    assert context is rules


@pytest.mark.asyncio
async def test_get_context_from_objects_passes_through_empty_list():
    """get_context_from_objects returns an empty list unchanged."""
    retriever = CodingRulesRetriever()

    context = await retriever.get_context_from_objects("query", [])

    assert context == []


# ---------------------------------------------------------------------------
# get_completion_from_context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_completion_from_context_returns_context_unchanged():
    """get_completion_from_context returns context without modification."""
    retriever = CodingRulesRetriever()
    context = ["rule_a", "rule_b"]

    completion = await retriever.get_completion_from_context("query", context, context)

    assert completion is context


@pytest.mark.asyncio
async def test_get_completion_from_context_returns_none_context():
    """get_completion_from_context propagates None context."""
    retriever = CodingRulesRetriever()

    completion = await retriever.get_completion_from_context("query", None, None)

    assert completion is None
