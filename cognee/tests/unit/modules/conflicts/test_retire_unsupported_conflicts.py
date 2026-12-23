"""A delete retires conflict notes the remaining data no longer supports."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

methods = importlib.import_module("cognee.modules.conflicts.methods")

DATASET_ID = uuid4()
SUBJECT = str(uuid4())
ALICE = str(uuid4())
BOB = str(uuid4())
CONFLICT = str(uuid4())


def _conflict_props(**overrides):
    props = {
        "dataset_id": str(DATASET_ID),
        "about_id": SUBJECT,
        "values": [ALICE, BOB],
        "resolution_source": "review",
    }
    props.update(overrides)
    return props


def _entity(node_id):
    return {"id": node_id, "type": "Entity", "name": node_id}


async def _run(existing_nodes, props=None, facts=None):
    dataset, user = SimpleNamespace(id=DATASET_ID), SimpleNamespace(id=uuid4())
    graph = SimpleNamespace(
        get_filtered_graph_data=AsyncMock(
            return_value=([(CONFLICT, props or _conflict_props())], [])
        )
    )
    read_facts = AsyncMock(return_value=SimpleNamespace(facts=facts or {}))
    write = AsyncMock()
    with (
        patch.object(methods, "get_graph_engine", AsyncMock(return_value=graph)),
        patch.object(methods, "read_dataset_node_ids", AsyncMock(return_value=None)),
        patch.object(methods, "_read_nodes_or_raise", AsyncMock(return_value=existing_nodes)),
        patch.object(methods, "read_entity_facts", read_facts),
        patch.object(methods, "write_conflicts", write),
    ):
        retired = await methods.retire_forgotten_decisions(dataset, user)
    return retired, read_facts, write


@pytest.mark.asyncio
async def test_conflict_retired_when_subject_is_gone():
    retired, _, write = await _run([_entity(ALICE), _entity(BOB)])
    assert retired == {CONFLICT}
    assert write.await_count == 2


@pytest.mark.asyncio
async def test_conflict_retired_when_fewer_than_two_values_remain():
    retired, _, _ = await _run([_entity(SUBJECT), _entity(ALICE)])
    assert retired == {CONFLICT}


@pytest.mark.asyncio
async def test_user_explanation_kept_while_a_covered_fact_remains():
    # Alice's value node is gone, but Bob's covered fact stands, so the
    # explanation holds: the two-value rule does not apply to explanations.
    bob_fact = str(uuid4())
    props = _conflict_props(resolution_source="user", kept_fact_ids=[str(uuid4()), bob_fact])
    retired, _, write = await _run(
        [_entity(SUBJECT), _entity(BOB)], props=props, facts={bob_fact: {}}
    )
    assert retired == set()
    write.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_selected_fact_choice_retired_when_other_value_is_gone():
    # Bob's value node is gone, so the choice retires under the two-value rule
    # even though the selected fact itself still exists.
    alice_fact = str(uuid4())
    props = _conflict_props(resolution_source="user", selected_fact_id=alice_fact, kept_fact_ids=[])
    retired, _, _ = await _run(
        [_entity(SUBJECT), _entity(ALICE)], props=props, facts={alice_fact: {}}
    )
    assert retired == {CONFLICT}


@pytest.mark.asyncio
async def test_supported_conflict_kept_without_full_fact_read():
    retired, read_facts, write = await _run([_entity(SUBJECT), _entity(ALICE), _entity(BOB)])
    assert retired == set()
    read_facts.assert_not_awaited()
    write.assert_not_awaited()
