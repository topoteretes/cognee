"""Which entities a review run covers, how they are cut into batches, and what a batch reads."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.provenance.edge_evidence.lookup import EdgeEvidenceRecord, EntityEvidence
from cognee.tasks.memify.review_conflicts import plan_review, read_facts
from cognee.tasks.memify.review_conflicts.models import AcceptedConflict, ConflictsToFinalize
from cognee.tasks.memify.review_conflicts.select_review_facts import (
    find_fact_comparisons,
    select_section_facts,
    select_subject_ids,
)
from cognee.tests.unit.tasks.memify.review_conflicts.test_read_facts import (
    Graph,
    answer_for_requested_edges,
    conflict,
)


@pytest.fixture
def setup(monkeypatch):
    graph = Graph()
    dataset_id = str(uuid4())
    monkeypatch.setattr(plan_review, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    monkeypatch.setattr(read_facts, "get_edge_sources", AsyncMock(return_value=[]))
    evidence = SimpleNamespace(rows={}, linked={})

    async def get_entity_evidence(asked_dataset_id, entity_ids=None):
        assert asked_dataset_id == UUID(dataset_id)
        if entity_ids is None:
            return EntityEvidence(dict(evidence.rows), dict(evidence.linked))
        wanted = set(entity_ids)
        return EntityEvidence(
            {node: count for node, count in evidence.rows.items() if node in wanted},
            {
                node: others & wanted
                for node, others in evidence.linked.items()
                if node in wanted and others & wanted
            },
        )

    monkeypatch.setattr(plan_review, "get_entity_evidence", get_entity_evidence)
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id))
    return SimpleNamespace(graph=graph, dataset_id=dataset_id, ctx=ctx, evidence=evidence)


def link(evidence, first, second):
    evidence.linked.setdefault(first, set()).add(second)
    evidence.linked.setdefault(second, set()).add(first)


# --- ordering and packing ---------------------------------------------------


def test_linked_entities_follow_each_other_in_the_same_order_every_time():
    linked = {"a": {"m"}, "m": {"a", "z"}, "z": {"m"}, "b": {"outside the run"}}
    # a pulls in m, which pulls in z, before b and c get their turn.
    for ids in ({"z", "m", "c", "b", "a"}, frozenset("abcmz")):
        assert plan_review._order_linked_together(ids, linked) == ["a", "m", "z", "b", "c"]


def test_batches_fill_to_the_row_limit_and_a_larger_entity_is_a_batch_alone():
    rows = {"a": 4, "b": 6, "c": 1, "hub": 500, "d": 3}
    assert plan_review._pack_batches(["a", "b", "c", "hub", "d", "no evidence"], rows, 10) == [
        ["a", "b"],  # 10 rows: full
        ["c"],  # the hub would overflow it
        ["hub"],  # never split: its conflicts are judged with all of its facts
        ["d", "no evidence"],
    ]


def test_entities_without_evidence_still_fill_a_batch():
    assert plan_review._pack_batches(list("abcdefg"), {}, 3) == [
        ["a", "b", "c"],
        ["d", "e", "f"],
        ["g"],
    ]


@pytest.mark.asyncio
async def test_the_batch_size_decides_how_many_batches_a_run_has_and_never_which_entities(setup):
    entities, _ = build_company_graph(setup)
    planned = {}
    for size in (1, 10, 30, 1_000_000):
        plan = await plan_review.plan_review([{}], evidence_rows_per_batch=size, ctx=setup.ctx)
        planned[size] = [batch.entity_ids for batch in plan.batches]
        assert sorted(entity for batch in planned[size] for entity in batch) == sorted(entities)

    assert len(planned[1]) == len(entities)  # one entity each
    assert len(planned[1]) > len(planned[10]) > len(planned[30]) > len(planned[1_000_000]) == 1
    # The order entities are reviewed in is the same at every size.
    orders = {
        tuple(entity for batch in batches for entity in batch) for batches in planned.values()
    }
    assert len(orders) == 1


# --- what a run selects ------------------------------------------------------


@pytest.mark.asyncio
async def test_first_review_plans_every_entity_evidence_names_and_every_conflict_owner(setup):
    graph, evidence = setup.graph, setup.evidence
    acme, alice, owner = [graph.node(name) for name in ("Acme", "Alice", "Owner")]
    unnamed = graph.node("No document cites it")
    year = graph.node("2020", "Timestamp")
    chunk = graph.node("source", "DocumentChunk")
    evidence.rows.update({acme: 3, alice: 1, year: 1})
    link(evidence, acme, alice)
    link(evidence, acme, year)
    conflict(graph, setup.dataset_id, owner, [alice], [chunk])

    plan = await plan_review.plan_review([{}], evidence_rows_per_batch=1_000, ctx=setup.ctx)

    assert sorted(plan.batch_of) == sorted([acme, alice, year, owner])
    assert unnamed not in plan.batch_of  # it can form no group and no pair
    assert [batch.index for batch in plan.batches] == [0]
    # The Timestamp is a candidate until the batch is read; only entities are reviewed.
    scope = await plan.read_batch(plan.batches[0])
    assert sorted(scope.entities) == sorted([acme, alice, owner])


@pytest.mark.asyncio
async def test_moved_chunk_statements_select_the_canonical_once_and_keep_its_batch_weight(
    setup, monkeypatch
):
    graph, evidence = setup.graph, setup.evidence
    canonical, other = graph.node("Acme"), graph.node("Other")
    chunk = graph.node("statement", "DocumentChunk")
    old = str(uuid4())
    edge_id = graph.edge(chunk, canonical, "contains", edge_text="Acme employed 10 staff.")
    evidence.rows.update({old: 1, canonical: 1, other: 1})
    lookup = AsyncMock(return_value={str(edge_id): (chunk, old)})
    monkeypatch.setattr(plan_review, "get_evidence_endpoints", lookup)

    plan = await plan_review.plan_review(None, evidence_rows_per_batch=2, ctx=setup.ctx)

    lookup.assert_awaited_once_with(UUID(setup.dataset_id), [old])
    assert sorted(b.entity_ids for b in plan.batches) == sorted([[canonical], [other]])


@pytest.mark.asyncio
async def test_given_entities_are_planned_with_the_subjects_of_conflicts_to_repair(setup):
    graph, evidence = setup.graph, setup.evidence
    acme, alice, repaired = [graph.node(name) for name in ("Acme", "Alice", "Repaired")]
    untouched = graph.node("Untouched")
    chunk = graph.node("source", "DocumentChunk")
    evidence.rows.update({acme: 2, untouched: 9})
    pending = conflict(graph, setup.dataset_id, repaired, [alice], [chunk], write_pending=True)

    plan = await plan_review.plan_review(
        [{}], entity_ids=[acme], evidence_rows_per_batch=1_000, ctx=setup.ctx
    )

    assert sorted(plan.batch_of) == sorted([acme, repaired])
    assert plan.stored_conflicts.ids_to_review == [pending]
    assert plan.batches[0].conflict_ids_to_drop == []


@pytest.mark.asyncio
async def test_a_subject_to_repair_is_sized_and_ordered_by_its_evidence(setup):
    graph, evidence = setup.graph, setup.evidence
    acme, alice, hub, partner = [graph.node(name) for name in ("Acme", "Alice", "Hub", "Partner")]
    chunk = graph.node("source", "DocumentChunk")
    evidence.rows.update({acme: 2, alice: 1, hub: 500, partner: 1})
    link(evidence, hub, partner)
    conflict(graph, setup.dataset_id, hub, [alice], [chunk], write_pending=True)

    # The run names three entities; the hub joins it only as the subject of a repair.
    plan = await plan_review.plan_review(
        [{}], entity_ids=[acme, alice, partner], evidence_rows_per_batch=10, ctx=setup.ctx
    )

    # More rows name the hub than a batch holds, so it is a batch alone.
    assert plan.batches[plan.batch_of[hub]].entity_ids == [hub]
    # The claim that links it to an entity of the run keeps the two next to each other.
    ordered = [entity_id for batch in plan.batches for entity_id in batch.entity_ids]
    assert abs(ordered.index(hub) - ordered.index(partner)) == 1


@pytest.mark.asyncio
async def test_conflicts_of_deleted_subjects_go_to_the_first_batch_even_with_nothing_to_review(
    setup,
):
    graph = setup.graph
    chunk = graph.node("source", "DocumentChunk")
    orphan = conflict(graph, setup.dataset_id, str(uuid4()), [], [chunk])

    plan = await plan_review.plan_review(
        [{}], entity_ids=[], evidence_rows_per_batch=1_000, ctx=setup.ctx
    )

    assert [(batch.entity_ids, batch.conflict_ids_to_drop) for batch in plan.batches] == [
        ([], [orphan])
    ]
    scope = await plan.read_batch(plan.batches[0])
    assert scope.conflict_ids_to_drop == [orphan]
    assert list(scope.conflicts) == [orphan]  # the writer needs its stored node


@pytest.mark.asyncio
async def test_nothing_to_review_and_nothing_to_drop_plans_no_batch(setup):
    plan = await plan_review.plan_review(
        [{}], entity_ids=[], evidence_rows_per_batch=1_000, ctx=setup.ctx
    )
    assert plan.batches == []


@pytest.mark.asyncio
async def test_shared_graph_plans_only_this_datasets_entities(setup, monkeypatch):
    graph, evidence = setup.graph, setup.evidence
    ours, theirs = graph.node("Ours"), graph.node("Theirs")
    evidence.rows.update({ours: 1, theirs: 1})
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: False)
    monkeypatch.setattr(read_facts, "stores_provenance_in_graph", AsyncMock(return_value=True))
    graph.find_node_source_refs_by_dataset = AsyncMock(return_value=[ours])

    plan = await plan_review.plan_review([{}], evidence_rows_per_batch=1_000, ctx=setup.ctx)

    assert list(plan.batch_of) == [ours]
    assert plan.dataset_node_ids == {ours}


# --- batches read what one read does ----------------------------------------


def build_company_graph(setup, companies=9):
    """Companies that each name two CEOs in two documents, share values and state figures."""
    graph, evidence = setup.graph, setup.evidence
    person_type = graph.node("Person", "EntityType")
    people = [graph.node(f"Person {index}") for index in range(4)]
    for person in people:
        graph.edge(person, person_type, "is_a")
    records = []
    entities = list(people)
    for index in range(companies):
        company = graph.node(f"Company {index}")
        entities.append(company)
        for offset in (0, 1):
            person = people[(index + offset) % len(people)]
            chunk = graph.node(f"chunk {index}.{offset}", "DocumentChunk")
            claim = graph.edge(company, person, "has_ceo", edge_text=f"CEO claim {index}.{offset}")
            statement = graph.edge(
                chunk,
                company,
                "contains",
                edge_text=f"Document chunk mentions it: the company has {100 + offset} staff today",
            )
            data_id = uuid4()
            for edge_id in (claim, statement):
                records.append(EdgeEvidenceRecord(UUID(edge_id), data_id, UUID(chunk), 0, "doc"))
            evidence.rows[company] = evidence.rows.get(company, 0) + 2
            evidence.rows[person] = evidence.rows.get(person, 0) + 1
            link(evidence, company, person)
    return entities, records


def sections_by_subject(scope):
    comparisons = find_fact_comparisons(scope.facts, scope.nodes, scope.since)
    return {
        subject: select_section_facts(scope, comparisons, subject)
        for subject in select_subject_ids(scope, comparisons)
    }


@pytest.mark.asyncio
async def test_batches_together_read_what_one_read_of_every_entity_does(setup, monkeypatch):
    entities, records = build_company_graph(setup)
    monkeypatch.setattr(read_facts, "get_edge_sources", answer_for_requested_edges(records))

    whole = await read_facts.read_entity_facts([{}], entity_ids=None, ctx=setup.ctx)
    plan = await plan_review.plan_review([{}], evidence_rows_per_batch=6, ctx=setup.ctx)
    scopes = [await plan.read_batch(batch) for batch in plan.batches]

    assert len(scopes) > 3  # the run really is cut into batches
    assert sorted(entity for scope in scopes for entity in scope.entities) == sorted(
        whole.entities
    )  # each entity in exactly one batch
    assert sorted(whole.entities) == sorted(entities)
    batched_facts = {}
    for scope in scopes:
        for fact_id, fact in scope.facts.items():
            # A claim between entities of two batches is read by both, the same both times.
            assert batched_facts.setdefault(fact_id, fact) == fact
    assert batched_facts == whole.facts
    # Every subject gets the section it has when everything is read at once.
    batched_sections = {}
    for scope in scopes:
        batched_sections.update(sections_by_subject(scope))
    assert batched_sections == sections_by_subject(whole)
    assert batched_sections  # the graph does give subjects to compare


@pytest.mark.asyncio
async def test_a_batch_holds_only_its_own_entities_and_their_neighbours(setup):
    build_company_graph(setup)
    plan = await plan_review.plan_review([{}], evidence_rows_per_batch=6, ctx=setup.ctx)
    whole = await read_facts.read_entity_facts([{}], entity_ids=None, ctx=setup.ctx)

    for batch in plan.batches:
        scope = await plan.read_batch(batch)
        assert set(scope.entities) <= set(batch.entity_ids)
        assert len(scope.facts) < len(whole.facts)
        for fact in scope.facts.values():
            assert fact["source"] in scope.entities or fact["target"] in scope.entities


# --- what later batches see of earlier ones ---------------------------------


@pytest.mark.asyncio
async def test_a_finished_batch_leaves_its_conflicts_for_the_batches_after_it(setup):
    graph, evidence = setup.graph, setup.evidence
    acme, alice = graph.node("Acme"), graph.node("Alice")
    chunk = graph.node("source", "DocumentChunk")
    evidence.rows.update({acme: 1, alice: 1})
    dropped = conflict(graph, setup.dataset_id, acme, [alice], [chunk])
    plan = await plan_review.plan_review([{}], evidence_rows_per_batch=1_000, ctx=setup.ctx)
    scope = await plan.read_batch(plan.batches[0])

    written = SimpleNamespace(id="written-by-this-batch")
    scope.conflicts["written-by-this-batch"] = {"id": "written-by-this-batch", "about_id": acme}
    # Another batch's conflict, as this batch read it before that batch rewrote it.
    scope.conflicts["of-another-batch"] = {"id": "of-another-batch", "text": "stale"}
    plan.stored_conflicts.by_id["of-another-batch"] = {"id": "of-another-batch", "text": "new"}
    del scope.conflicts[dropped]  # the writer removes a dropped conflict from the scope

    plan.keep_conflict_changes(
        scope,
        ConflictsToFinalize(
            accepted_conflicts=[AcceptedConflict(written, {})], dropped_conflict_ids=[dropped]
        ),
    )

    assert plan.stored_conflicts.by_id["written-by-this-batch"]["about_id"] == acme
    assert dropped not in plan.stored_conflicts.by_id
    assert plan.stored_conflicts.by_id["of-another-batch"]["text"] == "new"
