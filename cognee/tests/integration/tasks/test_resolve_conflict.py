"""A persisted user decision changes retrieval without an LLM or re-embedding sources, on
Ladybug and on the Postgres graph adapter."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.provenance import make_source_ref_key
from cognee.infrastructure.databases.provenance.markers import mark_graph_provenance_if_empty
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.unified_store_engine import UnifiedStoreEngine
from cognee.modules.engine.models import Entity, FactConflict
from cognee.modules.engine.utils.generate_edge_object_id import generate_edge_object_id
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.fact_conflicts import (
    is_conflict_edge,
    is_rejected_fact,
    read_conflict_marks,
)
from cognee.modules.graph.utils.resolve_edges_to_text import resolve_edges_to_text
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.retrieval.utils.conflict_context import attach_chunk_conflicts
from cognee.modules.retrieval.utils.resolved_context import (
    apply_graph_resolutions,
    drop_rejected_facts,
    read_user_resolutions,
)
from cognee.tasks.memify.consolidate_entities import plan_edge_repointing
from cognee.tasks.memify.review_conflicts import read_facts, write_conflicts
from cognee.tasks.memify.review_conflicts.models import (
    AcceptedConflict,
    ConflictsToFinalize,
    ConflictsToWrite,
    ReviewScope,
)
from cognee.tasks.memify.review_conflicts.schema import ReviewResponse
from cognee.tests.integration.tasks.test_review_conflicts import RecordingVectors


async def _read_fact_edges(graph, subject_id) -> dict[str, tuple]:
    """The ``has_ceo`` edges at a subject, by the edge id they read back with."""
    _, edges = await graph.get_neighborhood([str(subject_id)], depth=1)
    return {str(edge[3]["edge_object_id"]): edge for edge in edges if edge[2] == "has_ceo"}


def _to_triplets(edges) -> list[Edge]:
    """Graph edges as the triplets graph completion renders."""
    return [
        Edge(Node(str(source)), Node(str(target)), attributes={**props, "relationship_name": rel})
        for source, target, rel, props in edges
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forget_selected, review_drops",
    # After the forget, the review either drops the decision itself or leaves it out of
    # its response; either way the decision retires.
    [(False, False), (True, True), (True, False)],
)
async def test_resolution_survives_real_graph_writes_and_overrides_old_vector_hit(
    conflict_graph, monkeypatch, forget_selected, review_drops
):
    graph = conflict_graph
    vector = RecordingVectors()
    unified = UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=vector,
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )
    storage = importlib.import_module("cognee.tasks.storage.add_data_points")

    async def engine():
        return unified

    monkeypatch.setattr(storage, "get_unified_engine", engine)
    monkeypatch.setattr(write_conflicts, "get_unified_engine", engine)
    dataset = uuid4()
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset), data_item={})
    await mark_graph_provenance_if_empty(graph)
    company, alice, bob, chunk = [
        Entity(name=n, description=n) for n in ["Company", "Alice", "Bob", "Source"]
    ]
    facts = {}
    documents = {}
    source_chunks = []
    for value in (alice, bob):
        source_chunk = (
            chunk if value is alice else Entity(name="Other source", description="Other source")
        )
        source_chunks.append(str(source_chunk.id))
        data_id = uuid4()
        owner = make_source_ref_key(dataset, data_id)
        await graph.add_nodes([company, value, source_chunk], source_ref_key=owner)
        fid = str(generate_edge_object_id(str(company.id), str(value.id), "has_ceo"))
        facts[fid] = {
            "id": fid,
            "source": str(company.id),
            "target": str(value.id),
            "relationship": "has_ceo",
            "properties": {"edge_object_id": fid, "edge_text": f"Company has CEO {value.name}"},
            "effective_date": None,
            "sources": [
                {"chunk_id": str(source_chunk.id), "document": "Report", "effective_date": None}
            ],
        }
        f = facts[fid]
        documents[fid] = data_id
        await graph.add_edges(
            [(f["source"], f["target"], f["relationship"], f["properties"])],
            source_ref_key=owner,
        )
    winner, loser = facts
    conflict = FactConflict(
        dataset_id=str(dataset),
        about_id=str(company.id),
        attribute="has_ceo",
        kind="fixed",
        status="resolved",
        text="Resolved: Company has CEO Alice",
        values=[str(alice.id), str(bob.id)],
        sources=source_chunks,
        resolution_source="user",
        selected_fact_id=winner,
        selected_fact="Company has CEO Alice",
        rejected_fact_ids=[loser],
        rejected_fact_texts=["Company has CEO Bob"],
        resolved_by=str(uuid4()),
        resolved_at="2026-10-28T12:00:00+00:00",
    )
    scope = ReviewScope(str(dataset), {}, facts)
    accepted = AcceptedConflict(conflict, {winner: "current", loser: "superseded"})
    await write_conflicts.write_conflicts(
        [ConflictsToWrite(scope, [accepted], shown_fact_ids=set(facts))], ctx
    )
    await write_conflicts.write_conflicts([ConflictsToFinalize([accepted])], ctx)
    resolutions = await read_user_resolutions(graph)
    assert len(resolutions) == 1 and resolutions[0]["selected_fact_id"] == winner
    assert not resolutions[0]["write_pending"]
    assert (
        resolutions[0]["selected_fact"],
        resolutions[0]["rejected_fact_ids"],
        resolutions[0]["rejected_fact_texts"],
    ) == ("Company has CEO Alice", [loser], ["Company has CEO Bob"])
    # Both facts read back under the ids they were written with, each carrying the
    # decision's mark exactly.
    stored = await _read_fact_edges(graph, company.id)
    assert set(stored) == set(facts)
    for fid, status in ((winner, "current"), (loser, "superseded")):
        assert stored[fid][3]["conflict_marks"] == [
            {
                "conflict_id": str(conflict.id),
                "status": status,
                "resolution_source": "user",
                "dataset_id": str(dataset),
                "selected_fact": "Company has CEO Alice",
            }
        ]
    # Retrieval of both facts shows the selected one as the user's choice, without the other.
    context = await resolve_edges_to_text(
        apply_graph_resolutions(_to_triplets(stored.values()), resolutions)
    )
    assert "Company has CEO Alice" in context and "[accepted by user]" in context
    assert "Company has CEO Bob" not in context
    # A related-fact bullet of the rejected fact is dropped, found by its text.
    rejected_bullet = {
        "edge_type_id": str(EdgeType.id_for("Company has CEO Bob")),
        "text": "Company has CEO Bob",
    }
    other_bullet = {
        "edge_type_id": str(EdgeType.id_for("Company has a board")),
        "text": "Company has a board",
    }
    assert list(drop_rejected_facts([rejected_bullet, other_bullet], resolutions)) == [other_bullet]
    passage = "Company has CEO Bob. Revenue grew 20 percent."
    chunks = [{"id": str(chunk.id), "text": passage}]
    await attach_chunk_conflicts(chunks, graph_engine=graph)
    assert chunks[0]["text"] == passage
    assert chunks[0]["resolved_facts"] == {str(conflict.id): "Company has CEO Alice"}
    assert "Accepted by user: Company has CEO Alice" in chunks[0]["conflicts"][0]
    # Both source facts still exist for audit/history.
    _, edges = await graph.get_neighborhood([str(company.id)], depth=1)
    assert len([e for e in edges if e[2] == "has_ceo"]) == 2
    if forget_selected:
        # Use the same provenance deletion as forget(data_id=...), retaining the
        # shared subject and the other document's fact.
        await unified.delete_by_document(str(dataset), str(documents[winner]))
        monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
        monkeypatch.setattr(read_facts, "get_edge_sources", AsyncMock(return_value=[]))
        monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
        scope = await read_facts.read_entity_facts(None, entity_ids=[str(company.id)], ctx=ctx)
        assert winner not in scope.facts and loser in scope.facts
        review = importlib.import_module("cognee.tasks.memify.review_conflicts.review_entities")
        monkeypatch.setattr(
            review,
            "get_llm_tokenizer",
            lambda: SimpleNamespace(count_tokens=lambda text: len(text.split())),
        )
        monkeypatch.setattr(review, "get_llm_token_ceiling", lambda: 16384)

        async def review_subject(prompt, system_prompt):
            labels = [
                label
                for label, node_id in prompt.node_labels.items()
                if node_id in prompt.shown_facts
            ]
            drop = list(prompt.conflict_labels) if review_drops else []
            return ReviewResponse(reviewed=labels, drop=drop)

        monkeypatch.setattr(review, "_ask_llm", review_subject)
        async for batch in review.review_entities(scope, [], []):
            await write_conflicts.write_conflicts([batch], ctx)
        assert await read_user_resolutions(graph) == []
        _, edges = await graph.get_neighborhood([str(company.id)], depth=1)
        surviving = [e for e in edges if e[2] == "has_ceo"]
        assert len(surviving) == 1 and not is_rejected_fact(surviving[0][3])
        context = await resolve_edges_to_text(
            apply_graph_resolutions(_to_triplets(surviving), await read_user_resolutions(graph))
        )
        assert "Company has CEO Bob" in context
        assert "Company has CEO Alice" not in context
        # Edges are not embedded: no fact text reached the vector store.
        assert "EdgeType_relationship_name" not in vector.points


@pytest.mark.asyncio
async def test_deleting_every_document_behind_the_chosen_fact_retires_the_decision(
    conflict_graph, monkeypatch
):
    """The decision stays while any document still supports the chosen fact."""
    graph = conflict_graph
    unified = UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=RecordingVectors(),
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )
    storage = importlib.import_module("cognee.tasks.storage.add_data_points")
    methods = importlib.import_module("cognee.modules.conflicts.methods")

    async def engine():
        return unified

    monkeypatch.setattr(storage, "get_unified_engine", engine)
    monkeypatch.setattr(write_conflicts, "get_unified_engine", engine)
    monkeypatch.setattr(methods, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "get_edge_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    dataset = SimpleNamespace(id=uuid4())
    user = SimpleNamespace(id=uuid4())
    ctx = PipelineContext(dataset=dataset, data_item={})
    await mark_graph_provenance_if_empty(graph)
    company, alice, bob = [Entity(name=n, description=n) for n in ["Company", "Alice", "Bob"]]
    facts, documents = {}, {}
    # Alice's fact is stated by two documents, Bob's by one.
    for value, document_count in ((alice, 2), (bob, 1)):
        fid = str(generate_edge_object_id(str(company.id), str(value.id), "has_ceo"))
        properties = {"edge_object_id": fid, "edge_text": f"Company has CEO {value.name}"}
        facts[fid] = {
            "id": fid,
            "source": str(company.id),
            "target": str(value.id),
            "relationship": "has_ceo",
            "properties": properties,
            "effective_date": None,
            "sources": [],
        }
        documents[fid] = [uuid4() for _ in range(document_count)]
        for data_id in documents[fid]:
            owner = make_source_ref_key(dataset.id, data_id)
            await graph.add_nodes([company, value], source_ref_key=owner)
            await graph.add_edges(
                [(str(company.id), str(value.id), "has_ceo", properties)],
                source_ref_key=owner,
            )
    chosen, rejected = facts
    conflict = FactConflict(
        dataset_id=str(dataset.id),
        about_id=str(company.id),
        attribute="has_ceo",
        kind="fixed",
        status="resolved",
        text="Resolved by user: Company has CEO Alice",
        values=[str(alice.id), str(bob.id)],
        resolution_source="user",
        selected_fact_id=chosen,
        selected_fact="Company has CEO Alice",
        rejected_fact_ids=[rejected],
        rejected_fact_texts=["Company has CEO Bob"],
    )
    accepted = AcceptedConflict(conflict, {chosen: "current", rejected: "superseded"})
    scope = ReviewScope(str(dataset.id), {}, facts)
    await write_conflicts.write_conflicts(
        [ConflictsToWrite(scope, [accepted], shown_fact_ids=set(facts))], ctx
    )
    await write_conflicts.write_conflicts([ConflictsToFinalize([accepted])], ctx)

    first, second = documents[chosen]
    await unified.delete_by_document(str(dataset.id), str(first))
    assert await methods.retire_forgotten_decisions(dataset, user) == set()
    assert len(await read_user_resolutions(graph)) == 1

    await unified.delete_by_document(str(dataset.id), str(second))
    assert await methods.retire_forgotten_decisions(dataset, user) == {str(conflict.id)}
    assert await read_user_resolutions(graph) == []
    _, edges = await graph.get_neighborhood([str(company.id)], depth=1)
    remaining = [e for e in edges if e[2] == "has_ceo"]
    assert len(remaining) == 1 and not is_rejected_fact(remaining[0][3])
    # Nothing of the decision is left: no node, no link to it, no mark on the other fact.
    assert await graph.get_nodes([str(conflict.id)]) == []
    assert not [e for e in edges if is_conflict_edge(e[2])]
    assert remaining[0][3]["edge_object_id"] == rejected
    assert read_conflict_marks(remaining[0][3]) == []


@pytest.mark.asyncio
async def test_a_fact_moved_by_consolidation_is_decided_under_the_id_it_was_written_with(
    conflict_graph, monkeypatch
):
    """Consolidation moves a duplicate's fact onto the canonical entity with its
    properties, so the fact's edge id and its copy of the source end still name the
    duplicate. The graph keeps both as stored, and a decision is taken, stored and
    applied under that id."""
    graph = conflict_graph
    unified = UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=RecordingVectors(),
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )
    storage = importlib.import_module("cognee.tasks.storage.add_data_points")

    async def engine():
        return unified

    monkeypatch.setattr(storage, "get_unified_engine", engine)
    monkeypatch.setattr(write_conflicts, "get_unified_engine", engine)
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "get_edge_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    dataset = SimpleNamespace(id=uuid4())
    ctx = PipelineContext(dataset=dataset, data_item={})
    await mark_graph_provenance_if_empty(graph)
    company, duplicate, alice, bob = [
        Entity(name=n, description=n) for n in ["Company", "Company Inc", "Alice", "Bob"]
    ]
    company_id, duplicate_id, alice_id, bob_id = (
        str(node.id) for node in (company, duplicate, alice, bob)
    )
    owner = make_source_ref_key(dataset.id, uuid4())
    await graph.add_nodes([company, duplicate, alice, bob], source_ref_key=owner)
    chosen = str(generate_edge_object_id(company_id, alice_id, "has_ceo"))
    moved = str(generate_edge_object_id(duplicate_id, bob_id, "has_ceo"))
    duplicate_fact = {
        "edge_object_id": moved,
        "source_node_id": duplicate_id,
        "target_node_id": bob_id,
        "edge_text": "Company has CEO Bob",
    }
    await graph.add_edges(
        [
            (
                company_id,
                alice_id,
                "has_ceo",
                {"edge_object_id": chosen, "edge_text": "Company has CEO Alice"},
            ),
            *plan_edge_repointing(
                [(duplicate_id, bob_id, "has_ceo", duplicate_fact)], {duplicate_id: company_id}
            ),
        ],
        source_ref_key=owner,
    )
    await graph.delete_nodes([duplicate_id])

    scope = await read_facts.read_entity_facts(None, entity_ids=[company_id], ctx=ctx)
    assert set(scope.facts) == {chosen, moved}
    assert (scope.facts[moved]["source"], scope.facts[moved]["target"]) == (company_id, bob_id)
    conflict = FactConflict(
        dataset_id=str(dataset.id),
        about_id=company_id,
        attribute="has_ceo",
        kind="fixed",
        status="resolved",
        text="Resolved by user: Company has CEO Alice",
        values=[alice_id, bob_id],
        resolution_source="user",
        selected_fact_id=chosen,
        selected_fact="Company has CEO Alice",
        rejected_fact_ids=[moved],
        rejected_fact_texts=["Company has CEO Bob"],
    )
    accepted = AcceptedConflict(conflict, {chosen: "current", moved: "superseded"})
    await write_conflicts.write_conflicts(
        [ConflictsToWrite(scope, [accepted], shown_fact_ids=set(scope.facts))], ctx
    )
    await write_conflicts.write_conflicts([ConflictsToFinalize([accepted])], ctx)

    stored = await _read_fact_edges(graph, company_id)
    assert set(stored) == {chosen, moved}
    source, target, _, properties = stored[moved]
    assert (str(source), str(target)) == (company_id, bob_id)
    assert properties["source_node_id"] == duplicate_id
    assert is_rejected_fact(properties) and not is_rejected_fact(stored[chosen][3])
    resolutions = await read_user_resolutions(graph)
    assert [item["rejected_fact_ids"] for item in resolutions] == [[moved]]
    context = await resolve_edges_to_text(
        apply_graph_resolutions(_to_triplets(stored.values()), resolutions)
    )
    assert "Company has CEO Alice" in context and "Company has CEO Bob" not in context
