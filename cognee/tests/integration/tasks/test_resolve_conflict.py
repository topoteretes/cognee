"""A persisted user decision changes retrieval without an LLM or re-embedding sources, on
Ladybug and on the Postgres graph adapter."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
import pytest_asyncio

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
from cognee.modules.retrieval import graph_completion_retriever as graph_completion
from cognee.modules.retrieval.graph_completion_retriever import GraphCompletionRetriever
from cognee.modules.retrieval.hybrid.context import format_hybrid_context
from cognee.modules.retrieval.hybrid.entities import _conflict_explanations, _partition_neighborhood
from cognee.modules.retrieval.hybrid.facts import fact_candidates, select_facts
from cognee.modules.retrieval.utils.conflict_context import attach_chunk_conflicts
from cognee.modules.retrieval.utils.resolved_context import (
    apply_graph_resolutions,
    attach_fact_explanations,
    drop_rejected_facts,
    read_user_explanations,
    read_user_resolutions,
    user_resolution_scope,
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


@pytest_asyncio.fixture
async def explained(conflict_graph, monkeypatch):
    """Two true facts about one pull request, in conflict, resolved with an explanation."""
    graph = conflict_graph
    vector = RecordingVectors()
    unified = UnifiedStoreEngine(
        graph_engine=graph,
        vector_engine=vector,
        capabilities=EngineCapability.GRAPH | EngineCapability.VECTOR,
    )
    storage = importlib.import_module("cognee.tasks.storage.add_data_points")
    methods = importlib.import_module("cognee.modules.conflicts.methods")
    review = importlib.import_module("cognee.tasks.memify.review_conflicts.review_entities")

    async def engine():
        return unified

    @asynccontextmanager
    async def no_context(*args):
        yield

    @asynccontextmanager
    async def no_operation(*args, **kwargs):
        yield SimpleNamespace(set_user=lambda user: None, set_dataset=lambda dataset: None)

    dataset = SimpleNamespace(id=uuid4(), owner_id=uuid4())
    user = SimpleNamespace(id=uuid4())
    monkeypatch.setattr(methods, "EXPLANATIONS_WRITABLE", True)  # The release that writes them.
    monkeypatch.setattr(storage, "get_unified_engine", engine)
    monkeypatch.setattr(write_conflicts, "get_unified_engine", engine)
    monkeypatch.setattr(graph_completion, "get_unified_engine", engine)
    monkeypatch.setattr(methods, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(
        methods, "get_authorized_existing_datasets", AsyncMock(return_value=[dataset])
    )
    monkeypatch.setattr(methods, "set_database_global_context_variables", no_context)
    monkeypatch.setattr(methods, "record_operation", no_operation)
    monkeypatch.setattr(methods, "invalidate_sessions_for_deleted_data", AsyncMock(return_value={}))
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    monkeypatch.setattr(
        review, "get_llm_tokenizer", lambda: SimpleNamespace(count_tokens=lambda t: len(t.split()))
    )
    monkeypatch.setattr(review, "get_llm_token_ceiling", lambda: 16384)
    ctx = PipelineContext(dataset=dataset, data_item={})
    explanation = "The check failed first and passed after a ticket was attached."
    await mark_graph_provenance_if_empty(graph)
    company, failed, passed = [
        Entity(name=n, description=n) for n in ["Pull request", "check failed", "check passed"]
    ]
    facts, documents, chunks, records = {}, {}, [], []
    for value in (failed, passed):
        chunk = Entity(name=f"Source of {value.name}", description=value.name)
        chunks.append(str(chunk.id))
        documents[value.name] = uuid4()
        owner = make_source_ref_key(dataset.id, documents[value.name])
        await graph.add_nodes([company, value, chunk], source_ref_key=owner)
        fid = str(generate_edge_object_id(str(company.id), str(value.id), "has_result"))
        properties = {"edge_object_id": fid, "edge_text": f"Pull request {value.name}"}
        facts[fid] = {
            "id": fid,
            "source": str(company.id),
            "target": str(value.id),
            "relationship": "has_result",
            "properties": properties,
            "effective_date": None,
            "sources": [{"chunk_id": str(chunk.id), "document": "Log", "effective_date": None}],
        }
        await graph.add_edges(
            [(str(company.id), str(value.id), "has_result", properties)], source_ref_key=owner
        )
        records.append(
            SimpleNamespace(
                edge_id=UUID(fid),
                chunk_id=chunk.id,
                data_id=documents[value.name],
                document_name="Log",
                external_metadata={},
                observed_at=None,
            )
        )

    async def edge_sources(dataset_id, edge_ids):
        return [record for record in records if record.edge_id in set(edge_ids)]

    monkeypatch.setattr(read_facts, "get_edge_sources", edge_sources)
    conflict = FactConflict(
        dataset_id=str(dataset.id),
        about_id=str(company.id),
        attribute="has_result",
        kind="fixed",
        status="unresolved",
        text="The pull request has two different results.",
        values=[str(failed.id), str(passed.id)],
        sources=chunks,
    )
    reviewed = AcceptedConflict(conflict, dict.fromkeys(facts, "conflicting"))
    scope = ReviewScope(str(dataset.id), {}, facts)
    await write_conflicts.write_conflicts(
        [ConflictsToWrite(scope, [reviewed], shown_fact_ids=set(facts))], ctx
    )
    await write_conflicts.write_conflicts([ConflictsToFinalize([reviewed])], ctx)
    result = await methods.resolve_conflict(
        conflict.id,
        dataset_id=dataset.id,
        explanation=explanation,
        fact_ids=[UUID(fact_id) for fact_id in facts],
        user=user,
    )

    async def fact_edges():
        _, edges = await graph.get_neighborhood([str(company.id)], depth=1)
        return [edge for edge in edges if edge[2] == "has_result"]

    yield SimpleNamespace(
        graph=graph,
        vector=vector,
        unified=unified,
        methods=methods,
        review=review,
        dataset=dataset,
        user=user,
        ctx=ctx,
        company=company,
        documents={"failed": documents[failed.name], "passed": documents[passed.name]},
        chunks=chunks,
        conflict=conflict,
        explanation=explanation,
        result=result,
        fact_edges=fact_edges,
    )


@pytest.mark.asyncio
async def test_an_explanation_closes_the_conflict_and_leaves_both_facts_stored_and_unrejected(
    explained,
):
    assert (explained.result.status, explained.result.selected_fact_id) == ("resolved", None)
    assert {fact.status for fact in explained.result.facts} == {"current"}
    edges = await explained.fact_edges()
    assert len(edges) == 2 and not any(is_rejected_fact(edge[3]) for edge in edges)
    # Nothing is rejected, so there is no choice for retrieval to overlay.
    assert await read_user_resolutions(explained.graph) == []
    # Edges are not embedded: the explanation did not reach the vector store as one.
    assert "EdgeType_relationship_name" not in explained.vector.points


@pytest.mark.asyncio
async def test_passage_retrieval_annotates_a_cited_chunk_with_the_explanation(explained):
    passages = [{"id": explained.chunks[0], "text": "The check failed."}]
    await attach_chunk_conflicts(passages, graph_engine=explained.graph)
    assert explained.explanation in passages[0]["conflicts"][0]
    assert "resolved_facts" not in passages[0]


@pytest.mark.asyncio
async def test_the_hybrid_entity_helpers_list_the_explanation_for_its_subject(explained):
    subject = str(explained.company.id)
    nodes, edges = await explained.graph.get_neighborhood([subject], depth=1)
    partitioned, _ = _partition_neighborhood([subject], nodes, edges)
    connections = partitioned[subject]
    assert any(explained.explanation in text for text in _conflict_explanations(connections))


@pytest.mark.asyncio
async def test_hybrid_context_states_the_explanation_when_only_the_covered_claim_is_retrieved(
    explained,
):
    """No entity, chunk or conflict beside it: one covered claim is the only fact candidate."""
    explanations = await read_user_explanations(explained.graph)
    assert [item["text"] for item in explanations] == [explained.result.text]
    claim = "Pull request check failed"
    fact_id = next(
        edge[3]["edge_object_id"]
        for edge in await explained.fact_edges()
        if edge[3]["edge_text"] == claim
    )
    assert fact_id in explanations[0]["kept_fact_ids"]
    bullet = {"edge_type_id": str(EdgeType.id_for(claim)), "edge_object_id": fact_id, "text": claim}
    facts = select_facts(
        fact_candidates(attach_fact_explanations([bullet], explanations)), set(), 5
    )
    context = format_hybrid_context("", {"facts": facts})
    assert f"- {claim}" in context and explained.explanation in context
    assert context.count("## Fact conflicts") == 1


@pytest.mark.asyncio
async def test_graph_completion_context_states_the_explanation_next_to_both_facts(
    explained, monkeypatch
):
    """From retrieval to the context the LLM reads, with no chunk and no conflict edge."""
    triplets = _to_triplets(await explained.fact_edges())
    retriever = GraphCompletionRetriever()
    monkeypatch.setattr(retriever, "_use_session_cache", lambda: False)
    monkeypatch.setattr(retriever, "get_triplets", AsyncMock(return_value=triplets))
    async with user_resolution_scope():  # One search, as run_session_aware_completion opens it.
        retrieved = await retriever.get_retrieved_objects(query="Did the check pass?")
        context = await retriever.get_context_from_objects(
            query="Did the check pass?", retrieved_objects=retrieved
        )
    assert len(retrieved) == 2
    assert "Pull request check failed" in context and "Pull request check passed" in context
    assert "## Fact conflicts" in context and explained.explanation in context


@pytest.mark.asyncio
async def test_an_explanation_outlives_a_review_that_drops_it_and_goes_with_its_last_fact(
    explained, monkeypatch
):
    graph, methods, review = explained.graph, explained.methods, explained.review

    async def review_drops_every_conflict(prompt, system_prompt):
        labels = [
            label for label, node_id in prompt.node_labels.items() if node_id in prompt.shown_facts
        ]
        return ReviewResponse(reviewed=labels, drop=list(prompt.conflict_labels))

    monkeypatch.setattr(review, "_ask_llm", review_drops_every_conflict)
    scope = await read_facts.read_entity_facts(
        None, entity_ids=[str(explained.company.id)], ctx=explained.ctx
    )
    async for batch in review.review_entities(scope, [], []):
        await write_conflicts.write_conflicts([batch], explained.ctx)
    kept, _ = await graph.get_filtered_graph_data([{"type": ["FactConflict"]}])
    assert len(kept) == 1
    assert kept[0][1]["resolution_source"] == "user" and kept[0][1]["status"] == "resolved"
    assert explained.explanation in kept[0][1]["text"]

    # The decision stands while any fact it covers exists, and goes with the last one.
    dataset_id = str(explained.dataset.id)
    await explained.unified.delete_by_document(dataset_id, str(explained.documents["failed"]))
    assert await methods.retire_forgotten_decisions(explained.dataset, explained.user) == set()
    await explained.unified.delete_by_document(dataset_id, str(explained.documents["passed"]))
    assert await methods.retire_forgotten_decisions(explained.dataset, explained.user) == {
        str(explained.conflict.id)
    }
    remaining, _ = await graph.get_filtered_graph_data([{"type": ["FactConflict"]}])
    assert remaining == []
