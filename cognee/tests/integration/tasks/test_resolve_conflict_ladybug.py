"""A persisted user decision changes retrieval without an LLM or re-embedding sources."""

import importlib
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.infrastructure.databases.provenance import make_source_ref_key
from cognee.infrastructure.databases.provenance.markers import mark_graph_provenance_if_empty
from cognee.infrastructure.databases.unified.capabilities import EngineCapability
from cognee.infrastructure.databases.unified.unified_store_engine import UnifiedStoreEngine
from cognee.modules.engine.models import Entity, FactConflict
from cognee.modules.engine.utils.generate_edge_object_id import generate_edge_object_id
from cognee.modules.graph.cognee_graph.CogneeGraphElements import Edge, Node
from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.fact_conflicts import is_rejected_fact
from cognee.modules.graph.utils.resolve_edges_to_text import resolve_edges_to_text
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.retrieval.graph_completion_retriever import GraphCompletionRetriever
from cognee.modules.retrieval.hybrid.entities import _conflict_explanations, _partition_neighborhood
from cognee.modules.retrieval.utils.conflict_context import attach_chunk_conflicts
from cognee.modules.retrieval.utils.resolved_context import (
    apply_fact_hit_resolutions,
    apply_graph_resolutions,
    read_user_resolutions,
    user_resolution_scope,
)
from cognee.tasks.memify.review_conflicts import read_facts, write_conflicts
from cognee.tasks.memify.review_conflicts.models import (
    AcceptedConflict,
    ConflictsToFinalize,
    ConflictsToWrite,
    ReviewScope,
)
from cognee.tasks.memify.review_conflicts.schema import ReviewResponse
from cognee.tests.integration.tasks.test_review_conflicts import RecordingVectors


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forget_selected, review_drops",
    # After the forget, the review either drops the decision itself or leaves it out of
    # its response; either way the decision retires.
    [(False, False), (True, True), (True, False)],
)
async def test_resolution_survives_real_graph_writes_and_overrides_old_vector_hit(
    tmp_path, monkeypatch, forget_selected, review_drops
):
    graph = LadybugAdapter(str(tmp_path / "graph"), kuzu_buffer_pool_size=128 * 1024 * 1024)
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
    try:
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
        old_hit = SimpleNamespace(
            id=str(EdgeType.id_for("Company has CEO Bob")),
            payload={"relationship_name": "Company has CEO Bob"},
        )
        assert (
            apply_fact_hit_resolutions([old_hit], resolutions)[0].payload["text"]
            == "Company has CEO Alice"
        )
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
            triplets = [
                Edge(Node(s), Node(t), attributes={**props, "relationship_name": rel})
                for s, t, rel, props in surviving
            ]
            context = await resolve_edges_to_text(
                apply_graph_resolutions(triplets, await read_user_resolutions(graph))
            )
            assert "Company has CEO Bob" in context
            assert "Company has CEO Alice" not in context
            assert not any(
                "Company has CEO Alice" in text
                for text in vector.points["EdgeType_relationship_name"].values()
            )

    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_deleting_every_document_behind_the_chosen_fact_retires_the_decision(
    tmp_path, monkeypatch
):
    """The decision stays while any document still supports the chosen fact."""
    graph = LadybugAdapter(str(tmp_path / "graph"), kuzu_buffer_pool_size=128 * 1024 * 1024)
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
    try:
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
    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_an_explanation_reaches_every_retrieval_path_and_outlives_review_until_its_facts_go(
    tmp_path, monkeypatch
):
    """Both facts stay valid and visible; the explanation is retrieved next to them."""
    graph = LadybugAdapter(str(tmp_path / "graph"), kuzu_buffer_pool_size=128 * 1024 * 1024)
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
    monkeypatch.setattr(storage, "get_unified_engine", engine)
    monkeypatch.setattr(write_conflicts, "get_unified_engine", engine)
    monkeypatch.setattr(methods, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(
        methods, "get_authorized_existing_datasets", AsyncMock(return_value=[dataset])
    )
    monkeypatch.setattr(methods, "set_database_global_context_variables", no_context)
    monkeypatch.setattr(methods, "record_operation", no_operation)
    monkeypatch.setattr(methods, "invalidate_sessions_for_deleted_data", AsyncMock(return_value={}))
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "get_edge_sources", AsyncMock(return_value=[]))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    monkeypatch.setattr(
        review, "get_llm_tokenizer", lambda: SimpleNamespace(count_tokens=lambda t: len(t.split()))
    )
    monkeypatch.setattr(review, "get_llm_token_ceiling", lambda: 16384)
    ctx = PipelineContext(dataset=dataset, data_item={})
    explanation = "The check failed first and passed after a ticket was attached."
    try:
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
            conflict.id, dataset_id=dataset.id, reason=explanation, user=user
        )
        assert (result.status, result.selected_fact_id) == ("resolved", None)
        assert {fact.status for fact in result.facts} == {"current"}
        # Both facts are still stored, and nothing about them is rejected.
        _, edges = await graph.get_neighborhood([str(company.id)], depth=1)
        results = [edge for edge in edges if edge[2] == "has_result"]
        assert len(results) == 2 and not any(is_rejected_fact(edge[3]) for edge in results)
        assert await read_user_resolutions(graph) == []

        # Passage retrieval annotates the cited chunk with the explanation.
        passages = [{"id": chunks[0], "text": "The check failed."}]
        await attach_chunk_conflicts(passages, graph_engine=graph)
        assert explanation in passages[0]["conflicts"][0]
        assert "resolved_facts" not in passages[0]
        # Entity retrieval lists it among the subject's conflict explanations.
        nodes, edges = await graph.get_neighborhood([str(company.id)], depth=1)
        connections = _partition_neighborhood([str(company.id)], nodes, edges)[str(company.id)]
        assert any(explanation in text for text in _conflict_explanations(connections))
        # Graph retrieval finds it as an indexed edge text, and drops neither fact.
        assert any(explanation in t for t in vector.points["EdgeType_relationship_name"].values())
        triplets = [
            Edge(Node(s), Node(t), attributes={**props, "relationship_name": rel})
            for s, t, rel, props in results
        ]
        context = await resolve_edges_to_text(apply_graph_resolutions(triplets, []))
        assert "Pull request check failed" in context and "Pull request check passed" in context
        # The retriever states it next to the facts even when no chunk and no conflict edge
        # was retrieved, as for a keep-one decision.
        retriever = GraphCompletionRetriever()
        retriever._unified_engine = unified
        async with user_resolution_scope():
            rendered = await retriever.resolve_edges_to_text(triplets)
        assert "## Fact conflicts" in rendered and explanation in rendered

        async def review_drops_every_conflict(prompt, system_prompt):
            labels = [
                label
                for label, node_id in prompt.node_labels.items()
                if node_id in prompt.shown_facts
            ]
            return ReviewResponse(reviewed=labels, drop=list(prompt.conflict_labels))

        monkeypatch.setattr(review, "_ask_llm", review_drops_every_conflict)
        scope = await read_facts.read_entity_facts(None, entity_ids=[str(company.id)], ctx=ctx)
        async for batch in review.review_entities(scope, [], []):
            await write_conflicts.write_conflicts([batch], ctx)
        kept, _ = await graph.get_filtered_graph_data([{"type": ["FactConflict"]}])
        assert len(kept) == 1
        assert kept[0][1]["resolution_source"] == "user" and kept[0][1]["status"] == "resolved"
        assert explanation in kept[0][1]["text"]

        # The decision stands while any fact it covers exists, and goes with the last one.
        await unified.delete_by_document(str(dataset.id), str(documents[failed.name]))
        assert await methods.retire_forgotten_decisions(dataset, user) == set()
        await unified.delete_by_document(str(dataset.id), str(documents[passed.name]))
        assert await methods.retire_forgotten_decisions(dataset, user) == {str(conflict.id)}
        remaining, _ = await graph.get_filtered_graph_data([{"type": ["FactConflict"]}])
        assert remaining == []
    finally:
        await graph.close()
