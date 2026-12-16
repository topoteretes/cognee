"""Conflict review with relational rollback and chunk evidence on SQLite.

A graph that held data before its first provenance-aware write (one created before
cognee 1.5), or a backend without ``set_graph_metadata`` (Turso), keeps its
rollback provenance in the relational ``nodes`` / ``edges`` tables. The conflict review's
writes go through ``add_data_points`` into those tables too. Offline: the LLM and the
embeddings are the journeys' deterministic mocks.
"""

import os
import re
from unittest.mock import patch

import pytest
import pytest_asyncio
from sqlalchemy import func, select

import cognee
from cognee.base_config import get_base_config
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine
from cognee.infrastructure.databases.vector.embeddings.config import get_embedding_config
from cognee.infrastructure.llm.config import get_llm_config
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.modules.engine.models import Entity
from cognee.modules.engine.operations.setup import setup as create_databases
from cognee.modules.graph.models import Edge
from cognee.modules.graph.utils.fact_conflicts import (
    CONFLICT_ABOUT,
    CONFLICT_CITES,
    CONFLICT_VALUE,
)
from cognee.modules.provenance.edge_evidence import ProvenanceEdgeEvidence
from cognee.tasks.memify.review_conflicts.schema import ReportedConflict, ReviewResponse
from cognee.tests.journeys import mock_ai


def version_graph(version: str) -> dict:
    """One document's graph: the timer and the RotorHazard version it runs."""
    value = f"RotorHazard {version}"
    return {
        "nodes": [
            {"id": "rh1", "name": "rh1", "type": "RaceTimer", "description": "Race timer"},
            {"id": value, "name": value, "type": "SoftwareVersion", "description": value},
        ],
        "edges": [
            {"source_node_id": "rh1", "target_node_id": value, "relationship_name": "runs_version"}
        ],
    }


DATASET = "conflict_trial"
VERSIONS = {"rh1 timer": "4.4.0", "rh1 timer upgrade": "4.5.0"}
DOCUMENTS = {
    title: f"Title: {title}\n\nrh1 (Raspberry Pi 5 race timer) runs RotorHazard {version}."
    for title, version in VERSIONS.items()
}
MOCK_GRAPHS = {
    title: {"knowledge_graph": version_graph(version)} for title, version in VERSIONS.items()
}
# Review prompt lines: "Subject [n1] rh1 (types: ...)" and "[r1] n1 --runs_version--> n2 | ...".
SUBJECT_LABEL = re.compile(r"^Subject \[(n\d+)\]", re.MULTILINE)
CLAIM_LINE = re.compile(r"\[(r\d+)\] (n\d+) --\S+--> (n\d+)")


@pytest_asyncio.fixture
async def ledger_env(tmp_path):
    """Fresh roots under tmp_path, one graph shared by every dataset, mocked AI calls."""
    with patch.dict(os.environ, {"ENABLE_BACKEND_ACCESS_CONTROL": "false"}):
        mock_ai.install_all(MOCK_GRAPHS)
        install_mock_review()
        clear_config_caches()
        previous_roots = await use_fresh_roots(tmp_path)
        try:
            yield
        finally:
            await restore_roots(previous_roots)
            mock_ai.uninstall_all()
    clear_config_caches()


async def use_fresh_roots(tmp_path) -> tuple[str, str]:
    """Point cognee at empty data and system roots; return the previous ones."""
    base_config = get_base_config()
    previous_roots = (base_config.data_root_directory, base_config.system_root_directory)
    cognee.config.data_root_directory(str(tmp_path / "data"))
    cognee.config.system_root_directory(str(tmp_path / "system"))
    clear_engine_caches()
    await prune_everything()
    await create_databases()
    return previous_roots


async def restore_roots(previous_roots: tuple[str, str]) -> None:
    """Wipe the temporary stores and point cognee back at the previous roots."""
    await prune_everything()
    cognee.config.data_root_directory(previous_roots[0])
    cognee.config.system_root_directory(previous_roots[1])
    clear_engine_caches()


async def prune_everything() -> None:
    """Delete the data and the system databases through the engines open on the roots."""
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)


def clear_engine_caches() -> None:
    """Forget engines opened on earlier roots, as the journeys do between tests."""
    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()


def clear_config_caches() -> None:
    """Re-read LLM and embedding settings: both are cached at import, before the mock keys."""
    get_llm_config.cache_clear()
    get_embedding_config.cache_clear()


async def seed_graph_before_first_cognify() -> None:
    """Give the graph data before cognee first writes to it, as a pre-1.5 store has.

    A graph that is not empty is never marked graph-provenance, so every later write
    keeps recording its provenance in the relational ledger.
    """
    graph_engine = await get_graph_engine()
    await graph_engine.add_nodes([Entity(name="Pre-1.5 entity", description="Seed")])


async def cognify_conflicting_documents() -> None:
    """Add the two documents that give rh1 different versions, then build the graph."""
    await cognee.add(list(DOCUMENTS.values()), dataset_name=DATASET)
    await cognee.cognify(datasets=[DATASET])


def find_stage(result, name: str):
    """The named stage's result; on a failed assertion pytest shows its reason and error."""
    return next(stage for stage in result.stages if stage.stage == name)


async def count_ledger_edges(relationship_names: list[str]) -> dict[str, int]:
    """Rows per relationship name in the relational ledger's ``edges`` table."""
    async with get_relational_engine().get_async_session() as session:
        rows = await session.execute(
            select(Edge.relationship_name, func.count())
            .where(Edge.relationship_name.in_(relationship_names))
            .group_by(Edge.relationship_name)
        )
        return dict(rows.all())


def install_mock_review() -> None:
    """Answer conflict review calls; every other call goes to the installed mock."""
    answer_other_calls = LLMGateway.acreate_structured_output

    async def acreate(text_input, system_prompt, response_model, **kwargs):
        if response_model is ReviewResponse:
            return conflicting_review(text_input)
        return await answer_other_calls(text_input, system_prompt, response_model, **kwargs)

    LLMGateway.acreate_structured_output = staticmethod(acreate)


def conflicting_review(prompt: str) -> ReviewResponse:
    """Report each subject's claims as one fixed conflict, read from the prompt's labels."""
    subjects = SUBJECT_LABEL.findall(prompt)
    claims = CLAIM_LINE.findall(prompt)
    return ReviewResponse(
        reviewed=subjects,
        conflicts=[
            ReportedConflict(
                about=subject,
                attribute="runs_version",
                kind="fixed",
                text="rh1 is reported with two RotorHazard versions.",
                conflicting=[label for label, *ends in claims if subject in ends],
            )
            for subject in subjects
        ],
    )


@pytest.mark.asyncio
async def test_review_conflicts_records_conflict_edges_in_the_ledger(ledger_env):
    await seed_graph_before_first_cognify()
    await cognify_conflicting_documents()

    result = await cognee.improve(dataset=DATASET, review_conflicts=True)

    assert find_stage(result, "review_conflicts").status == "completed"
    assert await count_ledger_edges([CONFLICT_ABOUT, CONFLICT_VALUE, CONFLICT_CITES]) == {
        CONFLICT_ABOUT: 1,
        CONFLICT_VALUE: 2,
        CONFLICT_CITES: 2,
    }


@pytest.mark.asyncio
async def test_review_cites_only_current_chunks_after_incremental_update(ledger_env):
    """CLO-2078: another document keeps the old fact alive after its summary changes."""
    original = DOCUMENTS["rh1 timer"] + " Session summary."
    updated = DOCUMENTS["rh1 timer upgrade"] + " Session summary."
    summary = await cognee.add(original, dataset_name=DATASET, node_set=["session_summaries"])
    await cognify_conflicting_documents()

    change = await cognee.update(
        data_id=summary.data_ids[0], data=updated, dataset_id=summary.dataset_id
    )
    assert change["status"] == "incremental"
    assert change["deleted_chunks"] == change["added_chunks"] == 1

    result = await cognee.improve(
        dataset=DATASET, review_conflicts=True, build_global_context_index=False
    )
    review = find_stage(result, "review_conflicts")
    assert review.status == "completed", review.error

    graph = await get_graph_engine()
    nodes, edges = await graph.get_graph_data()
    chunks = {props["text"]: str(uid) for uid, props in nodes if props["type"] == "DocumentChunk"}
    assert set(chunks) == {*DOCUMENTS.values(), updated}
    assert {str(target) for _, target, rel, *_ in edges if rel == CONFLICT_CITES} == set(
        chunks.values()
    )
    async with get_relational_engine().get_async_session() as session:
        evidence = await session.scalars(
            select(ProvenanceEdgeEvidence.chunk_id).where(
                ProvenanceEdgeEvidence.dataset_id == summary.dataset_id,
                ProvenanceEdgeEvidence.data_id == summary.data_ids[0],
            )
        )
        assert {str(chunk_id) for chunk_id in evidence} == {chunks[updated]}


@pytest.mark.asyncio
async def test_memory_only_forget_that_cannot_delete_evidence_fails_instead_of_review(
    ledger_env,
):
    """F8 of CLO-2078: a memory-only forget keeps the Data row, so evidence it fails to
    delete stays readable. The forget must fail and be retried; a forget that reports
    success leaves every later review citing a chunk that is gone."""
    from cognee.modules.provenance.edge_evidence import cleanup

    summary = await cognee.add(
        DOCUMENTS["rh1 timer"] + " Session summary.",
        dataset_name=DATASET,
        node_set=["session_summaries"],
    )
    await cognify_conflicting_documents()

    def relational_down(*args, **kwargs):
        raise RuntimeError("relational database is down")

    with (
        patch.object(cleanup, "evidence_delete_statement", relational_down),
        pytest.raises(RuntimeError),
    ):
        await cognee.forget(
            dataset_id=summary.dataset_id, data_id=summary.data_ids[0], memory_only=True
        )

    await cognee.forget(
        dataset_id=summary.dataset_id, data_id=summary.data_ids[0], memory_only=True
    )
    result = await cognee.improve(
        dataset=DATASET, review_conflicts=True, build_global_context_index=False
    )
    review = find_stage(result, "review_conflicts")
    assert review.status == "completed", review.error


@pytest.mark.asyncio
async def test_deleting_a_document_whose_fact_backs_a_user_decision_completes(ledger_env):
    """CLO-2078 review: the delete re-reads user decisions before the Data row goes, and
    review refuses evidence citing a chunk the graph delete removed. A document sharing
    the chosen fact with another one used to fail that delete and every retry."""
    summary = await cognee.add(
        DOCUMENTS["rh1 timer"] + " Session summary.",
        dataset_name=DATASET,
        node_set=["session_summaries"],
    )
    await cognify_conflicting_documents()
    result = await cognee.improve(
        dataset=DATASET, review_conflicts=True, build_global_context_index=False
    )
    review = find_stage(result, "review_conflicts")
    assert review.status == "completed", review.error

    [conflict] = await cognee.list_conflicts(summary.dataset_id)
    chosen = next(fact for fact in conflict.facts if "4.4.0" in fact.text)
    await cognee.resolve_conflict(
        conflict.id, dataset_id=summary.dataset_id, selected_fact_id=chosen.id
    )

    receipt = await cognee.datasets.delete_data(summary.dataset_id, summary.data_ids[0])

    assert receipt["status"] == "success"
    [kept] = await cognee.list_conflicts(summary.dataset_id)
    assert (kept.resolution_source, kept.selected_fact_id) == ("user", chosen.id)
