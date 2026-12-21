"""COGX 0.2 archives and the provider adapters on the receive path.

Their content records become OMP memories without ``rev`` and go through the
receiving rule like an OMP payload's, against the real revision store. The
sinks around it are the stand-ins of ``conftest.py``.
"""

import hashlib
from importlib import resources
from pathlib import Path

import pytest

from cognee.infrastructure.files.utils.get_data_file_path import get_data_file_path
from cognee.modules.memory_revisions.identity import revision_data_id
from cognee.modules.migration.cogx import external_data_id
from cognee.modules.migration.sources import (
    COGXArchiveSource,
    GraphitiSource,
    LettaSource,
    Mem0Source,
    open_archive_source,
)
from cognee.modules.migration.sources.langmem import LangMemSource

pytestmark = pytest.mark.asyncio

# A COGX 0.2 archive written once and kept as it is: two documents, one Mem0
# memory, two entities, one fact and one raw node.
FROZEN_ARCHIVE = Path(__file__).parent / "fixtures" / "cogx_0_2_archive"
STATUS_DOCUMENT = "0d6f8a51-6b0e-5c0b-9c5e-0f4f6f3f1a01"
ALICE_DOCUMENT = "1e7a9b62-7c1f-5d1c-8d6f-1a5a7a4a2b02"


def memory_outcomes(result) -> list[tuple]:
    return [(record.origin, record.outcome, record.reason) for record in result.receipt.records]


def summary_of(result) -> dict:
    (summary,) = [item for item in result.items if item.get("kind") == "migration_import"]
    return summary


async def test_a_frozen_0_2_archive_lands_its_content_as_memories(store, dataset_id):
    source = open_archive_source(FROZEN_ARCHIVE)
    assert isinstance(source, COGXArchiveSource)

    result = await store.run(source)

    assert memory_outcomes(result) == [
        ("source:cognee", "accepted", None),
        ("source:cognee", "accepted", None),
        ("source:mem0", "accepted", None),
    ]
    rows = await store.data_rows()
    revisions = await store.revisions()
    assert len(rows) == len(revisions) == 3
    by_external_id = {row.external_metadata["external_id"]: row for row in rows.values()}

    # The memory is named by the id the record had before 1.0; its Data row by
    # the revision it landed as.
    status = by_external_id[STATUS_DOCUMENT]
    identifier = str(external_data_id("cognee", STATUS_DOCUMENT))
    (revision,) = [row for row in revisions.values() if row.identifier == identifier]
    assert revision.origin == "source:cognee"
    assert revision.is_head and revision.landed
    assert status.id == revision_data_id(dataset_id, "source:cognee", identifier, revision.rev)
    assert status.label == "Status updates"
    assert status.node_set == '["import:cognee", "planning"]'

    # Known contributor kinds are provenance; the rest stay beside it.
    assert revision.envelope["provenance"] == [
        {
            "id": "user:ana",
            "kind": "human",
            "contribution": "authored",
            "at": "2026-10-19T09:00:00Z",
        }
    ]
    assert revision.envelope["cognee.contributors"] == [
        {"role": "system", "actor": "pipeline:cognify", "kind": "unknown"}
    ]
    assert revision.envelope["cognee.external_id"] == STATUS_DOCUMENT
    assert revision.envelope["cognee.semantic_kind"] == "fact"
    # The record's 0.2 checksum is wrong on purpose: it is not verified.
    assert revision.checksum is None

    # A body is stored byte for byte.
    alice = by_external_id[ALICE_DOCUMENT]
    stored = Path(get_data_file_path(alice.original_data_location)).read_bytes()
    assert stored == b"Alice works at Anthropic.\r\nShe joined in 2024."

    assert by_external_id["mem-7"].external_metadata["mem0_metadata"] == {"topic": "food"}
    assert store.cognify_calls == []


async def test_a_0_2_archive_keeps_its_graph_records_unattributed(store):
    result = await store.run(open_archive_source(FROZEN_ARCHIVE))

    nodes = [node for flush in store.graph_flushes for node in flush.nodes]
    edges = [edge for flush in store.graph_flushes for edge in flush.edges]
    assert sorted(type(node).__name__ for node in nodes) == [
        "Entity",
        "Entity",
        "EntityType",
        "TextSummary",
    ]
    assert [edge[2] for edge in edges] == ["works_at"]
    # A 0.2 graph record names no memory: everything belongs to the import.
    assert all(flush.owner_map is None for flush in store.graph_flushes)

    summary = summary_of(result)
    assert summary["record_counts"] == {
        "document": 2,
        "entity": 2,
        "fact": 1,
        "memory": 1,
        "raw_node": 1,
    }
    assert summary["outcome_counts"] == {"memory.accepted": 3}
    assert (summary["graph_nodes"], summary["graph_edges"]) == (4, 1)
    assert result.items_processed == 3 + 4


async def test_importing_a_0_2_archive_again_changes_nothing(store):
    await store.run(open_archive_source(FROZEN_ARCHIVE))
    rows_before = set(await store.data_rows())
    store.add_calls.clear()

    again = await store.run(open_archive_source(FROZEN_ARCHIVE))

    assert [outcome for _, outcome, _ in memory_outcomes(again)] == ["unchanged"] * 3
    assert store.add_calls == []
    assert store.deleted == []
    assert set(await store.data_rows()) == rows_before
    assert len(await store.revisions()) == 3


async def test_the_bundled_demo_archive_imports_the_same_twice(store):
    """The demo archive holds graph records only: nothing lands, nothing is refused."""
    archive = resources.files("cognee.cli.samples").joinpath("demo_graph")

    first = await store.run(COGXArchiveSource(str(archive)), graph_only=True)
    flushed = len(store.graph_flushes)
    second = await store.run(COGXArchiveSource(str(archive)), graph_only=True)

    for result in (first, second):
        assert result.receipt.records == []
        summary = summary_of(result)
        assert summary["record_counts"] == {"entity": 19, "fact": 86, "raw_node": 28}
        assert summary["graph_nodes"] > 0 and summary["graph_edges"] > 0
    assert summary_of(first)["graph_nodes"] == summary_of(second)["graph_nodes"]
    assert summary_of(first)["graph_edges"] == summary_of(second)["graph_edges"]
    assert len(store.graph_flushes) == 2 * flushed
    assert all(flush.graph_only for flush in store.graph_flushes)
    assert await store.data_rows() == {}


def stored_hash(body: str) -> str:
    """``Data.raw_content_hash`` of a stored text body."""
    return hashlib.md5(body.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("can_delete", [True, False])
async def test_a_row_imported_before_1_0_is_adopted_and_left_alone(
    store, dataset_id, data_rows, can_delete
):
    """Before 1.0 an imported record's Data row had the record's own id.

    Importing the same record again after the upgrade was an idempotent
    ``add()``; it still erases nothing and needs no ``delete``.
    """
    old_id = external_data_id("mem0", "m1")
    await data_rows.add(
        old_id,
        raw_content_hash=stored_hash("likes tea"),
        external_metadata={"external_system": "mem0", "external_id": "m1"},
    )
    if not can_delete:
        store.permissions.discard("delete")

    result = await store.run(Mem0Source([{"id": "m1", "memory": "likes tea"}], mode="preserve"))

    assert memory_outcomes(result) == [("source:mem0", "unchanged", None)]
    (revision,) = (await store.revisions()).values()
    assert (revision.identifier, revision.data_id, revision.is_head) == (str(old_id), old_id, True)
    assert set(await store.data_rows()) == {old_id}
    assert store.deleted == [] and store.add_calls == []

    again = await store.run(Mem0Source([{"id": "m1", "memory": "likes tea"}], mode="preserve"))
    assert memory_outcomes(again) == [("source:mem0", "unchanged", None)]


async def test_changed_content_replaces_a_row_imported_before_1_0(store, dataset_id, data_rows):
    old_id = external_data_id("mem0", "m1")
    await data_rows.add(
        old_id,
        raw_content_hash=stored_hash("likes tea"),
        external_metadata={"external_system": "mem0", "external_id": "m1"},
    )
    source = Mem0Source([{"id": "m1", "memory": "likes coffee"}], mode="preserve")

    result = await store.run(source)

    # The old row became the memory's first revision, and the record replaced it.
    assert memory_outcomes(result) == [("source:mem0", "accepted", None)]
    revisions = await store.revisions()
    assert {row.identifier for row in revisions.values()} == {str(old_id)}
    assert sorted(row.is_head for row in revisions.values()) == [False, True]
    (head,) = [row for row in revisions.values() if row.is_head]
    assert set(await store.data_rows()) == {head.data_id}
    assert store.deleted == [old_id]

    again = await store.run(Mem0Source([{"id": "m1", "memory": "likes coffee"}], mode="preserve"))
    assert memory_outcomes(again) == [("source:mem0", "unchanged", None)]
    assert set(await store.data_rows()) == {head.data_id}


async def test_adapter_content_that_returns_to_an_earlier_state_is_restored(store):
    """A -> B -> A: the third import must not take A for the superseded first revision."""

    async def imported(text: str) -> list[tuple]:
        result = await store.run(Mem0Source([{"id": "m1", "memory": text}], mode="preserve"))
        return memory_outcomes(result)

    assert await imported("likes tea") == [("source:mem0", "accepted", None)]
    assert await imported("likes coffee") == [("source:mem0", "accepted", None)]
    assert await imported("likes tea") == [("source:mem0", "accepted", None)]

    (row,) = (await store.data_rows()).values()
    assert row.raw_content_hash == stored_hash("likes tea")
    revisions = (await store.revisions()).values()
    assert len(revisions) == 3 and len({revision.rev for revision in revisions}) == 3
    (head,) = [revision for revision in revisions if revision.is_head]
    assert head.data_id == row.id and head.conflict_id is None
    # And the same content again is the head it already holds.
    assert await imported("likes tea") == [("source:mem0", "unchanged", None)]


async def test_changed_adapter_content_supersedes_its_previous_head(store):
    await store.run(Mem0Source([{"id": "m1", "memory": "likes tea"}], mode="preserve"))
    (first_row,) = await store.data_rows()

    result = await store.run(Mem0Source([{"id": "m1", "memory": "likes coffee"}], mode="preserve"))

    # One head, not a conflict: the adapter's record replaces what it imported before.
    assert memory_outcomes(result) == [("source:mem0", "accepted", None)]
    assert store.deleted == [first_row]
    (row,) = (await store.data_rows()).values()
    assert row.id != first_row
    heads = [revision for revision in (await store.revisions()).values() if revision.is_head]
    assert len(heads) == 1 and heads[0].conflict_id is None


async def test_changed_adapter_content_needs_delete(store):
    await store.run(Mem0Source([{"id": "m1", "memory": "likes tea"}], mode="preserve"))
    rows_before = set(await store.data_rows())
    store.permissions.discard("delete")

    result = await store.run(Mem0Source([{"id": "m1", "memory": "likes coffee"}], mode="preserve"))

    assert memory_outcomes(result) == [("source:mem0", "rejected", "forbidden")]
    assert set(await store.data_rows()) == rows_before


LETTA_AGENT_FILE = {
    "agents": [
        {
            "name": "assistant",
            "core_memory": [{"id": "blk1", "label": "persona", "value": "I am helpful"}],
            "messages": [{"role": "user", "content": "hello"}],
            "archival_memory": [{"id": "p1", "text": "archived note"}],
        }
    ]
}
GRAPHITI_EXPORT = {
    "episodes": [{"uuid": "ep1", "name": "chat", "content": "Alice moved to Berlin"}],
    "nodes": [{"uuid": "n1", "name": "Alice"}, {"uuid": "n2", "name": "Berlin"}],
    "edges": [
        {"uuid": "f1", "source_node_uuid": "n1", "target_node_uuid": "n2", "name": "LIVES_IN"}
    ],
}


@pytest.mark.parametrize(
    "make_source, origin, bodies",
    [
        (lambda: Mem0Source([{"id": "m1", "memory": "likes tea"}]), "source:mem0", 1),
        (lambda: LangMemSource([{"id": "l1", "content": "likes tea"}]), "source:langmem", 1),
        (lambda: LettaSource(LETTA_AGENT_FILE), "source:letta", 3),
        (lambda: GraphitiSource(GRAPHITI_EXPORT, mode="preserve"), "source:graphiti", 1),
    ],
    ids=["mem0", "langmem", "letta", "graphiti"],
)
async def test_every_adapter_goes_through_the_receiving_rule(store, make_source, origin, bodies):
    result = await store.run(make_source())

    assert memory_outcomes(result) == [(origin, "accepted", None)] * bodies
    revisions = (await store.revisions()).values()
    assert {revision.origin for revision in revisions} == {origin}
    assert all(revision.landed and revision.imported_at for revision in revisions)
    assert len(await store.data_rows()) == bodies
    source_system = origin.removeprefix("source:")
    assert store.add_calls[0].node_set == [f"import:{source_system}"]

    again = await store.run(make_source())
    assert memory_outcomes(again) == [(origin, "unchanged", None)] * bodies
    assert len(await store.data_rows()) == bodies


async def test_re_derive_lands_the_graph_records_as_text_and_cognifies(store, dataset_id):
    source = GraphitiSource(GRAPHITI_EXPORT, mode="re-derive")

    result = await store.run(source, custom_prompt="extract people", self_improvement=False)

    # The episode, then one digest of the facts (the entities have no description).
    labels = [item.label for call in store.add_calls for item in call.items]
    assert labels == ["chat", "Imported facts"]
    assert memory_outcomes(result) == [("source:graphiti", "accepted", None)] * 2
    assert store.graph_flushes == [] and store.pipeline_calls == []
    (cognify_call,) = store.cognify_calls
    assert cognify_call["datasets"] == [dataset_id]
    assert cognify_call["custom_prompt"] == "extract people"
    assert "self_improvement" not in cognify_call
    assert result.pipeline_run_id is not None

    again = await store.run(GraphitiSource(GRAPHITI_EXPORT, mode="re-derive"))
    assert [outcome for _, outcome, _ in memory_outcomes(again)] == ["unchanged"] * 2


async def test_hybrid_keeps_the_graph_and_cognifies(store):
    result = await store.run(GraphitiSource(GRAPHITI_EXPORT, mode="hybrid"))

    assert memory_outcomes(result) == [("source:graphiti", "accepted", None)]
    assert summary_of(result)["graph_edges"] == 1
    assert len(store.pipeline_calls) == 1
    assert len(store.cognify_calls) == 1


async def test_a_one_shot_source_is_read_once(store):
    reads = 0

    class OneShot(Mem0Source):
        replayable = False

        async def records(self):
            nonlocal reads
            reads += 1
            async for record in super().records():
                yield record

    result = await store.run(OneShot([{"id": "m1", "memory": "likes tea"}], mode="hybrid"))

    assert reads == 1
    assert memory_outcomes(result) == [("source:mem0", "accepted", None)]
    assert summary_of(result)["record_counts"] == {"memory": 1}
