"""Journey: portable memory, a dataset exported as COGX 1.0 and imported again.

export -> import into another dataset -> import again -> forget -> import an
older export. The receipt must say what happened to every memory, and the
three stores of the target must agree with it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cognee
from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.exceptions import UnsupportedProvenanceCapability
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.modules.migration import loader
from cognee.modules.migration.omp import verify_memory
from cognee.modules.migration.sources.mem0 import Mem0Source
from cognee.modules.migration.sources.omp import OMPSource, open_archive_source
from cognee.modules.search.types import SearchType
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tests.journeys import _support

COGX_0_2_ARCHIVE = (
    Path(__file__).parents[1] / "unit/modules/memory_revisions/fixtures/cogx_0_2_archive"
)

SOURCE = "journey_portable_source"
TARGET = "journey_portable_target"

DOC_KITES = (
    "Title: Meridian Kite Club\n\nThe Meridian Kite Club is chaired by Olamide Farquhar and flies "
    "from Gannet Hill every Sunday."
)
DOC_KITES_V2 = (
    "Title: Meridian Kite Club\n\nThe Meridian Kite Club is chaired by Ingrid Solvay and flies "
    "from Gannet Hill every Sunday."
)
DOC_KITES_V3 = (
    "Title: Meridian Kite Club\n\nThe Meridian Kite Club is chaired by Tobias Renn and flies "
    "from Gannet Hill every Sunday."
)
DOC_ORCHARD = (
    "Title: Bramblefield Orchard\n\nBramblefield Orchard grows the Winter Pippin apple and is "
    "run by the Okonkwo family."
)


@pytest.fixture(autouse=True, params=["graph", "ledger"])
def ownership_store(request, monkeypatch):
    """Run each journey with ownership kept in the graph, then in the relational ledger.

    ``ledger`` makes Ladybug answer as a backend without in-graph provenance
    does, so no graph is marked and every write and delete uses the ledger.
    """
    if request.param == "ledger":

        async def unsupported(*args, **kwargs):
            raise UnsupportedProvenanceCapability()

        monkeypatch.setattr(LadybugAdapter, "get_graph_metadata", unsupported)
        monkeypatch.setattr(LadybugAdapter, "set_graph_metadata", unsupported)
    return request.param


@pytest.mark.journey
@pytest.mark.asyncio
async def test_export_lands_in_another_dataset_with_its_graph(clean_env, default_user):
    bundle = await _source_export(clean_env / "bundle", "cogx")
    assert _all_checksums_verify(bundle)

    result = await cognee.remember(open_archive_source(bundle), dataset_name=TARGET)

    assert result.status == "completed"
    assert result.receipt.counts() == {"memory.accepted": 2}
    # The context index is not exported (see export._without_context_index).
    source_ids = {
        str(node_id)
        for node_id, properties in await _graph_nodes(SOURCE, default_user)
        if properties.get("type") != "GlobalContextSummary"
    }
    assert await _graph_node_ids(TARGET, default_user) == source_ids
    assert "farquhar" in await _chunk_text(TARGET, "Who chairs the Meridian Kite Club?")


@pytest.mark.journey
@pytest.mark.asyncio
async def test_importing_the_same_export_again_changes_nothing(clean_env, default_user):
    bundle = await _source_export(clean_env / "bundle", "cogx")
    await cognee.remember(open_archive_source(bundle), dataset_name=TARGET)
    target_id = await _support.dataset_id_by_name(TARGET, default_user)
    before = await _support.snapshot_dataset(target_id, default_user)

    again = await cognee.remember(open_archive_source(bundle), dataset_name=TARGET)

    assert again.receipt.counts() == {"memory.unchanged": 2}
    assert await _support.snapshot_dataset(target_id, default_user) == before


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_forgotten_memory_does_not_come_back_from_an_older_export(clean_env, default_user):
    older = await _source_export(clean_env / "older", "cogx")
    source_id = await _forget_kites(default_user)
    before = await _support.snapshot_dataset(source_id, default_user)

    result = await cognee.remember(open_archive_source(older), dataset_name=SOURCE)

    assert result.receipt.counts() == {"memory.rejected.forgotten": 1, "memory.unchanged": 1}
    assert await _support.snapshot_dataset(source_id, default_user) == before
    assert "farquhar" not in await _chunk_text(SOURCE, "Who chairs the Meridian Kite Club?")


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_recreated_dataset_still_refuses_what_was_forgotten(clean_env, default_user):
    older = await _source_export(clean_env / "older", "cogx")
    await _forget_kites(default_user)
    await cognee.forget(dataset=SOURCE)

    result = await cognee.remember(open_archive_source(older), dataset_name=SOURCE)

    assert result.receipt.counts() == {"memory.rejected.forgotten": 1, "memory.accepted": 1}
    assert "okonkwo" in await _chunk_text(SOURCE, "Who runs Bramblefield Orchard?")


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_cogx_0_2_archive_still_imports(clean_env, default_user):
    first = await cognee.remember(open_archive_source(COGX_0_2_ARCHIVE), dataset_name=TARGET)
    again = await cognee.remember(open_archive_source(COGX_0_2_ARCHIVE), dataset_name=TARGET)

    assert first.receipt.counts() == {"memory.accepted": 3}
    assert again.receipt.counts() == {"memory.unchanged": 3}
    target_id = await _support.dataset_id_by_name(TARGET, default_user)
    assert "alice" in await _support.graph_node_names(target_id, default_user)


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_hybrid_import_of_an_inline_export_builds_what_remember_builds(
    clean_env, default_user
):
    payload = await _source_export(clean_env / "payload.json", "cogx_inline")
    assert _all_checksums_verify(payload)

    result = await cognee.remember(OMPSource(payload, mode="hybrid"), dataset_name=TARGET)

    assert result.receipt.counts() == {"memory.accepted": 2}
    source_types = await _graph_node_types(SOURCE, default_user)
    assert await _graph_node_types(TARGET, default_user) == source_types
    assert "farquhar" in await _chunk_text(TARGET, "Who chairs the Meridian Kite Club?")


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_revision_from_another_store_replaces_the_held_memory(clean_env, default_user):
    payload = await _source_export(clean_env / "payload.json", "cogx_inline")
    revision, identifier = _revise_kites(payload, clean_env / "revision.json", tags=["club"])

    result = await cognee.remember(OMPSource(revision), dataset_name=SOURCE)

    assert result.receipt.counts() == {"memory.accepted": 1}
    assert "solvay" in await _served_body(identifier)


@pytest.mark.journey
@pytest.mark.asyncio
@pytest.mark.parametrize("raise_loading_errors", ["true", "false"])
async def test_a_revision_add_refuses_is_rejected_and_the_held_memory_stays(
    clean_env, default_user, monkeypatch, raise_loading_errors
):
    monkeypatch.setenv("RAISE_INCREMENTAL_LOADING_ERRORS", raise_loading_errors)
    payload = await _source_export(clean_env / "payload.json", "cogx_inline")
    revision, identifier = _revise_kites(payload, clean_env / "revision.json", tags=[""])

    result = await cognee.remember(OMPSource(revision), dataset_name=SOURCE)

    assert result.receipt.counts() == {"memory.rejected.invalid": 1}
    assert "farquhar" in await _served_body(identifier)


@pytest.mark.journey
@pytest.mark.asyncio
@pytest.mark.parametrize("batch_node_target", [loader.BATCH_NODE_TARGET, 1])
async def test_forgetting_every_imported_memory_empties_the_graph(
    clean_env, default_user, monkeypatch, batch_node_target
):
    monkeypatch.setattr(loader, "BATCH_NODE_TARGET", batch_node_target)
    bundle = await _source_export(clean_env / "bundle", "cogx")
    await cognee.remember(open_archive_source(bundle), dataset_name=TARGET)
    target_id = await _support.dataset_id_by_name(TARGET, default_user)

    for row in await cognee.datasets.list_data(target_id, default_user):
        await cognee.forget(data_id=row.id, dataset=TARGET)

    assert await _graph_node_types(TARGET, default_user) == set()


@pytest.mark.journey
@pytest.mark.asyncio
async def test_an_entity_type_flushed_apart_from_its_entities_goes_with_them(
    clean_env, default_user, monkeypatch
):
    monkeypatch.setattr(loader, "BATCH_NODE_TARGET", 1)
    bundle = await _source_export(clean_env / "bundle", "cogx")
    _type_every_entity(bundle, "Person")
    await cognee.remember(open_archive_source(bundle), dataset_name=TARGET)
    target_id = await _support.dataset_id_by_name(TARGET, default_user)

    for row in await cognee.datasets.list_data(target_id, default_user):
        await cognee.forget(data_id=row.id, dataset=TARGET)

    assert "EntityType" not in await _graph_node_types(TARGET, default_user)


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_users_own_external_metadata_does_not_make_a_memory_imported(
    clean_env, default_user
):
    metadata = {"external_system": "crm", "external_id": "ticket-42"}
    note = DataItem(DOC_KITES, external_metadata=metadata, literal_text=True)
    await cognee.remember([note], dataset_name=SOURCE)

    payload = await _export(SOURCE, clean_env / "payload.json", "cogx_inline")

    assert _all_checksums_verify(payload)
    assert _foreign_origins(payload) == set()


@pytest.mark.journey
@pytest.mark.asyncio
async def test_an_adapter_record_holding_a_large_integer_lands(clean_env, default_user):
    record = {"id": "m1", "memory": "Grace Hopper drinks green tea.", "metadata": {"id": 2**63 - 1}}

    result = await cognee.remember(Mem0Source([record], mode="preserve"), dataset_name=TARGET)

    assert result.receipt.counts() == {"memory.accepted": 1}
    target_id = await _support.dataset_id_by_name(TARGET, default_user)
    row = await _support.row_containing(target_id, default_user, "grace hopper")
    assert row.external_metadata["mem0_metadata"]["id"] == str(2**63 - 1)


@pytest.mark.journey
@pytest.mark.asyncio
async def test_concurrent_revisions_stay_heads_until_one_is_kept(clean_env, default_user):
    identifier, branched = await _branch_kites(clean_env)

    assert branched.receipt.counts() == {"memory.branched": 1}
    assert len((await cognee.lookup(identifier))["results"]) == 2

    await cognee.resolve_memory_conflict(identifier, keep_rev="edit-b", dataset=SOURCE)

    assert "renn" in await _served_body(identifier)


@pytest.mark.journey
@pytest.mark.asyncio
async def test_a_resolution_names_its_resolver_as_a_principal(clean_env, default_user):
    identifier, _ = await _branch_kites(clean_env)
    await cognee.resolve_memory_conflict(identifier, keep_rev="edit-b", dataset=SOURCE)

    payload = await _export(SOURCE, clean_env / "resolved.json", "cogx_inline")

    provenance = _kites_memory(payload)["provenance"]
    resolvers = [entry["id"] for entry in provenance if entry["contribution"] == "resolved"]
    assert resolvers == [f"user:{default_user.id}"]


@pytest.mark.journey
@pytest.mark.asyncio
async def test_an_imported_weight_is_kept(clean_env, default_user):
    payload = await _source_export(clean_env / "payload.json", "cogx_inline")
    revision, _ = _revise_kites(payload, clean_env / "revision.json", weight=1.7)
    await cognee.remember(OMPSource(revision), dataset_name=SOURCE)

    reexport = await _export(SOURCE, clean_env / "reexport.json", "cogx_inline")

    source_id = await _support.dataset_id_by_name(SOURCE, default_user)
    kites = await _support.row_containing(source_id, default_user, "meridian kite club")
    assert kites.importance_weight == 1.7
    assert _kites_memory(reexport)["weight"] == 1.7


async def _source_export(destination: Path, format: str) -> Path:
    """Remember both documents in the source dataset and export it."""
    await cognee.remember([DOC_KITES, DOC_ORCHARD], dataset_name=SOURCE)
    return await _export(SOURCE, destination, format)


async def _branch_kites(root: Path):
    """Import two revisions of one exported kite-club version, ``edit-a`` then ``edit-b``.

    Return the memory's identifier and the result of importing ``edit-b``.
    """
    payload = await _source_export(root / "payload.json", "cogx_inline")
    first, identifier = _revise_kites(payload, root / "edit_a.json", rev="edit-a")
    second, _ = _revise_kites(payload, root / "edit_b.json", rev="edit-b", body=DOC_KITES_V3)
    await cognee.remember(OMPSource(first), dataset_name=SOURCE)
    return identifier, await cognee.remember(OMPSource(second), dataset_name=SOURCE)


def _type_every_entity(bundle: Path, entity_type: str) -> None:
    """Give every entity record of an exported bundle ``entity_type``.

    Cognee exports its entities untyped; a typed one lands with an ``is_a`` edge
    to an ``EntityType`` node, as entities from other stores do.
    """
    entities = bundle / "cognee" / "graph" / "entities.jsonl"
    records = [json.loads(line) for line in entities.read_text().splitlines() if line]
    for record in records:
        record["entity_type"] = entity_type
    entities.write_text("".join(json.dumps(record) + "\n" for record in records))


async def _forget_kites(user):
    """Forget the kite-club memory of the source dataset; return the dataset's id."""
    source_id = await _support.dataset_id_by_name(SOURCE, user)
    kites = await _support.row_containing(source_id, user, "meridian kite club")
    await cognee.forget(data_id=kites.id, dataset=SOURCE, reason="user_request")
    return source_id


def _revise_kites(payload: Path, destination: Path, **changes) -> tuple[Path, str]:
    """Write an inline payload with one revision of the exported kite-club memory,
    as another store sends it; return the payload's path and the memory's identifier.

    The revision supersedes the exported one and carries ``DOC_KITES_V2``; ``changes``
    replace any of its fields.
    """
    export = json.loads(payload.read_text(encoding="utf-8"))
    held = _kites_memory(payload)
    revision = {key: value for key, value in held.items() if key != "checksum"}
    parent = {"target": held["identifier"], "rev": held["rev"], "rel": "supersedes"}
    revision.update(
        {
            "rev": "journey-revision",
            "ancestors": [held["rev"], *held.get("ancestors", [])],
            "links": [*held.get("links", []), parent],
            "body": DOC_KITES_V2,
            **changes,
        }
    )
    export.update(tombstones=[], memories=[revision])
    destination.write_text(json.dumps(export), encoding="utf-8")
    return destination, held["identifier"]


def _kites_memory(payload: Path) -> dict:
    """The kite-club memory of an inline export."""
    export = json.loads(payload.read_text(encoding="utf-8"))
    (memory,) = [memory for memory in export["memories"] if "Kite Club" in memory["body"]]
    return memory


def _foreign_origins(payload: Path) -> set[str]:
    """Origins the inline export's memories name other than the export's own."""
    export = json.loads(payload.read_text(encoding="utf-8"))
    own = export["origin"]  # the inline file is the manifest with its records
    return {memory.get("origin", own) for memory in export["memories"]} - {own}


async def _served_body(identifier: str) -> str:
    """The body ``lookup`` serves for the memory's single head, lowercased."""
    answer = await cognee.lookup(identifier)
    (result,) = answer["results"]
    return result["memory"]["body"].lower()


async def _export(dataset: str, destination: Path, format: str) -> Path:
    """Export ``dataset`` and return where the export was written."""
    result = await cognee.export(dataset, format=format, destination=destination)
    return Path(result.destination)


def _all_checksums_verify(export: Path) -> bool:
    """Whether the export holds memories and every one's checksum verifies."""
    statuses = [verify_memory(memory) for memory in OMPSource(export).payload.memories()]
    return bool(statuses) and set(statuses) == {"verified"}


async def _graph_node_ids(dataset: str, user) -> set[str]:
    """Ids of every node in the dataset's graph."""
    return {str(node_id) for node_id, _ in await _graph_nodes(dataset, user)}


async def _graph_node_types(dataset: str, user) -> set[str]:
    """The ``type`` of every node in the dataset's graph."""
    return {properties.get("type") for _, properties in await _graph_nodes(dataset, user)}


async def _graph_nodes(dataset: str, user) -> list:
    """``(id, properties)`` of every node in the dataset's graph."""
    dataset_id = await _support.dataset_id_by_name(dataset, user)
    async with set_database_global_context_variables(dataset_id, user.id):
        nodes, _ = await (await get_graph_engine()).get_graph_data()
    return nodes


async def _chunk_text(dataset: str, query: str) -> str:
    """The chunk text a vector search of ``dataset`` retrieves, lowercased."""
    results = await cognee.search(
        query_text=query, query_type=SearchType.CHUNKS, datasets=[dataset]
    )
    return _support.content_text(results)
