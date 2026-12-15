"""Refusals are declared, not guessed.

Every reason a chunk-level update falls back used to surface as one free-text
message and one log line, so an unsupported backend, an incompatible chunker
and a first ingestion were indistinguishable in the logs. Each raise site now
carries a typed reason.

The backend gate is a declared capability rather than a provider-name list, so
a graph adapter registered at runtime through ``use_graph_adapter()`` can take
the incremental path by satisfying the contract.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from starlette.datastructures import UploadFile

from cognee.api.v1.update.incremental import (
    IncrementalUpdateNotPossible,
    RefusalReason,
    _changed_staged_metadata,
    _require_chunk_scoped_ownership,
    _require_stored_chunks_tile,
    _stage_new_content,
    incremental_update,
)
from cognee.infrastructure.databases.provenance import (
    make_chunk_source_ref_key,
    make_source_ref_key,
)
from cognee.modules.chunking.chunk_policy import DEFAULT_CHUNK_POLICY
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.tasks.ingestion.data_item import DataItem


@pytest.fixture(autouse=True)
def _same_extraction_settings(monkeypatch):
    """The stub rows here record no extraction fingerprint. That refusal has its
    own tests (``test_extraction_settings.py``); these are about the others."""
    from cognee.api.v1.update import incremental

    monkeypatch.setattr(incremental, "_require_same_extraction_settings", lambda *args: None)


def test_every_reason_is_distinguishable():
    """The whole point of the enum: no two reasons share a value."""
    values = [reason.value for reason in RefusalReason]
    assert len(values) == len(set(values))


def test_refusal_carries_its_reason():
    error = IncrementalUpdateNotPossible("nope", RefusalReason.UNSUPPORTED_CHUNKER)
    assert error.reason is RefusalReason.UNSUPPORTED_CHUNKER
    assert str(error) == "nope"


def test_refusal_defaults_to_no_baseline():
    """Untagged raise sites must still produce a usable structured field."""
    assert IncrementalUpdateNotPossible("nope").reason is RefusalReason.NO_BASELINE


def _stored_row(**overrides):
    row = SimpleNamespace(
        name="old.txt",
        extension="txt",
        mime_type="text/plain",
        original_extension="txt",
        original_mime_type="text/plain",
        loader_engine="text_loader",
    )
    for key, value in overrides.items():
        setattr(row, key, value)
    return row


def test_a_replacement_under_another_name_is_not_a_metadata_change():
    """data_id names the document; the file it is updated with may carry any
    name. The publish step writes the new name onto the row."""
    old = _stored_row()
    staged = _stored_row(name="new.txt")

    assert _changed_staged_metadata(old, staged) == []


def test_direct_text_ignores_its_content_derived_internal_name():
    old = _stored_row(name="text_old.txt")
    staged = _stored_row(name="text_new.txt")

    assert _changed_staged_metadata(old, staged) == []


def test_a_content_type_change_requires_the_full_update():
    """A .txt replaced by a .md picks another document class and chunker, so the
    stored chunks are no baseline for it."""
    old = _stored_row()
    staged = _stored_row(name="old.md", extension="md", original_extension="md")

    assert _changed_staged_metadata(old, staged) == ["extension", "original_extension"]


@pytest.mark.asyncio
async def test_v1_chunk_ownership_refuses_incremental_baseline(monkeypatch):
    from cognee.api.v1.update import incremental

    dataset_id, data_id, chunk_id = uuid4(), uuid4(), uuid4()
    snapshot = SimpleNamespace(source_ref_keys=[make_source_ref_key(dataset_id, data_id)])
    engine = SimpleNamespace(get_node_delete_data=AsyncMock(return_value={str(chunk_id): snapshot}))
    monkeypatch.setattr(incremental, "get_graph_engine", AsyncMock(return_value=engine))

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await _require_chunk_scoped_ownership(
            [{"id": str(chunk_id)}], dataset_id=dataset_id, data_id=data_id
        )

    assert raised.value.reason is RefusalReason.NO_BASELINE


@pytest.mark.asyncio
async def test_v2_chunk_ownership_is_an_incremental_baseline(monkeypatch):
    from cognee.api.v1.update import incremental

    dataset_id, data_id, chunk_id = uuid4(), uuid4(), uuid4()
    snapshot = SimpleNamespace(
        source_ref_keys=[make_chunk_source_ref_key(dataset_id, data_id, chunk_id)]
    )
    engine = SimpleNamespace(get_node_delete_data=AsyncMock(return_value={str(chunk_id): snapshot}))
    monkeypatch.setattr(incremental, "get_graph_engine", AsyncMock(return_value=engine))

    await _require_chunk_scoped_ownership(
        [{"id": str(chunk_id)}], dataset_id=dataset_id, data_id=data_id
    )


def test_stored_chunks_must_tile_the_stored_text():
    _require_stored_chunks_tile([{"text": "first"}, {"text": " second"}], "first second")

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        _require_stored_chunks_tile([{"text": "first"}, {"text": " third"}], "first second")

    assert raised.value.reason is RefusalReason.CHUNKS_NOT_TILING


@pytest.mark.asyncio
async def test_same_name_upload_uses_isolated_staging_path(monkeypatch, tmp_path):
    from cognee.api.v1.update import incremental

    current_original = tmp_path / "report.txt"
    current_original.write_bytes(b"old content")
    saved_names = []

    async def _save_staged(file, filename):
        saved_names.append(filename)
        destination = tmp_path / filename
        file.seek(0)
        destination.write_bytes(file.read())
        file.seek(0)
        return destination.as_uri()

    async def _load_staged(path, _preferred_loaders):
        return path, SimpleNamespace(loader_name="text_loader")

    upload_file = tempfile.SpooledTemporaryFile()  # noqa: SIM115 - handed to UploadFile, which owns it
    upload_file.write(b"new content")
    upload_file.seek(0)
    upload = UploadFile(file=upload_file, filename="report.txt")

    monkeypatch.setattr(incremental, "save_data_to_file", _save_staged)
    monkeypatch.setattr(incremental, "data_item_to_text_file", _load_staged)

    staged = await _stage_new_content(upload, None)

    assert saved_names[0].startswith("staged_original_")
    assert saved_names[0].endswith(".txt")
    assert saved_names[0] != current_original.name
    assert current_original.read_bytes() == b"old content"
    assert Path(staged.original_data_location.removeprefix("file://")) != current_original
    assert staged.name == "report"


@pytest.mark.asyncio
async def test_unsupported_backend_refuses_before_touching_anything(monkeypatch):
    """A backend that does not declare the capability refuses immediately.

    Refusing here — before permissions, before staging — is what keeps the
    fallback cheap for backends that can never take this path.
    """
    from cognee.api.v1.update import incremental

    class _StubAdapter:
        supports_incremental_chunk_updates = False

    async def _get_graph_engine():
        return _StubAdapter()

    monkeypatch.setattr(incremental, "get_graph_engine", _get_graph_engine)

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental_update(uuid4(), "text", uuid4(), user=None, chunker=TextChunker)

    assert raised.value.reason is RefusalReason.UNSUPPORTED_BACKEND


@pytest.mark.asyncio
async def test_declaring_the_capability_is_enough_to_pass_the_gate(monkeypatch):
    """A non-in-tree adapter clears the cheap adapter gate by declaring support.

    Impossible before: the gate was a hardcoded {kuzu, ladybug, neo4j,
    postgres} name set, so a community adapter satisfying the contract could
    never participate. Provenance and vector capabilities are checked later,
    inside the selected dataset context.
    """
    from cognee.api.v1.update import incremental

    class _CommunityAdapter:
        supports_incremental_chunk_updates = True

    async def _get_graph_engine():
        return _CommunityAdapter()

    monkeypatch.setattr(incremental, "get_graph_engine", _get_graph_engine)

    with pytest.raises(Exception) as raised:
        await incremental_update(uuid4(), "text", uuid4(), user=None, chunker=TextChunker)

    assert not (
        isinstance(raised.value, IncrementalUpdateNotPossible)
        and raised.value.reason is RefusalReason.UNSUPPORTED_BACKEND
    )


@pytest.mark.asyncio
async def test_unmarked_graph_refuses_before_incremental_work(monkeypatch):
    """Legacy relational-ledger graphs stay on the full update path."""
    from cognee.api.v1.update import incremental

    data_id, dataset_id = uuid4(), uuid4()

    class _Adapter:
        supports_incremental_chunk_updates = True

    class _Vector:
        supports_payload_update = True

    class _Context:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    async def _get_graph_engine():
        return _Adapter()

    async def _authorize(_user, _dataset_id, _permission):
        return SimpleNamespace(id=dataset_id, owner_id=uuid4())

    monkeypatch.setattr(incremental, "get_graph_engine", _get_graph_engine)
    monkeypatch.setattr(incremental, "get_vector_engine_async", AsyncMock(return_value=_Vector()))
    monkeypatch.setattr(incremental, "get_authorized_dataset", _authorize)
    monkeypatch.setattr(
        incremental, "get_dataset_data", AsyncMock(return_value=[SimpleNamespace(id=data_id)])
    )
    monkeypatch.setattr(
        incremental,
        "get_data",
        AsyncMock(
            return_value=SimpleNamespace(
                id=data_id,
                raw_data_location="old.txt",
                system_metadata=None,
                extension="txt",
                mime_type="text/plain",
                name="doc",
            )
        ),
    )
    monkeypatch.setattr(incremental, "dataset_lock", lambda _dataset_id: _Context())
    monkeypatch.setattr(
        incremental,
        "set_database_global_context_variables",
        lambda _dataset_id, _user_id: _Context(),
    )
    monkeypatch.setattr(incremental, "stores_provenance_in_graph", AsyncMock(return_value=False))
    run_incremental = AsyncMock()
    monkeypatch.setattr(incremental, "_run_incremental_update", run_incremental)

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental_update(
            data_id,
            "replacement",
            dataset_id,
            user=SimpleNamespace(id=uuid4()),
            chunker=TextChunker,
        )

    assert raised.value.reason is RefusalReason.UNSUPPORTED_BACKEND
    run_incremental.assert_not_awaited()


def test_the_capability_is_off_by_default():
    """An adapter that has not been verified cannot opt in by accident."""
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

    assert GraphDBInterface.supports_incremental_chunk_updates is False


def test_ladybug_declares_the_capability():
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    assert LadybugAdapter.supports_incremental_chunk_updates is True


def test_postgres_demo_declares_the_capability_with_its_narrow_move():
    """The demo adapter takes the incremental path: it stores provenance in-graph,
    its connections carry true endpoints, and it overrides update_chunk_index."""
    pytest.importorskip("asyncpg")
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface
    from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter

    assert PostgresDemoAdapter.supports_incremental_chunk_updates is True
    assert PostgresDemoAdapter.update_chunk_index is not GraphDBInterface.update_chunk_index


def test_neo4j_declares_the_capability():
    pytest.importorskip("neo4j")
    from cognee.infrastructure.databases.graph.neo4j_driver.adapter import Neo4jAdapter

    assert Neo4jAdapter.supports_incremental_chunk_updates is True


def test_the_provider_name_gate_is_gone():
    """The name set could not see a runtime-registered adapter; it must not return."""
    from cognee.api.v1.update import incremental

    assert not hasattr(incremental, "SUPPORTED_GRAPH_PROVIDERS")


@pytest.mark.asyncio
async def test_a_document_built_by_another_chunker_is_refused_by_name(monkeypatch):
    """The point of chunker_id: say WHY, instead of failing the tiling check.

    Chunkers disagree on boundaries, so a document can only be updated by the
    one that built it. Without recorded identity the mismatch surfaced as
    "stored chunk 0 does not tile the stored document text" — the same error a
    never-cognified document produces.
    """
    from cognee.api.v1.update import incremental

    stored = [{"id": str(uuid4()), "text": "para\n", "chunk_index": 0, "chunker_id": "other_v1"}]

    async def _get_data(*_args, **_kwargs):
        return SimpleNamespace(
            id=uuid4(), raw_data_location="/tmp/old.txt", content_hash="OLD", external_metadata={}
        )

    async def _read(location):
        return "para\n" if location == "/tmp/old.txt" else "new\n"

    async def _stored_chunks(*_args, **_kwargs):
        return stored

    staged = SimpleNamespace(raw_data_location="/tmp/new.txt", content_hash="NEW")

    async def _stage(*_args, **_kwargs):
        return staged

    remove_files = AsyncMock()
    monkeypatch.setattr(incremental, "_remove_unreferenced_files", remove_files)
    monkeypatch.setattr(incremental, "get_data", _get_data)
    monkeypatch.setattr(incremental, "_read_processed_text", _read)
    monkeypatch.setattr(incremental, "_get_stored_chunks", _stored_chunks)
    monkeypatch.setattr(incremental, "_require_chunk_scoped_ownership", AsyncMock(return_value={}))
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=True))
    monkeypatch.setattr(incremental, "_stage_new_content", _stage)
    monkeypatch.setattr(incremental, "_build_document", lambda *a, **k: SimpleNamespace(id=uuid4()))

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental._stage_and_plan(
            uuid4(),
            "new",
            SimpleNamespace(id=uuid4()),
            SimpleNamespace(id=uuid4()),
            None,
            None,
            chunker=TextChunker,  # declares text_chunker_v1, stored says other_v1
            policy=DEFAULT_CHUNK_POLICY,
        )

    assert raised.value.reason is RefusalReason.UNSUPPORTED_CHUNKER
    assert "other_v1" in str(raised.value)
    # Nothing will publish the staged content, so its files are not kept.
    remove_files.assert_awaited_once_with(staged, update_applied=False)


def _stub_staging(monkeypatch, stored: list[dict]):
    """Stub everything ``_stage_and_plan`` reads, leaving the chunker check and the planner."""
    from cognee.api.v1.update import incremental

    old_text = "".join(node["text"] for node in stored)

    async def _get_data(*_args, **_kwargs):
        return SimpleNamespace(
            id=uuid4(), raw_data_location="/tmp/old.txt", content_hash="OLD", external_metadata={}
        )

    async def _read(location):
        return old_text if location == "/tmp/old.txt" else "new\n"

    async def _stored_chunks(*_args, **_kwargs):
        return stored

    async def _stage(*_args, **_kwargs):
        return SimpleNamespace(raw_data_location="/tmp/new.txt", content_hash="NEW")

    monkeypatch.setattr(incremental, "_remove_unreferenced_files", AsyncMock())
    monkeypatch.setattr(incremental, "get_data", _get_data)
    monkeypatch.setattr(incremental, "_read_processed_text", _read)
    monkeypatch.setattr(incremental, "_get_stored_chunks", _stored_chunks)
    monkeypatch.setattr(incremental, "_require_chunk_scoped_ownership", AsyncMock(return_value={}))
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=True))
    monkeypatch.setattr(incremental, "_stage_new_content", _stage)
    monkeypatch.setattr(incremental, "_build_document", lambda *a, **k: SimpleNamespace(id=uuid4()))

    planner = AsyncMock(side_effect=RuntimeError("reached the planner"))

    async def plan_with(chunker):
        await incremental._stage_and_plan(
            uuid4(),
            "new",
            SimpleNamespace(id=uuid4()),
            SimpleNamespace(id=uuid4()),
            None,
            None,
            chunker=chunker,
            policy=planner,
        )

    return plan_with, planner


def _stored_with_ids(*chunker_ids) -> list[dict]:
    return [
        {"id": str(uuid4()), "text": f"para {n}\n", "chunk_index": n, "chunker_id": chunker_id}
        for n, chunker_id in enumerate(chunker_ids)
    ]


@pytest.mark.asyncio
async def test_a_registered_chunker_does_not_patch_chunks_that_carry_no_chunker_id(monkeypatch):
    """Chunks without an id predate it (cognee before 1.5.4).

    Every chunk a chunker with an id cuts is stamped with it, registered or not,
    so it did not cut these. Patching them with it would leave the document cut by two
    chunkers, so the document is rebuilt with it instead. TextChunker, the
    chunker of that old data, is not refused: it reaches the planner.
    """
    from cognee.modules.chunking import chunker_registry
    from cognee.modules.chunking.Chunker import Chunker

    class ClauseChunker(Chunker):
        chunker_id = "clause_chunker_test"

    monkeypatch.setattr(
        chunker_registry,
        "registered_chunkers",
        {"TextChunker": TextChunker, "ClauseChunker": ClauseChunker},
    )
    plan_with, planner = _stub_staging(monkeypatch, _stored_with_ids(None))

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await plan_with(ClauseChunker)
    assert raised.value.reason is RefusalReason.UNSUPPORTED_CHUNKER
    assert "clause_chunker_test" in str(raised.value)
    planner.assert_not_awaited()

    with pytest.raises(RuntimeError, match="reached the planner"):
        await plan_with(TextChunker)


@pytest.mark.asyncio
async def test_changed_content_with_changed_metadata_refuses_before_planning(monkeypatch):
    from cognee.api.v1.update import incremental

    data_id, dataset_id = uuid4(), uuid4()
    old_data = SimpleNamespace(
        id=data_id,
        raw_data_location="/tmp/old.txt",
        content_hash="OLD",
        external_metadata={},
        extension="txt",
        mime_type="text/plain",
        original_extension="txt",
        original_mime_type="text/plain",
        loader_engine="text_loader",
    )
    staged = SimpleNamespace(
        raw_data_location="/tmp/new.md",
        content_hash="NEW",
        extension="md",
        mime_type="text/markdown",
        original_extension="md",
        original_mime_type="text/markdown",
        loader_engine="text_loader",
    )

    monkeypatch.setattr(incremental, "get_data", AsyncMock(return_value=old_data))
    monkeypatch.setattr(
        incremental,
        "_read_processed_text",
        AsyncMock(side_effect=["old content", "new content"]),
    )
    monkeypatch.setattr(
        incremental,
        "_get_stored_chunks",
        AsyncMock(return_value=[{"id": str(uuid4()), "text": "old content"}]),
    )
    monkeypatch.setattr(incremental, "_require_chunk_scoped_ownership", AsyncMock(return_value={}))
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=True))
    monkeypatch.setattr(incremental, "_stage_new_content", AsyncMock(return_value=staged))
    remove_files = AsyncMock()
    monkeypatch.setattr(incremental, "_remove_unreferenced_files", remove_files)

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental._stage_and_plan(
            data_id,
            "new content",
            SimpleNamespace(id=dataset_id),
            SimpleNamespace(id=uuid4()),
            None,
            None,
            chunker=TextChunker,
            policy=DEFAULT_CHUNK_POLICY,
        )

    assert raised.value.reason is RefusalReason.UNSUPPORTED_METADATA
    remove_files.assert_awaited_once_with(staged, update_applied=False)


@pytest.mark.asyncio
async def test_a_staged_file_that_cannot_be_removed_stops_the_update_before_the_fallback(
    monkeypatch,
):
    """The refusal would send update() to the full rebuild. A staged file that cannot
    be removed is raised in its place, saying the update was not applied, so nothing
    runs on top of storage that cannot delete. The refusal stays in the chain."""
    import cognee.modules.data.methods.remove_unreferenced_files as removal
    from cognee.api.v1.update import incremental
    from cognee.modules.data.exceptions import StoredFileNotRemovedError

    old_data = SimpleNamespace(
        id=uuid4(),
        raw_data_location="/tmp/old.txt",
        content_hash="OLD",
        external_metadata={},
        extension="txt",
        mime_type="text/plain",
        original_extension="txt",
        original_mime_type="text/plain",
        loader_engine="text_loader",
    )
    staged = SimpleNamespace(
        raw_data_location="/tmp/new.md",
        original_data_location="/tmp/staged_original.md",
        content_hash="NEW",
        extension="md",
        mime_type="text/markdown",
        original_extension="md",
        original_mime_type="text/markdown",
        loader_engine="text_loader",
    )
    monkeypatch.setattr(incremental, "get_data", AsyncMock(return_value=old_data))
    monkeypatch.setattr(
        incremental, "_read_processed_text", AsyncMock(side_effect=["old content", "new content"])
    )
    monkeypatch.setattr(
        incremental,
        "_get_stored_chunks",
        AsyncMock(return_value=[{"id": str(uuid4()), "text": "old content"}]),
    )
    monkeypatch.setattr(incremental, "_require_chunk_scoped_ownership", AsyncMock(return_value={}))
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=True))
    monkeypatch.setattr(incremental, "_stage_new_content", AsyncMock(return_value=staged))
    engine = SimpleNamespace(
        is_managed_data_file=lambda location: True,
        referenced_data_files=AsyncMock(return_value=set()),
        remove_data_file=AsyncMock(side_effect=OSError("storage is down")),
    )
    monkeypatch.setattr(removal, "get_relational_engine", lambda: engine)

    with pytest.raises(StoredFileNotRemovedError) as raised:
        await incremental._stage_and_plan(
            uuid4(),
            "new content",
            SimpleNamespace(id=uuid4()),
            SimpleNamespace(id=uuid4()),
            None,
            None,
            chunker=TextChunker,
            policy=DEFAULT_CHUNK_POLICY,
        )

    error = raised.value
    assert error.outcome == incremental.UPDATE_NOT_APPLIED
    assert error.locations == ["/tmp/new.md", "/tmp/staged_original.md"]
    assert isinstance(error.__cause__, OSError)
    refusal = error.__cause__.__context__
    assert isinstance(refusal, IncrementalUpdateNotPossible)
    assert refusal.reason is RefusalReason.UNSUPPORTED_METADATA


@pytest.mark.asyncio
async def test_write_without_delete_permission_is_denied(monkeypatch):
    """This path destroys graph state, so it needs the same permission the
    full fallback needs — and must deny with the same exception type.

    Without the delete check, the permission update() demanded depended on
    which branch it happened to take, and the faster branch was the weaker one.
    """
    from cognee.api.v1.update import incremental
    from cognee.modules.data.exceptions.exceptions import UnauthorizedDataAccessError
    from cognee.modules.users.exceptions import PermissionDeniedError

    class _Adapter:
        supports_incremental_chunk_updates = True

    async def _get_graph_engine():
        return _Adapter()

    granted = []

    async def _authorize(_user, dataset_id, permission):
        granted.append(permission)
        if permission == "delete":
            raise PermissionDeniedError("no delete permission")
        return SimpleNamespace(id=dataset_id)

    monkeypatch.setattr(incremental, "get_graph_engine", _get_graph_engine)
    monkeypatch.setattr(incremental, "get_authorized_dataset", _authorize)

    with pytest.raises(UnauthorizedDataAccessError):
        await incremental_update(
            uuid4(), "text", uuid4(), user=SimpleNamespace(id=uuid4()), chunker=TextChunker
        )

    assert "delete" in granted, "the delete permission was never checked"


@pytest.mark.asyncio
async def test_a_dataset_collaborator_may_update_a_row_they_do_not_own(monkeypatch):
    """Dataset permissions authorize this path, not Data.owner_id.

    datasets.delete_data lets a collaborator holding the dataset ACL delete a
    row the dataset owner ingested, and the full fallback reaches the row
    through it. Rejecting the same caller here made the permission update()
    demanded depend on which branch it took — and the incremental branch, the
    default one, was the stricter.
    """
    from cognee.api.v1.update import incremental

    data_id, dataset_id, owner_id = uuid4(), uuid4(), uuid4()
    collaborator = SimpleNamespace(id=uuid4())

    class _Context:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class _Adapter:
        supports_incremental_chunk_updates = True

    class _Vector:
        supports_payload_update = True

    seen_owner = {}

    def _context(_dataset_id, user_id):
        seen_owner["user_id"] = user_id
        return _Context()

    monkeypatch.setattr(incremental, "get_graph_engine", AsyncMock(return_value=_Adapter()))
    monkeypatch.setattr(incremental, "get_vector_engine_async", AsyncMock(return_value=_Vector()))
    monkeypatch.setattr(
        incremental,
        "get_authorized_dataset",
        AsyncMock(return_value=SimpleNamespace(id=dataset_id, owner_id=owner_id)),
    )
    monkeypatch.setattr(
        incremental, "get_dataset_data", AsyncMock(return_value=[SimpleNamespace(id=data_id)])
    )
    # The row belongs to the dataset owner, not the caller.
    get_data = AsyncMock(
        return_value=SimpleNamespace(
            id=data_id,
            owner_id=owner_id,
            raw_data_location="old.txt",
            system_metadata=None,
            extension="txt",
            mime_type="text/plain",
            name="doc",
        )
    )
    monkeypatch.setattr(incremental, "get_data", get_data)
    monkeypatch.setattr(incremental, "dataset_lock", lambda _dataset_id: _Context())
    monkeypatch.setattr(incremental, "set_database_global_context_variables", _context)
    monkeypatch.setattr(incremental, "stores_provenance_in_graph", AsyncMock(return_value=True))
    run_incremental = AsyncMock(return_value={"status": "updated"})
    monkeypatch.setattr(incremental, "_run_incremental_update", run_incremental)

    result = await incremental_update(
        data_id, "replacement", dataset_id, user=collaborator, chunker=TextChunker
    )

    assert result == {"status": "updated"}
    run_incremental.assert_awaited()
    assert get_data.await_args.kwargs["verify_owner"] is False, (
        "row ownership must not gate a caller the dataset ACL already authorized"
    )
    assert seen_owner["user_id"] == owner_id, (
        "the dataset's databases resolve by dataset owner, as in run_tasks and delete_data"
    )


@pytest.mark.asyncio
async def test_the_recorded_budget_lookup_reads_the_dataset_owners_store(monkeypatch):
    """The refusal path reads the same store the incremental path writes.

    recorded_chunk_budget hands the full rebuild the token budget the stored
    chunks were cut against. Opening the dataset as the CALLER sent a
    collaborator's lookup to a different per-user store, where it found no
    chunks and reported "no recorded budget" — so the rebuild silently cut the
    document at the current default, which is the granularity drift this
    helper exists to prevent.
    """
    from cognee.api.v1.update import incremental

    data_id, dataset_id, owner_id = uuid4(), uuid4(), uuid4()
    collaborator = SimpleNamespace(id=uuid4())

    class _Context:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    seen_owner = {}

    def _context(_dataset_id, user_id):
        seen_owner["user_id"] = user_id
        return _Context()

    monkeypatch.setattr(
        incremental,
        "get_authorized_dataset",
        AsyncMock(return_value=SimpleNamespace(id=dataset_id, owner_id=owner_id)),
    )
    monkeypatch.setattr(incremental, "set_database_global_context_variables", _context)
    monkeypatch.setattr(
        incremental,
        "_get_stored_chunks",
        AsyncMock(return_value=[{"id": str(uuid4()), "max_chunk_tokens": 512}]),
    )
    monkeypatch.setattr(incremental, "get_max_chunk_tokens", AsyncMock(return_value=8192))

    budget = await incremental.recorded_chunk_budget(data_id, dataset_id, collaborator)

    assert budget == 512, "the document's recorded budget must survive the fallback"
    assert seen_owner["user_id"] == owner_id, (
        "the budget lookup resolves the dataset's store by dataset owner, like the write path"
    )


@pytest.mark.asyncio
async def test_the_recorded_budget_lookup_never_fails_the_update(monkeypatch):
    """It is an optimization on the fallback path, so it degrades, never raises."""
    from cognee.api.v1.update import incremental
    from cognee.modules.users.exceptions import PermissionDeniedError

    monkeypatch.setattr(
        incremental,
        "get_authorized_dataset",
        AsyncMock(side_effect=PermissionDeniedError("nope")),
    )

    assert (
        await incremental.recorded_chunk_budget(uuid4(), uuid4(), SimpleNamespace(id=uuid4()))
        is None
    )


@pytest.mark.asyncio
async def test_fresh_chunks_are_extracted_in_bounded_batches(monkeypatch):
    """A big edit must not become one oversized, all-or-nothing extraction.

    The cognify pipeline bounds this through the task machinery
    (task_config={"batch_size": ...}); this path does not run through it, so
    the slicing is explicit and needs its own guard. Unbounded, a rewrite of
    most of a large document sends every replacement chunk into a single call
    with no intermediate progress.
    """
    from cognee.api.v1.update import incremental
    from cognee.modules.chunking.chunk_policy import ChunkPlan

    batches = []

    async def _extract(chunks, **_kwargs):
        batches.append(len(chunks))
        return []

    monkeypatch.setattr(incremental, "extract_graph_and_summarize", _extract)
    monkeypatch.setattr(incremental, "add_data_points", AsyncMock())
    monkeypatch.setattr(incremental, "_resolve_extraction_config", lambda: None)
    monkeypatch.setattr(incremental, "publish_updated_data", AsyncMock())
    monkeypatch.setattr(incremental, "delete_chunks_incremental", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        incremental,
        "get_cognify_config",
        lambda: SimpleNamespace(
            chunks_per_batch=3,
            triplet_embedding=False,
            summary_method="llm",
        ),
    )

    # Position and text are what every fresh chunk carries; the writer reads
    # both to place the document's date hints.
    fresh = [
        SimpleNamespace(id=uuid4(), chunk_size=1, chunk_index=i, text=f"chunk {i}")
        for i in range(7)
    ]
    bundle = {
        "staged": SimpleNamespace(content_hash="staged-hash"),
        "document": SimpleNamespace(id=uuid4(), belongs_to_set=None, source_node_set=None),
        "stored_chunks": [],
        "plan": ChunkPlan(fresh=fresh, regions=1),
        "data_item": SimpleNamespace(id=uuid4()),
    }

    await incremental._write_and_publish(
        bundle, uuid4(), SimpleNamespace(id=uuid4()), None, None, None, uuid4(), TextChunker
    )

    assert batches == [3, 3, 1], f"expected bounded batches of 3, got {batches}"


@pytest.mark.asyncio
async def test_undecodable_stored_text_is_a_refusal_not_a_crash(tmp_path):
    """A pre-0.3.7 row pointing at binary content falls back instead of 500ing."""
    from cognee.api.v1.update.incremental import _read_processed_text

    binary = tmp_path / "legacy.bin"
    binary.write_bytes(b"caf\xe9 latin-1 bytes, not utf-8")

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await _read_processed_text(str(binary))

    assert raised.value.reason is RefusalReason.UNREADABLE_TEXT


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("system_metadata", "route"),
    [({"source": "code"}, "code"), ({"source": "dlt_source"}, "dlt_source")],
)
async def test_chunkless_routes_refuse_before_reading_the_graph(
    monkeypatch, system_metadata, route
):
    """Code files and DLT manifests are built by routes that keep no chunks.
    The refusal must name the route, not report the document as uncognified,
    and must come before the stored chunks are read."""
    from cognee.api.v1.update import incremental

    data_id, dataset_id = uuid4(), uuid4()

    async def _authorize(_user, _dataset_id, _permission):
        return SimpleNamespace(id=dataset_id, owner_id=uuid4())

    monkeypatch.setattr(incremental, "get_authorized_dataset", _authorize)
    monkeypatch.setattr(
        incremental, "get_dataset_data", AsyncMock(return_value=[SimpleNamespace(id=data_id)])
    )
    monkeypatch.setattr(
        incremental,
        "get_data",
        AsyncMock(
            return_value=SimpleNamespace(
                id=data_id,
                raw_data_location="old.txt",
                system_metadata=system_metadata,
                extension="py" if route == "code" else "json",
                mime_type="text/plain",
                name="doc",
            )
        ),
    )

    class _Adapter:
        supports_incremental_chunk_updates = True

    monkeypatch.setattr(incremental, "get_graph_engine", AsyncMock(return_value=_Adapter()))
    stored_chunks = AsyncMock()
    monkeypatch.setattr(incremental, "_get_stored_chunks", stored_chunks)
    run_incremental = AsyncMock()
    monkeypatch.setattr(incremental, "_run_incremental_update", run_incremental)

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental_update(
            data_id,
            "replacement",
            dataset_id,
            user=SimpleNamespace(id=uuid4()),
            chunker=TextChunker,
        )

    assert raised.value.reason is RefusalReason.NO_BASELINE
    assert f"{route} cognify route" in str(raised.value)
    assert "rebuilt" in str(raised.value)
    stored_chunks.assert_not_awaited()
    run_incremental.assert_not_awaited()


@pytest.mark.asyncio
async def test_chunks_from_an_unfinished_cognify_are_no_baseline(monkeypatch):
    """A cognify killed after the early chunk write (SDK-397) leaves entity-less
    chunks that tile and are v2-owned; they must not seed an incremental update."""
    from cognee.api.v1.update import incremental
    from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus

    run_id = uuid4()
    snapshot = SimpleNamespace(source_run_ids=[str(run_id)])
    monkeypatch.setattr(
        incremental,
        "get_latest_pipeline_run",
        AsyncMock(
            return_value=SimpleNamespace(
                status=PipelineRunStatus.DATASET_PROCESSING_STARTED,
                pipeline_name="indexing_pipeline",
            )
        ),
    )
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=False))

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental._require_chunk_writers_completed({"chunk": snapshot}, uuid4(), uuid4())

    assert raised.value.reason is RefusalReason.NO_BASELINE
    assert str(run_id) in str(raised.value)


@pytest.mark.asyncio
async def test_chunks_from_completed_or_unstamped_runs_are_a_baseline(monkeypatch):
    from cognee.api.v1.update import incremental
    from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus

    completed = AsyncMock(
        return_value=SimpleNamespace(status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED)
    )
    monkeypatch.setattr(incremental, "get_latest_pipeline_run", completed)

    await incremental._require_chunk_writers_completed(
        {"a": SimpleNamespace(source_run_ids=[str(uuid4())]), "b": SimpleNamespace()},
        uuid4(),
        uuid4(),
    )
    # Chunks without run ids (older graphs, adapters without run stamping) and
    # unknown run records keep the previous behaviour: no lookup, no refusal.
    await incremental._require_chunk_writers_completed(
        {"c": SimpleNamespace(source_run_ids=[])}, uuid4(), uuid4()
    )
    completed.return_value = None
    await incremental._require_chunk_writers_completed(
        {"d": SimpleNamespace(source_run_ids=[str(uuid4())])}, uuid4(), uuid4()
    )


@pytest.mark.asyncio
async def test_a_failed_run_that_completed_this_document_is_a_baseline(monkeypatch):
    """The indexing run rolls back per item (SDK-397): when another document failed,
    the run is errored, yet this document's chunks were kept and stamped complete."""
    from cognee.api.v1.update import incremental
    from cognee.modules.pipelines.models.PipelineRun import PipelineRunStatus

    data_id, dataset_id, run_id = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(
        incremental,
        "get_latest_pipeline_run",
        AsyncMock(
            return_value=SimpleNamespace(
                status=PipelineRunStatus.DATASET_PROCESSING_ERRORED,
                pipeline_name="indexing_pipeline",
            )
        ),
    )
    stamped = AsyncMock(return_value=True)
    monkeypatch.setattr(incremental, "is_data_processed", stamped)
    snapshot = {"chunk": SimpleNamespace(source_run_ids=[str(run_id)])}

    await incremental._require_chunk_writers_completed(snapshot, data_id, dataset_id)
    stamped.assert_awaited_once_with(data_id, dataset_id, "indexing_pipeline")

    # The same run, but this document was one it did not finish: refused.
    stamped.return_value = False
    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental._require_chunk_writers_completed(snapshot, data_id, dataset_id)
    assert raised.value.reason is RefusalReason.NO_BASELINE


@pytest.mark.asyncio
async def test_a_document_without_the_cognify_stamp_is_refused(monkeypatch):
    """Indexed but not extracted (SDK-397): the chunks tile the text and carry v2
    ownership, yet no entity exists. Only the cognify stamp proves extraction ran,
    so without it the incremental path refuses and the full flow rebuilds."""
    from cognee.api.v1.update import incremental

    data_id, dataset_id = uuid4(), uuid4()
    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=False))

    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await incremental._require_extraction_completed(data_id, dataset_id)

    assert raised.value.reason is RefusalReason.NO_BASELINE
    assert "not been extracted" in str(raised.value)
    incremental.is_data_processed.assert_awaited_once_with(data_id, dataset_id)

    monkeypatch.setattr(incremental, "is_data_processed", AsyncMock(return_value=True))
    await incremental._require_extraction_completed(data_id, dataset_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_ids, refused",
    [
        ([None, None], False),  # stored before chunks carried an id
        ([None, "text_chunker_v1"], False),  # such a document TextChunker has edited since
        (["text_chunker_v1", "section_chunker_v1"], True),  # part cut by another chunker
        ([None, "section_chunker_v1"], True),
    ],
)
async def test_text_chunker_does_not_patch_a_document_another_chunker_cut_part_of(
    monkeypatch, stored_ids, refused
):
    """Only this chunker's id and no id count as its own; any other id is refused."""
    plan_with, _ = _stub_staging(monkeypatch, _stored_with_ids(*stored_ids))

    if refused:
        with pytest.raises(IncrementalUpdateNotPossible) as raised:
            await plan_with(TextChunker)
        assert raised.value.reason is RefusalReason.UNSUPPORTED_CHUNKER
        assert "section_chunker_v1" in str(raised.value)
    else:
        with pytest.raises(RuntimeError, match="reached the planner"):
            await plan_with(TextChunker)


@pytest.mark.asyncio
async def test_a_chunker_class_that_is_not_a_chunker_subclass_is_still_compared(monkeypatch):
    """extract_chunks_from_documents takes any class with read(); such a class has no chunker_id."""

    class DuckChunker:
        def __init__(self, document, get_text, max_chunk_size):
            pass

        async def read(self):
            return
            yield

    plan_with, _ = _stub_staging(monkeypatch, _stored_with_ids(None))
    with pytest.raises(RuntimeError, match="reached the planner"):
        await plan_with(DuckChunker)

    plan_with, _ = _stub_staging(monkeypatch, _stored_with_ids("text_chunker_v1"))
    with pytest.raises(IncrementalUpdateNotPossible) as raised:
        await plan_with(DuckChunker)
    assert raised.value.reason is RefusalReason.UNSUPPORTED_CHUNKER


@pytest.mark.parametrize(
    "source_mime_type, stored_id, planned_with",
    [("text/markdown", "section_chunker_test", "SectionChunker"), ("text/plain", None, None)],
    ids=["matched_by_a_rule", "no_rule"],
)
@pytest.mark.asyncio
async def test_update_compares_and_plans_with_the_documents_own_chunker(
    monkeypatch, source_mime_type, stored_id, planned_with
):
    """A rule cut the markdown file with SectionChunker; the call resolved TextChunker.

    Compared with TextChunker the document would be refused and rebuilt on every
    update. A document no rule matches keeps TextChunker and its stored chunks.
    """
    from cognee.api.v1.update import incremental
    from cognee.modules.chunking import chunker_registry

    class SectionChunker(TextChunker):
        chunker_id = "section_chunker_test"

    monkeypatch.setattr(chunker_registry, "registered_chunkers", {"TextChunker": TextChunker})
    monkeypatch.setattr(chunker_registry, "chunkers_by_type", {})
    monkeypatch.delenv("CHUNKER_BY_TYPE", raising=False)
    chunker_registry.register_chunker("SectionChunker", SectionChunker, for_types=["text/markdown"])

    plan_with, planner = _stub_staging(
        monkeypatch, _stored_with_ids(stored_id or TextChunker.chunker_id)
    )
    monkeypatch.setattr(
        incremental,
        "_build_document",
        lambda *a, **k: SimpleNamespace(id=uuid4(), source_mime_type=source_mime_type),
    )

    with pytest.raises(RuntimeError, match="reached the planner"):
        await plan_with(TextChunker)

    (request,), _ = planner.await_args
    expected = SectionChunker if planned_with else TextChunker
    assert request.chunker_cls is expected
