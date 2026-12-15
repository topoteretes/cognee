"""Engine wiring against a real SQLite relational DB (LLM-free mocks at the seams).

Covers the FR-0032 P1 acceptance fixture: adopt, preview the A-E drift,
apply it with pinned adds, and confirm a quiet re-apply does nothing.
"""

from types import SimpleNamespace
from uuid import UUID, uuid4, uuid5

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.modules.data.models import Data
from cognee.modules.integrations import credentials as credentials_store
from cognee.modules.integrations.local_folder import service
from cognee.modules.integrations.local_folder.models import (
    LocalFolderSourceMember,
    LocalFolderSyncRun,
    LocalFolderSyncRunFile,
)
from cognee.modules.integrations.local_folder.overlap import check_and_lock_overlap
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential


@pytest_asyncio.fixture
async def db(monkeypatch, tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'lf.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: (
                IntegrationCredential.__table__.create(sync_conn, checkfirst=True),
                LocalFolderSourceMember.__table__.create(sync_conn, checkfirst=True),
                LocalFolderSyncRun.__table__.create(sync_conn, checkfirst=True),
                LocalFolderSyncRunFile.__table__.create(sync_conn, checkfirst=True),
                Data.__table__.create(sync_conn, checkfirst=True),
            )
        )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    fake_engine = SimpleNamespace(get_async_session=sessions)
    monkeypatch.setattr(service, "get_relational_engine", lambda: fake_engine)
    monkeypatch.setattr(credentials_store, "get_relational_engine", lambda: fake_engine)
    yield sessions
    await engine.dispose()


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".cognee").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", str(tmp_path))
    for slot in (1, 2, 3):
        monkeypatch.delenv(f"COGNEE_SOURCE_{slot}_HOST", raising=False)
    root = tmp_path / "docs"
    root.mkdir()

    async def _authorized(*args, **kwargs):
        return _dataset(dataset_id_holder[0])

    monkeypatch.setattr(service, "get_authorized_dataset", _authorized)
    return SimpleNamespace(root=root, user=SimpleNamespace(id=uuid4()), dataset_id=uuid4())


dataset_id_holder = [None]


def _dataset(dataset_id):
    return SimpleNamespace(id=dataset_id)


def _write(root, name, text):
    (root / name).write_text(text, encoding="utf-8")


async def _seed_adoptable(sessions, world):
    """A-D ingested before the source exists, at their original locations."""
    ids = {}
    async with sessions() as session:
        for name in ("A.md", "B.md", "C.md", "D.md"):
            row = Data(
                id=uuid4(),
                dataset_id=world.dataset_id,
                owner_id=world.user.id,
                name=name,
                content_hash=service.hash_file(world.root / name),
                original_data_location=(world.root / name).resolve().as_uri(),
                pipeline_status={
                    "cognify_pipeline": {str(world.dataset_id): "DATA_ITEM_PROCESSING_COMPLETED"}
                },
            )
            session.add(row)
            ids[name] = row.id
        await session.commit()
    return ids


@pytest.mark.asyncio
async def test_fixture_preview_apply_and_quiet_reapply(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    for name, text in (
        ("A.md", "alpha"),
        ("B.md", "bravo"),
        ("C.md", "charlie"),
        ("D.md", "delta"),
    ):
        _write(world.root, name, text)
    original_ids = await _seed_adoptable(db, world)

    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"A.md", "B.md", "C.md", "D.md"}
    assert members["A.md"].data_id == original_ids["A.md"]

    # Disk drift: A edited, B deleted, C renamed (identical bytes), E added.
    _write(world.root, "A.md", "alpha edited")
    (world.root / "B.md").unlink()
    (world.root / "C.md").rename(world.root / "C2.md")
    _write(world.root, "E.md", "echo")

    # Apply before preview is refused by the guard through the run record.
    blocked = await service.execute_run(
        credential, mode="apply", trigger="ui", actor_user=world.user
    )
    assert blocked.state == "blocked"
    assert blocked.error_class == "requires_preview"

    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    assert preview.counts["new"] == 2
    assert preview.counts["changed"] == 1
    assert preview.counts["missing"] == 2
    assert preview.counts["unchanged"] == 1
    # Preview wrote nothing.
    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"A.md", "B.md", "C.md", "D.md"}

    added: list = []
    cognify_calls: list = []
    forgotten: list = []

    async def fake_add(**kwargs):
        added.append(kwargs["data"])
        return {}

    async def fake_cognify(**kwargs):
        cognify_calls.append(kwargs)
        return {world.dataset_id: SimpleNamespace(pipeline_run_id=uuid4())}

    async def fake_update(**kwargs):
        return {"status": "incremental"}

    async def fake_forget(**kwargs):
        forgotten.append(kwargs["data_id"])
        return {}

    async def fake_terminal(*args):
        return "completed"

    async def fake_refresh(source_id, dataset_id):
        async with db() as session:
            from sqlalchemy import select

            rows = (await session.execute(select(LocalFolderSourceMember))).scalars().all()
            for row in rows:
                row.processed = True
            await session.commit()

    import importlib

    add_pkg = importlib.import_module("cognee.api.v1.add")
    cognify_pkg = importlib.import_module("cognee.api.v1.cognify")
    forget_pkg = importlib.import_module("cognee.api.v1.forget")
    update_pkg = importlib.import_module("cognee.api.v1.update")

    monkeypatch.setattr(add_pkg, "add", fake_add)
    monkeypatch.setattr(cognify_pkg, "cognify", fake_cognify)
    monkeypatch.setattr(update_pkg, "update", fake_update)
    monkeypatch.setattr(forget_pkg, "forget", fake_forget)
    monkeypatch.setattr(service, "_await_cognify_terminal", fake_terminal)
    monkeypatch.setattr(service, "_refresh_processed_flags", fake_refresh)
    monkeypatch.setattr(service, "_maybe_improve", lambda *a: _noop())

    run = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run.state == "done", run.error_message
    assert run.baseline_preview_run_id == preview.id

    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"A.md", "C2.md", "D.md", "E.md"}
    # A keeps its adopted data_id; C2 is the pinned id for its new path.
    assert members["A.md"].data_id == original_ids["A.md"]
    source_id = service.source_id_of(credential)
    assert members["C2.md"].data_id == uuid5(source_id, "C2.md")
    # Adds carried upload-shaped handles to staged copies (never staged
    # paths, which strict ingest refuses on the team stack; raw bytes in a
    # DataItem are unsupported by the saver) pinned to the deterministic ids.
    assert added and all(
        type(item.data).__name__ == "UploadFile" and item.data.filename for item in added
    )
    assert {item.data_id for item in added} == {
        members["C2.md"].data_id,
        members["E.md"].data_id,
    }
    # Cognify ran only for the new documents (C2, E), in the background.
    assert len(cognify_calls) == 1
    assert set(cognify_calls[0]["data_ids"]) == {
        members["C2.md"].data_id,
        members["E.md"].data_id,
    }
    assert cognify_calls[0]["run_in_background"] is True
    assert set(forgotten) == {original_ids["B.md"], original_ids["C.md"]}

    # A second apply with no disk change: nothing new, no LLM-facing calls.
    added.clear()
    cognify_calls.clear()
    run2 = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run2.state == "done"
    assert run2.counts["new"] == 0
    assert run2.counts["changed"] == 0
    assert run2.counts["incomplete"] == 0
    assert run2.counts["missing"] == 0
    assert added == []
    assert cognify_calls == []


async def _noop():
    return None


@pytest.mark.asyncio
async def test_overlap_inside_existing_root_is_conflict(db, world):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    assert credential is not None
    inner = world.root / "sub"
    inner.mkdir()
    with pytest.raises(service.SourceConflictError):
        await check_and_lock_overlap(world.dataset_id, inner)
    with pytest.raises(service.SourceConflictError):
        await service.create_source(world.user, root=str(inner), dataset_id=world.dataset_id)


@pytest.mark.asyncio
async def test_failed_add_closes_run_failed_and_retries_next_apply(db, world, monkeypatch):
    """Regression (live 2026-12-15): staged-path adds failed strict ingest,
    yet the run closed `done` and the tile read "Synced" over planned counts.
    A failing add must close the run `failed` and leave no member row, so the
    next apply retries the file as `new`."""
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "only.md", "content")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done" and preview.counts["new"] == 1

    import cognee.api.v1.add as add_pkg
    import cognee.api.v1.cognify as cognify_pkg

    async def failing_add(**kwargs):
        raise RuntimeError("outside allowed roots (simulated strict refusal)")

    async def fake_cognify(**kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("cognify must not run when every add failed")

    monkeypatch.setattr(add_pkg, "add", failing_add)
    monkeypatch.setattr(cognify_pkg, "cognify", fake_cognify)
    monkeypatch.setattr(service, "_maybe_improve", lambda *a: _noop())

    run = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run.state == "failed"
    assert run.applied_counts == {}
    members = await service.load_members(service.source_id_of(credential))
    assert members == {}


@pytest.mark.asyncio
async def test_await_cognify_terminal_reads_real_pipeline_status_enum(monkeypatch):
    """Regression (live 2026-12-15): the poll referenced
    DATASET_PROCESSING_COMPLETE (no such member) and died with AttributeError
    on its first check, after adds had landed but before the run could close."""
    from types import SimpleNamespace as _NS
    from uuid import uuid4 as _uuid4

    from cognee.modules.pipelines.models import PipelineRunStatus

    async def fake_latest(dataset_id, pipeline_name):
        return _NS(
            pipeline_run_id=_uuid4(),
            status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
        )

    async def fake_stop(run_id):
        return False

    monkeypatch.setattr(
        "cognee.modules.pipelines.methods.get_pipeline_run_by_dataset", fake_latest
    )
    monkeypatch.setattr(service, "_stop_requested", fake_stop)
    outcome = await service._await_cognify_terminal(uuid4(), uuid4(), uuid4())
    assert outcome == "completed"
