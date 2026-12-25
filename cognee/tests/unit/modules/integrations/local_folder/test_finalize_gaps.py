"""FR-0032 finalize gaps: concurrency, preview-generation, Stop, lock-wait,
permissions, per-item actions and the scheduled tick.

These cover acceptance criteria that were implemented but unverified when
the 2026-12-15 audit left them open. Fixtures and seed helpers are reused
from ``test_service_engine`` so the A-E world stays one definition.
"""

import asyncio
import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from cognee.api.v1.integrations.routers import get_local_folder_router as lf_router
from cognee.infrastructure.locks import dataset_lock
from cognee.modules.data.models import Data
from cognee.modules.integrations.local_folder import integration as integration_mod
from cognee.modules.integrations.local_folder import service
from cognee.modules.integrations.local_folder.models import (
    LocalFolderSourceMember,
    LocalFolderSyncRun,
)
from cognee.modules.integrations.local_folder.service import (
    BlockedRunError,
    SourceConflictError,
)
from cognee.tests.unit.modules.integrations.local_folder.test_service_engine import (
    _noop,
    _seed_adoptable,
    _write,
    dataset_id_holder,
    db,
    world,
)

__all__ = ["db", "world"]


async def _seed_members(db, world, files: dict[str, str]):
    """Write files to disk and seed their Data rows for adoption."""
    ids = {}
    async with db() as session:
        for name, text in files.items():
            _write(world.root, name, text)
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


def _install_fakes(monkeypatch, db, world, hooks=None):
    """Mock add/cognify/update/forget at their package seams; record calls."""
    hooks = hooks or {}
    calls = {"added": [], "cognify": [], "updated": [], "forgotten": []}

    async def fake_add(**kwargs):
        calls["added"].append(kwargs["data"])
        if "add" in hooks:
            await hooks["add"](kwargs)
        return {}

    async def fake_cognify(**kwargs):
        calls["cognify"].append(kwargs)
        return {world.dataset_id: SimpleNamespace(pipeline_run_id=uuid4())}

    async def fake_update(**kwargs):
        calls["updated"].append(kwargs)
        if "update" in hooks:
            return await hooks["update"](kwargs)
        return {"status": "incremental"}

    async def fake_forget(**kwargs):
        calls["forgotten"].append(kwargs["data_id"])
        if "forget" in hooks:
            await hooks["forget"](kwargs)
        return {}

    async def fake_terminal(*args):
        return "completed"

    async def fake_refresh(source_id, dataset_id):
        async with db() as session:
            rows = (await session.execute(select(LocalFolderSourceMember))).scalars().all()
            for row in rows:
                row.processed = True
            await session.commit()

    monkeypatch.setattr(importlib.import_module("cognee.api.v1.add"), "add", fake_add)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.cognify"), "cognify", fake_cognify)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.update"), "update", fake_update)
    monkeypatch.setattr(importlib.import_module("cognee.api.v1.forget"), "forget", fake_forget)
    monkeypatch.setattr(service, "_await_cognify_terminal", fake_terminal)
    monkeypatch.setattr(service, "_refresh_processed_flags", fake_refresh)
    monkeypatch.setattr(service, "_maybe_improve", lambda *a: _noop())
    return calls


async def _insert_active_run(db, credential, world):
    run = LocalFolderSyncRun(
        connection_id=credential.id,
        source_id=service.source_id_of(credential),
        dataset_id=world.dataset_id,
        mode="apply",
        trigger="ui",
        state="running",
        phase="add",
    )
    async with db() as session:
        session.add(run)
        await session.commit()
        await session.refresh(run)
    return run


async def _set_member_hash(db, relative_path, content_hash):
    async with db() as session:
        row = (
            await session.execute(
                select(LocalFolderSourceMember).where(
                    LocalFolderSourceMember.relative_path == relative_path
                )
            )
        ).scalar_one()
        row.content_hash = content_hash
        await session.commit()


# --------------------------------------------------------------------------- #
# Concurrent creates (serialized across check and insert)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_concurrent_creates_one_wins_other_conflicts(db, world):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    results = await asyncio.gather(
        service.create_source(world.user, root=str(world.root), dataset_id=world.dataset_id),
        service.create_source(world.user, root=str(world.root), dataset_id=world.dataset_id),
        return_exceptions=True,
    )
    created = [r for r in results if not isinstance(r, Exception)]
    conflicts = [r for r in results if isinstance(r, SourceConflictError)]
    assert len(created) == 1
    assert len(conflicts) == 1


# --------------------------------------------------------------------------- #
# Active-run conflict: execute_run raises, router maps to 409, scheduler skips
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_execute_run_conflicts_while_active(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    await _insert_active_run(db, credential, world)
    with pytest.raises(SourceConflictError):
        await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    # The scheduled path swallows the conflict and logs the skipped slot.
    monkeypatch.setattr(integration_mod, "get_user", lambda uid: _user(world))
    await integration_mod.LocalFolderIntegration().sync_now(credential)
    runs = await _all_runs(db, service.source_id_of(credential))
    assert len(runs) == 1  # no second run row was created


async def _user(world):
    return world.user


async def _all_runs(db, source_id):
    async with db() as session:
        return list(
            (
                await session.execute(
                    select(LocalFolderSyncRun).where(LocalFolderSyncRun.source_id == source_id)
                )
            )
            .scalars()
            .all()
        )


def test_router_http_maps_engine_errors_not_503():
    # SourceConflictError/BlockedRunError subclass RuntimeError; the generic
    # server-configuration branch must not swallow their 409/422 mappings.
    assert lf_router._http(SourceConflictError("busy")).status_code == 409
    assert lf_router._http(BlockedRunError("mount_changed", "moved")).status_code == 422
    assert lf_router._http(LookupError("missing")).status_code == 404
    assert lf_router._http(RuntimeError("no key")).status_code == 503


# --------------------------------------------------------------------------- #
# Preview-generation matrix
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stale_preview_after_exclude_edit_does_not_clear(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    assert service.metadata_of(credential)["requires_preview"] is True
    edit_once = {"done": False}

    async def edit_during_scan(*args, **kwargs):
        from cognee.modules.integrations.local_folder.preflight import PreflightResult

        if not edit_once["done"]:
            edit_once["done"] = True
            fresh = await service._fresh_credential(credential.id)
            edited = service.options_of(fresh)
            edited.exclude = ["*.tmp"]
            await service.edit_source_options(fresh, edited)
        return PreflightResult(status="passed")

    monkeypatch.setattr(service, "_scan_staged", edit_during_scan)
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    fresh = await service._fresh_credential(credential.id)
    meta = service.metadata_of(fresh)
    assert meta["preview_generation"] == 2
    assert meta["requires_preview"] is True  # stale preview must not clear it
    # A current preview clears it, and a scheduled apply then proceeds.
    preview2 = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview2.state == "done"
    fresh = await service._fresh_credential(credential.id)
    assert service.metadata_of(fresh)["requires_preview"] is False


@pytest.mark.asyncio
async def test_blocked_and_stopped_previews_never_clear(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    # Blocked: root disappears after creation.
    world.root.rename(world.root.parent / "moved")
    blocked = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert blocked.state == "blocked"
    (world.root.parent / "moved").rename(world.root)
    fresh = await service._fresh_credential(credential.id)
    assert service.metadata_of(fresh)["requires_preview"] is True
    # Stopped: stop lands during the scan; the run closes stopped, still gated.
    source_id = service.source_id_of(credential)

    async def stop_during_scan(*args, **kwargs):
        await service.request_stop(source_id)
        from cognee.modules.integrations.local_folder.preflight import PreflightResult

        return PreflightResult(status="passed")

    monkeypatch.setattr(service, "_scan_staged", stop_during_scan)
    stopped = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert stopped.state == "stopped"
    fresh = await service._fresh_credential(credential.id)
    assert service.metadata_of(fresh)["requires_preview"] is True
    # Scheduled apply while gated: blocked, and the gate stays. (The scan
    # patch is still installed but harmless: guards refuse before scanning.)
    scheduled = await service.execute_run(
        credential, mode="apply", trigger="schedule", actor_user=world.user
    )
    assert scheduled.state == "blocked"
    assert scheduled.error_class == "requires_preview"
    fresh = await service._fresh_credential(credential.id)
    assert service.metadata_of(fresh)["requires_preview"] is True


@pytest.mark.asyncio
async def test_listing_error_blocks_preview_run(db, world):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    sealed = world.root / "sealed"
    sealed.mkdir()
    (sealed / "b.md").write_text("b")
    sealed.chmod(0o000)
    try:
        run = await service.execute_run(
            credential, mode="preview", trigger="ui", actor_user=world.user
        )
    finally:
        sealed.chmod(0o755)
    assert run.state == "blocked"
    assert run.error_class == "listing_error"
    # FR-0035 AC8: the message names the exact failing path.
    assert str(sealed) in run.error_message


@pytest.mark.asyncio
async def test_secret_scan_block_lists_first_five_findings(db, world, monkeypatch):
    from cognee.modules.integrations.local_folder.preflight import PreflightResult

    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    findings = [f"aws-access-token {world.root}/A.md:{line}" for line in range(1, 8)]

    async def blocked_preflight(scan_dir, origin_map):
        return PreflightResult(status="blocked", finding_count=7, details=findings)

    monkeypatch.setattr(service, "run_preflight", blocked_preflight)
    run = await service.execute_run(credential, mode="preview", trigger="ui", actor_user=world.user)

    assert run.state == "blocked"
    assert run.error_class == "secret_scan"
    assert run.error_message == "Blocked by secret scan: " + "; ".join(findings[:5])
    assert "REDACTED" not in run.error_message  # details carry rule and place only


def test_block_messages_without_details_and_with_os_filename():
    from cognee.modules.integrations.local_folder.preflight import PreflightResult

    assert service.scan_block_message(PreflightResult(status="blocked")) == (
        "Blocked by secret scan"
    )
    error = PermissionError(13, "Permission denied", "/sources/1/sealed")
    assert service.listing_block_message(error) == (
        "Listing failed fail-closed: PermissionError: "
        "[Errno 13] Permission denied: '/sources/1/sealed'"
    )
    long_details = [f"rule /sources/1/{'x' * 400}.md:{n}" for n in range(6)]
    message = service.scan_block_message(PreflightResult(status="blocked", details=long_details))
    parts = message.removeprefix("Blocked by secret scan: ").split("; ")
    assert len(parts) == service.SCAN_BLOCK_DETAIL_LIMIT
    assert all(len(part) == service.SCAN_DETAIL_CHARS for part in parts)


# --------------------------------------------------------------------------- #
# Lock boundary: classification re-reads members under the dataset lock
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_apply_waiting_for_lock_sees_replacement(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    ids = await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    calls = _install_fakes(monkeypatch, db, world)
    _write(world.root, "A.md", "alpha edited")
    new_hash = service.hash_file(world.root / "A.md")

    async with dataset_lock(world.dataset_id):
        # A fresh context: dataset_lock is contextvar-reentrant, and a plain
        # create_task would copy this task's ownership token into the child.
        import contextvars

        task = asyncio.create_task(
            service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user),
            context=contextvars.Context(),
        )
        await asyncio.sleep(0.5)
        assert not task.done()  # still waiting for the dataset lock
        # A writer replaces the member while the apply waits: its stored hash
        # now matches disk, so the apply must classify it unchanged.
        await _set_member_hash(db, "A.md", new_hash)
    run = await task
    assert run.state == "done", run.error_message
    assert run.counts["changed"] == 0
    assert run.counts["unchanged"] == 1
    assert calls["updated"] == []
    members = await service.load_members(service.source_id_of(credential))
    assert members["A.md"].data_id == ids["A.md"]


# --------------------------------------------------------------------------- #
# Stop: mid-add (incomplete retried), mid-forget (recorded), failed update
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_stop_mid_add_defers_and_next_apply_completes_incomplete(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    for name, text in (
        ("A.md", "alpha"),
        ("B.md", "bravo"),
        ("C.md", "charlie"),
        ("D.md", "delta"),
    ):
        _write(world.root, name, text)
    await _seed_adoptable(db, world)
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    source_id = service.source_id_of(credential)
    _write(world.root, "A.md", "alpha edited")
    (world.root / "B.md").unlink()
    (world.root / "C.md").rename(world.root / "C2.md")
    _write(world.root, "E.md", "echo")
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"

    stop_once = {"done": False}

    async def stop_on_add(kwargs):
        if not stop_once["done"]:
            stop_once["done"] = True
            await service.request_stop(source_id)

    calls = _install_fakes(monkeypatch, db, world, hooks={"add": stop_on_add})
    run = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run.state == "stopped", run.error_message
    assert run.applied_counts.get("added", 0) >= 1
    assert calls["updated"] == []  # no update phase after stop
    assert calls["forgotten"] == []  # and certainly no forget phase
    members = await service.load_members(source_id)
    assert "B.md" in members and "C.md" in members  # missing rows untouched

    # Next apply with no disk change completes the unfinished members.
    run2 = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run2.state == "done", run2.error_message
    assert run2.counts["incomplete"] >= 1
    assert calls["cognify"], "incomplete members must be cognified on retry"


@pytest.mark.asyncio
async def test_stop_mid_forget_lets_inflight_finish_and_starts_no_other(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    await _seed_members(db, world, {"A.md": "alpha", "B.md": "bravo", "C.md": "charlie"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    source_id = service.source_id_of(credential)
    (world.root / "B.md").unlink()
    (world.root / "C.md").unlink()
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done" and preview.counts["missing"] == 2

    async def stop_on_first_forget(kwargs):
        await service.request_stop(source_id)

    calls = _install_fakes(monkeypatch, db, world, hooks={"forget": stop_on_first_forget})
    run = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run.state == "stopped"
    assert len(calls["forgotten"]) == 1
    assert run.applied_counts.get("forgotten") == 1
    members = await service.load_members(source_id)
    assert len(members) == 2  # A plus the one missing member not yet forgotten


@pytest.mark.asyncio
async def test_failed_update_status_recorded_and_retried(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    _write(world.root, "A.md", "alpha edited")
    edited_hash = service.hash_file(world.root / "A.md")
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done" and preview.counts["changed"] == 1
    attempts = {"n": 0}

    async def flaky_update(kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return {"status": "failed", "error": {"error_class": "BoomError"}}
        return {"status": "incremental"}

    calls = _install_fakes(monkeypatch, db, world, hooks={"update": flaky_update})
    run = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run.state == "failed"
    async with db() as session:
        rows = (
            (
                await session.execute(
                    select(service.LocalFolderSyncRunFile).where(
                        service.LocalFolderSyncRunFile.run_id == run.id
                    )
                )
            )
            .scalars()
            .all()
        )
    failed = [r for r in rows if r.relative_path == "A.md"]
    assert failed and failed[0].outcome == "failed" and failed[0].error_class == "BoomError"
    members = await service.load_members(service.source_id_of(credential))
    assert members["A.md"].content_hash != edited_hash  # not marked applied

    run2 = await service.execute_run(credential, mode="apply", trigger="ui", actor_user=world.user)
    assert run2.state == "done", run2.error_message
    assert run2.applied_counts.get("updated") == 1
    assert len(calls["updated"]) == 2


@pytest.mark.asyncio
async def test_await_cognify_terminal_cancels_on_stop(monkeypatch):
    """Stop during the add-phase cognify cancels through FR-0027 (mocked seam)."""
    from cognee.modules.pipelines.models import PipelineRunStatus

    cancelled: list = []

    async def fake_cancel(dataset_id):
        cancelled.append(dataset_id)

    async def fake_latest(dataset_id, pipeline_name):
        return SimpleNamespace(
            pipeline_run_id=uuid4(), status=PipelineRunStatus.DATASET_PROCESSING_COMPLETED
        )

    async def fake_stop(run_id):
        return True

    monkeypatch.setattr("cognee.modules.cognify.cancel.request_cognify_cancel", fake_cancel)
    monkeypatch.setattr("cognee.modules.pipelines.methods.get_pipeline_run_by_dataset", fake_latest)
    monkeypatch.setattr(service, "_stop_requested", fake_stop)
    outcome = await service._await_cognify_terminal(uuid4(), uuid4(), uuid4())
    assert outcome == "cancelled"
    assert len(cancelled) == 1


# --------------------------------------------------------------------------- #
# Per-item actions and source removal
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_resync_and_forget_and_exclude_nonmember_and_active(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    ids = await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    outsider = uuid4()
    with pytest.raises(LookupError):
        await service.resync_item(credential, outsider, world.user)
    with pytest.raises(LookupError):
        await service.forget_and_exclude(credential, outsider, world.user)
    active = await _insert_active_run(db, credential, world)
    with pytest.raises(SourceConflictError):
        await service.resync_item(credential, ids["A.md"], world.user)
    with pytest.raises(SourceConflictError):
        await service.forget_and_exclude(credential, ids["A.md"], world.user)
    with pytest.raises(SourceConflictError):
        await service.remove_source(credential, forget_documents=True, actor_user=world.user)
    async with db() as session:
        stored = await session.get(LocalFolderSyncRun, active.id)
        await session.delete(stored)
        await session.commit()


@pytest.mark.asyncio
async def test_resync_unchanged_updated_forgotten(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    ids = await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    calls = _install_fakes(monkeypatch, db, world)
    result = await service.resync_item(credential, ids["A.md"], world.user)
    assert result["action"] == "unchanged"
    assert calls["updated"] == []

    _write(world.root, "A.md", "alpha edited")
    result = await service.resync_item(credential, ids["A.md"], world.user)
    assert result["action"] == "updated"
    assert len(calls["updated"]) == 1

    (world.root / "A.md").unlink()
    result = await service.resync_item(credential, ids["A.md"], world.user)
    assert result["action"] == "forgotten"
    members = await service.load_members(service.source_id_of(credential))
    assert members == {}


@pytest.mark.asyncio
async def test_forget_and_exclude_bumps_generation_without_preview_gate(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    ids = await _seed_members(db, world, {"A.md": "alpha", "B.md": "bravo"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    before = service.metadata_of(await service._fresh_credential(credential.id))
    assert before["requires_preview"] is False
    _install_fakes(monkeypatch, db, world)
    result = await service.forget_and_exclude(credential, ids["A.md"], world.user)
    assert result["action"] == "forgotten_and_excluded"
    after = service.metadata_of(await service._fresh_credential(credential.id))
    assert after["preview_generation"] == before["preview_generation"] + 1
    assert after["requires_preview"] is False
    assert "A.md" in after["options"]["exclude"]
    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"B.md"}


@pytest.mark.asyncio
async def test_remove_source_forgets_only_members(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    ids = await _seed_members(db, world, {"A.md": "alpha"})
    upload_id = uuid4()
    async with db() as session:
        session.add(
            Data(
                id=upload_id,
                dataset_id=world.dataset_id,
                owner_id=world.user.id,
                name="upload.md",
                content_hash="uploadhash",
            )
        )
        await session.commit()
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    calls = _install_fakes(monkeypatch, db, world)
    await service.remove_source(credential, forget_documents=True, actor_user=world.user)
    assert calls["forgotten"] == [ids["A.md"]]  # never the upload, never the dataset
    async with db() as session:
        upload = await session.get(Data, upload_id)
        credential_row = await session.get(service.IntegrationCredential, credential.id)
    assert upload is not None
    assert credential_row.status != "active"


# --------------------------------------------------------------------------- #
# Permissions
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_actor_losing_write_is_blocked(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )

    async def read_only_authorized(user, dataset_id, permission):
        return SimpleNamespace(id=dataset_id) if permission == "read" else None

    monkeypatch.setattr(service, "get_authorized_dataset", read_only_authorized)
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"  # read-only may preview
    run = await service.execute_run(
        credential, mode="apply", trigger="schedule", actor_user=world.user
    )
    assert run.state == "blocked"
    assert run.error_class == "permission_denied"


@pytest.mark.asyncio
async def test_router_require_readonly_gets_403(monkeypatch):
    async def deny(user, dataset_id, permission):
        return None

    monkeypatch.setattr(lf_router, "get_authorized_dataset", deny)
    credential = SimpleNamespace(provider_metadata={"dataset_id": str(uuid4())})
    with pytest.raises(lf_router.HTTPException) as raised:
        await lf_router._require(SimpleNamespace(id=uuid4()), credential, "write")
    assert raised.value.status_code == 403


# --------------------------------------------------------------------------- #
# Scheduled tick through the real run_due_syncs with origin background
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_scheduled_tick_applies_and_pause_holds(db, world, monkeypatch):
    dataset_id_holder[0] = world.dataset_id
    await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    calls = _install_fakes(monkeypatch, db, world)
    monkeypatch.setattr(integration_mod, "get_user", lambda uid: _user(world))

    from cognee.modules.integrations.sync_policy import tick as tick_mod
    from cognee.modules.integrations.sync_policy.models import IntegrationSyncPolicy
    from cognee.modules.operations import ORIGIN_BACKGROUND, operation_origin_scope

    fake_engine = SimpleNamespace(get_async_session=db)
    monkeypatch.setattr(tick_mod, "get_relational_engine", lambda: fake_engine)
    async with db() as session, session.bind.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: IntegrationSyncPolicy.__table__.create(sync_conn, checkfirst=True)
        )
    saved = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)
    async with db() as session:
        session.add(
            IntegrationSyncPolicy(
                principal_id=world.user.id,
                credential_id=credential.id,
                interval_minutes=60,
                weekdays=[0, 1, 2, 3, 4, 5, 6],
                timezone="UTC",
                paused=False,
                next_due_at=saved,
            )
        )
        await session.commit()

    started: list[UUID] = []

    async def owned_ids(principal_id):
        return [credential.id]

    async def start(credential_id):
        started.append(credential_id)
        fresh = await service._fresh_credential(credential_id)
        await integration_mod.LocalFolderIntegration().sync_now(fresh)

    with operation_origin_scope(ORIGIN_BACKGROUND):
        count = await tick_mod.run_due_syncs(saved + timedelta(hours=2), owned_ids, start)
    assert count == 1
    assert started == [credential.id]
    runs = await _all_runs(db, service.source_id_of(credential))
    scheduled = [r for r in runs if r.trigger == "schedule"]
    assert scheduled and scheduled[0].state == "done"

    # Paused: the slot is not claimed and nothing starts.
    async with db() as session:
        row = (await session.execute(select(IntegrationSyncPolicy))).scalar_one()
        row.paused = True
        row.next_due_at = saved
        await session.commit()
    started.clear()
    with operation_origin_scope(ORIGIN_BACKGROUND):
        count = await tick_mod.run_due_syncs(saved + timedelta(hours=3), owned_ids, start)
    assert count == 0
    assert started == []
    assert calls["added"] == []


@pytest.mark.asyncio
async def test_rebind_with_existing_members_completes(db, world, monkeypatch):
    """Regression (live 2026-12-17): Rebind crashed in `adopt_existing_rows`
    (`'str' object has no attribute 'relative_path'`) whenever the source
    already had members — the pin updated but adoption/generation never ran,
    and the route returned 500. Rebind must complete and force a preview."""
    dataset_id_holder[0] = world.dataset_id
    await _seed_members(db, world, {"A.md": "alpha"})
    credential = await service.create_source(
        world.user, root=str(world.root), dataset_id=world.dataset_id
    )
    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"A.md"}
    preview = await service.execute_run(
        credential, mode="preview", trigger="ui", actor_user=world.user
    )
    assert preview.state == "done"
    before = service.metadata_of(await service._fresh_credential(credential.id))
    assert before["requires_preview"] is False

    rebound = await service.rebind_source(credential, world.user)
    after = service.metadata_of(rebound)
    assert after["preview_generation"] == before["preview_generation"] + 1
    assert after["requires_preview"] is True
    members = await service.load_members(service.source_id_of(credential))
    assert set(members) == {"A.md"}  # adoption kept the existing member, no dupes


def test_member_view_shape(db, world):
    member = SimpleNamespace(
        data_id=uuid4(),
        source_id=uuid4(),
        dataset_id=world.dataset_id,
        relative_path="A.md",
        processed=True,
    )
    view = service.member_view(member)
    assert view["relative_path"] == "A.md"
    assert view["processed"] is True
    assert UUID(view["data_id"]) == member.data_id


@pytest.mark.asyncio
async def test_scan_staged_passing_run_keeps_report_ref(tmp_path, monkeypatch):
    """A passing sync scan still references its per-run report (FR-0032 P2);
    `_scan_staged` used to discard the batch result and lose the reference."""
    from cognee.modules.integrations.local_folder.classify import CLASS_NEW, ClassifiedFile
    from cognee.modules.integrations.local_folder.preflight import PreflightResult

    root = tmp_path / "root"
    root.mkdir()
    (root / "a.md").write_text("alpha")

    async def fake_run_preflight(scan_dir, origin_map):
        return PreflightResult(status="passed", report_ref="/reports/per-run.json")

    monkeypatch.setattr(service, "run_preflight", fake_run_preflight)
    listing = service.Listing(
        listed={"a.md": service.hash_file(root / "a.md")}, skipped=[], has_entries=True
    )
    rows = [ClassifiedFile("a.md", CLASS_NEW, "add")]
    result = await service._scan_staged(uuid4(), root, rows, listing)
    assert result.status == "passed"
    assert result.report_ref == "/reports/per-run.json"


# --------------------------------------------------------------------------- #
# documents_only default through the HTTP routes (FR-0035)
# --------------------------------------------------------------------------- #


def _route(path: str, method: str):
    router = lf_router.get_local_folder_router()
    return next(r.endpoint for r in router.routes if r.path == path and method in r.methods)


async def _create_through_route(world, body: dict) -> dict:
    """POST a JSON body the way FastAPI parses it, so omitted and null fields stay distinct."""
    dataset_id_holder[0] = world.dataset_id
    _write(world.root, "A.md", "alpha")
    payload = lf_router.CreateSourceIn.model_validate(
        {"root": str(world.root), "dataset_id": str(world.dataset_id), **body}
    )
    return await _route("/local_folder/sources", "POST")(payload, user=world.user)


@pytest.mark.parametrize(
    "pin, body, stored",
    [
        ("true", {}, True),
        ("true", {"options": {}}, True),
        ("true", {"options": {"exclude": [".claude/"]}}, True),
        ("true", {"options": {"documents_only": None}}, True),
        ("true", {"options": {"documents_only": False}}, False),
        ("true", {"options": {"documents_only": True}}, True),
        ("false", {"options": {}}, False),
        ("false", {"options": {"documents_only": True}}, True),
    ],
)
@pytest.mark.asyncio
async def test_create_route_applies_the_documents_only_default(
    db, world, monkeypatch, pin, body, stored
):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", pin)

    view = await _create_through_route(world, body)

    assert view["options"]["documents_only"] is stored


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.asyncio
async def test_edit_route_keeps_documents_only_when_it_is_omitted(db, world, monkeypatch, stored):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    created = await _create_through_route(world, {"options": {"documents_only": stored}})
    source_id = (await service.list_sources(world.user))[0]
    monkeypatch.setattr(lf_router, "_require", lambda *a: _noop())

    view = await _route("/local_folder/sources/{source_id}", "PATCH")(
        service.source_id_of(source_id),
        lf_router.LocalFolderOptionsIn.model_validate({"exclude": ["drafts/"]}),
        user=world.user,
    )

    assert created["options"]["documents_only"] is stored
    assert view["options"]["documents_only"] is stored
    assert view["options"]["exclude"] == ["drafts/"]
