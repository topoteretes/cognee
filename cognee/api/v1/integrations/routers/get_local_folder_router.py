"""Local-folder routes (FR-0032): sources, previews, syncs, runs, per-item actions.

Mounted under ``/api/v1/integrations`` ahead of the generic ``{provider}``
routes. The schedule itself is the generic sync-policy surface
(``GET|PUT|DELETE /local_folder/sync/policy?account_id=<source id>``,
``pause``/``resume``) — no second scheduler lives here.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.methods import get_authorized_dataset
from cognee.modules.integrations.background import spawn_background
from cognee.modules.integrations.local_folder import service
from cognee.modules.integrations.local_folder.models import (
    LocalFolderSyncRun,
    LocalFolderSyncRunFile,
)
from cognee.modules.integrations.local_folder.mounts import browse, mounts_view
from cognee.modules.integrations.local_folder.options import LocalFolderOptions
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User


class LocalFolderOptionsIn(BaseModel):
    documents_only: bool | None = None
    processing_mode: str | None = None
    data_per_batch: int | None = None
    chunks_per_batch: int | None = None
    node_set: list[str] | None = None
    exclude: list[str] | None = None
    cogneeignore_choice: str | None = None
    custom_cogneeignore_text: str | None = None
    cogneeignore_template_version: int | None = None

    def merged_over(self, current: LocalFolderOptions) -> LocalFolderOptions:
        data = {**current.to_dict(), **self.model_dump(exclude_unset=True)}
        return LocalFolderOptions.from_dict(data)


class CreateSourceIn(BaseModel):
    root: str
    dataset_id: UUID
    options: LocalFolderOptionsIn | None = None


class StartRunIn(BaseModel):
    trigger: str = "ui"


def _http(error: Exception) -> HTTPException:
    # Specific engine errors first: SourceConflictError and BlockedRunError
    # subclass RuntimeError, so the generic server-configuration branch must
    # come last or every 409/422 below would surface as a 503.
    if isinstance(error, service.SourceConflictError):
        return HTTPException(status_code=409, detail=str(error))
    if isinstance(error, service.SourcePermissionError):
        return HTTPException(status_code=403, detail=str(error))
    if isinstance(error, service.BlockedRunError):
        if error.reason.startswith("cogneeignore"):
            # Structured gate refusal (FR-0033): the UI branches on `code`.
            return HTTPException(
                status_code=422, detail={"code": error.reason, "message": error.message}
            )
        return HTTPException(status_code=422, detail=error.message)
    if isinstance(error, LookupError):
        return HTTPException(status_code=404, detail=str(error))
    if isinstance(error, ValueError):
        return HTTPException(status_code=422, detail=str(error))
    if isinstance(error, RuntimeError):
        # Server misconfiguration (e.g. INTEGRATION_CREDENTIALS_KEY unset):
        # say so plainly instead of an opaque 500 the UI cannot action.
        return HTTPException(status_code=503, detail=f"Server configuration: {error}")
    return HTTPException(status_code=500, detail=str(error))


async def _source_or_404(user: User, source_id: UUID):
    credential = await service.get_source_credential(user, source_id)
    if credential is None:
        # A source another user owns is a 404, never a leak; but a caller who
        # can read the dataset may list/read it (FR-0032 permissions).
        async with get_relational_engine().get_async_session() as session:
            from cognee.modules.integrations.models.IntegrationCredential import (
                IntegrationCredential,
            )

            credential = (
                await session.execute(
                    select(IntegrationCredential).where(
                        IntegrationCredential.provider == service.PROVIDER,
                        IntegrationCredential.provider_account_id == str(source_id),
                        IntegrationCredential.status == "active",
                    )
                )
            ).scalar_one_or_none()
        if credential is None:
            raise HTTPException(status_code=404, detail="Unknown local folder source")
        dataset_id = UUID(str(service.metadata_of(credential)["dataset_id"]))
        if await get_authorized_dataset(user, dataset_id, "read") is None:
            raise HTTPException(status_code=403, detail="Not authorized to read this source")
    return credential


async def _require(user: User, credential, permission: str) -> None:
    dataset_id = UUID(str(service.metadata_of(credential)["dataset_id"]))
    if await get_authorized_dataset(user, dataset_id, permission) is None:
        raise HTTPException(status_code=403, detail=f"Not authorized to {permission} this dataset")


def get_local_folder_router() -> APIRouter:
    router = APIRouter()

    @router.get("/local_folder/mounts")
    async def mounts(user: User = Depends(get_authenticated_user)):
        return mounts_view()

    @router.get("/local_folder/browse")
    async def browse_mounts(path: str | None = None, user: User = Depends(get_authenticated_user)):
        try:
            return browse(path)
        except service.BlockedRunError as error:
            raise _http(error) from error

    @router.get("/local_folder/cogneeignore-template")
    async def cogneeignore_template(user: User = Depends(get_authenticated_user)):
        """FR-0033: the standard template, for download onto read-only mounts.

        Content-Disposition pins the exact hidden filename so browsers do not
        append `.txt` (a leading-dot, extension-less name saved via Blob
        otherwise arrives as `cogneeignore.txt`, which the gate cannot see).
        """
        from cognee.tasks.ingestion.ignore import DEFAULT_COGNEEIGNORE_TEXT

        return PlainTextResponse(
            DEFAULT_COGNEEIGNORE_TEXT,
            headers={"Content-Disposition": 'attachment; filename=".cogneeignore"'},
        )

    @router.get("/local_folder/cogneeignore-template.zip")
    async def cogneeignore_template_zip(user: User = Depends(get_authenticated_user)):
        """FR-0033 iteration 2: browsers strip leading dots from download names
        (and append `.txt`), so the exact dotfile travels inside an archive
        whose single entry is `.cogneeignore`; the outer name needs no dot."""
        import io
        import zipfile

        from cognee.tasks.ingestion.ignore import DEFAULT_COGNEEIGNORE_TEXT

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(".cogneeignore", DEFAULT_COGNEEIGNORE_TEXT)
        return Response(
            buffer.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="cogneeignore.zip"'},
        )

    @router.get("/local_folder/sources/{source_id}/cogneeignore-state")
    async def cogneeignore_state(source_id: UUID, user: User = Depends(get_authenticated_user)):
        """FR-0033 probe for UI gating: present / writable here / host path."""
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "read")
        return await service.cogneeignore_state(credential)

    @router.get("/local_folder/detected")
    async def detected_mappings(user: User = Depends(get_authenticated_user)):
        mappings = await service.detect_mappings(user)
        return {
            "detected": [
                {
                    "dataset_id": str(mapping.dataset_id),
                    "dataset_name": mapping.dataset_name,
                    "folder_path": mapping.folder_path,
                    "root_uri": mapping.root_uri,
                    "document_count": mapping.document_count,
                }
                for mapping in mappings
            ]
        }

    @router.post("/local_folder/sources", status_code=201)
    async def create_source(payload: CreateSourceIn, user: User = Depends(get_authenticated_user)):
        options = (
            payload.options.merged_over(LocalFolderOptions())
            if payload.options
            else LocalFolderOptions()
        )
        try:
            credential = await service.create_source(
                user, root=payload.root, dataset_id=payload.dataset_id, options=options
            )
        except (
            service.SourceConflictError,
            service.BlockedRunError,
            ValueError,
            PermissionError,
            RuntimeError,
        ) as error:
            if isinstance(error, PermissionError) and not isinstance(
                error, service.SourcePermissionError
            ):
                raise HTTPException(status_code=403, detail=str(error)) from error
            raise _http(error) from error  # type: ignore[arg-type]
        return service.source_view(
            credential, await service.latest_run(service.source_id_of(credential))
        )

    @router.get("/local_folder/sources")
    async def list_sources(user: User = Depends(get_authenticated_user)):
        sources = []
        for credential in await service.list_sources(user):
            sources.append(
                service.source_view(
                    credential,
                    await service.latest_run(service.source_id_of(credential)),
                )
            )
        return {"sources": sources}

    @router.get("/local_folder/sources/{source_id}")
    async def get_source(source_id: UUID, user: User = Depends(get_authenticated_user)):
        credential = await _source_or_404(user, source_id)
        return service.source_view(
            credential, await service.latest_run(service.source_id_of(credential))
        )

    @router.patch("/local_folder/sources/{source_id}")
    async def edit_source(
        source_id: UUID,
        payload: LocalFolderOptionsIn,
        user: User = Depends(get_authenticated_user),
    ):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "write")
        options = payload.merged_over(service.options_of(credential))
        try:
            credential = await service.edit_source_options(credential, options)
        except ValueError as error:
            raise _http(error) from error
        return service.source_view(credential, await service.latest_run(source_id))

    @router.post("/local_folder/sources/{source_id}/rebind")
    async def rebind(source_id: UUID, user: User = Depends(get_authenticated_user)):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "write")
        try:
            credential = await service.rebind_source(credential, user)
        except service.BlockedRunError as error:
            raise _http(error) from error
        return service.source_view(credential, await service.latest_run(source_id))

    @router.delete("/local_folder/sources/{source_id}")
    async def remove_source(
        source_id: UUID,
        forget_documents: bool = Query(default=False),
        user: User = Depends(get_authenticated_user),
    ):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "delete" if forget_documents else "write")
        try:
            await service.remove_source(
                credential, forget_documents=forget_documents, actor_user=user
            )
        except service.SourceConflictError as error:
            raise _http(error) from error
        return {"removed": True, "source_id": str(source_id), "forgotten": forget_documents}

    async def _start_run(source_id: UUID, mode: str, payload: StartRunIn | None, user: User):
        payload = payload or StartRunIn()
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "read" if mode == "preview" else "write")
        if await service.active_run(source_id) is not None:
            raise HTTPException(status_code=409, detail="A sync run is already active")
        trigger = payload.trigger if payload.trigger in ("ui", "cli", "api") else "ui"

        async def _run() -> None:
            try:
                await service.execute_run(credential, mode=mode, trigger=trigger, actor_user=user)
            except service.SourceConflictError:
                pass

        spawn_background(_run(), description=f"local_folder {mode} of {source_id}")
        return {"accepted": True, "mode": mode, "source_id": str(source_id)}

    @router.post("/local_folder/sources/{source_id}/preview", status_code=202)
    async def preview(
        source_id: UUID,
        payload: StartRunIn | None = None,
        user: User = Depends(get_authenticated_user),
    ):
        return await _start_run(source_id, "preview", payload, user)

    @router.post("/local_folder/sources/{source_id}/sync", status_code=202)
    async def sync(
        source_id: UUID,
        payload: StartRunIn | None = None,
        user: User = Depends(get_authenticated_user),
    ):
        return await _start_run(source_id, "apply", payload, user)

    @router.post("/local_folder/sources/{source_id}/stop", status_code=202)
    async def stop(source_id: UUID, user: User = Depends(get_authenticated_user)):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "write")
        run = await service.request_stop(source_id)
        if run is None:
            raise HTTPException(status_code=409, detail="No active run to stop")
        return {"stopped": True, "run_id": str(run.id)}

    @router.get("/local_folder/members")
    async def list_members(dataset_id: UUID, user: User = Depends(get_authenticated_user)):
        """Member rows of one dataset: origin badges + per-document actions (FR-0032 P4)."""
        if await get_authorized_dataset(user, dataset_id, "read") is None:
            raise HTTPException(status_code=403, detail="Not authorized to read this dataset")
        members = await service.list_members_for_dataset(dataset_id)
        return {
            "members": [service.member_view(member) for member in members],
            "can_write": await get_authorized_dataset(user, dataset_id, "write") is not None,
            "can_delete": await get_authorized_dataset(user, dataset_id, "delete") is not None,
        }

    @router.get("/local_folder/sources/{source_id}/runs")
    async def list_runs(
        source_id: UUID,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
        user: User = Depends(get_authenticated_user),
    ):
        await _source_or_404(user, source_id)
        async with get_relational_engine().get_async_session() as session:
            rows = (
                (
                    await session.execute(
                        select(LocalFolderSyncRun)
                        .where(LocalFolderSyncRun.source_id == source_id)
                        .order_by(LocalFolderSyncRun.started_at.desc())
                        .offset(offset)
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
        return {"runs": [service.run_view(row) for row in rows]}

    @router.get("/local_folder/runs/{run_id}")
    async def get_run(run_id: UUID, user: User = Depends(get_authenticated_user)):
        async with get_relational_engine().get_async_session() as session:
            run = await session.get(LocalFolderSyncRun, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Unknown run")
        await _source_or_404(user, run.source_id)
        return service.run_view(run)

    @router.get("/local_folder/runs/{run_id}/files")
    async def get_run_files(
        run_id: UUID,
        file_class: str | None = Query(default=None, alias="class"),
        offset: int = Query(0, ge=0),
        limit: int = Query(200, ge=1, le=1000),
        user: User = Depends(get_authenticated_user),
    ):
        async with get_relational_engine().get_async_session() as session:
            run = await session.get(LocalFolderSyncRun, run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Unknown run")
            await _source_or_404(user, run.source_id)
            query = select(LocalFolderSyncRunFile).where(LocalFolderSyncRunFile.run_id == run_id)
            if file_class:
                query = query.where(LocalFolderSyncRunFile.file_class == file_class)
            rows = (
                (
                    await session.execute(
                        query.order_by(LocalFolderSyncRunFile.relative_path)
                        .offset(offset)
                        .limit(limit)
                    )
                )
                .scalars()
                .all()
            )
        return {"files": [service.file_view(row) for row in rows]}

    @router.post("/local_folder/sources/{source_id}/items/{data_id}/resync")
    async def resync_item(
        source_id: UUID, data_id: UUID, user: User = Depends(get_authenticated_user)
    ):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "write")
        try:
            return await service.resync_item(credential, data_id, user)
        except (
            LookupError,
            service.SourceConflictError,
            service.BlockedRunError,
        ) as error:
            raise _http(error) from error

    @router.post("/local_folder/sources/{source_id}/restore-cogneeignore")
    async def restore_cogneeignore(
        source_id: UUID,
        body: dict | None = None,
        user: User = Depends(get_authenticated_user),
    ):
        """FR-0033: rewrite the recorded approved `.cogneeignore` at the source root."""
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "write")
        custom_text = (body or {}).get("custom_cogneeignore_text")
        try:
            return await service.restore_cogneeignore(credential, custom_text)
        except service.BlockedRunError as error:
            raise _http(error) from error

    @router.post("/local_folder/sources/{source_id}/items/{data_id}/forget-and-exclude")
    async def forget_and_exclude(
        source_id: UUID, data_id: UUID, user: User = Depends(get_authenticated_user)
    ):
        credential = await _source_or_404(user, source_id)
        await _require(user, credential, "delete")
        try:
            return await service.forget_and_exclude(credential, data_id, user)
        except (LookupError, service.SourceConflictError) as error:
            raise _http(error) from error

    return router
