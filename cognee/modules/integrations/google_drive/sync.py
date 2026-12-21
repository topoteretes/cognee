"""Sync Drive through the SDK source's incremental, deletion-aware path.

Core owns OAuth, resource selection and dataset ownership. The bundled
connector owns listing, document extraction, cursors and delete tombstones.
"""

from cognee.modules.integrations import ingestion
from cognee.modules.integrations.google_drive import client
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential

GOOGLE_DRIVE_DATASET_PREFIX = "google_drive"
SYNC_STATUS_OK = "ok"
SYNC_STATUS_DEGRADED = "degraded"


def _dataset_name(credential: IntegrationCredential) -> str:
    return ingestion.dataset_name_for_credential(GOOGLE_DRIVE_DATASET_PREFIX, credential)


def _classify_error(error: BaseException) -> str:
    """The count key a failed folder is reported under, from the source's typed error."""
    from cognee.tasks.ingestion.connectors.google_drive import DriveAuthError

    # dlt and remember() wrap the source's error; follow the chain to its end.
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, DriveAuthError):
            return "failed_auth"
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return "failed_ingestion"


async def sync_drive(credential: IntegrationCredential) -> None:
    """Run an initial or manual sync and record its outcome."""
    await ingestion.run_sync("google_drive", credential, _sync_source)


async def _sync_source(
    credential: IntegrationCredential, counts: dict[str, int]
) -> tuple[str, dict[str, int]]:
    from cognee.modules.integrations.google_drive.adapter import access_token_for

    selected = (credential.provider_metadata or {}).get("selected_folder_ids")
    if selected == []:
        await ingestion.retire_resources(
            "google_drive", credential, _dataset_name(credential), set()
        )
        return SYNC_STATUS_OK, {"scanned": 0, "skipped": 0, "failed": 0}
    if selected is not None and (
        not isinstance(selected, list)
        or not all(isinstance(folder, str) and folder for folder in selected)
    ):
        raise ValueError("Drive selection must be a list of folder IDs or null")

    source_factory = ingestion.source_factory("google_drive")
    access_token = await access_token_for(credential)
    service = ingestion.build_service("google_drive", access_token)
    shared_drive_ids: set[str] = set()
    page_token = None
    while True:
        await ingestion.require_active_credential(credential)
        page = await client.list_drives(access_token, page_token)
        shared_drive_ids.update(
            str(drive["id"]) for drive in page.get("drives", []) or [] if drive.get("id")
        )
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    folder_ids = list(dict.fromkeys(selected or ["root", *sorted(shared_drive_ids)]))

    def make_source(folder_id: str, resource_name: str, check_active):
        meta = credential.provider_metadata or {}
        source_kwargs = {
            "folder_id": folder_id,
            "resource_name": resource_name,
            "service": service,
            "service_factory": lambda: ingestion.build_service("google_drive", access_token),
            "check_active": check_active,
            "cogneeignore_choice": meta.get("cogneeignore_choice"),
            "custom_cogneeignore_text": meta.get("custom_cogneeignore_text"),
        }
        if folder_id in shared_drive_ids:
            source_kwargs["shared_drive_id"] = folder_id
        return source_factory(**source_kwargs)

    retained = await ingestion.sync_scopes(
        "google_drive",
        credential,
        counts,
        scopes=folder_ids,
        dataset_name=_dataset_name(credential),
        make_source=make_source,
        classify_error=_classify_error,
    )
    if not ingestion.retirement_blocked(counts):
        await ingestion.retire_resources(
            "google_drive", credential, _dataset_name(credential), retained
        )
    return (
        SYNC_STATUS_DEGRADED if counts["failed"] else SYNC_STATUS_OK,
        counts,
    )
