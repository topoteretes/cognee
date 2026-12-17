"""Sync Drive through the SDK source's incremental, deletion-aware path.

Core owns OAuth, resource selection and dataset ownership. The bundled
connector owns listing, document extraction, cursors and delete tombstones.
"""

import asyncio

import aiohttp

from cognee.modules.integrations import ingestion
from cognee.modules.integrations.credentials import ProviderCredentialRevokedError
from cognee.modules.integrations.google.client import GoogleAuthError
from cognee.modules.integrations.google_drive import client
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.shared.logging_utils import get_logger

logger = get_logger("google_drive_sync")

GOOGLE_DRIVE_DATASET_PREFIX = "google_drive"
SYNC_STATUS_OK = "ok"
SYNC_STATUS_DEGRADED = "degraded"
_NETWORK_ERRORS = (asyncio.TimeoutError, TimeoutError, aiohttp.ClientError, ConnectionError)


def _dataset_name(credential: IntegrationCredential) -> str:
    return ingestion.dataset_name_for_credential(GOOGLE_DRIVE_DATASET_PREFIX, credential)


def _unavailable(error: BaseException) -> bool:
    return isinstance(error, _NETWORK_ERRORS) or (
        isinstance(error, GoogleAuthError) and error.retryable
    )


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
    from cognee.modules.integrations.google_drive.adapter import access_token_and_expiry
    from cognee.tasks.ingestion.connectors.google_drive import DriveAuthError, TokenRenewalError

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
    # The token, its expiry and the stored ciphertext it came from, read from one row and
    # swapped as one. Shared by every worker client, so one built after a renewal starts with
    # the new token.
    try:
        grant = await access_token_and_expiry(credential)
    except (GoogleAuthError, *_NETWORK_ERRORS) as error:
        counts["failed_auth"] = 1
        if _unavailable(error):
            counts["retryable_auth"] = 1
        raise
    loop = asyncio.get_running_loop()

    async def renew(stale_token):
        nonlocal grant
        token, _expires_at, ciphertext = grant
        # The current token was refused or expired: renew it even if its stored expiry says it
        # is still valid. An older one was already replaced; the current row is the answer.
        # The per-account lock in ``refreshed_credential`` makes workers that hit it together
        # renew once.
        rejected = ciphertext if stale_token == token else None
        renewed = await access_token_and_expiry(credential, rejected_ciphertext=rejected)
        if renewed[1] is None:
            raise TokenRenewalError("Google Drive token renewal returned no expiry")
        grant = renewed
        return renewed[0], renewed[1]

    def refresh_access_token(stale_token):
        # No timeout, as in ``extraction_checkpoint``: the renewal is one database read and
        # one Google call (bounded by its own timeout), so a stuck database is what would
        # hold this thread, and the sync cannot proceed without that database anyway.
        try:
            return asyncio.run_coroutine_threadsafe(renew(stale_token), loop).result()
        except (Exception, asyncio.CancelledError) as error:
            if isinstance(error, TokenRenewalError):
                raise
            # The class only: the message may carry token material.
            logger.warning("Google Drive token renewal failed (%s)", type(error).__name__)
            raise TokenRenewalError(
                "Google Drive token renewal failed", retryable=_unavailable(error)
            ) from None

    def service_factory():
        # Without a known expiry the client cannot renew; it serves its token until it ends.
        token, expires_at, _ciphertext = grant
        renewable = expires_at is not None
        return ingestion.build_service(
            "google_drive",
            token,
            expires_at=expires_at,
            refresh_access_token=refresh_access_token if renewable else None,
        )

    async def drive_page(page_token):
        token, expires_at, _ = grant
        try:
            return await client.list_drives(token, page_token)
        except GoogleAuthError as error:
            if error.code != "http_401" or expires_at is None:
                raise
        # Replay just the rejected page. A second refusal must stop discovery,
        # since an incomplete list cannot determine which resources to retire.
        token, _ = await renew(token)
        return await client.list_drives(token, page_token)

    shared_drive_ids: set[str] = set()
    page_token = None
    while True:
        await ingestion.require_active_credential(credential)
        try:
            page = await drive_page(page_token)
        except (GoogleAuthError, *_NETWORK_ERRORS) as error:
            counts["failed_unavailable" if _unavailable(error) else "failed_auth"] = 1
            raise
        shared_drive_ids.update(
            str(drive["id"]) for drive in page.get("drives", []) or [] if drive.get("id")
        )
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    folder_ids = list(dict.fromkeys(selected or ["root", *sorted(shared_drive_ids)]))
    service = service_factory()

    def make_source(folder_id: str, resource_name: str, check_active):
        def checkpoint():
            try:
                check_active()
            except ProviderCredentialRevokedError:
                # Only a provider rejection can finish a partial batch. An owner
                # disconnect or a changed owner still aborts the entire load.
                raise DriveAuthError("Google Drive access was revoked") from None

        source_kwargs = {
            "folder_id": folder_id,
            "resource_name": resource_name,
            "service": service,
            "service_factory": service_factory,
            "check_active": checkpoint,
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
