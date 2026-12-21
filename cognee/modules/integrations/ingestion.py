"""Provider-neutral entry points to the SDK-owned DLT document sources.

Hosts (the Cloud pod, the SDK's own syncs) reach every document source through
these functions, keyed by provider. A provider is one entry in ``_PROVIDERS``:
its resource-name prefix, the source factory and a service builder. The table
is static and every heavy import is lazy, so importing this module needs none
of the providers' client libraries.
"""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from typing import Any

# Re-exported so a host reads the failure reason with the other host-facing names. Nothing in
# this module uses them.
from cognee.modules.integrations.failure_reasons import (
    FAILURE_REASONS,
    FailureReason,
    failure_reason,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger("integrations_ingestion")


class RateLimitedError(RuntimeError):
    """A provider refused a call because its rate limit is spent.

    ``retry_after`` is the wait in seconds the provider named, when it named one.
    """

    def __init__(self, *args: object, retry_after: int | None = None) -> None:
        super().__init__(*args)
        self.retry_after = retry_after


@dataclass(frozen=True)
class _Provider:
    prefix: str
    source_module: str
    source_name: str
    # FR-0033: how `.cogneeignore` rules apply to this provider's payloads.
    # "remote-paths": files are the payload — name/pkg deny at listing.
    # "attachments-only": records pass through; downloaded attachments are denied by name.
    # "records-only": no files are downloaded; the FR-0033 folder gate does not apply.
    ignore_policy: str
    service_builder: Callable[[str], Any] | None = None
    # Maps a failure the source raised to the stats key it counted it under, so the host does
    # not count the same failure a second time (see ``sync_scopes``).
    classify_error: Callable[[BaseException], str | None] | None = None


def _google_service_builder(api: str, version: str) -> Callable[[str], Any]:
    def build_service(access_token: str) -> Any:
        """Inject the core-owned OAuth token without a connector-side login flow."""
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        return build(
            api, version, credentials=Credentials(token=access_token), cache_discovery=False
        )

    return build_service


def _linear_service(access_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.linear import build_linear_service

    return build_linear_service(access_token)


def _apollo_service(api_key: str) -> Any:
    from cognee.tasks.ingestion.connectors.apollo import build_apollo_service

    return build_apollo_service(api_key)


def _asana_service(access_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.asana import build_asana_service

    return build_asana_service(access_token)


def _dropbox_service(access_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.dropbox import build_dropbox_service

    return build_dropbox_service(access_token)


def _evernote_service(token: str) -> Any:
    from cognee.tasks.ingestion.connectors.evernote import build_evernote_service

    return build_evernote_service(token)


def _slack_service(access_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.slack import build_slack_service

    return build_slack_service(access_token)


def _vercel_service(access_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.vercel import build_vercel_service

    return build_vercel_service(access_token)


def _granola_service(api_key: str) -> Any:
    from cognee.tasks.ingestion.connectors.granola import build_granola_service

    return build_granola_service(api_key)


def _telegram_service(bot_token: str) -> Any:
    from cognee.tasks.ingestion.connectors.telegram import build_telegram_service

    return build_telegram_service(bot_token)


def _telegram_error(error: BaseException) -> str | None:
    from cognee.tasks.ingestion.connectors.telegram import classify_sync_error

    return classify_sync_error(error)


_PROVIDERS: dict[str, _Provider] = {
    "google_drive": _Provider(
        prefix="google_drive_files",
        source_module="cognee.tasks.ingestion.connectors.google_drive",
        source_name="google_drive_source",
        ignore_policy="remote-paths",
        service_builder=_google_service_builder("drive", "v3"),
    ),
    "gmail": _Provider(
        prefix="gmail_messages",
        source_module="cognee.tasks.ingestion.connectors.gmail",
        source_name="gmail_source",
        ignore_policy="attachments-only",
        service_builder=_google_service_builder("gmail", "v1"),
    ),
    "google_calendar": _Provider(
        prefix="google_calendar_events",
        source_module="cognee.tasks.ingestion.connectors.google_calendar",
        source_name="google_calendar_source",
        ignore_policy="records-only",
        service_builder=_google_service_builder("calendar", "v3"),
    ),
    "linear": _Provider(
        prefix="linear",
        source_module="cognee.tasks.ingestion.connectors.linear",
        source_name="linear_source",
        ignore_policy="records-only",
        service_builder=_linear_service,
    ),
    # ``notion_source`` takes the token itself, so there is no service to build.
    "notion": _Provider(
        prefix="notion_pages",
        source_module="cognee.tasks.ingestion.connectors.notion",
        source_name="notion_source",
        ignore_policy="attachments-only",
    ),
    # No service builder: ``onenote_source`` takes the delegated token itself, and the host
    # injects any HTTP client through ``service=`` or ``http_client=``.
    "onenote": _Provider(
        prefix="onenote",
        source_module="cognee.tasks.ingestion.connectors.onenote",
        source_name="onenote_source",
        ignore_policy="attachments-only",
    ),
    "apollo": _Provider(
        prefix="apollo",
        source_module="cognee.tasks.ingestion.connectors.apollo",
        source_name="apollo_source",
        ignore_policy="records-only",
        service_builder=_apollo_service,
    ),
    "asana": _Provider(
        prefix="asana",
        source_module="cognee.tasks.ingestion.connectors.asana",
        source_name="asana_source",
        ignore_policy="records-only",
        service_builder=_asana_service,
    ),
    # One source per selected folder; the scope is the folder id (``id:...``).
    "dropbox": _Provider(
        prefix="dropbox",
        source_module="cognee.tasks.ingestion.connectors.dropbox",
        source_name="dropbox_source",
        ignore_policy="remote-paths",
        service_builder=_dropbox_service,
    ),
    # SDK-only: Evernote authorizes with OAuth 1.0a, and the builder takes the resulting token
    # (or a developer token), which every Thrift call carries as its first argument.
    "evernote": _Provider(
        prefix="evernote",
        source_module="cognee.tasks.ingestion.connectors.evernote",
        source_name="evernote_source",
        ignore_policy="attachments-only",
        service_builder=_evernote_service,
    ),
    # One resource per channel: the scope is the channel id.
    "slack": _Provider(
        prefix="slack_channel",
        source_module="cognee.tasks.ingestion.connectors.slack",
        source_name="slack_source",
        ignore_policy="attachments-only",
        service_builder=_slack_service,
    ),
    "vercel": _Provider(
        prefix="vercel",
        source_module="cognee.tasks.ingestion.connectors.vercel",
        source_name="vercel_source",
        ignore_policy="records-only",
        service_builder=_vercel_service,
    ),
    # An API key (personal or workspace), sent as ``Authorization: Bearer``: Granola has no
    # OAuth for its REST API, so a host passes the key the user pasted. One source per scope.
    "granola": _Provider(
        prefix="granola",
        source_module="cognee.tasks.ingestion.connectors.granola",
        source_name="granola_source",
        ignore_policy="records-only",
        service_builder=_granola_service,
    ),
    # A bot token from @BotFather, not an OAuth access token: Telegram has no OAuth for bots,
    # so a host passes the token the user pasted (Cloud: its API-key connect flow).
    "telegram": _Provider(
        prefix="telegram",
        source_module="cognee.tasks.ingestion.connectors.telegram",
        source_name="telegram_source",
        ignore_policy="attachments-only",
        service_builder=_telegram_service,
        classify_error=_telegram_error,
    ),
}


def _provider(provider: str) -> _Provider:
    try:
        return _PROVIDERS[provider]
    except KeyError:
        raise KeyError(f"Unsupported document provider: {provider!r}") from None


def provider_ignore_policy(provider: str) -> str:
    """FR-0033: the declared `.cogneeignore` policy for a provider (see ``_Provider``)."""
    return _provider(provider).ignore_policy


def attachment_denied(filename: str) -> bool:
    """FR-0033: built-in + global deny for a downloaded attachment's filename."""
    from cognee.tasks.ingestion.ignore import check_upload_filename_deny_rules

    denied, _reason, _detail = check_upload_filename_deny_rules(filename, include_global=True)
    return denied


def resource_name(provider: str, credential: Any, scope: str = "") -> str:
    """dlt cursors belong to resources, not destination datasets.

    Include the owner as well as the provider account so a later owner cannot
    inherit the former owner's cursor, including Drive's shared 'root' scope.

    The result names the DLT table and cursor of a connection, so it must stay
    byte-identical for a provider once tenants have synced with it.
    """
    prefix = _provider(provider).prefix
    identity = [str(credential.user_id), str(credential.provider_account_id), scope]
    digest = sha256(json.dumps(identity).encode()).hexdigest()[:24]
    return f"{prefix}_{digest}"


def dataset_name_for_account(prefix: str, email: str, account_id: str = "") -> str:
    """``{prefix}_{email slug}``, plus a 10 hex suffix of ``account_id`` when it is given.

    The name is a stored identifier, so the slug rule and the suffix length must not change
    once a provider has synced: every dataset already created under the old name would be
    orphaned. The suffix keeps accounts apart whose slugs collide (``a.b`` and ``a_b``).
    """
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", email or "").strip("_").lower()
    name = f"{prefix}_{slug or 'account'}"
    return f"{name}_{sha256(account_id.encode()).hexdigest()[:10]}" if account_id else name


def dataset_name_for_credential(prefix: str, credential: Any) -> str:
    """The dataset a connected account syncs into, named from its stored email and id."""
    email = (credential.provider_metadata or {}).get("email") or ""
    return dataset_name_for_account(prefix, str(email), str(credential.provider_account_id))


def source_factory(provider: str) -> Callable[..., Any]:
    entry = _provider(provider)
    return getattr(import_module(entry.source_module), entry.source_name)


def error_classifier(provider: str) -> Callable[[BaseException], str | None] | None:
    """The provider's ``classify_error`` for :func:`sync_scopes`, ``None`` when it has none."""
    return _provider(provider).classify_error


def build_service(provider: str, access_token: str) -> Any:
    builder = _provider(provider).service_builder
    if builder is None:
        raise KeyError(f"Document provider {provider!r} has no service to build")
    return builder(access_token)


def empty_resource(provider: str, name: str, check_active=None):
    """Explicitly empty a staging table and reset its cursor for re-selection.

    The ingestion that loads it also deletes the table's merge staging copy and every state
    row of its pipeline, which hold the text of what was forgotten. ``name`` may be the table
    or ``<dataset>.<table>``.
    """
    import dlt

    from cognee.tasks.ingestion.dlt_utils import (
        DOCUMENT_SOURCE_ATTR,
        FORGET_TABLE_ATTR,
        PIPELINE_SCOPE_ATTR,
    )

    @dlt.resource(name=name, columns={"id": {"data_type": "text", "primary_key": True}})
    def empty():
        if check_active is not None:
            check_active()
        dlt.current.resource_state().clear()
        yield []  # Explicit empty replace, not a zero-change merge.

    resource = empty()
    setattr(resource, DOCUMENT_SOURCE_ATTR, provider)
    setattr(resource, PIPELINE_SCOPE_ATTR, name)
    setattr(resource, FORGET_TABLE_ATTR, name)
    return resource


def source_counts(source: Any) -> dict[str, int]:
    """Read count-only diagnostics published by the SDK source."""
    raw = getattr(source, "cognee_sync_stats", None)
    if not isinstance(raw, dict):
        return {}
    return {
        key: value
        for key, value in raw.items()
        if isinstance(key, str) and type(value) is int and value >= 0
    }


def add_source_counts(totals: dict[str, int], source: Any) -> None:
    for key, value in source_counts(source).items():
        totals[key] = totals.get(key, 0) + value


async def require_active_credential(credential: Any) -> Any:
    """Raise unless the connection is still active. Imported late to keep this module light."""
    from cognee.modules.integrations.credentials import require_active_credential as require

    return await require(credential)


def extraction_checkpoint(credential: Any) -> Callable[[], None]:
    """Bridge dlt's worker thread to the API loop's async credential store."""
    loop = asyncio.get_running_loop()

    def check_active() -> None:
        asyncio.run_coroutine_threadsafe(require_active_credential(credential), loop).result()

    return check_active


class _SourceProgress:
    """Bridge cumulative source counters to the sync's reporter on the API loop."""

    def __init__(self, credential: Any, counts: dict[str, int]):
        from cognee.modules.integrations.sync_progress import get_current_sync_progress

        self.source = None
        self.counts = counts
        self.check_active = extraction_checkpoint(credential)
        # The extraction worker need not inherit the sync's context variables.
        self.reporter = get_current_sync_progress()
        self.loop = asyncio.get_running_loop()

    async def publish_counts(self) -> None:
        observed = dict(self.counts)
        add_source_counts(observed, self.source)
        if self.reporter is not None:
            await self.reporter.report(counts=observed)

    def checkpoint(self) -> None:
        # Credential checks remain authoritative; reporting is best effort.
        self.check_active()
        if self.reporter is None:
            return
        # Not awaited: the extraction thread must not wait on the API loop for telemetry.
        try:
            asyncio.run_coroutine_threadsafe(self.publish_counts(), self.loop).add_done_callback(
                self._log_failure
            )
        except Exception:
            logger.exception("Reporting integration sync progress failed", exc_info=False)

    @staticmethod
    def _log_failure(future: Any) -> None:
        if not future.cancelled() and future.exception() is not None:
            logger.error("Reporting integration sync progress failed")


async def retire_resources(
    provider: str, credential: Any, dataset_name: str, retained: set[str]
) -> set[str]:
    """Reconcile deselected tables, including legacy names, on explicit sync.

    Inventory comes from server-owned document metadata in this owner's
    dataset. Each removed table goes through normal DLT replacement and its
    deferred graph/vector cleanup; no dataset-wide forget is involved. Returns the
    tables it emptied, so a caller reports what was removed, not what it asked for.
    """
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data, Dataset
    from cognee.modules.integrations.sync_progress import report_sync_progress

    async with get_relational_engine().get_async_session() as db:
        result = await db.execute(
            select(Data.system_metadata)
            .join(Dataset, Data.dataset_id == Dataset.id)
            .where(Dataset.name == dataset_name, Dataset.owner_id == credential.user_id)
        )
        # On a Postgres staging database the stored name carries the dataset's schema
        # (``<schema>.<table>``); the table is what a load reaches and what ``retained``
        # names.
        retired = {
            metadata["table_name"].rpartition(".")[2]
            for metadata in result.scalars()
            if isinstance(metadata, dict)
            and metadata.get("source") == provider
            and isinstance(metadata.get("table_name"), str)
        } - retained
    if not retired:
        return set()

    from cognee.api.v1.remember.remember import remember
    from cognee.modules.users.methods import get_user

    await report_sync_progress(phase="finalizing", completed=0, total=len(retired), unit="scopes")
    owner = await get_user(credential.user_id)
    for completed, table in enumerate(sorted(retired), start=1):
        await require_active_credential(credential)
        result = await remember(
            empty_resource(provider, table, extraction_checkpoint(credential)),
            dataset_name=dataset_name,
            user=owner,
            write_disposition="replace",
            primary_key="id",
            max_rows_per_table=0,
            self_improvement=False,
        )
        if getattr(result, "status", None) == "errored":
            raise RuntimeError("Failed to remove deselected resource data")
        await report_sync_progress(completed=completed)
    return retired


def retirement_blocked(
    counts: dict[str, int], gone_keys: tuple[str, ...] = (), cut_scopes: int = 0
) -> bool:
    """Whether a pass must leave the connection's deselected tables alone.

    One rule for every connector that syncs one source per scope. Retirement empties
    every table of the connection outside the pass's retained set, and such a table may
    still hold data a failed scope has not replaced yet (a legacy table name, a backfill
    cut short), so any failure blocks it. The exception is a failure counted under one of
    ``gone_keys``: the provider says the scope no longer exists (a Linear team, a Slack
    channel), so it fails on every pass and would otherwise block retirement for good.
    Such a scope stays in ``retained`` and keeps its data until the owner deselects it.

    ``cut_scopes`` counts scopes their own source cut short (a request budget, a rate
    limit) after they were stored: they stay in ``retained`` and resume on the next pass.
    Only a connector whose tables are one per scope, with no legacy names, passes them
    (Slack): such a scope holds nothing of another table, so its cut never blocks the
    deselected ones; without it, a provider that cuts nearly every pass (Slack's Tier 1)
    would almost never retire. A failure that stored nothing still blocks.
    """
    return counts["failed"] > sum(counts.get(key, 0) for key in gone_keys) + cut_scopes


async def sync_scopes(
    provider: str,
    credential: Any,
    counts: dict[str, int],
    *,
    scopes: list[str],
    dataset_name: str,
    make_source: Callable[[str, str, Callable[[], None]], Any],
    classify_error: Callable[[BaseException], str] | None = None,
    on_scope_stored: Callable[[str], None] | None = None,
) -> set[str]:
    """Ingest one source per scope into the connection's dataset and return the tables kept.

    ``make_source(scope, resource_name, check_active)`` builds the DLT source.
    A scope that fails is counted and logged, and the loop goes on with the
    others; an inactive connection stops it. ``classify_error`` maps a failure
    to the count key it is reported under (default ``failed_ingestion``).
    ``on_scope_stored(scope)`` is called for each scope whose rows were stored.
    Every scope tried is in the returned set, a failed one included, so it keeps its
    table. The caller retires deselected tables unless :func:`retirement_blocked` says no.
    """
    from cognee.api.v1.remember.remember import remember
    from cognee.modules.integrations.credentials import CredentialInactiveError
    from cognee.modules.integrations.sync_progress import report_sync_progress
    from cognee.modules.users.methods import get_user

    owner = await get_user(credential.user_id)
    retained: set[str] = set()
    await report_sync_progress(
        phase="processing", completed=0, total=len(scopes), unit="scopes", counts=counts
    )
    for completed, scope in enumerate(scopes, start=1):
        await require_active_credential(credential)
        source = None
        name = resource_name(provider, credential, scope)
        try:
            progress = _SourceProgress(credential, counts)
            source = make_source(scope, name, progress.checkpoint)
            progress.source = source
            retained.add(name)
            result = await remember(
                source,
                dataset_name=dataset_name,
                user=owner,
                write_disposition="merge",
                primary_key="id",
                max_rows_per_table=0,
                self_improvement=False,
            )
            if getattr(result, "status", None) == "errored":
                counts["failed"] += 1
                counts["failed_ingestion"] = counts.get("failed_ingestion", 0) + 1
            elif on_scope_stored is not None:
                on_scope_stored(scope)
        except CredentialInactiveError:
            raise
        except Exception as exc:
            key = (classify_error(exc) if classify_error else None) or "failed_ingestion"
            # The resource name, not the scope: a scope can be a channel or folder id.
            # A source that counted this failure under the same key before raising has said
            # it already; its stats are added below, so counting it here too would double it.
            if not source_counts(source).get(key):
                counts["failed"] += 1
                counts[key] = counts.get(key, 0) + 1
            logger.exception(
                "%s sync failed for account %s resource %s",
                provider,
                credential.provider_account_id,
                name,
            )
        finally:
            add_source_counts(counts, source)
        await report_sync_progress(completed=completed, counts=counts)
    return retained


async def sync_selected_resources(
    provider: str,
    credential: Any,
    counts: dict[str, int],
    *,
    selection: list[str] | None,
    selection_kwarg: str,
    dataset_name: str,
    access_token_for: Callable[[Any], Awaitable[str]],
) -> tuple[str, dict[str, int]]:
    """Ingest the connection's whole selection through one source and return the sync outcome.

    The source takes the selection as the ``selection_kwarg`` keyword (``label_ids``,
    ``calendar_ids``) and keeps its own per-resource state, so a changed selection
    needs no extra resource here. An empty selection ingests nothing and retires
    everything the account synced. A failed ingestion keeps the old tables and marks
    the sync degraded; the deselected ones are retired only after a clean run. The
    caller checks the shape of ``selection``.
    """
    from cognee.api.v1.remember.remember import remember
    from cognee.modules.integrations.sync_progress import report_sync_progress
    from cognee.modules.users.methods import get_user

    if selection == []:
        await retire_resources(provider, credential, dataset_name, set())
        return "ok", {"scanned": 0, "skipped": 0, "failed": 0}

    make_source = source_factory(provider)
    service = build_service(provider, await access_token_for(credential))
    owner = await get_user(credential.user_id)
    name = resource_name(provider, credential)
    progress = _SourceProgress(credential, counts)
    source = make_source(
        **{selection_kwarg: selection},
        service=service,
        resource_name=name,
        check_active=progress.checkpoint,
    )
    progress.source = source
    await require_active_credential(credential)
    await report_sync_progress(phase="processing", counts=counts)
    try:
        result = await remember(
            source,
            dataset_name=dataset_name,
            user=owner,
            write_disposition="merge",
            primary_key="id",
            max_rows_per_table=0,
            self_improvement=False,
        )
    finally:
        add_source_counts(counts, source)
        await report_sync_progress(counts=counts)
    if getattr(result, "status", None) == "errored":
        counts["failed"] += 1
        counts["failed_ingestion"] = 1
    else:
        await retire_resources(provider, credential, dataset_name, {name})
    return ("degraded" if counts["failed"] else "ok"), counts


# This local API runs one worker. A multi-worker deployment must replace this
# process-local guard with a durable job queue / distributed lease.
_running_syncs: set[tuple[str, str]] = set()
# Accounts whose running sync was asked to run once more (request_rerun_if_running).
_rerun_requested: set[tuple[str, str]] = set()


def sync_is_running(provider: str, account_id: str) -> bool:
    return (provider, str(account_id)) in _running_syncs


async def sync_is_paused(provider: str, credential: Any, source: str) -> bool:
    """True, and logged, when a pause holds this connection: its sync policy or its owner's
    default. Webhooks and the install hook call it before a sync, as the scheduler and
    the manual route do, so a paused connection indexes nothing new (SDK-1434)."""
    from cognee.modules.integrations.credentials import owner_principal_id
    from cognee.modules.integrations.sync_policy import get_sync_pause_level

    level = await get_sync_pause_level(
        credential_id=credential.id, principal_id=owner_principal_id(credential)
    )
    if level is not None:
        logger.info(
            "%s %s for connection %s dropped: sync is paused at the %s level",
            provider,
            source,
            credential.id,
            level,
        )
    return level is not None


@contextmanager
def exclusive_sync(provider: str, account_id: str) -> Iterator[bool]:
    """Mark the account as syncing for the block; yields False when one already runs."""
    key = (provider, str(account_id))
    if key in _running_syncs:
        yield False
        return
    _running_syncs.add(key)
    try:
        yield True
    finally:
        _running_syncs.discard(key)


async def run_sync(provider: str, credential: Any, sync_source: Any) -> None:
    """Serialize each account's DLT cursor and expose actual in-flight state.

    A second request while a sync runs is dropped, except one made through
    :func:`request_rerun_if_running` (a changed selection): the sync then runs once more
    when it returns, failed or not, so the change is applied without waiting for the
    schedule. A failure followed by that run is already recorded on the connection; only
    the last run's error is raised.
    """
    key = (provider, str(credential.provider_account_id))
    with exclusive_sync(provider, credential.provider_account_id) as acquired:
        if not acquired:
            return
        try:
            while True:
                _rerun_requested.discard(key)
                try:
                    await _run_sync_once(provider, credential, sync_source)
                except Exception:
                    if key not in _rerun_requested:
                        raise
                    logger.warning(
                        "%s sync failed; running it again for a changed selection",
                        provider,
                        exc_info=True,
                    )
                    continue
                if key not in _rerun_requested:
                    return
        finally:
            _rerun_requested.discard(key)


def request_rerun_if_running(provider: str, account_id: str) -> bool:
    """Ask the account's running sync to run once more when it returns.

    For a change the running sync may have read too early (a saved selection). Returns
    ``False`` when no sync is running, so the caller starts one itself.
    """
    key = (provider, str(account_id))
    if key not in _running_syncs:
        return False
    _rerun_requested.add(key)
    return True


async def _run_sync_once(provider: str, credential: Any, sync_source: Any) -> None:
    """One sync of the account: progress, the outcome stamped on the connection."""
    from cognee.modules.integrations.credentials import (
        CredentialInactiveError,
        record_sync_result,
    )
    from cognee.modules.integrations.outbound import OutboundHttpDisabledError
    from cognee.modules.integrations.sync_progress import track_sync

    counts = {"scanned": 0, "skipped": 0, "failed": 0}
    progress = None
    try:
        async with track_sync(provider, credential) as progress:
            await progress.report(phase="checking", counts=counts)
            try:
                credential = await require_active_credential(credential)
                status, counts = await sync_source(credential, counts)
            except Exception as exc:
                counts["failed"] = max(1, counts["failed"])
                # Store a safe category, never provider exception text (which may
                # include message IDs, URLs, or user content).
                message = str(exc).lower()
                if isinstance(exc, RateLimitedError) or any(
                    term in message for term in ("ratelimitexceeded", "quota exceeded", "http 429")
                ):
                    counts["failed_rate_limit"] = 1
                reason = (
                    "connection_changed"
                    if isinstance(exc, CredentialInactiveError)
                    else "rate_limited"
                    if counts.get("failed_rate_limit")
                    else "provider_error"
                )
                await progress.finish("failed", counts=counts, reason=reason)
                await record_sync_result(credential, status="degraded", counts=counts)
                raise
            await record_sync_result(credential, status=status, counts=counts)
            partial = status == "degraded" or bool(counts.get("failed"))
            await progress.finish(
                "partial" if partial else "succeeded",
                counts=counts,
                reason=(
                    "rate_limited"
                    if counts.get("failed_rate_limit")
                    else "incomplete"
                    if partial
                    else None
                ),
            )
    except OutboundHttpDisabledError:
        if progress is None:
            # Refused at the entry: track_sync recorded the failed run, and this
            # stamps the connection so it does not keep reading as healthy.
            counts["failed"] = 1
            await record_sync_result(credential, status="degraded", counts=counts)
        raise


async def dataset_summary(credential: Any, dataset_name: str) -> tuple[str | None, int]:
    """Report persisted items for this connection's owner, not source scan counts."""
    from sqlalchemy import func, select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models.Data import Data
    from cognee.modules.data.models.Dataset import Dataset

    async with get_relational_engine().get_async_session() as db:
        result = await db.execute(
            select(Dataset.id, func.count(Data.id))
            .outerjoin(Data, Data.dataset_id == Dataset.id)
            .where(Dataset.name == dataset_name, Dataset.owner_id == credential.user_id)
            .group_by(Dataset.id)
        )
        row = result.first()
        return (str(row[0]), row[1]) if row else (None, 0)
