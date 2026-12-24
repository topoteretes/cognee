"""Local-folder sources: creation, adoption, drift classification and sync runs.

A folder source is one ``integration_credentials`` row (provider
``local_folder``) binding a root directory to one dataset with stored
options. A sync lists the root the way ingest would (fail-closed), compares
it with the source's membership rows — the only ownership authority — and
applies the difference under the dataset lock: pinned adds, per-file
updates, forgets last (FR-0032). Preview applies nothing and stages/scans
the same snapshot an apply would ingest.
"""

import asyncio
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
from uuid import UUID, uuid4, uuid5

from sqlalchemy import select

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.locks import dataset_lock
from cognee.modules.data.methods import get_authorized_dataset
from cognee.modules.data.models import Data, Dataset
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

from .classify import (
    CLASS_CHANGED,
    CLASS_INCOMPLETE,
    CLASS_MISSING,
    CLASS_NEW,
    ClassifiedFile,
    MemberInfo,
    class_counts,
    classify,
)
from .models import LocalFolderSourceMember, LocalFolderSyncRun, LocalFolderSyncRunFile
from .options import LocalFolderOptions
from .preflight import PreflightResult, run_preflight

# credentials.py imports the models package, whose package init must not pull
# this service in mid-import; the credential-store functions are imported at
# their call sites instead. The status literal mirrors credentials.STATUS_ACTIVE.
STATUS_ACTIVE = "active"

logger = get_logger("local_folder.service")

PROVIDER = "local_folder"
ACTIVE_RUN_STATES = ("queued", "running")
STAGING_BATCH_SIZE = 50
COGNIFY_POLL_SECONDS = 0.5

# Team-stack slots (FR-0032 D8): present when any COGNEE_SOURCE_<n>_HOST is set.
TEAM_SLOTS = ("/sources/1", "/sources/2", "/sources/3")


class BlockedRunError(RuntimeError):
    """A guard refused a run; the run closes ``blocked`` and nothing is applied."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message


# FR-0035 AC8: a blocked run's message says what to fix. Finding details are
# already redacted (`rule file:line`, never the secret); paths are the same
# ones the source views and run-file rows show the operator.
SCAN_BLOCK_DETAIL_LIMIT = 5
SCAN_DETAIL_CHARS = 300  # one finding: rule id plus a host path and line
ERROR_MESSAGE_LIMIT = 2000


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def scan_block_message(scan: PreflightResult) -> str:
    """``Blocked by secret scan`` plus the first five redacted findings, each whole."""
    message = "Blocked by secret scan"
    details = [_clip(detail, SCAN_DETAIL_CHARS) for detail in scan.details if detail][
        :SCAN_BLOCK_DETAIL_LIMIT
    ]
    if details:
        message = f"{message}: {'; '.join(details)}"
    return message


def listing_block_message(error: BaseException) -> str:
    """Name the failing path: the walk's own message, or the OSError's filename."""
    detail = str(error)
    filename = getattr(error, "filename", None)
    if filename is not None and str(filename) not in detail:
        detail = f"{detail} ({filename})" if detail else str(filename)
    message = f"Listing failed fail-closed: {type(error).__name__}"
    if detail:
        message = f"{message}: {detail}"
    return _clip(message, ERROR_MESSAGE_LIMIT)


class SourceConflictError(RuntimeError):
    """HTTP-409 shaped refusal: overlapping root, or a run already active."""


class SourcePermissionError(PermissionError):
    """The caller (or a scheduled run's owner) lacks the dataset permission."""


# --------------------------------------------------------------------------- #
# Roots, slots and canonical URIs
# --------------------------------------------------------------------------- #


def configured_roots() -> list[Path]:
    """External roots a folder source may live under (``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``)."""
    raw = os.getenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", "")
    return [Path(item).resolve() for item in raw.split(os.pathsep) if item]


def team_slots() -> list[tuple[int, Path, str | None]]:
    """(slot number, container path, host path env) when the team stack is in use."""
    slots = []
    for number in (1, 2, 3):
        host = os.getenv(f"COGNEE_SOURCE_{number}_HOST")
        if host is not None:
            slots.append((number, Path(f"/sources/{number}"), host or None))
    return slots


def canonical_root_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _normalize_location(location: str | None) -> str | None:
    """A ``Data.original_data_location`` as a canonical ``file://`` URI string, or None."""
    if not location:
        return None
    parsed = urlparse(location)
    if parsed.scheme == "file":
        return Path(url2pathname(parsed.path)).resolve().as_uri()
    if parsed.scheme == "":
        candidate = Path(location)
        try:
            if candidate.is_absolute():
                return candidate.resolve().as_uri()
        except OSError:
            return None
    return None


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def slot_for_root(
    root: Path,
) -> tuple[int | None, Path | None, str | None, bool]:
    """(slot number, slot path, slot host path, team mode) for a root.

    Team mode is on when any slot host env is set: the root must then be one
    slot or below it; the aggregate ``/sources`` is rejected.
    """
    slots = team_slots()
    if not slots:
        return None, None, None, False
    for number, slot_path, host in slots:
        if _is_within(root, slot_path):
            return number, slot_path, host, True
    return None, None, None, True


def _validate_root_path(root: Path, *, for_create: bool = False) -> tuple[int | None, str | None]:
    """Guard a root path; returns (slot, slot_host_path). Raises BlockedRunError/ValueError."""
    roots = configured_roots()
    if roots and not any(_is_within(root, allowed) for allowed in roots):
        raise BlockedRunError(
            "root_outside_allowed_roots",
            "Root is outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS.",
        )
    slot, _slot_path, host, team = slot_for_root(root)
    if team:
        if root == Path("/sources"):
            raise BlockedRunError(
                "aggregate_sources_root", "The aggregate /sources root is not a source root."
            )
        if slot is None:
            raise BlockedRunError(
                "root_outside_slot",
                "Root must be inside exactly one /sources/<n> slot.",
            )
    return slot, host


def roots_overlap(a: Path, b: Path) -> bool:
    """True when one canonical root equals, contains, or is inside the other."""
    return a == b or a in b.parents or b in a.parents


# --------------------------------------------------------------------------- #
# Source views and metadata
# --------------------------------------------------------------------------- #


def source_id_of(credential: IntegrationCredential) -> UUID:
    return UUID(str(credential.provider_account_id))


def metadata_of(credential: IntegrationCredential) -> dict:
    return dict(credential.provider_metadata or {})


def options_of(credential: IntegrationCredential) -> LocalFolderOptions:
    return LocalFolderOptions.from_dict(metadata_of(credential).get("options"))


def server_default_options() -> dict:
    from cognee.modules.cognify.config import get_cognify_config
    from cognee.tasks.ingestion.resolve_data_directories import is_documents_only_enabled

    config = get_cognify_config()
    return {
        "processing_mode": config.processing_mode,
        "data_per_batch": None,
        "chunks_per_batch": config.sequential_chunks_per_batch
        if config.processing_mode == "sequential"
        else None,
        "documents_only": is_documents_only_enabled(),
        "node_set": None,
        "exclude": [],
    }


def effective_options(credential: IntegrationCredential) -> dict:
    return options_of(credential).effective(server_default_options())


def _host_root_for(root: Path, meta: dict) -> str | None:
    """Host-side folder for a container root (team slots), or None off-stack."""
    slot_host_path = meta.get("slot_host_path")
    if not slot_host_path:
        return None
    slot = meta.get("slot")
    try:
        relative = root.relative_to(Path(f"/sources/{slot}")) if slot else Path(root.name)
    except ValueError:
        relative = Path(root.name)
    return str(Path(slot_host_path) / relative)


def cogneeignore_state_for_root(root: Path, meta: dict) -> dict:
    """FR-0033 probe for UI gating: present? writable here? where on the host?"""
    from cognee.tasks.ingestion.ignore import (
        TEMPLATE_VERSION,
        cogneeignore_present,
        cogneeignore_zip_path,
    )

    try:
        present = cogneeignore_present(root)
    except OSError:
        present = False
    zip_path = None if present else cogneeignore_zip_path(root)
    return {
        "present": present,
        "compressed_present": zip_path is not None,
        "compressed_path": str(zip_path) if zip_path else None,
        "writable": bool(root.is_dir() and os.access(root, os.W_OK)),
        "host_path": _host_root_for(root, meta),
        "root": str(root),
        "template_version": TEMPLATE_VERSION,
    }


async def cogneeignore_state(credential: IntegrationCredential) -> dict:
    meta = metadata_of(credential)
    root = _resolve_root_input(str(meta["root_uri"]))
    return cogneeignore_state_for_root(root, meta)


def source_view(credential: IntegrationCredential, last_run: LocalFolderSyncRun | None) -> dict:
    meta = metadata_of(credential)
    try:
        gate_state = cogneeignore_state_for_root(_resolve_root_input(str(meta["root_uri"])), meta)
    except Exception:  # noqa: BLE001 - a view must not fail on an unrelated root
        gate_state = {"present": False, "writable": True, "host_path": None}
    return {
        "id": str(credential.provider_account_id),
        "account_id": credential.provider_account_id,
        "connection_id": str(credential.id),
        "root_uri": meta.get("root_uri"),
        "dataset_id": meta.get("dataset_id"),
        "slot": meta.get("slot"),
        "slot_host_path": meta.get("slot_host_path"),
        "options": meta.get("options"),
        "effective_options": effective_options(credential),
        "server_default_options": server_default_options(),
        "requires_preview": bool(meta.get("requires_preview")),
        "preview_generation": meta.get("preview_generation", 1),
        "status": credential.status,
        "cogneeignore": gate_state,
        "last_run": run_view(last_run) if last_run else None,
    }


def run_view(run: LocalFolderSyncRun | None) -> dict | None:
    if run is None:
        return None
    return {
        "id": str(run.id),
        "source_id": str(run.source_id),
        "dataset_id": str(run.dataset_id),
        "mode": run.mode,
        "trigger": run.trigger,
        "actor_user_id": str(run.actor_user_id) if run.actor_user_id else None,
        "state": run.state,
        "phase": run.phase,
        "effective_options": run.effective_options,
        "preview_generation": run.preview_generation,
        "baseline_preview_run_id": (
            str(run.baseline_preview_run_id) if run.baseline_preview_run_id else None
        ),
        "scan_status": run.scan_status,
        "scan_finding_count": run.scan_finding_count,
        "scan_report_ref": run.scan_report_ref,
        "counts": run.counts,
        "applied_counts": run.applied_counts,
        "error_class": run.error_class,
        "error_message": run.error_message,
        "pipeline_run_ids": run.pipeline_run_ids,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
    }


def file_view(row: LocalFolderSyncRunFile) -> dict:
    return {
        "id": str(row.id),
        "relative_path": row.relative_path,
        "class": row.file_class,
        "planned_action": row.planned_action,
        "outcome": row.outcome,
        "data_id": str(row.data_id) if row.data_id else None,
        "error_class": row.error_class,
        "skip_reason": row.skip_reason,
    }


async def _update_metadata(credential: IntegrationCredential, changes: dict) -> dict:
    from cognee.modules.integrations.credentials import update_provider_metadata

    merged = await update_provider_metadata(PROVIDER, str(credential.provider_account_id), changes)
    return dict(merged.provider_metadata or {}) if merged else dict(changes)


async def _bump_preview_generation(
    credential: IntegrationCredential, *, requires_preview: bool | None = None
) -> dict:
    meta = metadata_of(credential)
    generation = int(meta.get("preview_generation", 1)) + 1
    changes: dict[str, Any] = {"preview_generation": generation}
    if requires_preview is not None:
        changes["requires_preview"] = requires_preview
    return await _update_metadata(credential, changes)


# --------------------------------------------------------------------------- #
# Listing and hashing
# --------------------------------------------------------------------------- #


def hash_file(path: Path) -> str:
    """cognee's content hash (md5 over the file bytes), matching ``Data.content_hash``."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Listing:
    listed: dict[str, str]  # relative path -> content hash
    skipped: list[tuple[str, str]]  # (relative path, reason)
    has_entries: bool


def list_source_files(root: Path, options: LocalFolderOptions) -> Listing:
    """The files ingest would take from ``root``, fail-closed, hashed.

    Uses the same listing functions ingest uses (``list_local_directory_files``
    or ``list_repository_documents`` for ``documents_only``) through
    ``CogneeIgnore`` — built-ins, global, the root's own file, then the
    source's ``exclude`` as the inline layer — in fail-closed mode so an
    unreadable subtree raises instead of looking deleted (E12).
    """
    from cognee.tasks.ingestion.ignore import CogneeIgnore
    from cognee.tasks.ingestion.resolve_data_directories import (
        REPOSITORY_PROSE_EXTENSIONS,
        is_documents_only_enabled,
        is_listed_document,
        iter_repository_files,
        list_local_directory_files,
        list_repository_documents,
    )

    effective_documents_only = (
        is_documents_only_enabled() if options.documents_only is None else options.documents_only
    )
    if effective_documents_only:
        found = list_repository_documents(
            root,
            exclude=options.exclude,
            quiet=True,
            fail_closed=True,
        )
    else:
        found = list_local_directory_files(
            root,
            exclude=options.exclude,
            ingesting=True,
            fail_closed=True,
        )
    listed: dict[str, str] = {}
    listed_paths: set[str] = set()
    for raw in found:
        path = Path(raw)
        relative = path.relative_to(root).as_posix()
        listed_paths.add(relative)
        listed[relative] = hash_file(path)

    # Skipped accounting: walk the same tree fail-closed and report every
    # file the selection dropped, with the ignore layer's reason.
    ignore = CogneeIgnore(root, exclude=options.exclude)
    skipped: list[tuple[str, str]] = []
    # FR-0033: the gate file alone does not make an empty root "has entries" —
    # it is created by reconcile even when the real contents failed to mount.
    has_entries = (
        any(entry.name != ".cogneeignore" for entry in root.iterdir()) if root.is_dir() else False
    )
    for path in iter_repository_files(root, True, ignore, fail_closed=True):
        relative = path.relative_to(root).as_posix()
        if relative in listed_paths:
            continue
        was_skipped, reason = ignore.should_skip(path)
        if effective_documents_only and path.suffix.lstrip(".").lower() not in (
            REPOSITORY_PROSE_EXTENSIONS
        ):
            reason = "documents-only"
        elif is_documents_only_enabled() and not is_listed_document(path.name):
            reason = "non-document"
        elif not was_skipped:
            reason = "no-loader"
        skipped.append((relative, reason))
    return Listing(listed=listed, skipped=skipped, has_entries=has_entries)


# --------------------------------------------------------------------------- #
# Membership and adoption
# --------------------------------------------------------------------------- #


async def load_members(source_id: UUID) -> dict[str, Any]:
    async with get_relational_engine().get_async_session() as session:
        rows = (
            (
                await session.execute(
                    select(LocalFolderSourceMember).where(
                        LocalFolderSourceMember.source_id == source_id
                    )
                )
            )
            .scalars()
            .all()
        )
        return {row.relative_path: row for row in rows}


async def adopt_existing_rows(credential: IntegrationCredential, user_id: UUID) -> int:
    """Adopt dataset rows whose ``original_data_location`` sits under the root (E9).

    Only the canonical ``file://`` location is trusted — caller-supplied
    ``source_uri`` metadata never confers membership — and only rows owned
    by the source's user that belong to no other source.
    """
    meta = metadata_of(credential)
    root_uri = meta.get("root_uri") or ""
    prefix = root_uri.rstrip("/") + "/"
    dataset_id = UUID(str(meta["dataset_id"]))
    source_id = source_id_of(credential)
    adopted = 0
    async with get_relational_engine().get_async_session() as session:
        data_rows = (
            (
                await session.execute(
                    select(Data).where(
                        Data.dataset_id == dataset_id,
                        Data.owner_id == user_id,
                    )
                )
            )
            .scalars()
            .all()
        )
        # Only membership in an *active* source blocks adoption: a removed
        # source leaves its membership rows behind with the documents, and a
        # later source on the same root must be able to adopt them again.
        account_rows = (
            (
                await session.execute(
                    select(IntegrationCredential.provider_account_id).where(
                        IntegrationCredential.provider == PROVIDER,
                        IntegrationCredential.status == STATUS_ACTIVE,
                    )
                )
            )
            .scalars()
            .all()
        )
        active_source_ids = {UUID(str(account_id)) for account_id in account_rows if account_id}
        already_member_ids = {
            data_id
            for data_id, owner_source in (
                (
                    await session.execute(
                        select(
                            LocalFolderSourceMember.data_id,
                            LocalFolderSourceMember.source_id,
                        )
                    )
                ).all()
            )
            if owner_source in active_source_ids and owner_source != source_id
        }
        # Single-column select: scalars are the relative-path strings
        # themselves (reading `.relative_path` off them crashes adoption
        # whenever the source already has members — live on Rebind).
        existing_paths = set(
            (
                await session.execute(
                    select(LocalFolderSourceMember.relative_path).where(
                        LocalFolderSourceMember.source_id == source_id
                    )
                )
            )
            .scalars()
            .all()
        )
        for row in data_rows:
            if row.id in already_member_ids:
                continue
            location = _normalize_location(getattr(row, "original_data_location", None))
            if location is None or not location.startswith(prefix):
                continue
            relative = unquote(location[len(prefix) :])
            if not relative or relative in existing_paths:
                continue
            session.add(
                LocalFolderSourceMember(
                    source_id=source_id,
                    data_id=row.id,
                    dataset_id=dataset_id,
                    relative_path=relative,
                    content_hash=row.content_hash or "",
                    scan_hash=row.content_hash,
                    processed=is_item_stamped(row, COGNIFY_PIPELINE_NAME, dataset_id),
                )
            )
            existing_paths.add(relative)
            already_member_ids.add(row.id)
            adopted += 1
        await session.commit()
    return adopted


# --------------------------------------------------------------------------- #
# Source lifecycle
# --------------------------------------------------------------------------- #


def _gate_blocked(error, root_path: Path, slot_host_path=None, slot=None) -> BlockedRunError:
    """Map a gate refusal to a blocked run, naming the host path on team stacks.

    The container mounts are read-only, so an unwritable refusal must tell the
    human exactly where on the host to place the file (or to download it).
    """
    reason = "cogneeignore_missing" if error.code == "cogneeignore_denied" else error.code
    if error.code == "cogneeignore_unwritable" and slot_host_path:
        host_root = Path(
            _host_root_for(root_path, {"slot": slot, "slot_host_path": slot_host_path})
            or slot_host_path
        )
        message = (
            f"{error.message} Fix: the team mount is read-only, so Cognee cannot "
            f"create it here. Place the file at {host_root / '.cogneeignore'} on the "
            f"host (cognee-cli ignore init {host_root}), or download "
            "`cogneeignore.zip` from the source view, unzip it in that folder "
            "(it contains `.cogneeignore`), then retry."
        )
        return BlockedRunError(reason, message)
    if error.code == "cogneeignore_compressed" and slot_host_path:
        host_root = Path(
            _host_root_for(root_path, {"slot": slot, "slot_host_path": slot_host_path})
            or slot_host_path
        )
        return BlockedRunError(
            reason,
            f"{error.message} Fix: unzip the archive in {host_root} on the host "
            "(it contains `.cogneeignore`; show hidden files if needed), then re-run.",
        )
    return BlockedRunError(reason, str(error))


def _assert_gate_writable(root_path: Path, slot_host_path=None, slot=None) -> None:
    """Preflight: a missing gate file on an unwritable root blocks before any write."""
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import (
        IGNORE_FILE_NAME,
        cogneeignore_present,
        cogneeignore_zip_path,
    )

    if cogneeignore_present(root_path) or cogneeignore_zip_path(root_path) is not None:
        return  # compressed archive: reconcile raises the unzip instruction itself
    if os.access(root_path, os.W_OK):
        return
    raise _gate_blocked(
        CogneeIgnoreRequiredError(
            f"`.cogneeignore` is required at {root_path / IGNORE_FILE_NAME} but the "
            "folder is not writable from here.",
            code="cogneeignore_unwritable",
            root=str(root_path),
            remediation="Place the file at the folder root, then retry.",
        ),
        root_path,
        slot_host_path,
        slot,
    )


def _gate_missing_block(root_path: Path, slot_host_path=None, slot=None) -> BlockedRunError:
    """Blocked error for a missing gate file, compressed-aware (FR-0033 iter. 2)."""
    from cognee.tasks.ingestion.ignore import cogneeignore_zip_path

    zip_path = cogneeignore_zip_path(root_path)
    if zip_path is not None:
        message = (
            f"A compressed template archive was detected at {zip_path}, but folder "
            f"sync/add requires the uncompressed `.cogneeignore` at "
            f"{root_path / '.cogneeignore'}. Unzip the archive in that folder first "
            "(it contains `.cogneeignore`; show hidden files if needed), then re-run."
        )
        if slot_host_path:
            host_root = _host_root_for(root_path, {"slot": slot, "slot_host_path": slot_host_path})
            message += f" On the host that is `{host_root}` (cognee-cli ignore init {host_root} also works)."
        return BlockedRunError("cogneeignore_compressed", message)
    return BlockedRunError(
        "cogneeignore_missing",
        f"`.cogneeignore` is required at {root_path / '.cogneeignore'} (FR-0033). "
        "It is missing or was deleted; restore it from the source view, or place "
        "any `.cogneeignore` (an empty one is accepted) at the root, then re-run.",
    )


def _reconcile_source_root(
    root_path: Path,
    options: LocalFolderOptions,
    surface: str,
    slot_host_path=None,
    slot=None,
) -> None:
    """FR-0033 gate for a folder source root; refusal closes any run ``blocked``."""
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import (
        cogneeignore_present,
        reconcile_cogneeignore,
    )

    if cogneeignore_present(root_path):
        return
    _assert_gate_writable(root_path, slot_host_path, slot)
    try:
        reconcile_cogneeignore(
            root_path,
            choice=options.cogneeignore_choice,
            custom_text=options.custom_cogneeignore_text,
            surface=surface,
        )
    except CogneeIgnoreRequiredError as error:
        raise _gate_blocked(error, root_path, slot_host_path, slot) from error


async def restore_cogneeignore(
    credential: IntegrationCredential, custom_text: str | None = None
) -> dict:
    """FR-0033 restore: rewrite the recorded approved `.cogneeignore` at the source root.

    On team stacks the mount is read-only: restore then refuses with a
    host-aware blocked error naming where to place the file (Step 2 download
    endpoint in the UI covers the same need).
    """
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import cogneeignore_present, reconcile_cogneeignore

    meta = metadata_of(credential)
    root = _resolve_root_input(str(meta["root_uri"]))
    if cogneeignore_present(root):
        return {"state": "present", "root": str(root)}
    options = options_of(credential)
    text = custom_text if custom_text is not None else options.custom_cogneeignore_text
    if options.cogneeignore_choice == "custom" and text is None:
        raise BlockedRunError(
            "cogneeignore_invalid",
            "The recorded custom `.cogneeignore` content is unavailable; supply "
            "custom_cogneeignore_text to restore this source.",
        )
    choice = "custom" if options.cogneeignore_choice == "custom" else "default"
    _assert_gate_writable(root, meta.get("slot_host_path"), meta.get("slot"))
    try:
        result = reconcile_cogneeignore(root, choice=choice, custom_text=text, surface="restore")
    except CogneeIgnoreRequiredError as error:
        raise _gate_blocked(error, root, meta.get("slot_host_path"), meta.get("slot")) from error
    # Record a custom text supplied at restore time for future restores.
    if choice == "custom" and custom_text is not None and options.cogneeignore_choice != "custom":
        updated = options_of(credential)
        updated.cogneeignore_choice = "custom"
        updated.custom_cogneeignore_text = custom_text
        await _update_metadata(credential, {"options": updated.to_dict()})
    return {"state": result["state"], "root": str(root)}


async def create_source(
    user,
    *,
    root: str,
    dataset_id: UUID,
    options: LocalFolderOptions | None = None,
) -> IntegrationCredential:
    """Create a folder source: overlap-checked, adopting existing rows, preview-gated."""
    options = options or LocalFolderOptions()
    if options.documents_only is None:
        from cognee.tasks.ingestion.resolve_data_directories import is_documents_only_enabled

        options.documents_only = is_documents_only_enabled()
    options.validate()
    root_path = _resolve_root_input(root)
    if root_path.is_symlink():
        raise BlockedRunError("root_symlink", "Source root must not be a symlink.")
    if not root_path.exists() or not root_path.is_dir():
        raise BlockedRunError("root_missing", "Source root does not exist or is not a directory.")
    slot, slot_host_path = _validate_root_path(root_path, for_create=True)
    if slot is None and team_slots():
        raise BlockedRunError("aggregate_sources_root", "Root must be inside one slot.")

    dataset = await get_authorized_dataset(user, dataset_id, "write")
    if dataset is None:
        raise SourcePermissionError("Not authorized to write this dataset")

    if options.cogneeignore_choice == "default" and options.cogneeignore_template_version is None:
        from cognee.tasks.ingestion.ignore import TEMPLATE_VERSION

        options.cogneeignore_template_version = TEMPLATE_VERSION

    from cognee.modules.integrations.credentials import upsert_credential
    from cognee.modules.integrations.local_folder.overlap import (
        check_overlap_unlocked,
        locked_dataset,
    )

    # The per-dataset lock spans check AND insert: releasing it after the
    # check would let a concurrent create pass its own check before this
    # insert lands (FR-0032 acceptance: two concurrent creates, one 409).
    async with locked_dataset(dataset_id):
        await check_overlap_unlocked(dataset_id, root_path)
        # FR-0033: reconcile after overlap (a refused source writes nothing),
        # before the credential exists (a refusal leaves no source behind).
        _reconcile_source_root(root_path, options, "local-folder-create", slot_host_path, slot)
        source_id = uuid4()
        credential = await upsert_credential(
            provider=PROVIDER,
            user_id=user.id,
            provider_account_id=str(source_id),
            token_payload={},
            auth_type="none",
            account_label=root_path.name or str(root_path),
            provider_metadata={
                "root_uri": canonical_root_uri(root_path),
                "dataset_id": str(dataset_id),
                "slot": slot,
                "slot_host_path": slot_host_path,
                "options": options.to_dict(),
                "requires_preview": True,
                "preview_generation": 1,
            },
        )
        await adopt_existing_rows(credential, user.id)
    return credential


def _resolve_root_input(root: str) -> Path:
    parsed = urlparse(root)
    if parsed.scheme == "file":
        return Path(url2pathname(parsed.path)).resolve()
    return Path(root).resolve()


async def _check_overlap(dataset_id: UUID, root_path: Path) -> None:
    """Reject a root that equals, contains, or sits inside another source's root
    in the same dataset (409), serialized per dataset."""
    from cognee.modules.integrations.local_folder.overlap import check_and_lock_overlap

    await check_and_lock_overlap(dataset_id, root_path)


async def list_sources(user) -> list[IntegrationCredential]:
    from cognee.modules.integrations.credentials import list_active_credentials_for_provider

    return await list_active_credentials_for_provider(user.id, PROVIDER)


async def get_source_credential(user, source_id: UUID) -> IntegrationCredential | None:
    async with get_relational_engine().get_async_session() as session:
        row = (
            await session.execute(
                select(IntegrationCredential).where(
                    IntegrationCredential.provider == PROVIDER,
                    IntegrationCredential.provider_account_id == str(source_id),
                    IntegrationCredential.user_id == user.id,
                    IntegrationCredential.status == STATUS_ACTIVE,
                )
            )
        ).scalar_one_or_none()
        return row


async def edit_source_options(
    credential: IntegrationCredential, options: LocalFolderOptions
) -> IntegrationCredential:
    """Store new options; an ``exclude``/``documents_only`` change re-gates previews."""
    options.validate()
    _validate_exclude_patterns(options.exclude)
    previous = options_of(credential)
    selection_changed = (
        previous.exclude != options.exclude or previous.documents_only != options.documents_only
    )
    meta = dict(metadata_of(credential))
    meta["options"] = options.to_dict()
    await _update_metadata(credential, {"options": options.to_dict()})
    if selection_changed:
        await _bump_preview_generation(credential, requires_preview=True)
    async with get_relational_engine().get_async_session() as session:
        refreshed = await session.get(IntegrationCredential, credential.id)
        return refreshed or credential


def _validate_exclude_patterns(exclude: list[str]) -> None:
    """A ``!`` re-include clashing with ``global.cogneeignore`` is rejected (D4)."""
    from cognee.tasks.ingestion.ignore import _global_ignore_text, _parse_rules

    global_rules = _parse_rules(_global_ignore_text().splitlines(), "global-cogneeignore")
    denied_texts = {rule.text for rule in global_rules if not rule.negated}
    for pattern in exclude:
        if pattern.strip().startswith("!"):
            body = pattern.strip()[1:].rstrip("/")
            if body in denied_texts:
                raise ValueError(
                    f"exclude pattern {pattern!r} re-includes a file denied by "
                    "~/.cognee/.cogneeignore"
                )


def escape_exclude_path(relative_path: str) -> str:
    """A literal exclude entry for one forgotten file (glob characters escaped)."""
    escaped = (
        relative_path.replace("\\", "\\\\")
        .replace("*", "\\*")
        .replace("?", "\\?")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("#", "\\#")
    )
    if escaped.startswith("!"):
        escaped = "\\" + escaped
    return escaped


async def latest_run(source_id: UUID) -> LocalFolderSyncRun | None:
    async with get_relational_engine().get_async_session() as session:
        rows = (
            await session.execute(
                select(LocalFolderSyncRun)
                .where(LocalFolderSyncRun.source_id == source_id)
                .order_by(LocalFolderSyncRun.started_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        return rows


async def find_source_by_dataset_and_root(dataset_id: UUID) -> list[IntegrationCredential]:
    async with get_relational_engine().get_async_session() as session:
        rows = (
            (
                await session.execute(
                    select(IntegrationCredential).where(
                        IntegrationCredential.provider == PROVIDER,
                        IntegrationCredential.status == STATUS_ACTIVE,
                    )
                )
            )
            .scalars()
            .all()
        )
    return [row for row in rows if str(metadata_of(row).get("dataset_id")) == str(dataset_id)]


async def active_run(source_id: UUID) -> LocalFolderSyncRun | None:
    async with get_relational_engine().get_async_session() as session:
        return (
            await session.execute(
                select(LocalFolderSyncRun).where(
                    LocalFolderSyncRun.source_id == source_id,
                    LocalFolderSyncRun.state.in_(ACTIVE_RUN_STATES),
                )
            )
        ).scalar_one_or_none()


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #


def run_guards(
    credential: IntegrationCredential,
    root: Path,
    *,
    mode: str,
    trigger: str,
    members_exist: bool,
    listing: Listing | None,
    classified: list[ClassifiedFile] | None,
) -> None:
    """Refuse (by raising BlockedRunError) every unsafe run before anything applies."""
    slots = team_slots()
    meta = metadata_of(credential)
    if not root.exists() or not root.is_dir():
        raise BlockedRunError("root_missing", "Root is missing or is not a directory.")
    if root.is_symlink():
        raise BlockedRunError("root_symlink", "Root is a symlink.")
    roots = configured_roots()
    if roots and not any(_is_within(root, allowed) for allowed in roots):
        raise BlockedRunError(
            "root_outside_allowed_roots", "Root is outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS."
        )
    if slots:
        slot, _slot_path, host, _ = slot_for_root(root)
        if slot is None:
            raise BlockedRunError(
                "root_outside_slot", "Root must resolve to exactly one /sources/<n> slot."
            )
        if host is None:
            raise BlockedRunError(
                "slot_not_configured", f"Slot {slot} is not configured (no host mount)."
            )
        pin = meta.get("slot_host_path")
        if not pin:
            raise BlockedRunError(
                "missing_pin", "Source has no recorded slot host path; rebind it."
            )
        if str(pin) != str(host):
            raise BlockedRunError(
                "mount_changed",
                "Mount changed: this slot now points at a different host folder. "
                "Rebind the source to accept the new mount.",
            )
    if listing is not None and not listing.has_entries and members_exist:
        raise BlockedRunError(
            "root_empty_with_members",
            "Root has no entries at all while the source has members; "
            "refusing to treat an unmounted or stubbed root as a mass deletion.",
        )
    if mode == "apply":
        if meta.get("requires_preview"):
            raise BlockedRunError(
                "requires_preview",
                "A current preview is required before the first apply.",
            )
        if (
            trigger == "schedule"
            and classified is not None
            and members_exist
            and all(row.file_class == CLASS_MISSING for row in classified if row.data_id)
            and any(row.file_class == CLASS_MISSING for row in classified)
        ):
            raise BlockedRunError(
                "would_forget_all",
                "Scheduled apply would forget every member; run it manually.",
            )
    # FR-0033 gate last: mount/slot/safety guards above keep their specific
    # reasons; a missing or deleted `.cogneeignore` then blocks before apply.
    from cognee.tasks.ingestion.ignore import cogneeignore_present

    if not cogneeignore_present(root):
        raise _gate_missing_block(root, meta.get("slot_host_path"), meta.get("slot"))


# --------------------------------------------------------------------------- #
# Staging
# --------------------------------------------------------------------------- #


def _stage_batch(staging_root: Path, root: Path, relative_paths: list[str]) -> dict[str, Path]:
    staged: dict[str, Path] = {}
    for relative in relative_paths:
        target = staging_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / relative, target)
        staged[relative] = target
    return staged


def _make_staging_dir(run_id: UUID) -> Path:
    base = Path(tempfile.gettempdir()) / "cognee-local-folder-runs"
    base.mkdir(parents=True, exist_ok=True)
    staging = base / f"run-{run_id}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        staging.chmod(0o700)
    except OSError:
        pass
    return staging


# --------------------------------------------------------------------------- #
# The sync run
# --------------------------------------------------------------------------- #


@dataclass
class RunOutcome:
    run: LocalFolderSyncRun
    state: str


async def _set_run_state(
    run_id: UUID,
    *,
    state: str | None = None,
    phase: str | None = None,
    counts: dict | None = None,
    applied_counts: dict | None = None,
    error_class: str | None = None,
    error_message: str | None = None,
    scan: PreflightResult | None = None,
    ended: bool = False,
    pipeline_run_ids: list | None = None,
) -> LocalFolderSyncRun:
    async with get_relational_engine().get_async_session() as session:
        run = await session.get(LocalFolderSyncRun, run_id)
        if run is None:
            raise RuntimeError(f"sync run {run_id} vanished")
        if state is not None:
            run.state = state
        if phase is not None:
            run.phase = phase
        if counts is not None:
            run.counts = counts
        if applied_counts is not None:
            run.applied_counts = applied_counts
        if error_class is not None:
            run.error_class = error_class
        if error_message is not None:
            run.error_message = error_message
        if scan is not None:
            run.scan_status = scan.status
            run.scan_finding_count = scan.finding_count
            run.scan_report_ref = scan.report_ref
        if pipeline_run_ids is not None:
            run.pipeline_run_ids = pipeline_run_ids
        if ended:
            run.ended_at = datetime.now(timezone.utc)
        await session.commit()
        await session.refresh(run)
        return run


async def _write_file_rows(run_id: UUID, rows: list[ClassifiedFile]) -> dict[str, UUID]:
    ids: dict[str, UUID] = {}
    async with get_relational_engine().get_async_session() as session:
        for row in rows:
            file_row = LocalFolderSyncRunFile(
                run_id=run_id,
                relative_path=row.relative_path,
                file_class=row.file_class,
                planned_action=row.planned_action,
                outcome="not_run",
                data_id=UUID(row.data_id) if row.data_id else None,
                skip_reason=row.skip_reason,
            )
            session.add(file_row)
            await session.flush()
            ids[row.relative_path] = file_row.id
        await session.commit()
    return ids


async def _set_file_outcome(
    file_row_id: UUID, outcome: str, *, error_class: str | None = None, data_id: UUID | None = None
) -> None:
    async with get_relational_engine().get_async_session() as session:
        row = await session.get(LocalFolderSyncRunFile, file_row_id)
        if row is None:
            return
        row.outcome = outcome
        if error_class:
            row.error_class = error_class
        if data_id:
            row.data_id = data_id
        await session.commit()


async def _stop_requested(run_id: UUID) -> bool:
    async with get_relational_engine().get_async_session() as session:
        run = await session.get(LocalFolderSyncRun, run_id)
        return bool(run and run.stop_requested)


async def request_stop(source_id: UUID) -> LocalFolderSyncRun | None:
    run = await active_run(source_id)
    if run is None:
        return None
    async with get_relational_engine().get_async_session() as session:
        stored = await session.get(LocalFolderSyncRun, run.id)
        if stored is not None:
            stored.stop_requested = True
            await session.commit()
            await session.refresh(stored)
            return stored
    return run


async def _await_cognify_terminal(
    run_id: UUID, dataset_id: UUID, pipeline_run_id: UUID | None
) -> str:
    """Await a background cognify run's terminal state; a Stop cancels it (FR-0027)."""
    from cognee.modules.cognify.cancel import request_cognify_cancel
    from cognee.modules.pipelines.methods import get_pipeline_run_by_dataset
    from cognee.modules.pipelines.models import PipelineRunStatus
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    cancel_requested = False
    while True:
        if not cancel_requested and await _stop_requested(run_id):
            cancel_requested = True
            try:
                await request_cognify_cancel(dataset_id)
            except Exception:  # noqa: BLE001 - stop proceeds without a cancellable run
                logger.info("Stop requested but no cancellable cognify run on %s", dataset_id)
        latest = await get_pipeline_run_by_dataset(dataset_id, COGNIFY_PIPELINE_NAME)
        if latest is None:
            return "failed"
        if pipeline_run_id is not None and latest.pipeline_run_id != pipeline_run_id:
            # A newer run superseded ours; keep waiting for ours by id is not
            # possible through this helper, so treat the latest as the run.
            pass
        if latest.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED:
            return "cancelled" if cancel_requested else "completed"
        if latest.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED:
            return "cancelled" if cancel_requested else "failed"
        await asyncio.sleep(COGNIFY_POLL_SECONDS)


async def _refresh_processed_flags(source_id: UUID, dataset_id: UUID) -> None:
    async with get_relational_engine().get_async_session() as session:
        members = (
            (
                await session.execute(
                    select(LocalFolderSourceMember).where(
                        LocalFolderSourceMember.source_id == source_id
                    )
                )
            )
            .scalars()
            .all()
        )
        data_ids = [member.data_id for member in members]
        if not data_ids:
            return
        rows = (await session.execute(select(Data).where(Data.id.in_(data_ids)))).scalars().all()
        by_id = {row.id: row for row in rows}
        for member in members:
            row = by_id.get(member.data_id)
            if row is not None:
                member.processed = is_item_stamped(row, COGNIFY_PIPELINE_NAME, dataset_id)
        await session.commit()


async def execute_run(
    credential: IntegrationCredential,
    *,
    mode: str,
    trigger: str,
    actor_user,
) -> LocalFolderSyncRun:
    """Run one preview or apply to its terminal state and return the run row.

    Raises SourceConflictError before creating a run row when one is active
    (the caller decides 409 vs scheduled-skip); every other refusal closes
    the run ``blocked``/``failed``/``stopped`` rather than raising.
    """
    # Reload: the caller's credential object may carry metadata from before a
    # preview cleared requires_preview (or a rebind moved the pin).
    credential = await _fresh_credential(credential.id)
    source_id = source_id_of(credential)
    meta = metadata_of(credential)
    dataset_id = UUID(str(meta["dataset_id"]))
    root = _resolve_root_input(str(meta["root_uri"]))
    options = options_of(credential)

    if await active_run(source_id) is not None:
        raise SourceConflictError("A sync run is already active for this source.")

    from cognee.modules.users.methods import get_user

    owner = actor_user or await get_user(credential.user_id)
    generation = int(meta.get("preview_generation", 1))

    run = LocalFolderSyncRun(
        connection_id=credential.id,
        source_id=source_id,
        dataset_id=dataset_id,
        mode=mode,
        trigger=trigger,
        actor_user_id=getattr(owner, "id", None),
        state="running",
        phase="guards",
        effective_options=options.effective(server_default_options()),
        preview_generation=generation,
    )
    async with get_relational_engine().get_async_session() as session:
        session.add(run)
        await session.commit()
        await session.refresh(run)
    run_id = run.id

    applied: dict[str, int] = {}
    staging_root = _make_staging_dir(run_id)
    pipeline_run_ids: list[str] = []
    try:
        # Permissions (checked per run; scheduled runs act as the owner).
        permission = "read" if mode == "preview" else "delete"
        if await get_authorized_dataset(owner, dataset_id, permission) is None:
            raise BlockedRunError(
                "permission_denied", f"Run actor lacks {permission} permission on the dataset."
            )
        if mode == "apply" and await get_authorized_dataset(owner, dataset_id, "write") is None:
            raise BlockedRunError(
                "permission_denied", "Run actor lacks write permission on the dataset."
            )

        members = await load_members(source_id)
        member_infos = {
            path: MemberInfo(str(row.data_id), row.content_hash, bool(row.processed))
            for path, row in members.items()
        }

        def classify_now(listing: Listing) -> list[ClassifiedFile]:
            return classify(listing.listed, member_infos, listing.skipped)

        async def guarded_classify() -> tuple[Listing, list[ClassifiedFile]]:
            # The slot/host guards need no listing; the empty-root and
            # forget-all guards need the classified rows — classify first,
            # then guard, exactly so a listing error blocks before any guard
            # that would read the (possibly truncated) listing as truth.
            # FR-0033: a deleted `.cogneeignore` blocks before the tree is reviewed.
            # (Creation-time approval is recorded; runs never auto-recreate —
            # restore is the explicit human action.)
            from cognee.tasks.ingestion.ignore import cogneeignore_present

            if not cogneeignore_present(root):
                _meta = metadata_of(credential)
                raise _gate_missing_block(root, _meta.get("slot_host_path"), _meta.get("slot"))
            try:
                listing = await asyncio.to_thread(list_source_files, root, options)
            except Exception as error:
                raise BlockedRunError("listing_error", listing_block_message(error)) from error
            rows = classify_now(listing)
            run_guards(
                credential,
                root,
                mode=mode,
                trigger=trigger,
                members_exist=bool(members),
                listing=listing,
                classified=rows,
            )
            return listing, rows

        if mode == "preview":
            await _set_run_state(run_id, phase="classify")
            listing, rows = await guarded_classify()
            if await _stop_requested(run_id):
                await _set_run_state(run_id, state="stopped", ended=True)
                return await _get_run(run_id)
            await _set_run_state(run_id, phase="preflight", counts=class_counts(rows))
            file_ids = await _write_file_rows(run_id, rows)
            scan = await _scan_staged(run_id, root, rows, listing)
            if await _stop_requested(run_id):
                # A stopped preview never clears requires_preview (FR-0032).
                await _set_run_state(run_id, state="stopped", scan=scan, ended=True)
                return await _get_run(run_id)
            if scan.blocked:
                await _set_run_state(
                    run_id,
                    state="blocked",
                    scan=scan,
                    error_class="secret_scan",
                    error_message=scan_block_message(scan),
                    ended=True,
                )
                return await _get_run(run_id)
            await _set_run_state(run_id, state="done", phase="done", scan=scan, ended=True)
            if generation == int(
                metadata_of(await _fresh_credential(credential.id)).get("preview_generation", 1)
            ):
                await _update_metadata(credential, {"requires_preview": False})
            return await _get_run(run_id)

        # Apply: classification under the dataset lock, held to the end of forget.
        async with dataset_lock(dataset_id):
            # Re-read membership under the lock: a writer that replaced a
            # member while this run waited is classified as it now stands.
            members = await load_members(source_id)
            member_infos = {
                path: MemberInfo(str(row.data_id), row.content_hash, bool(row.processed))
                for path, row in members.items()
            }
            await _set_run_state(run_id, phase="classify")
            listing, rows = await guarded_classify()
            counts = class_counts(rows)
            baseline = await _latest_done_preview(source_id, generation)
            await _set_run_state(
                run_id,
                phase="preflight",
                counts=counts,
            )
            async with get_relational_engine().get_async_session() as session:
                stored = await session.get(LocalFolderSyncRun, run_id)
                if stored is not None:
                    stored.baseline_preview_run_id = baseline.id if baseline else None
                    await session.commit()
            file_ids = await _write_file_rows(run_id, rows)

            scan = await _scan_staged(run_id, root, rows, listing)
            if scan.blocked:
                await _set_run_state(
                    run_id,
                    state="blocked",
                    scan=scan,
                    error_class="secret_scan",
                    error_message=scan_block_message(scan),
                    ended=True,
                )
                return await _get_run(run_id)
            await _set_run_state(run_id, scan=scan)

            stopped, failed_count = await _apply_phases(
                credential=credential,
                owner=owner,
                run_id=run_id,
                root=root,
                options=options,
                rows=rows,
                listing=listing,
                file_ids=file_ids,
                applied=applied,
                pipeline_run_ids=pipeline_run_ids,
            )
            # A run that failed items is "failed", never a success wearing
            # planned counts: the tile reads state first, counts second.
            run_state = "stopped" if stopped else ("failed" if failed_count else "done")
            await _set_run_state(
                run_id,
                state=run_state,
                phase="done",
                applied_counts=dict(applied),
                pipeline_run_ids=pipeline_run_ids or None,
                error_class="SyncItemsFailed" if failed_count and not stopped else None,
                error_message=(
                    f"{failed_count} file(s) failed; see per-file rows" if failed_count else None
                ),
                ended=True,
            )
            if not stopped and (
                applied.get("added") or applied.get("updated") or applied.get("forgotten")
            ):
                await _maybe_improve(owner, dataset_id)
            return await _get_run(run_id)
    except BlockedRunError as error:
        await _set_run_state(
            run_id,
            state="blocked",
            error_class=error.reason,
            error_message=error.message,
            ended=True,
        )
        return await _get_run(run_id)
    except SourceConflictError:
        raise
    except Exception as error:
        logger.exception("Local folder sync run %s failed", run_id)
        await _set_run_state(
            run_id,
            state="failed",
            error_class=type(error).__name__,
            error_message=str(error)[:500],
            ended=True,
        )
        return await _get_run(run_id)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


async def _get_run(run_id: UUID) -> LocalFolderSyncRun:
    async with get_relational_engine().get_async_session() as session:
        run = await session.get(LocalFolderSyncRun, run_id)
        assert run is not None
        return run


async def _fresh_credential(credential_id: UUID) -> IntegrationCredential:
    async with get_relational_engine().get_async_session() as session:
        credential = await session.get(IntegrationCredential, credential_id)
        assert credential is not None
        return credential


async def _latest_done_preview(source_id: UUID, generation: int) -> LocalFolderSyncRun | None:
    async with get_relational_engine().get_async_session() as session:
        return (
            await session.execute(
                select(LocalFolderSyncRun)
                .where(
                    LocalFolderSyncRun.source_id == source_id,
                    LocalFolderSyncRun.mode == "preview",
                    LocalFolderSyncRun.state == "done",
                    LocalFolderSyncRun.preview_generation == generation,
                )
                .order_by(LocalFolderSyncRun.started_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()


async def _scan_staged(
    run_id: UUID, root: Path, rows: list[ClassifiedFile], listing: Listing
) -> PreflightResult:
    """Stage new+changed files in batches, scan the staged copies, delete each batch."""
    targets = [row.relative_path for row in rows if row.file_class in (CLASS_NEW, CLASS_CHANGED)]
    if not targets:
        return PreflightResult(status="passed")
    staging_root = _make_staging_dir(run_id)
    last_report_ref: str | None = None
    try:
        for start in range(0, len(targets), STAGING_BATCH_SIZE):
            batch = targets[start : start + STAGING_BATCH_SIZE]
            batch_dir = staging_root / f"batch-{start}"
            staged = await asyncio.to_thread(_stage_batch, batch_dir, root, batch)
            origin_map = {staged_path: str(root / rel) for rel, staged_path in staged.items()}
            result = await run_preflight(batch_dir, origin_map)
            shutil.rmtree(batch_dir, ignore_errors=True)
            if result.blocked:
                return result
            # Keep the batch's report reference: a passing run still records
            # which per-run scan report vouches for it (FR-0032 P2).
            last_report_ref = result.report_ref or last_report_ref
        return PreflightResult(status="passed", report_ref=last_report_ref)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


async def _apply_phases(
    *,
    credential,
    owner,
    run_id: UUID,
    root: Path,
    options: LocalFolderOptions,
    rows: list[ClassifiedFile],
    listing: Listing,
    file_ids: dict[str, UUID],
    applied: dict[str, int],
    pipeline_run_ids: list[str],
) -> tuple[bool, int]:
    """Add -> update -> forget. Returns (stopped, failed_count)."""
    from cognee.api.v1.add import add
    from cognee.api.v1.cognify import cognify
    from cognee.api.v1.forget import forget
    from cognee.api.v1.update import update
    from cognee.tasks.ingestion.data_item import DataItem

    source_id = source_id_of(credential)
    dataset_id = UUID(str(metadata_of(credential)["dataset_id"]))
    staging_root = _make_staging_dir(run_id)

    failed_count = 0
    try:
        # ---- Add phase ---------------------------------------------------- #
        await _set_run_state(run_id, phase="add")
        new_rows = [row for row in rows if row.file_class == CLASS_NEW]
        new_data_ids: list[UUID] = []
        # FR-0033: re-verify against current ignore rules at apply time
        # (fail-closed on preview→apply drift); the listing already filtered,
        # so this only fires when rules or files changed since preview.
        from cognee.tasks.ingestion.ignore import CogneeIgnore

        apply_ignore = CogneeIgnore(root, exclude=options.exclude)
        for start in range(0, len(new_rows), STAGING_BATCH_SIZE):
            batch = new_rows[start : start + STAGING_BATCH_SIZE]
            kept_rows = []
            for row in batch:
                if apply_ignore.should_skip(root / row.relative_path)[0]:
                    await _set_file_outcome(
                        file_ids[row.relative_path], "failed", error_class="cogneeignore_denied"
                    )
                    failed_count += 1
                else:
                    kept_rows.append(row)
            batch_dir = staging_root / f"add-{start}"
            staged = await asyncio.to_thread(
                _stage_batch, batch_dir, root, [row.relative_path for row in kept_rows]
            )
            for row in kept_rows:
                if await _stop_requested(run_id):
                    return True, failed_count
                pinned = uuid5(source_id, row.relative_path)
                # Hand add() an upload-shaped handle to the staged copy, never
                # the staged PATH: strict ingest refuses caller paths outside
                # the allowed roots AND inside cognee-managed roots, so no
                # staging location passes on the team stack (live 2026-12-15:
                # path-shaped adds failed 400, raw bytes in a DataItem are
                # unsupported by the saver). Origin is recorded as source_uri.
                from fastapi import UploadFile

                handle = open(staged[row.relative_path], "rb")  # noqa: SIM115 - closed in finally after the await
                item = DataItem(
                    data=UploadFile(filename=row.relative_path, file=handle),
                    data_id=pinned,
                    external_metadata={"source_uri": (root / row.relative_path).resolve().as_uri()},
                    system_metadata={"local_folder_preflight": "passed"},
                )
                try:
                    await add(
                        data=item,
                        dataset_id=dataset_id,
                        user=owner,
                        node_set=options.node_set,
                    )
                except Exception as error:  # noqa: BLE001 - recorded as a failed file row below
                    failed_count += 1
                    await _set_file_outcome(
                        file_ids[row.relative_path], "failed", error_class=type(error).__name__
                    )
                    continue
                finally:
                    handle.close()
                new_data_ids.append(pinned)
                await _upsert_member(
                    source_id,
                    dataset_id,
                    row.relative_path,
                    pinned,
                    listing.listed[row.relative_path],
                    processed=False,
                )
                await _set_file_outcome(file_ids[row.relative_path], "applied", data_id=pinned)
                applied["added"] = applied.get("added", 0) + 1
            shutil.rmtree(batch_dir, ignore_errors=True)

        incomplete_ids = [
            UUID(row.data_id) for row in rows if row.file_class == CLASS_INCOMPLETE and row.data_id
        ]
        to_cognify = new_data_ids + incomplete_ids
        if to_cognify:
            if await _stop_requested(run_id):
                return True, failed_count
            runs = await cognify(
                datasets=[dataset_id],
                user=owner,
                processing_mode=options.processing_mode,
                data_per_batch=options.data_per_batch,
                chunks_per_batch=options.chunks_per_batch,
                data=to_cognify,
                run_in_background=True,
                raise_on_error=False,
            )
            for info in (runs or {}).values():
                pipeline_run_ids.append(str(info.pipeline_run_id))
            outcome = await _await_cognify_terminal(
                run_id, dataset_id, pipeline_run_ids[-1] and UUID(pipeline_run_ids[-1]) or None
            )
            await _refresh_processed_flags(source_id, dataset_id)
            if outcome == "cancelled" or await _stop_requested(run_id):
                return True, failed_count

        # ---- Update phase ------------------------------------------------- #
        await _set_run_state(run_id, phase="update")
        changed_rows = [row for row in rows if row.file_class == CLASS_CHANGED]
        for start in range(0, len(changed_rows), STAGING_BATCH_SIZE):
            batch = changed_rows[start : start + STAGING_BATCH_SIZE]
            batch_dir = staging_root / f"update-{start}"
            staged = await asyncio.to_thread(
                _stage_batch, batch_dir, root, [row.relative_path for row in batch]
            )
            for row in batch:
                if await _stop_requested(run_id):
                    return True, failed_count
                assert row.data_id
                from fastapi import UploadFile

                handle = open(staged[row.relative_path], "rb")  # noqa: SIM115 - closed in finally after the await
                try:
                    result = await update(
                        data_id=UUID(row.data_id),
                        data=DataItem(
                            data=UploadFile(filename=row.relative_path, file=handle),
                            system_metadata={"local_folder_preflight": "passed"},
                        ),
                        dataset_id=dataset_id,
                        user=owner,
                        node_set=options.node_set,
                        processing_mode=options.processing_mode,
                        data_per_batch=options.data_per_batch,
                        chunks_per_batch=options.chunks_per_batch,
                    )
                except Exception as error:  # noqa: BLE001 - recorded as a failed file row below
                    failed_count += 1
                    await _set_file_outcome(
                        file_ids[row.relative_path], "failed", error_class=type(error).__name__
                    )
                    continue
                finally:
                    handle.close()
                if isinstance(result, dict) and result.get("status") == "failed":
                    failed_count += 1
                    await _set_file_outcome(
                        file_ids[row.relative_path],
                        "failed",
                        error_class=(result.get("error") or {}).get("error_class"),
                    )
                    continue
                await _upsert_member(
                    source_id,
                    dataset_id,
                    row.relative_path,
                    UUID(row.data_id),
                    listing.listed[row.relative_path],
                    processed=True,
                )
                await _set_file_outcome(file_ids[row.relative_path], "applied")
                applied["updated"] = applied.get("updated", 0) + 1
            shutil.rmtree(batch_dir, ignore_errors=True)

        # ---- Forget phase (last) ------------------------------------------ #
        await _set_run_state(run_id, phase="forget")
        for row in rows:
            if row.file_class != CLASS_MISSING or not row.data_id:
                continue
            if await _stop_requested(run_id):
                return True, failed_count
            try:
                await forget(data_id=UUID(row.data_id), dataset_id=dataset_id, user=owner)
            except Exception as error:  # noqa: BLE001 - recorded as a failed file row below
                failed_count += 1
                await _set_file_outcome(
                    file_ids[row.relative_path], "failed", error_class=type(error).__name__
                )
                continue
            await _delete_member(UUID(row.data_id))
            await _set_file_outcome(file_ids[row.relative_path], "applied")
            applied["forgotten"] = applied.get("forgotten", 0) + 1
        return False, failed_count
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


async def _upsert_member(
    source_id: UUID,
    dataset_id: UUID,
    relative_path: str,
    data_id: UUID,
    content_hash: str,
    *,
    processed: bool,
) -> None:
    async with get_relational_engine().get_async_session() as session:
        existing = (
            await session.execute(
                select(LocalFolderSourceMember).where(
                    LocalFolderSourceMember.source_id == source_id,
                    LocalFolderSourceMember.relative_path == relative_path,
                )
            )
        ).scalar_one_or_none()
        if existing is None:
            session.add(
                LocalFolderSourceMember(
                    source_id=source_id,
                    data_id=data_id,
                    dataset_id=dataset_id,
                    relative_path=relative_path,
                    content_hash=content_hash,
                    scan_hash=content_hash,
                    processed=processed,
                )
            )
        else:
            existing.data_id = data_id
            existing.content_hash = content_hash
            existing.scan_hash = content_hash
            existing.processed = processed
        await session.commit()


async def _delete_member(data_id: UUID) -> None:
    async with get_relational_engine().get_async_session() as session:
        member = (
            await session.execute(
                select(LocalFolderSourceMember).where(LocalFolderSourceMember.data_id == data_id)
            )
        ).scalar_one_or_none()
        if member is not None:
            await session.delete(member)
            await session.commit()


async def _maybe_improve(owner, dataset_id: UUID) -> None:
    """The post-apply improve() remember() runs, respecting IMPROVE_AUTO_ENABLED."""
    try:
        from cognee.modules.improve.config import get_improve_config

        if not get_improve_config().auto_enabled:
            return
        from cognee.api.v1.improve import improve

        await improve(datasets=[dataset_id], user=owner)
    except Exception:
        logger.exception("Post-sync improve failed; the sync itself is recorded complete")


# --------------------------------------------------------------------------- #
# Per-item actions and source removal
# --------------------------------------------------------------------------- #


async def resync_item(credential: IntegrationCredential, data_id: UUID, actor_user) -> dict:
    """Reread one member file: update if changed, forget if gone (404/409 shaped)."""
    from cognee.api.v1.forget import forget
    from cognee.api.v1.update import update as cognee_update

    source_id = source_id_of(credential)
    dataset_id = UUID(str(metadata_of(credential)["dataset_id"]))
    root = _resolve_root_input(str(metadata_of(credential)["root_uri"]))
    options = options_of(credential)
    if await active_run(source_id) is not None:
        raise SourceConflictError("A sync run is already active for this source.")
    member = await _member_by_data_id(data_id)
    if member is None or member.source_id != source_id:
        raise LookupError("data_id is not a member of this source")

    async with dataset_lock(dataset_id):
        path = root / member.relative_path
        if not path.is_file():
            await forget(data_id=data_id, dataset_id=dataset_id, user=actor_user)
            await _delete_member(data_id)
            return {"action": "forgotten", "data_id": str(data_id)}
        current_hash = await asyncio.to_thread(hash_file, path)
        if current_hash == member.content_hash and member.processed:
            return {"action": "unchanged", "data_id": str(data_id)}
        staging_root = _make_staging_dir(uuid4())
        try:
            staged = await asyncio.to_thread(
                _stage_batch, staging_root, root, [member.relative_path]
            )
            scan = await run_preflight(
                staging_root,
                {staged[member.relative_path]: str(path)},
            )
            if scan.blocked:
                raise BlockedRunError("secret_scan", scan_block_message(scan))
            if current_hash != member.content_hash:
                from fastapi import UploadFile

                from cognee.tasks.ingestion.data_item import DataItem

                handle = open(staged[member.relative_path], "rb")  # noqa: SIM115 - closed in finally after the await
                try:
                    result = await cognee_update(
                        data_id=data_id,
                        data=DataItem(
                            data=UploadFile(filename=Path(member.relative_path).name, file=handle),
                            system_metadata={"local_folder_preflight": "passed"},
                        ),
                        dataset_id=dataset_id,
                        user=actor_user,
                        node_set=options.node_set,
                        processing_mode=options.processing_mode,
                        data_per_batch=options.data_per_batch,
                        chunks_per_batch=options.chunks_per_batch,
                    )
                finally:
                    handle.close()
                if isinstance(result, dict) and result.get("status") == "failed":
                    return {"action": "failed", "data_id": str(data_id)}
                await _upsert_member(
                    source_id,
                    dataset_id,
                    member.relative_path,
                    data_id,
                    current_hash,
                    processed=True,
                )
                return {"action": "updated", "data_id": str(data_id)}
            # Unchanged but unprocessed: cognify just this document.
            from cognee.api.v1.cognify import cognify

            await cognify(
                datasets=[dataset_id],
                user=actor_user,
                data=[data_id],
                processing_mode=options.processing_mode,
                data_per_batch=options.data_per_batch,
                chunks_per_batch=options.chunks_per_batch,
            )
            await _refresh_processed_flags(source_id, dataset_id)
            return {"action": "cognified", "data_id": str(data_id)}
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)


async def forget_and_exclude(credential: IntegrationCredential, data_id: UUID, actor_user) -> dict:
    """Forget one member and exclude its path going forward (generation bump only)."""
    from cognee.api.v1.forget import forget

    source_id = source_id_of(credential)
    dataset_id = UUID(str(metadata_of(credential)["dataset_id"]))
    if await active_run(source_id) is not None:
        raise SourceConflictError("A sync run is already active for this source.")
    member = await _member_by_data_id(data_id)
    if member is None or member.source_id != source_id:
        raise LookupError("data_id is not a member of this source")
    async with dataset_lock(dataset_id):
        await forget(data_id=data_id, dataset_id=dataset_id, user=actor_user)
        await _delete_member(data_id)
    options = options_of(credential)
    options.exclude = [*options.exclude, escape_exclude_path(member.relative_path)]
    await _update_metadata(credential, {"options": options.to_dict()})
    # Excluding one already-forgotten file cannot change any other file's
    # classification, so the generation bumps but no preview is required.
    await _bump_preview_generation(credential)
    return {"action": "forgotten_and_excluded", "data_id": str(data_id)}


async def _member_by_data_id(data_id: UUID) -> LocalFolderSourceMember | None:
    async with get_relational_engine().get_async_session() as session:
        return (
            await session.execute(
                select(LocalFolderSourceMember).where(LocalFolderSourceMember.data_id == data_id)
            )
        ).scalar_one_or_none()


async def remove_source(
    credential: IntegrationCredential, *, forget_documents: bool, actor_user
) -> None:
    """Remove the source; with ``forget_documents``, forget only member rows."""
    if await active_run(source_id_of(credential)) is not None:
        raise SourceConflictError("A sync run is already active for this source.")
    dataset_id = UUID(str(metadata_of(credential)["dataset_id"]))
    if forget_documents:
        from cognee.api.v1.forget import forget

        members = await load_members(source_id_of(credential))
        async with dataset_lock(dataset_id):
            for member in members.values():
                await forget(data_id=member.data_id, dataset_id=dataset_id, user=actor_user)
        async with get_relational_engine().get_async_session() as session:
            for member in members.values():
                stored = await session.get(LocalFolderSourceMember, member.id)
                if stored is not None:
                    await session.delete(stored)
            await session.commit()
    else:
        async with get_relational_engine().get_async_session() as session:
            result = await session.execute(
                select(LocalFolderSourceMember).where(
                    LocalFolderSourceMember.source_id == source_id_of(credential)
                )
            )
            for member in result.scalars().all():
                await session.delete(member)
            await session.commit()
    from cognee.modules.integrations.credentials import revoke_credential_by_account

    await revoke_credential_by_account(
        PROVIDER, str(credential.provider_account_id), revoked_by="owner"
    )


async def rebind_source(credential: IntegrationCredential, user) -> IntegrationCredential:
    """Accept the slot's current host path as the pin, re-adopt, force a preview."""
    meta = metadata_of(credential)
    root = _resolve_root_input(str(meta["root_uri"]))
    slot, _slot_path, host, team = slot_for_root(root)
    if team and host is None:
        raise BlockedRunError("slot_not_configured", "Slot is not configured.")
    await _update_metadata(
        credential,
        {"slot": slot, "slot_host_path": host if team else meta.get("slot_host_path")},
    )
    fresh = await _fresh_credential(credential.id)
    await adopt_existing_rows(fresh, credential.user_id)
    await _bump_preview_generation(fresh, requires_preview=True)
    return await _fresh_credential(credential.id)


async def is_member(data_id: UUID) -> bool:
    return await _member_by_data_id(data_id) is not None


def member_view(member: LocalFolderSourceMember) -> dict:
    return {
        "data_id": str(member.data_id),
        "source_id": str(member.source_id),
        "dataset_id": str(member.dataset_id),
        "relative_path": member.relative_path,
        "processed": bool(member.processed),
    }


async def list_members_for_dataset(dataset_id: UUID) -> list[LocalFolderSourceMember]:
    """Every member row in one dataset (the dataset page's origin badges)."""
    async with get_relational_engine().get_async_session() as session:
        rows = (
            await session.execute(
                select(LocalFolderSourceMember)
                .where(LocalFolderSourceMember.dataset_id == dataset_id)
                .order_by(LocalFolderSourceMember.relative_path)
            )
        ).scalars()
        return list(rows)


def detect_candidate_roots(
    rows: list[tuple[UUID, str | Path]],
) -> dict[tuple[UUID, Path], int]:
    """Infer top-level ingested roots per dataset from document paths (FR-0032 P4 v2).

    ``rows`` are (dataset_id, file path) per document. Ingestion always
    started at one selected root and searched it recursively, so a detected
    tile must name that root — not every leaf directory. Per dataset, build
    the folder tree over the allowed roots and descend: an aggregate root
    (an allowed root itself) recurses into its children; a folder with
    documents of its own, or with more than one document-bearing child, is a
    candidate root; a documentless single-child chain descends to the child.
    Two folders ingested separately under one slot stay two tiles; one
    recursively-ingested tree collapses to its top folder. Paths outside the
    allowed roots (cognee's own storage, when roots are configured) are not
    candidates. Heuristic v2 — the wizard's manual browse remains precise.
    """
    from collections import Counter, defaultdict

    tops = configured_roots() or [Path("/")]
    per_dataset: dict[UUID, Counter] = defaultdict(Counter)
    for dataset_id, file_path in rows:
        path = Path(file_path)
        if tops != [Path("/")] and not any(_is_within(path, top) for top in tops):
            continue
        per_dataset[dataset_id][path.parent] += 1

    results: dict[tuple[UUID, Path], int] = {}
    for dataset_id, direct in per_dataset.items():
        nodes: set[Path] = set()
        for folder in direct:
            current = folder
            while True:
                nodes.add(current)
                if current in tops or current.parent == current:
                    break
                current = current.parent
        children: dict[Path, set[Path]] = defaultdict(set)
        for node in nodes:
            if node.parent != node and node.parent in nodes:
                children[node.parent].add(node)

        def subtree_total(node: Path, _direct=direct, _children=children) -> int:
            return _direct.get(node, 0) + sum(
                subtree_total(c, _direct, _children) for c in _children[node]
            )

        candidates: dict[Path, int] = {}

        def visit(
            node: Path,
            is_top: bool,
            _direct=direct,
            _children=children,
            _candidates=candidates,
            _total=subtree_total,
        ) -> None:
            total = _total(node)
            if total == 0:
                return
            bearing = [c for c in _children[node] if _total(c) > 0]
            if is_top:
                for child in bearing:
                    visit(child, False, _direct, _children, _candidates, _total)
                return
            if _direct.get(node, 0) == 0 and len(bearing) == 1:
                visit(bearing[0], False, _direct, _children, _candidates, _total)
                return
            _candidates[node] = total

        covered_tops = [top for top in tops if top in nodes]
        for top in covered_tops:
            visit(top, True)
        if not covered_tops:
            # No configured top contains these paths (unrestricted upstream):
            # fall back to each minimal ancestor chain's branching folder.
            for folder in sorted(direct):
                visit(folder, False)
        for folder, count in candidates.items():
            results[(dataset_id, folder)] = count
    return results


# Backwards-compatible name for earlier callers/tests of the grouping step.
group_detected_folders = detect_candidate_roots


@dataclass
class DetectedMapping:
    dataset_id: UUID
    dataset_name: str | None
    folder_path: str
    root_uri: str
    document_count: int


async def detect_mappings(user) -> list[DetectedMapping]:
    """Folder↔dataset pairings visible in already-ingested documents (FR-0032 P4).

    For every dataset the user may write, documents owned by the user whose
    canonical origin path sits in a folder — excluding documents already
    members of an active source — rolled up to the top-level folder each
    was ingested from (see :func:`detect_candidate_roots`). Suggestions only: nothing is
    bound until a tile is scoped (create + adopt) or the wizard confirms.
    """
    from cognee.modules.data.methods import get_authorized_existing_datasets

    datasets = await get_authorized_existing_datasets(None, "write", user)
    if not datasets:
        return []
    by_id = {dataset.id: dataset for dataset in datasets}

    async with get_relational_engine().get_async_session() as session:
        account_rows = (
            (
                await session.execute(
                    select(IntegrationCredential.provider_account_id).where(
                        IntegrationCredential.provider == PROVIDER,
                        IntegrationCredential.status == STATUS_ACTIVE,
                    )
                )
            )
            .scalars()
            .all()
        )
        active_source_ids = {UUID(str(account_id)) for account_id in account_rows if account_id}
        member_rows = (
            await session.execute(
                select(
                    LocalFolderSourceMember.data_id,
                    LocalFolderSourceMember.source_id,
                )
            )
        ).all()
        member_data_ids = {
            data_id for data_id, owner_source in member_rows if owner_source in active_source_ids
        }
        id_rows = (
            await session.execute(
                select(Data.id, Data.dataset_id, Data.original_data_location).where(
                    Data.dataset_id.in_(list(by_id)),
                    Data.owner_id == user.id,
                    Data.original_data_location.is_not(None),
                )
            )
        ).all()

    from cognee.infrastructure.files.utils.local_path_safety import get_cognee_internal_roots

    try:
        internal_roots = get_cognee_internal_roots()
    except Exception:  # noqa: BLE001 - detection must not fail on root enumeration
        internal_roots = ()

    grouped_rows: list[tuple[UUID, str]] = []
    for data_id, dataset_id, location in id_rows:
        if data_id in member_data_ids:
            continue
        normalized = _normalize_location(location)
        if normalized is None:
            continue
        file_path = Path(url2pathname(urlparse(normalized).path))
        # cognee's own stored copies are not ingestion roots.
        if any(_is_within(file_path, root) for root in internal_roots):
            continue
        grouped_rows.append((dataset_id, str(file_path)))

    groups = detect_candidate_roots(grouped_rows)
    mappings = [
        DetectedMapping(
            dataset_id=dataset_id,
            dataset_name=getattr(by_id.get(dataset_id), "name", None),
            folder_path=str(folder),
            root_uri=folder.resolve().as_uri() if folder.exists() else Path(folder).as_uri(),
            document_count=count,
        )
        for (dataset_id, folder), count in sorted(
            groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
        )
        if folder.exists()
    ]
    return mappings
