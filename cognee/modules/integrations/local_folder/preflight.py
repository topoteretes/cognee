"""Ingest preflight hook (FR-0032 D2): one seam, no-op by default.

A hook scans a directory of staged copies and reports whether what would be
ingested may be stored. The engine default registers nothing and every run
passes; the team deployment registers the Gitleaks implementation through
``COGNEE_INGEST_PREFLIGHT=gitleaks`` (see ``gitleaks_preflight``), and the
same hook guards one-shot path ingests, uploads, and ``update()``
replacements — scanned bytes are the ingested bytes, except the documented
one-shot path ingest, which scans the resolved paths in place.

The hook contract: ``async (scan_dir: Path, origin_map: dict[Path, str]) ->
PreflightResult`` where ``origin_map`` maps each scanned file to the origin
it came from (a host path on the team stack, ``upload:<name>`` or ``text`` otherwise).
A ``blocked`` result refuses the whole run before anything is applied.
"""

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from cognee.shared.logging_utils import get_logger

logger = get_logger("local_folder.preflight")

PREFLIGHT_ENV = "COGNEE_INGEST_PREFLIGHT"
# The origin of a text. An origin is written to reports and errors, and an absolute one can
# match a reviewed finding, so it never holds the text itself or a bare caller-chosen name.
TEXT_ORIGIN = "text"


@dataclass
class PreflightResult:
    status: str = "passed"  # "passed" | "blocked"
    finding_count: int = 0
    report_ref: str | None = None
    details: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.status == "blocked"


PreflightHook = Callable[[Path, dict[Path, str]], Awaitable[PreflightResult]]

_hook: PreflightHook | None = None
_loaded_from_env = False


def register_preflight_hook(hook: PreflightHook | None) -> None:
    global _hook
    _hook = hook


def get_preflight_hook() -> PreflightHook | None:
    return _hook


def load_preflight_hook_from_env() -> None:
    """Register the hook the environment names. Fail closed: an unknown name,
    or ``gitleaks`` with its binary missing/wrong, raises instead of running
    unscanned (FR-0032 P2). Called at API startup and lazily on first use."""
    global _loaded_from_env
    if _loaded_from_env:
        return
    _loaded_from_env = True
    name = os.getenv(PREFLIGHT_ENV, "").strip().lower()
    if not name:
        return
    if name == "gitleaks":
        from cognee.modules.integrations.local_folder.gitleaks_preflight import (
            gitleaks_hook,
            validate_gitleaks_installation,
        )

        validate_gitleaks_installation()
        register_preflight_hook(gitleaks_hook)
        logger.info("Ingest preflight hook registered: gitleaks")
        return
    raise RuntimeError(f"Unknown {PREFLIGHT_ENV}={name!r}; refusing to start unscanned")


def validate_preflight_configuration() -> None:
    """Startup check (FR-0032): a configured-but-unloadable hook refuses startup."""
    from cognee.tasks.ingestion.resolve_data_directories import is_documents_only_enabled

    if is_documents_only_enabled():
        name = os.getenv(PREFLIGHT_ENV, "").strip().lower()
        if name != "gitleaks":
            raise RuntimeError(
                "COGNEE_DOCUMENTS_ONLY=true requires COGNEE_INGEST_PREFLIGHT=gitleaks; "
                "refusing to start unscanned"
            )
    load_preflight_hook_from_env()


async def run_preflight(scan_dir: Path, origin_map: dict[Path, str]) -> PreflightResult:
    """Run the registered hook, or pass when none is registered (upstream default)."""
    load_preflight_hook_from_env()
    if _hook is None:
        return PreflightResult(status="passed")
    return await _hook(scan_dir, origin_map)


async def preflight_staged_inputs(
    inputs: list[tuple[Path | None, bytes | None, str, str]],
) -> PreflightResult:
    """Stage ``(source_path, content_bytes, origin, filename)`` inputs and scan them.

    Exactly one of path/bytes is set per input. Staging is a fresh 0700
    directory removed on return, so what was scanned is what the caller goes
    on to ingest from its own copies.
    """
    import shutil
    import tempfile

    load_preflight_hook_from_env()
    if _hook is None or not inputs:
        return PreflightResult(status="passed")
    staging = Path(tempfile.mkdtemp(prefix="cognee-preflight-"))
    try:
        staging.chmod(0o700)
        origin_map: dict[Path, str] = {}
        for index, (source, content, origin, filename) in enumerate(inputs):
            staged = staging / f"{index}-{Path(filename).name or 'document'}"
            if source is not None:
                shutil.copyfile(source, staged)
            else:
                staged.write_bytes(content or b"")
            origin_map[staged] = origin
        return await _hook(staging, origin_map)
    finally:
        import shutil as _shutil

        _shutil.rmtree(staging, ignore_errors=True)


async def collect_preflight_inputs(data) -> list[tuple[Path | None, bytes | None, str, str]]:
    """The files/bytes an ingest input carries, for :func:`preflight_staged_inputs`.

    Server paths contribute their path (the caller then reads the same file);
    uploads and literal text contribute their bytes. A file URL that names no
    file is refused with :class:`IngestionError`. Anything unrecognised
    contributes nothing — the loaders downstream remain the authority on it.
    """
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    # Deferred: the ingestion package imports this one.
    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.tasks.ingestion.ignore import scoped_ignore_options
    from cognee.tasks.ingestion.resolve_data_directories import (
        _resolve_existing_local_path,
        list_local_directory_files,
    )

    exclude, use_default_ignores = scoped_ignore_options()
    inputs: list[tuple[Path | None, bytes | None, str, str]] = []

    async def _one(item) -> None:
        # DataItem wraps the real input.
        filename_hint = getattr(item, "filename", None) or getattr(item, "name", None)
        if hasattr(item, "data") and type(item).__name__ == "DataItem":
            # Bytes a caller already scanned this request (a sync's staged
            # snapshot, an update() replacement) are not scanned twice: the
            # second scan would see staging paths and lose the origin mapping
            # the first scan's reviewed fingerprints depend on.
            system_metadata = getattr(item, "system_metadata", None) or {}
            if system_metadata.get("local_folder_preflight") == "passed":
                return
            if item.literal_text and isinstance(item.data, str):
                inputs.append((None, item.data.encode("utf-8"), TEXT_ORIGIN, "document.txt"))
                return
            await _one(item.data)
            return
        if isinstance(item, (bytes, bytearray)):
            inputs.append(
                (None, bytes(item), filename_hint or "upload", str(filename_hint or "upload"))
            )
            return
        if isinstance(item, str):
            parsed = urlparse(item)
            # Decoded and resolved exactly as the saver does it: a spelling only one of
            # them understands would store a file that was never scanned.
            is_file_url = parsed.scheme == "file"
            local_path = _resolve_existing_local_path(
                url2pathname(parsed.path) if is_file_url else item
            )
            if local_path is not None and local_path.is_file():
                inputs.append((local_path, None, str(local_path), local_path.name))
                return
            if local_path is not None and local_path.is_dir():
                # Every file the ingest could take. ``exclude`` can take files out, which a
                # code project ignores, and let files back in ("!name"), so list both ways.
                listed = [
                    path
                    for patterns in ([None, exclude] if exclude else [None])
                    for path in list_local_directory_files(
                        local_path,
                        exclude=patterns,
                        use_default_ignores=use_default_ignores,
                        ingesting=False,
                    )
                ]
                for found in dict.fromkeys(listed):
                    found_path = Path(found)
                    inputs.append((found_path, None, str(found_path), found_path.name))
                return
            if is_file_url:
                # The saver never stores a file URL as text, so there is nothing to scan.
                raise IngestionError(
                    message="Local file does not exist or is not a file.", status_code=400
                )
            inputs.append((None, item.encode("utf-8"), TEXT_ORIGIN, "document.txt"))
            return
        # UploadFile and other file-like objects.
        read = getattr(item, "read", None)
        if callable(read):
            try:
                content = read()
                if hasattr(content, "__await__"):
                    content = await content
                if not isinstance(content, (bytes, bytearray)):
                    content = b""
                seek = getattr(item, "seek", None)
                if callable(seek):
                    try:
                        sought = seek(0)
                        if hasattr(sought, "__await__"):
                            await sought
                    except OSError:
                        pass
            except OSError:
                return
            name = str(filename_hint or "upload")
            inputs.append((None, bytes(content), f"upload:{name}", name))

    items = data if isinstance(data, list) else [data]
    for item in items:
        await _one(item)
    return inputs


async def preflight_ingest_data(data) -> None:
    """Scan one ingest input (path, upload, text, DataItem) before it is stored.

    Raises :class:`IngestPreflightBlockedError` on a blocked result. With no
    hook registered this is a pass, so non-team servers pay nothing.
    """
    load_preflight_hook_from_env()
    if _hook is None:
        return
    inputs = await collect_preflight_inputs(data)
    result = await preflight_staged_inputs(inputs)
    if result.blocked:
        raise IngestPreflightBlockedError(result)


class IngestPreflightBlockedError(RuntimeError):
    """A preflight hook blocked an ingest outside a sync run (one-shot, upload, update)."""

    def __init__(self, result: PreflightResult):
        self.result = result
        detail = "; ".join(result.details[:5])
        super().__init__(
            f"Ingest refused by the preflight scan ({result.finding_count} finding(s)"
            + (f"; report: {result.report_ref}" if result.report_ref else "")
            + (f"; {detail}" if detail else "")
            + ")"
        )
