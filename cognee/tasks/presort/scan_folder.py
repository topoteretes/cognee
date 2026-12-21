"""
Folder scanning for presort: walk a directory, filter junk, and collect cheap
per-file metadata (no content hashing here — that is done lazily by
``detect_duplicates.hash_files`` so unique large files are not read in full).
"""

from pathlib import Path

from cognee.infrastructure.files.utils.guess_file_type import guess_file_type
from cognee.infrastructure.files.utils.is_text_content import is_text_content
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.code_repo import SKIP_DIRS
from cognee.tasks.ingestion.ignore import (
    CogneeIgnore,
    reconcile_cogneeignore,
    scoped_reconcile_options,
)

from .models import FileRecord, JunkFile

logger = get_logger("presort")

# OS droppings, partial downloads, and caches are judged by CogneeIgnore's
# built-in patterns (FR-0033 folded presort's private junk lists in there);
# presort additionally treats hidden files/dirs and empty files as junk.

_SNIFF_BYTES = 8192
_TEXT_APPLICATION_MIMES = frozenset({"application/json", "application/xml", "application/yaml"})


def _claimable_extensions() -> frozenset:
    """Path extensions any registered loader (code included) claims.

    Keyed on path extensions only — content sniffing reports unknown binaries
    as text, so it cannot answer "would cognee know what to do with this?".
    """
    from cognee.infrastructure.loaders import get_loader_engine
    from cognee.infrastructure.loaders.core.code_loader import SUPPORTED_CODE_EXTENSIONS

    loader_engine = get_loader_engine()
    extensions: set = set(SUPPORTED_CODE_EXTENSIONS)
    for loader_name in loader_engine.get_available_loaders():
        extensions.update(
            ext.lower() for ext in loader_engine.get_loader_info(loader_name)["extensions"]
        )
    return frozenset(extensions)


def _junk_reason(relative_path: Path, size_bytes: int, ignore: CogneeIgnore, root: Path) -> str:
    for part in relative_path.parts[:-1]:
        if part in SKIP_DIRS:
            return f"inside skipped directory {part!r}"
    skipped, reason = ignore.should_skip(root / relative_path)
    if skipped:
        return f"ignored by cogneeignore rules ({reason})"
    for part in relative_path.parts[:-1]:
        if part.startswith("."):
            return f"inside hidden directory {part!r}"
    file_name = relative_path.name
    if file_name.startswith("."):
        return "hidden file"
    if size_bytes == 0:
        return "empty file"
    return ""


async def scan_folder(
    root: Path,
    *,
    include_subdirectories: bool = True,
) -> tuple[list[FileRecord], list[JunkFile]]:
    """Walk `root` and return (kept file records, junk files with reasons)."""
    from cognee.infrastructure.loaders.core.code_loader import SUPPORTED_CODE_EXTENSIONS

    # FR-0033: reconciling the target folder is the first check, before scanning it.
    choice, custom_text = scoped_reconcile_options()
    reconcile_cogneeignore(root, choice=choice, custom_text=custom_text, surface="presort")

    claimable = _claimable_extensions()
    ignore = CogneeIgnore(root)
    kept: list[FileRecord] = []
    junk: list[JunkFile] = []

    candidates = sorted(root.rglob("*")) if include_subdirectories else sorted(root.iterdir())
    for file_path in candidates:
        try:
            if not file_path.is_file() or file_path.is_symlink():
                continue
            size_bytes = file_path.stat().st_size
        except OSError as error:
            junk.append(JunkFile(path=str(file_path), reason=f"unreadable: {error}"))
            continue

        relative = file_path.relative_to(root)
        reason = _junk_reason(relative, size_bytes, ignore, root)
        if reason:
            junk.append(JunkFile(path=str(file_path), reason=reason))
            continue

        extension = file_path.suffix.lstrip(".").lower()
        record = FileRecord(
            path=str(file_path),
            name=file_path.name,
            extension=extension,
            size_bytes=size_bytes,
            loader_claimed=extension in claimable,
            is_code=extension in SUPPORTED_CODE_EXTENSIONS,
        )

        try:
            with open(file_path, "rb") as file:
                sample = file.read(_SNIFF_BYTES)
                file.seek(0)
                file_type = guess_file_type(file, file_path.name)
            record.mime_type = file_type.mime
            if not record.extension:
                record.extension = file_type.extension
            # A media/archive mime always wins over the byte heuristic (a short
            # sample of a binary format can look ASCII-ish). JSON, XML and YAML are
            # text formats under application/, and TextLoader ingests them, so they
            # stay text and get the PII content scan.
            mime = record.mime_type or ""
            non_text_mime = mime.startswith(("image/", "audio/", "video/")) or (
                mime.startswith("application/") and mime not in _TEXT_APPLICATION_MIMES
            )
            record.is_text = is_text_content(sample) and not non_text_mime
        except Exception as error:  # sniffing must never abort the scan
            record.warnings.append(f"could not sniff file type: {error}")
            logger.debug(f"Presort sniff failed for {file_path}: {error}", exc_info=True)

        kept.append(record)

    return kept, junk
