"""Pre-dataset ingest checks that run before anything is written (FR-0019, FR-0033).

With ``COGNEE_STRICT_INGEST_PATHS=true`` a request is validated here, before
``remember()``/``add()`` resolve (and so create) the dataset, so a refused
request leaves no empty dataset behind. Everything in this module is pure: it
stats paths and matches names, never reads upload bytes and never writes —
except the FR-0033 reconcile gate, which may create an approved
``.cogneeignore`` at a folder target.

The checks mirror what the pipeline would do later -- ``resolve_data_directories``
for strings, ``save_data_item_to_storage`` for uploads -- and reuse their rule
helpers, so a request cannot pass here and then be refused for a different reason.
Since FR-0033, the built-in deny rules (named files, upload filenames) and the
folder ``.cogneeignore`` gate apply in every mode; strict mode adds the global
deny layer and the allowed-roots path policy.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

from cognee.infrastructure.files.utils.local_path_safety import (
    is_path_shaped_ingest_input,
    is_strict_ingest_paths_enabled,
    resolve_caller_ingest_path,
)
from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError, IngestionError
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.ignore import (
    check_upload_filename_deny_rules,
    reconcile_cogneeignore,
    scoped_reconcile_options,
)
from cognee.tasks.ingestion.resolve_data_directories import (
    DOCUMENTS_ONLY_ENV,
    _resolve_existing_local_path,
    is_document_extension,
    is_documents_only_enabled,
    refuse_denied_named_file,
)

_NOT_LOCAL_SCHEMES = {"s3", "http", "https"}


def enforce_upload_filename_policy(filename: Any) -> None:
    """Refuse (400) an upload whose filename a built-in (always) / global (strict) rule denies."""
    if not isinstance(filename, str) or not filename:
        return
    denied, reason, detail = check_upload_filename_deny_rules(
        filename, include_global=is_strict_ingest_paths_enabled()
    )
    if denied:
        raise CogneeIgnoreRequiredError(
            f"Uploaded file is denied by ingest rules ({reason}: {detail}).",
            code="cogneeignore_denied",
            root=filename,
            remediation="Remove the file from the upload, or rename it so it no "
            "longer matches a built-in deny pattern.",
        )


def enforce_documents_only_filename(filename: Any) -> None:
    """Refuse a named upload or DataItem replacement outside the document ceiling."""
    if not is_documents_only_enabled() or not isinstance(filename, str) or not filename:
        return
    if not is_document_extension(filename):
        raise IngestionError(
            message=f"Non-document input is refused by {DOCUMENTS_ONLY_ENV}=true.",
            status_code=400,
        )


def _preflight_string(item: str, strict: bool) -> None:
    if "\n" in item or "\r" in item:
        return  # multi-line text is never a path
    parsed = urlparse(item)
    if parsed.scheme in _NOT_LOCAL_SCHEMES:
        # An S3 key names a file. A web address does not: it is fetched and stored
        # as an HTML page, and pages are often named like files ("/wiki/Node.js").
        if parsed.scheme == "s3":
            enforce_documents_only_filename(parsed.path)
        return  # web pages, git URLs and S3 keys are not local paths
    # Only a path carries an extension. Plain one-line text ("Version 1.2 shipped",
    # "Dr. Smith approved") is stored as text, so the documents-only ceiling must
    # not read its last dot as a suffix.
    path_shaped = is_path_shaped_ingest_input(item)
    local_path = _resolve_existing_local_path(item)  # 400 outside roots / managed roots
    if local_path is not None and local_path.is_dir():
        # FR-0033 gate runs here too, so a refusal leaves no dataset behind.
        choice, custom_text = scoped_reconcile_options()
        reconcile_cogneeignore(
            local_path, choice=choice, custom_text=custom_text, surface="preflight"
        )
        return  # directory walks filter their own files
    if local_path is not None and local_path.is_file():
        enforce_documents_only_filename(local_path.name)
        refuse_denied_named_file(local_path)
        return
    if path_shaped:
        # A missing path still names a file type; refuse it before the strict check.
        enforce_documents_only_filename(item)
    if strict and path_shaped:
        raise IngestionError(
            message=(
                "Path-shaped input is outside allowed ingest roots, missing, "
                "or not an allowed ingest target."
            ),
            status_code=400,
        )


def preflight_strict_ingest(data: Any) -> None:
    """Refuse the whole request (400) if any item would be refused by ingest rules.

    Items are inspected like the saver would: uploads by filename, strings as
    local paths. Other objects (streams without a filename, DLT sources, ...) are
    left to the pipeline. Built-in denies and the FR-0033 folder gate apply in
    every mode; strict mode adds global denies and allowed-roots checks.
    """
    strict = is_strict_ingest_paths_enabled()
    for item in data if isinstance(data, list) else [data]:
        if isinstance(item, DataItem):
            if item.literal_text:
                continue  # stored verbatim as text, never read as a path (DataItem.literal_text)
            # No-op unless the pin is on and the item names a file.
            enforce_documents_only_filename(
                getattr(item, "filename", None) or getattr(item, "name", None)
            )
            preflight_strict_ingest(item.data)
        elif hasattr(item, "file"):
            enforce_documents_only_filename(getattr(item, "filename", None))
            enforce_upload_filename_policy(getattr(item, "filename", None))
        elif isinstance(item, str):
            _preflight_string(item, strict)


def preflight_strict_code_repos(repo_specs: Any) -> None:
    """Refuse (400) a ``content_type='code'`` request with a disallowed local repository.

    Remote git URLs are not local paths and pass. A relative local spec is
    anchored to the working directory first, so it meets the same root policy.
    """
    if is_documents_only_enabled():
        raise IngestionError(
            message="Codegraph repository ingestion is refused by COGNEE_DOCUMENTS_ONLY=true.",
            status_code=400,
        )
    if not is_strict_ingest_paths_enabled():
        return
    # Deferred: code_graph reaches back into this package.
    from cognee.tasks.code_graph.resolve_repo import is_remote_repo

    for spec in repo_specs if isinstance(repo_specs, list) else [repo_specs]:
        if not isinstance(spec, (str, os.PathLike)):
            continue  # remember() reports the wrong type itself
        text = os.fspath(spec)
        if is_remote_repo(text):
            continue
        try:
            resolved = resolve_caller_ingest_path(
                os.path.abspath(os.path.expanduser(text)), must_exist=True
            )
        except (FileNotFoundError, ValueError) as error:
            raise IngestionError(
                message="Repository path is missing or outside allowed ingest roots.",
                status_code=400,
            ) from error
        if resolved is None or not resolved.is_dir():
            raise IngestionError(
                message="Repository path is not an allowed directory.", status_code=400
            )
