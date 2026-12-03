"""Strict-ingest checks that run before anything is written (FR-0019).

With ``COGNEE_STRICT_INGEST_PATHS=true`` a request is validated here, before
``remember()``/``add()`` resolve (and so create) the dataset, so a refused
request leaves no empty dataset behind. Everything in this module is pure: it
stats paths and matches names, never reads upload bytes and never writes.

The checks mirror what the pipeline would do later -- ``resolve_data_directories``
for strings, ``save_data_item_to_storage`` for uploads -- and reuse their rule
helpers, so a request cannot pass here and then be refused for a different reason.
Outside strict mode every function returns without doing anything.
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
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.ignore import check_upload_filename_deny_rules
from cognee.tasks.ingestion.resolve_data_directories import (
    _resolve_existing_local_path,
    refuse_denied_named_file,
)

_NOT_LOCAL_SCHEMES = {"s3", "http", "https"}


def enforce_upload_filename_policy(filename: Any) -> None:
    """Strict mode: refuse (400) an upload whose filename a built-in/global rule denies."""
    if not is_strict_ingest_paths_enabled() or not isinstance(filename, str) or not filename:
        return
    denied, reason, detail = check_upload_filename_deny_rules(filename)
    if denied:
        raise IngestionError(
            message=f"Uploaded file is denied by ingest rules ({reason}: {detail}).",
            status_code=400,
        )


def _preflight_string(item: str) -> None:
    if "\n" in item or "\r" in item:
        return  # multi-line text is never a path
    if urlparse(item).scheme in _NOT_LOCAL_SCHEMES:
        return  # web pages, git URLs and S3 keys are not local paths
    local_path = _resolve_existing_local_path(item)  # 400 outside roots / managed roots
    if local_path is not None and local_path.is_dir():
        return  # directory walks filter their own files
    if local_path is not None and local_path.is_file():
        refuse_denied_named_file(local_path)
        return
    if is_path_shaped_ingest_input(item):
        raise IngestionError(
            message=(
                "Path-shaped input is outside allowed ingest roots, missing, "
                "or not an allowed ingest target."
            ),
            status_code=400,
        )


def preflight_strict_ingest(data: Any) -> None:
    """Refuse the whole request (400) if any item would be refused by strict ingest.

    Items are inspected like the saver would: uploads by filename, strings as
    local paths. Other objects (streams without a filename, DLT sources, ...) are
    left to the pipeline.
    """
    if not is_strict_ingest_paths_enabled():
        return
    for item in data if isinstance(data, list) else [data]:
        if isinstance(item, DataItem):
            if item.literal_text:
                continue  # stored verbatim as text, never read as a path (DataItem.literal_text)
            preflight_strict_ingest(item.data)
        elif hasattr(item, "file"):
            enforce_upload_filename_policy(getattr(item, "filename", None))
        elif isinstance(item, str):
            _preflight_string(item)


def preflight_strict_code_repos(repo_specs: Any) -> None:
    """Refuse (400) a ``content_type='code'`` request with a disallowed local repository.

    Remote git URLs are not local paths and pass. A relative local spec is
    anchored to the working directory first, so it meets the same root policy.
    """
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
