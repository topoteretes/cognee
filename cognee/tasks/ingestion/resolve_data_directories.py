from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import urlparse

from cognee.infrastructure.files.storage.s3_config import get_s3_config
from cognee.infrastructure.files.utils.local_path_safety import (
    is_path_shaped_ingest_input,
    is_strict_ingest_paths_enabled,
    resolve_caller_ingest_path,
    resolve_local_path,
)
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.exceptions import S3FileSystemNotFoundError
from cognee.tasks.ingestion.ignore import (
    IGNORE_FILE_NAME,
    CogneeIgnore,
    check_named_file_deny_rules,
    scoped_ignore_options,
)

logger = get_logger(__name__)


def _has_registered_loader(path: Path) -> bool:
    # Deferred: the loader registry reaches back into the ingestion package.
    from cognee.infrastructure.loaders.get_loader_engine import get_loader_engine

    try:
        return get_loader_engine().get_loader(str(path), None) is not None
    except OSError:
        # Unreadable here; leave the verdict to ingestion, which reports it per file.
        return True


def list_local_directory_files(
    directory: Path,
    include_subdirectories: bool = True,
    exclude: list[str] | None = None,
    use_default_ignores: bool = True,
    ingesting: bool = True,
) -> list[str]:
    """Files under ``directory`` that survive the ignore rules, as path strings.

    ``ingesting=False`` is a side listing: no loader probe and no summary line.
    """
    ignore = CogneeIgnore(
        directory,
        exclude=exclude,
        use_default_ignores=use_default_ignores,
        has_loader=_has_registered_loader if ingesting else None,
    )
    candidates = directory.rglob("*") if include_subdirectories else directory.iterdir()
    files = [str(path) for path in candidates if path.is_file() and not ignore.should_skip(path)[0]]
    if ingesting and (summary := ignore.summary()) is not None:
        logger.info(summary)
    return files


def _filter_s3_files(
    fs,
    directory_url: str,
    files: list[str],
    exclude: list[str] | None,
    use_default_ignores: bool,
) -> list[str]:
    """Apply the ignore rules to S3 files found under ``directory_url``.

    Files whose loader support cannot be probed without downloading them are not
    auto-skipped. A file named directly (not found under the directory) is kept.
    """
    root_key = directory_url.removeprefix("s3://").rstrip("/")
    root = PurePosixPath(root_key)

    try:
        directory_text = fs.cat_file(f"{root_key}/{IGNORE_FILE_NAME}").decode(
            "utf-8", errors="replace"
        )
    except (FileNotFoundError, PermissionError):
        directory_text = ""

    ignore = CogneeIgnore(
        root,
        exclude=exclude,
        use_default_ignores=use_default_ignores,
        directory_ignore_text=directory_text,
    )
    kept = []
    for file_url in files:
        key = PurePosixPath(file_url.removeprefix("s3://"))
        if key != root and root in key.parents and ignore.should_skip(key)[0]:
            continue
        kept.append(file_url)
    if (summary := ignore.summary()) is not None:
        logger.info(summary)
    return kept


def refuse_denied_named_file(local_path: Path) -> None:
    """Strict mode: refuse (400) a directly named file the built-in/global rules deny.

    Shared by the resolver and the pre-dataset preflight so both apply one rule.
    """
    if not is_strict_ingest_paths_enabled():
        return
    denied, reason, detail = check_named_file_deny_rules(local_path)
    if denied:
        raise IngestionError(
            message=f"Directly named file is denied by ingest rules ({reason}: {detail}).",
            status_code=400,
        )


def _resolve_existing_local_path(item: str) -> Path | None:
    strict_ingest = is_strict_ingest_paths_enabled()
    if strict_ingest and is_path_shaped_ingest_input(item):
        try:
            return resolve_caller_ingest_path(item, must_exist=True)
        except FileNotFoundError:
            return None
        except ValueError as error:
            raise IngestionError(
                message="Local path is outside allowed ingest roots or targets a managed cognee root.",
                status_code=400,
            ) from error

    try:
        return resolve_local_path(item, must_exist=True)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    except ValueError:
        # A path-looking string outside the allowed roots is never expanded or read
        # here; it is passed through unchanged and handled downstream by
        # save_data_item_to_storage (which ingests it as plain text).
        return None


async def resolve_data_directories(
    data: BinaryIO | list[BinaryIO] | str | list[str],
    include_subdirectories: bool = True,
    user=None,
    dataset_id=None,
    exclude: list[str] | None = None,
    use_default_ignores: bool | None = None,
):
    """
    Resolves directories by replacing them with their contained files.

    Files found by walking a directory are filtered (see ``ignore.py``): built-in
    defaults, ``~/.cognee/.cogneeignore``, the directory's ``.cogneeignore``, the
    inline ``exclude`` patterns, and finally files no loader can handle. Files
    named directly are never filtered. When ``exclude``/``use_default_ignores``
    are not given they come from the enclosing ``ingest_ignore_scope`` (set by add()).

    A GitHub/GitLab repository URL (``code_repo_clone_url``) is shallow-cloned
    and then resolved exactly like a local code project directory, below.
    Other http(s) URLs pass through untouched and are fetched as web pages by
    ``save_data_item_to_storage``.

    A local directory that IS a code project (see
    ``cognee.tasks.code_graph.code_repo.PROJECT_MARKERS``) is not flattened:
    it resolves to ONE repo-level manifest DataItem (cognify runs a single
    enola pass over the whole project) plus its document-like files as
    individual items; VCS internals, caches, dotfiles, and binaries are
    skipped. ``user``/``dataset_id`` pin the repo item's stable identity so
    re-adds update one record — pass them when available (S3 paths and plain
    directories are unaffected).

    Args:
        data: A single file, directory, or binary stream, or a list of such items.
        include_subdirectories: Whether to include files in subdirectories recursively.
        user: Owner used to pin repo-manifest data ids (optional).
        dataset_id: Dataset used to pin repo-manifest data ids (optional).
        exclude: Gitignore-style patterns to skip in directory walks, highest precedence.
        use_default_ignores: False disables the built-in default patterns.

    Returns:
        A list of resolved files, DataItems, and binary streams.
    """
    scoped_exclude, scoped_use_default_ignores = scoped_ignore_options()
    if exclude is None:
        exclude = scoped_exclude
    if use_default_ignores is None:
        use_default_ignores = scoped_use_default_ignores

    # Ensure `data` is a list
    if not isinstance(data, list):
        data = [data]

    resolved_data = []
    s3_config = get_s3_config()

    fs = None
    if s3_config.aws_access_key_id is not None and s3_config.aws_secret_access_key is not None:
        import s3fs

        fs = s3fs.S3FileSystem(
            key=s3_config.aws_access_key_id,
            secret=s3_config.aws_secret_access_key,
            token=s3_config.aws_session_token,
            anon=False,
        )

    for item in data:
        if isinstance(item, str):  # Check if the item is a path
            # S3
            if urlparse(item).scheme == "s3":
                if fs is not None:
                    if include_subdirectories:
                        base_path = item if item.endswith("/") else item + "/"
                        s3_keys = fs.glob(base_path + "**")
                        # If path is not directory attempt to add item directly
                        if not s3_keys:
                            s3_keys = fs.ls(item)
                    else:
                        s3_keys = fs.ls(item)
                    # Filter out keys that represent directories using fs.isdir
                    s3_files = []
                    for key in s3_keys:
                        if not fs.isdir(key):
                            if not key.startswith("s3://"):
                                s3_files.append("s3://" + key)
                            else:
                                s3_files.append(key)
                    resolved_data.extend(
                        _filter_s3_files(fs, item, s3_files, exclude, use_default_ignores)
                    )
                else:
                    raise S3FileSystemNotFoundError()
                continue

            # A GitHub/GitLab repository URL is a code project, not a web page:
            # clone it and resolve it like the local project directory below --
            # one code_repo manifest plus the repo's documents. Deferred import:
            # code_repo reaches back into this package (dlt_utils).
            from cognee.tasks.code_graph.resolve_repo import code_repo_clone_url

            if code_repo_clone_url(item) is not None:
                from cognee.tasks.code_graph.code_repo import resolve_code_repository_url

                manifest_item, document_paths, _skipped = await resolve_code_repository_url(
                    item, user=user, dataset_id=dataset_id
                )
                resolved_data.append(manifest_item)
                resolved_data.extend(str(path) for path in document_paths)
                continue

            local_path = _resolve_existing_local_path(item)

            if local_path and local_path.is_dir():  # If it's a directory
                if include_subdirectories:
                    # A code project resolves to one repo item + its documents
                    # instead of a flat file list. Deferred import: code_repo
                    # reaches back into this package (dlt_utils).
                    from cognee.tasks.code_graph.code_repo import (
                        detect_code_project,
                        resolve_code_repository,
                    )

                    if detect_code_project(local_path):
                        manifest_item, document_paths, _skipped = await resolve_code_repository(
                            local_path, user=user, dataset_id=dataset_id
                        )
                        resolved_data.append(manifest_item)
                        resolved_data.extend(str(path) for path in document_paths)
                        continue

                    # Recursively add all files in the directory and subdirectories
                    resolved_data.extend(
                        list_local_directory_files(local_path, True, exclude, use_default_ignores)
                    )
                else:
                    # Add all files (not subdirectories) in the directory
                    resolved_data.extend(
                        list_local_directory_files(local_path, False, exclude, use_default_ignores)
                    )
            elif local_path and local_path.is_file():
                refuse_denied_named_file(local_path)
                resolved_data.append(str(local_path))
            else:  # If it's a file or text add it directly
                if is_strict_ingest_paths_enabled() and is_path_shaped_ingest_input(item):
                    raise IngestionError(
                        message=(
                            "Path-shaped input is outside allowed ingest roots, "
                            "missing, or not an allowed ingest target."
                        ),
                        status_code=400,
                    )
                resolved_data.append(item)
        else:  # If it's not a string add it directly
            resolved_data.append(item)
    return resolved_data
