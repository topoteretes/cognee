from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlparse

from cognee.infrastructure.files.storage.s3_config import get_s3_config
from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.exceptions import S3FileSystemNotFoundError
from cognee.tasks.ingestion.path_shape import is_path_only_string
from cognee.tasks.ingestion.save_data_item_to_storage import (
    local_file_paths_accepted,
    require_server_path_access,
)


def _resolve_existing_local_path(item: str) -> Path | None:
    if not local_file_paths_accepted():
        # Gate closed: the disk is never asked, so no reply reveals whether a
        # path exists. A string that is only a path is refused by its shape, as
        # the entry screen refuses it, so an unscreened one fails loudly.
        if is_path_only_string(item):
            require_server_path_access()
        return None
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


def local_directory_specs(data) -> list[str]:
    """The items of ``data`` (plain or in a DataItem) that name a local directory.

    Looked up as detection does: with the server-path gate closed the disk is
    never asked. Git remotes are skipped before any lookup.
    """
    from cognee.tasks.code_graph.code_repo import split_repository_spec
    from cognee.tasks.code_graph.resolve_repo import is_remote_repo

    found = []
    for item in data if isinstance(data, list) else [data]:
        spec, _attributes = split_repository_spec(item)
        if isinstance(spec, (str, Path)) and not is_remote_repo(str(spec)):
            path = _resolve_existing_local_path(str(spec))
            if path is not None and path.is_dir():
                found.append(str(spec))
    return found


async def _resolve_detected_repository(
    spec: str,
    attributes: dict,
    *,
    include_subdirectories: bool,
    user,
    dataset_id,
    credentials,
    include_documents: bool,
    branch,
) -> list | None:
    """The items of the repository ``spec`` names, or None when it names none.

    A GitHub/GitLab repository URL is a code project, not a web page: it is cloned
    and resolved like a local project directory, one code_repo manifest plus the
    repository's documents. A local directory with a project marker is resolved in
    place (only when subdirectories are read). ``attributes`` (label,
    external_metadata, node_set the caller gave the spec) go on every item.
    Deferred imports: code_repo reaches back into this package (dlt_utils).
    """
    from cognee.tasks.code_graph.code_repo import (
        detect_code_project,
        repository_document_items,
        resolve_code_repository,
        resolve_code_repository_url,
    )
    from cognee.tasks.code_graph.resolve_repo import code_repo_clone_url

    if code_repo_clone_url(spec) is not None:
        manifest_item, document_paths, _skipped = await resolve_code_repository_url(
            spec,
            user=user,
            dataset_id=dataset_id,
            credentials=credentials,
            include_documents=include_documents,
            branch=branch,
            attributes=attributes,
        )
        return [manifest_item, *repository_document_items(document_paths, attributes)]

    if not include_subdirectories or urlparse(spec).scheme == "s3":
        return None
    # Gated: with the gate closed nothing is looked up, so no directory is listed
    # and no code project walked.
    local_path = _resolve_existing_local_path(spec)
    if local_path is None or not local_path.is_dir() or not detect_code_project(local_path):
        return None
    manifest_item, document_paths, _skipped = await resolve_code_repository(
        local_path,
        user=user,
        dataset_id=dataset_id,
        include_documents=include_documents,
        attributes=attributes,
    )
    return [manifest_item, *repository_document_items(document_paths, attributes)]


async def resolve_data_directories(
    data: BinaryIO | list[BinaryIO] | str | list[str],
    include_subdirectories: bool = True,
    user=None,
    dataset_id=None,
    credentials: str | None = None,
    include_documents: bool = True,
    treat_as_repository: bool = False,
    branch: str | None = None,
):
    """
    Resolves directories by replacing them with their contained files.

    A GitHub/GitLab repository URL (``code_repo_clone_url``) is shallow-cloned
    (``branch``, when given, instead of the remote's default) and then resolved
    exactly like a local code project directory, below.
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
        credentials: Token for cloning private repository URLs (optional).
        include_documents: Also emit a repository's document files (default True).
        treat_as_repository: Resolve every item as a declared repository spec
            (``resolve_declared_repositories``) instead of detecting repositories.
        branch: Branch to clone for each repository URL in ``data`` (optional).

    Returns:
        A list of resolved files, DataItems, and binary streams.
    """
    if treat_as_repository:
        # The caller has declared what these are: nothing is detected, every item
        # is cloned or used in place. Deferred import: code_repo reaches back into
        # this package (dlt_utils).
        from cognee.tasks.code_graph.code_repo import resolve_declared_repositories

        return await resolve_declared_repositories(
            data,
            credentials=credentials,
            include_documents=include_documents,
            branch=branch,
            user=user,
            dataset_id=dataset_id,
        )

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

    from cognee.tasks.code_graph.code_repo import refuse_repository_identity, split_repository_spec

    for item in data:
        # A repository spec may come wrapped in a DataItem that carries the caller's
        # label, external_metadata or node_set; it is still a repository.
        spec, attributes = split_repository_spec(item)
        if isinstance(spec, str):
            repository = await _resolve_detected_repository(
                spec,
                attributes,
                include_subdirectories=include_subdirectories,
                user=user,
                dataset_id=dataset_id,
                credentials=credentials,
                include_documents=include_documents,
                branch=branch,
            )
            if repository is not None:
                refuse_repository_identity(item)
                resolved_data.extend(repository)
                continue

        if isinstance(item, str):  # Check if the item is a path
            # S3
            if urlparse(item).scheme == "s3":
                # Listed with cognee's own AWS credentials: the same gate as a
                # local path, before anything is listed.
                require_server_path_access()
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
                    resolved_data.extend(s3_files)
                else:
                    raise S3FileSystemNotFoundError()
                continue

            # Gated: with the gate closed nothing is looked up, so no directory is
            # listed and no code project walked. A string that is not an existing
            # path is text, not a path.
            local_path = _resolve_existing_local_path(item)

            if local_path and local_path.is_dir():  # If it's a directory
                if include_subdirectories:
                    # A code project was resolved above, as one repo item + its
                    # documents. Recursively add all files in the directory and subdirectories
                    for file_path in local_path.rglob("*"):
                        if file_path.is_file():
                            resolved_data.append(str(file_path))
                else:
                    # Add all files (not subdirectories) in the directory
                    resolved_data.extend(
                        str(file_path) for file_path in local_path.iterdir() if file_path.is_file()
                    )
            elif local_path and local_path.is_file():
                resolved_data.append(str(local_path))
            else:  # If it's a file or text add it directly
                resolved_data.append(item)
        else:  # If it's not a string add it directly
            resolved_data.append(item)
    return resolved_data
