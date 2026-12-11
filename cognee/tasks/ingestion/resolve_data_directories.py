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


async def _materialize_s3_code_project(
    fs,
    repo_root: str,
    keys: list[str],
    include_subdirectories: bool,
    user=None,
    dataset_id=None,
    branch: str | None = None,
) -> list:
    """Download an S3 code project under the repos root (where git clones
    land, tree structure intact) and resolve it like a local code project
    directory. ``repo_root`` is the project's own prefix -- the prefix root,
    or a top-level subdirectory of it; only the keys
    ``repo_files_worth_downloading`` keeps are fetched.

    The working copy is per dataset, ``<repos>/s3/<dataset_id>/<bucket>/<prefix>``,
    so concurrent adds of the same prefix to different datasets cannot delete
    each other's files, and a re-add refreshes its dataset's copy in place.
    Adds of the same prefix to the SAME dataset must be serialized: each add
    wipes and re-downloads that copy, racing a concurrent add or a cognify
    still reading it (the git-clone path has the same caveat for a re-clone
    during cognify).
    """
    import shutil

    from cognee.base_config import get_base_config
    from cognee.tasks.code_graph.code_repo import repo_files_worth_downloading

    bucket, _, key_prefix = repo_root[len("s3://"):].partition("/")
    if bucket in ("", ".", ".."):
        raise ValueError(f"Invalid S3 bucket in {repo_root!r}: refusing to materialize under it.")
    dataset_segment = "_shared" if dataset_id is None else str(dataset_id)
    dataset_parts = [
        part for part in dataset_segment.split("/") if part not in ("", ".", "..")
    ] or ["_shared"]
    prefix_parts = [part for part in key_prefix.split("/") if part not in ("", ".", "..")]
    repo_dir = (
        Path(get_base_config().repos_root_directory)
        .joinpath("s3", *dataset_parts, bucket, *prefix_parts)
    )
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    relative_paths = []
    keys_by_relative_path = {}
    for key in keys:
        if not key.startswith(repo_root + "/"):
            continue
        rel_parts = [
            part for part in key[len(repo_root):].split("/") if part not in ("", ".", "..")
        ]
        if not rel_parts:
            continue
        relative_path = Path(*rel_parts)
        relative_paths.append(relative_path)
        keys_by_relative_path[relative_path] = key
    remote_paths = []
    local_paths = []
    for relative_path in repo_files_worth_downloading(relative_paths):
        remote_paths.append(keys_by_relative_path[relative_path])
        local_paths.append(str(repo_dir.joinpath(relative_path)))
    for local_path in local_paths:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    if remote_paths:
        fs.get(remote_paths, local_paths)
    return await resolve_data_directories(
        [str(repo_dir)],
        include_subdirectories,
        user=user,
        dataset_id=dataset_id,
        branch=branch,
    )


async def resolve_data_directories(
    data: BinaryIO | list[BinaryIO] | str | list[str],
    include_subdirectories: bool = True,
    user=None,
    dataset_id=None,
    branch: str | None = None,
):
    """
    Resolves directories by replacing them with their contained files.

    A GitHub/GitLab repository URL (``code_repo_clone_url``) is shallow-cloned
    (``branch``, when given, instead of the remote's default) and then resolved
    exactly like a local code project directory, below.
    Other http(s) URLs pass through untouched and are fetched as web pages by
    ``save_data_item_to_storage``.

    An ``s3://`` prefix that holds a code project is one too: the prefix root
    is checked for a project marker (see ``PROJECT_MARKERS``); without one,
    top-level subdirectories are checked one level down. Each project found
    is downloaded under the repos root (where git clones land) -- one working
    copy per dataset -- and resolved exactly like the local code project
    directory below; concurrent adds of the same prefix to the same dataset
    must be serialized, since each add wipes and re-downloads that copy.
    Other ``s3://`` paths keep the per-object behavior.

    A local directory that IS a code project (see
    ``cognee.tasks.code_graph.code_repo.PROJECT_MARKERS``) is not flattened:
    it resolves to ONE repo-level manifest DataItem (cognify runs a single
    enola pass over the whole project) plus its document-like files as
    individual items; VCS internals, caches, dotfiles, and binaries are
    skipped. ``user``/``dataset_id`` pin the repo item's stable identity so
    re-adds update one record — pass them when available (S3 code-project
    prefixes are pinned like local projects; plain directories, single S3
    objects, and non-project prefixes are unaffected).

    Args:
        data: A single file, directory, or binary stream, or a list of such items.
        include_subdirectories: Whether to include files in subdirectories recursively.
        user: Owner used to pin repo-manifest data ids (optional).
        dataset_id: Dataset used to pin repo-manifest data ids (optional).
        branch: Branch to clone for each repository URL in ``data`` (optional).

    Returns:
        A list of resolved files, DataItems, and binary streams.
    """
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
                    # An s3:// prefix that holds a code
                    # project is materialized under the repos root (where git
                    # clones land) and resolved like the local directory
                    # below: one code_repo manifest per project plus its
                    # documents, a single enola pass per project with
                    # cross-file edges. The prefix root is checked for a
                    # project marker first; without one, top-level
                    # subdirectories are checked one level down (a GitHub zip
                    # extract, or a prefix holding several repositories side
                    # by side). Prefixes with no project at either depth and
                    # single objects keep the flat per-item s3:// behavior.
                    prefix_root = item.rstrip("/")
                    from cognee.tasks.code_graph.code_repo import PROJECT_MARKERS

                    keyset = set(s3_files)
                    repo_roots = []
                    if include_subdirectories:
                        # A marker at the prefix root makes the whole prefix
                        # ONE project; its subdirectories are just directories
                        # inside it, and are not checked again.
                        root_markers = {f"{prefix_root}/{marker}" for marker in PROJECT_MARKERS}
                        if keyset & root_markers:
                            repo_roots.append(prefix_root)
                        else:
                            # Depth 1 only: a top-level subdirectory with a
                            # marker at its own root is a project itself.
                            subdir_roots = set()
                            for key in s3_files:
                                if not key.startswith(prefix_root + "/"):
                                    continue
                                top, is_dir, rest = key[len(prefix_root) + 1:].partition("/")
                                if is_dir and top and rest in PROJECT_MARKERS:
                                    subdir_roots.add(prefix_root + "/" + top)
                            repo_roots.extend(sorted(subdir_roots))

                    if repo_roots:
                        repo_keys = set()
                        for repo_root in repo_roots:
                            resolved_data.extend(
                                await _materialize_s3_code_project(
                                    fs,
                                    repo_root,
                                    s3_files,
                                    include_subdirectories,
                                    user=user,
                                    dataset_id=dataset_id,
                                    branch=branch,
                                )
                            )
                            repo_keys.update(
                                key for key in s3_files if key.startswith(repo_root + "/")
                            )
                        # Keys outside the detected project(s) keep the flat
                        # per-item s3:// behavior.
                        resolved_data.extend(key for key in s3_files if key not in repo_keys)
                    else:
                        resolved_data.extend(s3_files)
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
                    item, user=user, dataset_id=dataset_id, branch=branch
                )
                resolved_data.append(manifest_item)
                resolved_data.extend(
                    DataItem(data=str(path), cognee_path=True) for path in document_paths
                )
                continue

            # Gated: with the gate closed nothing is looked up, so no directory is
            # listed and no code project walked. A string that is not an existing
            # path is text, not a path.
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
                        resolved_data.extend(
                            DataItem(data=str(path), cognee_path=True) for path in document_paths
                        )
                        continue

                    # Recursively add all files in the directory and subdirectories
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
