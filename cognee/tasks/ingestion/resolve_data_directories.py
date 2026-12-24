import os
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import urlparse

from cognee.infrastructure.files.storage.s3_config import get_s3_config
from cognee.infrastructure.files.utils.get_data_file_path import get_data_file_path
from cognee.infrastructure.files.utils.local_path_safety import (
    is_path_shaped_ingest_input,
    is_strict_ingest_paths_enabled,
    resolve_caller_ingest_path,
    resolve_ingest_path,
)
from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError, IngestionError
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.exceptions import S3FileSystemNotFoundError
from cognee.tasks.ingestion.ignore import (
    DEFAULT_COGNEEIGNORE_TEXT,
    IGNORE_FILE_NAME,
    CogneeIgnore,
    check_named_file_deny_rules,
    reconcile_cogneeignore,
    scoped_documents_only,
    scoped_ignore_options,
    scoped_reconcile_options,
    validate_ignore_text,
)
from cognee.tasks.ingestion.path_shape import is_path_only_string
from cognee.tasks.ingestion.save_data_item_to_storage import (
    local_file_paths_accepted,
    require_server_path_access,
)

logger = get_logger(__name__)

REPOSITORY_PROSE_EXTENSIONS = frozenset({"md", "mdx", "html"})
DOCUMENT_EXTENSIONS = frozenset(
    {
        "csv",
        "doc",
        "docx",
        "epub",
        "html",
        "htm",
        "md",
        "mdx",
        "odt",
        "odp",
        "ods",
        "pdf",
        "ppt",
        "pptx",
        "rtf",
        "rst",
        "tex",
        "txt",
        "xls",
        "xlsx",
    }
)
DOCUMENTS_ONLY_ENV = "COGNEE_DOCUMENTS_ONLY"
_TRUE_VALUES = {"1", "true", "yes", "on"}
# Addresses that are fetched, never looked up on this server's disk.
NOT_LOCAL_SCHEMES = frozenset({"s3", "http", "https"})


def is_documents_only_enabled() -> bool:
    """Return True when this deployment pins ingestion to document extensions."""
    return os.getenv(DOCUMENTS_ONLY_ENV, "").strip().lower() in _TRUE_VALUES


def is_document_extension(filename: str) -> bool:
    """Return True for extensionless names and the deployment document ceiling.

    For a direct upload or a named file: an extensionless name there is a text
    payload label, not a file type. Folder walks use ``is_listed_document``.
    """
    suffix = Path(filename).suffix.lstrip(".").lower()
    return not suffix or suffix in DOCUMENT_EXTENSIONS


def enforce_documents_only_filename(filename: object) -> None:
    """Refuse (400) a named file outside the document ceiling when the pin is on."""
    if not is_documents_only_enabled() or not isinstance(filename, str) or not filename:
        return
    if not is_document_extension(filename):
        raise IngestionError(
            message=f"Non-document input is refused by {DOCUMENTS_ONLY_ENV}=true.",
            status_code=400,
        )


def enforce_documents_only_s3_url(url: str) -> None:
    """Refuse (400) an S3 object outside the document ceiling when the pin is on.

    ``?`` and ``#`` are ordinary characters in an S3 key, but the reader drops what
    follows them, so both the key as written and the key that is opened are judged.
    """
    enforce_documents_only_filename(url)
    enforce_documents_only_filename(get_data_file_path(url))


def is_listed_document(filename: str) -> bool:
    """Return True when a file found by a folder walk is inside the document ceiling.

    A walk needs a real document extension: extensionless files (``Makefile``,
    ``Dockerfile``, ``LICENSE``) and dotfiles are skipped under the pin.
    """
    return Path(filename).suffix.lstrip(".").lower() in DOCUMENT_EXTENSIONS


def is_linked_git_worktree(directory: Path) -> bool:
    """Detect a Git linked-worktree checkout from its .git file.

    Linked worktrees use a .git file (for example ``gitdir:
    /repo/.git/worktrees/topic``), unlike a normal checkout whose .git entry
    is a directory. Folder names and prefixes are intentionally irrelevant.
    """
    git_marker = directory / ".git"
    try:
        if not git_marker.is_file():
            return False
    except OSError:
        return False
    try:
        first_line = git_marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return False
    if not first_line.startswith("gitdir:"):
        return False
    git_dir_text = first_line.partition(":")[2].strip()
    git_dir = Path(git_dir_text)
    if not git_dir.is_absolute():
        git_dir = (directory / git_dir).resolve()
    return git_dir.parent.name == "worktrees" and git_dir.parent.parent.name == ".git"


class FailClosedListingError(RuntimeError):
    """A fail-closed listing hit a traversal or stat error; nothing it did not list is safe
    to treat as absent (a destructive sync must not forget what it merely failed to see)."""


def _raise_walk_error(error: OSError) -> None:
    raise FailClosedListingError(f"Could not list directory during walk: {error}") from error


def iter_repository_files(
    directory: Path,
    include_subdirectories: bool = True,
    ignore: CogneeIgnore | None = None,
    fail_closed: bool = False,
):
    """Walk a repository while pruning linked Git worktrees and ignored directories.

    With ``ignore``, a directory its rules skip (``node_modules/``, ``.git/``, a package cache)
    is never entered, so the walk does not list or stat what it would throw away.

    With ``fail_closed``, any walk or stat error raises
    :class:`FailClosedListingError` instead of silently dropping the subtree
    (``os.walk`` without ``onerror`` swallows unreadable directories), and a
    symlink anywhere in the walk raises rather than being followed — unless
    the ignore rules explicitly prune/skip that path, in which case the
    operator's exclusion wins and the symlink is never entered or yielded.
    """
    if not include_subdirectories:
        if not fail_closed:
            yield from (path for path in directory.iterdir() if path.is_file())
            return
        for path in directory.iterdir():
            if path.is_symlink():
                if ignore is not None and ignore.should_skip(path)[0]:
                    continue
                raise FailClosedListingError(f"Symlink in listed directory: {path}")
            path.stat()
            if path.is_file():
                yield path
        return

    walk = os.walk(directory, onerror=_raise_walk_error if fail_closed else None)
    for root, dirnames, filenames in walk:
        root_path = Path(root)
        pruned: list[str] = []
        for dirname in list(dirnames):
            child = root_path / dirname
            if ignore is not None and ignore.should_prune(child):
                pruned.append(dirname)
                continue
            if fail_closed and child.is_symlink():
                raise FailClosedListingError(f"Symlink in listed directory: {child}")
            if is_linked_git_worktree(child):
                pruned.append(dirname)
        for dirname in pruned:
            dirnames.remove(dirname)
        for filename in filenames:
            candidate = root_path / filename
            if fail_closed:
                if candidate.is_symlink():
                    if ignore is not None and ignore.should_skip(candidate)[0]:
                        continue
                    raise FailClosedListingError(f"Symlink in listed directory: {candidate}")
                candidate.stat()
            yield candidate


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
    fail_closed: bool = False,
) -> list[str]:
    """Files under ``directory`` that survive the ignore rules, as path strings.

    ``ingesting=False`` is a side listing: no loader probe and no summary line.
    ``fail_closed`` propagates :class:`FailClosedListingError` (see
    :func:`iter_repository_files`) so a caller reconciling against this
    listing never mistakes an unreadable subtree for deleted files.
    """
    ignore = CogneeIgnore(
        directory,
        exclude=exclude,
        use_default_ignores=use_default_ignores,
        has_loader=_has_registered_loader if ingesting else None,
    )
    candidates = iter_repository_files(directory, include_subdirectories, ignore, fail_closed)
    if fail_closed:
        files = []
        for path in candidates:
            # stat again through the ignore check's own probes: a file that
            # vanished between listing and here is a listing error, not a skip.
            path.stat()
            if path.is_file() and not ignore.should_skip(path)[0]:
                files.append(str(path))
    else:
        files = [
            str(path) for path in candidates if path.is_file() and not ignore.should_skip(path)[0]
        ]
    if ingesting and (summary := ignore.summary()) is not None:
        logger.info(summary)
    if is_documents_only_enabled():
        # The saver stores the file a symlink points at, so that name decides.
        document_files = [path for path in files if is_listed_document(os.path.realpath(path))]
        skipped_count = len(files) - len(document_files)
        if skipped_count:
            logger.info(
                "Documents-only ingestion filter skipped %d non-document file(s).",
                skipped_count,
            )
        return document_files
    return files


def list_repository_documents(
    directory: Path,
    include_subdirectories: bool = True,
    exclude: list[str] | None = None,
    use_default_ignores: bool = True,
    quiet: bool = False,
    fail_closed: bool = False,
) -> list[str]:
    """Return only Markdown/MDX/HTML files under a repository."""
    if is_linked_git_worktree(directory):
        logger.info(
            "Documents-only repository filter skipped linked Git worktree %s.",
            directory,
        )
        return []
    ignore = CogneeIgnore(
        directory,
        exclude=exclude,
        use_default_ignores=use_default_ignores,
    )
    candidates = iter_repository_files(directory, include_subdirectories, ignore, fail_closed)
    kept: list[str] = []
    allowlist_skipped = 0

    for path in candidates:
        if not path.is_file():
            continue
        if path.is_symlink():
            allowlist_skipped += 1
            continue
        skipped, _reason = ignore.should_skip(path)
        if skipped:
            continue
        if path.suffix.lstrip(".").lower() not in REPOSITORY_PROSE_EXTENSIONS:
            allowlist_skipped += 1
            continue
        kept.append(str(path))

    if quiet:  # a side listing (the pre-ingest check): no summary lines
        return kept
    if (summary := ignore.summary()) is not None:
        logger.info(summary)
    if allowlist_skipped:
        logger.info(
            "Documents-only repository filter skipped %d file(s) outside .md/.mdx/.html.",
            allowlist_skipped,
        )
    logger.info(
        "Documents-only repository filter kept %d .md/.mdx/.html file(s) under %s.",
        len(kept),
        directory,
    )
    return kept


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
    skipped_non_documents = 0
    for file_url in files:
        key = PurePosixPath(file_url.removeprefix("s3://"))
        if key != root and root in key.parents:
            if ignore.should_skip(key)[0]:
                continue
            if is_documents_only_enabled() and not (
                is_listed_document(file_url) and is_listed_document(get_data_file_path(file_url))
            ):
                skipped_non_documents += 1
                continue
        kept.append(file_url)
    if skipped_non_documents:
        logger.info(
            "Skipped %s non-document file(s) under %s because %s=true",
            skipped_non_documents,
            directory_url,
            DOCUMENTS_ONLY_ENV,
        )
    if (summary := ignore.summary()) is not None:
        logger.info(summary)
    return kept


def _reconcile_local_root(local_path: Path) -> None:
    """FR-0033 gate: a folder ingest needs ``<root>/.cogneeignore`` before listing."""
    choice, custom_text = scoped_reconcile_options()
    reconcile_cogneeignore(local_path, choice=choice, custom_text=custom_text, surface="resolve")


def _reconcile_s3_root(fs, directory_url: str) -> None:
    """FR-0033 gate for an S3 folder target: probe, then create at the target on approve."""
    root_key = directory_url.removeprefix("s3://").rstrip("/")
    try:
        fs.cat_file(f"{root_key}/{IGNORE_FILE_NAME}")
        return
    except (FileNotFoundError, PermissionError):
        pass
    choice, custom_text = scoped_reconcile_options()
    if choice not in ("default", "custom"):
        logger.warning(
            "cogneeignore reconcile blocked (cogneeignore_denied surface=resolve root=%s "
            "choice=%s): no .cogneeignore at S3 folder target.",
            directory_url,
            choice,
        )
        raise CogneeIgnoreRequiredError(
            f"`.cogneeignore` is required to ingest {directory_url}. No file was found "
            "at the S3 folder target and creation was not approved, so ingestion is blocked.",
            code="cogneeignore_denied",
            root=directory_url,
            remediation=(
                f"Place a `.cogneeignore` (an empty one is accepted) at "
                f"s3://{root_key}/{IGNORE_FILE_NAME}, or approve creation with "
                "cogneeignore_choice='default'."
            ),
        )
    text = DEFAULT_COGNEEIGNORE_TEXT if choice == "default" else (custom_text or "")
    invalid = validate_ignore_text(text)
    if invalid:
        detail = "; ".join(f"line {n}: {raw!r}" for n, raw in invalid)
        raise CogneeIgnoreRequiredError(
            f"Custom `.cogneeignore` for {directory_url} has invalid patterns ({detail}).",
            code="cogneeignore_invalid",
            root=directory_url,
            remediation="Fix the invalid pattern lines and retry.",
        )
    try:
        with fs.open(f"{root_key}/{IGNORE_FILE_NAME}", "wb") as handle:
            handle.write(text.encode("utf-8"))
    except OSError as error:
        logger.error(
            "cogneeignore reconcile blocked (cogneeignore_unwritable surface=resolve "
            "root=%s choice=%s): S3 creation failed (%s).",
            directory_url,
            choice,
            error.__class__.__name__,
        )
        raise CogneeIgnoreRequiredError(
            f"`.cogneeignore` is required at s3://{root_key}/{IGNORE_FILE_NAME} but "
            f"Cognee could not create it ({error.__class__.__name__}).",
            code="cogneeignore_unwritable",
            root=directory_url,
            remediation=(
                f"Place a `.cogneeignore` (an empty one is accepted) at "
                f"s3://{root_key}/{IGNORE_FILE_NAME} with credentials allowed to write, then retry."
            ),
        ) from error
    logger.info(
        "Created `.cogneeignore` at s3://%s/%s (choice=%s)", root_key, IGNORE_FILE_NAME, choice
    )


def refuse_denied_named_file(local_path: Path) -> None:
    """Refuse (400) a directly named file the built-in (always) / global (strict) rules deny.

    Shared by the resolver and the pre-dataset preflight so both apply one rule.
    """
    strict = is_strict_ingest_paths_enabled()
    denied, reason, detail = check_named_file_deny_rules(local_path, include_global=strict)
    if denied:
        raise CogneeIgnoreRequiredError(
            f"Directly named file is denied by ingest rules ({reason}: {detail}).",
            code="cogneeignore_denied",
            root=str(local_path),
            remediation=(
                "Remove the file from the ingest list, or rename it so it no longer "
                "matches a built-in deny pattern."
            ),
        )


def _resolve_existing_local_path(item: str) -> Path | None:
    if urlparse(item).scheme in NOT_LOCAL_SCHEMES:
        # Read as a path, "http://../docs" would name a real folder.
        return None
    if not local_file_paths_accepted():
        # Gate closed: the disk is never asked, so no reply reveals whether a
        # path exists. A string that is only a path is refused by its shape, as
        # the entry screen refuses it, so an unscreened one fails loudly.
        if is_path_only_string(item):
            require_server_path_access()
        return None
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
        return resolve_ingest_path(item, must_exist=True)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    except ValueError:
        # A path-looking string outside the allowed roots is never expanded or read
        # here; it is passed through unchanged and handled downstream by
        # save_data_item_to_storage (which ingests it as plain text).
        return None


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
    documents_only: bool,
    exclude: list[str] | None,
    use_default_ignores: bool,
) -> list | None:
    """The items of the repository ``spec`` names, or None when it names none.

    A GitHub/GitLab repository URL is a code project, not a web page: it is cloned
    and resolved like a local project directory, one code_repo manifest plus the
    repository's documents. A local directory with a project marker is resolved in
    place (only when subdirectories are read). ``attributes`` (label,
    external_metadata, node_set the caller gave the spec) go on every item.

    With ``documents_only``, or the deployment pin, a repository is its
    ``.md``/``.mdx``/``.html`` files and nothing else: no code_repo manifest.
    Deferred imports: code_repo reaches back into this package (dlt_utils).
    """
    from cognee.tasks.code_graph.code_repo import (
        _clones_dir_for,
        detect_code_project,
        repository_document_items,
        resolve_code_repository,
        resolve_code_repository_url,
    )
    from cognee.tasks.code_graph.resolve_repo import code_repo_clone_url, resolve_repo_source

    documents_only = documents_only or is_documents_only_enabled()

    def documents_of(root: Path) -> list:
        # Items, not strings: a clone lies outside the caller's ingest roots, and
        # only a path cognee produced itself is read from there.
        documents = list_repository_documents(
            root, exclude=exclude, use_default_ignores=use_default_ignores
        )
        return repository_document_items(documents, attributes)

    clone_url = code_repo_clone_url(spec)
    if clone_url is not None:
        if documents_only:
            # The normalised URL, as the manifest route clones it: as written, "HTTPS://..."
            # would be read as a local path.
            return documents_of(
                await resolve_repo_source(
                    clone_url,
                    clones_dir=_clones_dir_for(user),
                    credentials=credentials,
                    branch=branch,
                )
            )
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
    _reconcile_local_root(local_path)
    if documents_only:
        return documents_of(local_path)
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
    exclude: list[str] | None = None,
    use_default_ignores: bool | None = None,
    documents_only: bool | None = None,
    branch: str | None = None,
):
    """
    Resolves directories by replacing them with their contained files.

    Files found by walking a directory are filtered (see ``ignore.py``): built-in
    defaults, ``~/.cognee/.cogneeignore``, the directory's ``.cogneeignore``, the
    inline ``exclude`` patterns, and finally files no loader can handle. Files
    named directly are never filtered. When ``exclude``/``use_default_ignores``
    are not given they come from the enclosing ``ingest_ignore_scope`` (set by add()).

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
        exclude: Gitignore-style patterns to skip in directory walks, highest precedence.
        use_default_ignores: False disables the built-in default patterns.
        documents_only: Keep only ``.md``/``.mdx``/``.html`` files from directories. When not
            given it comes from the enclosing ``ingest_ignore_scope``, so the pipeline's own
            up-front expansion filters the same way as the per-item task.
        branch: Branch to clone for each repository URL in ``data`` (optional).

    Returns:
        A list of resolved files, DataItems, and binary streams.
    """
    scoped_exclude, scoped_use_default_ignores = scoped_ignore_options()
    if exclude is None:
        exclude = scoped_exclude
    if use_default_ignores is None:
        use_default_ignores = scoped_use_default_ignores
    if documents_only is None:
        documents_only = scoped_documents_only()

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
        # Documents-only ingest (fork strict scope): a folder the caller names
        # directly contributes only its prose documents, project or not.
        if documents_only and include_subdirectories and isinstance(item, str):
            local_candidate = _resolve_existing_local_path(item)
            if local_candidate is not None and local_candidate.is_dir():
                _reconcile_local_root(local_candidate)
                resolved_data.extend(
                    list_repository_documents(
                        local_candidate,
                        include_subdirectories=True,
                        exclude=exclude,
                        use_default_ignores=use_default_ignores,
                    )
                )
                continue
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
                documents_only=documents_only,
                exclude=exclude,
                use_default_ignores=use_default_ignores,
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
                    if include_subdirectories and fs.isdir(item):
                        _reconcile_s3_root(fs, item)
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

            # Gated: with the gate closed nothing is looked up, so no directory is
            # listed and no code project walked. A string that is not an existing
            # path is text, not a path.
            local_path = _resolve_existing_local_path(item)

            if local_path and local_path.is_dir():  # If it's a directory
                if is_linked_git_worktree(local_path):
                    logger.info(
                        "Skipping linked Git worktree %s; worktrees are redundant with "
                        "their primary checkout.",
                        local_path,
                    )
                    continue
                _reconcile_local_root(local_path)
                if include_subdirectories:
                    if documents_only:
                        resolved_data.extend(
                            list_repository_documents(
                                local_path,
                                include_subdirectories=True,
                                exclude=exclude,
                                use_default_ignores=use_default_ignores,
                            )
                        )
                        continue
                    # A code project was resolved above, as one repo item + its
                    # documents. Recursively add all files in the directory and subdirectories
                    resolved_data.extend(
                        list_local_directory_files(local_path, True, exclude, use_default_ignores)
                    )
                else:
                    # Add all files (not subdirectories) in the directory
                    if documents_only:
                        resolved_data.extend(
                            list_repository_documents(
                                local_path,
                                include_subdirectories=False,
                                exclude=exclude,
                                use_default_ignores=use_default_ignores,
                            )
                        )
                        continue
                    resolved_data.extend(
                        list_local_directory_files(local_path, False, exclude, use_default_ignores)
                    )
            elif local_path and local_path.is_file():
                refuse_denied_named_file(local_path)
                if is_documents_only_enabled() and not is_document_extension(local_path.name):
                    raise IngestionError(
                        message=(f"Non-document input is refused by {DOCUMENTS_ONLY_ENV}=true."),
                        status_code=400,
                    )
                if (
                    documents_only
                    and local_path.suffix.lstrip(".").lower() not in REPOSITORY_PROSE_EXTENSIONS
                ):
                    logger.info(
                        "Documents-only repository filter skipped %s outside .md/.mdx/.html.",
                        local_path,
                    )
                    continue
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
