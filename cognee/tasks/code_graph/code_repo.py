"""Code-project detection and repo-level ingestion for directory adds.

When ``add()`` receives a directory that IS a code project (it carries a
project marker such as pyproject.toml or go.mod), flattening it file-by-file
is the wrong granularity: every source file would run its own enola pass in
its own one-file "repo" (no cross-file edges, one whole-graph read per file),
the project manifests would be mis-ingested as prose, and binary build junk
would abort the add. Instead, ``resolve_data_directories`` partitions the
tree:

- ONE repo-level manifest DataItem covers the source files and project
  manifests. Cognify routes it down the CODE_REPO route (same mechanism as
  DLT source manifests), which runs a single enola pass over the original
  directory — cross-file ``calls``/``imports`` edges, one repository node,
  one graph read.
- Document-like files (README.md, docs, PDFs, ...) are emitted individually
  and flow through their normal loaders and cognify routes, exactly as if
  added on their own — a repo's prose stays searchable.
- Everything else (VCS internals, caches, lockfiles, binaries, dotfiles —
  which may hold secrets) is skipped explicitly and counted.

The repo item's raw data is a JSON manifest (repo path + covered files +
combined content hash), so the stored record is small. Its id is pinned, so
``resolve_code_repository`` clears the stored row's add stamp before the
pipeline's incremental check sees it; re-adding a changed repo then resets
pipeline status through the normal content-change detection. The clear is
unconditional, so an unchanged repo's small manifest is stored again on every
add; its cognify stamps are kept and nothing is rebuilt. The
repository itself is read from its original location at cognify time: the
enola run happens in place.

A GitHub/GitLab repository URL passed to ``add()`` takes the same path after a
shallow clone (``resolve_code_repository_url``): the clone directory is the
"original location" the manifest points at.
"""

import hashlib
import json
import os
import re
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from cognee.modules.chunking.external_metadata import decode_external_metadata
from cognee.modules.engine.models.node_set import validate_node_set_names
from cognee.shared.distillation import DistillationMode
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.config import DEFAULT_CODE_GRAPH_BATCH_SIZE
from cognee.tasks.code_graph.resolve_repo import (
    CodeRepositoryError,
    clone_dir,
    code_repo_clone_url,
    is_remote_repo,
    owner_clones_dir,
    redact_repo_spec,
    resolve_repo_source,
)
from cognee.tasks.ingestion.dlt_utils import metadata_source

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("code_graph")

# A directory is a code project when any of these exist at its root. The list
# mirrors enola's own project detection (per-language manifests) plus .git.
PROJECT_MARKERS = frozenset(
    {
        ".git",
        "pyproject.toml",
        "setup.py",
        "requirements.txt",
        "go.mod",
        "package.json",
        "Cargo.toml",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "Package.swift",
        "Gemfile",
        "composer.json",
        "pubspec.yaml",
        "CMakeLists.txt",
    }
)

# Project manifests/build files covered by the repo item (enola reads them for
# detection and dependency facts). Code-extension files are covered via the
# code loader's SUPPORTED_CODE_EXTENSIONS.
PROJECT_MANIFEST_FILES = frozenset(
    PROJECT_MARKERS - {".git"} | {"go.sum", "tsconfig.json", "Makefile", "makefile"}
)

# Directories never worth ingesting from a working tree. Any path with a
# component in this set — or any hidden (dot-prefixed) component, which also
# keeps secrets like .env out of memory — is skipped outright.
SKIP_DIRS = frozenset(
    {
        "__pycache__",
        "node_modules",
        "venv",
        "dist",
        "build",
        "target",
        "coverage",
    }
)

# Audio/video inside a code project is demo/marketing material (logo loops,
# promo clips), not knowledge — and transcription is fragile there: a silent
# .mp4 has no audio stream, so whisper's ffmpeg extraction crashes and one
# decorative asset aborts the whole add (observed on cognee's own repo).
# Images stay documents: architecture diagrams and screenshots carry content.
# TODO: Make media skipping a code-ingestion option (on/off), default OFF —
# media in a repo would then be transcribed like any standalone add unless the
# caller opts into skipping. Requires the loader-level fix first (a silent
# video must yield empty text, not crash the add), else the default is unsafe.
REPO_SKIPPED_MEDIA_EXTENSIONS = frozenset(
    {
        "aac",
        "aiff",
        "amr",
        "avi",
        "flac",
        "m4a",
        "m4v",
        "mid",
        "mkv",
        "mov",
        "mp3",
        "mp4",
        "ogg",
        "wav",
        "webm",
    }
)


def is_code_repo_sourced(metadata) -> bool:
    """Check whether system_metadata indicates a repo manifest (source == "code_repo")."""
    return metadata_source(metadata) == "code_repo"


def code_repo_node_set(data_item) -> list[str] | None:
    """The call-level node_set tag a ``code_repo`` row carries, or None.

    Read off the manifest row's external_metadata (identical shape to
    classify_documents) so every code node the row produces carries the same
    tag its documents got from add()/remember().
    """
    metadata = decode_external_metadata(getattr(data_item, "external_metadata", None))
    return validate_node_set_names(metadata.get("node_set")) if metadata else None


def detect_code_project(directory: Path) -> bool:
    """Whether a directory's ROOT carries a code-project marker."""
    return any((directory / marker).exists() for marker in PROJECT_MARKERS)


# Git LFS leaves a file it did not download as a small pointer (spec: under
# 1024 bytes; a version line, optional ext lines, then oid and size). cognee runs
# git with LFS downloads off, so a repository's LFS documents arrive as pointers;
# ingesting one would store the pointer text as if it were the document.
_LFS_POINTER = re.compile(
    rb"version https://git-lfs\.github\.com/spec/v1\n"
    rb"(?:ext-\d+-\w+ sha256:[0-9a-f]{64}\n)*"
    rb"oid sha256:[0-9a-f]{64}\n"
    rb"size \d+\n?"
)
_LFS_POINTER_MAX_BYTES = 1024


def _is_lfs_pointer(file_path: Path) -> bool:
    """Whether ``file_path`` is a Git LFS pointer rather than the file it stands for."""
    if file_path.stat().st_size >= _LFS_POINTER_MAX_BYTES:
        return False
    return _LFS_POINTER.fullmatch(file_path.read_bytes()) is not None


def _document_extensions() -> frozenset:
    """Every path extension a registered non-code loader claims.

    Keyed on path extensions ONLY — cognee's content sniffing reports unknown
    binaries as txt/text-plain, so "some loader would take it" is true for any
    blob and would feed binaries to text_loader (the classic .pyc abort). In a
    repo, a file whose extension no loader names is junk, not a document.
    """
    from cognee.infrastructure.loaders import get_loader_engine
    from cognee.infrastructure.loaders.core.code_loader import SUPPORTED_CODE_EXTENSIONS

    loader_engine = get_loader_engine()
    extensions: set = set()
    for loader_name in loader_engine.get_available_loaders():
        extensions.update(
            ext.lower() for ext in loader_engine.get_loader_info(loader_name)["extensions"]
        )
    return frozenset(extensions - SUPPORTED_CODE_EXTENSIONS)


def walk_repo_files(
    directory: Path, hidden_names: frozenset[str] = frozenset()
) -> tuple[list[Path], list[Path]]:
    """Walk a project tree without entering the folders that are never ingested.

    Returns ``(files, skipped)``, each in path order. ``files`` are the regular
    files outside skipped folders. ``skipped`` are the symlinks and the files with
    a hidden name. A folder in ``SKIP_DIRS`` or with a hidden name is not listed at
    all, so ``.git``, ``.venv`` and ``node_modules`` cost nothing. ``hidden_names``
    are the hidden folders and files a caller still wants (``.github``).
    """

    def hidden(name: str) -> bool:
        return name.startswith(".") and name not in hidden_names

    files: list[Path] = []
    skipped: list[Path] = []
    for folder, folder_names, file_names in os.walk(directory):
        folder_path = Path(folder)
        kept_folders = []
        for name in folder_names:
            if (folder_path / name).is_symlink():
                skipped.append(folder_path / name)
            elif name not in SKIP_DIRS and not hidden(name):
                kept_folders.append(name)
        folder_names[:] = kept_folders
        for name in file_names:
            file_path = folder_path / name
            # is_file() follows symlinks, and a later read would then pull the
            # TARGET's contents in. A repo (cloned or local) containing
            # 'creds.py -> ~/.aws/credentials' would otherwise be indexed verbatim.
            # Clones are written with core.symlinks=false, so this covers local paths
            # and any pre-existing clone made before that landed.
            if file_path.is_symlink() or hidden(name):
                skipped.append(file_path)
            elif file_path.is_file():
                files.append(file_path)
    return sorted(files), sorted(skipped)


def partition_repo_files(directory: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Partition a project tree into (covered, documents, skipped) files.

    covered: source files + project manifests — represented by the single
    repo item and consumed by enola. documents: files whose extension a
    non-code loader claims — emitted individually so their content stays in
    the document pipeline. skipped: symlinks, hidden files, unclaimed extensions
    (binaries) and Git LFS pointers of documents that were not downloaded — never
    ingested, so one .pyc cannot abort the add. Hidden folders and build junk
    (``SKIP_DIRS``) are not walked, so their files are not listed anywhere.
    """
    from cognee.infrastructure.loaders.core.code_loader import SUPPORTED_CODE_EXTENSIONS

    document_extensions = _document_extensions()
    covered: list[Path] = []
    documents: list[Path] = []
    files, skipped = walk_repo_files(directory)

    for file_path in files:
        extension = file_path.suffix.lstrip(".").lower()
        if extension in SUPPORTED_CODE_EXTENSIONS or file_path.name in PROJECT_MANIFEST_FILES:
            covered.append(file_path)
        elif extension in REPO_SKIPPED_MEDIA_EXTENSIONS:
            skipped.append(file_path)
        elif extension in document_extensions and not _is_lfs_pointer(file_path):
            documents.append(file_path)
        else:
            skipped.append(file_path)

    return covered, documents, sorted(skipped)


def build_repo_manifest(directory: Path, covered: list[Path]) -> str:
    """The repo item's raw data: covered files + a combined content hash.

    The hash covers every covered file's content, so the manifest text — and
    therefore the record's content hash — changes exactly when the code does,
    driving re-cognify through the normal content-change detection.
    """
    combined = hashlib.sha256()
    files = []
    for file_path in covered:
        relative = str(file_path.relative_to(directory))
        digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        combined.update(f"{len(relative)}:{relative}:{digest}".encode())
        files.append(relative)

    return json.dumps(
        {
            "kind": "code_repo_manifest",
            "repo_path": str(directory),
            "file_count": len(files),
            "files": files,
            "content_hash": combined.hexdigest(),
        },
        indent=2,
    )


def split_repository_spec(item) -> tuple:
    """A repository spec and the attributes its caller gave it: ``(spec, attributes)``.

    A spec is a path or a URL string, given plain or wrapped in a ``DataItem``; the
    wrapper is how a label, external_metadata or node_set is given for a repository
    (the HTTP routes wrap each raw_data entry its label and metadata pair with).
    ``attributes`` holds the ones set, for ``resolve_code_repository`` and
    ``repository_document_items`` to put on every row the repository produces. Any
    other item comes back unchanged with no attributes, among them a ``cognee_path``
    item: a repository's own document, which ingestion resolves again and is never a
    spec. A wrapper that turns out to name a repository may not set ``data_id`` or
    ``system_metadata`` (see ``refuse_repository_identity``).
    """
    from cognee.tasks.ingestion.data_item import DataItem

    if (
        isinstance(item, DataItem)
        and isinstance(item.data, (str, Path))
        and not item.literal_text
        and not item.cognee_path
    ):
        attributes = {
            "label": item.label,
            "external_metadata": item.external_metadata,
            "node_set": item.node_set,
        }
        return item.data, {key: value for key, value in attributes.items() if value}
    return item, {}


def refuse_repository_identity(item) -> None:
    """Raise when a DataItem that names a repository sets ``data_id`` or ``system_metadata``.

    A repository's row takes its id and its ``code_repo`` stamp from the repository
    itself, so either would be dropped without a word. Called once an item is known
    to be a repository: cognee's own items (a manifest, with both set) are not specs.
    """
    from cognee.tasks.ingestion.data_item import DataItem

    if isinstance(item, DataItem) and (item.data_id is not None or item.system_metadata):
        raise ValueError(
            "A repository spec's DataItem may carry a label, external_metadata and "
            "node_set, not data_id or system_metadata: a repository's row takes its id "
            "and metadata from the repository."
        )


def repository_document_items(document_paths: list, attributes: dict | None = None) -> list:
    """The DataItems of a repository's document files, carrying the repository's attributes."""
    from cognee.tasks.ingestion.data_item import DataItem

    return [
        DataItem(data=str(path), cognee_path=True, **(attributes or {})) for path in document_paths
    ]


async def resolve_code_repository(
    directory: Path,
    user=None,
    dataset_id=None,
    source_url: str | None = None,
    include_documents: bool = True,
    identity: Path | None = None,
    attributes: dict | None = None,
):
    """Build the repo-level DataItem (and the document file list) for a project.

    Returns (manifest_item, document_paths, skip_count). The data id is pinned
    to the stable identity (user, dataset, repo path) — mirroring DLT source
    manifests — so re-adding the same repo updates one record instead of
    accreting new ones; without a user context the id is left content-derived.
    ``identity`` stands in for the repo path in that id.
    With a pinned id and a dataset, the stored row's add stamp is cleared so
    the re-add reaches ingestion's content comparison (see the reset below).
    ``source_url`` (credential-free) records where a cloned repository came
    from as ``system_metadata["repo_url"]``. ``attributes`` (``split_repository_spec``)
    are the label, external_metadata and node_set the caller gave the repository; the
    manifest carries them, and ``repository_document_items`` gives them to the documents.

    Without an LLM API key, the project's document files are excluded (logged)
    instead of emitted: their routes need an LLM (images transcribe at add
    time, text is LLM-chunked at cognify), so they would only fail later. The
    code graph itself never needs one — a key-less repo add still works fully.
    ``include_documents=False`` returns no document paths at all, for callers
    that index the code graph only
    (``codegraph_config={"include_documents": False}``).
    """
    from cognee.infrastructure.llm.config import get_llm_config
    from cognee.tasks.ingestion.data_item import DataItem

    covered, documents, skipped = partition_repo_files(directory)

    if not include_documents:
        documents = []
    elif documents and not get_llm_config().llm_api_key:
        logger.warning(
            "No LLM API key configured (LLM_API_KEY): excluding %d document file(s) of "
            "the code project from processing — their pipelines need an LLM (image "
            "transcription at add time, text extraction at cognify). The code graph is "
            "unaffected (enola is LLM-free). Set LLM_API_KEY and re-add the repository "
            "to ingest its documents.",
            len(documents),
        )
        skipped = skipped + documents
        documents = []

    manifest_text = build_repo_manifest(directory, covered)

    data_id = None
    if user is not None:
        from cognee.modules.data.methods.get_unique_data_id import get_unique_data_id

        data_id = await get_unique_data_id(f"code_repo:{identity or directory}", user, dataset_id)

    if data_id is not None and dataset_id is not None:
        from cognee.infrastructure.locks import dataset_lock
        from cognee.modules.data.methods import reset_data_pipeline_status

        # The id is pinned, so add()'s incremental check would find the stored
        # row already added and skip it before ingestion compares content: a
        # changed repo would keep its old manifest and graph. Clearing only the
        # add stamp lets the manifest through; ingestion then clears the other
        # stamps when the content changed, and keeps them when it did not, so
        # an unchanged repo whose later run fails is still marked as built.
        # The clear is unconditional: an unchanged repo's manifest is stored
        # again on every add, which costs one small write, not a rebuild.
        # The reset is a read-modify-write of the row's pipeline_status, so it takes the
        # dataset lock (a no-op when the pipeline runner already holds it). The clone
        # before it does not: a clone must not block the dataset's other runs.
        async with dataset_lock(dataset_id):
            await reset_data_pipeline_status(data_id, dataset_id, pipeline_names=("add_pipeline",))

    system_metadata = {
        "source": "code_repo",
        "repo_path": str(directory),
        "file_count": len(covered),
    }
    if source_url is not None:
        system_metadata["repo_url"] = source_url

    attributes = attributes or {}
    manifest_item = DataItem(
        data=manifest_text,
        label=attributes.get("label") or f"code_repo:{directory.name}",
        external_metadata=attributes.get("external_metadata"),
        node_set=attributes.get("node_set"),
        system_metadata=system_metadata,
        data_id=data_id,
    )

    logger.info(
        "Code project detected: 1 repo item covering %d file(s), %d document(s), %d skipped.",
        len(covered),
        len(documents),
        len(skipped),
    )
    return manifest_item, documents, len(skipped)


def _clones_dir_for(user) -> Path | None:
    """Where a clone made for ``user`` goes: their tenant's (or their own) directory.

    None (the shared default directory) only without a user, which no multi-user
    path reaches: ``add()`` and the pipeline runner always pass the caller.
    """
    return owner_clones_dir(user) if user is not None else None


async def resolve_code_repository_url(
    spec: str,
    user=None,
    dataset_id=None,
    credentials: str | None = None,
    include_documents: bool = True,
    branch: str | None = None,
    attributes: dict | None = None,
):
    """Clone a hosted repository URL and build its repo-level DataItem.

    The repository ``add()`` detects on its own: a
    GitHub/GitLab repository URL (see ``resolve_repo.code_repo_clone_url``) is
    shallow-cloned into the shared clones directory and then partitioned
    exactly like a local code project -- one ``code_repo`` manifest for the
    CODE_REPO cognify route plus the repository's documents as individual
    items. Returns ``(manifest_item, document_paths, skip_count)``; the
    manifest carries the credential-free URL as ``repo_url``. ``credentials`` authenticates
    the clone of a private repository (see ``resolve_repo_source``); ``include_documents=False``
    returns the manifest alone. ``branch`` clones
    that branch instead of the remote's default; a dataset still holds one data
    row per URL, so adding it on another branch replaces that row's code graph.
    """
    clone_url = code_repo_clone_url(spec)
    if clone_url is None:
        raise ValueError(
            f"'{redact_repo_spec(spec)}' is not a repository URL add() can clone; "
            "expected https://github.com/<owner>/<repo>, a gitlab.com project, or a .git URL."
        )
    repo_path = await resolve_repo_source(
        clone_url, clones_dir=_clones_dir_for(user), credentials=credentials, branch=branch
    )
    source_url = redact_repo_spec(clone_url)
    return await resolve_code_repository(
        repo_path,
        user=user,
        dataset_id=dataset_id,
        source_url=source_url,
        include_documents=include_documents,
        # Keyed on the default branch's clone, as every URL row was before branches:
        # existing rows keep their ids, and branches of one URL share the row, since
        # their code graphs share the repository's node ids.
        identity=clone_dir(source_url),
        attributes=attributes,
    )


def _names_no_directory(spec) -> bool:
    """Whether a local repository spec names nothing a repository could be: no such
    path, or a file.

    Read through the containment check every local path takes
    (``resolve_local_path``), so a declared spec is never looked up outside the
    allowed roots. A path outside them is not judged here:
    ``resolve_repo_source`` refuses it with the containment error.
    """
    from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path

    try:
        return not resolve_local_path(spec, must_exist=True).is_dir()
    except FileNotFoundError:
        return True
    except ValueError:
        return False


def require_access_for_declared_repositories(data) -> None:
    """Refuse declared local repository specs when server paths are not accepted.

    The one gate for a call that declares its repositories
    (``codegraph_config={"treat_as_repository": True}``), which skips the text
    screening every other input takes, since an ssh remote is not a server
    path. ``add()`` applies it before it resolves the dataset, so a refused
    call creates nothing, and ``resolve_declared_repositories`` before it asks
    the disk anything. A git remote is never refused here: nothing is read from
    this machine. Raises as ``require_server_path_access`` does.
    """
    from cognee.tasks.ingestion.save_data_item_to_storage import require_server_path_access

    specs = data if isinstance(data, list) else [data]
    if any(isinstance(spec, (str, Path)) and not is_remote_repo(spec) for spec in specs):
        require_server_path_access()


def refuse_branch_for_local_specs(specs: list, branch: str | None) -> None:
    """Raise when a branch is given and any declared repository spec is local.

    Reads only the strings, never the disk, so ``remember()`` runs it before the
    dataset exists or a background run starts, whether or not failures are
    isolated. ``resolve_repo_source`` rejects it too, but only once its loop
    reaches that spec.
    """
    if branch is None:
        return
    local_spec = next((spec for spec in specs if not is_remote_repo(spec)), None)
    if local_spec is not None:
        raise CodeRepositoryError(
            message=f"branch is only supported for remote repositories, but '{local_spec}' "
            "is a local path. Check the branch out in that directory instead.",
            status_code=400,  # a caller mistake, not a failure
        )


def refuse_branch_for_local_directories(data, *, warn_only: bool) -> None:
    """Raise (or, with ``warn_only``, warn) when ``data`` names a local directory.

    For an ``add()`` with a branch: detection reads a local project from its
    current checkout, and the branch cannot apply to it. Deferred import:
    resolve_data_directories imports this module.
    """
    from cognee.tasks.ingestion.resolve_data_directories import local_directory_specs

    local = local_directory_specs(data)
    if not local:
        return
    message = (
        f"branch is only supported for repository URLs, but '{local[0]}' is a local "
        "directory, read from its current checkout. Check the branch out there instead."
    )
    if warn_only:
        warnings.warn(message, UserWarning, stacklevel=3)
        return
    raise CodeRepositoryError(message=message, status_code=400)  # a caller mistake


def check_declared_repositories(data, branch: str | None = None) -> list[tuple]:
    """Check every declared repository spec before anything is cloned or stored.

    Raises for a caller mistake: an item that is not a path or URL, a wrapper
    that sets the row's identity, a local path behind a closed server-path gate,
    a string that is neither a git remote nor a directory, or a branch for a
    local path. Returns ``(spec, attributes)`` per item (``split_repository_spec``).
    ``remember()`` runs it on all of a call's repositories before the first
    ``add()``, so a bad entry stores nothing.
    """
    given = data if isinstance(data, list) else [data]
    for item in given:
        refuse_repository_identity(item)
    wrapped = [split_repository_spec(item) for item in given]
    items = [spec for spec, _attributes in wrapped]
    non_specs = [item for item in items if not isinstance(item, (str, Path))]
    if non_specs or not items:
        raise ValueError(
            "codegraph_config treat_as_repository expects repository paths or git URLs as "
            "data (one spec or a list of them, each plain or in a DataItem); got "
            f"{', '.join(sorted({type(item).__name__ for item in non_specs})) or 'nothing'}. "
            "Drop treat_as_repository to ingest file uploads or text normally."
        )
    # A declaration that something is a repository is no licence to read a
    # closed gate's paths: refused before the disk is asked anything.
    require_access_for_declared_repositories(items)
    # A string that is neither a git remote nor a directory (a note, a file
    # path) is a caller mistake, not a repository that failed to resolve.
    not_a_repository = next(
        (item for item in items if not is_remote_repo(item) and _names_no_directory(item)),
        None,
    )
    if not_a_repository is not None:
        raise ValueError(
            f"codegraph_config treat_as_repository: '{redact_repo_spec(not_a_repository)}' is "
            "not a repository path or git URL. Drop treat_as_repository to ingest it normally."
        )
    refuse_branch_for_local_specs(items, branch)
    return wrapped


async def resolve_declared_repositories(
    data,
    credentials: str | None = None,
    include_documents: bool = True,
    branch: str | None = None,
    user=None,
    dataset_id=None,
):
    """Resolve every item of ``data`` as a repository spec, detecting nothing.

    What ``codegraph_config={"treat_as_repository": True}`` means: the caller
    has said these are repositories, so the narrow detection
    (``code_repo_clone_url``, ``detect_code_project``) is bypassed and every
    spec goes through ``resolve_repo_source``: a local directory is used in
    place, any git remote (ssh, Bitbucket, a self-hosted forge with no ``.git``
    suffix) is shallow-cloned. An item that is neither raises instead of being
    stored as its own text. Reached through
    ``resolve_data_directories(treat_as_repository=True)``.

    ``branch`` clones that branch of every remote spec; a local spec rejects
    it. A remote's row is keyed on its default-branch clone, as on the detected
    URL path, so a dataset holds one row per URL whatever branch is cloned.

    Returns the manifest items, each followed by its repository's documents, in
    input order.
    """
    wrapped = check_declared_repositories(data, branch=branch)

    resolved = []
    for item, attributes in wrapped:
        repo_path = await resolve_repo_source(
            item, clones_dir=_clones_dir_for(user), credentials=credentials, branch=branch
        )
        # Redacted: a spec may carry a token in its userinfo, and this is stored
        # on the row as repo_url.
        source_url = redact_repo_spec(item) if is_remote_repo(item) else None
        manifest_item, document_paths, _skipped = await resolve_code_repository(
            repo_path,
            user=user,
            dataset_id=dataset_id,
            source_url=source_url,
            include_documents=include_documents,
            identity=clone_dir(source_url) if source_url is not None else None,
            attributes=attributes,
        )
        resolved.append(manifest_item)
        resolved.extend(repository_document_items(document_paths, attributes))
    return resolved


async def extract_code_repo_graph(
    data_documents: list,
    ctx: Optional["PipelineContext"] = None,
    code_graph_batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
    index_vectors: bool = False,
    distillation_mode: DistillationMode | None = None,
) -> list:
    """Cognify CODE_REPO-route adapter: one enola run over the whole project.

    ``code_graph_batch_size`` is ``load_code_graph``'s ``batch_size``
    (``cognify(codegraph_config={"batch_size": ...})``), named apart from the
    ``batch_size`` a pipeline ``Task`` takes for itself.

    Reads the stored manifest for the repo path and runs the standard code
    graph tasks on the ORIGINAL directory (enola writes its .enola snapshot
    there). One repository node,
    cross-file edges, one graph read per repo. No LLM; embeddings only with
    ``index_vectors`` (``cognify(codegraph_config={"index_vectors": True})``),
    for every repository the run loads.

    A dataset holding several repositories is one enola cluster: the first of
    its rows to get here loads all of them from one snapshot, with the edges
    between repositories (see cluster.load_dataset_cluster).

    A call-level node_set (add()/remember()'s ``node_set`` argument) reaches
    every document this manifest's repo carries, but not the code nodes
    themselves -- add_data_points only tags the DataPoints it is given, and
    the code graph tasks build their own DataPoints straight from the enola
    snapshot. This reads the same tag back off the manifest row's
    external_metadata (identical shape to classify_documents) and passes it
    down so every code node -- CodeRepository included -- carries it too.

    Once a repository is indexed, its first lessons start as a background
    operation of their own (``first_lessons.start_first_lessons``); this task does not
    wait for them. Only in coding mode: ``distillation_mode``, else ``DISTILLATION_MODE``.
    """
    from cognee.infrastructure.files.utils.open_data_file import open_data_file
    from cognee.modules.session_distillation.first_lessons import start_first_lessons
    from cognee.tasks.code_graph.cluster import load_dataset_cluster
    from cognee.tasks.code_graph.extract_code_graph import load_code_graph

    for data_item in data_documents:
        if not is_code_repo_sourced(data_item):
            raise ValueError(
                f"Data item {getattr(data_item, 'id', '?')} is not a code repo manifest "
                "(system_metadata.source != 'code_repo'); it must not reach the CODE_REPO route."
            )

        async with open_data_file(data_item.raw_data_location, mode="r", encoding="utf-8") as file:
            manifest = json.loads(file.read())

        repo_path = Path(manifest["repo_path"])
        if not repo_path.is_dir():
            raise ValueError(
                f"Code repository '{repo_path}' no longer exists; the repo item reads "
                "the original directory at cognify time. Re-add the repository from "
                "its current location."
            )

        if not await load_dataset_cluster(
            ctx, batch_size=code_graph_batch_size, index_vectors=index_vectors
        ):
            await load_code_graph(
                repo_path=repo_path,
                ctx=ctx,
                node_set=code_repo_node_set(data_item),
                graph_only=not index_vectors,
                batch_size=code_graph_batch_size,
            )
            logger.info("Code repo graph extracted for %s (%s).", repo_path, data_item.id)

        start_first_lessons(
            data_item,
            getattr(ctx, "dataset", None),
            getattr(ctx, "user", None),
            distillation_mode=distillation_mode,
        )

    return data_documents


def get_code_repo_tasks(
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
    index_vectors: bool = False,
    distillation_mode: DistillationMode | None = None,
) -> list:
    """The cognify CODE_REPO-route task list: one adapter task, no LLM stages.

    ``batch_size`` is the code graph's (see ``load_code_graph``);
    ``index_vectors`` also embeds the code facts. ``distillation_mode`` says whether the
    repositories get first lessons; None follows ``DISTILLATION_MODE``.
    """
    from cognee.modules.pipelines.tasks.task import Task

    return [
        Task(
            extract_code_repo_graph,
            needs_llm=False,
            code_graph_batch_size=batch_size,
            index_vectors=index_vectors,
            distillation_mode=distillation_mode,
        )
    ]
