"""Code-project detection and partition for directory adds.

A directory carrying a project marker resolves to ONE repo-level manifest
item plus its document files; junk is skipped. These tests lock in the
partition semantics: code and manifests go to the repo item, prose stays in
the document pipeline, and binaries/dotfiles can never abort an add.
"""

import importlib
import json
from pathlib import Path

import pytest

from cognee.tasks.code_graph.code_repo import (
    build_repo_manifest,
    detect_code_project,
    partition_repo_files,
)


def _make_repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "sample"\n')
    (tmp_path / "app.py").write_text("def main():\n    pass\n")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "util.py").write_text("def helper():\n    pass\n")
    (tmp_path / "README.md").write_text("# Sample\n\nDocs live here.\n")
    (tmp_path / "notes.txt").write_text("plain notes")
    (tmp_path / ".env").write_text("SECRET_KEY=never-ingest-this")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-311.pyc").write_bytes(b"\xa7\x00binary")
    (tmp_path / "model.bin").write_bytes(b"\x00\x01\x02binary-blob")
    # Silent decorative video: no audio stream, whisper transcription would
    # crash on it — repo partition must skip media outright.
    (tmp_path / "logo-loop.mp4").write_bytes(b"\x00\x00\x00 ftypisom")
    return tmp_path


def test_project_marker_detection(tmp_path):
    assert not detect_code_project(tmp_path)
    (tmp_path / "pyproject.toml").write_text("")
    assert detect_code_project(tmp_path)


def test_git_directory_is_a_project_marker(tmp_path):
    (tmp_path / ".git").mkdir()
    assert detect_code_project(tmp_path)


def test_partition_buckets(tmp_path):
    repo = _make_repo(tmp_path)

    covered, documents, skipped = partition_repo_files(repo)

    covered_names = {path.relative_to(repo).as_posix() for path in covered}
    document_names = {path.relative_to(repo).as_posix() for path in documents}
    skipped_names = {path.relative_to(repo).as_posix() for path in skipped}

    # Code + project manifests are covered by the single repo item.
    assert covered_names == {"pyproject.toml", "app.py", "lib/util.py"}
    # Prose stays in the document pipeline, individually.
    assert document_names == {"README.md", "notes.txt"}
    # Dotfiles (secrets), caches, and binaries are never ingested — so one
    # .pyc can no longer abort a directory add.
    assert skipped_names == {
        ".env",
        "__pycache__/app.cpython-311.pyc",
        "model.bin",
        "logo-loop.mp4",
    }


def test_lfs_pointers_of_documents_are_skipped(tmp_path):
    """git runs with LFS downloads off, so an LFS document arrives as its pointer;
    the pointer text must not be ingested as if it were the document."""
    repo = _make_repo(tmp_path)
    # Git stores pointers with LF endings; newline="\n" keeps Windows from writing CRLF.
    (repo / "manual.pdf").write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 2048000\n",
        newline="\n",
    )
    (repo / "deck.pptx").write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        f"ext-0-foo sha256:{'b' * 64}\noid sha256:{'a' * 64}\nsize 12",
        newline="\n",
    )
    # Prose that merely quotes the pointer header stays, short or long.
    (repo / "lfs-notes.md").write_text(
        "version https://git-lfs.github.com/spec/v1 is the pointer header.\n" + "x" * 2000,
        newline="\n",
    )
    (repo / "lfs-short.md").write_text(
        "version https://git-lfs.github.com/spec/v1 is the pointer header.\n", newline="\n"
    )
    (repo / "lfs-almost.md").write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 12\nmore prose\n",
        newline="\n",
    )

    _covered, documents, skipped = partition_repo_files(repo)

    document_names = {path.relative_to(repo).as_posix() for path in documents}
    skipped_names = {path.relative_to(repo).as_posix() for path in skipped}
    assert {"manual.pdf", "deck.pptx"} <= skipped_names
    assert {"lfs-notes.md", "lfs-short.md", "lfs-almost.md"} <= document_names


def test_manifest_hash_tracks_code_content(tmp_path):
    repo = _make_repo(tmp_path)
    covered, _documents, _skipped = partition_repo_files(repo)

    manifest_before = json.loads(build_repo_manifest(repo, covered))
    manifest_same = json.loads(build_repo_manifest(repo, covered))
    (repo / "app.py").write_text("def main():\n    return 1\n")
    manifest_after = json.loads(build_repo_manifest(repo, covered))

    assert manifest_before["content_hash"] == manifest_same["content_hash"]
    assert manifest_before["content_hash"] != manifest_after["content_hash"]
    assert manifest_before["repo_path"] == str(repo)
    assert manifest_before["file_count"] == 3


@pytest.mark.asyncio
async def test_directory_with_project_resolves_to_repo_item_plus_documents(tmp_path):
    from cognee.tasks.ingestion.data_item import DataItem
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    repo = _make_repo(tmp_path)

    resolved = await resolve_data_directories([str(repo)])

    manifest_items = [
        item for item in resolved if isinstance(item, DataItem) and not item.cognee_path
    ]
    # The project's documents are cognee-produced paths, marked so the
    # server-path gate does not apply to them.
    file_items = [item.data for item in resolved if isinstance(item, DataItem) and item.cognee_path]
    assert len(manifest_items) == 1
    assert manifest_items[0].system_metadata["source"] == "code_repo"
    assert manifest_items[0].system_metadata["file_count"] == 3
    assert {Path(item).name for item in file_items} == {"README.md", "notes.txt"}


@pytest.mark.asyncio
async def test_directory_without_project_still_flattens(tmp_path):
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    (tmp_path / "a.md").write_text("# a")
    (tmp_path / "b.txt").write_text("b")

    resolved = await resolve_data_directories([str(tmp_path)])

    assert sorted(Path(item).name for item in resolved) == ["a.md", "b.txt"]


@pytest.mark.asyncio
async def test_documents_excluded_without_llm_api_key(tmp_path, monkeypatch):
    """A key-less repo add must not emit document items that would only fail
    later in LLM pipelines; the code graph itself needs no key."""
    from types import SimpleNamespace

    import cognee.infrastructure.llm.config as llm_config_module
    from cognee.tasks.code_graph.code_repo import resolve_code_repository

    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        llm_config_module, "get_llm_config", lambda: SimpleNamespace(llm_api_key=None)
    )

    manifest_item, documents, skip_count = await resolve_code_repository(repo)

    assert manifest_item.system_metadata["source"] == "code_repo"
    assert documents == []
    assert skip_count == 6  # .env, pyc, bin, mp4 + README.md + notes.txt


@pytest.mark.asyncio
async def test_documents_kept_with_llm_api_key(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import cognee.infrastructure.llm.config as llm_config_module
    from cognee.tasks.code_graph.code_repo import resolve_code_repository

    repo = _make_repo(tmp_path)
    monkeypatch.setattr(
        llm_config_module, "get_llm_config", lambda: SimpleNamespace(llm_api_key="sk-set")
    )

    _manifest_item, documents, skip_count = await resolve_code_repository(repo)

    assert {path.name for path in documents} == {"README.md", "notes.txt"}
    assert skip_count == 4


@pytest.mark.asyncio
async def test_documents_omitted_for_a_code_graph_only_caller(tmp_path, llm_key_set):
    """remember(content_type="code") indexes the code graph only: the repo item
    covers the same files as a repo add, and no document paths come back even
    with an LLM key."""
    from cognee.tasks.code_graph.code_repo import resolve_code_repository

    repo = _make_repo(tmp_path)

    manifest_item, documents, _skip_count = await resolve_code_repository(
        repo, include_documents=False
    )

    assert documents == []
    assert manifest_item.system_metadata["file_count"] == 3


@pytest.mark.asyncio
async def test_add_code_repository_stores_the_pinned_repo_item(tmp_path, monkeypatch):
    """The Data row remember(content_type="code") needs is the same pinned manifest
    item add(<repo>) ingests, added without its documents and returned by id."""
    import importlib
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from cognee.tasks.code_graph.code_repo import add_code_repository

    # importlib, not `import a.b as m`: these packages re-export a function under
    # the submodule's own name, which the attribute lookup would bind instead.
    add_module = importlib.import_module("cognee.api.v1.add")
    data_methods_module = importlib.import_module("cognee.modules.data.methods")
    unique_id_module = importlib.import_module("cognee.modules.data.methods.get_unique_data_id")

    repo = _make_repo(tmp_path)
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4(), name="my_code")
    pinned_id = uuid4()
    data_row = SimpleNamespace(id=pinned_id)

    monkeypatch.setattr(unique_id_module, "get_unique_data_id", AsyncMock(return_value=pinned_id))
    calls = []
    reset_mock = AsyncMock(side_effect=lambda *_args, **_kwargs: calls.append("reset"))
    monkeypatch.setattr(data_methods_module, "reset_data_pipeline_status", reset_mock)
    add_mock = AsyncMock(side_effect=lambda *_args, **_kwargs: calls.append("add"))
    monkeypatch.setattr(add_module, "add", add_mock)
    get_data_mock = AsyncMock(return_value=data_row)
    monkeypatch.setattr(data_methods_module, "get_data", get_data_mock)

    stored = await add_code_repository(
        repo, user=user, dataset=dataset, source_url="https://github.com/org/repo"
    )

    assert stored is data_row
    # Only the pinned row's add stamp is cleared before add(), or its
    # incremental check would skip a changed repo's manifest as already added;
    # the cognify stamps stay for ingestion's content comparison to decide.
    reset_mock.assert_awaited_once_with(pinned_id, dataset.id, pipeline_names=("add_pipeline",))
    assert calls == ["reset", "add"]
    manifest_item = add_mock.await_args.args[0]
    assert manifest_item.data_id == pinned_id
    assert manifest_item.system_metadata["source"] == "code_repo"
    assert manifest_item.system_metadata["repo_url"] == "https://github.com/org/repo"
    assert add_mock.await_args.kwargs["dataset_id"] == dataset.id
    assert add_mock.await_args.kwargs["user"] is user
    get_data_mock.assert_awaited_once_with(user.id, pinned_id, dataset.id)


@pytest.mark.asyncio
async def test_add_code_repository_surfaces_an_errored_ingest(tmp_path, monkeypatch):
    """With RAISE_INCREMENTAL_LOADING_ERRORS=false add() returns an errored run
    instead of raising; the caller must see its cause, not a missing row."""
    import importlib
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunErrored
    from cognee.tasks.code_graph.code_repo import add_code_repository
    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

    add_module = importlib.import_module("cognee.api.v1.add")
    data_methods_module = importlib.import_module("cognee.modules.data.methods")
    unique_id_module = importlib.import_module("cognee.modules.data.methods.get_unique_data_id")

    dataset = SimpleNamespace(id=uuid4(), name="my_code")
    monkeypatch.setattr(unique_id_module, "get_unique_data_id", AsyncMock(return_value=uuid4()))
    monkeypatch.setattr(data_methods_module, "reset_data_pipeline_status", AsyncMock())
    errored = PipelineRunErrored(
        pipeline_run_id=uuid4(),
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        error_class="IngestionError",
        error_message="disk full",
    )
    monkeypatch.setattr(add_module, "add", AsyncMock(return_value=errored))
    get_data_mock = AsyncMock()
    monkeypatch.setattr(data_methods_module, "get_data", get_data_mock)

    with pytest.raises(CodeRepositoryError, match="disk full"):
        await add_code_repository(
            _make_repo(tmp_path), user=SimpleNamespace(id=uuid4()), dataset=dataset
        )
    get_data_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_symlinks_are_not_followed_into_the_manifest(tmp_path):
    """rglob + is_file() both follow symlinks, and read_bytes() would then hash and
    index the TARGET. A repo containing 'creds.py -> ~/.aws/credentials' must not
    pull that file's contents into the code graph."""
    from cognee.tasks.code_graph.code_repo import partition_repo_files

    secret = tmp_path / "outside_secret.py"
    secret.write_text("AWS_SECRET_ACCESS_KEY = 'leaked'")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='x'")
    (repo / "real.py").write_text("x = 1")
    (repo / "creds.py").symlink_to(secret)

    covered, documents, _skipped = partition_repo_files(repo)

    indexed = {p.name for p in covered} | {p.name for p in documents}
    assert "real.py" in indexed
    assert "creds.py" not in indexed, "symlink was followed into the manifest"


@pytest.fixture
def llm_key_set(monkeypatch):
    """The document half of a repo partition is only emitted with an LLM key."""
    from types import SimpleNamespace

    import cognee.infrastructure.llm.config as llm_config_module

    monkeypatch.setattr(
        llm_config_module, "get_llm_config", lambda: SimpleNamespace(llm_api_key="sk-set")
    )


@pytest.mark.asyncio
async def test_repository_url_is_cloned_and_resolved_like_a_project(
    tmp_path, monkeypatch, llm_key_set
):
    """A GitHub URL in add() is a code project, not a web page: it is cloned and
    then partitioned exactly like a local project directory."""
    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.tasks.ingestion.data_item import DataItem
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    clone = tmp_path / "github.com-org-repo"
    clone.mkdir()
    _make_repo(clone)
    cloned_specs = []

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        cloned_specs.append((spec, branch))
        return clone

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)

    resolved = await resolve_data_directories(
        ["https://github.com/org/repo?tab=readme-ov-file", "plain text note"], branch="dev"
    )

    # The clone gets the normalised URL, not the browser one, and the branch asked for.
    assert cloned_specs == [("https://github.com/org/repo", "dev")]
    manifest_items = [
        item for item in resolved if isinstance(item, DataItem) and not item.cognee_path
    ]
    assert len(manifest_items) == 1
    manifest = manifest_items[0]
    assert manifest.system_metadata["source"] == "code_repo"
    assert manifest.system_metadata["repo_path"] == str(clone)
    assert manifest.system_metadata["repo_url"] == "https://github.com/org/repo"
    assert manifest.system_metadata["file_count"] == 3
    # The repo's documents ride along individually, as cognee-produced paths
    # the server-path gate does not apply to; unrelated items pass through.
    document_items = [
        item.data for item in resolved if isinstance(item, DataItem) and item.cognee_path
    ]
    assert {Path(item).name for item in document_items} == {"README.md", "notes.txt"}
    assert "plain text note" in resolved


@pytest.mark.asyncio
async def test_repository_url_credentials_are_redacted_from_the_manifest(
    tmp_path, monkeypatch, llm_key_set
):
    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.tasks.ingestion.data_item import DataItem
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    clone = _make_repo(tmp_path)
    cloned_specs = []

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        cloned_specs.append(spec)
        return clone

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)

    resolved = await resolve_data_directories(["https://x-access-token:tok@github.com/org/repo"])

    # The token reaches git and nothing else.
    assert cloned_specs == ["https://x-access-token:tok@github.com/org/repo"]
    manifest = next(item for item in resolved if isinstance(item, DataItem))
    assert manifest.system_metadata["repo_url"] == "https://github.com/org/repo"
    assert "tok" not in json.dumps(manifest.system_metadata)


@pytest.mark.asyncio
async def test_a_repository_url_keeps_one_data_row_whatever_the_branch(tmp_path, monkeypatch):
    """Each branch is cloned into its own directory, but a dataset keeps one row per URL,
    keyed as every URL row was before branches existed, so existing rows keep their ids."""
    from unittest.mock import AsyncMock, Mock
    from uuid import uuid4

    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.tasks.code_graph.resolve_repo import clone_dir

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        directory = tmp_path / (branch or "default")
        directory.mkdir()
        return _make_repo(directory)

    keys = []

    async def record_key(identifier, user, dataset_id=None):
        keys.append(identifier)
        return uuid4()

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods.get_unique_data_id"),
        "get_unique_data_id",
        record_key,
    )
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods"),
        "reset_data_pipeline_status",
        AsyncMock(),
    )

    for branch in (None, "dev"):
        await code_repo_module.resolve_code_repository_url(
            "https://github.com/org/repo", user=Mock(), dataset_id=uuid4(), branch=branch
        )

    assert keys == [f"code_repo:{clone_dir('https://github.com/org/repo')}"] * 2


@pytest.mark.asyncio
async def test_forge_page_urls_pass_through_to_the_web_page_path(monkeypatch):
    """A link into a repository (blob, issue, ...) is a page: no clone is attempted."""
    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    async def refuse(*_args, **_kwargs):
        raise AssertionError("a page URL must not be cloned")

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", refuse)
    urls = [
        "https://github.com/org/repo/blob/main/README.md",
        "https://gitlab.com/group/repo/-/issues/1",
        "https://example.com/article",
    ]

    assert await resolve_data_directories(urls) == urls


@pytest.mark.asyncio
async def test_resolve_code_repository_url_rejects_non_repository_specs():
    from cognee.tasks.code_graph.code_repo import resolve_code_repository_url

    with pytest.raises(ValueError, match="not a repository URL"):
        await resolve_code_repository_url("https://github.com/org/repo/blob/main/README.md")


@pytest.mark.asyncio
async def test_a_repository_url_clones_with_the_credentials_and_leaves_out_documents(
    tmp_path, monkeypatch
):
    import cognee.tasks.code_graph.code_repo as code_repo_module

    clone = _make_repo(tmp_path)
    seen = {}

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        seen.update(spec=spec, credentials=credentials, branch=branch)
        return clone

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)
    manifest, documents, _skipped = await code_repo_module.resolve_code_repository_url(
        "https://github.com/org/repo.git",
        credentials="tok",
        include_documents=False,
        branch="dev",
    )

    assert seen == {
        "spec": "https://github.com/org/repo.git",
        "credentials": "tok",
        "branch": "dev",
    }
    assert documents == []
    assert manifest.system_metadata["repo_url"] == "https://github.com/org/repo.git"
    assert "tok" not in str(manifest.system_metadata)


@pytest.mark.asyncio
async def test_resolving_a_repository_url_passes_the_options_to_the_clone(
    tmp_path, monkeypatch, llm_key_set
):
    """The token reaches the clone, and include_documents=False leaves the docs out."""
    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    clone = _make_repo(tmp_path)
    seen = []

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        seen.append(credentials)
        return clone

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)

    resolved = await resolve_data_directories(
        ["https://github.com/org/repo"], credentials="tok", include_documents=False
    )

    assert seen == ["tok"]
    assert not [item for item in resolved if isinstance(item, str)]


@pytest.mark.asyncio
async def test_resolving_a_local_project_honours_include_documents(tmp_path, llm_key_set):
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    project = _make_repo(tmp_path)

    resolved = await resolve_data_directories([str(project)], include_documents=False)

    assert not [item for item in resolved if isinstance(item, str)]


@pytest.mark.asyncio
async def test_a_repository_url_is_cloned_outside_the_dataset_lock_and_stamped_under_it(
    tmp_path, monkeypatch
):
    """The clone must not block the dataset's other runs; the stamp reset is a
    read-modify-write of the row, which only the dataset lock protects."""
    from unittest.mock import AsyncMock, Mock
    from uuid import uuid4

    import cognee.tasks.code_graph.code_repo as code_repo_module
    from cognee.infrastructure.locks import held_datasets

    dataset_id = uuid4()
    held = {}

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        held["clone"] = dataset_id in held_datasets.get()
        return _make_repo(tmp_path)

    async def fake_reset(*_args, **_kwargs):
        held["reset"] = dataset_id in held_datasets.get()

    monkeypatch.setattr(code_repo_module, "resolve_repo_source", fake_resolve_repo_source)
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods"),
        "reset_data_pipeline_status",
        fake_reset,
    )
    monkeypatch.setattr(
        importlib.import_module("cognee.modules.data.methods.get_unique_data_id"),
        "get_unique_data_id",
        AsyncMock(return_value=uuid4()),
    )

    await code_repo_module.resolve_code_repository_url(
        "https://github.com/org/repo", user=Mock(), dataset_id=dataset_id
    )

    assert held == {"clone": False, "reset": True}
