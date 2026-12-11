"""S3 code-project prefixes resolve through the repo pipeline; other s3:// paths don't.

An ``s3://`` prefix whose root carries a project marker is a code project like a
local directory is: it is materialized under the repos root (where git clones
land) and resolved like one — a single repo manifest item plus the repo's
documents. Without a root marker, top-level subdirectories are checked one
level down. Prefixes with no project at either depth and single objects keep
the per-object ``s3://`` behavior.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

pytestmark = pytest.mark.asyncio


class FakeS3FileSystem:
    """Stands in for ``s3fs.S3FileSystem`` over files staged in a temp directory.

    Keys are bucket-relative (``repo/pyproject.toml``); ``glob``/``ls`` return
    them scheme-less as s3fs does, ``get`` records and copies the staged bytes
    to the requested local paths.
    """

    def __init__(self, bucket: str, source_root: Path, keys: list[str]):
        self.bucket = bucket
        self.source_root = source_root
        self.keys = keys
        self.downloaded: list[str] = []

    def glob(self, pattern: str) -> list[str]:
        # pattern: "s3://bucket/prefix/**" or "s3://bucket/prefix/file.py/**"
        prefix_key = pattern.split("**", 1)[0].rstrip("/")[len("s3://"):]
        _bucket, _, rel = prefix_key.partition("/")
        match = f"{rel.strip('/')}/" if rel.strip("/") else ""
        return [f"{self.bucket}/{key}" for key in self.keys if key.startswith(match)]

    def ls(self, item: str) -> list[str]:
        return [item[len("s3://"):]]  # a single object lookup

    def isdir(self, key: str) -> bool:
        return False  # only file keys appear in glob/ls results here

    def get(self, remote_paths, local_paths) -> None:
        assert len(remote_paths) == len(local_paths)
        self.downloaded = list(remote_paths)
        for remote, local in zip(remote_paths, local_paths):
            source = self.source_root / remote[len(f"s3://{self.bucket}/"):]
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            Path(local).write_bytes(source.read_bytes())


@pytest.fixture
def s3_pipeline(monkeypatch, tmp_path):
    """Credentials, the local-path gate, an isolated repos root, and an LLM key
    (documents are excluded without one), so the s3 branch runs hermetically.

    ``get_s3_config`` is module-imported and lru_cache'd, so the reference in
    resolve_data_directories is patched directly; the deferred ``import s3fs``
    there picks up the patched module attribute.
    """
    s3fs = pytest.importorskip("s3fs")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")

    # importlib, not ``import ... as``: the package __init__ re-exports the
    # same-named function, which would shadow the module in the binding.
    import importlib

    resolve_module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")

    monkeypatch.setattr(
        resolve_module,
        "get_s3_config",
        lambda: SimpleNamespace(
            aws_access_key_id="testing", aws_secret_access_key="testing", aws_session_token=None
        ),
    )
    repos_root = tmp_path / "repos"
    monkeypatch.setattr(
        "cognee.base_config.get_base_config",
        lambda: SimpleNamespace(repos_root_directory=str(repos_root)),
    )
    monkeypatch.setattr(
        "cognee.infrastructure.llm.config.get_llm_config",
        lambda: SimpleNamespace(llm_api_key="testing"),
    )

    def install(filesystem) -> Path:
        monkeypatch.setattr(s3fs, "S3FileSystem", lambda **kwargs: filesystem)
        return repos_root

    return install


async def test_s3_code_project_prefix_resolves_like_a_local_project(s3_pipeline, tmp_path):
    src = tmp_path / "src"
    repo = src / "repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    (repo / "main.py").write_text("def main():\n    pass\n")
    (repo / "README.md").write_text("# demo\n")

    repos_root = s3_pipeline(
        FakeS3FileSystem(
            bucket="bucket",
            source_root=src,
            keys=["repo/pyproject.toml", "repo/main.py", "repo/README.md"],
        )
    )

    resolved = await resolve_data_directories(["s3://bucket/repo"])

    # One repo-level manifest item plus the repo's documents — the same shape
    # a local code project directory or a cloned repository resolves to.
    manifest, *documents = resolved
    assert isinstance(manifest, DataItem)
    assert manifest.label == "code_repo:repo"
    assert manifest.system_metadata["source"] == "code_repo"
    repo_dir = Path(manifest.system_metadata["repo_path"])
    assert repo_dir == repos_root / "s3" / "_shared" / "bucket" / "repo"
    # The prefix was materialized there, with its tree structure intact.
    assert (repo_dir / "pyproject.toml").is_file()
    assert (repo_dir / "main.py").read_text() == "def main():\n    pass\n"
    # Documents flow as individual items, like the local-project branch.
    assert [Path(item.data).name for item in documents] == ["README.md"]


async def test_s3_prefix_without_a_marker_keeps_flat_behavior(s3_pipeline):
    s3_pipeline(
        FakeS3FileSystem(
            bucket="bucket",
            source_root=Path("."),
            keys=["docs/report.md", "docs/notes.txt"],
        )
    )

    resolved = await resolve_data_directories(["s3://bucket/docs"])

    # No project marker at the prefix root: per-object s3:// paths, as before.
    assert resolved == ["s3://bucket/docs/report.md", "s3://bucket/docs/notes.txt"]


async def test_single_s3_object_keeps_per_item_behavior(s3_pipeline):
    s3_pipeline(
        FakeS3FileSystem(bucket="bucket", source_root=Path("."), keys=["repo/main.py"])
    )

    resolved = await resolve_data_directories(["s3://bucket/repo/main.py"])

    assert resolved == ["s3://bucket/repo/main.py"]


async def test_s3_prefix_with_project_in_a_top_level_subdirectory(s3_pipeline, tmp_path):
    """The GitHub-zip layout: no marker at the prefix root, one top-level
    subdirectory is a project — it resolves as a repo, the rest stays flat."""
    src = tmp_path / "src"
    extract = src / "extract"
    repo = extract / "myrepo-main"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    (repo / "main.py").write_text("def main():\n    pass\n")
    (extract / "NOTES.md").write_text("# loose file at the prefix root\n")

    repos_root = s3_pipeline(
        FakeS3FileSystem(
            bucket="bucket",
            source_root=src,
            keys=[
                "extract/NOTES.md",
                "extract/myrepo-main/pyproject.toml",
                "extract/myrepo-main/main.py",
            ],
        )
    )

    resolved = await resolve_data_directories(["s3://bucket/extract"])

    manifest, *rest = resolved
    assert isinstance(manifest, DataItem)
    assert manifest.label == "code_repo:myrepo-main"
    assert manifest.system_metadata["source"] == "code_repo"
    repo_dir = Path(manifest.system_metadata["repo_path"])
    assert repo_dir == repos_root / "s3" / "_shared" / "bucket" / "extract" / "myrepo-main"
    assert (repo_dir / "pyproject.toml").is_file()
    # The file outside the detected project keeps the flat per-item behavior.
    assert rest == ["s3://bucket/extract/NOTES.md"]


async def test_s3_prefix_with_projects_in_several_top_level_subdirectories(s3_pipeline, tmp_path):
    src = tmp_path / "src"
    repos = src / "repos"
    for name, marker in (("repo_a", "pyproject.toml"), ("repo_b", "package.json")):
        repo = repos / name
        repo.mkdir(parents=True)
        (repo / marker).write_text("{}\n")
        (repo / f"{name}.py").write_text("x = 1\n")

    s3_pipeline(
        FakeS3FileSystem(
            bucket="bucket",
            source_root=src,
            keys=[
                "repos/repo_a/pyproject.toml",
                "repos/repo_a/repo_a.py",
                "repos/repo_b/package.json",
                "repos/repo_b/repo_b.py",
            ],
        )
    )

    resolved = await resolve_data_directories(["s3://bucket/repos"])

    # Each project subdir resolves as its own repo; nothing is left over.
    assert all(isinstance(item, DataItem) for item in resolved)
    assert [item.label for item in resolved] == ["code_repo:repo_a", "code_repo:repo_b"]
    assert {Path(item.system_metadata["repo_path"]).name for item in resolved} == {
        "repo_a",
        "repo_b",
    }


async def test_s3_code_project_working_copy_is_per_dataset(s3_pipeline, tmp_path):
    src = tmp_path / "src"
    repo = src / "repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    (repo / "main.py").write_text("def main():\n    pass\n")

    repos_root = s3_pipeline(
        FakeS3FileSystem(
            bucket="bucket",
            source_root=src,
            keys=["repo/pyproject.toml", "repo/main.py"],
        )
    )

    first = await resolve_data_directories(["s3://bucket/repo"], dataset_id="dataset-a")
    second = await resolve_data_directories(["s3://bucket/repo"], dataset_id="dataset-b")
    again = await resolve_data_directories(["s3://bucket/repo"], dataset_id="dataset-a")

    first_dir = Path(first[0].system_metadata["repo_path"])
    second_dir = Path(second[0].system_metadata["repo_path"])
    again_dir = Path(again[0].system_metadata["repo_path"])
    # Different datasets materialize their own working copies...
    assert first_dir == repos_root / "s3" / "dataset-a" / "bucket" / "repo"
    assert second_dir == repos_root / "s3" / "dataset-b" / "bucket" / "repo"
    # ...and a re-add of the same dataset reuses (refreshes) the same one.
    assert again_dir == first_dir


async def test_s3_repo_root_with_traversal_bucket_is_refused(s3_pipeline):
    s3_pipeline(
        FakeS3FileSystem(bucket="..", source_root=Path("."), keys=["x/pyproject.toml"])
    )

    with pytest.raises(ValueError, match="bucket"):
        await resolve_data_directories(["s3://../x"])


async def test_s3_materialization_skips_files_the_repo_path_would_skip(s3_pipeline, tmp_path):
    src = tmp_path / "src"
    repo = src / "repo"
    repo.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    (repo / "main.py").write_text("def main():\n    pass\n")
    (repo / "README.md").write_text("# demo\n")
    (repo / "firmware.bin").write_bytes(b"\x00\x01junk")
    (repo / ".git" / "objects" / "pack").mkdir(parents=True)
    (repo / ".git" / "objects" / "pack" / "pack-abc.pack").write_bytes(b"PACK")
    (repo / "node_modules" / "leftpad").mkdir(parents=True)
    (repo / "node_modules" / "leftpad" / "index.js").write_text("module.exports = 1\n")

    fake = FakeS3FileSystem(
        bucket="bucket",
        source_root=src,
        keys=[
            "repo/pyproject.toml",
            "repo/main.py",
            "repo/README.md",
            "repo/firmware.bin",
            "repo/.git/objects/pack/pack-abc.pack",
            "repo/node_modules/leftpad/index.js",
        ],
    )
    s3_pipeline(fake)

    resolved = await resolve_data_directories(["s3://bucket/repo"])

    repo_dir = Path(resolved[0].system_metadata["repo_path"])
    # Ingested files are on disk; hidden paths, caches, and binaries never
    # transferred at all.
    assert (repo_dir / "pyproject.toml").is_file()
    assert (repo_dir / "main.py").is_file()
    assert (repo_dir / "README.md").is_file()
    assert not (repo_dir / "firmware.bin").exists()
    assert not (repo_dir / ".git").exists()
    assert not (repo_dir / "node_modules").exists()
    assert "repo/firmware.bin" not in fake.downloaded
    assert not any(key.startswith("repo/.git/") for key in fake.downloaded)
