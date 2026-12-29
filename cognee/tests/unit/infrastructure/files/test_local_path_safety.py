import os
from pathlib import Path

import pytest

from cognee.infrastructure.files.storage.LocalFileStorage import (
    LocalFileStorage,
    get_parsed_path,
)
from cognee.infrastructure.files.utils.local_path_safety import (
    ALLOWED_LOCAL_FILE_ROOTS_ENV,
    resolve_local_path,
)


def test_resolve_local_path_is_unrestricted_when_allowlist_unset(monkeypatch, tmp_path: Path):
    """The allowlist is opt-in: without COGNEE_ALLOWED_LOCAL_FILE_ROOTS any local
    path resolves, which is what lets a local server ingest a repository from
    wherever it lives on the machine."""
    monkeypatch.delenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, raising=False)
    anywhere = tmp_path / "some" / "project"
    anywhere.mkdir(parents=True)

    assert resolve_local_path(anywhere, must_exist=True) == Path(os.path.realpath(anywhere))
    with pytest.raises(FileNotFoundError):
        resolve_local_path(tmp_path / "missing", must_exist=True)


def test_empty_allowlist_value_means_unrestricted(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, "")
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")

    assert resolve_local_path(target, must_exist=True) == Path(os.path.realpath(target))


def test_resolve_local_path_rejects_outside_allowed_roots(monkeypatch, tmp_path: Path):
    allowed_root = tmp_path / "allowed"
    outside_root = tmp_path / "outside"
    allowed_root.mkdir()
    outside_root.mkdir()
    outside_file = outside_root / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed_root))

    with pytest.raises(ValueError, match="outside allowed roots"):
        resolve_local_path(outside_file, must_exist=True)


@pytest.mark.asyncio
async def test_local_file_storage_does_not_enforce_allowed_roots_on_storage_root(
    monkeypatch, tmp_path: Path
):
    # The allowlist is a user-input control enforced at ingestion entry points, not on
    # every LocalFileStorage instance (which is also used internally with trusted roots
    # and to open arbitrary user-referenced file:// paths). A storage root outside the
    # allowlist must NOT raise; missing files simply report as absent.
    allowed_root = tmp_path / "allowed"
    storage_root = tmp_path / "storage"
    allowed_root.mkdir()
    storage_root.mkdir()
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed_root))

    storage = LocalFileStorage(str(storage_root))

    assert await storage.file_exists("file.txt") is False


@pytest.mark.asyncio
async def test_local_file_storage_blocks_paths_outside_storage_root(monkeypatch, tmp_path: Path):
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(tmp_path))

    storage = LocalFileStorage(str(storage_root))

    with pytest.raises(ValueError, match="outside the configured storage root"):
        await storage.file_exists("../secret.txt")


def test_repos_root_is_always_allowed(monkeypatch, tmp_path: Path):
    """A cloned repository's documents are ingested by path, so the clones root
    must pass the allowlist even when COGNEE_ALLOWED_LOCAL_FILE_ROOTS is set."""
    from cognee.base_config import get_base_config

    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(tmp_path / "allowed"))
    repos_root = Path(get_base_config().repos_root_directory)
    readme = repos_root / "github.com-org-repo" / "README.md"

    assert resolve_local_path(readme) == Path(os.path.realpath(readme))


@pytest.mark.skipif(os.name == "nt", reason="Unix file:// host handling")
def test_get_parsed_path_rejects_non_local_file_uri_host():
    # file://server/share names a different machine; silently dropping the
    # host would act on the local /share instead.
    with pytest.raises(ValueError, match="non-local host"):
        get_parsed_path("file://server.example/share/data.txt")


@pytest.mark.skipif(os.name == "nt", reason="Unix file:// host handling")
def test_get_parsed_path_accepts_local_file_uri_hosts():
    assert get_parsed_path("file:///share/data.txt") == "/share/data.txt"
    assert get_parsed_path("file://localhost/share/data.txt") == "/share/data.txt"
    assert get_parsed_path("file://LOCALHOST/share/data.txt") == "/share/data.txt"
