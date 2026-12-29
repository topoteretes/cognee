"""``RemoteFileStorage`` maps relative paths onto ``<scheme>://<bucket>/<prefix>`` the
same way for every object store (S3, Azure Blob), checked on an in-memory filesystem."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from fsspec.implementations.memory import MemoryFileSystem

from cognee.exceptions import CogneeConfigurationError
from cognee.infrastructure.files.storage.RemoteFileStorage import RemoteFileStorage
from cognee.infrastructure.files.storage.StorageManager import StorageManager
from cognee.shared.cache import StorageAwareCache


class _ObjectStoreMemoryFS(MemoryFileSystem):
    """A private in-memory store that, like s3fs and adlfs, globs without a leading slash."""

    def glob(self, path, **kwargs):
        return [found.lstrip("/") for found in super().glob(path, **kwargs)]


class _MemoryStorage(RemoteFileStorage):
    def __init__(self, storage_path: str, scheme: str):
        self.scheme = scheme
        super().__init__(storage_path)

    def _create_filesystem(self):
        fs = _ObjectStoreMemoryFS(skip_instance_cache=True)
        # MemoryFileSystem keeps one class-wide store; give each storage its own.
        fs.store, fs.pseudo_dirs = {}, [""]
        return fs


@pytest.fixture(params=["s3", "az"])
def storage(request) -> _MemoryStorage:
    return _MemoryStorage(f"{request.param.upper()}://bucket/Root", scheme=request.param)


@pytest.mark.asyncio
async def test_store_returns_a_uri_under_the_root_and_open_reads_it(storage):
    uri = await storage.store("docs/a.bin", BytesIO(b"payload"))

    assert uri == f"{storage.scheme}://bucket/Root/docs/a.bin"
    async with storage.open("docs/a.bin", mode="rb") as file:
        assert file.read() == b"payload"


@pytest.mark.asyncio
async def test_store_keeps_an_existing_object_unless_overwrite(storage):
    await storage.store("a.txt", "first")
    await storage.store("a.txt", "second")
    async with storage.open("a.txt") as file:
        assert file.read() == "first"

    await storage.store("a.txt", "third", overwrite=True)
    async with storage.open("a.txt") as file:
        assert file.read() == "third"


@pytest.mark.asyncio
async def test_list_files_is_relative_to_the_root(storage):
    await storage.store("dir/a.txt", "a")
    await storage.store("dir/sub/b.txt", "b")

    assert await storage.list_files("dir") == ["dir/a.txt"]
    assert sorted(await storage.list_files("dir", recursive=True)) == ["dir/a.txt", "dir/sub/b.txt"]
    assert await storage.list_files("missing") == []


@pytest.mark.parametrize("root", ["bucket//Root", "bucket/./Root"])
@pytest.mark.asyncio
async def test_list_files_normalizes_configured_root(storage, root):
    storage = _MemoryStorage(f"{storage.scheme}://{root}", scheme=storage.scheme)
    await storage.store("sub/a.txt", "a")

    assert await storage.list_files("sub") == ["sub/a.txt"]
    assert await storage.list_files("", recursive=True) == ["sub/a.txt"]


@pytest.mark.asyncio
async def test_delete_cache_clears_configured_remote_prefix(storage, monkeypatch):
    manager = StorageManager(storage)
    config = SimpleNamespace(cache_root_directory=storage.storage_path)
    monkeypatch.setattr("cognee.shared.cache.get_base_config", lambda: config)
    monkeypatch.setattr("cognee.shared.cache.get_file_storage", lambda _: manager)
    cache = StorageAwareCache()

    await storage.store("nested/cached.txt", "cached")
    storage.fs.pipe_file("bucket/other/keep.txt", b"keep")

    await cache.delete_cache()

    assert not await storage.file_exists("nested/cached.txt")
    assert storage.fs.isfile("bucket/other/keep.txt")


@pytest.mark.asyncio
async def test_remove_all_deletes_only_the_given_tree(storage):
    await storage.store("gone/a.txt", "a")
    await storage.store("kept/b.txt", "b")

    await storage.remove_all("gone")
    await storage.remove("never-stored.txt")

    assert not await storage.file_exists("gone/a.txt")
    assert await storage.file_exists("kept/b.txt")


@pytest.mark.parametrize("scheme", ["s3", "az"])
@pytest.mark.asyncio
async def test_remove_all_refuses_a_whole_bucket(scheme):
    """rm on a bare bucket deletes the bucket itself (adlfs: delete_container; s3fs too)."""
    storage = _MemoryStorage(f"{scheme}://bucket", scheme=scheme)
    await storage.store("a.txt", "a")

    with pytest.raises(CogneeConfigurationError, match="whole bucket or container"):
        await storage.remove_all()

    assert await storage.file_exists("a.txt")


@pytest.mark.asyncio
async def test_filesystem_errors_pass_through_translate_error():
    class _Translating(_MemoryStorage):
        def _translate_error(self, error):
            return ValueError("clear message") if isinstance(error, PermissionError) else error

    storage = _Translating("az://bucket/root", scheme="az")
    storage.fs.exists = lambda path: (_ for _ in ()).throw(PermissionError("denied"))

    with pytest.raises(ValueError, match="clear message") as raised:
        await storage.file_exists("a.txt")
    assert isinstance(raised.value.__cause__, PermissionError)


@pytest.mark.parametrize(
    "bad_path",
    [
        "../other/secret.txt",
        "../../other-bucket/secret.txt",
        "..\\other\\secret.txt",
        "/other-bucket/secret.txt",
        "..",
    ],
)
@pytest.mark.asyncio
async def test_path_traversal_and_leading_slash_are_rejected(storage, bad_path):
    with pytest.raises(ValueError, match="outside the configured storage root"):
        await storage.file_exists(bad_path)

    with pytest.raises(ValueError, match="outside the configured storage root"):
        await storage.remove_all(bad_path)


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        ".",
        "./",
        "sub/..",
    ],
)
@pytest.mark.asyncio
async def test_remove_all_rejects_empty_or_root_resolving_paths(storage, bad_path):
    await storage.store("kept/a.txt", "a")

    with pytest.raises(ValueError, match="pass None to clear the storage root"):
        await storage.remove_all(bad_path)

    assert await storage.file_exists("kept/a.txt")


def test_encryption_scope_normalizes_remote_traversal():
    from cognee.infrastructure.files.encryption.scope import _same_or_within

    assert _same_or_within("s3://bucket/data/sub/file.txt", "s3://bucket/data") is True
    assert _same_or_within("s3://bucket/data/../../other/file.txt", "s3://bucket/data") is False
    assert _same_or_within("s3://bucket/data/file.txt", "s3://") is False
