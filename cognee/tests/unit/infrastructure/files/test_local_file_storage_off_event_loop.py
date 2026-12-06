import asyncio
import threading

import pytest

from cognee.infrastructure.files.storage.LocalFileStorage import LocalFileStorage


@pytest.mark.asyncio
async def test_local_file_storage_runs_io_off_event_loop(tmp_path, monkeypatch):
    storage = LocalFileStorage(str(tmp_path))
    loop_thread = threading.get_ident()
    worker_threads: list[int] = []

    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func, /, *args, **kwargs):
        def wrapper(*w_args, **w_kwargs):
            worker_threads.append(threading.get_ident())
            return func(*w_args, **w_kwargs)

        return await real_to_thread(wrapper, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)

    await storage.ensure_directory_exists("nested")
    stored_uri = await storage.store("nested/hello.txt", "hello world", overwrite=True)
    assert stored_uri.endswith("hello.txt")
    assert await storage.file_exists("nested/hello.txt")
    assert await storage.is_file("nested/hello.txt")
    assert await storage.get_size("nested/hello.txt") == len(b"hello world")

    async with storage.open("nested/hello.txt", "rb") as handle:
        assert handle.read() == b"hello world"

    await storage.copy_file("nested/hello.txt", "nested/copy.txt")
    assert sorted(await storage.list_files("nested")) == ["nested/copy.txt", "nested/hello.txt"]

    await storage.remove("nested/copy.txt")
    assert not await storage.file_exists("nested/copy.txt")

    await storage.remove_all("nested")
    assert not await storage.file_exists("nested/hello.txt")

    assert len(worker_threads) >= 10
    assert all(tid != loop_thread for tid in worker_threads)
