"""repo_clone_lock serializes the callers of one clone directory and no others."""

import asyncio

import pytest

from cognee.infrastructure.locks import repo_clone_lock


async def _hold(directory, events, name):
    async with repo_clone_lock(directory):
        events.append(f"{name}:start")
        await asyncio.sleep(0.02)
        events.append(f"{name}:end")


@pytest.mark.asyncio
async def test_callers_of_one_clone_take_turns(tmp_path):
    events = []

    await asyncio.gather(
        _hold(tmp_path / "clone", events, "a"), _hold(tmp_path / "clone", events, "b")
    )

    assert events in (
        ["a:start", "a:end", "b:start", "b:end"],
        ["b:start", "b:end", "a:start", "a:end"],
    )


@pytest.mark.asyncio
async def test_two_spellings_of_one_directory_share_the_lock(tmp_path):
    (tmp_path / "clones").mkdir()
    events = []

    await asyncio.gather(
        _hold(tmp_path / "clones" / "repo", events, "a"),
        _hold(str(tmp_path / "clones" / ".." / "clones" / "repo"), events, "b"),
    )

    assert events[1].endswith(":end")


@pytest.mark.asyncio
async def test_another_clone_is_never_held_up(tmp_path):
    release = asyncio.Event()

    async def holder():
        async with repo_clone_lock(tmp_path / "held"):
            await release.wait()

    task = asyncio.create_task(holder())
    await asyncio.sleep(0)

    async def other():
        async with repo_clone_lock(tmp_path / "other"):
            pass

    await asyncio.wait_for(other(), timeout=1)

    release.set()
    await task
