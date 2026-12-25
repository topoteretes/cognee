"""The chunk task's temporal hint pass is opt-out: the indexing pipeline skips it."""

import asyncio
import importlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cognee.modules.engine.utils.temporal_hints import document_temporal_hints

task_module = importlib.import_module("cognee.tasks.documents.extract_chunks_from_documents")


class _Chunk:
    def __init__(self, text: str):
        self.text = text
        self.chunk_size = 3
        self.belongs_to_set = None
        self._temporal_hints = None
        self.chunker_id = None


class _Document:
    id = "doc-1"
    belongs_to_set = ["set-a"]

    async def read(self, chunker_cls, max_chunk_size):
        yield _Chunk("Pierre left Moscow in 1812.")
        yield _Chunk("He returned the following spring.")


class _Chunker:
    def read(self):  # pragma: no cover - only its presence is checked
        pass


@pytest.mark.asyncio
async def test_hints_are_attached_by_default(monkeypatch):
    monkeypatch.setattr(task_module, "update_document_token_count", AsyncMock())
    monkeypatch.setattr(
        task_module, "next_chunk_hints", lambda text, state: ("hint for " + text, state)
    )

    chunks = [
        chunk
        async for chunk in task_module.extract_chunks_from_documents(
            [_Document()], max_chunk_size=10, chunker=_Chunker
        )
    ]

    assert [chunk._temporal_hints for chunk in chunks] == [
        "hint for Pierre left Moscow in 1812.",
        "hint for He returned the following spring.",
    ]


@pytest.mark.asyncio
async def test_streamed_hints_equal_the_batch_hints_over_the_same_texts(monkeypatch):
    """update() recomputes hints with the batch function and re-extracts chunks whose
    hints differ, so the chunker's streamed hints must be the same values."""
    monkeypatch.setattr(task_module, "update_document_token_count", AsyncMock())

    chunks = [
        chunk
        async for chunk in task_module.extract_chunks_from_documents(
            [_Document()], max_chunk_size=10, chunker=_Chunker
        )
    ]

    assert [chunk._temporal_hints for chunk in chunks] == document_temporal_hints(
        [chunk.text for chunk in chunks]
    )
    assert chunks[1]._temporal_hints.year_context[0].startswith("- 1812:")


@pytest.mark.asyncio
async def test_indexing_run_skips_the_hint_pass(monkeypatch):
    """The indexing pipeline only stores and embeds chunks; the hints are never
    persisted and extraction recomputes them, so the dateparser pass is skipped."""
    monkeypatch.setattr(task_module, "update_document_token_count", AsyncMock())

    def forbidden(text, state):
        raise AssertionError("next_chunk_hints must not run when temporal_hints is off")

    monkeypatch.setattr(task_module, "next_chunk_hints", forbidden)

    chunks = [
        chunk
        async for chunk in task_module.extract_chunks_from_documents(
            [_Document()], max_chunk_size=10, chunker=_Chunker, temporal_hints=False
        )
    ]

    assert len(chunks) == 2
    assert all(chunk._temporal_hints is None for chunk in chunks)
    assert all(chunk.belongs_to_set == ["set-a"] for chunk in chunks)


@pytest.mark.asyncio
async def test_indexing_task_list_turns_the_hints_off():
    cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
    tasks = await cognify_module.get_indexing_tasks(chunk_size=512)

    chunk_task = tasks[1]
    assert chunk_task.executable is task_module.extract_chunks_from_documents
    assert chunk_task.default_params["kwargs"]["temporal_hints"] is False


@pytest.mark.asyncio
async def test_hint_pass_runs_off_the_event_loop(monkeypatch):
    """dateparser is CPU-bound for seconds per document, so it must not hold the loop.

    The fake next_chunk_hints blocks until the loop has run again; called on the
    loop thread that could never happen and the wait times out. The hint state
    still travels from one chunk to the next.
    """
    monkeypatch.setattr(task_module, "update_document_token_count", AsyncMock())
    loop_ran = threading.Event()
    hint_threads = []

    def blocking_next_chunk_hints(text, state):
        hint_threads.append(threading.current_thread())
        assert loop_ran.wait(timeout=5), "next_chunk_hints held the event loop"
        seen = 0 if isinstance(state, task_module.DocumentHintState) else state
        return f"hint {seen}", seen + 1

    monkeypatch.setattr(task_module, "next_chunk_hints", blocking_next_chunk_hints)

    async def collect():
        return [
            chunk
            async for chunk in task_module.extract_chunks_from_documents(
                [_Document()], max_chunk_size=10, chunker=_Chunker
            )
        ]

    reading = asyncio.create_task(collect())
    await asyncio.sleep(0)  # the task starts and hands the first hint pass to a worker
    loop_ran.set()
    chunks = await reading

    assert [chunk._temporal_hints for chunk in chunks] == ["hint 0", "hint 1"]
    assert len(hint_threads) == 2
    assert all(thread is not threading.current_thread() for thread in hint_threads)
