"""MAX_CONCURRENT_CHUNKS: the chunks every pipeline run of a process holds together."""

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cognee.modules.cognify import chunk_slots as chunk_slots_module
from cognee.modules.cognify.chunk_slots import chunk_slots
from cognee.modules.cognify.config import CognifyConfig
from cognee.modules.pipelines.operations.run_tasks_base import run_tasks_base
from cognee.modules.pipelines.tasks.task import Task

chunk_task_module = importlib.import_module("cognee.tasks.documents.extract_chunks_from_documents")
cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")

USER = SimpleNamespace(id=uuid4(), tenant_id=None)


@pytest.fixture
def limit(monkeypatch):
    """``limit(n)`` sets MAX_CONCURRENT_CHUNKS for the test; its slots are dropped after it."""

    def set_limit(value: int):
        monkeypatch.setattr(
            chunk_slots_module,
            "get_cognify_config",
            lambda: CognifyConfig(_env_file=None, max_concurrent_chunks=value),
        )

    yield set_limit
    chunk_slots_module._slots_by_loop.clear()


def test_there_is_no_limit_by_default(monkeypatch):
    monkeypatch.delenv("MAX_CONCURRENT_CHUNKS", raising=False)

    assert CognifyConfig(_env_file=None).max_concurrent_chunks == 0


def test_the_limit_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_CHUNKS", "500")

    config = CognifyConfig(_env_file=None)

    assert config.max_concurrent_chunks == 500
    assert config.to_dict()["max_concurrent_chunks"] == 500


def test_a_negative_limit_is_refused(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_CHUNKS", "-1")

    with pytest.raises(ValidationError):
        CognifyConfig(_env_file=None)


@pytest.mark.asyncio
async def test_no_limit_means_no_slots(limit):
    limit(0)

    assert chunk_slots() is None


@pytest.mark.asyncio
async def test_every_caller_in_a_loop_gets_the_same_slots(limit):
    limit(3)

    slots = chunk_slots()

    assert chunk_slots() is slots
    for _ in range(3):
        assert not slots.locked()
        await slots.acquire()
    assert slots.locked()


@pytest.mark.asyncio
async def test_a_changed_limit_gets_new_slots(limit):
    limit(3)
    slots = chunk_slots()

    limit(5)

    assert chunk_slots() is not slots
    assert chunk_slots()._value == 5


def test_each_event_loop_has_its_own_slots_and_a_closed_loop_keeps_none(limit):
    limit(3)

    async def slots_and_loop():
        return chunk_slots(), asyncio.get_running_loop()

    first_slots, first_loop = asyncio.run(slots_and_loop())
    second_slots, second_loop = asyncio.run(slots_and_loop())

    assert first_slots is not second_slots
    assert [loop for loop, _, _ in chunk_slots_module._slots_by_loop.values()] == [second_loop]
    assert first_loop.is_closed()


class _Chunk:
    def __init__(self, text: str):
        self.text = text
        self.chunk_size = 3
        self.belongs_to_set = None
        self.chunker_id = None


class _Chunker:
    def read(self):  # pragma: no cover - only its presence is checked
        pass


class _Chunks:
    """Documents that count the chunks cut from them and not yet stored."""

    def __init__(self):
        self.held = 0
        self.most_held = 0
        self.stored: list[str] = []

    def document(self, name: str, chunk_count: int):
        chunks = self

        class Document:
            id = name
            belongs_to_set = None

            async def read(self, chunker_cls, max_chunk_size):
                for index in range(chunk_count):
                    chunks.held += 1
                    chunks.most_held = max(chunks.most_held, chunks.held)
                    yield _Chunk(f"{name} chunk {index}")
                    await asyncio.sleep(0)

        return Document()

    async def store(self, batch):
        await asyncio.sleep(0.001)
        self.stored.extend(chunk.text for chunk in batch)
        self.held -= len(batch)
        return batch

    async def run(self, name: str, chunk_count: int, chunks_per_batch: int):
        tasks = [
            Task(
                chunk_task_module.extract_chunks_from_documents,
                max_chunk_size=10,
                chunker=_Chunker,
                temporal_hints=False,
            ),
            Task(self.store, task_config={"batch_size": chunks_per_batch}),
        ]
        async for _ in run_tasks_base(tasks, [self.document(name, chunk_count)], user=USER):
            pass


async def _cut_and_store(document_count: int) -> _Chunks:
    chunks = _Chunks()
    await asyncio.wait_for(
        asyncio.gather(
            *[chunks.run(f"document {index}", 40, 16) for index in range(document_count)]
        ),
        timeout=60,
    )
    return chunks


@pytest.mark.asyncio
async def test_the_chunk_task_holds_no_more_chunks_than_the_limit(limit, monkeypatch):
    monkeypatch.setattr(chunk_task_module, "update_document_token_count", AsyncMock())
    limit(0)
    unlimited = await _cut_and_store(document_count=6)
    limit(10)

    limited = await _cut_and_store(document_count=6)

    # Without a limit each document holds a batch of its own.
    assert unlimited.most_held > 5 * 16
    assert limited.most_held == 10
    # The same chunks, and each document's in the order they were cut.
    assert sorted(limited.stored) == sorted(unlimited.stored)
    for index in range(6):
        of_document = [text for text in limited.stored if text.startswith(f"document {index} ")]
        assert of_document == [f"document {index} chunk {chunk}" for chunk in range(40)]
    assert chunk_slots()._value == 10


@pytest.mark.asyncio
async def test_every_task_list_that_chunks_is_bounded_by_the_chunk_slots():
    ontology = {"ontology_config": {"ontology_resolver": None, "authoritative_sources": None}}
    task_lists = [
        await cognify_module.get_default_tasks(chunk_size=512),
        await cognify_module.get_indexing_tasks(chunk_size=512),
        await cognify_module.get_dlt_tasks(chunk_size=512, config=ontology),
    ]

    for tasks in task_lists:
        (chunking,) = [
            task for task in tasks if task.executable.__name__ == "extract_chunks_from_documents"
        ]
        assert chunking.executable.__result_slots__ is chunk_slots
