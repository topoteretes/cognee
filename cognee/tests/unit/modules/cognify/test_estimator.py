"""Dry-run estimator: stage math, pipeline-faithful skips, and input routing.

The estimator must never make LLM calls, so everything here runs offline; the
tokenizer/prompt/config seams are monkeypatched where the arithmetic is under
test, and input routing (paths vs raw text vs rejected inputs) is exercised
against the real functions.
"""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import BaseModel

from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.cognify import estimator


class _FakeTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(str(text).split())


class _TinyGraph(BaseModel):
    entity: str


class _TinySummary(BaseModel):
    summary: str


class _AsyncUpload:
    def __init__(self, filename: str, payload: bytes):
        self.filename = filename
        self._payload = payload

    async def read(self):
        return self._payload


class _FakeChunker:
    def __init__(self, document, get_text, max_chunk_size):
        self.get_text = get_text

    async def read(self):
        async for text in self.get_text():
            yield SimpleNamespace(text=text)


@pytest.fixture
def offline_estimator(monkeypatch):
    monkeypatch.setattr(estimator, "get_llm_tokenizer", lambda: _FakeTokenizer())
    monkeypatch.setattr(
        estimator,
        "get_llm_config",
        lambda: SimpleNamespace(llm_model="gpt-4o-mini", graph_prompt_path="unused.txt"),
    )
    monkeypatch.setattr(estimator, "_graph_prompt", lambda custom_prompt: "extract graph")
    monkeypatch.setattr(estimator, "read_query_prompt", lambda name: "summarize chunk")
    monkeypatch.setattr(
        estimator,
        "get_cognify_config",
        lambda: SimpleNamespace(summarization_model=_TinySummary, summary_method="llm"),
    )


# --------------------------------------------------------------------------- #
# Stage math
# --------------------------------------------------------------------------- #
def test_summaries_from_extraction_report_zero_chunk_summarization(offline_estimator):
    estimate = estimator.estimate_chunks(
        [SimpleNamespace(text="alpha beta gamma")],
        operation="cognify",
        graph_model=_TinyGraph,
        summary_method="from_extraction",
    )

    summary = next(stage for stage in estimate.stages if stage.name == "chunk_summarization")
    assert summary.calls == 0
    assert summary.input_tokens == 0
    assert summary.output_tokens == 0


def test_estimate_chunks_reports_stage_tokens_and_cost(offline_estimator, monkeypatch):
    monkeypatch.setattr(
        estimator,
        "estimate_cost_usd",
        lambda model, tokens_in, tokens_out: (tokens_in + tokens_out) / 1_000_000,
    )

    estimate = estimator.estimate_chunks(
        [SimpleNamespace(text="alpha beta gamma"), SimpleNamespace(text="delta epsilon")],
        operation="remember",
        graph_model=_TinyGraph,
    )

    payload = estimate.to_dict()
    assert payload["dry_run"] is True
    assert payload["operation"] == "remember"
    assert payload["chunks"] == 2
    assert payload["chunk_tokens"] == 5
    assert [stage["name"] for stage in payload["stages"]] == [
        "structured_graph_extraction",
        "chunk_summarization",
    ]
    assert all(stage["calls"] == 2 for stage in payload["stages"])
    assert payload["input_tokens"] > payload["chunk_tokens"]
    assert payload["output_tokens"] > 0
    assert payload["estimated_cost_usd"] > 0
    assert "Dry-run token estimate" in str(estimate)


def test_estimate_chunks_warns_when_model_has_no_pricing(offline_estimator, monkeypatch):
    monkeypatch.setattr(estimator, "estimate_cost_usd", lambda model, tokens_in, tokens_out: 0.0)

    estimate = estimator.estimate_chunks(
        [SimpleNamespace(text="alpha beta")], operation="remember", graph_model=_TinyGraph
    )

    assert estimate.estimated_cost_usd == 0.0
    assert any("no pricing entry" in warning for warning in estimate.warnings)


@pytest.mark.parametrize(
    "model,expected",
    [
        ("openai/gpt-5-mini", True),
        ("gpt-5", True),
        ("gpt-5-nano", True),
        ("gpt-5.4", True),
        ("openai/gpt-6-luna", True),
        ("gpt-6.1-terra", True),
        ("o1", True),
        ("o3-mini", True),
        ("openai/o4-mini", True),
        ("gpt-4o", False),
        ("gpt-4o-mini", False),
        ("gpt-4.1", False),
        ("anthropic/claude-opus-4-5", False),
        ("gemini-2.5-pro", False),
    ],
)
def test_is_reasoning_model(model, expected):
    assert estimator._is_reasoning_model(model) is expected


def test_reasoning_model_scales_output_and_warns(offline_estimator, monkeypatch):
    # gpt-5/o-series bill hidden reasoning tokens as output; the estimator scales
    # the visible-output heuristics by REASONING_OUTPUT_MULTIPLIER and warns.
    chunks = [SimpleNamespace(text="alpha beta gamma delta")]

    baseline = estimator.estimate_chunks(chunks, operation="cognify", graph_model=_TinyGraph)

    monkeypatch.setattr(
        estimator,
        "get_llm_config",
        lambda: SimpleNamespace(llm_model="openai/gpt-5-mini", graph_prompt_path="unused.txt"),
    )
    reasoning = estimator.estimate_chunks(chunks, operation="cognify", graph_model=_TinyGraph)

    assert reasoning.input_tokens == baseline.input_tokens
    assert reasoning.output_tokens == baseline.output_tokens * estimator.REASONING_OUTPUT_MULTIPLIER
    assert any("reasoning model" in w for w in reasoning.warnings)
    assert not any("reasoning model" in w for w in baseline.warnings)


def test_estimate_chunks_reports_skipped_dlt_chunks(offline_estimator):
    estimate = estimator.estimate_chunks(
        [SimpleNamespace(text="normal text")],
        operation="cognify",
        graph_model=_TinyGraph,
        skipped_dlt_chunks=1,
    )

    payload = estimate.to_dict()
    assert payload["chunks"] == 1
    assert payload["skipped_items"] == 1
    assert all(stage["calls"] == 1 for stage in payload["stages"])
    assert any("DLT row" in warning for warning in payload["warnings"])


@pytest.mark.asyncio
async def test_dlt_items_are_routed_out_before_any_read(offline_estimator):
    """DLT items contribute zero LLM cost and are NEVER opened.

    The manifest's raw_data_location points nowhere — if the estimator tried
    document.read() on it, this test would explode. Chunk counts come from
    system_metadata["row_count"] via the same routing policy execution uses.
    """
    manifest_item = SimpleNamespace(
        system_metadata={"source": "dlt_source", "row_count": 42},
        extension=None,
        raw_data_location="does-not-exist://manifest.json",
    )
    chunks, skipped, skipped_dlt, skipped_code = await estimator._chunks_from_data_items(
        [manifest_item], chunker=TextChunker, chunk_size=512
    )

    assert chunks == []
    assert skipped == 0
    assert skipped_dlt == 42  # manifest row_count, never read from disk
    assert skipped_code == 0


@pytest.mark.asyncio
async def test_manifest_without_row_count_warns_and_counts_zero(offline_estimator):
    manifest_item = SimpleNamespace(
        id="manifest-1",
        system_metadata={"source": "dlt_source"},
        extension=None,
        raw_data_location="does-not-exist://manifest.json",
    )

    chunks, skipped, skipped_dlt, skipped_code = await estimator._chunks_from_data_items(
        [manifest_item], chunker=TextChunker, chunk_size=512
    )

    assert chunks == [] and skipped == 0 and skipped_dlt == 0 and skipped_code == 0


@pytest.mark.asyncio
async def test_code_items_are_routed_out_before_any_read(offline_estimator):
    """Code files contribute zero LLM cost and are NEVER opened.

    Their raw_data_location points nowhere — if the estimator tried
    document.read() on one, this test would explode. Same routing policy
    as execution: system_metadata.source == "code" -> the code route.
    """
    code_item = SimpleNamespace(
        system_metadata={"source": "code"},
        extension="txt",
        raw_data_location="does-not-exist://module.py",
    )

    chunks, skipped, skipped_dlt, skipped_code = await estimator._chunks_from_data_items(
        [code_item], chunker=TextChunker, chunk_size=512
    )

    assert chunks == []
    assert skipped == 0
    assert skipped_dlt == 0
    assert skipped_code == 1


@pytest.mark.asyncio
async def test_each_data_item_is_cut_by_the_chunker_its_type_names(tmp_path, monkeypatch):
    """A dry run cuts each document with the chunker cognify would use for it."""
    from cognee.infrastructure.files.utils.local_path_safety import ALLOWED_LOCAL_FILE_ROOTS_ENV
    from cognee.modules.chunking import chunker_registry
    from cognee.modules.chunking.chunker_registry import register_chunker
    from cognee.modules.cognify.config import get_cognify_config

    class HeadingChunker(TextChunker):
        chunker_id = "heading_chunker_estimator_test"

    monkeypatch.setattr(chunker_registry, "registered_chunkers", {"TextChunker": TextChunker})
    monkeypatch.setattr(chunker_registry, "chunkers_by_type", {})
    monkeypatch.delenv("DEFAULT_CHUNKER", raising=False)
    monkeypatch.delenv("CHUNKER_BY_TYPE", raising=False)
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(tmp_path))
    get_cognify_config.cache_clear()
    register_chunker("HeadingChunker", HeadingChunker, for_types=["text/markdown"])

    def data_item(name: str, extension: str, original_mime_type: str):
        path = tmp_path / f"{name}.{extension}"
        path.write_text(f"# {name}\n\nRun by Adaeze Wren.\n", encoding="utf-8")
        return SimpleNamespace(
            id=uuid4(),
            name=name,
            extension=extension,
            raw_data_location=str(path),
            mime_type="text/plain",
            original_mime_type=original_mime_type,
            external_metadata={},
            importance_weight=None,
            system_metadata={},
        )

    try:
        chunks, *_ = await estimator._chunks_from_data_items(
            [data_item("handbook", "md", "text/markdown"), data_item("notes", "txt", "text/plain")],
            chunker=TextChunker,
            chunk_size=512,
        )
    finally:
        get_cognify_config.cache_clear()

    ids: dict[str, set[str]] = {}
    for chunk in chunks:
        ids.setdefault(chunk.is_part_of.name, set()).add(chunk.chunker_id)
    assert ids == {"handbook": {HeadingChunker.chunker_id}, "notes": {TextChunker.chunker_id}}


def test_estimate_chunks_reports_skipped_code_items(offline_estimator):
    estimate = estimator.estimate_chunks(
        [SimpleNamespace(text="normal text")],
        operation="cognify",
        graph_model=_TinyGraph,
        skipped_code_items=2,
    )

    payload = estimate.to_dict()
    assert payload["chunks"] == 1
    assert payload["skipped_items"] == 2
    assert any("code file" in warning for warning in payload["warnings"])


# --------------------------------------------------------------------------- #
# Input routing: raw text vs local files vs loudly rejected inputs
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_long_raw_text_is_not_treated_as_a_filesystem_path():
    raw_text = "hello " * 5000

    assert await estimator._input_to_texts(raw_text) == [raw_text]


@pytest.mark.asyncio
async def test_text_file_path_is_read(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("stored text")

    assert await estimator._input_to_texts(str(file_path)) == ["stored text"]


@pytest.mark.asyncio
async def test_file_uri_resolves_to_the_local_file(tmp_path):
    file_path = tmp_path / "notes.txt"
    file_path.write_text("stored text")

    assert await estimator._input_to_texts(file_path.as_uri()) == ["stored text"]


@pytest.mark.asyncio
async def test_code_file_counts_as_text_like(tmp_path):
    file_path = tmp_path / "script.py"
    file_path.write_text("print('hi')")

    assert await estimator._input_to_texts(str(file_path)) == ["print('hi')"]


@pytest.mark.asyncio
async def test_async_upload_is_read_without_llm_calls():
    upload = _AsyncUpload("notes.txt", b"uploaded text")

    assert await estimator._input_to_texts([upload]) == ["uploaded text"]


@pytest.mark.asyncio
async def test_data_item_recurses_into_wrapped_payload():
    # DataItem is a documented remember() input; a wrapped URL must be rejected,
    # not estimated as the repr string.
    from cognee.tasks.ingestion.data_item import DataItem

    assert await estimator._input_to_texts(DataItem(data="plain text")) == ["plain text"]
    with pytest.raises(ValueError, match="local text inputs only"):
        await estimator._input_to_texts(DataItem(data="https://example.com/page"))


@pytest.mark.asyncio
async def test_trailing_newline_url_is_still_rejected():
    with pytest.raises(ValueError, match="local text inputs only"):
        await estimator._input_to_texts("https://example.com/page\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["https://example.com/doc.html", "s3://bucket/key.txt"])
async def test_remote_urls_are_rejected_not_silently_mispriced(url):
    with pytest.raises(ValueError, match="local text inputs only"):
        await estimator._input_to_texts(url)


@pytest.mark.asyncio
async def test_directories_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="directory inputs"):
        await estimator._input_to_texts(str(tmp_path))


@pytest.mark.asyncio
async def test_missing_absolute_path_is_raw_text():
    # A "/"-prefixed string that is not an existing file is ingested as text by
    # a real run (see #3887), so dry_run must price it as text, not reject it.
    assert await estimator._input_to_texts("/no/such/file.txt") == ["/no/such/file.txt"]


@pytest.mark.asyncio
async def test_local_paths_are_rejected_when_gate_disabled(
    offline_estimator, tmp_path, monkeypatch
):
    # ACCEPT_LOCAL_FILE_PATH=false must gate dry_run exactly like real ingestion.
    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.tasks.ingestion.save_data_item_to_storage import settings

    monkeypatch.setattr(settings, "accept_local_file_path", False)
    monkeypatch.chdir(tmp_path)
    file_path = tmp_path / "notes.txt"
    file_path.write_text("stored text")

    async def estimate(data):
        return await estimator.estimate_remember_dry_run(data, chunker=_FakeChunker, chunk_size=128)

    # The real run's refusal, decided by shape: nothing is looked up, so a
    # missing path is refused just like an existing one.
    for path in (file_path.as_uri(), str(file_path), "/no/such/file.txt", "./notes.txt"):
        with pytest.raises(IngestionError, match="not accepted"):
            await estimate(path)
    # A bare name cannot be told from a word: text, though notes.txt exists here.
    assert (await estimate("notes.txt")).chunks == 1


@pytest.mark.asyncio
async def test_unsupported_upload_extension_is_rejected():
    upload = _AsyncUpload("image.png", b"not text")

    with pytest.raises(ValueError, match="text-like"):
        await estimator._input_to_texts(upload)


def test_unsupported_file_path_extension_is_rejected(tmp_path):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"not text")

    with pytest.raises(ValueError, match="text-like"):
        estimator._read_text_path(image_path, str(image_path))


# --------------------------------------------------------------------------- #
# End-to-end remember estimate through the chunker, no LLM calls
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_cognify_dry_run_does_not_create_missing_datasets(monkeypatch):
    # A dry run resolves datasets read-only: a name with no existing dataset
    # must fail loudly rather than create one (contrast the real run).
    created = []

    async def _fake_get_default_user():
        return SimpleNamespace(id="user-1")

    async def _fake_get_authorized_existing_datasets(datasets, permission, user):
        assert permission == "read"
        return []

    monkeypatch.setattr(estimator, "get_default_user", _fake_get_default_user)
    monkeypatch.setattr(
        estimator, "get_authorized_existing_datasets", _fake_get_authorized_existing_datasets
    )

    with pytest.raises(estimator.DatasetNotFoundError):
        await estimator.estimate_cognify_dry_run(
            ["typo-dataset"], chunker=TextChunker, chunk_size=128
        )

    assert created == []


@pytest.mark.asyncio
async def test_estimate_remember_dry_run_uses_chunker_without_llm_calls(offline_estimator):
    estimate = await estimator.estimate_remember_dry_run(
        "alpha beta",
        chunker=_FakeChunker,
        chunk_size=128,
        graph_model=_TinyGraph,
    )

    assert estimate.operation == "remember"
    assert estimate.chunks == 1
    assert estimate.input_tokens > 0
    assert estimate.total_tokens == estimate.input_tokens + estimate.output_tokens
