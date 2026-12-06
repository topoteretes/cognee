import builtins
import importlib
import sys
import threading
from types import SimpleNamespace

import pytest

from cognee.infrastructure.loaders.core.audio_loader import AudioLoader
from cognee.infrastructure.loaders.core.code_loader import CodeLoader
from cognee.infrastructure.loaders.core.csv_loader import CsvLoader
from cognee.infrastructure.loaders.core.image_loader import ImageLoader
from cognee.infrastructure.loaders.core.text_loader import TextLoader
from cognee.infrastructure.loaders.core.video_loader import VideoLoader
from cognee.infrastructure.loaders.external.advanced_pdf_loader import AdvancedPdfLoader
from cognee.infrastructure.loaders.external.beautiful_soup_loader import BeautifulSoupLoader
from cognee.infrastructure.loaders.external.dlt_csv_loader import DltCsvLoader
from cognee.infrastructure.loaders.external.pypdf_loader import PyPdfLoader


def _spy_open(monkeypatch, recorded_threads: list[int], target_path: str) -> None:
    real_open = builtins.open

    def wrapped_open(file, *args, **kwargs):
        if str(file) == target_path:
            recorded_threads.append(threading.get_ident())
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", wrapped_open)


@pytest.mark.asyncio
async def test_text_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "sample.txt"
    sample.write_text("hello world", encoding="utf-8")
    monkeypatch.setenv("DATA_ROOT_DIRECTORY", str(tmp_path / "storage"))

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    result = await TextLoader().load(str(sample))
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert result.file_metadata["content_hash"]
    assert "text_" in result.file_path


@pytest.mark.asyncio
async def test_code_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "sample.py"
    sample.write_text("def hello():\n    return 1\n", encoding="utf-8")
    monkeypatch.setenv("DATA_ROOT_DIRECTORY", str(tmp_path / "storage"))

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    result = await CodeLoader().load(str(sample))
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert result.file_path.endswith(".py")
    assert result.system_metadata == {"source": "code"}


@pytest.mark.asyncio
async def test_csv_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "sample.csv"
    sample.write_text("name,age\nalice,30\n", encoding="utf-8")
    monkeypatch.setenv("DATA_ROOT_DIRECTORY", str(tmp_path / "storage"))

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await CsvLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert "alice" in content


@pytest.mark.asyncio
async def test_beautiful_soup_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "page.html"
    sample.write_text("<html><body><main><p>Hello HTML</p></main></body></html>", encoding="utf-8")

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await BeautifulSoupLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert "Hello HTML" in content


@pytest.mark.asyncio
async def test_pypdf_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "doc.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")

    class FakePage:
        def extract_text(self):
            return "Page text"

    class FakeReader:
        def __init__(self, file, strict=False):
            self.pages = [FakePage()]

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=FakeReader))

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await PyPdfLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert "Page text" in content


@pytest.mark.asyncio
async def test_advanced_pdf_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "doc.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")

    class FakeElement:
        def to_dict(self):
            return {"type": "NarrativeText", "text": "Unstructured PDF", "metadata": {"page_number": 1}}

    monkeypatch.setitem(
        sys.modules,
        "unstructured.partition.pdf",
        SimpleNamespace(partition_pdf=lambda **kwargs: [FakeElement()]),
    )

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await AdvancedPdfLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert "Unstructured PDF" in content


@pytest.mark.asyncio
async def test_unstructured_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "doc.docx"
    sample.write_bytes(b"PK\x03\x04")

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace() if name == "unstructured" else None,
    )
    unstructured_mod = importlib.import_module(
        "cognee.infrastructure.loaders.external.unstructured_loader"
    )
    monkeypatch.setitem(
        sys.modules,
        "unstructured.partition.auto",
        SimpleNamespace(partition=lambda **kwargs: ["Docx body"]),
    )

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await unstructured_mod.UnstructuredLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert content == "Docx body"


@pytest.mark.asyncio
async def test_docling_loader_runs_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "doc.pdf"
    sample.write_bytes(b"%PDF-1.4 dummy")

    docling_mod = importlib.import_module("cognee.infrastructure.loaders.external.docling_loader")

    class FakeConverter:
        def convert(self, path):
            return SimpleNamespace(document=SimpleNamespace(export_to_text=lambda: "Docling text"))

    monkeypatch.setattr(docling_mod, "_get_docling_converter", lambda: FakeConverter())

    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    _spy_open(monkeypatch, seen_threads, str(sample))

    content = await docling_mod.DoclingLoader().load(str(sample), persist=False)
    assert seen_threads and all(tid != loop_thread for tid in seen_threads)
    assert content == "Docling text"


@pytest.mark.asyncio
async def test_media_loaders_prepare_runs_off_event_loop(tmp_path, monkeypatch):
    loop_thread = threading.get_ident()
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    async def fake_transcript(path, **kwargs):
        return SimpleNamespace(text="transcript", segments=[])

    async def fake_image(path, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="caption"))])

    monkeypatch.setattr(
        "cognee.infrastructure.loaders.core.audio_loader.LLMGateway.create_transcript",
        fake_transcript,
    )
    monkeypatch.setattr(
        "cognee.infrastructure.loaders.core.video_loader.LLMGateway.create_transcript",
        fake_transcript,
    )
    monkeypatch.setattr(
        "cognee.infrastructure.loaders.core.image_loader.LLMGateway.transcribe_image",
        fake_image,
    )
    monkeypatch.setattr(
        "cognee.infrastructure.loaders.core.video_loader._resolve_ffmpeg",
        lambda: None,
    )

    for loader, name in [
        (AudioLoader(), "clip.mp3"),
        (ImageLoader(), "pic.png"),
        (VideoLoader(), "vid.mp4"),
    ]:
        sample = tmp_path / name
        sample.write_bytes(b"media-bytes")
        seen_threads: list[int] = []
        _spy_open(monkeypatch, seen_threads, str(sample))

        text = await loader.load(str(sample), persist=False)
        assert seen_threads and all(tid != loop_thread for tid in seen_threads)
        assert text


@pytest.mark.asyncio
async def test_dlt_csv_loader_runs_source_creation_off_event_loop(tmp_path, monkeypatch):
    sample = tmp_path / "data.csv"
    sample.write_text("id,val\n1,a\n", encoding="utf-8")
    monkeypatch.setenv("DATA_ROOT_DIRECTORY", str(tmp_path / "storage"))

    loop_thread = threading.get_ident()
    source_threads: list[int] = []

    def fake_create_source(path, source_name):
        source_threads.append(threading.get_ident())
        return SimpleNamespace(name=source_name)

    async def fake_ingest(*args, **kwargs):
        return 1

    async def fake_manifest(*args, **kwargs):
        return SimpleNamespace(
            data="manifest",
            data_id="00000000-0000-0000-0000-000000000001",
            system_metadata={"source": "dlt"},
        )

    monkeypatch.setattr(
        "cognee.tasks.ingestion.create_dlt_source.create_dlt_source_from_csv",
        fake_create_source,
    )
    monkeypatch.setattr(
        "cognee.tasks.ingestion.ingest_dlt_source.ingest_dlt_source",
        fake_ingest,
    )
    monkeypatch.setattr(
        "cognee.tasks.ingestion.resolve_dlt_sources._build_source_manifest_item",
        fake_manifest,
    )

    result = await DltCsvLoader().load(
        str(sample),
        dataset_name="ds",
        user=SimpleNamespace(id="u1"),
    )
    assert source_threads and all(tid != loop_thread for tid in source_threads)
    assert result.system_metadata == {"source": "dlt"}
