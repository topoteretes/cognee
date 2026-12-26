"""The advanced PDF loader reads PDFs with docling's models and needs ``cognee[docling-full]``.

docling's converter is replaced by a stand-in, so these tests need none of its models. The
tests that convert a document need docling installed, for its conversion status, and skip
without it.
"""

from types import SimpleNamespace

import pytest

from cognee.infrastructure.loaders.external import docling_loader
from cognee.infrastructure.loaders.external.advanced_pdf_loader import AdvancedPdfLoader
from cognee.infrastructure.loaders.external.pypdf_loader import PyPdfLoader


class _Converter:
    """Stands in for docling's ``DocumentConverter``: returns fixed text, or raises."""

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.sources: list[str] = []

    def convert(self, source: str) -> SimpleNamespace:
        self.sources.append(source)
        if self.error is not None:
            raise self.error
        from docling.datamodel.base_models import ConversionStatus

        return SimpleNamespace(
            status=ConversionStatus.SUCCESS,
            errors=[],
            document=SimpleNamespace(export_to_text=lambda **_options: self.text),
        )


@pytest.fixture
def pdf_path(tmp_path) -> str:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.4 never parsed: the converter is a stand-in")
    return str(path)


@pytest.fixture
def no_pypdf(monkeypatch) -> None:
    """Fail the test when the loader hands the file to pypdf."""

    async def pypdf_was_used(*_args, **_kwargs):
        raise AssertionError("advanced_pdf_loader fell back to pypdf")

    monkeypatch.setattr(PyPdfLoader, "load", pypdf_was_used)


def _use(monkeypatch, converter: _Converter) -> None:
    monkeypatch.setattr(docling_loader, "_get_docling_converter", lambda: converter)


@pytest.mark.parametrize(
    ("extension", "mime_type", "expected"),
    [
        ("pdf", "application/pdf", True),
        ("txt", "text/plain", False),
        ("pdf", "text/plain", False),
        ("doc", "application/pdf", False),
    ],
)
def test_it_accepts_only_pdf_files(extension, mime_type, expected):
    assert AdvancedPdfLoader().can_handle(extension, mime_type) is expected


def test_it_keeps_its_loader_name():
    assert AdvancedPdfLoader.loader_name == "advanced_pdf_loader"


@pytest.mark.asyncio
async def test_it_returns_the_text_docling_extracted(monkeypatch, pdf_path):
    pytest.importorskip("docling")
    converter = _Converter(text="Results\n\n| Region | Revenue |\n| North | 120 |")
    _use(monkeypatch, converter)

    text = await AdvancedPdfLoader().load(pdf_path, persist=False)

    assert text == "Results\n\n| Region | Revenue |\n| North | 120 |"
    assert converter.sources == [pdf_path]


@pytest.mark.asyncio
async def test_an_option_of_the_former_loader_is_accepted(monkeypatch, pdf_path):
    pytest.importorskip("docling")
    _use(monkeypatch, _Converter(text="text"))

    assert await AdvancedPdfLoader().load(pdf_path, persist=False, strategy="hi_res") == "text"


@pytest.mark.asyncio
async def test_the_slim_docling_install_is_refused(monkeypatch, pdf_path, no_pypdf):
    _use(
        monkeypatch, _Converter(error=ModuleNotFoundError("No module named 'torch'", name="torch"))
    )

    with pytest.raises(ImportError, match=r"cognee\[docling-full\]"):
        await AdvancedPdfLoader().load(pdf_path, persist=False)


@pytest.mark.asyncio
async def test_a_missing_docling_install_is_refused(monkeypatch, pdf_path, no_pypdf):
    def docling_is_missing():
        raise ImportError("docling is required for DoclingLoader.")

    monkeypatch.setattr(docling_loader, "_get_docling_converter", docling_is_missing)

    with pytest.raises(ImportError, match=r"cognee\[docling-full\]"):
        await AdvancedPdfLoader().load(pdf_path, persist=False)


@pytest.mark.asyncio
async def test_a_conversion_error_is_raised(monkeypatch, pdf_path, no_pypdf):
    _use(monkeypatch, _Converter(error=ValueError("not a readable PDF")))

    with pytest.raises(ValueError, match="not a readable PDF"):
        await AdvancedPdfLoader().load(pdf_path, persist=False)
