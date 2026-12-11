"""Office and OpenDocument files are read with docling, and importing cognee stays light.

The routing and OpenDocument tests need the ``docs`` (or ``docling``) extra and skip
without it.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
TEST_DATA = REPO_ROOT / "cognee" / "tests" / "test_data"


def test_importing_the_loaders_does_not_import_docling():
    # A subprocess, so sys.modules starts clean.
    code = """
        import sys
        import cognee.infrastructure.loaders.supported_loaders  # noqa: F401
        import cognee.modules.data.processing.document_types  # noqa: F401
        leaked = sorted(m for m in sys.modules if m.split(".")[0] in ("docling", "docling_core"))
        assert not leaked, leaked
        """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=False,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "COGNEE_SKIP_PREFLIGHT": "true"},
        timeout=300,
    )
    assert result.returncode == 0, result.stderr


def test_the_unstructured_loader_is_gone_and_the_advanced_pdf_loader_stays():
    from cognee.infrastructure.loaders.supported_loaders import supported_loaders

    assert "unstructured_loader" not in supported_loaders
    assert "advanced_pdf_loader" in supported_loaders
    assert "docling_loader" in supported_loaders


@pytest.mark.parametrize(
    ("file_name", "preferred_loaders", "loader_name"),
    [
        ("example.docx", None, "docling_loader"),
        ("example.pptx", None, "docling_loader"),
        ("example.xlsx", None, "docling_loader"),
        ("artificial-intelligence.pdf", None, "pypdf_loader"),
        ("artificial-intelligence.pdf", {"advanced_pdf_loader": {}}, "advanced_pdf_loader"),
        # A call that still names the removed loader gets the default one.
        ("example.docx", {"unstructured_loader": {}}, "docling_loader"),
    ],
)
def test_which_loader_reads_a_file(file_name, preferred_loaders, loader_name):
    pytest.importorskip("docling")
    from cognee.infrastructure.loaders.create_loader_engine import create_loader_engine

    loader = create_loader_engine().get_loader(str(TEST_DATA / file_name), preferred_loaders)

    assert loader is not None
    assert loader.loader_name == loader_name


@pytest.mark.asyncio
async def test_an_opendocument_text_file_is_read(tmp_path):
    pytest.importorskip("docling")
    from odfdo import Document, Paragraph

    from cognee.infrastructure.loaders.external.docling_loader import DoclingLoader

    document = Document("text")
    document.body.clear()
    document.body.append(Paragraph("The payments team owns the on-call rota."))
    path = tmp_path / "note.odt"
    document.save(str(path))

    text = await DoclingLoader().load(str(path), persist=False)

    assert "The payments team owns the on-call rota." in text


def test_a_failed_conversion_names_its_reason(monkeypatch, tmp_path):
    from cognee.infrastructure.loaders.external import docling_loader

    class _Converter:
        def convert(self, source):
            try:
                raise RuntimeError("LibreOffice is required to convert a .doc file to .docx.")
            except RuntimeError as reason:
                raise RuntimeError(
                    "Conversion failed for: old.doc with status: failure."
                ) from reason

    monkeypatch.setattr(docling_loader, "_get_docling_converter", lambda: _Converter())

    with pytest.raises(RuntimeError) as raised:
        docling_loader.docling_text(str(tmp_path / "old.doc"))

    assert "Conversion failed for: old.doc" in str(raised.value)
    assert "LibreOffice is required to convert a .doc file" in str(raised.value)


def test_a_partial_conversion_is_refused(monkeypatch, tmp_path):
    pytest.importorskip("docling")
    from docling.datamodel.base_models import ConversionStatus

    from cognee.infrastructure.loaders.external import docling_loader

    class _Converter:
        def convert(self, source):
            # docling returns a conversion that read only some pages; it does not raise.
            return SimpleNamespace(
                status=ConversionStatus.PARTIAL_SUCCESS,
                errors=[SimpleNamespace(error_message="Page 2 failed to parse.")],
                document=SimpleNamespace(export_to_text=lambda **_options: "the first page"),
            )

    monkeypatch.setattr(docling_loader, "_get_docling_converter", lambda: _Converter())

    with pytest.raises(RuntimeError) as raised:
        docling_loader.docling_text(str(tmp_path / "report.pdf"))

    assert "only part of" in str(raised.value)
    assert "Page 2 failed to parse." in str(raised.value)


def test_text_inside_a_picture_is_kept(monkeypatch, tmp_path):
    pytest.importorskip("docling")
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    from cognee.infrastructure.loaders.external import docling_loader

    # The shape docling's PDF pipeline gives a chart or a screenshot: its text is a child
    # of the picture.
    document = DoclingDocument(name="report")
    document.add_text(label=DocItemLabel.PARAGRAPH, text="Revenue grew in the third quarter.")
    picture = document.add_picture()
    document.add_text(label=DocItemLabel.TEXT, text="Q3 revenue 4.2 million", parent=picture)

    class _Converter:
        def convert(self, source):
            return SimpleNamespace(status=ConversionStatus.SUCCESS, errors=[], document=document)

    monkeypatch.setattr(docling_loader, "_get_docling_converter", lambda: _Converter())

    text = docling_loader.docling_text(str(tmp_path / "report.pdf"))

    assert "Revenue grew in the third quarter." in text
    assert "Q3 revenue 4.2 million" in text
