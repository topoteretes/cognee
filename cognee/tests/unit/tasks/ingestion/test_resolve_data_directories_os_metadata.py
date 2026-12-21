import pytest

from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.delenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", raising=False)
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")
    (tmp_path / ".cogneeignore").write_text("")  # FR-0033 gate
    (tmp_path / "doc.txt").write_text("hello")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1\x80")
    (tmp_path / "._doc.txt").write_bytes(b"\x00\x05\x16\x07")
    (tmp_path / "Thumbs.db").write_bytes(b"\xd0\xcf\x11\xe0")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("# nested")
    (tmp_path / "sub" / ".DS_Store").write_bytes(b"\x80")
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "doc.txt").write_bytes(b"\x80")
    return tmp_path


@pytest.mark.asyncio
async def test_recursive_skips_os_metadata(folder):
    resolved = await resolve_data_directories(str(folder))
    assert sorted(p.rsplit("/", 1)[-1] for p in resolved) == ["doc.txt", "nested.md"]


@pytest.mark.asyncio
async def test_non_recursive_skips_os_metadata(folder):
    resolved = await resolve_data_directories(str(folder), include_subdirectories=False)
    assert [p.rsplit("/", 1)[-1] for p in resolved] == ["doc.txt"]
