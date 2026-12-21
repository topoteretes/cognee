from pathlib import Path

import pytest

from cognee.tasks.presort.scan_folder import scan_folder


@pytest.mark.asyncio
async def test_scan_keeps_real_files_and_flags_junk(messy_folder):
    files, junk = await scan_folder(messy_folder)

    kept_names = {record.name for record in files}
    assert "report.pdf" in kept_names
    assert "notes.txt" in kept_names
    assert "invoice_march.pdf" in kept_names
    assert "main.py" in kept_names

    junk_by_name = {Path(j.path).name: j.reason for j in junk}
    # FR-0033: junk reasons now come from the consolidated CogneeIgnore matcher.
    assert "cogneeignore" in junk_by_name[".DS_Store"]
    assert "cogneeignore" in junk_by_name["partial.crdownload"]
    assert junk_by_name["empty.log"] == "empty file"
    assert any("cogneeignore" in j.reason for j in junk if "blob.bin" in j.path)

    for record in files:
        assert record.size_bytes > 0
        assert record.content_hash is None  # hashing is lazy, not done at scan time


@pytest.mark.asyncio
async def test_scan_metadata(messy_folder):
    files, _ = await scan_folder(messy_folder)
    by_name = {record.name: record for record in files}

    assert by_name["notes.txt"].is_text
    assert by_name["notes.txt"].extension == "txt"
    assert by_name["notes.txt"].loader_claimed
    assert by_name["main.py"].is_code
    assert not by_name["holiday.jpg"].is_text


@pytest.mark.asyncio
async def test_scan_without_subdirectories(messy_folder):
    files, _ = await scan_folder(messy_folder, include_subdirectories=False)
    names = {record.name for record in files}
    assert "notes.txt" in names
    assert "invoice_march.pdf" not in names


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
@pytest.mark.parametrize(
    "name, body",
    [
        ("contacts.xml", "<contact>jane.doe@example.com</contact>\n"),
        ("contacts.yaml", "email: jane.doe@example.com\n"),
        ("contacts.yml", "email: jane.doe@example.com\n"),
        ("contacts.json", '{"email": "jane.doe@example.com"}\n'),
    ],
)
async def test_structured_text_files_get_the_pii_content_scan(tmp_path, name, body, encoding):
    """XML and YAML sniff as application/*, but TextLoader ingests them, so
    exclude_pii must see their content, as it does for JSON."""
    from cognee.tasks.presort.detect_pii import detect_pii

    (tmp_path / name).write_text(body, encoding=encoding)

    files, _ = await scan_folder(tmp_path)

    assert files[0].is_text
    assert {finding.category for finding in await detect_pii(files)} == {"email_address"}


@pytest.mark.asyncio
async def test_scan_with_default_choice_creates_cogneeignore(tmp_path):
    """FR-0033: SDK presort choice travels via ingest_ignore_scope into the scan gate."""
    from cognee.tasks.ingestion.ignore import ingest_ignore_scope

    (tmp_path / "a.md").write_text("hello")
    (tmp_path / ".cogneeignore").unlink()  # remove the conftest seed (gate must create it)
    with ingest_ignore_scope(None, True, cogneeignore_choice="default"):
        files, _junk = await scan_folder(tmp_path)
    assert (tmp_path / ".cogneeignore").exists()
    assert {record.name for record in files} == {"a.md"}
