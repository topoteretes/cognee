"""Upload refusal matches on the original file's extension, not the derived text's.

The stored row's ``extension`` describes the text a loader derived from the
upload (``txt`` for every text-like loader), while ``original_extension`` is
the uploaded file's own extension. Keying the conflict check on the derived
extension refused only uploads guessed as ``txt`` and confused distinct files
sharing a stem (issue #7005).
"""

import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from starlette.datastructures import UploadFile

from cognee.api.v1.exceptions import DocumentUpdateRequiredError
from cognee.tasks.ingestion import refuse_changed_existing_documents as refusal_module
from cognee.tasks.ingestion.refuse_changed_existing_documents import (
    refuse_changed_existing_documents,
)


def _upload(filename: str, content: bytes) -> UploadFile:
    stream = tempfile.SpooledTemporaryFile()  # noqa: SIM115 - owned by UploadFile
    stream.write(content)
    stream.seek(0)
    return UploadFile(file=stream, filename=filename)


def _row(name: str, extension: str, original_extension: str | None, content_hash: str = "stored"):
    # Positional, mirroring the select(): id, name, extension, original_extension,
    # original_data_location, content_hash. Upload rows carry a content-hashed
    # stored location that never matches a local path, so None is fine here.
    return (uuid4(), name, extension, original_extension, None, content_hash)


def _engine_with(rows):
    session = SimpleNamespace(
        execute=AsyncMock(return_value=SimpleNamespace(fetchall=lambda: rows))
    )

    class _SessionContext:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc):
            return False

    return SimpleNamespace(get_async_session=lambda: _SessionContext())


@pytest.fixture
def user_dataset():
    return SimpleNamespace(id=uuid4(), tenant_id=None), SimpleNamespace(id=uuid4())


@pytest.mark.asyncio
async def test_changed_md_reupload_is_refused(monkeypatch, user_dataset):
    """A changed re-upload of b.md must be an update, not a second document."""
    user, dataset = user_dataset
    monkeypatch.setattr(
        refusal_module,
        "get_relational_engine",
        lambda: _engine_with([_row("b", "txt", "md")]),
    )

    with pytest.raises(DocumentUpdateRequiredError):
        await refuse_changed_existing_documents(_upload("b.md", b"changed"), user, dataset)


@pytest.mark.asyncio
async def test_txt_upload_does_not_conflict_with_stored_md(monkeypatch, user_dataset):
    """d.txt and a stored d.md are different files: no refusal, no phantom name."""
    user, dataset = user_dataset
    monkeypatch.setattr(
        refusal_module,
        "get_relational_engine",
        lambda: _engine_with([_row("d", "txt", "md")]),
    )

    await refuse_changed_existing_documents(_upload("d.txt", b"changed"), user, dataset)


@pytest.mark.asyncio
async def test_changed_txt_reupload_is_still_refused(monkeypatch, user_dataset):
    """The case that already worked must keep working."""
    user, dataset = user_dataset
    monkeypatch.setattr(
        refusal_module,
        "get_relational_engine",
        lambda: _engine_with([_row("e", "txt", "txt")]),
    )

    with pytest.raises(DocumentUpdateRequiredError):
        await refuse_changed_existing_documents(_upload("e.txt", b"changed"), user, dataset)


@pytest.mark.asyncio
async def test_identical_reupload_is_not_refused(monkeypatch, user_dataset):
    """Same name and same content is a no-op re-add, never an update."""
    user, dataset = user_dataset
    from cognee.infrastructure.files.utils.get_file_metadata import get_file_metadata

    content = b"same bytes"
    metadata = await get_file_metadata(_upload("b.md", content).file, name="b.md")
    monkeypatch.setattr(
        refusal_module,
        "get_relational_engine",
        lambda: _engine_with([_row("b", "txt", "md", content_hash=metadata["content_hash"])]),
    )

    await refuse_changed_existing_documents(_upload("b.md", content), user, dataset)
