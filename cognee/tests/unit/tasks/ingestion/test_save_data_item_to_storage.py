import importlib
import ntpath
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from cognee.modules.ingestion import StoredFile
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.tasks.ingestion.save_data_item_to_storage import save_data_item_to_storage

# The package __init__ rebinds the name ``save_data_item_to_storage`` to the
# function, so ``import ... as mod`` would yield the function, not the module.
# import_module returns the real module object (for patching its globals).
mod = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")


@pytest.mark.asyncio
async def test_existing_absolute_file_returns_file_uri(tmp_path):
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello", encoding="utf-8")

    result = await save_data_item_to_storage(str(file_path))

    assert result == file_path.as_uri()


@pytest.mark.asyncio
async def test_nonexistent_absolute_path_is_ingested_as_text(monkeypatch):
    """A "/"-prefixed string that is not an existing file is ingested as text.

    Regression test for #3887. On every platform, a plain text note that happens
    to start with "/" (e.g. slash-command-style content) must be saved as text
    rather than turned into a file:// URI for a file that does not exist. On
    Windows the pre-fix code additionally crashed here with
    ``ValueError: relative path can't be expressed as a file URI``.
    """
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)

    note = "/remember to call Bob about the meeting"
    result = await save_data_item_to_storage(note)

    assert result == "text-file-path"
    save_mock.assert_awaited_once_with(note)


@pytest.mark.asyncio
async def test_windows_style_paths_do_not_crash_and_fall_back_to_text(monkeypatch):
    """Windows-style path normalization, simulated on any OS.

    ``ntpath.normpath`` turns a "/"-prefixed or drive-relative string into a
    backslash path, which ``pathlib`` treats as *relative* on POSIX exactly as
    ``WindowsPath`` does on Windows (``is_absolute()`` is False, ``as_uri()``
    raises). Combined with the existence guard, such inputs — which do not name
    an existing file — are ingested as text on every platform instead of raising
    the Windows ``ValueError: relative path can't be expressed as a file URI``
    that #3887 reported.

    We replace the module's ``os`` *reference* (not the shared ``os`` singleton),
    so ``os.name``/``os.path.normpath`` behave like Windows inside the function
    while ``pathlib`` keeps using the real platform for ``Path``/``Path.cwd()``.
    The genuine drive-anchored Windows path (``C:\\...``) that points at an
    existing file is covered by the Windows-only test below and the OS-matrix CI.
    """
    fake_os = SimpleNamespace(name="nt", path=SimpleNamespace(normpath=ntpath.normpath))
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)
    monkeypatch.setattr(mod, "os", fake_os)

    for item in ["/no/such/windows/path.txt", "C:name.txt"]:
        save_mock.reset_mock()
        result = await save_data_item_to_storage(item)
        assert result == "text-file-path"
        save_mock.assert_awaited_once_with(item)


@pytest.mark.asyncio
async def test_existing_absolute_file_rejected_when_gate_disabled(tmp_path, monkeypatch):
    # An existing absolute local file is still rejected when
    # ACCEPT_LOCAL_FILE_PATH is off — the fix must not weaken that gate.
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(mod.settings, "accept_local_file_path", False)

    with pytest.raises(IngestionError, match="Local files are not accepted"):
        await save_data_item_to_storage(str(file_path))


@pytest.mark.asyncio
async def test_nonexistent_absolute_path_is_text_even_when_gate_disabled(monkeypatch):
    # The ACCEPT_LOCAL_FILE_PATH gate rejects existing *local files*; a
    # non-existent absolute-looking string is not a local file, so it is still
    # ingested as text even with the gate off (the reject branch is only reached
    # once is_file() is true). Mirrors the estimator's gate-off behavior.
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)
    monkeypatch.setattr(mod.settings, "accept_local_file_path", False)

    result = await save_data_item_to_storage("/no/such/file.txt")

    assert result == "text-file-path"
    save_mock.assert_awaited_once_with("/no/such/file.txt")


@pytest.mark.asyncio
async def test_existing_directory_is_ingested_as_text(tmp_path, monkeypatch):
    # An existing directory is not a file (is_file() is False), so it falls
    # through to text ingestion rather than becoming a file:// URI. (In the
    # normal add() flow directories are expanded upstream by
    # resolve_data_directories.) The dry-run estimator deliberately diverges
    # here — it rejects directories with a clearer message; see
    # test_estimator.test_directories_are_rejected.
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)

    result = await save_data_item_to_storage(str(tmp_path))

    assert result == "text-file-path"
    save_mock.assert_awaited_once_with(str(tmp_path))


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows absolute-path semantics")
async def test_genuine_windows_absolute_path_returns_file_uri(tmp_path):
    # A real Windows absolute path (C:\...) to an existing file still converts
    # to a file:// URI. Runs only on Windows, where tmp_path is drive-anchored.
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello", encoding="utf-8")

    result = await save_data_item_to_storage(str(file_path))

    assert result == file_path.as_uri()


@pytest.mark.asyncio
async def test_strict_mode_refuses_path_outside_allowed_roots(monkeypatch, tmp_path):
    from cognee.infrastructure.files.utils.local_path_safety import (
        ALLOWED_LOCAL_FILE_ROOTS_ENV,
        STRICT_INGEST_PATHS_ENV,
    )

    allowed = tmp_path / "sources"
    allowed.mkdir()
    outside = tmp_path / "outside" / "secret.txt"
    outside.parent.mkdir()
    outside.write_text("secret", encoding="utf-8")

    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed))
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true")

    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(str(outside))
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_strict_mode_refuses_v13_probe_paths_without_text_fallback(monkeypatch, tmp_path):
    from cognee.infrastructure.files.utils.local_path_safety import (
        ALLOWED_LOCAL_FILE_ROOTS_ENV,
        STRICT_INGEST_PATHS_ENV,
    )

    allowed = tmp_path / "sources"
    (allowed / "1").mkdir(parents=True)
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed))
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true")
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)

    for probe in ["/etc/hostname", "/app/entrypoint.sh", f"{allowed}/1/../../etc/hostname"]:
        with pytest.raises(IngestionError) as exc:
            await save_data_item_to_storage(probe)
        assert exc.value.status_code == 400
    save_mock.assert_not_called()


@pytest.mark.asyncio
async def test_strict_mode_preserves_non_path_text(monkeypatch, tmp_path):
    from cognee.infrastructure.files.utils.local_path_safety import (
        ALLOWED_LOCAL_FILE_ROOTS_ENV,
        STRICT_INGEST_PATHS_ENV,
    )

    allowed = tmp_path / "sources"
    allowed.mkdir()
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed))
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true")
    save_mock = AsyncMock(return_value=StoredFile(file_path="text-file-path"))
    monkeypatch.setattr(mod, "save_data_to_file_detailed", save_mock)

    text = "/ remember to call Bob about the meeting"
    result = await save_data_item_to_storage(text)

    assert result == "text-file-path"
    save_mock.assert_awaited_once_with(text)
