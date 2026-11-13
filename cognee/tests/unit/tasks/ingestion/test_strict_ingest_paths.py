import os
from pathlib import Path

import pytest

from cognee.infrastructure.files.utils.local_path_safety import (
    ALLOWED_LOCAL_FILE_ROOTS_ENV,
    STRICT_INGEST_PATHS_ENV,
)
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories
from cognee.tasks.ingestion.save_data_item_to_storage import save_data_item_to_storage


@pytest.fixture(autouse=True)
def strict_sources_env(monkeypatch, tmp_path, tmp_path_factory):
    # Isolate global ignore file and set strict ingest with a single allowed source root.
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    sources = tmp_path / "sources"
    (sources / "1").mkdir(parents=True)
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(sources))
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true")
    return sources


@pytest.mark.asyncio
async def test_strict_resolve_rejects_v13_probe_paths(strict_sources_env):
    probes = [
        "/etc/hostname",
        "/app/entrypoint.sh",
        str(strict_sources_env / "1" / ".." / ".." / "etc" / "hostname"),
    ]
    for probe in probes:
        with pytest.raises(IngestionError) as exc:
            await resolve_data_directories(probe)
        assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_strict_resolve_denies_named_sensitive_file_by_builtin_global(strict_sources_env):
    env_file = strict_sources_env / "1" / ".env"
    env_file.write_text("SECRET=marker", encoding="utf-8")

    with pytest.raises(IngestionError) as exc:
        await resolve_data_directories(str(env_file))
    assert exc.value.status_code == 400
    assert "denied" in str(exc.value).lower() or "ingest rules" in str(exc.value).lower()


@pytest.mark.asyncio
async def test_strict_resolve_denies_named_pem_and_credentials(strict_sources_env):
    pem = strict_sources_env / "1" / "server.pem"
    cred = strict_sources_env / "1" / "aws_credentials.txt"
    pem.write_text("pem", encoding="utf-8")
    cred.write_text("cred", encoding="utf-8")

    for path in (pem, cred):
        with pytest.raises(IngestionError) as exc:
            await resolve_data_directories(str(path))
        assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_strict_directory_walk_still_allows_safe_files(strict_sources_env):
    safe_dir = strict_sources_env / "1" / "docs"
    safe_dir.mkdir()
    (safe_dir / "readme.md").write_text("hello", encoding="utf-8")
    resolved = await resolve_data_directories(str(safe_dir))
    assert any(p.endswith("readme.md") for p in resolved)


@pytest.mark.asyncio
async def test_strict_save_refuses_managed_root_target(monkeypatch, strict_sources_env):
    from cognee.base_config import get_base_config

    system_root = Path(get_base_config().system_root_directory)
    system_root.mkdir(parents=True, exist_ok=True)
    marker = system_root / "fr7_marker.txt"
    marker.write_text("marker", encoding="utf-8")

    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(str(marker))
    assert exc.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="symlink semantics differ on Windows CI environments")
async def test_strict_save_refuses_symlink_inside_allowed_root_to_managed_root(
    monkeypatch, strict_sources_env
):
    from cognee.base_config import get_base_config

    system_root = Path(get_base_config().system_root_directory)
    system_root.mkdir(parents=True, exist_ok=True)
    target = system_root / "fr7_target.txt"
    target.write_text("secret", encoding="utf-8")

    link = strict_sources_env / "1" / "leak.txt"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not supported in this environment")

    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(str(link))
    assert exc.value.status_code == 400
