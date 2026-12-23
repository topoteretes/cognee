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
    # FR-0033: the slot root satisfies the folder gate (empty file is valid).
    (sources / "1" / ".cogneeignore").write_text("", encoding="utf-8")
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
    (safe_dir / ".cogneeignore").write_text("", encoding="utf-8")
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


# ── FR-0019: upload filename deny and pre-dataset preflight ───────────────────

import io  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import AsyncMock, patch  # noqa: E402

from cognee.tasks.ingestion.data_item import DataItem  # noqa: E402
from cognee.tasks.ingestion.strict_ingest_preflight import (  # noqa: E402
    preflight_strict_code_repos,
    preflight_strict_ingest,
)

DENIED_UPLOAD_NAMES = [".env", ".env.local", "id_rsa.pem", "aws_credentials.json", "../../.env"]


def _upload(filename: str, payload: bytes = b"x=1"):
    """What FastAPI hands over for a multipart file: an object with .file and .filename."""
    return SimpleNamespace(file=io.BytesIO(payload), filename=filename)


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", DENIED_UPLOAD_NAMES + ["..\\..\\.env", "sub/dir/.ENV"])
async def test_strict_upload_with_denied_name_is_refused(filename):
    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(_upload(filename))
    assert exc.value.status_code == 400
    assert "built-in" in str(exc.value)  # names the rule source...
    assert "x=1" not in str(exc.value)  # ...and never the content


@pytest.mark.asyncio
async def test_strict_upload_refusal_names_rule_source_and_pattern():
    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(_upload("aws_credentials.json"))
    assert "*_credentials*" in str(exc.value)


@pytest.mark.asyncio
async def test_strict_upload_honours_global_cogneeignore(monkeypatch):
    global_dir = Path(os.environ["HOME"]) / ".cognee"
    global_dir.mkdir()
    (global_dir / ".cogneeignore").write_text("secret-*.txt\n", encoding="utf-8")
    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(_upload("secret-plan.txt"))
    assert "global-cogneeignore" in str(exc.value)


@pytest.mark.asyncio
async def test_strict_refusal_applies_to_dataitem_wrapped_uploads():
    with pytest.raises(IngestionError):
        await save_data_item_to_storage(DataItem(data=_upload(".env"), label="x"))


@pytest.mark.asyncio
async def test_strict_safe_upload_is_saved():
    stored = await save_data_item_to_storage(_upload("notes.md", b"# hello"))
    assert stored


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", DENIED_UPLOAD_NAMES)
async def test_non_strict_builtin_denied_upload_refused(monkeypatch, filename):
    # FR-0033: built-in denies apply outside strict mode too (global stays strict).
    monkeypatch.delenv(STRICT_INGEST_PATHS_ENV)
    with pytest.raises(IngestionError) as exc:
        await save_data_item_to_storage(_upload(filename))
    assert exc.value.status_code == 400


def test_preflight_rejects_each_refusal_class(strict_sources_env):
    from cognee.base_config import get_base_config

    managed = Path(get_base_config().system_root_directory)
    managed.mkdir(parents=True, exist_ok=True)
    (managed / "marker.txt").write_text("m", encoding="utf-8")
    denied = strict_sources_env / "1" / ".env"
    denied.write_text("SECRET=1", encoding="utf-8")

    refused = [
        "/etc/hostname",  # outside configured roots
        str(managed / "marker.txt"),  # managed cognee root
        str(strict_sources_env / "1" / "missing.md"),  # missing path
        str(denied),  # denied directly named file
        str(strict_sources_env / "1" / ".." / ".." / "etc" / "hostname"),  # traversal probe
    ]
    for probe in refused:
        with pytest.raises(IngestionError) as exc:
            preflight_strict_ingest(probe)
        assert exc.value.status_code == 400, probe


def test_documents_pin_refuses_named_and_uploaded_code(monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")

    with pytest.raises(IngestionError) as named:
        preflight_strict_ingest("/tmp/example.py")
    assert named.value.status_code == 400

    with pytest.raises(IngestionError) as uploaded:
        preflight_strict_ingest(_upload("example.py"))
    assert uploaded.value.status_code == 400


def test_documents_pin_allows_documents_extensionless_and_literal_text(monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")

    preflight_strict_ingest("literal text")
    preflight_strict_ingest(_upload("notes.pdf", b"%PDF"))
    preflight_strict_ingest(_upload("notes.docx", b"PK"))


def test_documents_pin_refuses_codegraph_repositories(monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")

    with pytest.raises(IngestionError) as exc:
        preflight_strict_code_repos(["https://example.com/acme/repo.git"])
    assert exc.value.status_code == 400


def test_preflight_allows_safe_inputs(strict_sources_env):
    safe_file = strict_sources_env / "1" / "notes.md"
    safe_file.write_text("hello", encoding="utf-8")
    safe_dir = strict_sources_env / "1"

    preflight_strict_ingest(
        [
            "just some text",
            "line one\nline two /etc/passwd",
            "https://example.com/page",
            "https://github.com/org/repo",
            "git@github.com:org/repo.git",
            "s3://bucket/key.txt",
            str(safe_file),
            str(safe_dir),
            _upload("notes.md"),
            DataItem(data="plain text"),
            object(),
        ]
    )


def test_preflight_is_atomic_one_bad_item_refuses_the_request(strict_sources_env):
    with pytest.raises(IngestionError):
        preflight_strict_ingest(["fine text", _upload("notes.md"), _upload(".env")])


def test_preflight_does_not_read_upload_bytes():
    upload = _upload("notes.md")
    upload.file = SimpleNamespace(read=AsyncMock(side_effect=AssertionError("read")))
    preflight_strict_ingest(upload)


def test_preflight_outside_strict_mode_keeps_path_noop_but_denies_builtin(monkeypatch):
    # FR-0033: path-shape/root checks stay strict-only, but built-in upload
    # deny and the folder gate apply in every mode.
    monkeypatch.delenv(STRICT_INGEST_PATHS_ENV)
    preflight_strict_ingest(["/etc/hostname"])
    preflight_strict_code_repos("/definitely/not/there")
    with pytest.raises(IngestionError):
        preflight_strict_ingest([_upload(".env")])


@pytest.mark.asyncio
async def test_preflight_and_saver_agree_on_every_input(strict_sources_env):
    (strict_sources_env / "1" / ".env").write_text("S=1", encoding="utf-8")
    (strict_sources_env / "1" / "ok.md").write_text("ok", encoding="utf-8")
    inputs = [
        "/etc/hostname",
        str(strict_sources_env / "1" / ".env"),
        str(strict_sources_env / "1" / "ok.md"),
        str(strict_sources_env / "1" / "missing.md"),
        "plain text",
    ]
    for item in inputs:
        try:
            preflight_strict_ingest(item)
            preflight_ok = True
        except IngestionError:
            preflight_ok = False
        try:
            # The pipeline's order for a string: resolve_data_directories, then the saver.
            for resolved in await resolve_data_directories(item):
                await save_data_item_to_storage(resolved)
            saver_ok = True
        except IngestionError:
            saver_ok = False
        assert preflight_ok == saver_ok, item
    for name in DENIED_UPLOAD_NAMES + ["notes.md"]:
        try:
            preflight_strict_ingest(_upload(name))
            preflight_ok = True
        except IngestionError:
            preflight_ok = False
        try:
            await save_data_item_to_storage(_upload(name))
            saver_ok = True
        except IngestionError:
            saver_ok = False
        assert preflight_ok == saver_ok, name


def test_code_preflight_checks_local_repos_and_passes_remote_urls(strict_sources_env):
    repo = strict_sources_env / "1" / "repo"
    repo.mkdir()
    preflight_strict_code_repos([str(repo), "https://github.com/org/repo", "git@host:o/r.git"])

    with pytest.raises(IngestionError):
        preflight_strict_code_repos(["/etc"])
    with pytest.raises(IngestionError):
        preflight_strict_code_repos([str(strict_sources_env / "1" / "nope")])
    with pytest.raises(IngestionError):
        preflight_strict_code_repos([str(repo), "/tmp"])


def _unreachable(*_args, **_kwargs):
    raise AssertionError("dataset resolution must not run for a refused request")


@pytest.mark.asyncio
async def test_add_refuses_before_resolving_dataset(strict_sources_env):
    import importlib

    add_impl = importlib.import_module("cognee.api.v1.add.add")
    with patch.object(add_impl, "resolve_authorized_user_dataset", new=AsyncMock()) as resolve:
        with pytest.raises(IngestionError):
            await add_impl.add([_upload(".env")], dataset_name="probe")
        with pytest.raises(IngestionError):
            await add_impl.add("/etc/hostname", dataset_name="probe")
        resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_remember_refuses_before_resolving_dataset(strict_sources_env):
    import importlib

    remember_impl = importlib.import_module("cognee.api.v1.remember.remember")
    with patch.object(
        remember_impl, "resolve_authorized_user_datasets", new=AsyncMock()
    ) as resolve:
        for data, kwargs in (
            ([_upload(".env")], {}),
            (["/etc/hostname"], {}),
            (["fine text", _upload("id_rsa.pem")], {}),
            (["/etc"], {"content_type": "code"}),
        ):
            with pytest.raises(IngestionError):
                await remember_impl.remember(data, dataset_name="probe", **kwargs)
        resolve.assert_not_awaited()


@pytest.mark.asyncio
async def test_remember_session_memory_is_not_preflighted(strict_sources_env):
    """Path-shaped text in a session entry is stored as text, never file-checked."""
    import importlib
    import uuid

    remember_impl = importlib.import_module("cognee.api.v1.remember.remember")
    user = SimpleNamespace(id=uuid.uuid4())
    dataset = SimpleNamespace(id=uuid.uuid4(), name="probe")
    with (
        patch.object(remember_impl, "_add_to_session", new=AsyncMock()) as add_to_session,
        patch.object(
            remember_impl,
            "resolve_authorized_user_datasets",
            new=AsyncMock(return_value=(user, [dataset])),
        ),
        patch("cognee.modules.preflight.validate_provider_config"),
        patch("cognee.modules.migrations.startup.run_migrations_and_block", new=AsyncMock()),
        patch("cognee.modules.engine.operations.setup.setup", new=AsyncMock()),
        patch.object(remember_impl, "record_operation", create=True),
    ):
        result = await remember_impl.remember(
            "/etc/hostname",
            dataset_name="probe",
            session_id="s1",
            self_improvement=False,
            user=user,
        )
    assert result.status == "session_stored"
    add_to_session.assert_awaited_once()
    # The path-shaped string reached the session cache unchanged, as text.
    assert add_to_session.await_args.args[1] == "/etc/hostname"
