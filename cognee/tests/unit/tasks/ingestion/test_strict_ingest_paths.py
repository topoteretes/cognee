import os
from pathlib import Path

import pytest

from cognee.infrastructure.files.utils.get_data_file_path import get_data_file_path
from cognee.infrastructure.files.utils.local_path_safety import (
    ALLOWED_LOCAL_FILE_ROOTS_ENV,
    STRICT_INGEST_PATHS_ENV,
)
from cognee.modules.ingestion.exceptions import IngestionError
from cognee.tasks.ingestion.resolve_data_directories import (
    _resolve_existing_local_path,
    list_local_directory_files,
    resolve_data_directories,
)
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

import importlib  # noqa: E402
import io  # noqa: E402
import uuid  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import AsyncMock, Mock, patch  # noqa: E402

from cognee.modules.integrations.local_folder.preflight import (  # noqa: E402
    collect_preflight_inputs,
)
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


DOTTED_PLAIN_TEXT = [
    "Cognee is great. It works",
    "Version 1.2 shipped",
    "Dr. Smith approved",
    "see config.py for details",
    "example.py",
]


@pytest.mark.parametrize("strict", ["true", "false"])
@pytest.mark.parametrize("text", DOTTED_PLAIN_TEXT)
def test_documents_pin_allows_dotted_one_line_text(monkeypatch, text, strict):
    # Regression (FR-0035 review N1): add, remember and update all pass strings
    # through this gate; a last dot in plain text is not a file extension.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, strict)

    preflight_strict_ingest(text)
    preflight_strict_ingest([text, "literal text"])
    preflight_strict_ingest(DataItem(data=text))


@pytest.mark.asyncio
@pytest.mark.parametrize("text", DOTTED_PLAIN_TEXT)
async def test_documents_pin_resolver_keeps_dotted_text(monkeypatch, text):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")

    assert await resolve_data_directories(text) == [text]


@pytest.mark.parametrize("form", ["plain", "file-url", "missing"])
def test_documents_pin_still_refuses_code_by_path(monkeypatch, strict_sources_env, form):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    code_file = strict_sources_env / "1" / "tool.py"
    code_file.write_text("print('x')", encoding="utf-8")
    probe = {
        "plain": str(code_file),
        "file-url": code_file.as_uri(),
        "missing": "/missing/dir/tool.py",
    }[form]

    with pytest.raises(IngestionError) as exc:
        preflight_strict_ingest(probe)
    assert exc.value.status_code == 400


def _url_path(path: Path) -> str:
    """The path part of a file URL: "/tmp/x", or "/C:/tmp/x" on Windows."""
    return path.as_uri().removeprefix("file://")


# "file://{stem}.py" is the ordinary form: file:///tmp/tool.py, or file:///C:/tmp/tool.py.
FILE_URL_FORMS = [
    "file://{stem}.py",
    "file://{stem}%2Epy",
    "FILE://{stem}.py",
    "file:{stem}.py",
    "file://{stem}.py?name=a.md",
    "file://{stem}.py#a.md",
]


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", ["true", "false"])
@pytest.mark.parametrize("form", FILE_URL_FORMS)
async def test_documents_pin_refuses_code_by_any_file_url(
    monkeypatch, strict_sources_env, form, strict
):
    # The saver decodes these to the same code file, so each must be refused before a dataset
    # exists, and by the saver itself.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, strict)
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    code_file = strict_sources_env / "1" / "tool.py"
    code_file.write_text("print('x')", encoding="utf-8")
    url = form.format(stem=_url_path(code_file.with_suffix("")))

    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        preflight_strict_ingest(url)
    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        await save_data_item_to_storage(url)


@pytest.mark.asyncio
async def test_documents_pin_refuses_a_file_url_that_decodes_to_another_one(
    monkeypatch, strict_sources_env
):
    # Strict mode's path resolver decodes the inner URL again, which ends at tool.py.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    code_file = strict_sources_env / "1" / "tool.py"
    code_file.write_text("print('x')", encoding="utf-8")
    url = f"file:file%3A//{_url_path(code_file.with_suffix(''))}%252Epy"
    # Windows drops the inner "file:" on the first decode, so the URL names a missing file there.
    refusal = "outside|does not exist" if os.name == "nt" else "COGNEE_DOCUMENTS_ONLY"

    with pytest.raises(IngestionError, match=refusal):
        preflight_strict_ingest(url)
    with pytest.raises(IngestionError, match=refusal):
        await save_data_item_to_storage(url)


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", ["true", "false"])
@pytest.mark.parametrize("form", ["path", "home", "file-url", "nested-file-url"])
async def test_secret_scan_reads_the_file_the_saver_stores(
    monkeypatch, strict_sources_env, form, strict
):
    # A spelling only the saver understands would store the file unscanned.
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, strict)
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    folder = strict_sources_env / "1"
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("USERPROFILE", str(folder))
    document = folder / "my notes.md"
    document.write_text("content to scan", encoding="utf-8")
    stem = _url_path(document.with_suffix("")).replace("%20", "%2520")
    item = {
        "path": str(document),
        "home": "~/my notes.md",
        "file-url": document.as_uri(),
        "nested-file-url": f"file:file%3A//{stem}%252Emd",
    }[form]
    if form == "nested-file-url" and (os.name == "nt" or strict == "false"):
        # Only strict mode on POSIX decodes the inner URL. Elsewhere it names no file.
        with pytest.raises(IngestionError):
            await save_data_item_to_storage(item)
        with pytest.raises(IngestionError):
            await collect_preflight_inputs(item)
        return

    stored = await save_data_item_to_storage(item)
    [(scanned, _, _, _)] = await collect_preflight_inputs(item)

    assert scanned is not None
    assert scanned.as_uri() == stored == document.resolve().as_uri()


@pytest.mark.asyncio
async def test_a_folder_url_is_scanned_and_listed_as_the_same_folder(
    monkeypatch, strict_sources_env
):
    # "%41" is part of the folder's name here, not an encoded "A".
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    for name in ("%41", "A"):
        folder = strict_sources_env / "1" / name
        folder.mkdir()
        (folder / ".cogneeignore").write_text("", encoding="utf-8")
        (folder / "notes.md").write_text(name, encoding="utf-8")
    named = strict_sources_env / "1" / "%41"

    listed = await resolve_data_directories(named.as_uri())
    scanned = [str(path) for path, _, _, _ in await collect_preflight_inputs(named.as_uri())]

    assert scanned == listed == [str((named / "notes.md").resolve())]


@pytest.mark.asyncio
@pytest.mark.parametrize("documents_only", [True, False])
@pytest.mark.parametrize("scheme", ["http", "https", "s3"])
async def test_a_web_or_s3_address_never_names_a_local_folder(
    monkeypatch, strict_sources_env, scheme, documents_only
):
    # As a path, "http://../<folder>" climbs out of "http:" to a real folder, which would be
    # listed while the scan and the strict check see a web address.
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    (strict_sources_env / "1" / "notes.md").write_text("notes", encoding="utf-8")
    monkeypatch.chdir(strict_sources_env)
    address = f"{scheme}://../1"
    assert Path(os.path.realpath(address)) == (strict_sources_env / "1").resolve()

    assert _resolve_existing_local_path(address) is None
    if scheme != "s3":  # listing S3 needs a bucket
        assert await resolve_data_directories(address, documents_only=documents_only) == [address]


@pytest.mark.asyncio
async def test_a_relative_path_cannot_reach_cognee_storage(
    monkeypatch, strict_sources_env, tmp_path
):
    # Strict mode limits every string that names something on disk, not only absolute paths.
    from cognee.base_config import get_base_config

    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    folder = tmp_path / "system" / "other_user"
    folder.mkdir(parents=True)
    monkeypatch.setattr(get_base_config(), "system_root_directory", str(folder.parent))
    (folder / ".cogneeignore").write_text("", encoding="utf-8")
    (folder / "notes.md").write_text("another user's document", encoding="utf-8")
    monkeypatch.chdir(folder.parent)

    for item in ("other_user", "x/../other_user", "other_user/notes.md"):
        assert Path(item.removeprefix("x/../")).exists()
        assert _resolve_existing_local_path(item) is None
        assert await resolve_data_directories(item) == [item]
        [(scanned, _, _, _)] = await collect_preflight_inputs(item)
        assert scanned is None
    stored = await save_data_item_to_storage("other_user/notes.md")
    assert Path(get_data_file_path(stored)).read_text(encoding="utf-8") == "other_user/notes.md"
    with pytest.raises(IngestionError, match="outside allowed"):
        await save_data_item_to_storage("file:other_user/notes.md")


@pytest.mark.asyncio
async def test_a_declared_repository_cannot_be_cognee_storage(
    monkeypatch, strict_sources_env, tmp_path
):
    from cognee.base_config import get_base_config
    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError, resolve_repo_source

    storage = tmp_path / "system"
    storage.mkdir()
    monkeypatch.setattr(get_base_config(), "system_root_directory", str(storage))
    monkeypatch.chdir(tmp_path)

    for spec in (str(storage), "system"):
        with pytest.raises(CodeRepositoryError, match="outside the allowed"):
            await resolve_repo_source(spec)
    allowed = strict_sources_env / "1"
    assert await resolve_repo_source(str(allowed)) == allowed.resolve()


@pytest.mark.asyncio
async def test_a_relative_path_inside_an_allowed_root_still_works(monkeypatch, strict_sources_env):
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    document = strict_sources_env / "1" / "notes.md"
    document.write_text("notes", encoding="utf-8")
    monkeypatch.chdir(strict_sources_env)

    assert await resolve_data_directories("1") == [str(document.resolve())]
    assert await save_data_item_to_storage("1/notes.md") == document.resolve().as_uri()


@pytest.mark.asyncio
async def test_add_scans_every_file_its_ignore_options_let_in(monkeypatch, strict_sources_env):
    add_impl = importlib.import_module("cognee.api.v1.add.add")
    preflight = importlib.import_module("cognee.modules.integrations.local_folder.preflight")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    folder = strict_sources_env / "1"
    # A code project is ingested with its excluded documents, so those are scanned as well.
    # A plain folder is ingested with what a "!" pattern lets back in.
    (folder / ".cogneeignore").write_text("private.md\n", encoding="utf-8")
    for name in ("private.md", "go.mod", "notes.md", "node_modules/readme.md", "drafts/draft.md"):
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(name, encoding="utf-8")
    scanned = []

    async def hook(_scan_dir, origin_map):
        scanned.append(sorted(Path(origin).name for origin in origin_map.values()))
        return preflight.PreflightResult(status="blocked")

    monkeypatch.setattr(preflight, "_hook", hook)
    monkeypatch.setattr(preflight, "_loaded_from_env", True)
    for options in ({}, {"use_default_ignores": False}, {"exclude": ["drafts/", "!private.md"]}):
        with pytest.raises(IngestionError, match="preflight scan"):
            await add_impl.add(str(folder), dataset_name="probe", **options)

    assert scanned == [
        ["draft.md", "go.mod", "notes.md"],
        [".cogneeignore", "draft.md", "go.mod", "notes.md", "readme.md"],
        ["draft.md", "go.mod", "notes.md", "private.md"],
    ]


@pytest.mark.asyncio
async def test_documents_pin_saver_refuses_code_and_keeps_documents(
    monkeypatch, strict_sources_env
):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    for name in ("tool.py", "notes.md"):
        (strict_sources_env / "1" / name).write_text("x", encoding="utf-8")

    for refused in (str(strict_sources_env / "1" / "tool.py"), "s3://bucket/tool.py"):
        with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
            await save_data_item_to_storage(refused)
    assert await save_data_item_to_storage(str(strict_sources_env / "1" / "notes.md"))


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["s3://bucket/tool.py?a.md", "s3://bucket/tool.py#a.md"])
async def test_documents_pin_judges_the_s3_object_the_reader_opens(monkeypatch, url):
    # The reader drops everything after "?" or "#", so both of these open tool.py.
    assert get_data_file_path(url) == "s3://bucket/tool.py"
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")

    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        preflight_strict_ingest(url)
    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        await save_data_item_to_storage(url)


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["path", "file-url"])
async def test_documents_pin_judges_the_file_a_symlink_points_at(
    monkeypatch, strict_sources_env, form
):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    folder = strict_sources_env / "1"
    (folder / "tool.py").write_text("print('x')", encoding="utf-8")
    (folder / "real.md").write_text("notes", encoding="utf-8")
    link = folder / "notes.md"
    link.symlink_to(folder / "tool.py")
    item = link.as_uri() if form == "file-url" else str(link)

    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        preflight_strict_ingest(item)
    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        await save_data_item_to_storage(item)
    # A folder skips it, so one link does not fail the whole folder.
    listed = list_local_directory_files(folder)
    assert [Path(path).name for path in listed] == ["real.md"]


def test_documents_pin_filters_files_found_under_an_s3_folder(monkeypatch):
    from cognee.tasks.ingestion.resolve_data_directories import _filter_s3_files

    class _NoIgnoreFile:
        def cat_file(self, _key):
            raise FileNotFoundError

    names = ["notes.md", "report.pdf", "tool.py", "Makefile", "tool.py#a.md"]
    files = [f"s3://bucket/docs/{name}" for name in names]

    monkeypatch.delenv("COGNEE_DOCUMENTS_ONLY", raising=False)
    assert _filter_s3_files(_NoIgnoreFile(), "s3://bucket/docs/", files, None, True) == files

    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    assert _filter_s3_files(_NoIgnoreFile(), "s3://bucket/docs/", files, None, True) == files[:2]


def test_documents_pin_allows_dotted_document_path(monkeypatch, strict_sources_env):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    doc_file = strict_sources_env / "1" / "v1.2-notes.md"
    doc_file.write_text("notes", encoding="utf-8")

    preflight_strict_ingest(str(doc_file))


def test_documents_pin_refuses_code_by_path_when_not_strict(monkeypatch, tmp_path):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "false")
    missing = str(tmp_path / "missing.py")

    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        preflight_strict_ingest(missing)


def test_documents_pin_refuses_code_by_s3_key(monkeypatch):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    url = "s3://bucket/src/tool.py"

    # "#" and "?" are ordinary characters in an S3 key.
    for data in (url, DataItem(data=url), "s3://bucket/a.md#.py", "s3://bucket/a.md?.py"):
        with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY") as exc:
            preflight_strict_ingest(data)
        assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "url",
    [
        "s3://bucket/docs/notes.md",
        "s3://bucket/docs/",
        "https://example.com/guide",
        "https://example.com/docs/v1.2",
        "https://en.wikipedia.org/wiki/Node.js",
    ],
)
def test_documents_pin_allows_s3_documents_and_web_pages(monkeypatch, url):
    # A web address is fetched and stored as an HTML page, whatever its last dot looks like.
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")

    preflight_strict_ingest(url)


def test_code_by_s3_key_is_accepted_without_the_pin(monkeypatch):
    monkeypatch.delenv("COGNEE_DOCUMENTS_ONLY", raising=False)

    preflight_strict_ingest("s3://bucket/src/tool.py")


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
async def test_documents_pin_refuses_add_before_resolving_dataset(monkeypatch, strict_sources_env):
    add_impl = importlib.import_module("cognee.api.v1.add.add")
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    code_file = strict_sources_env / "1" / "tool.py"
    code_file.write_text("print('x')", encoding="utf-8")
    refused = [
        str(code_file),
        [_upload("tool.py")],
        DataItem(data=_upload("tool.py")),
        "s3://bucket/tool.py",
    ]
    with patch.object(add_impl, "resolve_authorized_user_dataset", new=AsyncMock()) as resolve:
        for data in refused:
            with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY") as exc:
                await add_impl.add(data, dataset_name="probe")
            assert exc.value.status_code == 400
    resolve.assert_not_called()


@pytest.mark.asyncio
async def test_documents_pin_refuses_update_before_touching_the_document(monkeypatch):
    update_impl = importlib.import_module("cognee.api.v1.update.update")
    data_methods = importlib.import_module("cognee.modules.data.methods")
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    user = SimpleNamespace(id=uuid.uuid4())
    with (
        patch.object(update_impl, "_run_replacement_preflight", new=AsyncMock()) as scan,
        patch.object(data_methods, "get_authorized_dataset", new=AsyncMock()) as authorize,
    ):
        with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY") as exc:
            await update_impl.update(
                data_id=uuid.uuid4(), data=_upload("tool.py"), dataset_id=uuid.uuid4(), user=user
            )
        assert exc.value.status_code == 400
        scan.assert_not_called()
        authorize.assert_not_called()

        # A document replacement passes the ceiling and goes on to the secret scan.
        scan.side_effect = RuntimeError("reached the scan")
        with pytest.raises(RuntimeError, match="reached the scan"):
            await update_impl.update(
                data_id=uuid.uuid4(), data=_upload("notes.md"), dataset_id=uuid.uuid4(), user=user
            )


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


def _write_code_project(folder):
    for name in ("go.mod", "main.go", "README.md", "notes.txt", "docs/guide.md"):
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(name, encoding="utf-8")


def _fake_clone(monkeypatch, folder) -> list:
    """Make every repository URL "clone" to ``folder``; return the credentials it was given."""
    used = []

    async def resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        used.append(credentials)
        return folder

    for name in ("resolve_repo", "code_repo"):
        module = importlib.import_module(f"cognee.tasks.code_graph.{name}")
        monkeypatch.setattr(module, "resolve_repo_source", resolve_repo_source)
    return used


def _file_names(items):
    return sorted(Path(getattr(item, "data", item)).name for item in items)


@pytest.mark.asyncio
@pytest.mark.parametrize("documents_only", [None, True])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("as_url", [False, True])
async def test_documents_pin_takes_only_the_documents_of_a_repository(
    monkeypatch, strict_sources_env, tmp_path, as_url, wrapped, documents_only
):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    if as_url:
        from cognee.base_config import get_base_config

        folder = tmp_path / "clones" / "repo"  # outside the ingest roots, like a real clone
        folder.mkdir(parents=True)
        monkeypatch.setattr(get_base_config(), "repos_root_directory", str(folder.parent))
        spec = "https://github.com/acme/repo"
        _fake_clone(monkeypatch, folder)
        # A server that accepts no caller paths still reads the clone it made itself.
        # (Strict mode refuses cloned documents in the saver, pin or no pin.)
        saver = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")
        monkeypatch.setattr(saver.settings, "accept_local_file_path", False)
        monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "false")
    else:
        folder = strict_sources_env / "1"
        spec = str(folder)
    _write_code_project(folder)
    item = DataItem(data=spec, label="Acme") if wrapped else spec

    items = await resolve_data_directories([item], documents_only=documents_only)

    assert _file_names(items) == ["README.md", "guide.md"]
    if wrapped:
        assert {resolved.label for resolved in items} == {"Acme"}
    for resolved in items:
        # The file itself is stored, not its path as a text note.
        stored = await save_data_item_to_storage(resolved)
        assert Path(get_data_file_path(stored)).is_relative_to(folder.resolve())


@pytest.mark.asyncio
async def test_documents_pin_keeps_every_document_type_of_a_plain_folder(
    monkeypatch, strict_sources_env
):
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setenv("ACCEPT_LOCAL_FILE_PATH", "true")
    folder = strict_sources_env / "1"
    _write_code_project(folder)
    (folder / "go.mod").unlink()

    items = await resolve_data_directories(str(folder))

    assert _file_names(items) == ["README.md", "guide.md", "notes.txt"]


@pytest.mark.asyncio
async def test_documents_pin_refuses_a_code_graph_only_add(monkeypatch):
    add_impl = importlib.import_module("cognee.api.v1.add.add")
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    monkeypatch.setattr(
        "cognee.modules.preflight.validate_provider_config",
        Mock(side_effect=RuntimeError("not refused")),
    )

    with pytest.raises(IngestionError, match="COGNEE_DOCUMENTS_ONLY"):
        await add_impl.add(
            "https://github.com/acme/repo",
            dataset_name="probe",
            codegraph_config={"include_documents": False},
        )


@pytest.mark.asyncio
async def test_documents_pin_takes_a_private_repositorys_documents(monkeypatch, tmp_path):
    add_impl = importlib.import_module("cognee.api.v1.add.add")
    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    folder = tmp_path / "clones" / "repo"
    folder.mkdir(parents=True)
    _write_code_project(folder)
    credentials = _fake_clone(monkeypatch, folder)
    dataset = SimpleNamespace(id=uuid.uuid4(), name="probe")
    resolved = AsyncMock(side_effect=RuntimeError("resolved"))
    monkeypatch.setattr("cognee.modules.preflight.validate_provider_config", Mock())
    monkeypatch.setattr("cognee.modules.migrations.startup.run_migrations_and_block", AsyncMock())
    monkeypatch.setattr(add_impl, "setup", AsyncMock())
    monkeypatch.setattr(
        add_impl,
        "resolve_authorized_user_dataset",
        AsyncMock(return_value=(SimpleNamespace(id=uuid.uuid4(), tenant_id=None), dataset)),
    )
    monkeypatch.setattr(add_impl, "resolve_dlt_sources", resolved)

    with pytest.raises(RuntimeError, match="resolved"):
        await add_impl.add(
            "https://github.com/acme/repo",
            dataset_name="probe",
            codegraph_config={"repo_credentials": "token"},
        )

    assert _file_names(resolved.await_args.args[0]) == ["README.md", "guide.md"]
    assert credentials == ["token"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec", ["HTTPS://gitlab.com/../../private", " https://gitlab.com/acme/repo?x=1"]
)
async def test_documents_of_a_url_come_from_a_clone_of_that_user(monkeypatch, tmp_path, spec):
    # Read as written, either spelling is a local path, not an address: it would be listed
    # from the server's own disk. And one user's clone is never another's.
    from cognee.tasks.code_graph.resolve_repo import is_remote_repo, owner_clones_dir

    monkeypatch.setenv("COGNEE_DOCUMENTS_ONLY", "true")
    calls = []

    async def resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        calls.append((spec, clones_dir))
        return tmp_path

    module = importlib.import_module("cognee.tasks.code_graph.resolve_repo")
    monkeypatch.setattr(module, "resolve_repo_source", resolve_repo_source)
    user = SimpleNamespace(id=uuid.uuid4(), tenant_id=None)

    await resolve_data_directories(spec, user=user)

    [(cloned, clones_dir)] = calls
    assert is_remote_repo(cloned)
    assert clones_dir == owner_clones_dir(user)
