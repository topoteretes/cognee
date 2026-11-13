import logging
from pathlib import Path, PurePosixPath

import pytest

from cognee.tasks.ingestion.ignore import (
    REASON_BUILT_IN,
    REASON_DIRECTORY,
    REASON_GLOBAL,
    REASON_INLINE,
    REASON_NO_LOADER,
    CogneeIgnore,
    ingest_ignore_scope,
)
from cognee.tasks.ingestion.refuse_changed_existing_documents import _local_files
from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", raising=False)
    return home


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def _touch(base: Path, *relative: str) -> None:
    for name in relative:
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")


def _skipped(ignore: CogneeIgnore, base: Path, name: str) -> tuple[bool, str]:
    return ignore.should_skip(base / name)


def _names(resolved: list[str], base: Path) -> list[str]:
    return sorted(Path(p).relative_to(base).as_posix() for p in resolved)


# Pattern matching


@pytest.mark.parametrize(
    ("pattern", "path", "expected"),
    [
        ("*.pdf", "a.pdf", True),
        ("*.pdf", "sub/deep/a.pdf", True),
        ("*.pdf", "a.pdfx", False),
        ("a?.txt", "ab.txt", True),
        ("a?.txt", "abc.txt", False),
        ("[ab].txt", "a.txt", True),
        ("[!ab].txt", "a.txt", False),
        ("drafts/", "drafts/a.md", True),
        ("drafts/", "x/drafts/a.md", True),
        ("drafts/", "drafts.md", False),
        ("/drafts/", "drafts/a.md", True),
        ("/drafts/", "x/drafts/a.md", False),
        ("sub/*.md", "sub/a.md", True),
        ("sub/*.md", "x/sub/a.md", False),
        ("sub/*.md", "sub/deep/a.md", False),
        ("**/a.md", "a.md", True),
        ("**/a.md", "x/y/a.md", True),
        ("sub/**", "sub/a.md", True),
        ("sub/**", "sub/x/a.md", True),
        ("sub/**/a.md", "sub/a.md", True),
        ("sub/**/a.md", "sub/x/y/a.md", True),
        ("# comment", "# comment", False),
        ("a.md", "a.md", True),
    ],
)
def test_pattern_matching(root, pattern, path, expected):
    _touch(root, path)
    ignore = CogneeIgnore(root, exclude=[pattern], use_default_ignores=False)
    assert ignore.should_skip(root / path)[0] is expected


def test_negation_reincludes_file(root):
    _touch(root, "a.pdf", "annual-report-2026.pdf")
    ignore = CogneeIgnore(
        root, exclude=["*.pdf", "!annual-report-2026.pdf"], use_default_ignores=False
    )
    assert _skipped(ignore, root, "a.pdf")[0] is True
    assert _skipped(ignore, root, "annual-report-2026.pdf")[0] is False


def test_file_in_ignored_directory_cannot_be_reincluded(root):
    _touch(root, "drafts/keep.md")
    ignore = CogneeIgnore(root, exclude=["drafts/", "!drafts/keep.md"], use_default_ignores=False)
    assert _skipped(ignore, root, "drafts/keep.md")[0] is True


def test_last_matching_pattern_wins(root):
    _touch(root, "a.pdf")
    ignore = CogneeIgnore(root, exclude=["!*.pdf", "*.pdf"], use_default_ignores=False)
    assert _skipped(ignore, root, "a.pdf")[0] is True


# Layering and precedence


def test_directory_file_is_applied(root):
    (root / ".cogneeignore").write_text("# skip drafts\ndrafts/\n*.mp4\n")
    _touch(root, "drafts/a.md", "clip.mp4", "keep.md")
    ignore = CogneeIgnore(root)
    assert _skipped(ignore, root, "drafts/a.md") == (True, REASON_DIRECTORY)
    assert _skipped(ignore, root, "clip.mp4") == (True, REASON_DIRECTORY)
    assert _skipped(ignore, root, "keep.md") == (False, "")


def test_global_file_is_layered_under_directory_file(root, isolated_home):
    (isolated_home / ".cognee").mkdir()
    (isolated_home / ".cognee" / ".cogneeignore").write_text("*.pdf\n*.wav\n")
    (root / ".cogneeignore").write_text("!keep.pdf\n*.mp4\n")
    _touch(root, "a.pdf", "keep.pdf", "a.wav", "a.mp4")
    ignore = CogneeIgnore(root)
    assert _skipped(ignore, root, "a.pdf") == (True, REASON_GLOBAL)
    assert _skipped(ignore, root, "a.wav") == (True, REASON_GLOBAL)
    assert _skipped(ignore, root, "a.mp4") == (True, REASON_DIRECTORY)
    assert _skipped(ignore, root, "keep.pdf")[0] is False


def test_inline_exclude_beats_directory_negation(root):
    (root / ".cogneeignore").write_text("!*.pdf\n")
    _touch(root, "a.pdf")
    ignore = CogneeIgnore(root, exclude=["*.pdf"], use_default_ignores=False)
    assert _skipped(ignore, root, "a.pdf") == (True, REASON_INLINE)


def test_directory_file_beats_built_in(root):
    (root / ".cogneeignore").write_text("!.env\n")
    _touch(root, ".env", ".env.local")
    ignore = CogneeIgnore(root)
    assert _skipped(ignore, root, ".env")[0] is False
    assert _skipped(ignore, root, ".env.local") == (True, REASON_BUILT_IN)


# Built-in defaults


@pytest.mark.parametrize(
    "path",
    [
        ".DS_Store",
        "sub/.DS_Store",
        "Thumbs.db",
        "thumbs.db",
        "desktop.ini",
        "._doc.txt",
        ".git/config",
        "__pycache__/m.cpython-312.txt",
        "m.pyc",
        "m.pyo",
        ".env",
        ".env.production",
        ".venv/lib/readme.md",
        "venv/readme.md",
        "node_modules/pkg/readme.md",
        "__MACOSX/doc.txt",
        ".cogneeignore",
    ],
)
def test_built_in_defaults_skip(root, path):
    _touch(root, path)
    assert _skipped(CogneeIgnore(root), root, path) == (True, REASON_BUILT_IN)


def test_built_in_defaults_do_not_skip_documents(root):
    _touch(root, "readme.md", "env.md", "venv_notes.md", "src/app.txt")
    ignore = CogneeIgnore(root)
    for name in ("readme.md", "env.md", "venv_notes.md", "src/app.txt"):
        assert _skipped(ignore, root, name)[0] is False


def test_use_default_ignores_false_disables_built_ins(root):
    _touch(root, ".DS_Store", ".env", "node_modules/a.md")
    ignore = CogneeIgnore(root, use_default_ignores=False)
    for name in (".DS_Store", ".env", "node_modules/a.md"):
        assert _skipped(ignore, root, name)[0] is False


def test_use_default_ignores_false_keeps_cogneeignore_files(root):
    (root / ".cogneeignore").write_text("*.pdf\n")
    _touch(root, "a.pdf")
    ignore = CogneeIgnore(root, use_default_ignores=False)
    assert _skipped(ignore, root, "a.pdf") == (True, REASON_DIRECTORY)


# Auto-skip (no loader)


def test_auto_skip_when_no_loader(root):
    _touch(root, "a.md", "b.xyz")
    ignore = CogneeIgnore(root, has_loader=lambda path: path.suffix != ".xyz")
    assert _skipped(ignore, root, "a.md") == (False, "")
    assert _skipped(ignore, root, "b.xyz") == (True, REASON_NO_LOADER)


def test_loader_probe_only_runs_for_files_that_survive_the_rules(root):
    _touch(root, "a.pdf")
    probed = []
    ignore = CogneeIgnore(
        root, exclude=["*.pdf"], has_loader=lambda path: probed.append(path) or True
    )
    assert _skipped(ignore, root, "a.pdf") == (True, REASON_INLINE)
    assert probed == []


def test_each_skip_is_logged_at_debug(root, caplog):
    _touch(root, "a.pdf")
    ignore = CogneeIgnore(root, exclude=["*.pdf"])
    with caplog.at_level(logging.DEBUG):
        ignore.should_skip(root / "a.pdf")
    assert any("a.pdf" in record.getMessage() for record in caplog.records)


# Summary


def test_summary_is_none_when_nothing_skipped(root):
    _touch(root, "a.md")
    ignore = CogneeIgnore(root)
    ignore.should_skip(root / "a.md")
    assert ignore.summary() is None


def test_summary_reports_count_and_distinct_reasons(root):
    (root / ".cogneeignore").write_text("*.pdf\n")
    _touch(root, ".DS_Store", "a.pdf", "b.pdf", "c.lock", "keep.md")
    ignore = CogneeIgnore(root, has_loader=lambda path: path.suffix != ".lock")
    for name in (".DS_Store", "a.pdf", "b.pdf", "c.lock", "keep.md"):
        ignore.should_skip(root / name)
    assert ignore.summary() == (
        "Skipped 4 files (1 built-in: .DS_Store; 2 .cogneeignore: *.pdf; 1 no loader: .lock)"
    )


def test_summary_singular_and_truncation(root):
    ignore = CogneeIgnore(root, has_loader=lambda path: False)
    _touch(root, "a.a1")
    ignore.should_skip(root / "a.a1")
    assert ignore.summary() == "Skipped 1 file (1 no loader: .a1)"

    for index in range(8):
        _touch(root, f"b.b{index}")
        ignore.should_skip(root / f"b.b{index}")
    assert ignore.summary().endswith(", ...)")


# Directory resolution


@pytest.fixture
def tree(root):
    _touch(
        root,
        "doc.txt",
        "report.pdf",
        "notes.md",
        "drafts/draft.md",
        "sub/nested.md",
        ".DS_Store",
        ".env",
        "__pycache__/x.txt",
        "node_modules/pkg/readme.md",
    )
    return root


@pytest.mark.asyncio
async def test_resolve_skips_built_ins_recursively(tree):
    resolved = await resolve_data_directories(str(tree))
    assert _names(resolved, tree) == [
        "doc.txt",
        "drafts/draft.md",
        "notes.md",
        "report.pdf",
        "sub/nested.md",
    ]


@pytest.mark.asyncio
async def test_resolve_skips_built_ins_non_recursively(tree):
    resolved = await resolve_data_directories(str(tree), include_subdirectories=False)
    assert _names(resolved, tree) == ["doc.txt", "notes.md", "report.pdf"]


@pytest.mark.asyncio
async def test_resolve_applies_exclude(tree):
    resolved = await resolve_data_directories(str(tree), exclude=["*.pdf", "drafts/"])
    assert _names(resolved, tree) == ["doc.txt", "notes.md", "sub/nested.md"]


@pytest.mark.asyncio
async def test_resolve_applies_cogneeignore_file(tree):
    (tree / ".cogneeignore").write_text("*.pdf\ndrafts/\n")
    resolved = await resolve_data_directories(str(tree))
    assert _names(resolved, tree) == ["doc.txt", "notes.md", "sub/nested.md"]


@pytest.mark.asyncio
async def test_resolve_negation_forces_built_in_file_in(tree):
    (tree / ".cogneeignore").write_text("!.env\n")
    resolved = await resolve_data_directories(str(tree))
    assert ".env" in _names(resolved, tree)


@pytest.mark.asyncio
async def test_resolve_without_default_ignores(tree):
    resolved = await resolve_data_directories(str(tree), use_default_ignores=False)
    names = _names(resolved, tree)
    assert {".DS_Store", ".env", "__pycache__/x.txt"} <= set(names)
    assert "node_modules/pkg/readme.md" in names


@pytest.mark.asyncio
async def test_resolve_uses_scoped_options(tree):
    with ingest_ignore_scope(["*.pdf"], False):
        resolved = await resolve_data_directories(str(tree))
    names = _names(resolved, tree)
    assert "report.pdf" not in names
    assert "node_modules/pkg/readme.md" in names

    # The scope ends with the block.
    assert "report.pdf" in _names(await resolve_data_directories(str(tree)), tree)


@pytest.mark.asyncio
async def test_explicit_arguments_override_scope(tree):
    with ingest_ignore_scope(["*.pdf"], True):
        resolved = await resolve_data_directories(str(tree), exclude=[])
    assert "report.pdf" in _names(resolved, tree)


@pytest.mark.asyncio
async def test_explicitly_named_files_bypass_all_filters(tree):
    named = [str(tree / ".env"), str(tree / ".DS_Store"), str(tree / "report.pdf")]
    (tree / ".cogneeignore").write_text("*\n")
    resolved = await resolve_data_directories(named, exclude=["*.pdf"])
    assert sorted(resolved) == sorted(str(Path(p).resolve()) for p in named)


@pytest.mark.asyncio
async def test_strict_mode_denies_explicitly_named_sensitive_files(tree, monkeypatch):
    from cognee.infrastructure.files.utils.local_path_safety import (
        ALLOWED_LOCAL_FILE_ROOTS_ENV,
        STRICT_INGEST_PATHS_ENV,
    )
    from cognee.modules.ingestion.exceptions import IngestionError

    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(tree.parent))
    monkeypatch.setenv(STRICT_INGEST_PATHS_ENV, "true")

    for name in (".env", ".DS_Store"):
        with pytest.raises(IngestionError) as exc:
            await resolve_data_directories(str(tree / name))
        assert exc.value.status_code == 400

    # Non-denied named file under allowed root remains allowed in strict mode.
    resolved = await resolve_data_directories(str(tree / "report.pdf"))
    assert str(Path(tree / "report.pdf").resolve()) in [str(Path(p).resolve()) for p in resolved]


@pytest.mark.asyncio
async def test_auto_skip_drops_files_without_a_loader(root):
    # A zip's magic number is recognised by content sniffing, and no loader handles it.
    _touch(root, "a.md")
    (root / "bundle.zip").write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    resolved = await resolve_data_directories(str(root))
    assert _names(resolved, root) == ["a.md"]


@pytest.mark.asyncio
async def test_summary_line_is_logged_once_per_walk(tree, caplog):
    with caplog.at_level(logging.INFO):
        await resolve_data_directories(str(tree), exclude=["*.pdf"])
    summaries = [r.getMessage() for r in caplog.records if "Skipped " in r.getMessage()]
    assert len(summaries) == 1
    assert "--exclude: *.pdf" in summaries[0]


@pytest.mark.asyncio
async def test_no_summary_when_nothing_is_skipped(root, caplog):
    _touch(root, "a.md")
    with caplog.at_level(logging.INFO):
        await resolve_data_directories(str(root))
    assert not [r for r in caplog.records if "Skipped " in r.getMessage()]


def test_update_check_lists_the_same_files_as_ingestion(tree):
    with ingest_ignore_scope(["*.pdf"], True):
        listed = _local_files(str(tree))
    assert sorted(p.relative_to(tree.resolve()).as_posix() for p in listed) == [
        "doc.txt",
        "drafts/draft.md",
        "notes.md",
        "sub/nested.md",
    ]


# S3


class _FakeS3:
    def __init__(self, keys, ignore_text=None):
        self._keys = keys
        self._ignore_text = ignore_text

    def glob(self, pattern):
        return list(self._keys)

    def ls(self, path):
        return list(self._keys)

    def isdir(self, key):
        return False

    def cat_file(self, key):
        if self._ignore_text is not None and key.endswith("/.cogneeignore"):
            return self._ignore_text.encode()
        raise FileNotFoundError(key)


@pytest.fixture
def s3_enabled(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    # The package re-exports the function under the module's name.
    module = import_module("cognee.tasks.ingestion.resolve_data_directories")

    config = SimpleNamespace(
        aws_access_key_id="k", aws_secret_access_key="s", aws_session_token=None
    )
    monkeypatch.setattr(module, "get_s3_config", lambda: config)

    def install(fake):
        import sys
        import types

        fake_module = types.ModuleType("s3fs")
        fake_module.S3FileSystem = lambda **_: fake
        monkeypatch.setitem(sys.modules, "s3fs", fake_module)

    return install


@pytest.mark.asyncio
async def test_s3_directory_walk_applies_the_same_filters(s3_enabled):
    keys = [
        "bucket/docs/a.md",
        "bucket/docs/report.pdf",
        "bucket/docs/.DS_Store",
        "bucket/docs/drafts/d.md",
        "bucket/docs/keep.mp4",
    ]
    s3_enabled(_FakeS3(keys, ignore_text="*.mp4\n"))
    resolved = await resolve_data_directories("s3://bucket/docs", exclude=["drafts/"])
    assert resolved == ["s3://bucket/docs/a.md", "s3://bucket/docs/report.pdf"]


@pytest.mark.asyncio
async def test_s3_file_named_directly_is_not_filtered(s3_enabled):
    s3_enabled(_FakeS3(["bucket/docs/.env"]))
    resolved = await resolve_data_directories("s3://bucket/docs/.env", include_subdirectories=False)
    assert resolved == ["s3://bucket/docs/.env"]


def test_ignore_accepts_non_local_roots():
    ignore = CogneeIgnore(
        PurePosixPath("bucket/docs"), exclude=["*.pdf"], directory_ignore_text="*.wav"
    )
    assert ignore.should_skip(PurePosixPath("bucket/docs/a.pdf")) == (True, REASON_INLINE)
    assert ignore.should_skip(PurePosixPath("bucket/docs/a.wav")) == (True, REASON_DIRECTORY)
