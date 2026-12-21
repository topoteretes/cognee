import importlib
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
    # Hermetic suite: developer shells may export strict mode (FR-0029 note);
    # strict tests opt back in with setenv("true").
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")
    return home


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    # FR-0033: folder ingests require a .cogneeignore at the root (empty is valid).
    (folder / ".cogneeignore").write_text("")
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
    # FR-0033: directory filters (root file, inline exclude) still do not apply
    # to files named directly — only the built-in deny layer does (below).
    named = [str(tree / "report.pdf"), str(tree / "notes.md")]
    (tree / ".cogneeignore").write_text("*\n")
    resolved = await resolve_data_directories(named, exclude=["*.pdf"])
    assert sorted(resolved) == sorted(str(Path(p).resolve()) for p in named)


@pytest.mark.asyncio
async def test_named_built_in_junk_is_denied_without_strict_mode(tree):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError

    for name in (".env", ".DS_Store"):
        with pytest.raises(CogneeIgnoreRequiredError) as exc:
            await resolve_data_directories(str(tree / name))
        assert exc.value.code == "cogneeignore_denied"
        assert exc.value.status_code == 400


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
    # The seeded empty .cogneeignore is itself built-in-skipped; nothing else is.
    assert not [
        r
        for r in caplog.records
        if "Skipped " in r.getMessage() and ".cogneeignore" not in r.getMessage()
    ]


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


# The team's global.cogneeignore (FR-0026)


def _team_global_ignore(isolated_home: Path, root: Path) -> CogneeIgnore:
    team_file = (
        Path(__file__).resolve().parents[5]
        / "distributed"
        / "deploy"
        / "team"
        / "global.cogneeignore"
    )
    (isolated_home / ".cognee").mkdir()
    (isolated_home / ".cognee" / ".cogneeignore").write_text(team_file.read_text(encoding="utf-8"))
    return CogneeIgnore(root)


@pytest.mark.parametrize(
    "relative",
    [
        "OPENSRC/cognee/.local-cache/uv/archive-v0/abc/locust/webui/dist/report.html",
        "proj/.venv-runtime/lib/python3.13/site-packages/pkg/README.md",
        "proj/myenv/lib/python3.13/site-packages/pkg/README.md",
        "proj/.tox/py313/lib/README.md",
        "proj/.pytest_cache/README.md",
        "proj/.mypy_cache/3.13/index.html",
        "proj/htmlcov/index.html",
        "OPENSRC/visa/build/lib/pkg/rules/scoring.md",
        "ProjectMeta-worktrees/td-0071-2026-11-13T19-19-58/docs/a.md",
        "proj/.terraform/providers/README.md",
        "proj/infra/prod.tfstate",
        "proj/infra/prod.tfstate.backup",
    ],
)
def test_team_global_ignore_skips_environments_and_caches(isolated_home, root, relative):
    ignore = _team_global_ignore(isolated_home, root)

    assert ignore.should_skip(root / relative)[0] is True


@pytest.mark.parametrize(
    "relative",
    [
        "OPENSRC/Laptop-Setup/ohmyzsh/plugins/virtualenv/README.md",
        "proj/docs/build/guide.md",
        "proj/docs/dist/notes.md",
        "proj/README.md",
    ],
)
def test_team_global_ignore_keeps_legitimate_documents(isolated_home, root, relative):
    ignore = _team_global_ignore(isolated_home, root)

    assert ignore.should_skip(root / relative) == (False, "")


# Directory pruning (FR-0026): ignored directories are never entered


def test_should_prune_ignored_directories_but_not_others(root):
    ignore = CogneeIgnore(root, exclude=["scratch/", "!keep/"])

    assert ignore.should_prune(root / "node_modules") is True  # built-in
    assert ignore.should_prune(root / "pkg" / "node_modules") is True  # at any depth
    assert ignore.should_prune(root / "scratch") is True
    assert ignore.should_prune(root / "docs") is False
    assert ignore.should_prune(root / "keep") is False


def test_a_directory_named_like_a_file_rule_is_still_judged_like_the_files_inside(root):
    ignore = CogneeIgnore(root, exclude=["!notes/", "*.log"])

    assert ignore.should_prune(root / "notes") is False
    assert ignore.should_prune(root / "app.log") is True  # same verdict should_skip gives


def test_pruning_matches_the_per_file_verdict_for_every_file_below(tree_with_ignored_dirs):
    base, ignore = tree_with_ignored_dirs
    pruned = {p for p in base.rglob("*") if p.is_dir() and ignore.should_prune(p)}

    for file in base.rglob("*"):
        if file.is_file() and any(parent in pruned for parent in file.parents):
            assert ignore.should_skip(file)[0] is True


@pytest.fixture
def tree_with_ignored_dirs(root):
    _touch(
        root,
        "docs/a.md",
        "node_modules/pkg/README.md",
        "node_modules/pkg/deep/more/README.md",
        ".local-cache/uv/archive/README.md",
        "app/.venv/lib/site/README.md",
        "app/guide.md",
    )
    (root / ".cogneeignore").write_text(".local-cache/\n")
    return root, CogneeIgnore(root)


def test_the_walk_never_enters_ignored_directories(tree_with_ignored_dirs, monkeypatch):
    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")

    base, ignore = tree_with_ignored_dirs
    entered: list[str] = []
    real_walk = module.os.walk

    def recording_walk(path, *args, **kwargs):
        for current, dirs, files in real_walk(path, *args, **kwargs):
            entered.append(current)
            yield current, dirs, files

    monkeypatch.setattr(module.os, "walk", recording_walk)

    found = sorted(
        p.relative_to(base).as_posix() for p in module.iter_repository_files(base, True, ignore)
    )

    assert not any("node_modules" in e or ".local-cache" in e or ".venv" in e for e in entered)
    assert "docs/a.md" in found and "app/guide.md" in found
    assert not any("node_modules" in f or ".local-cache" in f for f in found)


def test_the_walk_without_an_ignore_still_lists_everything(tree_with_ignored_dirs):
    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")

    base, _ = tree_with_ignored_dirs

    found = {p.relative_to(base).as_posix() for p in module.iter_repository_files(base, True)}

    assert "node_modules/pkg/README.md" in found


def test_listing_gives_the_same_files_as_before_and_reports_pruned_directories(
    tree_with_ignored_dirs, caplog
):
    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")

    base, _ = tree_with_ignored_dirs
    with caplog.at_level(logging.INFO):
        listed = module.list_local_directory_files(base, ingesting=False)
        ignore = CogneeIgnore(base)
        list(module.iter_repository_files(base, True, ignore))

    assert sorted(Path(p).relative_to(base).as_posix() for p in listed) == [
        "app/guide.md",
        "docs/a.md",
    ]
    summary = ignore.summary()
    assert summary is not None and summary.startswith("Skipped ")
    assert "ignored directories not listed" in summary


# The pre-ingest update check (FR-0026): documents-only reads prose only, and a vanished file
# does not abort the request


def test_update_check_lists_only_prose_files_for_a_documents_only_ingest(root, monkeypatch):
    from cognee.tasks.ingestion.refuse_changed_existing_documents import _local_files

    # data/dump.sql stands in for a non-prose file; *.sqlite is built-in-denied since FR-0033.
    _touch(root, "docs/a.md", "docs/b.mdx", "docs/c.html", "src/app.py", "data/dump.sql", "x.json")
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")

    everything = {p.relative_to(root).as_posix() for p in _local_files(root)}
    prose = {p.relative_to(root).as_posix() for p in _local_files(root, documents_only=True)}

    assert {"src/app.py", "data/dump.sql", "x.json"} <= everything
    assert prose == {"docs/a.md", "docs/b.mdx", "docs/c.html"}


@pytest.mark.asyncio
async def test_update_check_skips_a_file_that_vanished_after_listing(root, monkeypatch):
    module = importlib.import_module("cognee.tasks.ingestion.refuse_changed_existing_documents")
    _touch(root, "keep.md")
    gone = root / "databases" / "cache.db-shm"  # listed, then removed before it was read
    monkeypatch.setattr(
        module, "_local_files", lambda item, documents_only=False: [gone, root / "keep.md"]
    )

    by_location, by_name = await module._origins([str(root)], documents_only=True)

    assert list(by_location) == [(root / "keep.md").as_uri()]
    assert by_name == {}


def test_team_global_ignore_skips_the_hosts_own_cognee_runtime_directory(isolated_home, root):
    ignore = _team_global_ignore(isolated_home, root)

    assert ignore.should_skip(root / "OPENSRC/cognee/.cognee_system/databases/cache.db-shm")[0]


# documents_only travels in the ingest scope (FR-0026): the pipeline's up-front expansion of a
# directory must not turn every file of a repository into a work item


@pytest.mark.asyncio
async def test_scope_makes_a_directory_resolve_to_prose_only(root, monkeypatch):
    from cognee.tasks.ingestion.ignore import ingest_ignore_scope

    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")
    _touch(root, "docs/a.md", "docs/b.mdx", "docs/c.html", "src/app.py", "data/x.json")
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")

    with ingest_ignore_scope(None, True, documents_only=True):
        resolved = await module.resolve_data_directories([str(root)])

    assert _names(resolved, root) == ["docs/a.md", "docs/b.mdx", "docs/c.html"]


@pytest.mark.asyncio
async def test_without_the_scope_a_directory_still_resolves_to_every_file(root, monkeypatch):
    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")
    _touch(root, "docs/a.md", "src/app.py")
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")

    resolved = await module.resolve_data_directories([str(root)])

    assert "src/app.py" in _names(resolved, root)


@pytest.mark.asyncio
async def test_an_explicit_argument_wins_over_the_scope(root, monkeypatch):
    from cognee.tasks.ingestion.ignore import ingest_ignore_scope

    module = importlib.import_module("cognee.tasks.ingestion.resolve_data_directories")
    _touch(root, "docs/a.md", "src/app.py")
    monkeypatch.setenv("COGNEE_STRICT_INGEST_PATHS", "false")

    with ingest_ignore_scope(None, True, documents_only=True):
        everything = await module.resolve_data_directories([str(root)], documents_only=False)

    assert "src/app.py" in _names(everything, root)


def test_the_scope_is_restored_and_two_argument_callers_still_work():
    from cognee.tasks.ingestion.ignore import (
        ingest_ignore_scope,
        scoped_documents_only,
        scoped_ignore_options,
    )

    assert scoped_documents_only() is False
    with ingest_ignore_scope(["x/"], False):  # the old two-argument form
        assert scoped_documents_only() is False
        assert scoped_ignore_options() == (["x/"], False)
        with ingest_ignore_scope(None, True, documents_only=True):
            assert scoped_documents_only() is True
        assert scoped_documents_only() is False
    assert scoped_ignore_options() == (None, True)


# --- FR-0033 reconcile gate ---------------------------------------------------


def _bare_root(tmp_path, name="bare"):
    folder = tmp_path / name
    folder.mkdir()
    _touch(folder, "a.md")
    return folder


def test_reconcile_denies_without_a_choice(tmp_path):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import reconcile_cogneeignore

    folder = _bare_root(tmp_path)
    with pytest.raises(CogneeIgnoreRequiredError) as exc:
        reconcile_cogneeignore(folder, surface="test")
    assert exc.value.code == "cogneeignore_denied"
    assert exc.value.status_code == 400
    assert not (folder / ".cogneeignore").exists()


def test_reconcile_default_installs_template_and_never_overwrites(tmp_path):
    from cognee.tasks.ingestion.ignore import (
        DEFAULT_COGNEEIGNORE_TEXT,
        reconcile_cogneeignore,
        validate_ignore_text,
    )

    folder = _bare_root(tmp_path)
    result = reconcile_cogneeignore(folder, choice="default", surface="test")
    assert result["state"] == "created"
    assert (folder / ".cogneeignore").read_text(encoding="utf-8") == DEFAULT_COGNEEIGNORE_TEXT
    assert validate_ignore_text(DEFAULT_COGNEEIGNORE_TEXT) == []
    # Second call: present, untouched even if the template would differ.
    (folder / ".cogneeignore").write_text("custom-after-create\n")
    again = reconcile_cogneeignore(folder, choice="default", surface="test")
    assert again["state"] == "present"
    assert (folder / ".cogneeignore").read_text(encoding="utf-8") == "custom-after-create\n"


def test_reconcile_custom_empty_is_valid_and_invalid_is_refused(tmp_path):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import reconcile_cogneeignore

    folder = _bare_root(tmp_path)
    result = reconcile_cogneeignore(folder, choice="custom", custom_text="", surface="test")
    assert result["state"] == "created"
    assert (folder / ".cogneeignore").read_text(encoding="utf-8") == ""

    other = _bare_root(tmp_path, name="other")
    with pytest.raises(CogneeIgnoreRequiredError) as exc:
        reconcile_cogneeignore(other, choice="custom", custom_text="[z-a]\n", surface="test")
    assert exc.value.code == "cogneeignore_invalid"
    assert not (other / ".cogneeignore").exists()


@pytest.mark.asyncio
async def test_resolve_blocks_folder_without_cogneeignore(tmp_path):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError

    folder = _bare_root(tmp_path)
    with pytest.raises(CogneeIgnoreRequiredError) as exc:
        await resolve_data_directories(str(folder))
    assert exc.value.code == "cogneeignore_denied"


@pytest.mark.asyncio
async def test_resolve_with_default_choice_creates_and_proceeds(tmp_path):
    from cognee.tasks.ingestion.ignore import ingest_ignore_scope

    folder = _bare_root(tmp_path)
    _touch(folder, ".DS_Store", "notes.tmp", "sub/b.md")
    with ingest_ignore_scope(None, True, cogneeignore_choice="default"):
        resolved = await resolve_data_directories(str(folder))
    assert (folder / ".cogneeignore").exists()
    assert _names(resolved, folder) == ["a.md", "sub/b.md"]


def test_nested_cogneeignore_applies_only_in_its_subtree(root):
    _touch(root, "sub/keep.md", "sub/skip.md", "top.md")
    (root / "sub" / ".cogneeignore").write_text("skip.md\n")
    ignore = CogneeIgnore(root)
    assert _skipped(ignore, root, "sub/skip.md")[0] is True
    assert _skipped(ignore, root, "sub/keep.md")[0] is False
    assert _skipped(ignore, root, "top.md")[0] is False


def test_built_in_cross_platform_junk_skips(root):
    for name in (
        ".Spotlight-V100/db",
        ".fseventsd/guid",
        ".AppleDouble/._a.md",
        "Thumbs.db:encryptable",
        "RECYCLER/x.md",
        ".directory",
        ".Trash-1000/x.md",
        ".hg/store",
        ".idea/workspace.xml",
        "notes.md~",
        ".aws_dummy",
    ):
        path = root / name if not name.startswith(".aws") else root / ".aws" / "credentials"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        skip, reason = CogneeIgnore(root).should_skip(path)
        assert skip and reason == REASON_BUILT_IN, (name, skip, reason)


@pytest.mark.asyncio
async def test_s3_folder_gate_creates_on_approve(s3_enabled):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import ingest_ignore_scope

    class _Writer:
        def __init__(self, store, path):
            self.store, self.path = store, path

        def __enter__(self):
            self.buffer = bytearray()
            return self

        def __exit__(self, *exc):
            self.store[self.path] = bytes(self.buffer)
            return False

        def write(self, data):
            self.buffer.extend(data)

    class _GateS3(_FakeS3):
        def __init__(self, keys):
            super().__init__(keys, ignore_text=None)
            self.written = {}

        def isdir(self, key):
            return key.rstrip("/").endswith("docs")

        def open(self, path, mode="rb"):
            assert mode == "wb"
            return _Writer(self.written, path)

    fake = _GateS3(["bucket/docs/a.md", "bucket/docs/.DS_Store"])
    s3_enabled(fake)

    with pytest.raises(CogneeIgnoreRequiredError):
        await resolve_data_directories("s3://bucket/docs")

    with ingest_ignore_scope(None, True, cogneeignore_choice="default"):
        resolved = await resolve_data_directories("s3://bucket/docs")
    assert resolved == ["s3://bucket/docs/a.md"]
    created = fake.written["bucket/docs/.cogneeignore"].decode()
    assert created.startswith("# cognee:generated v1")


def test_global_deny_cache_picks_up_file_edits(isolated_home):
    from cognee.tasks.ingestion.ignore import check_named_file_deny_rules

    global_dir = isolated_home / ".cognee"
    global_dir.mkdir()
    target = global_dir / ".cogneeignore"
    target.write_text("*.zzz1\n")
    assert check_named_file_deny_rules("x.zzz1")[0] is True
    target.write_text("*.yyy22222\n")
    assert check_named_file_deny_rules("x.zzz1")[0] is False
    assert check_named_file_deny_rules("x.yyy22222")[0] is True


def test_reconcile_detects_compressed_template_and_blocks(tmp_path):
    from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
    from cognee.tasks.ingestion.ignore import reconcile_cogneeignore

    folder = _bare_root(tmp_path)
    (folder / "cogneeignore.zip").write_bytes(b"PK\x03\x04 fake")
    with pytest.raises(CogneeIgnoreRequiredError) as exc:
        # Even an approved default creation must not bypass the unzip instruction.
        reconcile_cogneeignore(folder, choice="default", surface="test")
    assert exc.value.code == "cogneeignore_compressed"
    assert "Unzip" in str(exc.value)
    assert not (folder / ".cogneeignore").exists()
