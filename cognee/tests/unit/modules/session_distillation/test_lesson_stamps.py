"""Tests of lesson stamps and the gate's naming test against the real enola binary (SDK-2023).

The tests are skipped when the binary is not installed.
"""

import importlib

import pytest
import pytest_asyncio

from cognee.base_config import get_base_config
from cognee.infrastructure.files.utils.local_path_safety import ALLOWED_LOCAL_FILE_ROOTS_ENV
from cognee.modules.session_distillation.lesson_gate import (
    REASON_NAMES_NOTHING,
    is_copied,
    open_gate,
)
from cognee.modules.session_distillation.lesson_stamps import (
    STATUS_CHANGED,
    STATUS_MOVED,
    STATUS_NOT_CHECKED,
    STATUS_REMOVED,
    STATUS_SEVERAL_MATCHES,
    STATUS_UNCHANGED,
    lesson_status,
    stamp_statuses,
)
from cognee.tasks.code_graph import enola_serve
from cognee.tasks.code_graph.enola import EnolaNotInstalledError, find_enola_binary

storage_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")

LESSON = "Call `send_batch` in queue.py once per upload, because it retries on its own."


def _is_enola_installed() -> bool:
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


pytestmark = pytest.mark.skipif(not _is_enola_installed(), reason="enola binary is not installed")


@pytest_asyncio.fixture
async def repo(monkeypatch, tmp_path):
    """A repository with ``send_batch`` in ``queue.py``, in a server that reads local paths."""
    monkeypatch.setattr(get_base_config(), "system_root_directory", str(tmp_path / "system"))
    # enola takes the home folder from HOME, and on Windows from USERPROFILE.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", True)
    monkeypatch.delenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, raising=False)

    # enola stores each checkout under its real path, and tmp_path can lie behind a symlink.
    path = tmp_path.resolve() / "shop"
    path.mkdir()
    (path / "queue.py").write_text(
        "def send_batch(items):\n    for item in items:\n        print(item)\n    return len(items)\n"
    )
    (path / "README.md").write_text("# Shop\n\nA small shop.\n")
    yield path
    await enola_serve.stop()


async def _refresh(repo) -> None:
    """Index the checkout again, as a refresh after an edit does."""
    answer = await enola_serve.call_tool(str(repo), "generate_snapshot", {"repo_path": str(repo)})
    assert not answer["is_error"], answer["text"]


async def _stamps(repo) -> list[dict]:
    gate = await open_gate(str(repo))
    check = await gate.check_statement(LESSON, has_source=True)
    assert check.reason is None
    return check.stamps


@pytest.mark.asyncio
async def test_a_lesson_gets_a_stamp_for_the_function_and_the_file_it_names(repo):
    stamps = await _stamps(repo)
    assert [(stamp["kind"], stamp["file"]) for stamp in stamps] == [
        ("symbol", "queue.py"),
        ("file", "queue.py"),
    ]
    assert stamps[0]["name"] == "queue.send_batch" and stamps[0]["body_hash"]
    checked = await stamp_statuses(repo, stamps)
    assert [stamp["status"] for stamp in checked] == [STATUS_UNCHANGED, STATUS_UNCHANGED]
    assert lesson_status(checked) == {"stamp_status": STATUS_UNCHANGED}


@pytest.mark.asyncio
async def test_an_edited_body_makes_the_lesson_changed_after_a_refresh(repo):
    """SDK-2023, acceptance criterion 3."""
    stamps = await _stamps(repo)
    (repo / "queue.py").write_text(
        "def send_batch(items):\n    for item in items:\n        print(item, flush=True)\n"
        "    return len(items)\n"
    )
    await _refresh(repo)
    checked = await stamp_statuses(repo, stamps)
    assert [stamp["status"] for stamp in checked] == [STATUS_CHANGED, STATUS_CHANGED]
    assert lesson_status(checked) == {"stamp_status": STATUS_CHANGED}


@pytest.mark.asyncio
async def test_an_edit_without_a_refresh_is_seen_by_the_gate_and_by_the_stamps(repo):
    """Nobody asked enola for a new index after the edit (the plugin's hooks do, an SDK
    caller does not). The gate and the stamp check wait for one themselves, so a new
    function is known and a changed one reads ``changed``, like its file."""
    stamps = await _stamps(repo)
    (repo / "queue.py").write_text(
        "def send_batch(items):\n    for item in items:\n        print(item, flush=True)\n"
        "    return len(items)\n\n\ndef send_one(item):\n    return send_batch([item])\n"
    )

    gate = await open_gate(str(repo))
    check = await gate.check_statement(
        "Call `send_one` for a single item, because it wraps the batch call.", has_source=True
    )
    assert check.reason is None
    assert [stamp["name"] for stamp in check.stamps] == ["queue.send_one"]

    await enola_serve.ensure_index_current(repo)
    checked = await stamp_statuses(repo, stamps)
    assert [stamp["status"] for stamp in checked] == [STATUS_CHANGED, STATUS_CHANGED]


@pytest.mark.asyncio
async def test_a_function_in_a_file_changed_after_the_index_is_not_checked(repo):
    """The lessons request answers from enola's index without waiting for a new one, so a
    function whose file changed after that index does not read ``unchanged``."""
    stamps = await _stamps(repo)
    (repo / "queue.py").write_text(
        "def send_batch(items):\n    for item in items:\n        print(item, flush=True)\n"
        "    return len(items)\n"
    )
    changed = await enola_serve.files_changed_since_index(repo)
    assert changed == {"queue.py"}

    checked = await stamp_statuses(repo, stamps, changed)
    # The file is read from the disk, so its status is known.
    assert [stamp["status"] for stamp in checked] == [STATUS_NOT_CHECKED, STATUS_CHANGED]
    # A change that was checked says more than a stamp that was not checked.
    assert lesson_status(checked) == {"stamp_status": STATUS_CHANGED}
    assert lesson_status(checked[:1]) == {"stamp_status": STATUS_NOT_CHECKED}


@pytest.mark.asyncio
async def test_an_unchanged_checkout_is_not_indexed_again(repo, monkeypatch):
    await open_gate(str(repo))

    async def no_snapshot(record):
        raise AssertionError("the files did not change, so the index is current")

    monkeypatch.setattr(enola_serve, "_generate_snapshot", no_snapshot)
    await enola_serve.ensure_index_current(repo)
    assert await open_gate(str(repo)) is not None


@pytest.mark.asyncio
async def test_a_moved_function_is_moved_with_its_new_file(repo):
    stamps = await _stamps(repo)
    (repo / "queue.py").rename(repo / "jobs.py")
    await _refresh(repo)
    checked = await stamp_statuses(repo, stamps)
    assert checked[0]["status"] == STATUS_MOVED and checked[0]["moved_to"] == "jobs.py"
    # A file has no stamp of enola's, so a moved file reads as removed.
    assert checked[1]["status"] == STATUS_REMOVED
    assert lesson_status(checked) == {"stamp_status": STATUS_MOVED, "moved_to": "jobs.py"}


@pytest.mark.asyncio
async def test_a_deleted_function_is_removed(repo):
    stamps = await _stamps(repo)
    (repo / "queue.py").unlink()
    await _refresh(repo)
    checked = await stamp_statuses(repo, stamps)
    assert [stamp["status"] for stamp in checked] == [STATUS_REMOVED, STATUS_REMOVED]


@pytest.mark.asyncio
async def test_a_name_with_several_declarations_is_narrowed_by_the_named_file(repo):
    (repo / "other.py").write_text("def send_batch(items):\n    return 0\n")
    await _refresh(repo)
    gate = await open_gate(str(repo))

    narrowed = await gate.check_statement(LESSON, has_source=True)
    assert narrowed.stamps[0]["name"] == "queue.send_batch"

    several = await gate.check_statement(
        "Call `send_batch` once per upload, because it retries on its own.", has_source=True
    )
    assert several.reason is None and several.stamps == [{"kind": "symbol", "name": "send_batch"}]
    checked = await stamp_statuses(repo, several.stamps)
    assert lesson_status(checked) == {"stamp_status": STATUS_SEVERAL_MATCHES}

    # A file in which enola found the name changed after the index.
    (repo / "other.py").write_text("def send_batches(items):\n    return 0\n")
    changed = await enola_serve.files_changed_since_index(repo)
    checked = await stamp_statuses(repo, several.stamps, changed)
    assert lesson_status(checked) == {"stamp_status": STATUS_NOT_CHECKED}


@pytest.mark.asyncio
async def test_a_lesson_that_names_only_code_enola_does_not_find_names_nothing(repo):
    gate = await open_gate(str(repo))
    check = await gate.check_statement(
        "Call `no_such_function` in missing.py once, because it retries on its own.",
        has_source=True,
    )
    assert check.reason == REASON_NAMES_NOTHING


@pytest.mark.asyncio
async def test_the_gate_reads_the_projects_markdown_files(repo):
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# Guide\n\nNot an agent file.\n")
    (repo / "CLAUDE.md").write_text("# Rules\n\nRun the tests before a commit.\n")
    gate = await open_gate(str(repo))
    # CLAUDE.md is read for the copy test; a Markdown file that is no agent file or
    # README is not.
    assert is_copied("Run the tests before a commit.", gate.markdown_index)
    assert not is_copied("Not an agent file.", gate.markdown_index)
    # The gate knows the names the project's code writes.
    assert "send_batch" in gate.known_words


@pytest.mark.asyncio
async def test_no_gate_when_the_server_does_not_accept_local_paths(repo, monkeypatch):
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", False)
    assert await open_gate(str(repo)) is None
