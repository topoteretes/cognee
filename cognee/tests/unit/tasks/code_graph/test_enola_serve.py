"""Tests of the long-running enola processes, against the real enola binary.

The tests are skipped when the binary is not installed.
"""

import asyncio
import hashlib
import importlib
import json
import threading
import time
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio

from cognee.tasks.code_graph import enola_serve
from cognee.tests.utils.enola import commit_after_indexing, is_enola_installed

storage_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")


pytestmark = pytest.mark.skipif(not is_enola_installed(), reason="enola binary is not installed")


@pytest_asyncio.fixture
async def repos(enola_serve_sandbox, tmp_path):
    """Create two repositories."""
    # The module stores each checkout under its real path, and tmp_path can lie behind a symlink.
    first = tmp_path.resolve() / "first"
    (first / "billing").mkdir(parents=True)
    (first / "orders").mkdir()
    (first / "billing" / "__init__.py").write_text("")
    (first / "billing" / "invoice.py").write_text(
        "def make_invoice(amount):\n    total = amount * 2\n    return total\n"
    )
    (first / "orders" / "__init__.py").write_text("")
    (first / "orders" / "order.py").write_text(
        "from billing.invoice import make_invoice\n\n\n"
        "def place_order(amount):\n    return make_invoice(amount)\n"
    )
    second = tmp_path.resolve() / "second"
    second.mkdir()
    (second / "shipping.py").write_text("def ship_parcel(weight):\n    return weight + 1\n")

    yield first, second


@pytest.fixture
def snapshot_calls(monkeypatch):
    """Count the calls of ``generate_snapshot``. A call waits while ``release`` is cleared.

    A call that waits has not reached enola yet. A test that holds a refresh therefore
    shows what the module does during the refresh, and not what enola does.
    """
    state = SimpleNamespace(count=0, entered=asyncio.Event(), release=asyncio.Event())
    state.release.set()
    real_call_tool_in_session = enola_serve._call_tool_in_session

    async def count_and_hold_snapshot_call(record, tool, arguments):
        if tool == "generate_snapshot":
            state.count += 1
            state.entered.set()
            await state.release.wait()
        return await real_call_tool_in_session(record, tool, arguments)

    monkeypatch.setattr(enola_serve, "_call_tool_in_session", count_and_hold_snapshot_call)
    return state


@pytest.mark.asyncio
async def test_show_symbol_returns_the_body_of_the_function(repos):
    first, _ = repos

    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert answer["is_error"] is False
    assert "return make_invoice(amount)" in answer["text"]


@pytest.mark.asyncio
async def test_second_checkout_gets_its_own_process_and_the_first_is_not_loaded_again(
    repos, snapshot_calls
):
    first, second = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    first_process = enola_serve._checkouts[first].process

    second_answer = await enola_serve.call_tool(str(second), "show_symbol", {"name": "ship_parcel"})
    first_answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert enola_serve._checkouts[first].process is first_process
    assert first_process.subprocess.returncode is None
    assert enola_serve._checkouts[second].process is not first_process
    assert snapshot_calls.count == 2
    assert "return weight + 1" in second_answer["text"]
    assert "return make_invoice(amount)" in first_answer["text"]


@pytest.mark.asyncio
async def test_second_start_does_not_write_the_shared_files_again(repos, tmp_path):
    first, second = repos
    files = [tmp_path / "system" / "enola_serve" / name for name in ("token", "mcp-arch.yaml")]
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    written = [file.stat().st_mtime_ns for file in files]

    await enola_serve.call_tool(str(second), "show_symbol", {"name": "ship_parcel"})

    assert [file.stat().st_mtime_ns for file in files] == written


@pytest.mark.asyncio
async def test_process_refuses_the_folder_of_another_checkout(repos):
    first, second = repos

    answer = await enola_serve.call_tool(
        str(first), "generate_snapshot", {"repo_path": str(second)}
    )

    assert answer["is_error"] is True


@pytest.mark.asyncio
async def test_path_that_is_not_a_folder_raises_and_starts_no_process(repos, tmp_path):
    with pytest.raises(enola_serve.EnolaUnavailableError):
        await enola_serve.call_tool(str(tmp_path / "missing"), "show_symbol", {})

    assert not enola_serve._checkouts


@pytest.mark.asyncio
async def test_checkout_raises_when_local_file_paths_are_not_accepted(repos, monkeypatch):
    first, _ = repos
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", False)

    with pytest.raises(enola_serve.EnolaUnavailableError):
        await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})


@pytest.mark.asyncio
async def test_checkout_outside_the_allowed_roots_raises(repos, monkeypatch, tmp_path):
    first, _ = repos
    monkeypatch.setenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", str(tmp_path / "other"))

    with pytest.raises(enola_serve.EnolaUnavailableError):
        await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})


@pytest.mark.asyncio
async def test_checkout_inside_cognees_own_storage_raises_and_starts_no_process(repos, tmp_path):
    """The storage folders hold the data of every user. Ingestion never reads them as
    a source, and no caller may name one as a checkout."""
    system_root = tmp_path.resolve() / "system"
    (system_root / "databases").mkdir(parents=True)

    for checkout in (system_root, system_root / "databases"):
        with pytest.raises(enola_serve.EnolaUnavailableError, match="cognee's own storage"):
            await enola_serve.call_tool(str(checkout), "show_symbol", {})
        with pytest.raises(enola_serve.EnolaUnavailableError, match="cognee's own storage"):
            enola_serve.request_refresh(str(checkout))

    assert not enola_serve._checkouts


@pytest.mark.asyncio
async def test_a_recorded_path_is_read_where_caller_paths_are_refused(repos, monkeypatch):
    """A path cognee recorded itself was checked when the repository was added, so the
    check for a caller's path does not apply to it. It must still be a folder."""
    first, _second = repos
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", False)

    with pytest.raises(enola_serve.EnolaUnavailableError):
        enola_serve.resolve_checkout_path(str(first))
    path = enola_serve.recorded_checkout_path(str(first))
    answer = await enola_serve.call_tool_at(path, "show_symbol", {"name": "place_order"})

    assert path == first and "return make_invoice(amount)" in answer["text"]
    with pytest.raises(enola_serve.EnolaUnavailableError, match="is not a folder"):
        enola_serve.recorded_checkout_path(str(first / "missing"))


@pytest.mark.asyncio
async def test_a_changed_file_is_indexed_again_before_the_next_question(repos, snapshot_calls):
    first, _second = repos
    await enola_serve.ensure_index_current(first)
    assert snapshot_calls.count == 1

    # Nothing changed: the index is current and enola is not asked for a new one.
    await enola_serve.ensure_index_current(first)
    assert snapshot_calls.count == 1

    (first / "billing" / "invoice.py").write_text(
        "def make_invoice(amount):\n    return amount * 3\n\n\ndef void_invoice():\n    return 0\n"
    )
    await enola_serve.ensure_index_current(first)

    assert snapshot_calls.count == 2
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "void_invoice"})
    assert "return 0" in answer["text"]


@pytest.mark.asyncio
async def test_an_index_that_enola_does_not_refresh_is_not_taken_for_current(repos, monkeypatch):
    first, _second = repos
    await enola_serve.ensure_index_current(first)
    (first / "orders" / "order.py").write_text("def place_order(amount):\n    return amount\n")

    async def failing(record):
        return {"is_error": True, "text": "enola is out of memory"}

    monkeypatch.setattr(enola_serve, "_generate_snapshot", failing)

    with pytest.raises(enola_serve.EnolaUnavailableError, match="did not refresh"):
        await enola_serve.ensure_index_current(first)


@pytest.mark.asyncio
async def test_a_file_that_changes_while_the_index_is_built_does_not_fail_the_wait(
    repos, snapshot_calls
):
    """A file that changes all the time, such as the database of a running server,
    would otherwise make every wait fail."""
    first, _second = repos
    await enola_serve.ensure_index_current(first)
    (first / "orders" / "order.py").write_text("def place_order(amount):\n    return amount\n")

    snapshot_calls.release.clear()
    snapshot_calls.entered.clear()
    wait = asyncio.create_task(enola_serve.ensure_index_current(first))
    await snapshot_calls.entered.wait()
    (first / "db.sqlite3").write_bytes(b"a row")
    snapshot_calls.release.set()
    await asyncio.wait_for(wait, timeout=30)

    assert snapshot_calls.count == 2
    assert await enola_serve.files_changed_since_index(first) == {"db.sqlite3"}


@pytest.mark.asyncio
async def test_changed_files_are_listed_without_waiting_for_a_new_index(repos, snapshot_calls):
    first, _second = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    assert await enola_serve.files_changed_since_index(first) == set()

    (first / "billing" / "invoice.py").write_text("def make_invoice(amount):\n    return amount\n")
    (first / "orders" / "order.py").unlink()
    (first / "notes.txt").write_text("A new file.\n")

    assert await enola_serve.files_changed_since_index(first) == {
        "billing/invoice.py",
        "orders/order.py",
        "notes.txt",
    }
    assert snapshot_calls.count == 1


@pytest.mark.asyncio
async def test_question_after_the_process_was_killed_starts_a_new_process(repos):
    first, _ = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    killed = enola_serve._checkouts[first].process.subprocess
    killed.kill()
    await killed.wait()

    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert enola_serve._checkouts[first].process.subprocess is not killed
    assert "return make_invoice(amount)" in answer["text"]


@pytest.mark.asyncio
async def test_question_after_a_failed_load_uses_the_same_session(repos):
    first, _ = repos
    intent_file = first / "enola-intent.yaml"
    intent_file.write_text(": : not yaml [")
    with pytest.raises(enola_serve.EnolaUnavailableError):
        await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    session_id = enola_serve._checkouts[first].session_id

    intent_file.unlink()
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert session_id is not None
    assert enola_serve._checkouts[first].session_id == session_id
    assert "return make_invoice(amount)" in answer["text"]


@pytest.mark.asyncio
async def test_question_whose_caller_stops_waiting_does_not_cancel_the_load(repos, snapshot_calls):
    first, _ = repos
    snapshot_calls.release.clear()
    question = asyncio.create_task(
        enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    )
    await snapshot_calls.entered.wait()

    question.cancel()
    with pytest.raises(asyncio.CancelledError):
        await question
    snapshot_calls.release.set()
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert snapshot_calls.count == 1
    assert "return make_invoice(amount)" in answer["text"]


@pytest.mark.asyncio
async def test_stop_while_enola_starts_ends_the_new_process(repos, monkeypatch):
    first, _ = repos
    started = []
    real_exec = asyncio.create_subprocess_exec

    async def start_and_record(*args, **kwargs):
        started.append(await real_exec(*args, **kwargs))
        return started[0]

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start_and_record)
    question = asyncio.create_task(enola_serve.call_tool(str(first), "show_symbol", {}))
    while not started:
        await asyncio.sleep(0)

    await enola_serve.stop()

    # wait() returns only when the process has ended.
    await asyncio.wait_for(started[0].wait(), timeout=10)
    with pytest.raises(asyncio.CancelledError):
        await question


@pytest.mark.asyncio
async def test_stop_ends_every_process_and_forgets_every_checkout(repos):
    first, second = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    await enola_serve.call_tool(str(second), "show_symbol", {"name": "ship_parcel"})
    subprocesses = [record.process.subprocess for record in enola_serve._checkouts.values()]

    await enola_serve.stop()

    assert len(subprocesses) == 2
    assert all(subprocess.returncode is not None for subprocess in subprocesses)
    assert not enola_serve._checkouts


@pytest.mark.asyncio
async def test_refresh_of_a_checkout_that_is_not_loaded_builds_the_index_once(
    repos, snapshot_calls
):
    first, _ = repos

    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert snapshot_calls.count == 1
    assert "return make_invoice(amount)" in answer["text"]


@pytest.mark.asyncio
async def test_two_refresh_requests_within_one_second_lead_to_one_snapshot(repos, snapshot_calls):
    first, _ = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    assert snapshot_calls.count == 1

    enola_serve.request_refresh(str(first))
    await asyncio.sleep(0.3)
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task

    assert snapshot_calls.count == 2


@pytest.mark.asyncio
async def test_a_refresh_that_finds_the_same_content_moves_the_index_time(repos, snapshot_calls):
    """enola keeps the date of its receipt when a build finds the same content (after
    ``git add`` or ``touch``); ``indexed_at`` still moves, to the start of that build."""
    first, _ = repos
    before = await enola_serve.call_tool(str(first), "snapshot_receipt", {})

    snapshot_calls.entered.clear()
    snapshot_calls.release.clear()
    enola_serve.request_refresh(str(first))
    await snapshot_calls.entered.wait()
    build_started = time.time()
    snapshot_calls.release.set()
    await enola_serve._checkouts[first].refresh_task
    after = await enola_serve.call_tool(str(first), "snapshot_receipt", {})

    assert after["text"] == before["text"]
    assert before["indexed_at"] < after["indexed_at"] <= build_started


@pytest.mark.asyncio
async def test_a_failed_refresh_keeps_the_index_time(repos, monkeypatch):
    first, _ = repos
    before = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    real_call_tool_in_session = enola_serve._call_tool_in_session

    async def failing_snapshot(record, tool, arguments):
        if tool == "generate_snapshot":
            return {"is_error": True, "text": "enola is out of memory"}
        return await real_call_tool_in_session(record, tool, arguments)

    monkeypatch.setattr(enola_serve, "_call_tool_in_session", failing_snapshot)
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    after = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert after["indexed_at"] == before["indexed_at"]


@pytest.mark.asyncio
async def test_question_is_answered_from_the_old_index_while_a_refresh_runs(repos, snapshot_calls):
    first, _ = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    with open(first / "billing" / "invoice.py", "a") as file:
        file.write("\n\ndef added(amount):\n    return amount + 41\n")

    snapshot_calls.release.clear()
    snapshot_calls.entered.clear()
    enola_serve.request_refresh(str(first))
    await snapshot_calls.entered.wait()
    during = await asyncio.wait_for(
        enola_serve.call_tool(str(first), "show_symbol", {"name": "added"}), timeout=10
    )
    enola_serve.request_refresh(str(first))
    snapshot_calls.release.set()
    await enola_serve._checkouts[first].refresh_task
    after = await enola_serve.call_tool(str(first), "show_symbol", {"name": "added"})

    assert 'No symbols matching "added"' in during["text"]
    assert snapshot_calls.count == 3
    assert "amount + 41" in after["text"]


@pytest.mark.asyncio
async def test_baseline_and_refresh_report_a_cycle_and_leave_no_enola_folder(repos, tmp_path):
    first, _ = repos
    await enola_serve.call_tool(str(first), "set_baseline", {})
    # enola keeps the baseline on disk, so the test also shows that the
    # baseline outlasts the end of the process.
    baseline_process = enola_serve._checkouts[first].process.subprocess
    baseline_process.kill()
    await baseline_process.wait()
    with open(first / "billing" / "invoice.py", "a") as file:
        file.write(
            "\n\nfrom orders.order import place_order\n\n\n"
            "def refund(amount):\n    return place_order(-amount)\n"
        )

    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    diff = await enola_serve.call_tool(str(first), "diff_snapshot", {})

    assert enola_serve._checkouts[first].process.subprocess is not baseline_process
    assert "Cyclic dependency" in diff["text"]
    assert not (first / ".enola").exists()
    assert not (tmp_path / "home" / ".enola").exists()


def _hash_file(file) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


@pytest.mark.asyncio
async def test_status_gives_the_hash_of_each_indexed_file_and_none_for_another(repos):
    first, _ = repos
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    state = enola_serve.index_state(str(first), ["billing/invoice.py", "billing/missing.py"])

    assert state == {
        "hashes": {
            "billing/invoice.py": _hash_file(first / "billing" / "invoice.py"),
            "billing/missing.py": None,
        },
        "indexed_at": answer["indexed_at"],
        "refreshing": False,
        "last_error": None,
    }


@pytest.mark.asyncio
async def test_status_keeps_the_old_hash_of_an_edited_file_until_the_refresh_ends(
    repos, snapshot_calls
):
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    old_hash = _hash_file(invoice)
    with open(invoice, "a") as file:
        file.write("\n\ndef added(amount):\n    return amount + 41\n")

    before = enola_serve.index_state(str(first), ["billing/invoice.py"])
    snapshot_calls.release.clear()
    snapshot_calls.entered.clear()
    enola_serve.request_refresh(str(first))
    await snapshot_calls.entered.wait()
    during = enola_serve.index_state(str(first), ["billing/invoice.py"])
    snapshot_calls.release.set()
    await enola_serve._checkouts[first].refresh_task
    after = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert before["hashes"]["billing/invoice.py"] == old_hash
    assert before["refreshing"] is False
    assert during["hashes"]["billing/invoice.py"] == old_hash
    assert during["refreshing"] is True
    assert after["hashes"]["billing/invoice.py"] == _hash_file(invoice) != old_hash
    assert after["refreshing"] is False


@pytest.mark.asyncio
async def test_failed_refresh_reports_its_error_and_keeps_the_old_hashes(repos):
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    old_hash = _hash_file(invoice)
    with open(invoice, "a") as file:
        file.write("\n\ndef added(amount):\n    return amount + 41\n")
    intent_file = first / "enola-intent.yaml"
    intent_file.write_text(": : not yaml [")

    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    failed = enola_serve.index_state(str(first), ["billing/invoice.py"])
    intent_file.unlink()
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    fixed = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert failed["hashes"]["billing/invoice.py"] == old_hash
    assert failed["last_error"]
    assert fixed["hashes"]["billing/invoice.py"] == _hash_file(invoice)
    assert fixed["last_error"] is None


@pytest.mark.asyncio
async def test_unreadable_snapshot_description_leaves_no_hashes(repos, monkeypatch):
    """enola already answers from the new index, so the old hashes would name the wrong
    content."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    loaded = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    with open(invoice, "a") as file:
        file.write("\n\ndef added(amount):\n    return amount + 41\n")

    def fail_to_read(path):
        raise ValueError("not valid JSON")

    monkeypatch.setattr(enola_serve, "_read_file_hashes", fail_to_read)
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    state = enola_serve.index_state(str(first), ["billing/invoice.py"])
    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert state["hashes"]["billing/invoice.py"] is None
    assert state["indexed_at"] == answer["indexed_at"] > loaded["indexed_at"]
    assert state["last_error"].startswith("cannot read the files of the new index")


@pytest.mark.asyncio
async def test_status_gives_the_old_time_with_the_old_hashes_while_the_new_ones_are_read(
    repos, monkeypatch
):
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    loaded = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    old_hash = _hash_file(invoice)
    with open(invoice, "a") as file:
        file.write("\n\ndef added(amount):\n    return amount + 41\n")
    read_file_hashes = enola_serve._read_file_hashes
    seen = []

    def read_while_watching(path):
        seen.append(enola_serve.index_state(str(first), ["billing/invoice.py"]))
        return read_file_hashes(path)

    monkeypatch.setattr(enola_serve, "_read_file_hashes", read_while_watching)
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    after = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert seen[0]["indexed_at"] == loaded["indexed_at"]
    assert seen[0]["hashes"]["billing/invoice.py"] == old_hash
    assert after["indexed_at"] > loaded["indexed_at"]
    assert after["hashes"]["billing/invoice.py"] == _hash_file(invoice)


def _add_function(file) -> None:
    with open(file, "a") as appended:
        appended.write("\n\ndef added(amount):\n    return amount + 41\n")


@pytest.mark.asyncio
async def test_question_without_files_has_no_hashes(repos):
    first, _ = repos

    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    assert set(answer) == {"is_error", "text", "indexed_at"}


@pytest.mark.asyncio
async def test_question_with_files_gives_the_hashes_status_gives(repos):
    first, _ = repos
    files = ["billing/invoice.py", "billing/missing.py"]

    answer = await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"}, files)

    assert "return make_invoice(amount)" in answer["text"]
    assert answer["hashes"] == {
        "billing/invoice.py": _hash_file(first / "billing" / "invoice.py"),
        "billing/missing.py": None,
    }
    assert answer["hashes"] == enola_serve.index_state(str(first), files)["hashes"]


@pytest.mark.asyncio
async def test_question_while_a_refresh_runs_gives_the_old_hashes_with_the_old_answer(
    repos, snapshot_calls
):
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    old_hash = _hash_file(invoice)
    _add_function(invoice)

    snapshot_calls.release.clear()
    snapshot_calls.entered.clear()
    enola_serve.request_refresh(str(first))
    await snapshot_calls.entered.wait()
    during = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )
    snapshot_calls.release.set()
    await enola_serve._checkouts[first].refresh_task
    after = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )

    assert 'No symbols matching "added"' in during["text"]
    assert during["hashes"] == {"billing/invoice.py": old_hash}
    assert "amount + 41" in after["text"]
    assert after["hashes"] == {"billing/invoice.py": _hash_file(invoice)} != during["hashes"]


@pytest.mark.asyncio
async def test_answer_from_the_new_index_never_has_the_old_hashes(repos, monkeypatch):
    """The race: enola answers from the new index, and the record still has the old hashes."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    old_hash = _hash_file(invoice)
    _add_function(invoice)
    read_file_hashes = enola_serve._read_file_hashes
    reading, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def hold_the_reading(path):
        # enola has returned from the build here, so it answers from the new index.
        loop.call_soon_threadsafe(reading.set)
        release.wait()
        return read_file_hashes(path)

    monkeypatch.setattr(enola_serve, "_read_file_hashes", hold_the_reading)
    enola_serve.request_refresh(str(first))
    try:
        await reading.wait()
        status = enola_serve.index_state(str(first), ["billing/invoice.py"])
        during = await enola_serve.call_tool(
            str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
        )
    finally:
        release.set()
    await enola_serve._checkouts[first].refresh_task
    after = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )

    assert status["hashes"] == {"billing/invoice.py": old_hash}
    assert "amount + 41" in during["text"]
    assert during["hashes"] is None
    assert "amount + 41" in after["text"]
    assert after["hashes"] == {"billing/invoice.py": _hash_file(invoice)}


def _run_during_question(monkeypatch, tool, before_answer, after_answer):
    """Run ``before_answer`` just before enola answers ``tool``, and ``after_answer`` just after."""
    real_call_tool_in_session = enola_serve._call_tool_in_session

    async def call_and_run(record, called, arguments):
        if called != tool:
            return await real_call_tool_in_session(record, called, arguments)
        await before_answer()
        answer = await real_call_tool_in_session(record, called, arguments)
        await after_answer()
        return answer

    monkeypatch.setattr(enola_serve, "_call_tool_in_session", call_and_run)


@pytest.mark.asyncio
async def test_answer_from_the_old_index_never_has_the_new_hashes(repos, monkeypatch):
    """A refresh ends between enola's answer and the reading of the hashes on record."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})

    async def do_nothing():
        pass

    async def refresh():
        _add_function(invoice)
        enola_serve.request_refresh(str(first))
        await enola_serve._checkouts[first].refresh_task

    _run_during_question(monkeypatch, "show_symbol", do_nothing, refresh)
    answer = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )

    assert 'No symbols matching "added"' in answer["text"]
    assert enola_serve.index_state(str(first), ["billing/invoice.py"])["hashes"] == {
        "billing/invoice.py": _hash_file(invoice)
    }
    assert answer["hashes"] is None


@pytest.mark.asyncio
async def test_answer_between_two_refreshes_never_has_the_hashes_around_them(repos, monkeypatch):
    """The index changes and changes back during a question, so its id is the same
    before and after the question, and the answer comes from the index in between."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    original = invoice.read_text()
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    record = enola_serve._checkouts[first]
    id_before = record.snapshot_id

    async def add():
        _add_function(invoice)
        enola_serve.request_refresh(str(first))
        await record.refresh_task

    async def take_back():
        invoice.write_text(original)
        enola_serve.request_refresh(str(first))
        await record.refresh_task

    _run_during_question(monkeypatch, "show_symbol", add, take_back)
    answer = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )

    assert "amount + 41" in answer["text"]
    assert record.snapshot_id == id_before
    assert record.file_hashes["billing/invoice.py"] == _hash_file(invoice)
    assert answer["hashes"] is None


@pytest.mark.asyncio
async def test_question_gives_no_hashes_when_those_of_the_index_cannot_be_read(repos, monkeypatch):
    first, _ = repos

    def fail_to_read(path):
        raise OSError("disk full")

    monkeypatch.setattr(enola_serve, "_read_file_hashes", fail_to_read)
    answer = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "place_order"}, ["billing/invoice.py"]
    )

    assert "return make_invoice(amount)" in answer["text"]
    assert answer["hashes"] is None


@pytest.mark.asyncio
async def test_answer_has_no_hashes_when_enola_gives_no_id_of_its_index(repos, monkeypatch):
    """enola answers from the new index, the record still has the old hashes, and
    enola gives no id at any time: no id on both sides is not the same index."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    real_call_tool_in_session = enola_serve._call_tool_in_session

    async def give_no_receipt(record, tool, arguments):
        if tool == "snapshot_receipt":
            return {"is_error": True, "text": "unknown tool"}
        return await real_call_tool_in_session(record, tool, arguments)

    monkeypatch.setattr(enola_serve, "_call_tool_in_session", give_no_receipt)
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    _add_function(invoice)
    read_file_hashes = enola_serve._read_file_hashes
    reading, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def hold_the_reading(path):
        loop.call_soon_threadsafe(reading.set)
        release.wait()
        return read_file_hashes(path)

    monkeypatch.setattr(enola_serve, "_read_file_hashes", hold_the_reading)
    enola_serve.request_refresh(str(first))
    try:
        await reading.wait()
        during = await enola_serve.call_tool(
            str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
        )
    finally:
        release.set()
    await enola_serve._checkouts[first].refresh_task

    assert "amount + 41" in during["text"]
    assert during["hashes"] is None


@pytest.mark.asyncio
async def test_status_gives_no_old_hashes_when_the_id_of_the_new_index_cannot_be_read(
    repos, monkeypatch
):
    """The build succeeded, so enola answers from the new index; the old hashes and
    the old time must not stay on record when reading its id fails."""
    first, _ = repos
    invoice = first / "billing" / "invoice.py"
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    record = enola_serve._checkouts[first]
    indexed_at = record.indexed_at
    _add_function(invoice)

    async def fail_to_read(record):
        raise aiohttp.ClientConnectionError("connection reset")

    with monkeypatch.context() as patched:
        patched.setattr(enola_serve, "_read_snapshot_id", fail_to_read)
        enola_serve.request_refresh(str(first))
        await record.refresh_task
    state = enola_serve.index_state(str(first), ["billing/invoice.py"])
    answer = await enola_serve.call_tool(
        str(first), "show_symbol", {"name": "added"}, ["billing/invoice.py"]
    )

    assert "amount + 41" in answer["text"]
    assert state["hashes"] == {"billing/invoice.py": None}
    assert state["indexed_at"] > indexed_at
    assert state["last_error"].startswith("cannot read the files of the new index")
    assert answer["hashes"] is None


@pytest.mark.asyncio
async def test_new_file_has_no_hash_until_a_refresh_and_a_deleted_file_none_after_it(repos):
    first, _ = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    (first / "billing" / "tax.py").write_text("def tax(amount):\n    return amount / 5\n")
    (first / "orders" / "order.py").unlink()

    before = enola_serve.index_state(str(first), ["billing/tax.py", "orders/order.py"])
    enola_serve.request_refresh(str(first))
    await enola_serve._checkouts[first].refresh_task
    after = enola_serve.index_state(str(first), ["billing/tax.py", "orders/order.py"])

    assert before["hashes"]["billing/tax.py"] is None
    assert before["hashes"]["orders/order.py"] is not None
    assert after["hashes"]["billing/tax.py"] == _hash_file(first / "billing" / "tax.py")
    assert after["hashes"]["orders/order.py"] is None


@pytest.mark.asyncio
async def test_status_of_a_checkout_without_an_index_has_no_hashes_and_starts_nothing(repos):
    first, _ = repos

    state = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert state == {
        "hashes": {"billing/invoice.py": None},
        "indexed_at": None,
        "refreshing": False,
        "last_error": None,
    }
    assert not enola_serve._checkouts


@pytest.mark.asyncio
async def test_status_after_a_restart_has_no_hashes_until_the_checkout_is_loaded(repos):
    first, _ = repos
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    await enola_serve.stop()

    after_stop = enola_serve.index_state(str(first), ["billing/invoice.py"])
    await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    loaded = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert after_stop["hashes"]["billing/invoice.py"] is None
    assert loaded["hashes"]["billing/invoice.py"] == _hash_file(first / "billing" / "invoice.py")


@pytest.mark.asyncio
async def test_status_reports_why_enola_did_not_start_for_a_question(repos, monkeypatch, tmp_path):
    first, _ = repos
    monkeypatch.setattr(enola_serve, "find_enola_binary", lambda: str(tmp_path / "no-enola"))

    with pytest.raises(OSError):
        await enola_serve.call_tool(str(first), "show_symbol", {"name": "place_order"})
    state = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert state["hashes"] == {"billing/invoice.py": None}
    assert state["refreshing"] is False
    assert "no-enola" in state["last_error"]


@pytest.mark.asyncio
async def test_status_raises_when_local_file_paths_are_not_accepted(repos, monkeypatch):
    first, _ = repos
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", False)

    with pytest.raises(enola_serve.EnolaUnavailableError):
        enola_serve.index_state(str(first), ["billing/invoice.py"])


# -- A commit after the index was built ---------------------------------------------------


@pytest.mark.asyncio
async def test_answers_are_json_after_a_commit(repos):
    """enola then puts a notice before every answer, and callers read the text as JSON."""
    first, _ = repos
    await commit_after_indexing(first)

    answer = await enola_serve.call_tool(str(first), "locate", {"names": ["place_order"]})

    assert answer["is_error"] is False
    [found] = json.loads(answer["text"])["names"]
    assert found["symbols"][0]["file"] == "orders/order.py"


@pytest.mark.asyncio
async def test_a_refresh_after_a_commit_that_changed_no_file_reads_the_hashes(repos):
    """enola keeps its index then, and with it the notice."""
    first, _ = repos
    await commit_after_indexing(first)

    await enola_serve.call_tool(str(first), "generate_snapshot", {"repo_path": str(first)})
    await enola_serve._generate_snapshot(enola_serve._checkouts[first])
    state = enola_serve.index_state(str(first), ["billing/invoice.py"])

    assert state["last_error"] is None
    assert state["hashes"]["billing/invoice.py"] == _hash_file(first / "billing" / "invoice.py")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("\u26a0\ufe0f Snapshot may be stale: a (commit moved). Run x.\n\n{}", "{}"),
        ("\u26a0 Snapshot may be stale: a (commit moved).\n# Impact: f\n", "# Impact: f\n"),
        ("{}", "{}"),
        # Only at the start: source code in an answer can hold the same words.
        ("def f():\n    # \u26a0\ufe0f Snapshot may be stale: a\n", None),
        ("", ""),
    ],
)
def test_only_a_notice_at_the_start_is_removed(text, expected):
    assert enola_serve._STALE_NOTICE.sub("", text, count=1) == (
        text if expected is None else expected
    )
