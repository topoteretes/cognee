"""Keep one ``enola serve`` process running for each checkout and pass questions to it.

The hooks of the Cognee plugin ask enola about a checkout on every read and
edit of a file. Each checkout has its own process, which answers from an index
that it keeps in memory. Three routes reach this module:

- ``POST /api/v1/enola/call`` passes one tool call to enola (``call_tool``). Given
  files, it also says which content of each the answering index holds.
- ``POST /api/v1/enola/refresh`` asks for a new index of a checkout after an
  edit (``request_refresh``).
- ``POST /api/v1/enola/refresh/status`` says which content of each given file
  the index holds, and whether a refresh is under way (``index_state``). A
  caller compares the SHA-256 of a file on disk with the one the index holds,
  and so learns whether an answer already covers its latest edit.

Nothing starts before the first call. The first question or refresh for a
checkout starts its process and loads the checkout. A question waits for this
load, which takes several seconds for a large repository. A caller that needs
fast answers therefore asks for a refresh when its session starts. The process
then runs until the server stops. A server that is killed or that crashes does
not stop its processes, and they run on until someone ends them.

Every process writes only under ``<system_root_directory>/enola_serve/`` and
nothing into a checkout.
"""

import asyncio
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp

from cognee.base_config import get_base_config
from cognee.infrastructure.files.utils.local_path_safety import (
    get_cognee_internal_roots,
    is_within_roots,
    resolve_local_path,
)
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.enola import (
    _SUBPROCESS_ENV_OVERRIDES,
    EnolaSnapshotError,
    find_enola_binary,
)
from cognee.tasks.ingestion.save_data_item_to_storage import local_file_paths_accepted
from cognee.version import get_cognee_version

logger = get_logger("enola_serve")

# Requests for a refresh that arrive within this many seconds share one refresh.
_REFRESH_DELAY_SECONDS = 1


class EnolaUnavailableError(Exception):
    """The server cannot answer for this checkout. The message is the reason."""


@dataclass
class _Process:
    subprocess: asyncio.subprocess.Process
    url: str
    stderr_task: asyncio.Task


@dataclass
class _Checkout:
    path: Path
    process: _Process | None = None
    session_id: str | None = None
    load_task: asyncio.Task | None = None
    refresh_requested: bool = False
    refresh_task: asyncio.Task | None = None
    # The files (``_list_files``) the index was last built from. A new index brings a
    # new dict.
    indexed_files: dict[str, tuple[int, int]] | None = None
    # When the build of that index started, in seconds since the epoch.
    indexed_at: float | None = None
    # The SHA-256 of each file in the index that enola answers from, by its path
    # relative to the checkout. None until the first index is built.
    file_hashes: dict[str, str] | None = None
    # enola's id of the index those hashes were read for (``_read_snapshot_id``).
    snapshot_id: str | None = None
    # How many builds were sent to enola, and how many of them have ended. enola
    # changes the index it answers from once at most between the two (``call_tool_at``).
    builds_started: int = 0
    builds_ended: int = 0
    # Why the last load or refresh failed. Cleared by the next one that succeeds.
    last_error: str | None = None


_checkouts: dict[Path, _Checkout] = {}
# Every process of this server accepts this token.
_TOKEN = secrets.token_hex(32)


def _write_shared_file(file: Path, text: str) -> None:
    """Write a file of the folder that all processes share, unless it already holds the text.

    enola reads the file at its start. A start that wrote the file again would
    empty it for a moment, and the process of another checkout could read it then.
    """
    if not file.exists() or file.read_text() != text:
        file.touch(mode=0o600)
        file.write_text(text)


def _find_output_folder() -> Path:
    """The folder that every enola process writes to (``--output-root``)."""
    return Path(get_base_config().system_root_directory) / "enola_serve"


def _find_snapshot_meta(path: Path) -> Path | None:
    """Return the file in which enola describes the last snapshot of the checkout.

    enola writes the snapshot of a checkout under the output folder, at the
    checkout's absolute path without its root: ``/repo/x`` goes to
    ``<output>/repo/x/.enola/``. Should a platform lay it out otherwise, the file
    whose ``repo_path`` names the checkout is used.
    """
    folder = _find_output_folder()
    expected = folder.joinpath(*path.parts[1:], ".enola", "snapshot.meta.json")
    if expected.is_file():
        return expected
    for candidate in folder.rglob("snapshot.meta.json"):
        try:
            repo_path = json.loads(candidate.read_text()).get("repo_path", "")
        except (OSError, ValueError):
            continue
        if repo_path and os.path.normcase(repo_path) == os.path.normcase(str(path)):
            return candidate
    return None


def _read_file_hashes(path: Path) -> dict[str, str]:
    """Read the SHA-256 of every file in the checkout's last snapshot, by relative path."""
    meta_file = _find_snapshot_meta(path)
    if meta_file is None:
        raise EnolaUnavailableError(f"enola wrote no snapshot description for {path}.")
    entries = json.loads(meta_file.read_text()).get("file_hashes") or []
    return {entry["path"]: entry["hash"] for entry in entries if "path" in entry}


async def _start_process(path: Path) -> _Process:
    """Start enola for this checkout and return when it listens."""
    folder = _find_output_folder()
    folder.mkdir(parents=True, exist_ok=True)
    token_file = folder / "token"
    _write_shared_file(token_file, _TOKEN)
    # enola reads this file from its working directory. Without the setting it
    # writes a revision of its architecture history to ~/.enola/graphs/ each
    # time an index changes, also with --output-root. It names no folder to
    # leave out: enola leaves out the untracked files that a checkout's
    # .gitignore files name, which is how the plugin keeps its check scripts out
    # (docs/memory-internals.md, Code Files, "Check scripts").
    _write_shared_file(folder / "mcp-arch.yaml", "history:\n  enabled: false\n")

    # enola accepts paths only inside its root, so a process cannot be asked
    # about the checkout of another process.
    command = [find_enola_binary(), "serve", "--root", str(path)]
    command += ["--output-root", str(folder), "--token-file", str(token_file)]
    # Port 0 makes enola pick a free port. With a session timeout of one year,
    # a session ends only with the process.
    command += ["--http", "127.0.0.1:0", "--session-timeout", "8760h"]
    try:
        subprocess = await asyncio.create_subprocess_exec(
            *command,
            cwd=folder,
            env={**os.environ, **_SUBPROCESS_ENV_OVERRIDES},
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as error:
        # Windows does not name the file that is missing.
        raise OSError(f"enola serve did not start ({command[0]}): {error}") from error
    lines = []
    try:
        while True:
            line = (await subprocess.stderr.readline()).decode(errors="replace")
            _, listening, url = line.partition("MCP over Streamable HTTP at ")
            if listening:
                break
            if not line:  # The process has ended.
                raise EnolaSnapshotError(message=f"enola serve did not start: {''.join(lines)}")
            lines.append(line)
    except BaseException:
        # stop() can cancel the load here, and the module does not know this
        # process yet, so nothing else would end it.
        if subprocess.returncode is None:
            subprocess.terminate()
        raise
    stderr_task = asyncio.create_task(_log_stderr(subprocess))
    return _Process(subprocess, url.strip(), stderr_task)


async def _log_stderr(subprocess: asyncio.subprocess.Process) -> None:
    """Log enola's stderr until the process ends, so that the pipe does not fill up."""
    async for line in subprocess.stderr:
        logger.debug("enola serve: %s", line.decode(errors="replace").rstrip())


async def _stop_process(process: _Process) -> None:
    """Terminate enola and wait for its end.

    After SIGTERM, enola ends only when no request to it is open any more. stop()
    therefore cancels the loads and refreshes first, so that enola ends at once and
    drops their unfinished work.
    """
    if process.subprocess.returncode is None:
        process.subprocess.terminate()
    await process.subprocess.wait()
    await process.stderr_task


async def stop() -> None:
    """Stop every process and forget every checkout."""
    records = list(_checkouts.values())
    for record in records:
        for task in (record.load_task, record.refresh_task):
            if task:
                task.cancel()
    for record in records:
        if record.process:
            await _stop_process(record.process)
    _checkouts.clear()


async def _send_rpc_message(record: _Checkout, method: str, params: dict) -> dict | None:
    """Send one JSON-RPC message in the checkout's MCP session and return the answer.

    The module sends three messages: ``initialize``, ``notifications/initialized``
    (which has no ``id`` and gets no answer) and ``tools/call``.
    """
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if not method.startswith("notifications/"):
        message["id"] = secrets.token_hex(8)
    headers = {
        "Authorization": f"Bearer {_TOKEN}",
        "Accept": "application/json, text/event-stream",
    }
    if record.session_id:
        headers["Mcp-Session-Id"] = record.session_id
    # aiohttp ends a request after 300 seconds by default, which would end a
    # long load on every attempt. enola itself cancels a call after 15 minutes.
    timeout = aiohttp.ClientTimeout(total=None)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(record.process.url, json=message, headers=headers) as response,
    ):
        response.raise_for_status()
        record.session_id = response.headers.get("Mcp-Session-Id", record.session_id)
        # enola answers with an event stream. Each `data:` line holds one message.
        for line in (await response.text()).split("\n"):
            if line.startswith("data:"):
                answer = json.loads(line[5:])
                if "result" in answer or "error" in answer:
                    return answer
    return None


# The line, and the blank line after it, that enola puts before every answer once the
# checkout's HEAD is another commit than the one its index was built at:
# "⚠️ Snapshot may be stale: repo (commit moved). Run generate_snapshot to refresh."
_STALE_NOTICE = re.compile(
    r"\A[ \t]*\u26a0\ufe0f?[ \t]*Snapshot may be stale:[^\n]*(?:\n|\Z)(?:[ \t]*\n)*"
)


async def _call_tool_in_session(record: _Checkout, tool: str, arguments: dict) -> dict:
    """Call one enola tool in the checkout's session. Return {"is_error": bool, "text": str}.

    The text comes without enola's notice of a stale snapshot. Callers read the text as
    JSON, which the notice breaks, and nobody needs it: this module knows from the files
    whether the index is behind (``files_changed_since_index``). A new snapshot does not
    end the notice when the commit changed no file since the last one, because enola then
    keeps its index and the commit it was built at. The notice is found by its words, so
    a version of enola that words it otherwise needs a new pattern.
    """
    answer = await _send_rpc_message(record, "tools/call", {"name": tool, "arguments": arguments})
    if "error" in answer:
        return {"is_error": True, "text": answer["error"]["message"]}
    result = answer["result"]
    text = "\n".join(part.get("text", "") for part in result["content"])
    return {
        "is_error": bool(result.get("isError")),
        "text": _STALE_NOTICE.sub("", text, count=1),
    }


async def _read_snapshot_id(record: _Checkout) -> str | None:
    """Ask enola for the id of the index it answers from now; None when it has none.

    enola derives the id from the facts it extracted, so two indexes with the same
    id give the same answers. The id alone does not say which content a file has: a
    change that leaves every fact as it was, such as a comment after the last
    function, keeps the id.
    """
    answer = await _call_tool_in_session(record, "snapshot_receipt", {"output_mode": "full"})
    if answer["is_error"]:
        return None
    return json.loads(answer["text"])["snapshot_id"]


def _list_files(path: Path) -> dict[str, tuple[int, int]]:
    """The checkout's files: the size and change time of each, by its path inside the
    checkout (with ``/``, as enola writes it).

    It reads no file content, so it is cheap enough to compute before a question.
    """
    from cognee.tasks.code_graph.code_repo import walk_repo_files

    files, _skipped = walk_repo_files(path)
    listed = {}
    for file in files:
        stat = file.stat()
        listed[file.relative_to(path).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return listed


async def _generate_snapshot(record: _Checkout) -> dict:
    """Build the checkout's index from its files and remember the files, the time and
    the SHA-256 of each file that enola indexed (``index_state``).

    The files are listed, and the time taken, before enola reads them, so an edit
    made while the index is built still counts as a change afterwards. A build
    that finds the same content still moves the time, although enola keeps the
    date of its receipt.
    """
    started = time.time()
    files = await asyncio.to_thread(_list_files, record.path)
    record.builds_started += 1
    try:
        answer = await _call_tool_in_session(
            record, "generate_snapshot", {"repo_path": str(record.path)}
        )
        if answer["is_error"]:
            # enola still answers from the old index, so its files, time and hashes stay.
            record.last_error = answer["text"]
            return answer
        try:
            # enola answers from the new index since a moment before it returned. Builds
            # of a checkout run one after another, so this is the id of the new index.
            snapshot_id = await _read_snapshot_id(record)
            # The file lists every file of the checkout, which is large for a large
            # repository, so it is read outside the event loop.
            file_hashes = await asyncio.to_thread(_read_file_hashes, record.path)
            last_error = None
        except (
            aiohttp.ClientError,
            OSError,
            ValueError,
            KeyError,
            EnolaUnavailableError,
        ) as error:
            # enola already answers from the new index, so the old hashes and the old
            # id would be wrong.
            snapshot_id = None
            file_hashes = None
            last_error = f"cannot read the files of the new index: {error}"
            logger.warning("enola: %s", last_error)
        # Set together, with no await between them, so that index_state never gives the
        # time of one index with the hashes of another, and call_tool_at never the
        # hashes of one index with the id of another.
        record.indexed_files = files
        record.indexed_at = started
        record.file_hashes = file_hashes
        record.snapshot_id = snapshot_id
        record.last_error = last_error
        return answer
    finally:
        record.builds_ended += 1


async def _load_checkout(record: _Checkout) -> None:
    """Build the checkout's index. Start the process and open the session if they are missing.

    A failure is kept in ``last_error``, whichever step fails.
    """
    try:
        if record.process is None or record.process.subprocess.returncode is not None:
            record.session_id = None
            record.process = await _start_process(record.path)
        # enola keeps a session until the process ends, so a load after a failed
        # load uses the session again.
        if record.session_id is None:
            client = {"name": "cognee", "version": get_cognee_version()}
            params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
            await _send_rpc_message(record, "initialize", params)
            await _send_rpc_message(record, "notifications/initialized", {})
        answer = await _generate_snapshot(record)
        if answer["is_error"]:
            raise EnolaUnavailableError(answer["text"])
    except Exception as error:
        record.last_error = str(error) or type(error).__name__
        raise


async def _ensure_checkout_loaded(path: Path) -> _Checkout:
    """Start a load of the checkout if it needs one, wait for the load, and return the record."""
    record = _checkouts.setdefault(path, _Checkout(path))
    load = record.load_task
    # The load runs as its own task, so that several first questions share it
    # and a caller that stops waiting does not cancel it. It starts again after
    # a failed load and after the end of the checkout's process.
    if load is None or (
        load.done() and (load.exception() or record.process.subprocess.returncode is not None)
    ):
        record.load_task = asyncio.create_task(_load_checkout(record))
    await asyncio.shield(record.load_task)
    return record


def resolve_checkout_path(checkout: str) -> Path:
    """Return the folder of a checkout a caller named, when this server may read it.

    cognee's own storage folders are refused, as ingestion refuses them as a source:
    they hold the data of every user.
    """
    if not local_file_paths_accepted():
        raise EnolaUnavailableError(
            "This server does not accept local file paths. Set ACCEPT_LOCAL_FILE_PATH=true "
            "in the environment of the server to allow them."
        )
    try:
        path = resolve_local_path(checkout)
    except ValueError as error:
        raise EnolaUnavailableError(str(error)) from error
    if is_within_roots(path, get_cognee_internal_roots()):
        raise EnolaUnavailableError(f"{path} is inside cognee's own storage.")
    return _existing_folder(path)


def recorded_checkout_path(path: str | Path) -> Path:
    """Return the folder of a checkout whose path cognee recorded itself.

    Only for a path read from cognee's own records (the ``code_repo`` row of a
    repository that was added), never for a path from a request: the caller's
    path was checked when the repository was added, so the check for caller
    paths (``resolve_checkout_path``) does not apply again.
    """
    return _existing_folder(Path(os.path.realpath(path)))


def _existing_folder(path: Path) -> Path:
    # enola does not start when its root is not a folder.
    if not path.is_dir():
        raise EnolaUnavailableError(f"{path} is not a folder.")
    return path


async def call_tool(
    checkout: str, tool: str, arguments: dict, files: list[str] | None = None
) -> dict:
    """Pass one question a caller asks about a checkout to enola.

    Return what ``call_tool_at`` returns.
    """
    return await call_tool_at(resolve_checkout_path(checkout), tool, arguments, files)


async def call_tool_at(
    path: Path, tool: str, arguments: dict, files: list[str] | None = None
) -> dict:
    """Pass one question to enola for a folder that ``resolve_checkout_path`` or
    ``recorded_checkout_path`` returned.

    Return {"is_error": bool, "text": str, "indexed_at": float}: ``indexed_at`` is
    when the build of the index started (``_generate_snapshot``). It is read before
    the question, so an answer from a newer index gets the older time, never the
    reverse.

    With ``files`` (paths as ``index_state`` takes them) the answer also has
    ``"hashes"``: ``{file: sha256 or None}``, the content of each file in a build
    whose index gives this answer, or None when the server cannot say which index
    answered. enola changes to a new index a moment before a build returns, and the
    hashes of that index are recorded after it, so the hashes on record can belong
    to another index than the one that answered. enola is therefore asked for the
    id of its index before and after the question. The hashes on record are given
    only when both ids are the id they were read for, so the question was answered
    from an index with that id. When enola does not give an id, none are given.
    The same id twice does not show this when enola
    changed its index twice in between, to another content and back. It changes
    once per build at most, so no hashes are given when two builds ran during the
    question.
    """
    record = await _ensure_checkout_loaded(path)
    indexed_at = record.indexed_at
    if files is None:
        answer = await _call_tool_in_session(record, tool, arguments)
        return {**answer, "indexed_at": indexed_at}
    builds_ended = record.builds_ended
    id_before = await _read_snapshot_id(record)
    answer = await _call_tool_in_session(record, tool, arguments)
    id_after = await _read_snapshot_id(record)
    # No await from here on, so the record cannot change between the comparison and
    # the reading of its hashes.
    held = record.file_hashes
    if (
        held is not None
        # An id enola did not give is no id: None on both sides is not a match.
        and id_before is not None
        and id_before == id_after == record.snapshot_id
        and record.builds_started - builds_ended < 2
    ):
        hashes = {file: held.get(file) for file in files}
    else:
        hashes = None
    return {**answer, "indexed_at": indexed_at, "hashes": hashes}


def request_refresh(checkout: str) -> None:
    """Ask for a refresh of the checkout's index. Return at once."""
    _start_refresh(resolve_checkout_path(checkout))


def _start_refresh(path: Path) -> _Checkout:
    record = _checkouts.setdefault(path, _Checkout(path))
    record.refresh_requested = True
    if record.refresh_task is None or record.refresh_task.done():
        record.refresh_task = asyncio.create_task(_refresh_index(record))
    return record


async def ensure_index_current(path: Path) -> None:
    """Wait until the index of the folder is built from the files as this call finds them.

    ``path`` is a folder that ``resolve_checkout_path`` or ``recorded_checkout_path``
    returned. A refresh that is running is awaited; when the files changed since
    the index was built, a refresh is started and awaited too. A file that changes
    again while enola builds that index is not waited for: in a checkout where a
    file changes all the time, such as the ``db.sqlite3`` of a running server, no
    index would ever match the files. Raises ``EnolaUnavailableError`` when enola
    built no new index.
    """
    record = await _ensure_checkout_loaded(path)
    if record.refresh_task is not None and not record.refresh_task.done():
        await asyncio.shield(record.refresh_task)
    if await asyncio.to_thread(_list_files, path) == record.indexed_files:
        return
    indexed = record.indexed_files
    await asyncio.shield(_start_refresh(path).refresh_task)
    if record.indexed_files is indexed:
        raise EnolaUnavailableError(f"enola did not refresh its index of {path}.")


async def files_changed_since_index(path: Path) -> set[str]:
    """The files of the folder that were added, changed or deleted since enola built
    its index, by their path inside the folder; empty when the index is current.

    ``path`` is a folder that ``resolve_checkout_path`` or ``recorded_checkout_path``
    returned. Does not wait for a refresh: enola answers from the index it has.
    """
    record = await _ensure_checkout_loaded(path)
    files = await asyncio.to_thread(_list_files, path)
    indexed = record.indexed_files or {}
    return {file for file in files.keys() | indexed.keys() if files.get(file) != indexed.get(file)}


async def _refresh_index(record: _Checkout) -> None:
    """Refresh the checkout's index until no request is left.

    A question is not queued behind the refresh: enola answers it from the
    earlier index while ``generate_snapshot`` runs.
    """
    while record.refresh_requested:
        await asyncio.sleep(_REFRESH_DELAY_SECONDS)
        # A request that arrives after this line sets the flag again, so the
        # loop runs once more.
        record.refresh_requested = False
        try:
            load = record.load_task
            await _ensure_checkout_loaded(record.path)
            # A load that started for this refresh has built the index from
            # the current files, so a second snapshot would repeat its work.
            if record.load_task is load:
                answer = await _generate_snapshot(record)
                if answer["is_error"]:
                    logger.warning("enola did not refresh %s: %s", record.path, answer["text"])
        except Exception as error:
            record.last_error = str(error) or type(error).__name__
            logger.warning("enola did not refresh %s", record.path, exc_info=True)


def index_state(checkout: str, files: list[str]) -> dict:
    """Say which content of each file the checkout's index holds. Start nothing.

    Return ``{"hashes": {file: sha256 or None}, "indexed_at": float or None,
    "refreshing": bool, "last_error": str or None}``. ``files`` are paths relative to
    the checkout, with forward slashes, as enola lists them. A hash is None for a file
    the index does not hold, and for every file of a checkout that has no index yet.
    ``indexed_at`` is the time ``call_tool_at`` gives with its answers, so a caller
    can tell that both describe the same index. ``refreshing`` is true while a load
    or refresh runs or is asked for. A failed refresh keeps the old hashes and sets
    ``last_error``. A refresh whose hashes cannot be read leaves every hash None,
    because enola already answers from the new index.
    """
    path = resolve_checkout_path(checkout)
    record = _checkouts.get(path)
    held = (record.file_hashes if record else None) or {}
    building = record is not None and (
        record.refresh_requested
        or any(
            task is not None and not task.done() for task in (record.load_task, record.refresh_task)
        )
    )
    return {
        "hashes": {file: held.get(file) for file in files},
        "indexed_at": record.indexed_at if record else None,
        "refreshing": building,
        "last_error": record.last_error if record else None,
    }
