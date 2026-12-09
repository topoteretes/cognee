"""Keep one ``enola serve`` process running and pass questions to it.

The hooks of the Cognee plugin ask enola about a checkout on every read and
edit of a file. One process answers for every checkout from an index that it
keeps in memory, and each checkout has its own MCP session. Two routes reach
this module:

- ``POST /api/v1/enola/call`` passes one tool call to enola (``call_tool``).
- ``POST /api/v1/enola/refresh`` asks for a new index of a checkout after an
  edit (``request_refresh``).

Nothing starts before the first call. The first question or refresh for a
checkout loads the checkout, and a question waits for this load, which takes
several seconds for a large repository. A caller that needs fast answers
therefore asks for a refresh when its session starts.

The process writes only under ``<system_root_directory>/enola_serve/`` and
nothing into a checkout.
"""

import asyncio
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

import aiohttp

from cognee.base_config import get_base_config
from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path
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
    token: str
    roots: set[Path]
    stderr_task: asyncio.Task


@dataclass
class _Checkout:
    path: Path
    session_id: str | None = None
    session_process: _Process | None = None
    load_task: asyncio.Task | None = None
    refresh_requested: bool = False
    refresh_task: asyncio.Task | None = None


_process: _Process | None = None
_process_lock = asyncio.Lock()
_checkouts: dict[Path, _Checkout] = {}


async def _start_process(roots: set[Path]) -> _Process:
    """Start enola for these checkouts and return when it listens."""
    folder = Path(get_base_config().system_root_directory) / "enola_serve"
    folder.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    token_file = folder / "token"
    token_file.touch(mode=0o600)
    token_file.write_text(token)
    # enola reads this file from its working directory. Without the setting it
    # writes a revision of its architecture history to ~/.enola/graphs/ each
    # time an index changes, also with --output-root.
    (folder / "mcp-arch.yaml").write_text("history:\n  enabled: false\n")

    command = [find_enola_binary(), "serve"]
    for root in roots:
        command += ["--root", str(root)]
    command += ["--output-root", str(folder), "--token-file", str(token_file)]
    # Port 0 makes enola pick a free port. With a session timeout of one year,
    # a session ends only with the process.
    command += ["--http", "127.0.0.1:0", "--session-timeout", "8760h"]
    subprocess = await asyncio.create_subprocess_exec(
        *command,
        cwd=folder,
        env={**os.environ, **_SUBPROCESS_ENV_OVERRIDES},
        stderr=asyncio.subprocess.PIPE,
    )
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
    return _Process(subprocess, url.strip(), token, roots, stderr_task)


async def _log_stderr(subprocess: asyncio.subprocess.Process) -> None:
    """Log enola's stderr until the process ends, so that the pipe does not fill up."""
    async for line in subprocess.stderr:
        logger.debug("enola serve: %s", line.decode(errors="replace").rstrip())


async def _stop_process(process: _Process) -> None:
    """Terminate enola and wait for its end.

    After SIGTERM, enola ends only when no request to it is open any more. A restart
    therefore waits for a running refresh. stop() cancels the loads and refreshes
    first, so enola ends at once and drops their unfinished work.
    """
    if process.subprocess.returncode is None:
        process.subprocess.terminate()
    await process.subprocess.wait()
    await process.stderr_task


async def _ensure_process(path: Path) -> None:
    """Return when the process runs and ``path`` is one of its roots."""
    global _process
    async with _process_lock:
        if _process and _process.subprocess.returncode is None and path in _process.roots:
            return
        # enola accepts paths only inside the roots that it got at its start,
        # so a new checkout needs a new process.
        if _process:
            await _stop_process(_process)
        roots = {path} | {known for known in _checkouts if known.is_dir()}
        _process = await _start_process(roots)


async def stop() -> None:
    """Stop the process and forget every session."""
    global _process, _process_lock
    for record in _checkouts.values():
        for task in (record.load_task, record.refresh_task):
            if task:
                task.cancel()
    if _process:
        await _stop_process(_process)
    _process = None
    _checkouts.clear()
    # A lock stays bound to the event loop in which a task waited for it, and
    # each test runs in its own event loop.
    _process_lock = asyncio.Lock()


async def _send_rpc_message(record: _Checkout, method: str, params: dict) -> dict | None:
    """Send one JSON-RPC message in the checkout's MCP session and return the answer.

    The module sends three messages: ``initialize``, ``notifications/initialized``
    (which has no ``id`` and gets no answer) and ``tools/call``.
    """
    message = {"jsonrpc": "2.0", "method": method, "params": params}
    if not method.startswith("notifications/"):
        message["id"] = secrets.token_hex(8)
    headers = {
        "Authorization": f"Bearer {_process.token}",
        "Accept": "application/json, text/event-stream",
    }
    if record.session_id:
        headers["Mcp-Session-Id"] = record.session_id
    # aiohttp ends a request after 300 seconds by default, which would end a
    # long load on every attempt. enola itself cancels a call after 15 minutes.
    timeout = aiohttp.ClientTimeout(total=None)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.post(_process.url, json=message, headers=headers) as response,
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


async def _call_tool_in_session(record: _Checkout, tool: str, arguments: dict) -> dict:
    """Call one enola tool in the checkout's session. Return {"is_error": bool, "text": str}."""
    answer = await _send_rpc_message(record, "tools/call", {"name": tool, "arguments": arguments})
    if "error" in answer:
        return {"is_error": True, "text": answer["error"]["message"]}
    result = answer["result"]
    text = "\n".join(part.get("text", "") for part in result["content"])
    return {"is_error": bool(result.get("isError")), "text": text}


async def _load_checkout(record: _Checkout) -> None:
    """Build the checkout's index in its MCP session. Open the session first in a new process."""
    await _ensure_process(record.path)
    process = _process
    # enola keeps a session until the process ends. A load after a failed load
    # therefore uses the session again, and only a new process gets a new one.
    if record.session_process is not process:
        # enola answers an `initialize` that carries the session id of an
        # earlier process with HTTP 404.
        record.session_id = None
        client = {"name": "cognee", "version": get_cognee_version()}
        params = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
        await _send_rpc_message(record, "initialize", params)
        await _send_rpc_message(record, "notifications/initialized", {})
        record.session_process = process
    answer = await _call_tool_in_session(
        record, "generate_snapshot", {"repo_path": str(record.path)}
    )
    if answer["is_error"]:
        raise EnolaUnavailableError(answer["text"])


async def _ensure_checkout_loaded(path: Path) -> _Checkout:
    """Start a load of the checkout if it needs one, wait for the load, and return the record."""
    record = _checkouts.setdefault(path, _Checkout(path))
    load = record.load_task
    # The load runs as its own task, so that several first questions share it
    # and a caller that stops waiting does not cancel it. It starts again after
    # a failed load and after the end of the process that holds the session.
    if load is None or (
        load.done()
        and (load.exception() or record.session_process.subprocess.returncode is not None)
    ):
        record.load_task = asyncio.create_task(_load_checkout(record))
    await asyncio.shield(record.load_task)
    return record


def _resolve_checkout_path(checkout: str) -> Path:
    """Return the folder of a checkout that this server may read."""
    if not local_file_paths_accepted():
        raise EnolaUnavailableError(
            "This server does not accept local file paths. Set ACCEPT_LOCAL_FILE_PATH=true "
            "in the environment of the server to allow them."
        )
    try:
        path = resolve_local_path(checkout)
    except ValueError as error:
        raise EnolaUnavailableError(str(error)) from error
    # enola refuses to start when a root does not exist, so one wrong path
    # would stop the process for every checkout.
    if not path.is_dir():
        raise EnolaUnavailableError(f"{path} is not a folder.")
    return path


async def call_tool(checkout: str, tool: str, arguments: dict) -> dict:
    """Pass one question to enola. Return {"is_error": bool, "text": str}."""
    record = await _ensure_checkout_loaded(_resolve_checkout_path(checkout))
    return await _call_tool_in_session(record, tool, arguments)


def request_refresh(checkout: str) -> None:
    """Ask for a refresh of the checkout's index. Return at once."""
    path = _resolve_checkout_path(checkout)
    record = _checkouts.setdefault(path, _Checkout(path))
    record.refresh_requested = True
    if record.refresh_task is None or record.refresh_task.done():
        record.refresh_task = asyncio.create_task(_refresh_index(record))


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
            await _ensure_checkout_loaded(record.path)
            answer = await _call_tool_in_session(
                record, "generate_snapshot", {"repo_path": str(record.path)}
            )
        except Exception:
            logger.warning("enola did not refresh %s", record.path, exc_info=True)
        else:
            if answer["is_error"]:
                logger.warning("enola did not refresh %s: %s", record.path, answer["text"])
