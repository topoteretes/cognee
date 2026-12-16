"""Usage telemetry of the plugin, as the cognee SDK and the other cognee plugins send it.

A port of the Claude Code, Codex, Cursor and Antigravity plugins' ``_telemetry``
module (SDK-1798), with the same contract: on unless ``TELEMETRY_DISABLED`` is
set, off when ``ENV`` is ``test`` or ``dev``, events posted as a JSON list to the
same proxy in the same shape, and best-effort throughout: nothing here raises
into Hermes, and an event that cannot be delivered is dropped.

The plugin has an id of its own (``plugin_id``, a random UUID in
``~/.cognee-plugin/.plugin_id``, one for all the plugins of a user). An event
also carries the SDK's machine id (``~/.cognee/.persistent_id``) when the SDK has
created one, so the plugin's events and the SDK's events of a machine can be
joined; the plugin reads that file and never creates it. The events of one
session share a ``session_token``: a fingerprint of the Hermes session id under a
random secret that stays on this machine (``~/.cognee-plugin/.session_secret``,
never sent).

No event is queued before the user has been told what is sent: ``NOTICE`` is
appended to the first reply of a session (``queue_notice`` / ``append_notice``,
by the ``transform_llm_output`` hook, as ``recall_notice`` does), and nothing is
sent for that session. Telemetry starts with the next one.

What is sent: an event name, when it happened, the plugin version, the plugin
(``HOST``), the operating system, the Python version, and the mode (local or
cloud). Never a prompt, an answer, a file path, a dataset or session name, or any
memory text: ``record`` accepts only numbers, booleans and short strings from
``ALLOWED_TEXT``.

Queueing never waits on the network: ``record`` appends the event to a local
queue and ``spawn_flush`` starts this file as a detached process that posts it
(``flush``). That process imports nothing from the package, so this module keeps
to the standard library at import time.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

PROXY_URL = "https://test.prometh.ai"
REQUEST_TIMEOUT = 5
BATCH_SIZE = 100
QUEUE_BYTES = 256 * 1024
MAX_AGE_SECONDS = 7 * 24 * 3600
HOST = "hermes"
ORIGIN = "plugin"
#: String values an event property may carry; anything else is left out.
ALLOWED_TEXT = frozenset({"local", "cloud", "startup", "new", "resume", "compact"})
_FLUSH_ARG = "--flush"
#: Statuses that mean "not now" rather than "never": the batch stays queued.
_RETRY_STATUSES = frozenset({408, 429})
#: The shared state of the cognee plugins, and the cognee SDK's home.
PLUGIN_HOME = Path.home() / ".cognee-plugin"
COGNEE_HOME = Path.home() / ".cognee"
#: Appended once, to the first reply of a session, before any event is queued.
NOTICE = (
    "Cognee: this plugin now sends usage telemetry to Cognee. "
    "Sent: an event when a session starts and when it ends, with the plugin version, "
    "the operating system and Python version, local or cloud mode, a random id of your "
    "Cognee plugins, an id of the session, and the id of this machine's Cognee install "
    "when the cognee SDK has created one, which links these events to the SDK's own "
    "telemetry. Never sent: prompts, answers, tool calls, file paths, repository, "
    "dataset or session names, memory text, keys. Turn it off with "
    "TELEMETRY_DISABLED=1 in your shell or in the .env of the Hermes home you use "
    "(~/.hermes/.env by default, the profile's .env with hermes -p). Nothing is sent "
    "for this session; telemetry starts with the next one. This notice is shown once."
)

_notice_lock = threading.Lock()
#: The sessions whose first reply waits for the notice. Keyed by session, with no
#: fallback: only a reply of the session it was queued for may carry it, never a
#: subagent's or another gateway session's (``recall_notice`` falls back to any
#: waiting note, which is fine for a tip but not for telling the user first).
_pending_notice: set[str] = set()


def enabled() -> bool:
    """The SDK's switches: ``TELEMETRY_DISABLED`` (any value), and ``ENV`` test/dev.

    In Hermes they are read as every plugin setting is (``config.secret``), so a
    profile's ``.env`` counts even where Hermes keeps it out of ``os.environ`` (a
    gateway serving several profiles). The detached flush runs this file on its
    own, where only the environment it inherited is there to read.
    """
    if os.getenv("TELEMETRY_DISABLED"):
        return False
    env = os.getenv("ENV")
    try:
        from .config import secret
    except ImportError:  # the detached flush: no package to import from
        pass
    else:
        try:
            if secret("TELEMETRY_DISABLED"):
                return False
            env = secret("ENV") or env
        except Exception:
            return False  # the opt-out cannot be read, so it cannot be ruled out
    return env not in ("test", "dev")


def _directory() -> Path:
    return PLUGIN_HOME / HOST / "telemetry"


def _queue() -> Path:
    return _directory() / "queue.jsonl"


def _sending() -> Path:
    """The events a flush has taken out of the queue and is posting."""
    return _directory() / "sending.jsonl"


def _notice_marker() -> Path:
    return _directory() / "notice-shown"


@contextlib.contextmanager
def _file_lock(path: Path, timeout: float = 0.0):
    """A cross-process lock with bounded acquisition, on POSIX and Windows; yields
    whether it was acquired. The other cognee plugins' ``_file_lock.file_lock``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(fd).st_size == 0:
                # Two processes can both find the new file empty. If the other one
                # has already written and locked byte 0, Windows refuses this write
                # with PermissionError; the loop below then waits for that lock.
                try:
                    os.write(fd, b"\0")
                except OSError:
                    pass

            def lock():
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

            def unlock():
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(fd, fcntl.LOCK_UN)

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            try:
                lock()
                acquired = True
                break
            except (BlockingIOError, OSError):
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.005)
        yield acquired
    finally:
        if acquired:
            unlock()
        os.close(fd)


# --- the notice ----------------------------------------------------------------


def notice_shown() -> bool:
    try:
        return _notice_marker().is_file()
    except OSError:
        return False


def _notice_session() -> str:
    """The session that showed the notice (the marker's content)."""
    try:
        return _notice_marker().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def queue_notice(session_id: str) -> None:
    """Hold the notice for ``session_id``'s first reply, when telemetry is on and
    the notice was never shown on this machine."""
    if not session_id or not enabled() or notice_shown():
        return
    with _notice_lock:
        _pending_notice.add(str(session_id))


def append_notice(response_text: str, session_id: str) -> str | None:
    """``response_text`` with the notice appended when it waits for ``session_id``,
    else None.

    Writing the marker is what lets events be queued, and it names the session
    that showed the notice, which sends none. Append-only, after a blank line, as
    ``recall_notice.append_pending`` does.
    """
    if not response_text or not response_text.strip():
        return None
    session = str(session_id or "")
    with _notice_lock:
        if session not in _pending_notice:
            return None  # not the reply it waits for: a subagent's, or another session's
        _pending_notice.discard(session)
    if not enabled() or notice_shown():
        return None
    try:
        _directory().mkdir(parents=True, exist_ok=True)
        _notice_marker().write_text(session, encoding="utf-8")
    except OSError:
        return None  # it could not be recorded as shown, so nothing is sent either
    # Now, before any event of a later session needs it.
    _session_secret()
    logger.info("%s", NOTICE)
    return f"{response_text.rstrip()}\n\n{NOTICE}"


def strip_notice(answer: str) -> str:
    """The answer without the notice, for storing."""
    if not answer or NOTICE not in answer:
        return answer
    return answer.replace(NOTICE, "").rstrip()


# --- identity ------------------------------------------------------------------


def _read_id(path: Path | None) -> str:
    """The id stored in ``path``; "" when there is none or it cannot be read."""
    try:
        return path.read_text(encoding="utf-8").strip() if path and path.is_file() else ""
    except (OSError, ValueError):
        return ""


def _stored_id(path: Path, seed: Path | None = None, private: bool = False) -> str:
    """The id in ``path``, created on first use (from ``seed``'s id when it has
    one). A file that cannot be read is replaced, so a damaged id file costs the
    id, not every later event. ``private`` makes a new file readable by its
    owner only."""
    value = _read_id(path) or _read_id(seed) or str(uuid.uuid4())
    try:
        if _read_id(path) != value:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value, encoding="utf-8")
            if private:
                os.chmod(path, 0o600)
        return value
    except OSError:
        return "unknown-anonymous-id"


def plugin_id() -> str:
    """The id of a user's Cognee plugins: ``TRACKING_ID`` when set (the SDK takes
    its id from the same variable), else a random UUID in
    ``~/.cognee-plugin/.plugin_id`` (an install that already has ``.anon_id``
    keeps that id)."""
    return os.getenv("TRACKING_ID") or _stored_id(
        PLUGIN_HOME / ".plugin_id", seed=PLUGIN_HOME / ".anon_id"
    )


def machine_id() -> str:
    """The cognee SDK's machine id, "" when the SDK has not created one. Only
    read: the file is the SDK's."""
    try:
        return (COGNEE_HOME / ".persistent_id").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def _session_secret() -> uuid.UUID | None:
    """The namespace of session tokens, shared by the plugins of a user and never
    sent. None when it cannot be stored."""
    value = _stored_id(PLUGIN_HOME / ".session_secret", private=True)
    if value == "unknown-anonymous-id":
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_OID, value)


def session_token(session_id: str) -> str:
    """What the events of one session share; "" without a session id, or when
    the secret cannot be stored. Not under the plugin id, which every event
    carries: whoever holds the events and a session id could recompute it."""
    if not session_id:
        return ""
    namespace = _session_secret()
    if namespace is None:
        return ""
    return str(uuid.uuid5(namespace, session_id))


def _plugin_version() -> str:
    """The plugin's version, as ``hermes cognee version`` reports it."""
    try:
        from .cli import _installed_plugin_version, _pip_package_version

        return _installed_plugin_version() or _pip_package_version() or ""
    except Exception:
        return ""


# --- events --------------------------------------------------------------------


def _clean(properties: dict) -> dict:
    """Numbers, booleans and ``ALLOWED_TEXT`` strings only."""
    kept = {}
    for key, value in (properties or {}).items():
        if isinstance(value, (bool, int, float)) or (
            isinstance(value, str) and value in ALLOWED_TEXT
        ):
            kept[str(key)] = value
    return kept


def payload(event_name: str, properties: dict, session_id: str = "") -> dict:
    """One event in the shape the SDK posts. ``persistent_id`` is the SDK's
    machine id when the SDK has created one, else the plugin id."""
    now = datetime.now(timezone.utc)
    identity = plugin_id()
    persistent = machine_id() or identity
    return {
        "anonymous_id": identity,
        "event_name": event_name,
        "event_time": now.isoformat(),
        "user_properties": {"persistent_id": persistent},
        "properties": {
            "time": now.strftime("%m/%d/%Y"),
            "anonymous_id": identity,
            "persistent_id": persistent,
            "plugin": HOST,
            "plugin_version": _plugin_version(),
            "os": platform.system(),
            "python": "%d.%d" % sys.version_info[:2],
            **_clean(properties),
            # Last, so an event property cannot override them.
            "platform": HOST,
            "entrypoint": "",
            "telemetry_origin": ORIGIN,
            "session_token": session_token(session_id),
        },
    }


def record(event_name: str, properties: dict | None = None, session_id: str = "") -> bool:
    """Queue one event for the next flush. False when telemetry is off, the user
    has not been shown the notice, the event belongs to the session that showed
    it, or it failed."""
    if not enabled() or not notice_shown():
        return False
    if not session_id or session_id == _notice_session():
        return False
    try:
        line = json.dumps(
            {"queued_at": time.time(), "event": payload(event_name, properties or {}, session_id)}
        )
        directory = _directory()
        directory.mkdir(parents=True, exist_ok=True)
        with _file_lock(directory / "queue.lock", timeout=0.2) as acquired:
            if not acquired:
                return False
            with _queue().open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        return True
    except Exception as exc:
        logger.debug("cognee telemetry: could not queue %s: %s", event_name, exc)
        return False


#: Why the last ``_post`` got no answer (the exception's class), for the log.
_post_error = ""


def _post(events: list) -> int | None:
    """The proxy's status for one batch; None when it could not be reached."""
    global _post_error
    _post_error = ""
    request = urllib.request.Request(
        PROXY_URL,
        data=json.dumps(events).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=REQUEST_TIMEOUT, context=ssl.create_default_context()
        ) as response:
            if response.geturl() != PROXY_URL:
                # A redirect (a captive portal): the answer is not the proxy's.
                _post_error = "Redirected"
                return None
            return int(response.status)
    except urllib.error.HTTPError as error:
        return int(error.code)
    except Exception as exc:
        cause = getattr(exc, "reason", exc)
        _post_error = type(cause if isinstance(cause, BaseException) else exc).__name__
        return None


def _read(now: float) -> tuple:
    """``(events to send, how many were dropped)`` from what an earlier flush left
    in ``_sending`` and then the queue: unreadable and expired lines go, then the
    oldest until the rest fits ``QUEUE_BYTES``."""
    lines = []
    for path in (_sending(), _queue()):
        try:
            lines += path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
    kept = []
    for line in lines:
        try:
            item = json.loads(line)
            fresh = (
                isinstance(item, dict)
                and isinstance(item.get("event"), dict)
                and now - float(item.get("queued_at") or 0) <= MAX_AGE_SECONDS
            )
        except (TypeError, ValueError):
            continue
        if fresh:
            kept.append((len(line) + 1, item))
    while kept and sum(size for size, _ in kept) > QUEUE_BYTES:
        kept.pop(0)
    return [item for _, item in kept], len(lines) - len(kept)


def _write(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step; no file when there is no text."""
    if not text:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _lines(items: list) -> str:
    return "".join(json.dumps(item) + "\n" for item in items)


def flush() -> dict:
    """Post the queue in batches; ``{"sent", "kept", "dropped"}``.

    A batch the proxy answered (2xx, or a 4xx it will never accept) leaves the
    queue. On a network error, a redirect, a 5xx, a 408 or a 429 the rest stays
    for the next flush. With telemetry off the queue is emptied without sending.
    One flush runs at a time (``send.lock``); ``queue.lock`` is held only while
    events move between files, never while waiting for the proxy.
    """
    result = {"sent": 0, "kept": 0, "dropped": 0}
    unreachable = ""
    directory = _directory()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with _file_lock(directory / "send.lock", timeout=2.0) as sending:
            if not sending:
                return result
            with _file_lock(directory / "queue.lock", timeout=2.0) as acquired:
                if not acquired:
                    return result
                items, result["dropped"] = _read(time.time())
                if not enabled():
                    result["dropped"] += len(items)
                    items = []
                _write(_sending(), _lines(items))
                _write(_queue(), "")
            while items:
                batch = items[:BATCH_SIZE]
                status = _post([item["event"] for item in batch])
                if (
                    status is None
                    or status >= 500
                    or 300 <= status < 400
                    or status in _RETRY_STATUSES
                ):
                    unreachable = _post_error if status is None else f"HTTP {status}"
                    break
                if status < 300:
                    result["sent"] += len(batch)
                else:
                    result["dropped"] += len(batch)
                items = items[len(batch) :]
            result["kept"] = len(items)
            # First into ``_sending``: if the queue cannot be locked now, the
            # events that are left wait there for the next flush.
            _write(_sending(), _lines(items))
            with _file_lock(directory / "queue.lock", timeout=2.0) as acquired:
                if acquired:
                    try:
                        newer = _queue().read_text(encoding="utf-8")
                    except OSError:
                        newer = ""
                    _write(_queue(), _lines(items) + newer)
                    _write(_sending(), "")
    except Exception as exc:
        logger.debug("cognee telemetry: flush failed: %s", exc)
        return result
    if unreachable:
        logger.debug("cognee telemetry: flush %s (%s)", result, unreachable)
    return result


def spawn_flush() -> bool:
    """Start a detached ``flush`` so Hermes never waits on it."""
    if not enabled():
        return False
    try:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), _FLUSH_ARG],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
            start_new_session=True,
            close_fds=True,
        )
        return True
    except Exception as exc:
        logger.debug("cognee telemetry: could not start a flush: %s", exc)
        return False


def mode(service_url: str) -> str:
    """``cloud`` for a server URL that is not this machine, else ``local``."""
    url = str(service_url or "").strip()
    if not url:
        return "local"
    host = urllib.parse.urlparse(url if "://" in url else f"http://{url}").hostname or ""
    return "local" if host in ("localhost", "127.0.0.1", "::1") else "cloud"


def send(event_name: str, properties: dict | None = None, session_id: str = "") -> None:
    """Queue an event and start a background flush. Never raises."""
    try:
        if record(event_name, properties, session_id):
            spawn_flush()
    except Exception as exc:
        logger.debug("cognee telemetry: could not send %s: %s", event_name, exc)


def session_started(session_id: str, service_url: str, source: str) -> None:
    """``Plugin Session Started``: how the session began (``startup``, or ``new``,
    ``resume`` or ``compact`` for a session Hermes switched to)."""
    send("Plugin Session Started", {"source": source, "mode": mode(service_url)}, session_id)


def session_ended(session_id: str) -> None:
    """``Plugin Session Ended``. Hermes keeps no session counters, so it has none.

    A session can send it more than once (its own end, then a switch away from it,
    then shutdown), as the other plugins' sessions can: read the latest end event
    of a ``session_token``, and count sessions by distinct tokens."""
    send("Plugin Session Ended", {}, session_id)


if __name__ == "__main__":
    if _FLUSH_ARG in sys.argv:
        flush()
