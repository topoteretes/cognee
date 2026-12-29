"""Append records to a JSONL file on a background thread, so a caller never waits on disk.

One writer per process writes ``llm_calls-<start time>-<pid>.jsonl`` in the
capture directory; a forked child gets its own writer and file. A write error
is logged and the writer stops (records after it are discarded and counted in
the log), since a disk that failed once is not retried per record.
"""

import atexit
import os
import queue
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from time import monotonic
from typing import Any

from cognee.shared.logging_utils import get_logger

logger = get_logger("llm_call_capture")

_STOP = object()
# Records waiting to be scrubbed on the writer thread; each holds its call's full content.
MAX_DEFERRED_RECORDS = 1000
BACKLOG_WARNING_INTERVAL_SECONDS = 60


class CountedWarning:
    """Count records and warn at most once a minute with the number since the last warning."""

    def __init__(self, message: str) -> None:
        self._message = message
        self._lock = threading.Lock()
        self.total = 0
        self._since_warning = 0
        self._last_warning: float | None = None

    def add(self, count: int = 1) -> None:
        with self._lock:
            self.total += count
            self._since_warning += count
            now = monotonic()
            if (
                self._last_warning is not None
                and now - self._last_warning < BACKLOG_WARNING_INTERVAL_SECONDS
            ):
                return
            since_warning, self._since_warning = self._since_warning, 0
            self._last_warning = now
        logger.warning(self._message, since_warning)


def scrub_backlog_warning() -> CountedWarning:
    return CountedWarning(
        f"LLM call capture scrub backlog is full ({MAX_DEFERRED_RECORDS} records waiting): "
        "%d calls recorded as metadata only since the last warning"
    )


def log_scrub_backlog_total(rejected: CountedWarning) -> None:
    if rejected.total:
        logger.warning(
            "LLM call capture recorded %d calls as metadata only because the scrub "
            "backlog was full",
            rejected.total,
        )


class ScrubBacklog:
    """Bound the records waiting to be scrubbed, so a slow writer cannot hold unlimited content."""

    def __init__(self) -> None:
        self._slots = threading.BoundedSemaphore(MAX_DEFERRED_RECORDS)
        self._rejected = scrub_backlog_warning()

    def reserve(self, render: Callable[[], Any]) -> Callable[[], Any] | None:
        """Wrap ``render`` so it frees its slot when run, or return None while the backlog is full."""
        if not self._slots.acquire(blocking=False):
            self._rejected.add()
            return None

        def render_and_release() -> Any:
            try:
                return render()
            finally:
                self._slots.release()

        return render_and_release

    def log_rejected(self) -> None:
        log_scrub_backlog_total(self._rejected)


class JsonlWriter:
    """Append each line to disk, rendering deferred records on the writer thread."""

    def __init__(self, directory: str):
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.pid = os.getpid()
        self.path = os.path.join(directory, f"llm_calls-{started}-{self.pid}.jsonl")
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._failed = False
        self._render_failed = False
        self._discarded = 0
        self._backlog = ScrubBacklog()
        self._thread = threading.Thread(
            target=self._run, name="cognee-llm-call-capture", daemon=True
        )
        self._thread.start()
        atexit.register(self.close)

    def put(self, item: str | Callable[[], str]) -> None:
        if self._failed:
            self._discarded += 1
            return
        self._queue.put(item)

    def put_deferred(self, render: Callable[[], str]) -> bool:
        """Queue a record rendered on the writer thread.

        False, with nothing queued, while ``MAX_DEFERRED_RECORDS`` are already waiting.
        """
        deferred = self._backlog.reserve(render)
        if deferred is None:
            return False
        self.put(deferred)
        return True

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until every line put so far is on disk.

        Returns False on timeout or after a serialization or write error:
        the file is incomplete.
        """
        if self._failed:
            return False
        done = threading.Event()
        self._queue.put(done)
        return done.wait(timeout) and not (self._failed or self._render_failed)

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued and stop the thread (also run at interpreter exit)."""
        if self._thread.is_alive():
            self._queue.put(_STOP)
            self._thread.join(timeout)
        if self._discarded:
            logger.warning(
                "LLM call capture discarded %d records after a write error", self._discarded
            )
        self._backlog.log_rejected()

    def _run(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as file:
                while True:
                    item = self._queue.get()
                    if item is _STOP:
                        return
                    if isinstance(item, threading.Event):
                        file.flush()
                        item.set()
                        continue
                    if callable(item):
                        try:
                            item = item()
                        except Exception as error:
                            self._render_failed = True
                            logger.warning(
                                "LLM call capture discarded a record that failed to serialize",
                                exc_info=(RuntimeError, RuntimeError(type(error).__name__), None),
                            )
                            del item
                            continue
                    file.write(item + "\n")
                    if self._queue.empty():
                        file.flush()
        except OSError:
            self._failed = True
            logger.warning("LLM call capture stopped: cannot write %s", self.path, exc_info=True)
            self._release_waiters()

    def _release_waiters(self) -> None:
        """After a failure, unblock flush() callers and drop what is still queued."""
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if isinstance(item, threading.Event):
                item.set()
            elif item is not _STOP:
                self._discarded += 1
