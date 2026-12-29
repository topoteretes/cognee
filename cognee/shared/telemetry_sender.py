"""Batched telemetry delivery: one proxy request per batch of events, not per event.

``send_telemetry`` hands each payload to ``TelemetrySender.enqueue``; a daemon
thread posts queued payloads as a JSON list once a batch is full (``BATCH_SIZE``
events or ``BATCH_BYTES``) or ``FLUSH_INTERVAL_SECONDS`` after the first one
arrived. Best-effort throughout: nothing here raises into the caller, an event
over ``EVENT_BYTES`` is dropped, a full queue drops its oldest events, and a
batch the proxy rejects with a 4xx is dropped. Rate limits are the proxy's job.

The LLM call export (``cognee/modules/observability/llm_calls/proxy_writer.py``) uses
the same sender with its own ``SenderSettings``.
"""

import atexit
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_result,
    stop_after_attempt,
    stop_when_event_set,
    wait_exponential_jitter,
)

from cognee.shared.logging_utils import get_logger

logger = get_logger()

BATCH_SIZE = 100
FLUSH_INTERVAL_SECONDS = 2.0
# Bounds memory while the proxy is unreachable; the oldest events go first.
QUEUE_CAP = 10_000
# Byte bounds on the encoded JSON: one event, the whole queue, one request body.
EVENT_BYTES = 16 * 1024
QUEUE_BYTES = 1024 * 1024
BATCH_BYTES = 64 * 1024
# One send plus up to three retries, for network errors and 5xx only.
RETRY_ATTEMPTS = 4

QUEUE_FULL = "the queue is full"
# Returned in place of an HTTP status when ``may_send`` forbids the request.
_SEND_FORBIDDEN = 0


@dataclass(frozen=True)
class SenderSettings:
    """Limits and wire format of one sender; a byte limit of None means unlimited."""

    thread_name: str
    batch_size: int
    batch_bytes: int
    event_bytes: int | None
    queue_cap: int
    queue_bytes: int | None
    flush_interval_seconds: float
    retry_attempts: int
    retry_initial_seconds: float
    retry_max_seconds: float
    # Retried like a 5xx or a network error.
    retry_statuses: frozenset[int] = frozenset()
    # Events waiting to be rendered on the sender thread.
    deferred_cap: int = 0
    # How long a batch still collects deferred events once the sender is closing.
    closing_interval_seconds: float = 0.0
    # None: wait one request timeout.
    close_timeout_seconds: float | None = None
    body_prefix: bytes = b"["
    body_suffix: bytes = b"]"
    ensure_ascii: bool = True


def _telemetry_settings() -> SenderSettings:
    return SenderSettings(
        thread_name="cognee-telemetry",
        batch_size=BATCH_SIZE,
        batch_bytes=BATCH_BYTES,
        event_bytes=EVENT_BYTES,
        queue_cap=QUEUE_CAP,
        queue_bytes=QUEUE_BYTES,
        flush_interval_seconds=FLUSH_INTERVAL_SECONDS,
        retry_attempts=RETRY_ATTEMPTS,
        retry_initial_seconds=1,
        retry_max_seconds=4,
    )


def telemetry_opted_out() -> bool:
    """Whether this process must send nothing: the opt-out, or a test or dev environment."""
    return bool(os.getenv("TELEMETRY_DISABLED")) or os.getenv("ENV") in ("test", "dev")


class TelemetrySender:
    """Queue telemetry payloads and post them in batches from one daemon thread.

    ``settings`` default to product telemetry. ``may_send`` is asked before every
    request. ``on_loss`` gets the number of events lost and a reason without content,
    ``log`` a line for each failed request.
    """

    def __init__(
        self,
        url: str,
        request_timeout: float,
        transport: httpx.BaseTransport | None = None,
        *,
        settings: SenderSettings | None = None,
        may_send: Callable[[], bool] = lambda: True,
        on_loss: Callable[[int, str], None] | None = None,
        log: Callable[..., None] = logger.debug,
    ):
        self._url = url
        self._request_timeout = request_timeout
        # Tests pass an httpx.MockTransport; production uses the default network one.
        self._transport = transport
        self._settings = settings or _telemetry_settings()
        self._may_send = may_send
        self._on_loss = on_loss or _log_loss
        self._log = log
        self._reset()
        # A forked child inherits the queue and lock but not the thread.
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._reset)
        atexit.register(self.close)

    @property
    def lost(self) -> int:
        """Events accepted by this process that will never be delivered."""
        return self._lost

    def enqueue(self, payload: dict) -> None:
        """Queue ``payload`` for the next batch; a full queue drops its oldest events."""
        with self._condition:
            self._accepted += 1
        # Encoded here, one event at a time, so a bad event cannot fail a whole batch.
        event = self._encode(payload)
        if event is None:
            return
        with self._condition:
            overflow = self._append(event)
        if overflow:
            self._on_loss(overflow, QUEUE_FULL)

    def enqueue_deferred(self, render: Callable[[], dict]) -> bool:
        """Queue an event that the sender thread renders; False when too many already wait."""
        with self._condition:
            if self._deferred_waiting >= self._settings.deferred_cap:
                return False
            self._accepted += 1
            overflow = self._append(render)
        if overflow:
            self._on_loss(overflow, QUEUE_FULL)
        return True

    def flush(self, timeout: float) -> bool:
        """Send what is queued now; True once all of it is delivered and nothing was ever lost."""
        with self._condition:
            target = self._accepted
            self._flush_target = max(self._flush_target, target)
            self._condition.notify()
            settled = self._settled_changed.wait_for(lambda: self._settled >= target, timeout)
            return settled and self._lost == 0

    def close(self) -> bool:
        """Send what is queued, without retries; False when the thread is still busy at timeout.

        Waits at most ``close_timeout_seconds``, by default one request timeout.
        """
        with self._condition:
            thread = self._thread
            if thread is None:
                return True
            self._closing.set()
            self._condition.notify()
        timeout = self._settings.close_timeout_seconds
        thread.join(self._request_timeout if timeout is None else timeout)
        return not thread.is_alive()

    def _reset(self) -> None:
        # A new lock too: a forked child may inherit the parent's lock while held.
        lock = threading.RLock()
        self._condition = threading.Condition(lock)
        self._settled_changed = threading.Condition(lock)
        # Encoded events, or functions that render one; _make_room keeps them within the limits.
        self._queue: deque[bytes | Callable[[], dict]] = deque()
        self._queue_bytes = 0
        self._deferred_waiting = 0
        # Events ever queued, and those of them delivered or lost: what flush() compares.
        self._accepted = 0
        self._settled = 0
        self._flush_target = 0
        self._lost = 0
        self._broken = False
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()

    def _append(self, entry: bytes | Callable[[], dict]) -> int:
        """Queue ``entry`` (lock held) and return how many old events made room for it."""
        if self._broken:
            # Reported once, when the thread failed to start.
            self._settle(1, lost=1)
            return 0
        overflow = self._make_room(0 if callable(entry) else len(entry))
        self._queue.append(entry)
        if callable(entry):
            self._deferred_waiting += 1
        else:
            self._queue_bytes += len(entry)
        self._ensure_thread()
        # Wake the thread to start the flush timer, or to send a full batch.
        if len(self._queue) == 1 or self._batch_ready():
            self._condition.notify()
        return overflow

    def _pop(self) -> bytes | Callable[[], dict]:
        """Take the oldest entry (lock held)."""
        entry = self._queue.popleft()
        if callable(entry):
            self._deferred_waiting -= 1
        else:
            self._queue_bytes -= len(entry)
        return entry

    def _settle(self, count: int, lost: int = 0) -> None:
        with self._condition:
            self._settled += count
            self._lost += lost
            self._settled_changed.notify_all()

    def _lose(self, count: int, reason: str) -> None:
        self._on_loss(count, reason)
        self._settle(count, lost=count)

    def _ensure_thread(self) -> None:
        # Daemon: the thread never keeps the process alive; close() flushes at exit.
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name=self._settings.thread_name, daemon=True
            )
            self._thread.start()

    def _make_room(self, size: int) -> int:
        """Drop the oldest events (lock held) until one more event of ``size`` bytes fits."""
        settings = self._settings
        dropped = 0
        while self._queue and (
            len(self._queue) >= settings.queue_cap
            or (
                settings.queue_bytes is not None and self._queue_bytes + size > settings.queue_bytes
            )
        ):
            self._pop()
            dropped += 1
        if dropped:
            self._settle(dropped, lost=dropped)
        return dropped

    def _batch_ready(self) -> bool:
        """Whether to start a batch now (lock held): it is full, or has events to render."""
        return (
            len(self._queue) >= self._settings.batch_size
            or self._queue_bytes >= self._settings.batch_bytes
            or self._deferred_waiting > 0
        )

    def _run(self) -> None:
        try:
            client = httpx.Client(timeout=self._request_timeout, transport=self._transport)
        except Exception as error:
            # For example SSL_CERT_FILE names a missing file; no later request can work either.
            logger.debug("%s could not start", self._settings.thread_name, exc_info=True)
            with self._condition:
                self._broken = True
            self._drop_queue(f"the HTTP client could not start ({type(error).__name__})")
            return
        with client:
            while (batch := self._next_batch()) is not None:
                if not batch:
                    continue
                answered = False
                try:
                    answered = self._send_batch(client, batch)
                except Exception as error:
                    logger.debug("Ignoring exception in _run", exc_info=_without_content(error))
                    self._lose(len(batch), f"sending failed ({type(error).__name__})")
                if not answered and self._closing.is_set():
                    # The proxy is failing: drop the rest rather than delay exit.
                    self._drop_queue("the proxy did not answer while closing")

    def _drop_queue(self, reason: str) -> None:
        with self._condition:
            dropped = len(self._queue)
            self._queue.clear()
            self._queue_bytes = 0
            self._deferred_waiting = 0
        if dropped:
            self._lose(dropped, reason)

    def _next_batch(self) -> list[bytes] | None:
        """Block until a batch is due and take it; None tells the thread to exit.

        The batch is empty when none of its events could be rendered.
        """
        with self._condition:
            self._wait_for_batch()
            if not self._queue:
                # Closing with nothing left; the next enqueue starts a new thread.
                self._thread = None
                self._closing.clear()
                return None
        return self._take_batch()

    def _take_batch(self) -> list[bytes]:
        settings = self._settings
        started = time.monotonic()
        batch: list[bytes] = []
        # One byte per event for its comma, which the last event does not need.
        size = len(settings.body_prefix) + len(settings.body_suffix) - 1
        while len(batch) < settings.batch_size:
            with self._condition:
                if not self._queue:
                    break
                if batch and callable(self._queue[0]) and self._collected_long_enough(started):
                    break
                entry = self._pop()
            event = entry if isinstance(entry, bytes) else self._render(entry)
            if event is None:
                continue
            size += len(event) + 1
            # The first event always goes, so an event over the limit is sent alone.
            if batch and size > settings.batch_bytes:
                with self._condition:
                    self._queue.appendleft(event)
                    self._queue_bytes += len(event)
                break
            batch.append(event)
        return batch

    def _collected_long_enough(self, started: float) -> bool:
        """Whether a batch with events in it should go now instead of rendering another."""
        interval = (
            self._settings.closing_interval_seconds
            if self._closing.is_set()
            else self._settings.flush_interval_seconds
        )
        return time.monotonic() - started >= interval

    def _render(self, render: Callable[[], dict]) -> bytes | None:
        try:
            payload = render()
        except Exception as error:
            logger.debug("Ignoring exception in _render", exc_info=_without_content(error))
            self._lose(1, f"rendering failed ({type(error).__name__})")
            return None
        return self._encode(payload)

    def _wait_for_batch(self) -> None:
        """Wait (lock held) for a full batch, the flush interval, flush, or close."""
        while not self._queue and not self._closing.is_set():
            self._condition.wait()
        deadline = time.monotonic() + self._settings.flush_interval_seconds
        while not (
            self._batch_ready() or self._closing.is_set() or self._settled < self._flush_target
        ):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._condition.wait(remaining)

    def _send_batch(self, client: httpx.Client, batch: list[bytes]) -> bool:
        """Post ``batch`` as one body and record its outcome; return whether the proxy answered.

        A status that is not retried drops the batch without splitting it.
        """
        body = self._settings.body_prefix + b",".join(batch) + self._settings.body_suffix
        status = self._post(client, body)
        if status is None:
            self._lose(len(batch), "the proxy could not be reached")
        elif status == _SEND_FORBIDDEN:
            self._lose(len(batch), "sending was turned off")
        elif 200 <= status < 300:
            self._settle(len(batch))
        else:
            self._lose(len(batch), f"the proxy returned HTTP {status}")
        return self._answered(status)

    def _post(self, client: httpx.Client, body: bytes) -> int | None:
        """POST ``body``, retrying temporary failures with backoff; return the last status."""
        retrying = Retrying(
            # No retries once closing: exit must not wait on a failing proxy.
            stop=stop_after_attempt(self._settings.retry_attempts)
            | stop_when_event_set(self._closing),
            # Jitter spreads retries from many processes after a proxy outage.
            wait=wait_exponential_jitter(
                initial=self._settings.retry_initial_seconds, max=self._settings.retry_max_seconds
            ),
            sleep=self._sleep,
            retry=retry_if_result(lambda status: not self._answered(status)),
            retry_error_callback=_last_status,
        )
        return retrying(self._post_once, client, body)

    def _sleep(self, seconds: float) -> None:
        # Backoff that close() cuts short instead of waiting it out.
        self._closing.wait(seconds)

    def _post_once(self, client: httpx.Client, body: bytes) -> int | None:
        if not self._may_send():
            return _SEND_FORBIDDEN
        try:
            response = client.post(
                self._url, content=body, headers={"Content-Type": "application/json"}
            )
        except httpx.HTTPError as error:
            self._log("%s: request failed (%s)", self._settings.thread_name, type(error).__name__)
            return None
        if not 200 <= response.status_code < 300:
            self._log(
                "%s: proxy returned HTTP %d", self._settings.thread_name, response.status_code
            )
        return response.status_code

    def _answered(self, status: int | None) -> bool:
        """Whether the proxy handled the request: no network error, timeout, or retried status."""
        return status is not None and status < 500 and status not in self._settings.retry_statuses

    def _encode(self, payload: dict) -> bytes | None:
        """``payload`` as compact JSON, or None when it is lost: not JSON, or over the limit."""
        try:
            event = json.dumps(
                payload,
                separators=(",", ":"),
                allow_nan=False,
                ensure_ascii=self._settings.ensure_ascii,
            ).encode()
        except (TypeError, ValueError) as error:
            self._lose(1, f"an event cannot be encoded ({type(error).__name__})")
            return None
        if self._settings.event_bytes is not None and len(event) > self._settings.event_bytes:
            self._lose(1, f"an event of {len(event)} bytes is over the limit")
            return None
        return event


def _without_content(error: Exception) -> tuple:
    """``exc_info`` with only the error's class: its message and frames can hold event text."""
    return RuntimeError, RuntimeError(type(error).__name__), None


def _log_loss(count: int, reason: str) -> None:
    logger.debug("Dropping %d telemetry events: %s", count, reason)


def _last_status(state: RetryCallState) -> int | None:
    """Out of attempts: return the last status instead of raising RetryError."""
    return state.outcome.result() if state.outcome else None
