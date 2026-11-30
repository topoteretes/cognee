"""Send batches of LLM call metadata to the capture proxy from a worker thread."""

import atexit
import os
import queue
import threading
from typing import TypedDict

import httpx
from tenacity import Retrying, retry_if_result, stop_when_event_set, wait_exponential_jitter

from cognee.shared.logging_utils import get_logger
from cognee.shared.telemetry_sender import BATCH_SIZE

from .config import proxy_capture_disabled

logger = get_logger("llm_call_capture")
_STOP = object()


class CaptureMetadata(TypedDict):
    schema_version: int
    event_id: str
    started_at: str
    duration_ms: float
    status: str
    tokens_in: int | None
    tokens_out: int | None


class ProxyWriter:
    """Queue metadata in memory and retry transient failures with the same event IDs."""

    def __init__(self, url: str, request_timeout: float) -> None:
        self.pid = os.getpid()
        self._url = url
        self._request_timeout = request_timeout
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._closing = threading.Event()
        self._failed = False
        self._thread = threading.Thread(target=self._run, name="cognee-llm-call-proxy", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    def put(self, record: CaptureMetadata) -> None:
        self._queue.put(record)

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait for queued batches. Return False on timeout or a terminal delivery failure."""
        if not self._thread.is_alive():
            return False
        done = threading.Event()
        self._queue.put(done)
        return done.wait(timeout) and not self._failed

    def close(self, timeout: float = 5.0) -> None:
        if self.pid == os.getpid() and not self._closing.is_set():
            self._queue.put(_STOP)
            self._closing.set()
            self._thread.join(timeout)
            if self._thread.is_alive():
                logger.warning("LLM call capture proxy shutdown timed out with delivery pending")

    def _run(self) -> None:
        with httpx.Client(timeout=self._request_timeout) as client:
            item = self._queue.get()
            while item is not _STOP:
                if isinstance(item, threading.Event):
                    item.set()
                    item = self._queue.get()
                    continue
                batch = [item]
                item = None
                for _ in range(BATCH_SIZE - 1):
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if not isinstance(item, dict):
                        break
                    batch.append(item)
                    item = None
                self._deliver(client, batch)
                if item is None:
                    item = self._queue.get()

    def _deliver(self, client: httpx.Client, batch: list[CaptureMetadata]) -> None:
        retry = Retrying(
            retry=retry_if_result(lambda status: status is None or status >= 500),
            wait=wait_exponential_jitter(initial=1, max=4),
            sleep=self._closing.wait,
            stop=stop_when_event_set(self._closing),
            retry_error_callback=lambda state: state.outcome.result(),
        )
        try:
            status = retry(self._post, client, batch)
        except (httpx.HTTPError, TypeError, ValueError) as error:
            self._failed = True
            logger.warning(
                "LLM call capture proxy could not send %d records (%s)",
                len(batch),
                type(error).__name__,
            )
            return
        if status is None or not 200 <= status < 300:
            self._failed = True
            logger.warning("LLM call capture proxy discarded %d undelivered records", len(batch))

    def _post(self, client: httpx.Client, batch: list[CaptureMetadata]) -> int | None:
        if proxy_capture_disabled():
            logger.warning("LLM call capture proxy delivery cancelled by telemetry opt-out")
            return 0
        try:
            with client.stream("POST", self._url, json={"records": batch}) as response:
                status = response.status_code
        except httpx.TransportError as error:
            logger.warning("LLM call capture proxy POST failed (%s)", type(error).__name__)
            return None
        if not 200 <= status < 300:
            logger.warning("LLM call capture proxy POST returned HTTP %d", status)
        return status
