"""Render and send batches of LLM call records from a worker thread."""

import atexit
import os
import queue
import threading
from collections.abc import Callable
from typing import Any

import httpx
from tenacity import Retrying, retry_if_result, stop_when_event_set, wait_exponential_jitter

from cognee.shared.logging_utils import get_logger
from cognee.shared.telemetry_sender import BATCH_SIZE

from .config import proxy_capture_disabled
from .record import SCHEMA_VERSION, LLMCallRecord
from .writer import ScrubBacklog

logger = get_logger("llm_call_capture")
_STOP = object()


_CAPTURE_FIELDS = {
    "schema_version",
    "event_id",
    "tenant_id",
    "started_at",
    "duration_ms",
    "stage",
    "caller",
    "run_id",
    "chunk_id",
    "model",
    "framework",
    "response_type",
    "status",
    "error_class",
    "tokens_in",
    "tokens_out",
    "system_prompt_sha256",
    "system_prompt_chars",
    "text_input_chars",
    "output_chars",
    "content_included",
    "content_scrubbed",
    "system_prompt",
    "text_input",
    "output",
}


def proxy_record(record: LLMCallRecord) -> dict[str, Any]:
    """The fields ``/capture`` accepts, refusing text that was not scrubbed."""
    if record.schema_version != SCHEMA_VERSION:
        raise ValueError("Unsupported LLM call capture schema version")
    if not (record.content_included and record.content_scrubbed) and any(
        value is not None for value in (record.system_prompt, record.text_input, record.output)
    ):
        raise ValueError("LLM call capture proxy requires scrubbed content")
    omitted = {name for name in ("chunk_id", "caller") if getattr(record, name) is None}
    return record.model_dump(mode="json", include=_CAPTURE_FIELDS, exclude=omitted)


class ProxyWriter:
    """Queue rendering work in memory and retry with the same serialized records."""

    def __init__(self, url: str, request_timeout: float) -> None:
        self.pid = os.getpid()
        self._url = url
        self._request_timeout = request_timeout
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._closing = threading.Event()
        self._failed = False
        self._backlog = ScrubBacklog()
        self._thread = threading.Thread(target=self._run, name="cognee-llm-call-proxy", daemon=True)
        self._thread.start()
        atexit.register(self.close)

    def put(self, item: dict[str, Any] | Callable[[], dict[str, Any]]) -> None:
        self._queue.put(item)

    def put_deferred(self, render: Callable[[], dict[str, Any]]) -> bool:
        """Queue a record rendered on the writer thread. False while the scrub backlog is full."""
        deferred = self._backlog.reserve(render)
        if deferred is None:
            return False
        self.put(deferred)
        return True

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
            self._backlog.log_rejected()

    def _run(self) -> None:
        with httpx.Client(timeout=self._request_timeout) as client:
            item = self._queue.get()
            while item is not _STOP:
                if isinstance(item, threading.Event):
                    item.set()
                    item = self._queue.get()
                    continue
                batch: list[dict[str, Any]] = []
                for _ in range(BATCH_SIZE):
                    if not (isinstance(item, dict) or callable(item)):
                        break
                    try:
                        batch.append(item() if callable(item) else item)
                    except Exception as error:
                        self._failed = True
                        logger.warning(
                            "LLM call capture proxy could not render a record",
                            exc_info=(RuntimeError, RuntimeError(type(error).__name__), None),
                        )
                    try:
                        item = self._queue.get_nowait()
                    except queue.Empty:
                        item = None
                        break
                if batch:
                    self._deliver(client, batch)
                if item is None:
                    item = self._queue.get()

    def _deliver(self, client: httpx.Client, batch: list[dict[str, Any]]) -> None:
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

    def _post(self, client: httpx.Client, batch: list[dict[str, Any]]) -> int | None:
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
