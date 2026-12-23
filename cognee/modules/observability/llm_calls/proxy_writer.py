"""Export LLM call records to the proxy through the shared batch sender.

The limits below are ours to change; the proxy runs on Vercel, which rejects a
request body over 4.5 MB (https://vercel.com/docs/functions/limitations).
"""

import atexit
import os
import threading
from collections.abc import Callable
from typing import Any

from cognee.shared.logging_utils import get_logger
from cognee.shared.telemetry_sender import (
    BATCH_SIZE,
    FLUSH_INTERVAL_SECONDS,
    SenderSettings,
    TelemetrySender,
    telemetry_opted_out,
)

from . import writer
from .record import SCHEMA_VERSION, LLMCallRecord

logger = get_logger("llm_call_capture")

# A request body stays within this, except that a larger record is sent alone.
MAX_REQUEST_BYTES = 3_000_000
# The proxy answers only after it saved the whole batch.
REQUEST_TIMEOUT_SECONDS = 30.0
# Records in memory during an outage; the oldest are dropped and counted.
MAX_QUEUED_RECORDS = 10_000
# Ten attempts wait about three minutes in total, then the batch is discarded.
DELIVERY_ATTEMPTS = 10
RETRY_INITIAL_SECONDS = 2.0
RETRY_MAX_SECONDS = 30.0
RETRY_STATUSES = frozenset({408, 429})
CLOSE_TIMEOUT_SECONDS = 5.0
# While closing, a batch collects records for this long, so slow scrubbing cannot hold it back.
CLOSING_INTERVAL_SECONDS = 0.5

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
    """Queue records for the proxy, with the text of each scrubbed on the sender thread."""

    def __init__(self, url: str) -> None:
        self.pid = os.getpid()
        self._scrub_backlog_full = writer.scrub_backlog_warning()
        self._losses: dict[str, writer.CountedWarning] = {}
        self._losses_lock = threading.Lock()
        self._sender = TelemetrySender(
            url,
            REQUEST_TIMEOUT_SECONDS,
            settings=SenderSettings(
                thread_name="cognee-llm-call-proxy",
                batch_size=BATCH_SIZE,
                batch_bytes=MAX_REQUEST_BYTES,
                event_bytes=None,
                queue_cap=MAX_QUEUED_RECORDS,
                queue_bytes=None,
                flush_interval_seconds=FLUSH_INTERVAL_SECONDS,
                retry_attempts=DELIVERY_ATTEMPTS,
                retry_initial_seconds=RETRY_INITIAL_SECONDS,
                retry_max_seconds=RETRY_MAX_SECONDS,
                retry_statuses=RETRY_STATUSES,
                deferred_cap=writer.MAX_DEFERRED_RECORDS,
                closing_interval_seconds=CLOSING_INTERVAL_SECONDS,
                close_timeout_seconds=CLOSE_TIMEOUT_SECONDS,
                body_prefix=b'{"records":[',
                body_suffix=b"]}",
                # Text that is not valid Unicode then fails here, and not in the proxy.
                ensure_ascii=False,
            ),
            may_send=lambda: not telemetry_opted_out(),
            on_loss=self._report_loss,
            log=logger.warning,
        )
        # close() also logs the totals, so it runs at exit instead of the sender's own hook.
        atexit.unregister(self._sender.close)
        atexit.register(self.close)

    def put(self, record: dict[str, Any]) -> None:
        self._sender.enqueue(record)

    def put_deferred(self, render: Callable[[], dict[str, Any]]) -> bool:
        """Queue a record rendered on the sender thread. False while the scrub backlog is full."""
        if self._sender.enqueue_deferred(render):
            return True
        self._scrub_backlog_full.add()
        return False

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until the queued records are delivered. False on timeout or if any was ever lost."""
        return self._sender.flush(timeout)

    def close(self) -> None:
        if self.pid != os.getpid():
            return
        if not self._sender.close():
            logger.warning("LLM call capture proxy shutdown timed out with delivery pending")
        if self._sender.lost:
            logger.warning(
                "LLM call capture proxy lost %d records in this process", self._sender.lost
            )
        writer.log_scrub_backlog_total(self._scrub_backlog_full)

    def _report_loss(self, count: int, reason: str) -> None:
        with self._losses_lock:
            loss = self._losses.setdefault(
                reason,
                writer.CountedWarning(
                    f"LLM call capture proxy lost %d records since the last warning: {reason}"
                ),
            )
        loss.add(count)
