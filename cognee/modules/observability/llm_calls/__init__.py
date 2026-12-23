"""Opt-in capture of every LLM call cognee makes (part of SDK-529).

``capture_llm_call()`` turns one call into an ``LLMCallRecord`` and hands it to
a background writer. It is a no-op unless ``LLM_CALL_CAPTURE_ENABLED=true``, and
it never raises: capture is observability, so a failure is logged and the LLM
call it describes is unaffected. The stage, caller, run and chunk the call belongs
to are read from the current context, so callers pass only what they know about the call;
a task that makes one LLM call per chunk wraps each in ``chunk_scope(chunk.id)``.

``stage`` is set by ``pipeline_stage()`` in graph extraction (``extraction``),
LLM summaries (``summarization``) and answer generation (``query``). ``caller``
is set by ``caller_scope()`` in:

- ``search_in_datasets_context``: every LLM call a search or recall makes
- ``improve.<stage name>``: each improve stage, e.g. ``improve.distill_sessions``
- ``analyze_turn_for_session_context``: session turn analysis
- ``test_llm_connection``: the startup connection check
- ``generate_agent_trace_feedback``: agent trace step summaries
- ``_extract_batch_from_traces``: agent-context lessons from traces
- ``detect_pii._llm_assess``: LLM-assisted PII detection when presorting files

Calls made elsewhere are still captured, without a ``caller``. With tracing on,
the default ``litellm_native`` adapter also writes both to its LLM spans, as
``cognee.pipeline.stage`` and ``cognee.llm.caller``.

Capture writes local JSONL by default. Proxy mode sends schema-v2 batches with optional scrubbed content.
"""

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from cognee.shared.logging_utils import get_logger
from cognee.shared.telemetry_sender import telemetry_opted_out

from .config import CaptureConfigError, LLMCallCaptureConfig, get_llm_call_capture_config
from .proxy_writer import ProxyWriter, proxy_record
from .record import SCHEMA_VERSION, LLMCallRecord, build_llm_call_record
from .scrubber import scrub_llm_call_content
from .writer import JsonlWriter

logger = get_logger("llm_call_capture")

_writer: JsonlWriter | ProxyWriter | None = None
_writer_lock = threading.Lock()
_logged_config_errors: set[str] = set()


def _reset_writer_lock() -> None:
    global _writer_lock
    _writer_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_writer_lock)

current_chunk_id: ContextVar[UUID | None] = ContextVar("llm_call_chunk_id", default=None)


@contextmanager
def chunk_scope(chunk_id: UUID) -> Iterator[None]:
    """Tag the LLM calls made inside this block with the chunk they are about.

    Set it inside the per-chunk coroutine, not around an ``asyncio.gather`` of
    them: each gathered coroutine runs in its own copy of the context, so the
    chunks never see each other's id.
    """
    token = current_chunk_id.set(chunk_id)
    try:
        yield
    finally:
        current_chunk_id.reset(token)


def _get_writer(config: LLMCallCaptureConfig) -> JsonlWriter | ProxyWriter:
    """Create one writer per process, replacing the inherited writer after a fork."""
    global _writer
    with _writer_lock:
        if _writer is None or _writer.pid != os.getpid():
            if config.sink == "proxy":
                from cognee.shared.utils import TELEMETRY_REQUEST_TIMEOUT

                _writer = ProxyWriter(config.proxy_url, TELEMETRY_REQUEST_TIMEOUT)
            else:
                _writer = JsonlWriter(config.directory)
        return _writer


def capture_enabled() -> bool:
    """Whether capture is on. Never raises.

    A capture that is on but misconfigured reads as on, so ``capture_llm_call``
    runs and logs why it cannot record.
    """
    try:
        config = get_llm_call_capture_config()
        return config.enabled and (config.sink == "file" or not telemetry_opted_out())
    except ValueError:
        return True


def _as_text(output: Any) -> str | None:
    if output is None or isinstance(output, str):
        return output
    if isinstance(output, BaseModel):
        return output.model_dump_json()
    return str(output)


def _record_json(record: LLMCallRecord) -> str:
    """The record as one JSON line, omitting optional fields when unused."""
    omitted = {
        name for name in ("tenant_id", "chunk_id", "caller") if getattr(record, name) is None
    }
    if not record.content_scrubbed:
        omitted.add("content_scrubbed")
    return record.model_dump_json(exclude=omitted or None)


def capture_llm_call(
    *,
    started_at: datetime,
    duration_ms: float,
    model: str | None,
    framework: str,
    response_type: str,
    system_prompt: str,
    text_input: str,
    output: Any,
    status: str,
    error_class: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
) -> None:
    """Record one LLM call when capture is on. Never raises.

    ``output`` is the call's result (text, or a pydantic model, recorded as its
    JSON), or None when the call raised (``status="error"`` with its ``error_class``).
    """
    try:
        try:
            config = get_llm_call_capture_config()
        except CaptureConfigError as error:
            message = str(error)
            if message not in _logged_config_errors:
                _logged_config_errors.add(message)
                logger.warning("LLM call capture configuration error: %s", message)
            return
        if not config.enabled:
            return

        proxy = config.sink == "proxy"
        if proxy and telemetry_opted_out():
            return

        from cognee.context_global_variables import current_caller, current_pipeline_stage
        from cognee.modules.operations.usage_accumulator import get_parent_run_id

        stage = current_pipeline_stage.get()
        caller = current_caller.get()
        run_id = get_parent_run_id()
        chunk_id = current_chunk_id.get()
        output_text = _as_text(output)
        tenant_id = UUID(config.tenant_id) if proxy else None
        serialize = proxy_record if proxy else _record_json

        def render_record(include_content: bool, scrub_content: bool) -> str | dict[str, Any]:
            record = build_llm_call_record(
                include_content=include_content and not scrub_content,
                system_prompt=system_prompt,
                text_input=text_input,
                output=output_text,
                tenant_id=tenant_id,
                started_at=started_at,
                duration_ms=duration_ms,
                stage=stage,
                caller=caller,
                run_id=run_id,
                chunk_id=chunk_id,
                model=model,
                framework=framework,
                response_type=response_type,
                status=status,
                error_class=error_class,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
            if scrub_content:
                try:
                    scrubbed = scrub_llm_call_content(system_prompt, text_input, output_text)
                    record = record.model_copy(
                        update={"content_included": True, "content_scrubbed": True, **scrubbed}
                    )
                except Exception as error:
                    logger.warning(
                        "LLM call content scrubbing failed, recording metadata only",
                        exc_info=(RuntimeError, RuntimeError(type(error).__name__), None),
                    )
            return serialize(record)

        writer = _get_writer(config)
        if config.include_content and (proxy or config.scrub_content):
            # Scrubbing is slow, so it runs on the writer thread; a full backlog gets metadata only.
            if not writer.put_deferred(lambda: render_record(True, True)):
                writer.put(render_record(False, False))
        else:
            writer.put(render_record(config.include_content, False))
    except Exception as error:
        logger.warning(
            "LLM call capture failed, the call itself is unaffected",
            exc_info=(RuntimeError, RuntimeError(type(error).__name__), None),
        )


def flush_llm_call_capture(timeout: float = 5.0) -> bool:
    """Wait for captured records to reach the configured destination (scripts and tests).

    Return False on timeout or if serialization or delivery lost a record.
    """
    return True if _writer is None or _writer.pid != os.getpid() else _writer.flush(timeout)


__all__ = [
    "SCHEMA_VERSION",
    "LLMCallCaptureConfig",
    "LLMCallRecord",
    "capture_enabled",
    "capture_llm_call",
    "chunk_scope",
    "current_chunk_id",
    "flush_llm_call_capture",
    "get_llm_call_capture_config",
]
