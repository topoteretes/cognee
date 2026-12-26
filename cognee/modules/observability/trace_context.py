"""Public tracing API: enable/disable tracing and retrieve traces.

Once tracing is on, Cognee operations such as ``add``, ``forget``, retrieval steps and LLM
calls record OpenTelemetry spans through ``new_span``. Every finished span lands in an
in-memory buffer, so ``get_last_trace()`` and ``get_all_traces()`` can inspect timings, the
span hierarchy and errors without any external backend. The same spans also go to an OTLP
backend (including Langfuse) when one is configured, and ``GET /api/v1/activity/spans``
serves the buffered traces that belong to the caller and the caller's agents. Tracing
requires the OpenTelemetry packages (``pip install cognee[tracing]``).
"""

import os

from cognee.modules.observability.tracing import (
    CogneeTrace,
    get_exporter,
    setup_tracing,
    shutdown_tracing,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger()

_tracing_enabled: bool = False


def enable_tracing(console_output: bool = False) -> None:
    """Enable OpenTelemetry tracing, metrics, and log bridge for Cognee.

    Sets up a TracerProvider with an in-memory CogneeSpanExporter, a
    MeterProvider for memory-semconv metrics, and an OTel log bridge so
    all cognee loggers emit OTel log records.
    Optionally prints spans/metrics to the console when *console_output* is True.

    When Cognee creates its own TracerProvider and ``OTEL_EXPORTER_OTLP_ENDPOINT`` is
    configured (directly or derived from Langfuse keys), spans are also exported there.
    When an external tool such as ``opentelemetry-instrument`` has already installed a
    TracerProvider, the in-memory exporter is attached to that provider instead of
    replacing it, so the existing instrumentation keeps working. ``get_last_trace()`` then
    works when that provider supports ``add_span_processor``.

    Raises ImportError when the OpenTelemetry packages are not installed. A failure to set
    up metrics or the log bridge is logged at debug level and does not stop tracing.
    """
    global _tracing_enabled
    setup_tracing(console_output=console_output)
    try:
        from cognee.modules.observability.metrics import setup_metrics

        setup_metrics(console_output=console_output)
    except Exception:
        logger.debug("Ignoring exception in enable_tracing", exc_info=True)
    try:
        from cognee.modules.observability.logs import setup_log_bridge

        setup_log_bridge(console_output=console_output)
    except Exception:
        logger.debug("Ignoring exception in enable_tracing", exc_info=True)
    _tracing_enabled = True


def disable_tracing() -> None:
    """Disable tracing, metrics, and log bridge; shut down their providers.

    Pending spans are flushed to the configured exporters first. The in-memory buffer is
    discarded, so read any traces you need before calling this. If the provider was
    installed by an external tool, that provider is shut down too.
    """
    global _tracing_enabled
    shutdown_tracing()
    try:
        from cognee.modules.observability.metrics import shutdown_metrics

        shutdown_metrics()
    except Exception:
        logger.debug("Ignoring exception in disable_tracing", exc_info=True)
    try:
        from cognee.modules.observability.logs import shutdown_log_bridge

        shutdown_log_bridge()
    except Exception:
        logger.debug("Ignoring exception in disable_tracing", exc_info=True)
    _tracing_enabled = False


def is_tracing_enabled() -> bool:
    """Return True when tracing is active.

    An explicit ``COGNEE_TRACING_ENABLED=false`` is authoritative and vetoes
    everything, including Langfuse-key auto-enablement and an already-latched
    enabled state. Otherwise checks the module-level flag, then the
    ``cognee_tracing_enabled`` config field, then falls back to the env var
    directly (to support runtime changes, e.g. in tests). When enabled but
    not yet initialized, lazily calls ``enable_tracing()`` if OpenTelemetry
    is available. Without OpenTelemetry it still returns True, but spans are no-ops.

    ``new_span``, the LLM adapters and ``GET /api/v1/activity/spans`` call this before recording
    or reading spans, so setting ``COGNEE_TRACING_ENABLED=true`` or Langfuse keys is enough
    to turn tracing on without calling ``enable_tracing()`` in code.
    """
    global _tracing_enabled

    from cognee.base_config import _tracing_explicitly_disabled

    if _tracing_explicitly_disabled():
        return False

    if _tracing_enabled:
        return True

    from cognee.base_config import get_base_config

    config = get_base_config()
    enabled = config.cognee_tracing_enabled or os.environ.get(
        "COGNEE_TRACING_ENABLED", ""
    ).lower() in ("true", "1", "yes")

    if enabled:
        try:
            enable_tracing()
        except ImportError:
            # OpenTelemetry not installed — flag as enabled so callers know
            # tracing is desired, but spans will be no-ops via _NullSpan.
            _tracing_enabled = True
        return True
    return False


def get_last_trace() -> CogneeTrace | None:
    """Return the most recent completed trace from the in-memory buffer.

    Call it right after an operation to inspect that operation: the returned ``CogneeTrace``
    offers ``summary()`` (root operation, total duration, per-span-name breakdown, errors),
    ``tree()`` and ``spans()``. Returns None when tracing is not set up or nothing has been
    recorded yet.
    """
    exporter = get_exporter()
    if exporter is None:
        return None
    spans = exporter.get_last_trace_spans()
    if spans is None:
        return None
    return CogneeTrace(spans)


def get_all_traces() -> list[CogneeTrace]:
    """Return all traces currently held in the in-memory buffer.

    The buffer keeps the 50 most recent traces and evicts older ones. Returns an empty
    list when tracing is not set up. Traces of all users are included; use
    ``GET /api/v1/activity/spans`` for a per-user view.
    """
    exporter = get_exporter()
    if exporter is None:
        return []
    all_traces = exporter.get_all_traces()
    return [CogneeTrace(spans) for spans in all_traces.values()]


def clear_traces() -> None:
    """Clear the in-memory trace buffer.

    Spans already sent to an OTLP backend are not affected. Tracing stays enabled.
    """
    exporter = get_exporter()
    if exporter is not None:
        exporter.clear()
