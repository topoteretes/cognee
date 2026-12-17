"""The ``cognee`` symbols the server needs at import time, chosen by mode.

Direct mode re-exports the real objects, so its behaviour is unchanged. API mode
gets light stand-ins, so the process never imports ``cognee`` (FR-0016):

- logging goes to stderr through the standard library (stdout is the JSON-RPC
  channel), and there is no local log file;
- ``log_usage`` passes the function through. The real decorator is a no-op
  unless ``usage_logging`` is enabled, and would log to a local cache the API
  server never reads;
- ``JSONEncoder`` is the standard one, because API results come from
  ``response.json()`` and are already plain JSON;
- remediation hints use the same fallback as cores that predate the table;
- ``validate_retriever_specific_config`` does nothing, because the API server
  runs the same checks on ``POST /api/v1/recall`` and returns the same error;
  direct mode keeps the real checks so a bad config fails before ``recall()``;
- ``remote_caller_scope`` does nothing, because the server-side path and database
  gates it feeds live in the cognee core and an API-mode process holds none: the
  API server applies its own gates to the request this process forwards.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
from collections.abc import Callable
from typing import Any

try:
    from ._mode import API_MODE
except ImportError:
    from _mode import API_MODE

_LIGHT_LOGGER_NAME = "cognee.mcp"


def _fallback_find_remediation(message: str) -> str | None:
    return None


def _light_setup_logging(log_level: Any = None, name: str | None = None) -> logging.Logger:
    root = logging.getLogger()
    if not any(getattr(h, "_cognee_mcp_light", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        handler._cognee_mcp_light = True  # type: ignore[attr-defined]
        root.addHandler(handler)
        root.setLevel(log_level or os.environ.get("LOG_LEVEL", "INFO").upper())
    return logging.getLogger(name or _LIGHT_LOGGER_NAME)


def _light_get_logger(name: str | None = None, level: Any = None) -> logging.Logger:
    logger = _light_setup_logging(name=name)
    if level is not None:
        logger.setLevel(level)
    return logger


def _light_get_log_file_location() -> str | None:
    return None


def _light_log_usage(
    function_name: str | None = None, log_type: str = "function"
) -> Callable[[Callable], Callable]:
    def decorator(fn: Callable) -> Callable:
        return fn

    return decorator


def _light_validate_retriever_specific_config(config: Any = None) -> Any:
    return config


def _light_remote_caller_scope() -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()


if API_MODE:
    JSONEncoder: type[json.JSONEncoder] = json.JSONEncoder
    REMEDIATION_MARKER = " Fix: "
    find_remediation = _fallback_find_remediation
    get_logger = _light_get_logger
    setup_logging = _light_setup_logging
    get_log_file_location = _light_get_log_file_location
    log_usage = _light_log_usage
    remote_caller_scope = _light_remote_caller_scope
    validate_retriever_specific_config = _light_validate_retriever_specific_config
else:
    from cognee.modules.storage.utils import JSONEncoder  # type: ignore[assignment]

    try:
        from cognee.exceptions.remediation import (  # type: ignore[assignment]
            REMEDIATION_MARKER,
            find_remediation,
        )
    except ImportError:  # cognee-mcp pins a released cognee; older cores have no hint table
        REMEDIATION_MARKER = " Fix: "
        find_remediation = _fallback_find_remediation

    from cognee.api.DTO import validate_retriever_specific_config  # type: ignore[assignment]
    from cognee.modules.operations import remote_caller_scope  # type: ignore[assignment]
    from cognee.shared.logging_utils import (  # type: ignore[assignment]
        get_log_file_location,
        get_logger,
        setup_logging,
    )
    from cognee.shared.usage_logger import log_usage  # type: ignore[assignment]

__all__ = [
    "API_MODE",
    "REMEDIATION_MARKER",
    "JSONEncoder",
    "find_remediation",
    "get_log_file_location",
    "get_logger",
    "log_usage",
    "remote_caller_scope",
    "setup_logging",
    "validate_retriever_specific_config",
]
