"""Bounded, PII-scrubbed error messages for pipeline_runs (SDK-399 follow-up).

Exception messages routinely echo user data (emails, file paths under a
home directory, API keys from provider errors, long identifiers). The
``error_message`` column is meant for operators debugging failures, so the
text is redacted with conservative patterns and hard-truncated before it is
persisted. The raw message still reaches logs/tracebacks as before — only
the durable typed column is scrubbed.

This module must stay import-light (stdlib only).
"""

import re

ERROR_MESSAGE_MAX_LENGTH = 512

# Regexes run over at most this window of the raw message (exceptions can
# embed megabyte payloads). Larger than the final bound so redactions that
# shrink the text (e.g. a long key collapsing to "[secret]") can't starve
# the output below ERROR_MESSAGE_MAX_LENGTH.
_SCRUB_WINDOW = ERROR_MESSAGE_MAX_LENGTH * 4

# Order matters: secret-shaped tokens are redacted before digit runs so a
# key is reported as one [secret], not a shredded mix of both markers.
_SCRUB_PATTERNS = [
    # Connection strings and credential assignments can appear in database causes.
    (re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/@\s]+:[^/@\s]+@"), r"\1[secret]@"),
    (re.compile(r"(?i)\b(password|api_key|access_token)\s*[=:]\s*[^\s,;]+"), r"\1=[secret]"),
    # email addresses
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]"),
    # bearer tokens and key-prefixed credentials (sk-..., api_key_..., token-...)
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "[secret]"),
    (re.compile(r"(?i)\b(?:sk|pk|rk|api|key|token|secret)[-_][A-Za-z0-9._-]{8,}\b"), "[secret]"),
    # long hex/base64-ish blobs (hashes, keys, signed payloads)
    (re.compile(r"\b[A-Fa-f0-9]{32,}\b"), "[secret]"),
    (re.compile(r"\b[A-Za-z0-9+/=_-]{40,}\b"), "[secret]"),
    # home-directory user names in paths
    (re.compile(r"(/(?:Users|home)/)[^/\s]+"), r"\1[user]"),
    (re.compile(r"([A-Za-z]:\\Users\\)[^\\\s]+"), r"\1[user]"),
    # long digit runs (phone numbers, account/card numbers)
    (re.compile(r"\b\d{6,}\b"), "[number]"),
]


def _database_error_summary(error: BaseException) -> str | None:
    # SQLAlchemy formats SQL and bound row values; driver errors can include
    # PostgreSQL DETAIL with the failing row too. Keep structural diagnostics,
    # never their text. Duck typing keeps this module free of database imports.
    original = getattr(error, "orig", None)
    is_statement_error = hasattr(error, "statement") and hasattr(error, "params")
    driver = original if isinstance(original, BaseException) else error
    sqlstate = getattr(driver, "sqlstate", None) or getattr(driver, "pgcode", None)
    if not is_statement_error and not isinstance(sqlstate, str):
        return None
    summary = type(error).__name__
    if driver is not error:
        summary += f" ({type(driver).__name__})"
    if isinstance(sqlstate, str) and re.fullmatch(r"[A-Z0-9]{5}", sqlstate):
        summary += f" SQLSTATE {sqlstate}"
    return summary


def scrub_error_message(message: object | None) -> str | None:
    """Redact PII/secret-shaped substrings and truncate to the column bound."""
    if message is None:
        return None
    database_summary = (
        _database_error_summary(message) if isinstance(message, BaseException) else None
    )
    text = database_summary if database_summary is not None else str(message)
    if isinstance(message, BaseException):
        text = text or type(message).__name__
        seen = {id(message)}
        cause = None if database_summary is not None else message.__cause__
        # Only explicit causes: implicit context may be an unrelated exception
        # handled earlier. Bound the work by the existing scrub window.
        while cause is not None and id(cause) not in seen and len(text) < _SCRUB_WINDOW:
            seen.add(id(cause))
            database_summary = _database_error_summary(cause)
            detail = (database_summary if database_summary is not None else str(cause))[
                :_SCRUB_WINDOW
            ]
            text += (
                f"; caused by {type(cause).__name__}: {detail}"
                if detail
                else f"; caused by {type(cause).__name__}"
            )
            cause = None if database_summary is not None else cause.__cause__
    if not text:
        return None
    text = text[:_SCRUB_WINDOW]
    for pattern, replacement in _SCRUB_PATTERNS:
        text = pattern.sub(replacement, text)
    if len(text) > ERROR_MESSAGE_MAX_LENGTH:
        text = text[: ERROR_MESSAGE_MAX_LENGTH - 1] + "…"
    return text
