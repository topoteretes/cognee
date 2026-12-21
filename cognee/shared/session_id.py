from cognee.exceptions import CogneeValidationError


def normalize_session_id(session_id: str | None) -> str | None:
    """The session id every public entry point works with.

    ``None``, empty or blank is no session (``None``); a real id loses its surrounding
    spaces, so one id names one session whichever entry point it came through. Anything
    that is not a string is refused.
    """
    if session_id is None:
        return None
    if not isinstance(session_id, str):
        raise CogneeValidationError(
            message=f"session_id must be a string, not {type(session_id).__name__}.",
            name="InvalidSessionIdError",
            log=False,
        )
    return session_id.strip() or None


def require_session_id(session_id: str | None) -> str:
    """``normalize_session_id`` for an operation that has no default session."""
    normalized = normalize_session_id(session_id)
    if normalized is None:
        raise CogneeValidationError(
            message="session_id is required: pass a non-blank session id.",
            name="InvalidSessionIdError",
            log=False,
        )
    return normalized
