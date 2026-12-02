from cognee.exceptions import CogneeValidationError


def normalize_session_id(session_id: str | None) -> str | None:
    """The session id a public entry point works with: ``None`` for no session.

    An empty or blank string means no session, as it already does for ``remember``,
    ``improve``, the CLI and the HTTP forms ("leave empty"). Passed on as it was, it
    reached the session layer, which rejected it and was read as a failure there.
    """
    if session_id is None:
        return None
    if not isinstance(session_id, str):
        raise CogneeValidationError(
            message=f"session_id must be a string, not {type(session_id).__name__}.",
            name="InvalidSessionIdError",
            log=False,
        )
    return session_id if session_id.strip() else None
