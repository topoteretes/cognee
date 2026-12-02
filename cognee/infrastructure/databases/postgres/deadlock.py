"""Recognize a Postgres deadlock abort behind SQLAlchemy's error wrapping."""

from sqlalchemy.exc import DBAPIError

DEADLOCK_SQLSTATE = "40P01"


def iter_error_chain(error: BaseException):
    """Walk SQLAlchemy orig / explicit driver causes, tolerating cycles."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = getattr(error, "orig", None) or error.__cause__


def is_deadlock(error: BaseException) -> bool:
    """Whether Postgres aborted the statement to break a deadlock.

    SQLAlchemy raises its own ``DBAPIError`` and keeps the driver's error as
    ``orig``; with asyncpg that is an adapter error whose cause is the driver's
    ``DeadlockDetectedError``. The chain is walked for the deadlock sqlstate, so
    no driver is imported: the session cache runs on SQLite too.
    """
    if not isinstance(error, DBAPIError):
        return False
    return any(
        getattr(cause, "sqlstate", None) == DEADLOCK_SQLSTATE
        for cause in iter_error_chain(error.orig)
    )
