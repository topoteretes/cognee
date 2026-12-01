"""Retries for explicitly replay-safe Postgres reads and deterministic upserts.

Never wrap arbitrary transactions with this helper: a connection lost during
commit can leave its outcome unknown. Embedding calls own their retry budget.
"""

import asyncio
import errno
import socket

from sqlalchemy.exc import DBAPIError

from cognee.infrastructure.databases.exceptions import EmbeddingException
from cognee.infrastructure.databases.postgres.deadlock import iter_error_chain
from cognee.infrastructure.utils.calculate_backoff import calculate_backoff
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


def connection_retry_exhausted(error: Exception) -> bool:
    """Honor the Cloud connection hook's budget through driver wrappers."""
    return any(
        getattr(cause, "_cognee_connect_retries_exhausted", False) is True
        for cause in iter_error_chain(error)
    )


def is_transient_postgres_error(exception: Exception) -> bool:
    chain = list(iter_error_chain(exception))
    # Bare socket errors may come from an embedding provider or a remote vector
    # store. Replaying those can bill embeddings twice. Require a DB boundary.
    database_error = any(isinstance(cause, DBAPIError) for cause in chain)
    for error in chain:
        if isinstance(error, EmbeddingException):
            return False
        state = getattr(error, "sqlstate", None)
        if state in {"08001", "08003", "08006", "57P03"}:
            return True
        if state == "08P01" and str(error).strip().lower() == "authentication timed out":
            return True
        if database_error and isinstance(error, socket.gaierror):
            return error.errno == socket.EAI_AGAIN
        if (
            database_error
            and isinstance(error, OSError)
            and error.errno
            in {
                errno.ECONNRESET,
                errno.ECONNREFUSED,
                errno.ETIMEDOUT,
            }
        ):
            return True
    return False


async def retry_postgres(operation):
    for attempt in range(3):
        try:
            return await operation()
        except Exception as error:
            if (
                attempt == 2
                or connection_retry_exhausted(error)
                or not is_transient_postgres_error(error)
            ):
                raise
            delay = calculate_backoff(attempt, initial_backoff=0.75, jitter=1 / 3)
            # Driver messages can contain SQL, parameters or private row data.
            logger.warning(
                "Retrying Postgres operation (%s), attempt %d/3", type(error).__name__, attempt + 2
            )
            await asyncio.sleep(delay)
