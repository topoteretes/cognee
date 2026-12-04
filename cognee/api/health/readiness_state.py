"""Global readiness state for pipeline recovery.

Tracks whether startup recovery has completed. This allows the API to answer
/health immediately (ready=false) while recovery runs in the background.
"""

import asyncio
from enum import Enum

from cognee.shared.logging_utils import get_logger

logger = get_logger("api.health.readiness_state")


class ReadinessStatus(str, Enum):
    """Readiness lifecycle states."""

    RECOVERING = "recovering"
    READY = "ready"
    FAILED = "failed"


class ReadinessState:
    """Event-loop-local readiness state for pipeline recovery."""

    def __init__(self) -> None:
        self._status: ReadinessStatus = ReadinessStatus.RECOVERING
        self._error: str | None = None
        self._lock = asyncio.Lock()

    async def mark_recovering(self) -> None:
        """Reset readiness when the API lifespan starts."""
        async with self._lock:
            self._status = ReadinessStatus.RECOVERING
            self._error = None

    async def mark_ready(self) -> None:
        """Mark recovery as complete."""
        async with self._lock:
            self._status = ReadinessStatus.READY
            self._error = None
            logger.info("API readiness: recovery complete")

    async def mark_failed(self, error: str) -> None:
        """Mark recovery as failed."""
        async with self._lock:
            self._status = ReadinessStatus.FAILED
            self._error = error
            logger.error("API readiness: recovery failed: %s", error)

    async def get_status(self) -> ReadinessStatus:
        """Get current readiness status."""
        async with self._lock:
            return self._status

    async def get_error(self) -> str | None:
        """Get error message if recovery failed."""
        async with self._lock:
            return self._error

    async def is_ready(self) -> bool:
        """Check if the API is ready to serve requests."""
        async with self._lock:
            return self._status == ReadinessStatus.READY


# Global instance
_readiness_state: ReadinessState | None = None


def get_readiness_state() -> ReadinessState:
    """Get the global readiness state instance."""
    global _readiness_state
    if _readiness_state is None:
        _readiness_state = ReadinessState()
    return _readiness_state


def reset_readiness_state() -> None:
    """Reset readiness state (for testing)."""
    global _readiness_state
    _readiness_state = None
