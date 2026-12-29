from fastapi import APIRouter
from fastapi.responses import JSONResponse

from cognee.api.v1.health import HealthStatus, health_checker
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


def _server_modes() -> dict:
    """The process-wide modes that change how this server learns from every client.

    ``distillation`` is ``"coding"`` with ``DISTILLATION_MODE=coding`` and
    ``"default"`` otherwise; ``auto_feedback`` is whether per-turn feedback analysis
    runs (``CACHING`` and ``AUTO_FEEDBACK`` both on). A server keeps both for its
    lifetime and applies them to every client, so a client of a shared server reads
    them here to tell its user what the server it joined does. A mode that cannot be
    read is left out rather than failing the health check.
    """
    modes: dict = {}
    try:
        from cognee.modules.improve.config import coding_distillation_enabled

        modes["distillation"] = "coding" if coding_distillation_enabled() else "default"
    except Exception:
        logger.debug("Health check: distillation mode unreadable", exc_info=True)
    try:
        from cognee.infrastructure.session.feedback_detection import is_auto_feedback_enabled

        modes["auto_feedback"] = bool(is_auto_feedback_enabled())
    except Exception:
        logger.debug("Health check: auto feedback setting unreadable", exc_info=True)
    return modes


def get_health_router():
    health_router = APIRouter()

    @health_router.get("", response_model=dict)
    async def health_check():
        """
        Health check endpoint for liveness/readiness probes.
        """
        try:
            health_status = await health_checker.get_health_status(detailed=False)
            status_code = 503 if health_status.status == HealthStatus.UNHEALTHY else 200
            from cognee.infrastructure.session.capture import CAPABILITY, supported

            capabilities = ["session_summary_v1", "context_usage_v1", "coding_lessons_v1"]
            if supported():
                capabilities.append(CAPABILITY)

            return JSONResponse(
                status_code=status_code,
                content={
                    "status": "ready" if status_code == 200 else "not ready",
                    "health": health_status.status,
                    "version": health_status.version,
                    "capabilities": capabilities,
                    "modes": _server_modes(),
                },
            )
        except Exception:
            logger.exception("Health check failed")
            return JSONResponse(
                status_code=503,
                content={"status": "not ready", "reason": "health check failed"},
            )

    @health_router.get("/detailed", response_model=dict)
    async def detailed_health_check():
        """
        Comprehensive health status with component details.
        """
        try:
            health_status = await health_checker.get_health_status(detailed=True)
            status_code = 200
            if (
                health_status.status == HealthStatus.UNHEALTHY
                or health_status.status == HealthStatus.DEGRADED
            ):
                status_code = 503

            return JSONResponse(status_code=status_code, content=health_status.model_dump())
        except Exception:
            logger.exception("Detailed health check failed")
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "error": "Health check system failure"},
            )

    return health_router
