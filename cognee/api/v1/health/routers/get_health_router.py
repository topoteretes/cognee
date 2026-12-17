from fastapi import APIRouter
from fastapi.responses import JSONResponse

from cognee.api.v1.health import HealthStatus, health_checker
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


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
            from cognee.modules.improve.config import get_improve_config

            capabilities = ["session_summary_v1", "context_usage_v1", "coding_lessons_v1"]
            if supported():
                capabilities.append(CAPABILITY)
            if get_improve_config().coding_distillation:
                # A coding-agent plugin joining a server it did not start reads
                # the distillation mode here (DISTILLATION_MODE is per process).
                capabilities.append("coding_distillation_v1")

            return JSONResponse(
                status_code=status_code,
                content={
                    "status": "ready" if status_code == 200 else "not ready",
                    "health": health_status.status,
                    "version": health_status.version,
                    "capabilities": capabilities,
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
