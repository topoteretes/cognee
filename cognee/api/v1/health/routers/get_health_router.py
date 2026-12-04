from fastapi import APIRouter
from fastapi.responses import JSONResponse

from cognee.api.health.readiness_state import ReadinessStatus, get_readiness_state
from cognee.api.v1.health import HealthStatus, health_checker
from cognee.shared.logging_utils import get_logger
from cognee.version import get_cognee_version

logger = get_logger(__name__)


def get_health_router():
    health_router = APIRouter()

    @health_router.get("", response_model=dict)
    async def health_check():
        """
        Health check endpoint for liveness/readiness probes.

        Returns:
            - status: "ready" or "not ready"
            - health: overall health status (healthy/degraded/unhealthy)
            - readiness: "recovering", "ready", or "failed" (for startup recovery state)
            - version: API version
            - capabilities: list of supported capabilities
        """
        try:
            readiness_state = get_readiness_state()
            readiness_status = await readiness_state.get_status()
            readiness_error = await readiness_state.get_error()
            if readiness_status == ReadinessStatus.RECOVERING:
                # Recovery can hold the graph worker for minutes. Liveness must
                # not enqueue a database probe behind that rollback.
                status_code = 200
                health = HealthStatus.DEGRADED
                version = get_cognee_version()
            else:
                health_status = await health_checker.get_health_status(detailed=False)
                status_code = 503 if health_status.status == HealthStatus.UNHEALTHY else 200
                health = health_status.status
                version = health_status.version
            from cognee.infrastructure.session.capture import CAPABILITY, supported

            capabilities = ["session_summary_v1", "context_usage_v1"]
            if supported():
                capabilities.append(CAPABILITY)

            response = {
                "status": "ready" if status_code == 200 else "not ready",
                "health": health,
                "readiness": readiness_status.value,
                "version": version,
                "capabilities": capabilities,
            }
            if readiness_error:
                response["readiness_error"] = readiness_error

            return JSONResponse(status_code=status_code, content=response)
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

        Includes readiness information about startup recovery.
        """
        try:
            health_status = await health_checker.get_health_status(detailed=True)
            status_code = 200
            if (
                health_status.status == HealthStatus.UNHEALTHY
                or health_status.status == HealthStatus.DEGRADED
            ):
                status_code = 503

            readiness_state = get_readiness_state()
            readiness_status = await readiness_state.get_status()
            readiness_error = await readiness_state.get_error()

            response = health_status.model_dump()
            response["readiness"] = readiness_status.value
            if readiness_error:
                response["readiness_error"] = readiness_error

            return JSONResponse(status_code=status_code, content=response)
        except Exception:
            logger.exception("Detailed health check failed")
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "error": "Health check system failure"},
            )

    @health_router.get("/ready", response_model=dict)
    async def readiness_probe():
        """
        Kubernetes-style readiness probe.

        Returns 200 (OK) when startup recovery is complete and the API is fully ready.
        Returns 503 (Service Unavailable) when recovery is still running or has failed.
        """
        readiness_state = get_readiness_state()
        is_ready = await readiness_state.is_ready()

        if is_ready:
            return JSONResponse(status_code=200, content={"ready": True})
        else:
            status_code = 503
            readiness_status = await readiness_state.get_status()
            readiness_error = await readiness_state.get_error()

            response = {"ready": False, "readiness": readiness_status.value}
            if readiness_error:
                response["error"] = readiness_error

            return JSONResponse(status_code=status_code, content=response)

    return health_router
