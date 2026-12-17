from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from cognee.api.v1.health.setup import (
    get_setup_health_report,
    run_component_test,
    run_end_to_end_test,
)
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)


def get_setup_health_router():
    setup_router = APIRouter()

    @setup_router.get("", response_model=dict)
    async def setup_health_report(user: User = Depends(get_authenticated_user)):
        """
        Redacted local setup/integration report.

        Shows config validity, live connectivity, last successful operations, and recent errors
        for the authenticated user. Never exposes secrets (API keys, passwords, tokens,
        connection strings).
        """
        try:
            report = await get_setup_health_report(user, include_connectivity=True)
            return JSONResponse(status_code=200, content=report.model_dump())
        except Exception:
            logger.exception("Setup health report failed")
            return JSONResponse(
                status_code=503,
                content={"status": "unhealthy", "error": "Setup health report failed"},
            )

    # Declared before the "{component}" route: FastAPI matches in registration
    # order, so a literal path defined after the parameterized one would be
    # swallowed by it.
    @setup_router.post("/test/end-to-end", response_model=dict)
    async def setup_test_end_to_end(user: User = Depends(get_authenticated_user)):
        """
        Run an end-to-end write/read verification using a temporary test dataset.

        This endpoint writes and deletes temporary data, so it requires an
        authenticated caller. Secrets are never returned.
        """
        result = await run_end_to_end_test(user)
        status_code = 200 if result.get("passed") else 503
        return JSONResponse(status_code=status_code, content=result)

    @setup_router.post("/test/{component}", response_model=dict)
    async def setup_test_component(component: str, user: User = Depends(get_authenticated_user)):
        """
        Run a live connectivity/config test for one dependency.

        Allowed components: relational_db, vector_db, graph_db, file_storage,
        llm_provider, embedding_service. Returns redacted pass/fail details and
        remediation.
        """
        result = await run_component_test(component, user)
        status_code = 200 if result.get("passed") else 503
        if result.get("status") == "error":
            status_code = 400
        return JSONResponse(status_code=status_code, content=result)

    return setup_router
