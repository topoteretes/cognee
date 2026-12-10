"""Setup/integration health report for local Cognee installs.

Produces a redacted report that distinguishes configuration, live connectivity,
and optional end-to-end verification. Never exposes secrets.
"""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.util import find_spec
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from cognee.api.v1.health.health import ComponentHealth, HealthStatus, health_checker
from cognee.infrastructure.databases.graph import get_graph_config
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.infrastructure.databases.relational.config import get_relational_config
from cognee.infrastructure.databases.vector import get_vectordb_config
from cognee.infrastructure.databases.vector.embeddings.config import (
    get_embedding_context_config,
    resolve_embedding_defaults,
    resolve_embedding_names,
)
from cognee.infrastructure.llm.config import (
    get_llm_config,
    get_llm_context_config,
    resolve_structured_output_framework,
)
from cognee.modules.operations.scrub_error import scrub_error_message
from cognee.modules.pipelines.models import PipelineRun, PipelineRunStatus
from cognee.modules.search.models.Query import Query
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import ADD_PIPELINE_NAME, COGNIFY_PIPELINE_NAME
from cognee.version import get_cognee_version

logger = get_logger()


class ConfigStatus(BaseModel):
    valid: bool
    details: str


class ComponentCheck(BaseModel):
    status: HealthStatus
    provider: str | None = None
    response_time_ms: int | None = None
    details: str
    configured: bool | None = None
    connected: bool | None = None


class LLMSetupInfo(BaseModel):
    provider: str
    model: str
    endpoint_type: str
    endpoint_configured: bool
    api_key_configured: bool
    structured_output_framework: str
    instructor_mode: str
    structured_output_capable: bool
    structured_output_status: str
    config: ConfigStatus
    connectivity: ComponentCheck | None = None


class EmbeddingSetupInfo(BaseModel):
    provider: str | None
    model: str | None
    vector_dimension: int | None
    endpoint_type: str
    endpoint_configured: bool
    api_key_configured: bool
    config: ConfigStatus
    connectivity: ComponentCheck | None = None


class StorageSetupInfo(BaseModel):
    name: str
    provider: str | None = None
    configured: bool
    connectivity: ComponentCheck | None = None


class DatasetStatusInfo(BaseModel):
    dataset_count: int
    available: bool
    last_ingestion: dict[str, Any] | None = None
    last_cognify: dict[str, Any] | None = None
    last_search: dict[str, Any] | None = None


class RecentErrorInfo(BaseModel):
    timestamp: str | None = None
    component: str
    operation: str | None = None
    error: str
    remediation: str | None = None


class SetupHealthReport(BaseModel):
    status: HealthStatus
    timestamp: str
    version: str
    api: dict[str, Any]
    web_ui: dict[str, Any]
    llm: LLMSetupInfo
    embedding: EmbeddingSetupInfo
    relational_db: StorageSetupInfo
    vector_db: StorageSetupInfo
    graph_db: StorageSetupInfo
    file_storage: StorageSetupInfo
    datasets: DatasetStatusInfo
    recent_errors: list[RecentErrorInfo] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)


def _endpoint_type(endpoint: str | None) -> str:
    if not endpoint:
        return "default"
    value = endpoint.strip().lower()
    if "azure" in value:
        return "azure"
    if "localhost" in value or "127.0.0.1" in value or "0.0.0.0" in value:
        return "local"
    if value.startswith(("http://", "https://")):
        return "custom_http"
    return "configured"


def _safe_error(error: Exception) -> str:
    message = scrub_error_message(error)
    if message:
        return message
    return type(error).__name__


def _remediation_for(component: str, error: str = "") -> str:
    lowered = (error or "").lower()
    hints = {
        "llm_provider": "Check LLM_PROVIDER/LLM_MODEL/LLM_API_KEY/LLM_ENDPOINT in .env, then run LLM test connection.",
        "embedding_service": "Check EMBEDDING_PROVIDER/EMBEDDING_MODEL/EMBEDDING_API_KEY/EMBEDDING_ENDPOINT and vector dimensions, then run embedding test.",
        "relational_db": "Check DB_PROVIDER/DB_HOST/DB_PORT/DB_NAME/DB_USERNAME/DB_PASSWORD and ensure the database is reachable.",
        "vector_db": "Check VECTOR_DB_PROVIDER and its URL/path/credentials; ensure the vector store is running and writable.",
        "graph_db": "Check GRAPH_DATABASE_PROVIDER/GRAPH_DATABASE_URL and credentials; ensure the graph backend is reachable.",
        "file_storage": "Check DATA_ROOT_DIRECTORY (or storage backend config) exists and is writable.",
        "end_to_end": "Run component tests first (DB, vector, LLM, embedding). Fix the first failing component, then rerun the end-to-end test.",
    }
    component_hint = hints.get(
        component, "Check configuration for this component and rerun the test."
    )
    if (
        "auth" in lowered
        or "api key" in lowered
        or "unauthorized" in lowered
        or "401" in lowered
        or "403" in lowered
    ):
        return f"Authentication failed. Verify the configured API key/credentials (secrets are never shown). {component_hint}"
    if "dimension" in lowered or ("vector" in lowered and "size" in lowered):
        return f"Possible embedding/vector dimension mismatch. Ensure EMBEDDING_DIMENSIONS matches the embedding model and target vector collection. {component_hint}"
    if "timeout" in lowered:
        return f"Connection timed out. Verify the endpoint/service is reachable and not blocked by firewall/VPN. {component_hint}"
    if "connection" in lowered or "refused" in lowered or "unreachable" in lowered:
        return f"Connection failed. Verify host/port/path, service availability, and credentials. {component_hint}"
    return component_hint


def _component_check(
    component: ComponentHealth | None, *, configured: bool | None = None
) -> ComponentCheck:
    if component is None:
        return ComponentCheck(
            status=HealthStatus.DEGRADED,
            details="Not checked",
            configured=configured,
            connected=None,
        )
    return ComponentCheck(
        status=component.status,
        provider=component.provider,
        response_time_ms=component.response_time_ms,
        details=scrub_error_message(component.details) or "",
        configured=configured,
        connected=component.status == HealthStatus.HEALTHY,
    )


async def _llm_config_info() -> tuple[LLMSetupInfo, list[RecentErrorInfo]]:
    errors: list[RecentErrorInfo] = []
    config = get_llm_config()
    framework = resolve_structured_output_framework(config)
    api_key_configured = bool((config.llm_api_key or "").strip())
    endpoint_configured = bool((config.llm_endpoint or "").strip())
    provider = (config.llm_provider or "").strip() or "unknown"
    model = (config.llm_model or "").strip() or "unknown"

    provider_present = bool(provider and provider != "unknown")
    provider_lower = provider.lower()
    needs_key = provider_lower not in {"ollama", "llama_cpp", "mcp-sampling"}
    # A keyed provider without a key cannot run, so it is not "valid" even
    # though provider/model are set. This keeps the report and overall status
    # honest when LLM_API_KEY is missing.
    valid = provider_present and (not needs_key or api_key_configured)

    if not provider_present:
        details = "LLM provider is not configured."
    elif needs_key and not api_key_configured:
        details = "LLM configuration found, but API key is not set."
    else:
        details = "LLM configuration is present."

    capable = True
    so_status = f"Configured via {framework}."
    if framework == "baml":
        if find_spec("baml_py") is not None:
            so_status = "BAML structured output is configured and baml_py is installed."
        else:
            capable = False
            so_status = "BAML is selected but baml_py is not installed."
    elif framework == "litellm_native":
        so_status = "litellm_native structured output is configured (schema/native with prompted fallback depending on model)."
    else:
        mode = (config.llm_instructor_mode or "default").strip() or "default"
        so_status = f"Instructor structured output is configured (mode: {mode})."

    info = LLMSetupInfo(
        provider=provider,
        model=model,
        endpoint_type=_endpoint_type(config.llm_endpoint),
        endpoint_configured=endpoint_configured,
        api_key_configured=api_key_configured,
        structured_output_framework=framework,
        instructor_mode=(config.llm_instructor_mode or "").strip() or "default",
        structured_output_capable=capable,
        structured_output_status=so_status,
        config=ConfigStatus(valid=valid, details=details),
        connectivity=None,
    )
    if not capable:
        errors.append(
            RecentErrorInfo(
                timestamp=datetime.now(timezone.utc).isoformat(),
                component="structured_output",
                operation="config_check",
                error=so_status,
                remediation="Install the required structured-output dependency or set STRUCTURED_OUTPUT_FRAMEWORK=litellm_native.",
            )
        )
    return info, errors


async def _embedding_config_info() -> tuple[EmbeddingSetupInfo, list[RecentErrorInfo]]:
    errors: list[RecentErrorInfo] = []
    # Match the engine: it resolves (provider, model, dimension) from the context
    # config via resolve_embedding_defaults, which applies the keyless local
    # fastembed fallback. Reading config.embedding_dimensions directly would show
    # the OpenAI default (e.g. 3072) while the engine runs a different local model
    # (e.g. 1024).
    config = get_embedding_context_config()
    llm_config = get_llm_context_config()
    api_key_configured = bool((config.embedding_api_key or "").strip())
    endpoint_configured = bool((config.embedding_endpoint or "").strip())

    valid = False
    dimension = config.embedding_dimensions
    try:
        provider, model, dimension = resolve_embedding_defaults(config, llm_config)
        valid = bool(provider and model)
        if not valid:
            details = "Embedding provider/model is not configured."
        elif dimension is None:
            details = "Embedding configuration found, but vector dimension is not resolved."
        else:
            details = "Embedding configuration is present."
    except Exception as e:  # noqa: BLE001  # a health report must never raise
        # e.g. the keyless local default was selected but fastembed is missing.
        provider, model = resolve_embedding_names(config, llm_config)
        msg = _safe_error(e)
        details = f"Embedding configuration cannot run: {msg}"
        errors.append(
            RecentErrorInfo(
                timestamp=datetime.now(timezone.utc).isoformat(),
                component="embedding_service",
                operation="config_check",
                error=msg,
                remediation=_remediation_for("embedding_service", msg),
            )
        )

    return (
        EmbeddingSetupInfo(
            provider=provider,
            model=model,
            vector_dimension=dimension,
            endpoint_type=_endpoint_type(config.embedding_endpoint),
            endpoint_configured=endpoint_configured,
            api_key_configured=api_key_configured,
            config=ConfigStatus(valid=valid, details=details),
            connectivity=None,
        ),
        errors,
    )


async def _dataset_status(user: User) -> DatasetStatusInfo:
    from cognee.modules.data.methods import get_datasets

    dataset_count = 0
    last_ingestion = None
    last_cognify = None
    last_search = None
    try:
        dataset_count = len(await get_datasets(user.id))
    except Exception:
        logger.debug("Could not load datasets for the setup report", exc_info=True)

    try:
        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:

            async def _last_pipeline(name: str) -> dict[str, Any] | None:
                q = (
                    select(PipelineRun)
                    .filter(
                        PipelineRun.user_id == user.id,
                        PipelineRun.pipeline_name == name,
                        PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                    )
                    .order_by(desc(PipelineRun.created_at))
                    .limit(1)
                )
                run = (await session.execute(q)).scalars().first()
                if not run:
                    return None
                return {
                    "timestamp": run.created_at.isoformat() if run.created_at else None,
                    "dataset_id": str(run.dataset_id) if run.dataset_id else None,
                    "pipeline_name": run.pipeline_name,
                    "status": run.status.value if run.status else None,
                }

            last_ingestion = await _last_pipeline(ADD_PIPELINE_NAME)
            last_cognify = await _last_pipeline(COGNIFY_PIPELINE_NAME)

            q = (
                select(Query)
                .filter(Query.user_id == user.id)
                .order_by(desc(Query.created_at))
                .limit(1)
            )
            last_query = (await session.execute(q)).scalars().first()
            if last_query:
                last_search = {
                    "timestamp": last_query.created_at.isoformat()
                    if last_query.created_at
                    else None,
                    "query_type": last_query.query_type,
                    "dataset_id": str(last_query.dataset_id) if last_query.dataset_id else None,
                }
    except Exception:
        logger.debug("Could not load dataset/run status", exc_info=True)

    return DatasetStatusInfo(
        dataset_count=dataset_count,
        available=dataset_count > 0,
        last_ingestion=last_ingestion,
        last_cognify=last_cognify,
        last_search=last_search,
    )


async def _recent_errors(user: User, limit: int = 10) -> list[RecentErrorInfo]:
    errors: list[RecentErrorInfo] = []
    try:
        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:
            q = (
                select(PipelineRun)
                .filter(
                    PipelineRun.user_id == user.id,
                    (PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_ERRORED)
                    | (PipelineRun.error_message.is_not(None)),
                )
                .order_by(desc(PipelineRun.created_at))
                .limit(limit)
            )
            rows = (await session.execute(q)).scalars().all()
            for row in rows:
                msg = scrub_error_message(row.error_message) or "Pipeline run failed."
                component = row.pipeline_name or row.operation_name or "pipeline"
                errors.append(
                    RecentErrorInfo(
                        timestamp=row.created_at.isoformat() if row.created_at else None,
                        component=component,
                        operation=row.operation_name or row.pipeline_name,
                        error=msg,
                        remediation=_remediation_for(component, msg),
                    )
                )
    except Exception:
        logger.debug("Could not load recent errors", exc_info=True)
    return errors


async def get_setup_health_report(
    user: User, *, include_connectivity: bool = True
) -> SetupHealthReport:
    from cognee.infrastructure.session.capture import CAPABILITY, supported

    llm_info, config_errors = await _llm_config_info()
    embedding_info, embedding_errors = await _embedding_config_info()
    datasets = await _dataset_status(user)
    recent_errors = (config_errors + embedding_errors + await _recent_errors(user, limit=8))[:10]

    components = {}
    if include_connectivity:
        # Run storage/connectivity checks; skip live LLM/embedding provider calls here
        # to avoid unexpected cost/latency. Use the per-component test buttons for those.
        basic = await health_checker.get_health_status(detailed=False)
        components = dict(basic.components)

    relational_config = get_relational_config()
    vector_config = get_vectordb_config()
    graph_config = get_graph_config()

    relational = StorageSetupInfo(
        name="relational_db",
        provider=relational_config.db_provider,
        configured=bool(relational_config.db_provider),
        connectivity=_component_check(
            components.get("relational_db"), configured=bool(relational_config.db_provider)
        ),
    )
    vector = StorageSetupInfo(
        name="vector_db",
        provider=vector_config.vector_db_provider,
        configured=bool(vector_config.vector_db_provider),
        connectivity=_component_check(
            components.get("vector_db"), configured=bool(vector_config.vector_db_provider)
        ),
    )
    graph = StorageSetupInfo(
        name="graph_db",
        provider=graph_config.graph_database_provider,
        configured=bool(graph_config.graph_database_provider),
        connectivity=_component_check(
            components.get("graph_db"), configured=bool(graph_config.graph_database_provider)
        ),
    )
    file_storage = StorageSetupInfo(
        name="file_storage",
        provider=components.get("file_storage").provider
        if components.get("file_storage")
        else "local",
        configured=True,
        connectivity=_component_check(components.get("file_storage"), configured=True),
    )

    # LLM/embedding connectivity is reported as not-checked in the report; use test buttons.
    llm_info.connectivity = ComponentCheck(
        status=HealthStatus.DEGRADED,
        provider=llm_info.provider,
        details="Not checked on report load. Use 'Test connection' to run a live check.",
        configured=llm_info.config.valid
        or bool(llm_info.api_key_configured or llm_info.endpoint_configured),
        connected=None,
    )
    embedding_info.connectivity = ComponentCheck(
        status=HealthStatus.DEGRADED,
        provider=embedding_info.provider,
        details="Not checked on report load. Use 'Test connection' to run a live check.",
        configured=embedding_info.config.valid,
        connected=None,
    )

    critical = [relational, vector, graph, file_storage]
    overall = HealthStatus.HEALTHY
    if any(c.connectivity and c.connectivity.status == HealthStatus.UNHEALTHY for c in critical):
        overall = HealthStatus.UNHEALTHY
    elif (
        any(c.connectivity and c.connectivity.status == HealthStatus.DEGRADED for c in critical)
        or not llm_info.config.valid
        or not embedding_info.config.valid
    ):
        overall = HealthStatus.DEGRADED

    capabilities = ["session_summary_v1", "context_usage_v1"]
    if supported():
        capabilities.append(CAPABILITY)

    return SetupHealthReport(
        status=overall,
        timestamp=datetime.now(timezone.utc).isoformat(),
        version=get_cognee_version(),
        api={"status": "ready", "health": "ok"},
        web_ui={
            "status": "unknown",
            "details": "Web UI reachability is reported by the browser UI; this endpoint confirms API reachability only.",
        },
        llm=llm_info,
        embedding=embedding_info,
        relational_db=relational,
        vector_db=vector,
        graph_db=graph,
        file_storage=file_storage,
        datasets=datasets,
        recent_errors=recent_errors,
        capabilities=capabilities,
    )


async def run_component_test(component: str) -> dict[str, Any]:
    checks = {
        "relational_db": health_checker.check_relational_db,
        "vector_db": health_checker.check_vector_db,
        "graph_db": health_checker.check_graph_db,
        "file_storage": health_checker.check_file_storage,
        "llm_provider": health_checker.check_llm_provider,
        "embedding_service": health_checker.check_embedding_service,
    }
    if component not in checks:
        return {
            "component": component,
            "status": "error",
            "passed": False,
            "details": "Unknown component. Allowed: " + ", ".join(sorted(checks.keys())),
            "remediation": "Choose a supported component.",
        }
    try:
        result = await checks[component]()
        passed = result.status == HealthStatus.HEALTHY
        details = scrub_error_message(result.details) or ""
        return {
            "component": component,
            "status": result.status,
            "passed": passed,
            "provider": result.provider,
            "response_time_ms": result.response_time_ms,
            "details": details,
            "remediation": None if passed else _remediation_for(component, details),
        }
    except Exception as e:  # noqa: BLE001  # report the failure, never raise from a health test
        msg = _safe_error(e)
        return {
            "component": component,
            "status": "unhealthy",
            "passed": False,
            "details": msg,
            "remediation": _remediation_for(component, msg),
        }


async def run_end_to_end_test(user) -> dict[str, Any]:
    """Write/read/delete a temporary test record to verify the memory path.

    Requires an authenticated caller (enforced by router). Uses a clearly marked
    temporary dataset and cleans up after itself.
    """
    from cognee import add as cognee_add
    from cognee import cognify as cognee_cognify
    from cognee import search as cognee_search
    from cognee.modules.data.methods import delete_dataset, get_datasets_by_name
    from cognee.modules.search.types import SearchType

    dataset_name = f"__cognee_health_probe__{uuid4().hex[:12]}"
    probe_text = f"COGNEE_HEALTH_PROBE {uuid4()}"
    started = datetime.now(timezone.utc)
    steps: list[dict[str, Any]] = []
    try:
        await cognee_add(probe_text, dataset_name=dataset_name, user=user)
        steps.append({"step": "add", "passed": True, "details": "Temporary test data written."})

        await cognee_cognify(datasets=[dataset_name], user=user)
        steps.append(
            {
                "step": "cognify",
                "passed": True,
                "details": "Temporary test data processed into memory.",
            }
        )

        datasets = await get_datasets_by_name([dataset_name], user.id)
        dataset_ids = [ds.id for ds in datasets]
        results = await cognee_search(
            query_type=SearchType.CHUNKS,
            query_text="COGNEE_HEALTH_PROBE",
            dataset_ids=dataset_ids or None,
            datasets=[dataset_name] if not dataset_ids else None,
            user=user,
        )
        found = False
        for item in results or []:
            text = str(getattr(item, "text", item))
            if "COGNEE_HEALTH_PROBE" in text:
                found = True
                break
        if not found:
            raise RuntimeError("Probe data was written but could not be read back via search.")
        steps.append(
            {
                "step": "search_readback",
                "passed": True,
                "details": "Temporary test data read back successfully.",
            }
        )

        return {
            "status": "pass",
            "passed": True,
            "dataset_name": dataset_name,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "steps": steps,
            "details": "End-to-end write/read verification passed.",
            "remediation": None,
        }
    except Exception as e:  # noqa: BLE001  # report the failure, never raise from a health test
        msg = _safe_error(e)
        if not steps:
            failed_step = "add"
        elif len(steps) == 1:
            failed_step = "cognify"
        else:
            failed_step = "search_readback"
        steps.append({"step": failed_step, "passed": False, "details": msg})
        return {
            "status": "fail",
            "passed": False,
            "dataset_name": dataset_name,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "steps": steps,
            "details": msg,
            "remediation": _remediation_for("end_to_end", msg),
        }
    finally:
        try:
            datasets = await get_datasets_by_name([dataset_name], user.id)
            for ds in datasets:
                await delete_dataset(ds)
        except Exception:
            logger.warning(
                "Failed to clean up health probe dataset %s", dataset_name, exc_info=True
            )
