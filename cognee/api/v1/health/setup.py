"""Setup/integration health report for local Cognee installs.

Produces a redacted report that distinguishes configuration, live connectivity,
and optional end-to-end verification. Never exposes secrets.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from importlib.util import find_spec
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field
from sqlalchemy import desc, func, or_, select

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


class DatasetDimensionMismatch(BaseModel):
    dataset_id: str
    dataset_name: str | None = None
    stored_model: str | None = None
    stored_dimension: int | None = None


class EmbeddingDimensionAgreement(BaseModel):
    status: HealthStatus
    configured_dimension: int | None = None
    probe_dimension: int | None = None
    datasets_checked: int = 0
    mismatched_datasets: list[DatasetDimensionMismatch] = Field(default_factory=list)
    details: str
    remediation: str | None = None


class EmbeddingSetupInfo(BaseModel):
    provider: str | None
    model: str | None
    vector_dimension: int | None
    endpoint_type: str
    endpoint_configured: bool
    api_key_configured: bool
    config: ConfigStatus
    connectivity: ComponentCheck | None = None
    dimension_agreement: EmbeddingDimensionAgreement | None = None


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
    # A later successful run of the same pipeline/operation means this failure
    # no longer reflects the current setup; it is kept as history.
    superseded: bool = False
    superseded_at: str | None = None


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
    if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
        return f"Provider rate limit or quota reached. Wait for the limit to reset, lower request concurrency, or switch model/provider. {component_hint}"
    if (
        "503" in lowered
        or "service unavailable" in lowered
        or "unavailable" in lowered
        or "overloaded" in lowered
        or "high demand" in lowered
    ):
        return f"Provider temporarily overloaded. Retry later or switch model/provider. {component_hint}"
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


def _dimension_agreement(
    configured_dimension: int | None,
    probe_dimension: int | None,
    dataset_records: list[dict[str, Any]],
) -> EmbeddingDimensionAgreement:
    """Compare the configured width with the live probe and recorded datasets.

    Three numbers can each look healthy while ingestion still fails: the width
    cognee is configured to expect, the width the embedding service actually
    returns, and the width each dataset's vectors were built with. ``dataset_records``
    carries the recorded ``embedding_model``/``embedding_dimensions`` per dataset.
    """
    # With no configured width (an embedding_worker that learns it from the worker),
    # the probe is the only width known, so compare datasets against it.
    effective = configured_dimension if configured_dimension is not None else probe_dimension
    mismatches = [
        DatasetDimensionMismatch(**record)
        for record in dataset_records
        if effective is not None and record.get("stored_dimension") != effective
    ]
    checked = len(dataset_records)

    if effective is None:
        return EmbeddingDimensionAgreement(
            status=HealthStatus.DEGRADED,
            configured_dimension=configured_dimension,
            probe_dimension=probe_dimension,
            datasets_checked=checked,
            details="Embedding dimension is not resolved, so it cannot be compared.",
            remediation=_remediation_for("embedding_service", "dimension"),
        )

    if (
        configured_dimension is not None
        and probe_dimension is not None
        and probe_dimension != configured_dimension
    ):
        return EmbeddingDimensionAgreement(
            status=HealthStatus.UNHEALTHY,
            configured_dimension=configured_dimension,
            probe_dimension=probe_dimension,
            datasets_checked=checked,
            details=(
                f"Configured dimension is {configured_dimension}, but the embedding service "
                f"returned {probe_dimension}. Writes will fail with a vector-size error."
            ),
            remediation=(
                f"Set EMBEDDING_DIMENSIONS (or EMBEDDING_MODEL) so the active model returns "
                f"{configured_dimension}, or change the setting to match the {probe_dimension} "
                "the provider actually returns."
            ),
        )

    if mismatches:
        first = mismatches[0]
        affected = ", ".join(item.dataset_name or item.dataset_id for item in mismatches)
        return EmbeddingDimensionAgreement(
            status=HealthStatus.UNHEALTHY,
            configured_dimension=configured_dimension,
            probe_dimension=probe_dimension,
            datasets_checked=checked,
            mismatched_datasets=mismatches,
            details=(
                f"{len(mismatches)} of {checked} dataset(s) were built with a different embedding "
                f"width (for example {first.dataset_name or first.dataset_id}: "
                f"{first.stored_dimension}). This dataset cannot be used until it matches."
            ),
            remediation=(
                f"Set EMBEDDING_MODEL back to the model that built {affected} "
                f"({first.stored_dimension} dimensions), delete and re-ingest the affected "
                "dataset(s), or call reembed_dataset for them."
            ),
        )

    if probe_dimension is None:
        if checked:
            details = (
                f"Configured dimension {configured_dimension} matches {checked} recorded "
                "dataset(s); live probe not run yet."
            )
        else:
            details = (
                f"Configured dimension is {configured_dimension}; no recorded dataset to "
                "compare. Live probe not run yet."
            )
        return EmbeddingDimensionAgreement(
            status=HealthStatus.DEGRADED,
            configured_dimension=configured_dimension,
            probe_dimension=None,
            datasets_checked=checked,
            details=details,
            remediation="Run the embedding 'Test connection' to probe the live embedding width.",
        )

    if configured_dimension is None:
        details = f"Live probe returned {probe_dimension} dimensions"
    else:
        details = f"Configured dimension {configured_dimension} matches the live probe"
    details += f" and {checked} recorded dataset(s)." if checked else "; no recorded datasets."
    return EmbeddingDimensionAgreement(
        status=HealthStatus.HEALTHY,
        configured_dimension=configured_dimension,
        probe_dimension=probe_dimension,
        datasets_checked=checked,
        details=details,
    )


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


async def _embedding_dimension_agreement(
    user: User,
    configured_dimension: int | None,
    probe_dimension: int | None = None,
) -> EmbeddingDimensionAgreement:
    """Read each dataset's recorded embedding width and compare it with the config.

    The record is the same one ``ensure_embedding_model_matches`` checks before
    entering a dataset context, so a mismatch reported here is a real 409 on the
    next add/cognify/search — not a guess made from the vector store.
    """
    try:
        from cognee.infrastructure.databases.utils.ensure_embedding_model_matches import (
            DIMENSIONS_KEY,
            MODEL_KEY,
        )
        from cognee.modules.data.methods import get_datasets
        from cognee.modules.users.models import DatasetDatabase

        datasets = await get_datasets(user.id)
        dataset_names = {dataset.id: dataset.name for dataset in datasets}
        records: list[dict[str, Any]] = []
        if datasets:
            db_engine = get_relational_engine()
            async with db_engine.get_async_session() as session:
                rows = (
                    (
                        await session.execute(
                            select(DatasetDatabase).where(
                                DatasetDatabase.dataset_id.in_([dataset.id for dataset in datasets])
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
            for row in rows:
                info = row.vector_database_connection_info or {}
                stored_dimension = info.get(DIMENSIONS_KEY)
                if stored_dimension is None:
                    # A dataset whose store predates the record: the store's own
                    # width is the authority, and reading it needs that dataset's
                    # context, so leave it out rather than guess.
                    continue
                records.append(
                    {
                        "dataset_id": str(row.dataset_id),
                        "dataset_name": dataset_names.get(row.dataset_id),
                        "stored_model": info.get(MODEL_KEY),
                        "stored_dimension": stored_dimension,
                    }
                )
        return _dimension_agreement(configured_dimension, probe_dimension, records)
    except Exception:
        logger.debug("Could not check dataset embedding dimensions", exc_info=True)
        return EmbeddingDimensionAgreement(
            status=HealthStatus.DEGRADED,
            configured_dimension=configured_dimension,
            probe_dimension=probe_dimension,
            details="Could not read the recorded dataset embedding dimensions.",
            remediation="Refresh the report; if it persists, check the relational database.",
        )


async def _dataset_status(user: User) -> DatasetStatusInfo:
    from cognee.modules.data.methods import get_datasets

    datasets = []
    last_ingestion = None
    last_cognify = None
    last_search = None
    try:
        datasets = await get_datasets(user.id)
    except Exception:
        logger.debug("Could not load datasets for the setup report", exc_info=True)

    dataset_count = len(datasets)
    dataset_ids = [dataset.id for dataset in datasets]

    try:
        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:

            async def _last_pipeline(name: str) -> dict[str, Any] | None:
                # Only runs whose dataset still exists count. A deleted dataset's
                # history (for example, the end-to-end probe) must not be reported
                # as the last successful operation.
                if not dataset_ids:
                    return None
                q = (
                    select(PipelineRun)
                    .filter(
                        PipelineRun.user_id == user.id,
                        PipelineRun.pipeline_name == name,
                        PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                        PipelineRun.dataset_id.in_(dataset_ids),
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

            q = select(Query).filter(Query.user_id == user.id)
            if dataset_ids:
                q = q.filter(or_(Query.dataset_id.is_(None), Query.dataset_id.in_(dataset_ids)))
            else:
                q = q.filter(Query.dataset_id.is_(None))
            q = q.order_by(desc(Query.created_at)).limit(1)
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


def _superseded_by(
    created_at: datetime | None,
    pipeline_name: str | None,
    operation_name: str | None,
    dataset_id: UUID | None,
    latest_success: dict[tuple[str | None, str | None, UUID | None], datetime],
) -> datetime | None:
    """Latest successful run that came after this failure, if any.

    Matched by pipeline name or operation name: success of the same pipeline is
    the evidence that the failing path works now.
    """
    if created_at is None:
        return None

    def comparable(value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    failure_at = comparable(created_at)
    later = [
        completed_at
        for (name, operation, successful_dataset_id), completed_at in latest_success.items()
        if successful_dataset_id == dataset_id
        and (
            (pipeline_name and name == pipeline_name)
            or (operation_name and operation == operation_name)
        )
    ]
    if not later:
        return None
    completed_at = max(comparable(value) for value in later)
    return completed_at if completed_at > failure_at else None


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

            latest_success: dict[tuple[str | None, str | None, UUID | None], datetime] = {}
            names = {row.pipeline_name for row in rows if row.pipeline_name}
            operations = {row.operation_name for row in rows if row.operation_name}
            if names or operations:
                q_success = (
                    select(
                        PipelineRun.pipeline_name,
                        PipelineRun.operation_name,
                        PipelineRun.dataset_id,
                        func.max(func.coalesce(PipelineRun.ended_at, PipelineRun.created_at)),
                    )
                    .filter(
                        PipelineRun.user_id == user.id,
                        PipelineRun.status == PipelineRunStatus.DATASET_PROCESSING_COMPLETED,
                        or_(
                            PipelineRun.pipeline_name.in_(names),
                            PipelineRun.operation_name.in_(operations),
                        ),
                    )
                    .group_by(
                        PipelineRun.pipeline_name,
                        PipelineRun.operation_name,
                        PipelineRun.dataset_id,
                    )
                )
                for name, operation, dataset_id, completed_at in (
                    await session.execute(q_success)
                ).all():
                    latest_success[(name, operation, dataset_id)] = completed_at

            for row in rows:
                msg = scrub_error_message(row.error_message) or "Pipeline run failed."
                component = row.pipeline_name or row.operation_name or "pipeline"
                superseded_at = _superseded_by(
                    row.created_at,
                    row.pipeline_name,
                    row.operation_name,
                    row.dataset_id,
                    latest_success,
                )
                errors.append(
                    RecentErrorInfo(
                        timestamp=row.created_at.isoformat() if row.created_at else None,
                        component=component,
                        operation=row.operation_name or row.pipeline_name,
                        error=msg,
                        remediation=_remediation_for(component, msg),
                        superseded=superseded_at is not None,
                        superseded_at=superseded_at.isoformat() if superseded_at else None,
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
    embedding_info.dimension_agreement = await _embedding_dimension_agreement(
        user, embedding_info.vector_dimension
    )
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
        or (
            embedding_info.dimension_agreement is not None
            and embedding_info.dimension_agreement.status == HealthStatus.UNHEALTHY
        )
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


async def _run_embedding_component_test(user: User) -> dict[str, Any]:
    """Run one real embedding and compare its width with config and datasets.

    A single probe answers both the connectivity question and the dimension
    agreement, so the button costs one embedding call.
    """
    from cognee.infrastructure.llm.utils import test_embedding_connection

    started = time.time()
    try:
        probe_dimension = await test_embedding_connection()
    except Exception as e:  # noqa: BLE001  # report the failure, never raise from a health test
        msg = _safe_error(e)
        return {
            "component": "embedding_service",
            "status": "unhealthy",
            "passed": False,
            "details": msg,
            "remediation": _remediation_for("embedding_service", msg),
        }

    info, _ = await _embedding_config_info()
    agreement = await _embedding_dimension_agreement(user, info.vector_dimension, probe_dimension)
    passed = agreement.status == HealthStatus.HEALTHY
    return {
        "component": "embedding_service",
        "status": agreement.status,
        "passed": passed,
        "provider": info.provider,
        "response_time_ms": int((time.time() - started) * 1000),
        "details": agreement.details,
        "remediation": None if passed else agreement.remediation,
        "dimension_agreement": agreement.model_dump(mode="json"),
    }


async def run_component_test(component: str, user: User) -> dict[str, Any]:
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
    if component == "embedding_service":
        return await _run_embedding_component_test(user)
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
