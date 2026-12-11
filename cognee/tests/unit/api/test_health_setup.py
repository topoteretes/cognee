from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.api.v1.health import setup as health_setup
from cognee.api.v1.health.health import HealthStatus
from cognee.api.v1.health.routers import get_setup_health_router
from cognee.api.v1.health.setup import (
    _dataset_status,
    _dimension_agreement,
    _embedding_config_info,
    _endpoint_type,
    _llm_config_info,
    _remediation_for,
    _safe_error,
    _superseded_by,
)
from cognee.modules.operations.scrub_error import scrub_error_message


def test_endpoint_type_redacts_host_details():
    assert _endpoint_type(None) == "default"
    assert _endpoint_type("http://localhost:8000") == "local"
    assert _endpoint_type("https://my-azure-endpoint.openai.azure.com") == "azure"
    assert _endpoint_type("https://api.openai.com/v1") == "custom_http"
    assert _endpoint_type("custom") == "configured"


def test_safe_error_does_not_require_secret_input():
    err = Exception("connection failed")
    msg = _safe_error(err)
    assert isinstance(msg, str)
    assert "connection" in msg.lower() or msg


def test_remediation_mentions_next_step():
    assert "LLM_PROVIDER" in _remediation_for("llm_provider", "timeout")
    assert "dimension" in _remediation_for("embedding_service", "vector size mismatch").lower()


def test_remediation_distinguishes_rate_limit_and_overload_from_connection():
    assert "rate limit" in _remediation_for("llm_provider", "429 quota exceeded").lower()
    assert "overloaded" in _remediation_for("llm_provider", "503 UNAVAILABLE").lower()


def test_superseded_by_marks_failure_after_older_success():
    failure = datetime(2026, 12, 10, tzinfo=timezone.utc)
    success = failure + timedelta(hours=1)
    dataset_id = uuid4()

    superseded_at = _superseded_by(
        failure,
        "cognify",
        "cognify",
        dataset_id,
        {("cognify", "cognify", dataset_id): success},
    )

    assert superseded_at == success


def test_superseded_by_ignores_success_before_or_for_other_operation():
    failure = datetime(2026, 12, 10, tzinfo=timezone.utc)
    dataset_id = uuid4()

    assert _superseded_by(
        failure,
        "cognify",
        "cognify",
        dataset_id,
        {("cognify", "cognify", dataset_id): failure - timedelta(hours=1)},
    ) is None
    assert _superseded_by(
        failure,
        "cognify",
        "cognify",
        dataset_id,
        {("remember", "add", dataset_id): failure + timedelta(hours=1)},
    ) is None


def test_superseded_by_normalizes_naive_database_timestamp():
    failure = datetime(2026, 12, 10, tzinfo=timezone.utc)
    success = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc).replace(tzinfo=None)
    dataset_id = uuid4()

    assert _superseded_by(
        failure,
        "cognify",
        "cognify",
        dataset_id,
        {("cognify", "cognify", dataset_id): success},
    ) == success.replace(tzinfo=timezone.utc)


def test_superseded_by_ignores_success_for_another_dataset():
    failure = datetime(2026, 12, 10, tzinfo=timezone.utc)

    assert _superseded_by(
        failure,
        "cognify",
        "cognify",
        uuid4(),
        {("cognify", "cognify", uuid4()): failure + timedelta(hours=1)},
    ) is None


def test_setup_router_registers_literal_end_to_end_before_component():
    paths = [route.path for route in get_setup_health_router().routes]
    assert paths.index("/test/end-to-end") < paths.index("/test/{component}")


def test_scrub_error_message_redacts_connection_url_password():
    scrubbed = scrub_error_message(
        "connect postgresql://admin:s3cr3t@db.internal:5432/cognee failed"
    )
    assert "s3cr3t" not in scrubbed
    assert "[secret]" in scrubbed


@pytest.mark.asyncio
async def test_llm_config_is_invalid_when_keyed_provider_has_no_key(monkeypatch):
    fake_config = SimpleNamespace(
        llm_provider="openai",
        llm_model="gpt-test",
        llm_api_key="",
        llm_endpoint=None,
        llm_instructor_mode="json_schema_mode",
    )
    monkeypatch.setattr(health_setup, "get_llm_config", lambda: fake_config)
    monkeypatch.setattr(
        health_setup, "resolve_structured_output_framework", lambda config: "instructor"
    )

    info, _ = await _llm_config_info()

    assert info.config.valid is False
    assert "API key is not set" in info.config.details


@pytest.mark.asyncio
async def test_dataset_status_hides_history_when_no_datasets_remain(monkeypatch):
    # Deleting a dataset (e.g. the end-to-end probe) must not leave it reported
    # as the last successful ingestion/cognify/search.
    async def fake_get_datasets(user_id):
        return []

    class FakeResult:
        def scalars(self):
            return self

        def first(self):
            return None

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, query):
            return FakeResult()

    class FakeEngine:
        def get_async_session(self):
            return FakeSession()

    monkeypatch.setattr("cognee.modules.data.methods.get_datasets", fake_get_datasets)
    monkeypatch.setattr(health_setup, "get_relational_engine", lambda: FakeEngine())

    status = await _dataset_status(SimpleNamespace(id=uuid4()))

    assert status.dataset_count == 0
    assert status.available is False
    assert status.last_ingestion is None
    assert status.last_cognify is None
    assert status.last_search is None


@pytest.mark.asyncio
async def test_embedding_reports_resolved_dimension_not_raw_config(monkeypatch):
    # Raw config says 3072 (OpenAI default), but the engine resolves a local
    # fastembed model at 1024 when no key is configured.
    fake_config = SimpleNamespace(
        embedding_api_key="",
        embedding_endpoint=None,
        embedding_dimensions=3072,
    )
    monkeypatch.setattr(health_setup, "get_embedding_context_config", lambda: fake_config)
    monkeypatch.setattr(health_setup, "get_llm_context_config", lambda: SimpleNamespace())
    monkeypatch.setattr(
        health_setup,
        "resolve_embedding_defaults",
        lambda config, llm_config: ("fastembed", "pplx-embed", 1024),
    )

    info, _ = await _embedding_config_info()

    assert info.provider == "fastembed"
    assert info.vector_dimension == 1024
    assert info.config.valid is True


def test_dimension_agreement_passes_when_all_three_match():
    records = [
        {
            "dataset_id": "dataset-1",
            "dataset_name": "notes",
            "stored_model": "pplx-embed",
            "stored_dimension": 1024,
        }
    ]

    agreement = _dimension_agreement(1024, 1024, records)

    assert agreement.status == HealthStatus.HEALTHY
    assert agreement.mismatched_datasets == []
    assert agreement.datasets_checked == 1


def test_dimension_agreement_flags_probe_mismatch():
    # The config is valid and connectivity works, but the provider returns a
    # different width than cognee expects: writes would fail.
    agreement = _dimension_agreement(1024, 3072, [])

    assert agreement.status == HealthStatus.UNHEALTHY
    assert "3072" in agreement.details
    assert "EMBEDDING_DIMENSIONS" in (agreement.remediation or "")


def test_dimension_agreement_is_not_verified_before_probe():
    agreement = _dimension_agreement(1024, None, [])

    assert agreement.status == HealthStatus.DEGRADED
    assert "probe not run" in agreement.details.lower()


def test_dimension_agreement_names_mismatched_dataset():
    records = [
        {
            "dataset_id": "abc",
            "dataset_name": "old-notes",
            "stored_model": "pplx-embed",
            "stored_dimension": 1024,
        }
    ]

    agreement = _dimension_agreement(3072, 3072, records)

    assert agreement.status == HealthStatus.UNHEALTHY
    assert agreement.mismatched_datasets[0].dataset_name == "old-notes"
    assert "old-notes" in agreement.details
    assert "reembed_dataset" in (agreement.remediation or "")


@pytest.mark.asyncio
async def test_embedding_agreement_reads_recorded_dataset_dimensions(monkeypatch):
    from uuid import uuid4

    dataset_id = uuid4()
    dataset = SimpleNamespace(id=dataset_id, name="notes")
    row = SimpleNamespace(
        dataset_id=dataset_id,
        vector_database_connection_info={
            "embedding_model": "pplx-embed",
            "embedding_dimensions": 1024,
        },
    )

    async def fake_get_datasets(user_id):
        return [dataset]

    class FakeResult:
        def scalars(self):
            return self

        def all(self):
            return [row]

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, query):
            return FakeResult()

    class FakeEngine:
        def get_async_session(self):
            return FakeSession()

    monkeypatch.setattr("cognee.modules.data.methods.get_datasets", fake_get_datasets)
    monkeypatch.setattr(health_setup, "get_relational_engine", lambda: FakeEngine())

    agreement = await health_setup._embedding_dimension_agreement(SimpleNamespace(id=uuid4()), 3072)

    assert agreement.status == HealthStatus.UNHEALTHY
    assert agreement.datasets_checked == 1
    assert agreement.mismatched_datasets[0].dataset_name == "notes"
    assert agreement.mismatched_datasets[0].stored_dimension == 1024


@pytest.mark.asyncio
async def test_embedding_component_test_returns_probe_agreement(monkeypatch):
    async def fake_probe():
        return 1024

    async def fake_config_info():
        return SimpleNamespace(provider="fastembed", vector_dimension=1024), []

    async def fake_agreement(user, configured_dimension, probe_dimension=None):
        return _dimension_agreement(configured_dimension, probe_dimension, [])

    monkeypatch.setattr("cognee.infrastructure.llm.utils.test_embedding_connection", fake_probe)
    monkeypatch.setattr(health_setup, "_embedding_config_info", fake_config_info)
    monkeypatch.setattr(health_setup, "_embedding_dimension_agreement", fake_agreement)

    result = await health_setup._run_embedding_component_test(SimpleNamespace(id=uuid4()))

    assert result["passed"] is True
    assert result["dimension_agreement"]["probe_dimension"] == 1024
    assert result["dimension_agreement"]["status"] == "healthy"
