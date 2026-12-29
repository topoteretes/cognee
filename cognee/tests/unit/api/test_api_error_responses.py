"""
Consolidated tests for API endpoint error responses and basic endpoint functionality.

Tests cover:
- Error handling (PipelineRunErrored → 422, PermissionDenied → 403, etc.)
- Basic endpoint functionality (happy path with mocked backends)
"""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cognee.api.v1.add.routers.get_add_router import get_add_router
from cognee.api.v1.cognify.routers.get_cognify_router import get_cognify_router
from cognee.api.v1.datasets.routers.get_datasets_router import get_datasets_router
from cognee.api.v1.improve.routers.get_improve_router import get_improve_router
from cognee.api.v1.llm.routers.get_llm_router import get_llm_router
from cognee.api.v1.recall.routers.get_recall_router import get_recall_router
from cognee.api.v1.remember.routers.get_remember_router import get_remember_router
from cognee.api.v1.search.routers.get_search_router import get_search_router
from cognee.api.v1.update.routers.get_update_router import get_update_router
from cognee.exceptions import CogneeApiError, CogneeValidationError
from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.modules.pipelines.models import PipelineRunCompleted, PipelineRunErrored
from cognee.modules.users.exceptions.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_authenticated_user

MOCK_USER = SimpleNamespace(id=uuid4(), email="test@example.com", is_active=True, tenant_id=uuid4())
MOCK_DATASET_ID = uuid4()
MOCK_PIPELINE_RUN_ID = uuid4()

# The tests below stub package-level API functions by plain assignment
# (e.g. ``cognify_pkg.cognify = AsyncMock(...)``). Package modules are
# process-global, so without restoration the stubs leak into every later
# test module in the same pytest session — a leaked payment-error mock on
# cognify() made unrelated remember() tests fail with a bogus 402.
_STUBBED_API_FUNCTIONS = ("add", "cognify", "search", "update", "remember")


_MISSING = object()  # a package may gain the attribute only via the stub


@pytest.fixture(autouse=True)
def _restore_stubbed_api_functions():
    saved = []
    for name in _STUBBED_API_FUNCTIONS:
        package = importlib.import_module(f"cognee.api.v1.{name}")
        saved.append((package, name, getattr(package, name, _MISSING)))
    yield
    for package, name, original in saved:
        if original is _MISSING:
            if hasattr(package, name):
                delattr(package, name)
        else:
            setattr(package, name, original)


def _make_completed(**kwargs):
    defaults = {
        "pipeline_run_id": MOCK_PIPELINE_RUN_ID,
        "dataset_id": MOCK_DATASET_ID,
        "dataset_name": "test_dataset",
        "status": "completed",
    }
    defaults.update(kwargs)
    return PipelineRunCompleted(**defaults)


def _make_errored(error="pipeline failed", **kwargs):
    defaults = {
        "pipeline_run_id": MOCK_PIPELINE_RUN_ID,
        "dataset_id": MOCK_DATASET_ID,
        "dataset_name": "test_dataset",
        "status": "errored",
        "error": error,
    }
    defaults.update(kwargs)
    return PipelineRunErrored(**defaults)


@pytest.fixture
def app():
    app = FastAPI()
    app.include_router(get_add_router(), prefix="/add")
    app.include_router(get_cognify_router(), prefix="/cognify")
    app.include_router(get_datasets_router(), prefix="/datasets")
    app.include_router(get_improve_router(), prefix="/improve")
    app.include_router(get_llm_router(), prefix="/llm")
    app.include_router(get_recall_router(), prefix="/recall")
    app.include_router(get_remember_router(), prefix="/remember")
    app.include_router(get_search_router(), prefix="/search")
    app.include_router(get_update_router(), prefix="/update")

    async def override_user():
        return MOCK_USER

    app.dependency_overrides[get_authenticated_user] = override_user

    # The real app registers this in cognee/api/client.py. Session-dataset 409s
    # rely on it: the routers re-raise them so this handler can return the
    # exception's own actionable message at its own status code.
    @app.exception_handler(CogneeApiError)
    async def cognee_error_handler(_, exc: CogneeApiError):
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": f"{exc.message} [{exc.name}]"},
        )

    return app


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture(autouse=True)
def _restore_api_package_functions():
    """Undo the bare ``pkg.fn = AsyncMock(...)`` assignments the tests below make.

    Without this, the last-installed mock leaks into every later test module
    that resolves these package attributes lazily — e.g. remember()-based tests
    failed on dev CI with whichever side_effect ran last here
    (LLMPaymentRequiredError from the 402 test).
    """
    import cognee.api.v1.add as add_pkg
    import cognee.api.v1.cognify as cognify_pkg
    import cognee.api.v1.search as search_pkg
    import cognee.api.v1.update as update_pkg

    targets = [
        (add_pkg, "add"),
        (cognify_pkg, "cognify"),
        (search_pkg, "search"),
        (update_pkg, "update"),
    ]
    missing = object()
    originals = [(pkg, name, getattr(pkg, name, missing)) for pkg, name in targets]
    yield
    for pkg, name, original in originals:
        if original is missing:
            # The attribute only exists because a test assigned it — remove it.
            if hasattr(pkg, name):
                delattr(pkg, name)
        else:
            setattr(pkg, name, original)


# ---------------------------------------------------------------------------
# Add endpoint
# ---------------------------------------------------------------------------


class TestAddEndpoint:
    def test_add_missing_dataset_returns_400(self, client):
        resp = client.post(
            "/add",
            data={},
            files={"data": ("x.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400

    def test_add_pipeline_errored_returns_500(self, client):
        import cognee.api.v1.add as add_pkg

        add_pkg.add = AsyncMock(return_value=_make_errored())

        resp = client.post(
            "/add",
            data={"datasetName": "test_dataset"},
            files={"data": ("x.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "Pipeline run errored"
        assert "detail" in body

    def test_add_success_returns_200(self, client):
        import cognee.api.v1.add as add_pkg

        completed = _make_completed()
        add_pkg.add = AsyncMock(return_value=completed)

        resp = client.post(
            "/add",
            data={"datasetName": "test_dataset"},
            files={"data": ("test.txt", b"Cognee is an AI memory platform.", "text/plain")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["dataset_name"] == "test_dataset"

    def test_add_internal_error_returns_500(self, client):
        import cognee.api.v1.add as add_pkg

        add_pkg.add = AsyncMock(side_effect=RuntimeError("unexpected"))

        resp = client.post(
            "/add",
            data={"datasetName": "test_dataset"},
            files={"data": ("x.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 500
        assert resp.json()["error"] == "Internal server error"


# ---------------------------------------------------------------------------
# Remember endpoint
# ---------------------------------------------------------------------------


class TestRememberEndpoint:
    def test_remember_passes_chunk_size(self, client, monkeypatch):
        remember_pkg = importlib.import_module("cognee.api.v1.remember")

        class RememberResultStub:
            status = "completed"

            def to_dict(self):
                return {"status": "completed", "dataset_name": "test_dataset"}

        remember = AsyncMock(return_value=RememberResultStub())
        monkeypatch.setattr(remember_pkg, "remember", remember)

        resp = client.post(
            "/remember",
            data={"datasetName": "test_dataset", "chunk_size": "42"},
            files={"data": ("test.txt", b"Cognee is an AI memory platform.", "text/plain")},
        )

        assert resp.status_code == 200
        remember.assert_awaited_once()
        assert remember.await_args.kwargs["chunk_size"] == 42


# ---------------------------------------------------------------------------
# Cognify endpoint
# ---------------------------------------------------------------------------


class TestCognifyEndpoint:
    def test_cognify_missing_datasets_returns_400(self, client):
        resp = client.post("/cognify", json={})
        assert resp.status_code == 400

    def test_cognify_pipeline_errored_returns_500(self, client):
        import cognee.api.v1.cognify as cognify_pkg

        cognify_pkg.cognify = AsyncMock(return_value={"run": _make_errored()})

        resp = client.post(
            "/cognify",
            json={"datasets": ["test_dataset"], "run_in_background": False},
        )
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "Pipeline run errored"

    def test_cognify_success_returns_200(self, client):
        import cognee.api.v1.cognify as cognify_pkg

        completed = _make_completed()
        cognify_pkg.cognify = AsyncMock(return_value={str(MOCK_DATASET_ID): completed})

        resp = client.post(
            "/cognify",
            json={"datasets": ["test_dataset"], "run_in_background": False},
        )
        assert resp.status_code == 200

    def test_cognify_passes_chunk_size(self, client, monkeypatch):
        import cognee.api.v1.cognify as cognify_pkg

        completed = _make_completed()
        cognify = AsyncMock(return_value={str(MOCK_DATASET_ID): completed})
        monkeypatch.setattr(cognify_pkg, "cognify", cognify)

        resp = client.post(
            "/cognify",
            json={"datasets": ["test_dataset"], "chunk_size": 42},
        )

        assert resp.status_code == 200
        cognify.assert_awaited_once()
        assert cognify.await_args.kwargs["chunk_size"] == 42

    def test_cognify_internal_error_returns_500(self, client):
        import cognee.api.v1.cognify as cognify_pkg

        cognify_pkg.cognify = AsyncMock(side_effect=RuntimeError("unexpected"))

        resp = client.post(
            "/cognify",
            json={"datasets": ["test_dataset"]},
        )
        assert resp.status_code == 500
        assert resp.json()["error"] == "Internal server error"

    def test_cognify_llm_payment_required_returns_402(self, client):
        import cognee.api.v1.cognify as cognify_pkg

        cognify_pkg.cognify = AsyncMock(side_effect=LLMPaymentRequiredError())

        resp = client.post(
            "/cognify",
            json={"datasets": ["test_dataset"]},
        )
        assert resp.status_code == 402
        assert resp.json()["error"] == "Token budget exhausted"


# ---------------------------------------------------------------------------
# Search endpoint
# ---------------------------------------------------------------------------


class TestSearchEndpoint:
    def test_search_permission_denied_returns_403(self, client):
        import cognee.api.v1.search as search_pkg

        search_pkg.search = AsyncMock(side_effect=PermissionDeniedError("no access to dataset"))

        resp = client.post(
            "/search",
            json={
                "search_type": "GRAPH_COMPLETION",
                "query": "What is Cognee?",
            },
        )
        # The router re-raises CogneeApiError; the global handler answers with
        # the error's own status code and message.
        assert resp.status_code == 403
        assert "no access to dataset" in resp.json()["detail"]

    def test_search_success_returns_200(self, client):
        import cognee.api.v1.search as search_pkg

        search_pkg.search = AsyncMock(
            return_value=[
                {
                    "search_result": "Cognee is an AI memory platform.",
                    "dataset_id": str(MOCK_DATASET_ID),
                    "dataset_name": "test_dataset",
                }
            ]
        )

        resp = client.post(
            "/search",
            json={
                "search_type": "GRAPH_COMPLETION",
                "query": "What is Cognee?",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 1
        assert "Cognee" in body[0]["search_result"]

    def test_search_internal_error_returns_500(self, client):
        import cognee.api.v1.search as search_pkg

        search_pkg.search = AsyncMock(side_effect=RuntimeError("unexpected"))

        resp = client.post(
            "/search",
            json={"query": "test"},
        )
        assert resp.status_code == 500
        assert resp.json()["error"] == "Internal server error"

    def test_search_llm_payment_required_returns_402(self, client):
        import cognee.api.v1.search as search_pkg

        search_pkg.search = AsyncMock(side_effect=LLMPaymentRequiredError())

        resp = client.post(
            "/search",
            json={"search_type": "GRAPH_COMPLETION", "query": "test"},
        )
        assert resp.status_code == 402
        assert "budget" in resp.json()["detail"]


class TestAddExistingDocument:
    def test_add_of_a_changed_existing_file_returns_409_with_the_update_endpoint(self, client):
        import cognee.api.v1.add as add_pkg
        from cognee.api.v1.exceptions import DocumentUpdateRequiredError

        data_id = uuid4()
        add_pkg.add = AsyncMock(
            side_effect=DocumentUpdateRequiredError(
                [{"name": "report.txt", "data_id": data_id}], MOCK_DATASET_ID
            )
        )

        resp = client.post(
            "/add",
            files={"data": ("report.txt", b"version two", "text/plain")},
            data={"datasetName": "test_dataset"},
        )

        assert resp.status_code == 409
        body = resp.json()
        assert body["error"] == "Document already exists; use the update endpoint"
        assert (
            f"PATCH /api/v1/update?data_id={data_id}&dataset_id={MOCK_DATASET_ID}" in body["detail"]
        )
        assert "report.txt" in body["detail"]


# ---------------------------------------------------------------------------
# Update endpoint
# ---------------------------------------------------------------------------


class TestUpdateEndpoint:
    def test_update_missing_file_returns_422_without_calling_update(self, client, monkeypatch):
        import cognee.api.v1.update as update_pkg

        update = AsyncMock()
        monkeypatch.setattr(update_pkg, "update", update)

        resp = client.patch(
            "/update",
            params={"data_id": str(uuid4()), "dataset_id": str(uuid4())},
        )

        assert resp.status_code == 422
        update.assert_not_awaited()

    def test_update_failed_result_returns_500_with_the_result_body(self, client):
        """A failed rebuild keeps the one result shape: the client reads the
        error from the same fields it would read counters from, and retries."""
        import cognee.api.v1.update as update_pkg
        from cognee.api.v1.update import UpdateResult

        failed = UpdateResult(
            status="failed",
            data_id=uuid4(),
            dataset_id=MOCK_DATASET_ID,
            duration_seconds=2.5,
            pipeline_run_id=MOCK_PIPELINE_RUN_ID,
            fallback={"reason": "no_baseline", "detail": "no stored processed text"},
            error={"error_class": "RuntimeError", "message": "update failed"},
        ).model_dump()
        update_pkg.update = AsyncMock(return_value=failed)

        resp = client.patch(
            "/update",
            params={"data_id": str(uuid4()), "dataset_id": str(uuid4())},
            files={"data": ("x.txt", b"hello", "text/plain")},
            data={"node_set": ""},
        )
        assert resp.status_code == 500
        assert resp.json() == UpdateResult.model_validate(failed).model_dump(mode="json")

    def test_update_full_rebuild_returns_200(self, client):
        import cognee.api.v1.update as update_pkg
        from cognee.api.v1.update import UpdateResult

        rebuilt = UpdateResult(
            status="full_rebuild",
            data_id=uuid4(),
            dataset_id=MOCK_DATASET_ID,
            duration_seconds=4.0,
            pipeline_run_id=MOCK_PIPELINE_RUN_ID,
            fallback={"reason": "disabled", "detail": "chunk_level_diff=False was requested"},
        ).model_dump()
        update_pkg.update = AsyncMock(return_value=rebuilt)

        resp = client.patch(
            "/update",
            params={"data_id": str(uuid4()), "dataset_id": str(uuid4())},
            files={"data": ("updated.txt", b"updated content", "text/plain")},
            data={"node_set": ""},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body == UpdateResult.model_validate(rebuilt).model_dump(mode="json")
        assert body["kept_chunks"] is None and body["fallback"]["reason"] == "disabled"

    @pytest.mark.parametrize("incremental_status", ["incremental", "unchanged"])
    def test_update_incremental_result_returns_200(self, client, incremental_status):
        """The old summary keys travel unchanged, the new ones beside them."""
        import cognee.api.v1.update as update_pkg
        from cognee.api.v1.update import UpdateResult

        changed = incremental_status == "incremental"
        summary = {
            "status": incremental_status,
            "regions": int(changed),
            "deleted_chunks": int(changed),
            "added_chunks": int(changed),
            "reused_chunks": 0,
            "kept_chunks": 2,
            "reindexed_chunks": 1,
        }
        result = UpdateResult(
            **summary,
            total_chunks=2 + int(changed),
            data_id=uuid4(),
            dataset_id=MOCK_DATASET_ID,
            duration_seconds=0.4,
            pipeline_run_id=MOCK_PIPELINE_RUN_ID if changed else None,
        ).model_dump()
        update_pkg.update = AsyncMock(return_value=result)

        resp = client.patch(
            "/update",
            params={"data_id": str(uuid4()), "dataset_id": str(uuid4())},
            files={"data": ("updated.txt", b"updated content", "text/plain")},
            data={"node_set": ""},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert {key: body[key] for key in summary} == summary
        assert body == UpdateResult.model_validate(result).model_dump(mode="json")
        assert update_pkg.update.await_args.kwargs["node_set"] is None

    def test_update_internal_error_returns_500(self, client):
        import cognee.api.v1.update as update_pkg

        update_pkg.update = AsyncMock(side_effect=RuntimeError("unexpected"))

        resp = client.patch(
            "/update",
            params={"data_id": str(uuid4()), "dataset_id": str(uuid4())},
            files={"data": ("x.txt", b"hello", "text/plain")},
            data={"node_set": ""},
        )
        assert resp.status_code == 500
        assert resp.json()["error"] == "Internal server error"


# ---------------------------------------------------------------------------
# Datasets endpoint – regression: server errors must return 500, not 418
# ---------------------------------------------------------------------------


class TestDatasetsEndpoint:
    def test_get_datasets_internal_error_returns_500(self, client, monkeypatch):
        router_module = importlib.import_module(
            "cognee.api.v1.datasets.routers.get_datasets_router"
        )
        monkeypatch.setattr(
            router_module,
            "get_all_user_permission_datasets",
            AsyncMock(side_effect=RuntimeError("unexpected")),
        )

        resp = client.get("/datasets")
        assert resp.status_code == 500
        assert "Error retrieving datasets" in resp.json()["detail"]

    def test_create_dataset_internal_error_returns_500(self, client, monkeypatch):
        router_module = importlib.import_module(
            "cognee.api.v1.datasets.routers.get_datasets_router"
        )
        monkeypatch.setattr(
            router_module,
            "get_datasets_by_name",
            AsyncMock(side_effect=RuntimeError("unexpected")),
        )

        resp = client.post("/datasets", json={"name": "test_dataset"})
        assert resp.status_code == 500
        assert "Error creating dataset" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Exception base class – regression: default status code must be 500, not 418
# ---------------------------------------------------------------------------


class TestCogneeApiErrorDefaults:
    def test_base_exception_defaults_to_500(self):
        from cognee.exceptions.exceptions import CogneeApiError

        exc = CogneeApiError(message="test error", log=False)
        assert exc.status_code == 500


# ---------------------------------------------------------------------------
# Session-dataset conflicts must reach HTTP callers with their message
# ---------------------------------------------------------------------------


class TestCogneeErrorPassthrough:
    """CogneeApiError subclasses carry their own status code and actionable
    message. The routers re-raise them so the global CogneeApiError handler
    answers — instead of replacing the message with generic advice that cannot
    fix the underlying problem (e.g. "run cognify" for a 409 conflict)."""

    def _conflict(self, message):
        return CogneeValidationError(message=message, name="ConflictError", status_code=409)

    def test_search_surfaces_cognee_error_message_and_status(self, client, monkeypatch):
        search_pkg = importlib.import_module("cognee.api.v1.search")
        error = self._conflict("session chat-1 is bound to another dataset")
        monkeypatch.setattr(search_pkg, "search", AsyncMock(side_effect=error))

        resp = client.post("/search", json={"query": "q"})

        assert resp.status_code == 409
        assert "session chat-1 is bound to another dataset" in resp.text

    def test_recall_surfaces_cognee_error_message_and_status(self, client, monkeypatch):
        recall_pkg = importlib.import_module("cognee.api.v1.recall")
        error = self._conflict("recall conflict detail the caller must see")
        monkeypatch.setattr(recall_pkg, "recall", AsyncMock(side_effect=error))

        resp = client.post("/recall", json={"query": "q"})

        assert resp.status_code == 409
        assert "recall conflict detail the caller must see" in resp.text

    def test_improve_surfaces_cognee_error_message_and_status(self, client, monkeypatch):
        improve_pkg = importlib.import_module("cognee.api.v1.improve")
        error = self._conflict("improve conflict detail the caller must see")
        monkeypatch.setattr(improve_pkg, "improve", AsyncMock(side_effect=error))

        resp = client.post("/improve", json={"datasetName": "docs"})

        assert resp.status_code == 409
        assert "improve conflict detail the caller must see" in resp.text

    def test_remember_surfaces_cognee_error_message_and_status(self, client, monkeypatch):
        remember_pkg = importlib.import_module("cognee.api.v1.remember")
        error = self._conflict("remember conflict detail the caller must see")
        monkeypatch.setattr(remember_pkg, "remember", AsyncMock(side_effect=error))

        resp = client.post(
            "/remember",
            data={"datasetName": "docs"},
            files={"data": ("x.txt", b"hello", "text/plain")},
        )

        assert resp.status_code == 409
        assert "remember conflict detail the caller must see" in resp.text


class TestRecallPermissionDenied:
    def test_recall_permission_denied_returns_403_with_message(self, client, monkeypatch):
        """Permission denials surface like every other CogneeApiError: the
        exception's own 403 and message via the global handler — not the old
        misleading "prerequisites not met, run cognify" body."""
        from cognee.modules.users.exceptions.exceptions import PermissionDeniedError

        recall_pkg = importlib.import_module("cognee.api.v1.recall")
        monkeypatch.setattr(
            recall_pkg, "recall", AsyncMock(side_effect=PermissionDeniedError("no access"))
        )

        resp = client.post("/recall", json={"query": "q"})

        assert resp.status_code == 403
        assert "no access" in resp.text
        assert "cognify" not in resp.text.lower()


class TestRecallResponseSchemaValidation:
    """An empty union in ``response_schema`` is a 422 from the converter, and the
    recall never runs: the schema is rejected before any retrieval or LLM call."""

    @pytest.mark.parametrize(
        "value_schema, keyword",
        [({"anyOf": []}, "anyOf"), ({"type": []}, "type")],
        ids=["empty-anyOf", "empty-type-array"],
    )
    def test_empty_union_returns_422_and_recall_never_runs(
        self, client, monkeypatch, value_schema, keyword
    ):
        recall_pkg = importlib.import_module("cognee.api.v1.recall")
        recall = AsyncMock(return_value=[])
        monkeypatch.setattr(recall_pkg, "recall", recall)

        resp = client.post(
            "/recall",
            json={
                "query": "hello",
                "response_schema": {
                    "type": "object",
                    "properties": {"value": value_schema},
                    "required": ["value"],
                },
            },
        )

        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert detail.startswith("response_schema:")
        assert keyword in detail
        assert detail.endswith("[CogneeValidationError]")
        recall.assert_not_called()


class TestCognifyExternalSchemaRef:
    """A ``graph_model`` whose ``$ref`` points outside the document is a 400, never fetched.

    The route forwards the schema and the real ``cognify()`` refuses it: the guard runs
    before the code generator (which would fetch a URL or read a path) and before any
    pipeline run is created for the dataset."""

    @pytest.mark.parametrize(
        "ref", ["http://169.254.169.254/latest/meta-data/", "/etc/passwd", "../.env"]
    )
    def test_external_ref_is_a_400_and_cognify_never_runs(self, client, ref):
        cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
        with (
            patch("cognee.shared.graph_model_utils.generate") as generate,
            patch(
                "cognee.modules.migrations.startup.run_migrations_and_block",
                new_callable=AsyncMock,
            ) as migrations,
            patch.object(cognify_module, "get_pipeline_executor") as executor,
        ):
            resp = client.post(
                "/cognify",
                json={
                    "datasets": ["ds"],
                    "graph_model": {
                        "title": "Graph",
                        "type": "object",
                        "properties": {"nodes": {"type": "array", "items": {"$ref": ref}}},
                    },
                },
            )

        assert resp.status_code == 400
        assert "ExternalSchemaReferenceError" in resp.json()["detail"]
        # The generator is what resolves $ref (fetches URLs, reads paths): never reached.
        generate.assert_not_called()
        migrations.assert_not_awaited()
        executor.assert_not_called()


class TestUnsupportedSchemaKey:
    """A ``graph_model`` key that names Python code is a 400 on every route that builds a
    model from a schema, refused before the code generator runs (SDK-1858)."""

    SCHEMA = {
        "title": "Graph",
        "type": "object",
        "properties": {"name": {"type": "string", "customTypePath": "subprocess.Popen"}},
    }

    @staticmethod
    def _assert_refused(resp):
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "InvalidGraphSchemaError" in detail
        assert "customTypePath" in detail

    def test_cognify_refuses_it_and_never_runs(self, client):
        cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
        with (
            patch("cognee.shared.graph_model_utils.generate") as generate,
            patch.object(cognify_module, "get_pipeline_executor") as executor,
        ):
            resp = client.post("/cognify", json={"datasets": ["ds"], "graph_model": self.SCHEMA})

        self._assert_refused(resp)
        generate.assert_not_called()
        executor.assert_not_called()

    def test_remember_refuses_it_before_anything_is_stored(self, client):
        import json

        # remember() resolves add from the package at call time.
        add_package = importlib.import_module("cognee.api.v1.add")
        with (
            patch("cognee.shared.graph_model_utils.generate") as generate,
            patch.object(add_package, "add", new_callable=AsyncMock) as add,
        ):
            resp = client.post(
                "/remember",
                data={"datasetName": "docs", "graph_model": json.dumps(self.SCHEMA)},
                files={"data": ("x.txt", b"hello", "text/plain")},
            )

        self._assert_refused(resp)
        generate.assert_not_called()
        add.assert_not_awaited()

    def test_infer_schema_hands_out_a_schema_without_it(self, client):
        """infer-schema has no caller schema to refuse: the key is in the LLM's answer, and
        is dropped so the schema returned is one /cognify and /remember accept."""
        from cognee.api.v1.llm.routers.get_llm_router import InferredGraphSchemaDTO
        from cognee.shared.graph_model_utils import resolve_graph_model

        llm_router_module = importlib.import_module("cognee.api.v1.llm.routers.get_llm_router")
        answer = InferredGraphSchemaDTO.model_validate({**self.SCHEMA, "$id": "urn:graph"})
        with patch.object(
            llm_router_module.LLMGateway,
            "acreate_structured_output",
            new=AsyncMock(return_value=answer),
        ):
            resp = client.post("/llm/infer-schema", data={"text": "Ada wrote the first program."})

        assert resp.status_code == 200
        schema = resp.json()["graphSchema"]
        assert schema == {
            "title": "Graph",
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": [],
            "$defs": {},
        }
        assert "name" in resolve_graph_model(schema).model_fields
