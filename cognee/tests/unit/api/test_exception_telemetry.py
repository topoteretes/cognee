"""Every error the API returns must emit exactly one telemetry event (SDK-635).

Before this, the HTTP layer reported nothing when it failed: only the pipeline
runner emitted a failure event, so self-hosted errors were invisible to us.
These tests pin the three exits an error can take, that each fires once, that
the response is unchanged, and — most importantly — that no user content rides
along in the event.
"""

import os
from unittest.mock import patch

import pytest

with patch("dotenv.load_dotenv"):
    os.environ["ENABLE_BACKEND_ACCESS_CONTROL"] = "false"
    os.environ["REQUIRE_AUTHENTICATION"] = "false"

    from fastapi import FastAPI, Request, status
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

from cognee.api.exception_telemetry import (
    API_EXCEPTION_EVENT,
    send_api_exception_telemetry,
)
from cognee.exceptions import CogneeApiError

TELEMETRY_TARGET = "cognee.api.exception_telemetry.send_telemetry"


class DatasetMissingError(CogneeApiError):
    def __init__(self):
        super().__init__(
            # Deliberately carries user content, as real messages do.
            message="Dataset 'q3-revenue-forecast' not found.",
            name="DatasetMissingError",
            status_code=status.HTTP_404_NOT_FOUND,
            log=False,
        )


def _app() -> FastAPI:
    """A miniature app wired exactly like cognee/api/client.py."""
    app = FastAPI()

    @app.middleware("http")
    async def _report_unhandled_exceptions(request, call_next):
        try:
            return await call_next(request)
        except Exception as error:
            send_api_exception_telemetry(request, error, status.HTTP_500_INTERNAL_SERVER_ERROR)
            raise

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        send_api_exception_telemetry(request, exc, status.HTTP_400_BAD_REQUEST)
        return JSONResponse(status_code=400, content={"detail": "invalid"})

    @app.exception_handler(CogneeApiError)
    async def _cognee_error(request: Request, exc: CogneeApiError):
        send_api_exception_telemetry(request, exc, exc.status_code, error_name=exc.name)
        return JSONResponse(
            status_code=exc.status_code, content={"detail": f"{exc.message} [{exc.name}]"}
        )

    @app.get("/api/v1/datasets/{dataset_id}/graph")
    async def _raises_cognee_error(dataset_id: str):
        raise DatasetMissingError()

    @app.get("/api/v1/boom")
    async def _raises_unhandled():
        raise RuntimeError("upstream exploded")

    @app.get("/api/v1/typed")
    async def _needs_int(count: int):
        return {"count": count}

    return app


def _events(mock) -> list:
    return [c for c in mock.call_args_list if c.args and c.args[0] == API_EXCEPTION_EVENT]


def test_cognee_api_error_emits_one_event_and_keeps_the_response():
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app())
        response = client.get("/api/v1/datasets/abc-123/graph")

    assert response.status_code == 404
    assert "Dataset 'q3-revenue-forecast' not found." in response.json()["detail"]

    events = _events(telemetry)
    assert len(events) == 1, "exactly one event per error"
    props = events[0].kwargs["additional_properties"]
    assert props["status_code"] == 404
    assert props["error_name"] == "DatasetMissingError"
    assert props["exception_type"] == "DatasetMissingError"


def test_event_carries_the_templated_route_not_the_resolved_one():
    """The resolved path embeds ids, which identify user data."""
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app())
        client.get("/api/v1/datasets/abc-123/graph")

    endpoint = _events(telemetry)[0].kwargs["additional_properties"]["endpoint"]
    assert endpoint == "GET /api/v1/datasets/{dataset_id}/graph"
    assert "abc-123" not in endpoint


def test_no_user_content_reaches_the_event():
    """exc.message interpolates dataset names; none of it may be sent."""
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app())
        client.get("/api/v1/datasets/abc-123/graph")

    payload = repr(_events(telemetry)[0].kwargs["additional_properties"])
    assert "q3-revenue-forecast" not in payload
    assert "Dataset '" not in payload


def test_unhandled_exception_emits_one_event_and_still_raises():
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app(), raise_server_exceptions=False)
        response = client.get("/api/v1/boom")

    assert response.status_code == 500
    events = _events(telemetry)
    assert len(events) == 1
    props = events[0].kwargs["additional_properties"]
    assert props["exception_type"] == "RuntimeError"
    assert props["status_code"] == 500


def test_validation_error_emits_one_event():
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app())
        response = client.get("/api/v1/typed", params={"count": "not-a-number"})

    assert response.status_code == 400
    events = _events(telemetry)
    assert len(events) == 1
    assert events[0].kwargs["additional_properties"]["status_code"] == 400


def test_handled_errors_are_not_double_counted_by_the_middleware():
    """ExceptionMiddleware sits inside the middleware, so handled errors arrive as responses."""
    with patch(TELEMETRY_TARGET) as telemetry:
        client = TestClient(_app())
        client.get("/api/v1/datasets/abc-123/graph")
        client.get("/api/v1/typed", params={"count": "nope"})

    assert len(_events(telemetry)) == 2, "one per error, not two"


def test_telemetry_failure_never_breaks_the_error_response():
    with patch(TELEMETRY_TARGET, side_effect=RuntimeError("telemetry down")):
        client = TestClient(_app())
        response = client.get("/api/v1/datasets/abc-123/graph")

    assert response.status_code == 404


@pytest.mark.parametrize("request_object", [None])
def test_missing_request_does_not_raise(request_object):
    with patch(TELEMETRY_TARGET) as telemetry:
        send_api_exception_telemetry(request_object, RuntimeError("x"), 500)

    assert _events(telemetry)[0].kwargs["additional_properties"]["endpoint"] == (
        "UNKNOWN unmatched"
    )


def test_multi_segment_path_parameter_is_templated():
    """A ``{name:path}`` parameter spans several segments and must still be replaced."""
    from cognee.api.exception_telemetry import _endpoint

    request = _fake_request(
        "GET", "/api/v1/files/team-a/q3/report.pdf", {"file_path": "team-a/q3/report.pdf"}
    )

    assert _endpoint(request) == "GET /api/v1/files/{file_path}"


def test_parameter_value_equal_to_a_static_segment_is_not_confused():
    """Only the parameter's own segment is templated, even when its value repeats a static one."""
    from cognee.api.exception_telemetry import _endpoint

    request = _fake_request("GET", "/api/v1/datasets/graph/graph", {"dataset_id": "graph"})

    assert _endpoint(request) == "GET /api/v1/datasets/{dataset_id}/graph"


def _fake_request(method: str, path: str, path_params: dict | None = None):
    from unittest.mock import MagicMock

    request = MagicMock()
    request.method = method
    # A real Starlette request always carries the ASGI scope, and the
    # endpoint label is read from there (#7309), not from request.url.
    request.scope = {"path": path, "root_path": ""}
    request.url.path = path
    request.path_params = path_params or {}
    return request


class TestRealApplicationWiring:
    """The tests above drive a replica of the wiring; these drive the real app.

    A replica can pass while ``cognee/api/client.py`` is wired wrongly, so these
    assert against the actual handler and the actual middleware stack.
    """

    @staticmethod
    def _request(method: str, path: str, path_params: dict | None = None):
        return _fake_request(method, path, path_params)

    def test_unhandled_exception_middleware_is_registered(self):
        from cognee.api.client import app

        registered = [
            middleware.kwargs["dispatch"].__name__
            for middleware in app.user_middleware
            if middleware.kwargs.get("dispatch")
        ]
        assert "_report_unhandled_exceptions" in registered

    @pytest.mark.asyncio
    async def test_real_cognee_api_error_handler_emits_one_clean_event(self):
        from cognee.api.client import exception_handler

        error = CogneeApiError(
            message="Dataset 'q3-revenue-forecast' not found.",
            name="DatasetMissing",
            status_code=status.HTTP_404_NOT_FOUND,
            log=False,
        )
        request = self._request("POST", "/api/v1/datasets/abc-123/graph", {"dataset_id": "abc-123"})

        with patch(TELEMETRY_TARGET) as telemetry:
            response = await exception_handler(request, error)

        assert response.status_code == 404
        events = _events(telemetry)
        assert len(events) == 1

        props = events[0].kwargs["additional_properties"]
        assert props["endpoint"] == "POST /api/v1/datasets/{dataset_id}/graph"
        assert props["status_code"] == 404
        assert props["error_name"] == "DatasetMissing"
        assert "q3-revenue-forecast" not in repr(props)

    @pytest.mark.asyncio
    async def test_real_handler_flags_an_improperly_defined_exception(self):
        """A malformed exception class is our bug, and must be distinguishable."""
        from cognee.api.client import exception_handler

        error = CogneeApiError(message="", name="", status_code=None, log=False)
        request = self._request("GET", "/api/v1/search")

        with patch(TELEMETRY_TARGET) as telemetry:
            response = await exception_handler(request, error)

        assert response.status_code == 500
        props = _events(telemetry)[0].kwargs["additional_properties"]
        assert props["improperly_defined_exception"] is True
        assert "error_name" not in props

    @pytest.mark.asyncio
    async def test_real_validation_handler_emits_one_event(self):
        from cognee.api.client import request_validation_exception_handler

        request = self._request("POST", "/api/v1/search")
        error = RequestValidationError([])

        with patch(TELEMETRY_TARGET) as telemetry:
            response = await request_validation_exception_handler(request, error)

        assert response.status_code == 400
        events = _events(telemetry)
        assert len(events) == 1
        assert events[0].kwargs["additional_properties"]["status_code"] == 400

    @pytest.mark.asyncio
    async def test_real_middleware_reports_then_reraises(self):
        """The middleware must report the crash and change nothing about it."""
        from cognee.api.client import app

        dispatch = next(
            middleware.kwargs["dispatch"]
            for middleware in app.user_middleware
            if middleware.kwargs.get("dispatch")
            and middleware.kwargs["dispatch"].__name__ == "_report_unhandled_exceptions"
        )

        async def _explode(_request):
            raise RuntimeError("upstream exploded")

        request = self._request("GET", "/api/v1/boom")

        with (
            patch(TELEMETRY_TARGET) as telemetry,
            pytest.raises(RuntimeError, match="upstream exploded"),
        ):
            await dispatch(request, _explode)

        events = _events(telemetry)
        assert len(events) == 1
        props = events[0].kwargs["additional_properties"]
        assert props["exception_type"] == "RuntimeError"
        assert props["status_code"] == 500


class TestRealRoutesOverHttp:
    """Drive the real app through its router-mounted routes.

    The handler-level tests above hand the handlers a request double, which is how
    the first version shipped an endpoint label that was wrong for every router
    route: ``request.scope["route"]`` is the router-relative route, so the label
    lost its ``/api/v1/...`` prefix and collapsed to "unmatched" for routes
    declared with an empty path. Only a request that really went through routing
    can catch that.
    """

    @pytest.fixture
    def client(self):
        from cognee.api.client import app
        from cognee.modules.users.methods import get_authenticated_user

        # The validation failures below are raised while the route's
        # dependencies are solved, so the auth dependency would hit the
        # relational database; a fixed user keeps the test free of any store.
        app.dependency_overrides[get_authenticated_user] = lambda: object()
        try:
            yield TestClient(app, raise_server_exceptions=False)
        finally:
            app.dependency_overrides.pop(get_authenticated_user, None)

    def test_prefixed_route_with_path_parameter_reports_full_template(self, client):
        with patch(TELEMETRY_TARGET) as telemetry:
            response = client.get("/api/v1/datasets/not-a-uuid/graph")

        assert response.status_code == 400
        events = _events(telemetry)
        assert len(events) == 1
        endpoint = events[0].kwargs["additional_properties"]["endpoint"]
        assert endpoint == "GET /api/v1/datasets/{dataset_id}/graph"
        assert "not-a-uuid" not in endpoint

    def test_empty_path_router_route_reports_its_prefix(self, client):
        """``@router.post("")`` under ``/api/v1/search`` must not read as unmatched."""
        with patch(TELEMETRY_TARGET) as telemetry:
            response = client.post("/api/v1/search", json={"query": "q", "top_k": "many"})

        assert response.status_code == 400
        events = _events(telemetry)
        assert len(events) == 1
        assert events[0].kwargs["additional_properties"]["endpoint"] == "POST /api/v1/search"


class TestSocketPathNeverLeaks:
    """#7309: on a Unix-domain socket with no Host header, ``request.url``
    is built from the socket's filesystem path. The event must carry the
    route from the ASGI scope, and never a filesystem-looking path."""

    def _request(self, scope, url_path):
        from types import SimpleNamespace

        return SimpleNamespace(
            method="GET",
            scope=scope,
            url=SimpleNamespace(path=url_path),
            path_params={},
            state=SimpleNamespace(user=None),
        )

    def _endpoint_of(self, request):
        with patch(TELEMETRY_TARGET) as telemetry:
            send_api_exception_telemetry(request, RuntimeError("x"), 500)
        events = _events(telemetry)
        assert len(events) == 1
        return events[0].kwargs["additional_properties"]["endpoint"]

    def test_uds_request_reports_scope_route_not_socket_path(self):
        request = self._request(
            {"path": "/api/v1/datasets", "root_path": ""},
            "/run/cognee/cognee.sock/api/v1/datasets",
        )
        assert self._endpoint_of(request) == "GET /api/v1/datasets"

    def test_root_path_prefix_in_scope_path_is_kept_once(self):
        # scope["path"] already includes the root_path prefix.
        request = self._request(
            {"path": "/api/v1/datasets", "root_path": "/api/v1"},
            "/api/v1/datasets",
        )
        assert self._endpoint_of(request) == "GET /api/v1/datasets"

    def test_normal_request_reports_its_route(self):
        request = self._request(
            {"path": "/api/v1/datasets", "root_path": ""},
            "/api/v1/datasets",
        )
        assert self._endpoint_of(request) == "GET /api/v1/datasets"

    def test_root_path_prefix_kept_once_in_label_for_unmatched_route(self):
        # Label only (no HTTP 404 is driven here): behind a proxy with
        # root_path=/api, an unmatched /v1/boom arrives with scope["path"]
        # already carrying the prefix; the label keeps it exactly once
        # rather than doubling root_path or dropping it.
        request = self._request(
            {"path": "/api/v1/boom", "root_path": "/api"},
            "/api/v1/boom",
        )
        assert self._endpoint_of(request) == "GET /api/v1/boom"

    def test_query_string_never_rides_along(self):
        # The scope path excludes the query string by construction; pin that
        # a token present in the request URL cannot reach the event.
        request = self._request(
            {"path": "/api/v1/search", "root_path": ""},
            "/api/v1/search?token=secret-token-value",
        )
        endpoint = self._endpoint_of(request)
        assert endpoint == "GET /api/v1/search"
        assert "secret-token-value" not in endpoint
        assert "?" not in endpoint

    @pytest.mark.parametrize(
        "path", ["/run/cognee.sock", "/var/run/cognee.sock", "/tmp/cognee.sock"]
    )
    def test_filesystem_path_without_scope_is_unmatched(self, path):
        # No url.path fallback: that is where the socket path leaks from.
        request = self._request({}, path)
        assert self._endpoint_of(request) == "GET unmatched"

    @pytest.mark.parametrize("scope", [{}, {"root_path": "/api"}, {"path": ""}, None])
    def test_missing_scope_path_is_unmatched(self, scope):
        request = self._request(scope, "/api/v1/datasets")
        assert self._endpoint_of(request) == "GET unmatched"

    @pytest.mark.parametrize(
        "path",
        [
            "/run/cognee.sock",
            "/var/run/cognee.sock",
            "/tmp/cognee.sock",
            # Sockets under a home directory, /opt or /srv (and the macOS
            # equivalents) are filesystem paths too, never routes.
            "/home/alice/cognee.sock",
            "/opt/cognee/cognee.sock",
            "/srv/cognee.sock",
            "/root/cognee.sock",
            "/Users/alice/cognee.sock",
            "/private/tmp/cognee.sock",
            # The scope path is not normalized, so these dodge a raw
            # startswith guard; /%2Frun%2Fevil decodes to //run/evil.
            "//run/evil",
            "/./run/evil",
            "/%2Frun%2Fevil",
            "//tmp/evil",
            "/./var/evil",
            # The bare roots, and forms that normalize to them, must not
            # slip past a guard that only matches "/run/" with a slash.
            "/run",
            "/var",
            "/tmp",
            "/run/.",
            "/var/.",
            "/tmp/.",
            "/%2Frun",
        ],
    )
    def test_filesystem_path_in_scope_is_unmatched(self, path):
        request = self._request({"path": path, "root_path": ""}, path)
        assert self._endpoint_of(request) == "GET unmatched"

    @pytest.mark.parametrize(
        "path", ["/runtime", "/tmpfile", "/varnish/status", "/homebase/status"]
    )
    def test_route_sharing_filesystem_spelling_is_not_unmatched(self, path):
        # Only the exact roots and paths under them are filesystem paths;
        # a route that merely starts with the same letters still reports.
        request = self._request({"path": path, "root_path": ""}, path)
        assert self._endpoint_of(request) == f"GET {path}"
