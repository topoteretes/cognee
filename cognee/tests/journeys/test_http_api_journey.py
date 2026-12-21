"""Journey 7: the HTTP API as a client sees it.

Register, log in, add text, cognify (blocking and background with polling),
search every common type, remember/recall, inspect datasets and data, confirm
another user cannot see the dataset, delete it. Along the way the route table is
compared to a checked-in snapshot so wire-shape changes are deliberate, and
error paths return proper 4xx codes instead of 500s.

Runs synchronously through FastAPI's TestClient: the app owns its own event
loop, so setup and teardown run in throwaway loops around it.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import pytest

SNAPSHOT_PATH = Path(__file__).parent / "api_routes_snapshot.json"

DATASET = "journey_http"
DATASET_BG = "journey_http_background"
DATASET_IMPORT = "journey_http_import"
DOC_1 = (
    "Title: Harrowgate Lifeboat\n\nThe Harrowgate lifeboat is coxswained by Nkechi Aldermann "
    "and was launched 41 times last year."
)
DOC_2 = (
    "Title: Pellworth Cheese\n\nPellworth Cheese is a washed-rind cheese made by Ottoline Vasquez "
    "in the dairy at Ridge Farm."
)
DOC_3 = (
    "Title: Greywater Kayak Club\n\nThe Greywater Kayak Club is run by Soren Achterberg and paddles "
    "the estuary at dawn."
)
DOC_BG = (
    "Title: Bellmere Windmill\n\nThe Bellmere Windmill was rebuilt by carpenter Iolanthe Grieg "
    "and still grinds barley."
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _run(coro):
    return asyncio.run(coro)


async def _reset(root: Path) -> None:
    import cognee
    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine

    cognee.config.data_root_directory(str(root / "data"))
    cognee.config.system_root_directory(str(root / "system"))
    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    # Recreate the schema: the app's lifespan runs migrations once per process and
    # expects the relational DB to exist on every later startup.
    from cognee.modules.engine.operations.setup import setup as engine_setup

    await engine_setup()
    # Engines created in this loop must not leak into the app's loop.
    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()


@pytest.fixture
def api(tmp_path):
    root = Path(tmp_path)
    _run(_reset(root))
    from fastapi.testclient import TestClient

    from cognee.api.client import app

    with TestClient(app) as client:
        yield client
    _run(_reset(root))


@pytest.fixture
def packed_bundle(tmp_path) -> Path:
    """A COGX 1.0 bundle of ``DOC_BG`` from another store, packed as ``cognee.push()`` sends it."""
    return _run(_pack_bundle(tmp_path))


async def _pack_bundle(root: Path) -> Path:
    import cognee
    from cognee.modules.migration.archive import pack_archive

    await _reset(root / "exporter")
    await cognee.remember([DOC_BG], dataset_name=DATASET_BG)
    exported = await cognee.export(DATASET_BG, format="cogx", destination=root / "bundle")
    return pack_archive(exported.destination, root / "bundle.tar.gz")


class Session:
    """Thin helper: one authenticated user against the TestClient."""

    def __init__(self, client, email: str, password: str = "Journey-Passw0rd!"):
        self.client = client
        self.email = email
        self.password = password
        self.token = None

    def register_and_login(self) -> Session:
        response = self.client.post(
            "/api/v1/auth/register", json={"email": self.email, "password": self.password}
        )
        assert response.status_code in (200, 201) or (
            response.status_code == 400 and "ALREADY_EXISTS" in response.text
        ), f"register failed: {response.status_code} {response.text}"
        response = self.client.post(
            "/api/v1/auth/login", data={"username": self.email, "password": self.password}
        )
        assert response.status_code == 200, f"login failed: {response.status_code} {response.text}"
        self.token = response.json()["access_token"]
        assert self.token
        return self

    @property
    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    def get(self, url, **kwargs):
        return self.client.get(url, headers=self.headers, **kwargs)

    def post(self, url, **kwargs):
        return self.client.post(url, headers=self.headers, **kwargs)

    def delete(self, url, **kwargs):
        return self.client.delete(url, headers=self.headers, **kwargs)

    # -- domain helpers -------------------------------------------------------

    def dataset(self, name: str) -> dict | None:
        response = self.get("/api/v1/datasets")
        assert response.status_code == 200, response.text
        return next((d for d in response.json() if d["name"] == name), None)

    def status(self, dataset_id: str, pipeline: str = "cognify_pipeline") -> str | None:
        response = self.get(
            "/api/v1/datasets/status", params={"dataset": dataset_id, "pipeline": pipeline}
        )
        assert response.status_code == 200, response.text
        value = response.json().get(dataset_id)
        if isinstance(value, dict):
            value = value.get(pipeline)
        return value

    def wait_for(self, dataset_id: str, pipeline: str = "cognify_pipeline") -> str | None:
        """Poll a background pipeline until it completes or errors; return its last status."""
        deadline = time.monotonic() + 180
        final = None
        while time.monotonic() < deadline:
            final = self.status(dataset_id, pipeline)
            if final in ("DATASET_PROCESSING_COMPLETED", "DATASET_PROCESSING_ERRORED"):
                break
            time.sleep(1)
        return final

    def search(self, query: str, search_type: str, dataset: str) -> str:
        response = self.post(
            "/api/v1/search",
            json={"searchType": search_type, "query": query, "datasets": [dataset], "topK": 5},
        )
        assert response.status_code == 200, (
            f"search {search_type}: {response.status_code} {response.text}"
        )
        body = response.json()
        assert isinstance(body, list) and body, f"search {search_type} returned {body!r}"
        return json.dumps(body, default=str).lower()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


@pytest.mark.journey
def test_http_api_user_journey(api):
    unique = uuid.uuid4().hex[:8]

    # --- liveness ---------------------------------------------------------------
    assert api.get("/").status_code == 200
    health = api.get("/health")
    assert health.status_code == 200, health.text

    # --- unauthenticated access is refused, not crashed -----------------------------
    anonymous = api.get("/api/v1/datasets")
    assert anonymous.status_code in (401, 403), (
        f"expected auth failure, got {anonymous.status_code}"
    )

    alice = Session(api, f"alice-{unique}@cognee-journeys.org").register_and_login()

    # --- add two texts -------------------------------------------------------------
    added = alice.post("/api/v1/add", data={"raw_data": [DOC_1, DOC_2], "datasetName": DATASET})
    assert added.status_code in (200, 201), f"add: {added.status_code} {added.text}"

    dataset = alice.dataset(DATASET)
    assert dataset is not None, "dataset not listed after add"
    dataset_id = dataset["id"]
    for key in ("id", "name", "createdAt", "ownerId"):  # OutDTO is camelCase on the wire
        assert key in dataset, f"dataset DTO lost field {key}: {dataset}"

    rows = alice.get(f"/api/v1/datasets/{dataset_id}/data")
    assert rows.status_code == 200, rows.text
    assert len(rows.json()) == 2, f"expected 2 data rows, got {rows.json()}"

    # --- blocking cognify, then the status endpoint agrees ----------------------------
    cognified = alice.post(
        "/api/v1/cognify", json={"datasets": [DATASET], "runInBackground": False}
    )
    assert cognified.status_code in (200, 201), f"cognify: {cognified.status_code} {cognified.text}"
    assert alice.status(dataset_id) == "DATASET_PROCESSING_COMPLETED", alice.status(dataset_id)

    # --- search every common type returns the fact ------------------------------------
    for search_type in ("CHUNKS", "RAG_COMPLETION", "GRAPH_COMPLETION"):
        text = alice.search("Who coxswains the Harrowgate lifeboat?", search_type, DATASET)
        assert "aldermann" in text, f"{search_type} did not surface the fact: {text[:300]}"

    # --- remember / recall over HTTP ---------------------------------------------------
    remembered = alice.post("/api/v1/remember", data={"raw_data": [DOC_3], "datasetName": DATASET})
    assert remembered.status_code in (200, 201), (
        f"remember: {remembered.status_code} {remembered.text}"
    )

    recalled = alice.post(
        "/api/v1/recall",
        json={"query": "Who runs the Greywater Kayak Club?", "datasets": [DATASET]},
    )
    assert recalled.status_code == 200, f"recall: {recalled.status_code} {recalled.text}"
    assert isinstance(recalled.json(), list) and recalled.json(), recalled.text
    assert "achterberg" in json.dumps(recalled.json(), default=str).lower(), recalled.text[:300]

    rows = alice.get(f"/api/v1/datasets/{dataset_id}/data").json()
    assert len(rows) == 3, f"remember did not add a data row: {len(rows)}"

    history = alice.get("/api/v1/search")
    assert history.status_code == 200, history.text
    assert isinstance(history.json(), list) and len(history.json()) >= 3, (
        "search history does not record the searches just made"
    )

    # --- background cognify with status polling ----------------------------------------
    added_bg = alice.post("/api/v1/add", data={"raw_data": [DOC_BG], "datasetName": DATASET_BG})
    assert added_bg.status_code in (200, 201), added_bg.text
    bg_id = alice.dataset(DATASET_BG)["id"]
    started = alice.post(
        "/api/v1/cognify", json={"datasets": [DATASET_BG], "runInBackground": True}
    )
    assert started.status_code in (200, 201, 202), (
        f"background cognify: {started.status_code} {started.text}"
    )

    final = alice.wait_for(bg_id)
    assert final == "DATASET_PROCESSING_COMPLETED", f"background cognify ended as {final}"
    text = alice.search("Who rebuilt the Bellmere Windmill?", "CHUNKS", DATASET_BG)
    assert "grieg" in text, text[:300]

    # --- another user sees none of it -----------------------------------------------------
    bob = Session(api, f"bob-{unique}@cognee-journeys.org").register_and_login()
    assert bob.dataset(DATASET) is None, "another user can list a dataset they do not own"
    leak = bob.post(
        "/api/v1/search",
        json={
            "searchType": "CHUNKS",
            "query": "Who coxswains the Harrowgate lifeboat?",
            "datasetIds": [dataset_id],
        },
    )
    assert leak.status_code in (200, 403, 404), leak.text
    if leak.status_code == 200:
        assert "aldermann" not in json.dumps(leak.json(), default=str).lower(), (
            "another user retrieved content from a dataset they have no permission on"
        )

    # --- validation errors are 4xx, never 500 -------------------------------------------------
    bad_type = alice.post("/api/v1/search", json={"searchType": "NOT_A_TYPE", "query": "x"})
    assert bad_type.status_code in (400, 422), f"invalid searchType -> {bad_type.status_code}"
    no_dataset = alice.post("/api/v1/add", data={"raw_data": ["x"]})
    assert 400 <= no_dataset.status_code < 500, f"add without dataset -> {no_dataset.status_code}"
    missing = alice.get(f"/api/v1/datasets/{uuid.uuid4()}/data")
    assert missing.status_code in (403, 404), f"unknown dataset -> {missing.status_code}"

    # --- delete, and it is gone -------------------------------------------------------------------
    deleted = alice.delete(f"/api/v1/datasets/{dataset_id}")
    assert deleted.status_code in (200, 204), f"delete: {deleted.status_code} {deleted.text}"
    assert alice.dataset(DATASET) is None, "dataset still listed after delete"
    assert alice.get(f"/api/v1/datasets/{dataset_id}/data").status_code in (403, 404)


def _served_routes(api) -> list[str]:
    """``METHOD /path`` for every operation in the served OpenAPI document.

    Read from the schema rather than ``app.routes``: newer FastAPI keeps included
    routers as lazy objects, and the schema is what clients generate against.
    """
    response = api.get("/openapi.json")
    assert response.status_code == 200, response.text
    schema = response.json()
    return sorted(
        f"{method.upper()} {path}"
        for path, operations in schema.get("paths", {}).items()
        for method in operations
        if method.lower() in ("get", "post", "put", "patch", "delete")
    )


@pytest.mark.journey
def test_route_table_matches_snapshot(api):
    """The set of public routes is part of the product contract.

    Any addition or removal fails until the checked-in snapshot is regenerated
    with ``COGNEE_UPDATE_API_SNAPSHOT=1``, so wire-shape changes are deliberate
    and reviewable in the diff. A normal run never writes into the source tree.
    """
    routes = _served_routes(api)
    assert len(routes) > 50, f"suspiciously small route table: {routes}"

    if os.getenv("COGNEE_UPDATE_API_SNAPSHOT") == "1":
        SNAPSHOT_PATH.write_text(json.dumps(routes, indent=2) + "\n")

    assert SNAPSHOT_PATH.exists(), (
        f"{SNAPSHOT_PATH.name} is missing; generate it with COGNEE_UPDATE_API_SNAPSHOT=1 and commit"
    )
    expected = json.loads(SNAPSHOT_PATH.read_text())
    added = sorted(set(routes) - set(expected))
    removed = sorted(set(expected) - set(routes))
    assert not added and not removed, (
        "public route table changed.\n"
        + ("  added:\n    " + "\n    ".join(added) + "\n" if added else "")
        + ("  removed:\n    " + "\n    ".join(removed) + "\n" if removed else "")
        + "If intentional, run with COGNEE_UPDATE_API_SNAPSHOT=1 and commit the snapshot."
    )


@pytest.mark.journey
def test_openapi_schema_lists_the_memory_and_low_level_routes(api):
    """Independent of the snapshot: the routes the SDK and CLI are built on exist."""
    routes = set(_served_routes(api))
    for required in (
        "POST /api/v1/add",
        "POST /api/v1/cognify",
        "POST /api/v1/search",
        "GET /api/v1/datasets",
        "POST /api/v1/remember",
        "POST /api/v1/recall",
        "POST /api/v1/improve",
        "POST /api/v1/forget",
    ):
        assert required in routes, f"{required} missing from OpenAPI schema"


@pytest.mark.journey
def test_http_session_entries_pin_a_node_set(api):
    """The wire contract the integrations plugins rely on (SDK-336).

    A typed entry with ``node_set`` pins the session; repeating or omitting it is
    fine; a different set is a 409 that names the error, so a client can tell a
    pinned-session conflict from the endpoint's other failures.
    """
    unique = uuid.uuid4().hex[:8]
    carol = Session(api, f"carol-{unique}@cognee-journeys.org").register_and_login()
    session_id = f"http-project-session-{unique}"

    def entry(body: dict) -> dict:
        return {"entry": body, "dataset_name": DATASET, "session_id": session_id}

    pinned = carol.post(
        "/api/v1/remember/entry",
        json=entry({"type": "qa", "question": "q", "answer": "a", "node_set": ["project-http"]}),
    )
    assert pinned.status_code == 200, f"pin: {pinned.status_code} {pinned.text}"
    assert pinned.json()["status"] == "session_stored", pinned.text

    repeated = carol.post(
        "/api/v1/remember/entry",
        json=entry({"type": "trace", "origin_function": "f", "node_set": ["project-http"]}),
    )
    assert repeated.status_code == 200, f"repeat: {repeated.status_code} {repeated.text}"

    omitted = carol.post(
        "/api/v1/remember/entry", json=entry({"type": "qa", "question": "q2", "answer": "a2"})
    )
    assert omitted.status_code == 200, f"omit: {omitted.status_code} {omitted.text}"

    conflict = carol.post(
        "/api/v1/remember/entry",
        json=entry({"type": "qa", "question": "q3", "answer": "a3", "node_set": ["project-other"]}),
    )
    assert conflict.status_code == 409, f"conflict: {conflict.status_code} {conflict.text}"
    assert "SessionNodeSetConflictError" in conflict.text, conflict.text
    assert "project-http" in conflict.text and "project-other" in conflict.text, conflict.text

    # The schema the plugins probe before tagging capture.
    schemas = api.get("/openapi.json").json()["components"]["schemas"]
    assert "node_set" in schemas["QAEntry"]["properties"]
    assert "node_set" in schemas["TraceEntry"]["properties"]


@pytest.mark.journey
def test_a_bundle_imported_in_the_background_lands_its_graph(packed_bundle, api):
    alice = Session(api, f"alice-{uuid.uuid4().hex[:8]}@cognee-journeys.org").register_and_login()
    with packed_bundle.open("rb") as archive:
        started = alice.post(
            "/api/v1/remember",
            files={"data": ("bundle.tar.gz", archive, "application/gzip")},
            data={
                "content_type": "cogx-archive",
                "datasetName": DATASET_IMPORT,
                "run_in_background": "true",
            },
        )
    assert started.status_code in (200, 201, 202), started.text

    imported_id = alice.dataset(DATASET_IMPORT)["id"]
    final = alice.wait_for(imported_id, "migration_import_pipeline")
    assert final == "DATASET_PROCESSING_COMPLETED", f"background import ended as {final}"
    assert "grieg" in alice.search("Who rebuilt the Bellmere Windmill?", "CHUNKS", DATASET_IMPORT)
