"""Full-stack end-to-end test for the docker-compose deployment.

Complements the workflow-level remember/recall smoke test in
``.github/workflows/docker_compose.yml`` with a real assertion suite:

* the golden flow against the cognee API on :8000,
* a real MCP tool call against the cognee-mcp service on :8001,
* two users with a dataset of the same name, kept apart through MCP,
* a traceback scan over every service's logs, and
* Postgres-backed persistence across a container recreate.

By default the LLM-dependent leg (cognify/search) is skipped, so this suite
never calls a real model ("mock LLM by default"). Set ``COGNEE_E2E_RUN_LLM=1``
with a real key to exercise it.

Ordering matters: the traceback scan runs *before* the persistence test,
because force-recreating Postgres legitimately drops the API's live database
connections and the resulting (recovered-from) errors may be logged with
tracebacks.
"""

from __future__ import annotations

import time
import uuid

import requests
from compose_utils import recreate_service, service_logs, wait_for_http_ok
from config import CONFIG
from golden_flow import (
    add_text,
    find_dataset,
    golden_flow,
    list_dataset_data,
    login,
    wait_for_dataset,
)
from mcp_client import call_mcp_tool, call_tool_as, create_api_key

# Services whose logs must be free of Python tracebacks.
LOG_SERVICES = ("cognee", "cognee-mcp", "postgres")


def test_golden_flow_api(api_ready):
    """health -> login -> add -> datasets -> data (+ optional cognify/search)."""
    result = golden_flow(api_ready)

    assert result.dataset_id
    assert result.data_count >= 1
    if CONFIG.run_llm:
        assert result.searched, "LLM run requested but search leg did not execute"


def test_mcp_health_and_tool_call(api_ready, mcp_ready):
    """MCP service is healthy and a real, authenticated tool call round-trips.

    The API is needed too: the call authenticates with an API key created there."""
    health = wait_for_http_ok(CONFIG.mcp_health_url, name="cognee-mcp /health")
    assert health.json().get("status") == "ok", health.text

    # `cognify_status` (no dataset_name) reports on the agent-scoped default
    # dataset's cognify_pipeline runs; on a fresh dataset that is an empty or
    # "not started"-style status rather than a fixed string, so `call_mcp_tool`
    # already asserts the call round-tripped without an MCP error — here we
    # only check it produced some text.
    call = call_mcp_tool()
    assert call.result_text.strip(), "cognify_status returned no text"


def _register(email: str, password: str) -> str:
    """Register a user through the API and return their bearer token."""
    response = requests.post(
        f"{CONFIG.api_url}/api/v1/auth/register",
        json={"email": email, "password": password},
        timeout=30,
    )
    assert response.status_code == 201, f"register -> {response.status_code}: {response.text}"
    return login(CONFIG.api_url, email, password)


def test_mcp_keeps_two_users_with_the_same_dataset_name_apart(api_ready, mcp_ready):
    """A network caller acts as themself, not as a shared account.

    Alice and Bob each hold a dataset of the same name. Bob forgets his through
    MCP with his own API key, and only his is gone. Needs no LLM: the data is
    added through the API, and forget makes no model call.
    """
    run = uuid.uuid4().hex[:8]
    dataset_name = f"two_users_{run}"
    alice = _register(f"alice-{run}@example.com", f"alice-pw-{run}")
    bob = _register(f"bob-{run}@example.com", f"bob-pw-{run}")
    add_text(CONFIG.api_url, alice, dataset_name, f"Alice's note {run}")
    add_text(CONFIG.api_url, bob, dataset_name, f"Bob's note {run}")
    alice_dataset = wait_for_dataset(CONFIG.api_url, alice, dataset_name)
    bob_dataset = wait_for_dataset(CONFIG.api_url, bob, dataset_name)
    assert alice_dataset["id"] != bob_dataset["id"]

    call_tool_as(create_api_key(bob), "forget", {"dataset_id": bob_dataset["id"]})

    assert find_dataset(CONFIG.api_url, bob, dataset_name) is None, "Bob's dataset survived"
    alice_data = list_dataset_data(CONFIG.api_url, alice, alice_dataset["id"])
    assert len(alice_data) == 1, f"Alice's data changed: {alice_data}"


def test_service_logs_are_traceback_free(requires_compose):
    """No service should have emitted an unhandled Python traceback.

    Must run before the persistence test: recreating Postgres drops the API's
    live connections, and those transient (handled) failures can be logged
    with tracebacks.
    """
    offenders = {}
    for service in LOG_SERVICES:
        logs = service_logs(service)
        if "Traceback (most recent call last)" in logs:
            tail = "\n".join(logs.splitlines()[-40:])
            offenders[service] = tail

    assert not offenders, "Tracebacks found in service logs:\n" + "\n\n".join(
        f"--- {svc} ---\n{tail}" for svc, tail in offenders.items()
    )


def test_postgres_persistence_across_recreate(requires_compose, api_ready):
    """Data added through the API survives a Postgres container recreate.

    A force-recreate discards the container's writable layer, so the dataset
    only survives if Postgres data lives on the named volume. This makes the
    volume requirement explicit: comment the volume out and this test fails.
    """
    result = golden_flow(api_ready)

    recreate_service("postgres")

    # Postgres comes back on a fresh container; wait for it (and the API) again.
    wait_for_http_ok(CONFIG.health_url, name="cognee API after postgres recreate")

    # The app re-establishes its connection pool after the DB bounced, so the
    # first requests may fail transiently — keep retrying until the deadline.
    deadline = time.monotonic() + 90
    dataset = None
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            token = login(api_ready, CONFIG.username, CONFIG.password)
            dataset = find_dataset(api_ready, token, result.dataset_name)
            if dataset is not None:
                break
        except (requests.RequestException, AssertionError) as exc:
            last_error = exc
        time.sleep(3)

    assert dataset is not None, (
        f"dataset '{result.dataset_name}' did not survive the Postgres recreate — "
        "the postgres_data volume is likely missing from docker-compose.yml "
        f"(last error: {last_error!r})"
    )
