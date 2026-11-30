import asyncio
import json
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from uuid import UUID

import pytest
from pydantic import BaseModel

from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.pipeline_stage import pipeline_stage
from cognee.infrastructure.llm.structured_output_framework.litellm_native import (
    get_native_client as native_client_module,
)
from cognee.modules.observability import llm_calls
from cognee.modules.observability.llm_calls import (
    flush_llm_call_capture,
    get_llm_call_capture_config,
)

llm_gateway_module = sys.modules["cognee.infrastructure.llm.LLMGateway"]


class Person(BaseModel):
    name: str


class ProviderDown(Exception):
    pass


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    async def acreate_structured_output(self, text_input, system_prompt, response_model, **kwargs):
        if self.error is not None:
            raise self.error
        return self.result


def _with_usage(model, prompt_tokens, completion_tokens):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    model._raw_response = SimpleNamespace(usage=usage)
    return model


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """The real gateway on the litellm_native path, its client replaced by ``FakeClient``."""

    def configure(client, **capture_env):
        capture_env.setdefault("DIRECTORY", str(tmp_path))
        for key in ("ENABLED", "INCLUDE_CONTENT", "DIRECTORY", "SINK", "PROXY_URL"):
            monkeypatch.delenv(f"LLM_CALL_CAPTURE_{key}", raising=False)
        for key, value in capture_env.items():
            monkeypatch.setenv(f"LLM_CALL_CAPTURE_{key}", value)
        get_llm_call_capture_config.cache_clear()
        monkeypatch.setattr(
            llm_gateway_module, "resolve_structured_output_framework", lambda _: "litellm_native"
        )
        monkeypatch.setattr(native_client_module, "get_native_client", lambda: client)
        return tmp_path

    yield configure
    if llm_calls._writer is not None:
        llm_calls._writer.close()
    llm_calls._writer = None
    get_llm_call_capture_config.cache_clear()


@pytest.fixture
def capture_receiver(request):
    requests: list[tuple[str, str, bytes]] = []
    statuses = iter(getattr(request, "param", [503, 204, 204]))
    received = threading.Event()
    release = threading.Event()
    first_response_sent = threading.Event()

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers["Content-Type"], body))
            received.set()
            status = next(statuses)
            if status == 503:
                release.wait(5)
                first_response_sent.set()
            self.send_response(status)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield (
                f"http://127.0.0.1:{server.server_port}/capture",
                requests,
                received,
                release,
                first_response_sent,
            )
        finally:
            release.set()
            server.shutdown()
            thread.join()


@pytest.mark.asyncio
async def test_gateway_exports_only_proxy_metadata(gateway, capture_receiver, monkeypatch):
    url, requests, received, release, first_response_sent = capture_receiver
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    answer = _with_usage(Person(name="private output"), prompt_tokens=36, completion_tokens=12)
    client = FakeClient(result=answer)
    directory = gateway(
        client, ENABLED="true", SINK="proxy", PROXY_URL=url, INCLUDE_CONTENT="true", DIRECTORY=""
    )

    assert (
        await LLMGateway.acreate_structured_output("private text", "private prompt", Person)
        is answer
    )
    assert await asyncio.to_thread(received.wait, 3)
    assert (
        await LLMGateway.acreate_structured_output("private text", "private prompt", Person)
        is answer
    )
    error = ProviderDown("private error")
    client.error = error
    with pytest.raises(ProviderDown) as raised:
        await LLMGateway.acreate_structured_output("private text", "private prompt", Person)
    assert raised.value is error
    assert not first_response_sent.is_set()
    release.set()
    assert await asyncio.to_thread(flush_llm_call_capture)
    assert not list(directory.iterdir())

    assert len(requests) == 3
    assert requests[0] == requests[1]
    for path, content_type, body in requests[1:]:
        assert path == "/capture"
        assert content_type == "application/json"
        assert b"private" not in body
        assert set(json.loads(body)) == {"records"}
    records = json.loads(requests[2][2])["records"]
    assert len(records) == 2
    for record in records:
        assert set(record) == {
            "schema_version",
            "event_id",
            "started_at",
            "duration_ms",
            "status",
            "tokens_in",
            "tokens_out",
        }
        assert record["schema_version"] == 2
        assert str(UUID(record["event_id"])) == record["event_id"]
        assert record["started_at"].endswith("Z")
        datetime.fromisoformat(record["started_at"].replace("Z", "+00:00"))
        assert record["duration_ms"] >= 0
    assert records[0]["event_id"] != records[1]["event_id"]
    assert [(r["status"], r["tokens_in"], r["tokens_out"]) for r in records] == [
        ("ok", 36, 12),
        ("error", None, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_receiver", [(400,)], indirect=True)
async def test_proxy_rejection_is_reported_without_changing_the_call(
    gateway, capture_receiver, monkeypatch, caplog
):
    url, requests, *_ = capture_receiver
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    answer = _with_usage(Person(name="answer"), prompt_tokens=0, completion_tokens=0)
    gateway(
        FakeClient(result=answer), ENABLED="true", SINK="proxy", PROXY_URL=url, DIRECTORY="relative"
    )
    assert await LLMGateway.acreate_structured_output("text", "prompt", Person) is answer
    assert not await asyncio.to_thread(flush_llm_call_capture)
    assert len(requests) == 1
    assert json.loads(requests[-1][2])["records"][0]["tokens_in"] == 0
    assert "LLM call capture proxy POST returned HTTP 400" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["", "file:///capture", "http://127.0.0.1/"])
async def test_invalid_proxy_url_leaves_the_call_unchanged(gateway, monkeypatch, caplog, url):
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    answer = Person(name="answer")
    gateway(FakeClient(result=answer), ENABLED="true", SINK="proxy", PROXY_URL=url)
    assert await LLMGateway.acreate_structured_output("text", "prompt", Person) is answer
    assert llm_calls._writer is None
    assert "LLM_CALL_CAPTURE_PROXY_URL" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "value"), [("TELEMETRY_DISABLED", "1"), ("ENV", "test"), ("ENV", "dev")]
)
async def test_proxy_respects_telemetry_opt_out(gateway, monkeypatch, setting, value):
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.setenv(setting, value)
    answer = Person(name="answer")
    gateway(
        FakeClient(result=answer),
        ENABLED="true",
        SINK="proxy",
        PROXY_URL="http://127.0.0.1/capture",
    )
    assert await LLMGateway.acreate_structured_output("text", "prompt", Person) is answer
    assert llm_calls._writer is None


def _records(directory):
    assert flush_llm_call_capture()
    return [
        json.loads(line)
        for path in sorted(directory.glob("llm_calls-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


@pytest.mark.asyncio
async def test_a_call_through_the_gateway_is_recorded(gateway):
    answer = _with_usage(Person(name="Marie Curie"), prompt_tokens=31, completion_tokens=7)
    directory = gateway(FakeClient(result=answer), ENABLED="true", INCLUDE_CONTENT="true")

    with pipeline_stage("extraction"):
        result = await LLMGateway.acreate_structured_output(
            "Marie Curie discovered polonium.", "Extract the person.", Person
        )

    assert result is answer
    [record] = _records(directory)
    assert record["status"] == "ok"
    assert record["stage"] == "extraction"
    assert record["framework"] == "litellm_native"
    assert record["response_type"] == "Person"
    assert record["model"]
    assert (record["tokens_in"], record["tokens_out"]) == (31, 7)
    assert record["system_prompt"] == "Extract the person."
    assert record["text_input"] == "Marie Curie discovered polonium."
    assert json.loads(record["output"]) == {"name": "Marie Curie"}
    assert record["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_a_plain_text_call_is_recorded_with_its_text(gateway):
    directory = gateway(FakeClient(result="OK"), ENABLED="true", INCLUDE_CONTENT="true")

    await LLMGateway.acreate_structured_output("Say OK.", "Reply with one word.", str)

    [record] = _records(directory)
    assert record["response_type"] == "str"
    assert record["output"] == "OK"
    assert (record["tokens_in"], record["tokens_out"]) == (None, None)


@pytest.mark.asyncio
async def test_a_failed_call_is_recorded_and_its_error_reraised_unchanged(gateway):
    error = ProviderDown("provider is down")
    directory = gateway(FakeClient(error=error), ENABLED="true")

    with pytest.raises(ProviderDown) as raised:
        await LLMGateway.acreate_structured_output("text", "prompt", Person)

    assert raised.value is error
    [record] = _records(directory)
    assert record["status"] == "error"
    assert record["error_class"] == "ProviderDown"
    assert record["output_chars"] is None


@pytest.mark.asyncio
async def test_nothing_is_recorded_while_capture_is_off(gateway, monkeypatch):
    def fail(**kwargs):
        raise AssertionError("capture_llm_call must not run while capture is off")

    monkeypatch.setattr(llm_gateway_module, "capture_llm_call", fail)
    gateway(FakeClient(result=Person(name="Alan Turing")))

    result = await LLMGateway.acreate_structured_output("text", "prompt", Person)

    assert result == Person(name="Alan Turing")
    assert llm_calls._writer is None


@pytest.mark.asyncio
async def test_a_misconfigured_capture_never_breaks_the_call(gateway):
    gateway(FakeClient(result=Person(name="Ada Lovelace")), ENABLED="true", DIRECTORY="relative")

    result = await LLMGateway.acreate_structured_output("text", "prompt", Person)

    assert result == Person(name="Ada Lovelace")
    assert llm_calls._writer is None


class HangingClient:
    """A client whose call never returns, like a provider that stopped answering."""

    def __init__(self):
        self.started = asyncio.Event()

    async def acreate_structured_output(self, text_input, system_prompt, response_model, **kwargs):
        self.started.set()
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_a_cancelled_call_is_recorded_and_still_cancelled(gateway):
    client = HangingClient()
    directory = gateway(client, ENABLED="true")

    call = asyncio.create_task(LLMGateway.acreate_structured_output("text", "prompt", Person))
    await client.started.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    [record] = _records(directory)
    assert record["status"] == "error"
    assert record["error_class"] == "CancelledError"
    assert record["output_chars"] is None


@pytest.mark.asyncio
async def test_a_connection_check_timeout_still_reaches_its_caller_and_is_recorded(
    gateway, monkeypatch
):
    llm_utils = sys.modules["cognee.infrastructure.llm.utils"]
    monkeypatch.setattr(llm_utils, "CONNECTION_TEST_TIMEOUT_SECONDS", 0.05)
    directory = gateway(HangingClient(), ENABLED="true")

    with pytest.raises(TimeoutError, match="timed out"):
        await llm_utils.test_llm_connection()

    [record] = _records(directory)
    assert record["error_class"] == "CancelledError"
    assert record["caller"] == "test_llm_connection"


@pytest.mark.asyncio
async def test_a_capture_failure_never_replaces_the_cancellation(gateway, monkeypatch):
    def broken_capture(**kwargs):
        raise RuntimeError("capture broke")

    monkeypatch.setattr(llm_gateway_module, "capture_llm_call", broken_capture)
    client = HangingClient()
    gateway(client, ENABLED="true")

    call = asyncio.create_task(LLMGateway.acreate_structured_output("text", "prompt", Person))
    await client.started.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call
