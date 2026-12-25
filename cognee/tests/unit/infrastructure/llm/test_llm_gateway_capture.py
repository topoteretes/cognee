import asyncio
import json
import re
import subprocess
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from textwrap import dedent
from types import SimpleNamespace
from uuid import UUID

import pytest
from aiohttp import web
from pydantic import BaseModel

from cognee.context_global_variables import llm_config as llm_config_ctx
from cognee.infrastructure.llm.config import LLMConfig
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.pipeline_stage import caller_scope, pipeline_stage
from cognee.infrastructure.llm.structured_output_framework.litellm_native import (
    get_native_client as native_client_module,
)
from cognee.modules.observability import llm_calls
from cognee.modules.observability.llm_calls import (
    flush_llm_call_capture,
    get_llm_call_capture_config,
)
from cognee.modules.observability.llm_calls import writer as writer_module
from cognee.shared.data_models import Edge, KnowledgeGraph, Node

llm_gateway_module = sys.modules["cognee.infrastructure.llm.LLMGateway"]
TENANT_ID = "22222222-2222-4222-8222-222222222222"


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

    def configure(client=None, **capture_env):
        capture_env.setdefault("DIRECTORY", str(tmp_path))
        if capture_env.get("SINK") == "proxy":
            capture_env.setdefault("TENANT_ID", TENANT_ID)
        for key in (
            "ENABLED",
            "INCLUDE_CONTENT",
            "SCRUB_CONTENT",
            "DIRECTORY",
            "SINK",
            "PROXY_URL",
            "TENANT_ID",
        ):
            monkeypatch.delenv(f"LLM_CALL_CAPTURE_{key}", raising=False)
        for key, value in capture_env.items():
            monkeypatch.setenv(f"LLM_CALL_CAPTURE_{key}", value)
        get_llm_call_capture_config.cache_clear()
        monkeypatch.setattr(
            llm_gateway_module, "resolve_structured_output_framework", lambda _: "litellm_native"
        )
        if client is not None:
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
@pytest.mark.parametrize("include_content", [False, True])
async def test_gateway_exports_schema_v2(
    gateway, capture_receiver, monkeypatch, request, include_content
):
    if include_content:
        request.getfixturevalue("presidio_spacy_model")
    url, requests, received, release, first_response_sent = capture_receiver
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    email = "help@juniper-tools.example"
    system_prompt = "Extract the entities and directed relationships stated in the passage."
    text_input = f"The support mailbox for Juniper Tools is {email}."
    chunk_id = UUID("11111111-1111-4111-8111-111111111111")
    answer = _with_usage(
        KnowledgeGraph.model_validate(
            {
                "nodes": [
                    {
                        "id": "org",
                        "name": "Juniper Tools",
                        "type": "Organization",
                        "description": "The organization.",
                    },
                    {
                        "id": "mail",
                        "name": email,
                        "type": "Mailbox",
                        "description": "The support mailbox.",
                    },
                ],
                "edges": [
                    {
                        "source_node_id": "org",
                        "target_node_id": "mail",
                        "relationship_name": "has_support_mailbox",
                        "description": f"Juniper Tools uses {email} for support.",
                    }
                ],
            }
        ),
        prompt_tokens=36,
        completion_tokens=12,
    )
    client = FakeClient(result=answer)
    directory = gateway(
        client,
        ENABLED="true",
        SINK="proxy",
        PROXY_URL=url,
        DIRECTORY="",
        INCLUDE_CONTENT=str(include_content),
        SCRUB_CONTENT="false",
    )

    assert (
        await LLMGateway.acreate_structured_output(text_input, system_prompt, KnowledgeGraph)
        is answer
    )
    assert await asyncio.to_thread(received.wait, 4)
    with (
        pipeline_stage("extraction"),
        caller_scope("capture_test"),
        llm_calls.chunk_scope(chunk_id),
    ):
        assert (
            await LLMGateway.acreate_structured_output(text_input, system_prompt, KnowledgeGraph)
            is answer
        )
    error = ProviderDown(email)
    client.error = error
    with pytest.raises(ProviderDown) as raised:
        await LLMGateway.acreate_structured_output(text_input, system_prompt, KnowledgeGraph)
    assert raised.value is error
    assert not first_response_sent.is_set()
    release.set()
    assert await asyncio.to_thread(flush_llm_call_capture)
    assert not list(directory.iterdir())

    assert len(requests) == 3
    assert requests[0] == requests[1]
    for path, content_type, body in requests:
        assert path == "/capture"
        assert content_type == "application/json"
        assert email.encode() not in body
        assert set(json.loads(body)) == {"records"}
    success, failure = json.loads(requests[2][2])["records"]
    for record in (success, failure):
        assert record["schema_version"] == 2
        assert record["tenant_id"] == TENANT_ID
        assert str(UUID(record["event_id"])) == record["event_id"]
        assert record["started_at"].endswith("Z")
        datetime.fromisoformat(record["started_at"].replace("Z", "+00:00"))
        assert record["duration_ms"] >= 0
        assert record["system_prompt_chars"] == len(system_prompt)
        assert record["text_input_chars"] == len(text_input)
        assert record["content_included"] is include_content
        assert record["content_scrubbed"] is include_content
    assert set(success) == set(llm_calls.LLMCallRecord.model_fields)
    assert set(failure) == set(success) - {"caller", "chunk_id"}
    assert success["event_id"] != failure["event_id"]
    assert success["caller"] == "capture_test"
    assert success["chunk_id"] == str(chunk_id)
    assert success["stage"] == "extraction"
    assert (success["status"], success["tokens_in"], success["tokens_out"]) == ("ok", 36, 12)
    assert (failure["status"], failure["tokens_in"], failure["tokens_out"]) == ("error", None, None)
    assert failure["error_class"] == "ProviderDown"
    assert failure["output"] is None
    for record in (success, failure):
        if include_content:
            assert record["system_prompt"] == system_prompt
            assert record["text_input"] == "The support mailbox for Juniper Tools is [PII_1]."
        else:
            assert all(record[field] is None for field in ("system_prompt", "text_input", "output"))
    if include_content:
        graph = json.loads(success["output"])
        nodes = {node["id"]: node["name"] for node in graph["nodes"]}
        [edge] = graph["edges"]
        assert nodes[edge["source_node_id"]] == "Juniper Tools"
        assert edge["relationship_name"] == "has_support_mailbox"
        assert nodes[edge["target_node_id"]] == "[PII_1]"
        assert edge["description"] == "Juniper Tools uses [PII_1] for support."


@pytest.mark.asyncio
@pytest.mark.parametrize("capture_receiver", [(204,)], indirect=True)
async def test_proxy_scrub_failure_sends_only_metadata(
    gateway, capture_receiver, monkeypatch, caplog
):
    url, requests, *_ = capture_receiver
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    raw = "casey.sample@example.com"

    def broken_scrubber(*args):
        raise RuntimeError(raw)

    monkeypatch.setattr(llm_calls, "scrub_llm_call_content", broken_scrubber)
    answer = Person(name=raw)
    gateway(
        FakeClient(result=answer),
        ENABLED="true",
        SINK="proxy",
        PROXY_URL=url,
        INCLUDE_CONTENT="true",
    )
    assert await LLMGateway.acreate_structured_output(raw, raw, Person) is answer
    assert await asyncio.to_thread(flush_llm_call_capture)
    [request] = requests
    assert raw.encode() not in request[2]
    [record] = json.loads(request[2])["records"]
    assert record["content_included"] is False
    assert record["content_scrubbed"] is False
    assert all(record[field] is None for field in ("system_prompt", "text_input", "output"))
    assert "content scrubbing failed" in caplog.text
    assert raw not in caplog.text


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
@pytest.mark.parametrize("tenant_id", ["", "acme"])
async def test_proxy_capture_needs_a_tenant_uuid(gateway, monkeypatch, caplog, tenant_id):
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    answer = Person(name="answer")
    gateway(
        FakeClient(result=answer),
        ENABLED="true",
        SINK="proxy",
        PROXY_URL="http://127.0.0.1/capture",
        TENANT_ID=tenant_id,
    )
    assert await LLMGateway.acreate_structured_output("text", "prompt", Person) is answer
    assert llm_calls._writer is None
    assert "LLM_CALL_CAPTURE_TENANT_ID" in caplog.text


@pytest.mark.asyncio
async def test_a_full_scrub_backlog_sends_metadata_only_to_the_proxy(
    gateway, capture_receiver, monkeypatch
):
    url, requests, received, release, _ = capture_receiver
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.setattr(writer_module, "MAX_DEFERRED_RECORDS", 1)
    monkeypatch.setattr(
        llm_calls,
        "scrub_llm_call_content",
        lambda *_: {"system_prompt": "[scrubbed]", "text_input": "[scrubbed]", "output": None},
    )
    gateway(
        FakeClient(result=Person(name="answer")),
        ENABLED="true",
        SINK="proxy",
        PROXY_URL=url,
        INCLUDE_CONTENT="true",
    )
    await LLMGateway.acreate_structured_output("text", "prompt", Person)
    assert await asyncio.to_thread(received.wait, 4)
    for _ in range(2):
        await LLMGateway.acreate_structured_output("text", "prompt", Person)
    release.set()
    assert await asyncio.to_thread(flush_llm_call_capture)

    waiting, over_limit = json.loads(requests[-1][2])["records"]
    assert waiting["text_input"] == "[scrubbed]"
    assert over_limit["content_included"] is False and over_limit["text_input"] is None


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
    directory = gateway(
        FakeClient(result=answer), ENABLED="true", INCLUDE_CONTENT="true", SCRUB_CONTENT="false"
    )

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
@pytest.mark.usefixtures("presidio_spacy_model")
async def test_a_captured_knowledge_graph_keeps_no_name_in_its_ids(gateway):
    graph = KnowledgeGraph(
        nodes=[
            Node(id="john_smith", name="John Smith", type="Person", description="An engineer."),
            Node(id="jane_doe", name="Jane Doe", type="Person", description="Smith's manager."),
        ],
        edges=[
            Edge(
                source_node_id="john_smith",
                target_node_id="jane_doe",
                relationship_name="reports_to",
            )
        ],
    )
    directory = gateway(FakeClient(result=graph), ENABLED="true", INCLUDE_CONTENT="true")

    result = await LLMGateway.acreate_structured_output(
        "John Smith reports to Jane Doe.", "Extract a knowledge graph.", KnowledgeGraph
    )

    assert result is graph
    [record] = _records(directory)
    assert record["content_scrubbed"] is True
    captured = json.dumps(record).casefold()
    for source in ("john", "smith", "jane", "doe"):
        assert not re.search(rf"(?<![^\W_]){source}(?![^\W_])", captured)
    output = KnowledgeGraph.model_validate_json(record["output"])
    assert [edge.source_node_id for edge in output.edges] == [output.nodes[0].id]
    assert [edge.target_node_id for edge in output.edges] == [output.nodes[1].id]


@pytest.mark.asyncio
async def test_a_plain_text_call_is_recorded_with_its_text(gateway):
    directory = gateway(
        FakeClient(result="OK"), ENABLED="true", INCLUDE_CONTENT="true", SCRUB_CONTENT="false"
    )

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
    # A hosted provider whatever the environment says: a local one has its own limit.
    monkeypatch.setattr(
        sys.modules["cognee.infrastructure.llm.config"],
        "get_llm_context_config",
        lambda: SimpleNamespace(llm_provider="openai", llm_model="openai/gpt-5-mini"),
    )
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


class Contact(BaseModel):
    name: str
    email: str
    details: dict[str, list[str | int | bool | None]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("presidio_spacy_model")
@pytest.mark.parametrize("capture_receiver", [(204, 204)], indirect=True)
@pytest.mark.parametrize("sink", ["file", "proxy"])
async def test_local_gateway_captures_scrubbed_content(
    gateway, capture_receiver, monkeypatch, sink
):
    name = "John Smith"
    second_name = "Jane Doe"
    email = "casey.sample@example.com"
    second_email = "avery.sample@example.com"
    phone = "+1 202-555-0148"
    card = 4111111111111111
    contact = {"name": name, "email": email, "details": {email: [phone, card, 7, True, None]}}
    system_prompt = f"Summarize the contact {name} at {email}."
    text_input = (
        '{"name":"John Smith","email":"casey.sample\\u0040example.com","phone":"+1 202-555-0148"}'
    )
    second_prompt = system_prompt.replace(email, second_email).replace(name, second_name)
    second_input = text_input.replace("casey", "avery").replace(name, second_name)
    plain_answer = f"{second_name} {second_email} {phone}"
    requests = []

    async def chat_completions(request):
        body = await request.json()
        requests.append(body["messages"])
        content = json.dumps(contact) if body.get("response_format") else plain_answer
        return web.json_response(
            {
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat_completions)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        config = LLMConfig(
            llm_provider="openai",
            llm_model="openai/gpt-4o-mini",
            llm_endpoint=f"http://127.0.0.1:{port}/v1",
            llm_api_key="local-test",
            llm_args={},
            fallback_model="",
        )
        token = llm_config_ctx.set(config)
        if sink == "proxy":
            monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
            monkeypatch.delenv("ENV", raising=False)
        directory = gateway(
            ENABLED="true", INCLUDE_CONTENT="true", SINK=sink, PROXY_URL=capture_receiver[0]
        )
        try:
            result = await LLMGateway.acreate_structured_output(text_input, system_prompt, Contact)
            plain = await LLMGateway.acreate_structured_output(second_input, second_prompt, str)
        finally:
            llm_config_ctx.reset(token)
    finally:
        await runner.cleanup()

    assert result.model_dump() == contact
    assert plain == plain_answer
    assert len(requests) == 2
    for messages, prompt, original_input in zip(
        requests, (system_prompt, second_prompt), (text_input, second_input), strict=True
    ):
        sent = {message["role"]: message["content"] for message in messages}
        assert prompt in sent["system"]
        assert original_input in sent["user"]

    if sink == "proxy":
        assert await asyncio.to_thread(flush_llm_call_capture)
        structured, text = [
            record for _, _, body in capture_receiver[1] for record in json.loads(body)["records"]
        ]
    else:
        structured, text = _records(directory)
    for record, prompt in ((structured, system_prompt), (text, second_prompt)):
        assert record["content_included"] is True
        assert record["content_scrubbed"] is True
        assert record["system_prompt_chars"] == len(prompt)
        stored = json.dumps(record)
        for sensitive in (name, second_name, email, second_email, phone, str(card)):
            assert sensitive not in stored
        pseudonym = json.loads(record["text_input"])["name"]
        assert record["system_prompt"] == f"Summarize the contact {pseudonym} at [PII_1]."
        assert json.loads(record["text_input"]) == {
            "name": pseudonym,
            "email": "[PII_1]",
            "phone": "[PII_2]",
        }
    assert json.loads(structured["output"]) == {
        "name": json.loads(structured["text_input"])["name"],
        "email": "[PII_1]",
        "details": {"[PII_1]": ["[PII_2]", "[PII_3]", 7, True, None]},
    }
    assert (structured["tokens_in"], structured["tokens_out"]) == (10, 15)
    assert text["output"] == f"{json.loads(text['text_input'])['name']} [PII_1] [PII_2]"


@pytest.mark.asyncio
async def test_blocked_scrubber_does_not_delay_gateway_result(gateway, monkeypatch):
    started, release = threading.Event(), threading.Event()
    capture_threads = []
    caller_thread = threading.get_ident()

    def blocked_scrubber(*args):
        capture_threads.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        return {"system_prompt": "scrubbed", "text_input": "scrubbed", "output": "scrubbed"}

    monkeypatch.setattr(llm_calls, "scrub_llm_call_content", blocked_scrubber)
    directory = gateway(FakeClient(result="answer"), ENABLED="true", INCLUDE_CONTENT="true")
    try:
        result = await LLMGateway.acreate_structured_output("input", "prompt", str)
        assert result == "answer"
        assert await asyncio.to_thread(started.wait, 5)
        assert capture_threads[0] != caller_thread
        assert (
            not list(directory.glob("*.jsonl"))
            or not next(directory.glob("*.jsonl")).stat().st_size
        )
    finally:
        release.set()

    [record] = _records(directory)
    assert record["output"] == "scrubbed"


@pytest.mark.asyncio
async def test_scrubber_failure_keeps_original_provider_error_and_omits_content(
    gateway, monkeypatch, caplog
):
    raw = "casey.sample@example.com"
    provider_error = ProviderDown(raw)

    def broken_scrubber(*args):
        raise RuntimeError(raw)

    monkeypatch.setattr(llm_calls, "scrub_llm_call_content", broken_scrubber)
    directory = gateway(
        FakeClient(error=provider_error),
        ENABLED="true",
        INCLUDE_CONTENT="true",
    )

    with pytest.raises(ProviderDown) as raised:
        await LLMGateway.acreate_structured_output(raw, raw, str)

    assert raised.value is provider_error
    [record] = _records(directory)
    assert record["status"] == "error"
    assert record["error_class"] == "ProviderDown"
    assert record["content_included"] is False
    assert "content_scrubbed" not in record
    assert all(record[field] is None for field in ("system_prompt", "text_input", "output"))
    assert record["system_prompt_chars"] == len(raw)
    assert "recording metadata only" in caplog.text
    assert raw not in caplog.text


def test_sdk_startup_does_not_import_scrubbing_dependencies(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            dedent("""
                import sys

                for name in ("faker", "presidio_analyzer", "spacy"):
                    sys.modules[name] = None

                import cognee
                from cognee.infrastructure.llm.LLMGateway import LLMGateway
            """),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
@pytest.mark.usefixtures("presidio_spacy_model")
@pytest.mark.parametrize("dependency", ["faker", "presidio_analyzer", "spacy"])
async def test_missing_scrubber_dependency_keeps_gateway_and_writer_running(
    gateway, monkeypatch, caplog, dependency
):
    raw = "john.smith@example.com"
    directory = gateway(FakeClient(result=raw), ENABLED="true", INCLUDE_CONTENT="true")

    with monkeypatch.context() as unavailable:
        unavailable.setitem(sys.modules, dependency, None)
        assert await LLMGateway.acreate_structured_output(raw, raw, str) == raw
        [failed] = _records(directory)

    assert await LLMGateway.acreate_structured_output(raw, raw, str) == raw
    _, recovered = _records(directory)

    assert failed["status"] == "ok"
    assert failed["content_included"] is False
    assert all(failed[field] is None for field in ("system_prompt", "text_input", "output"))
    assert raw not in json.dumps(failed)
    assert raw not in caplog.text
    assert "recording metadata only" in caplog.text
    assert recovered["content_scrubbed"] is True
    assert recovered["system_prompt"] == recovered["text_input"] == recovered["output"] == "[PII_1]"


@pytest.mark.asyncio
@pytest.mark.usefixtures("presidio_spacy_model")
async def test_missing_spacy_model_omits_content_without_downloading(gateway, monkeypatch):
    import spacy

    def missing_model(_):
        raise OSError("spaCy model missing")

    downloads = []
    monkeypatch.setattr(spacy, "load", missing_model)
    monkeypatch.setattr(spacy.cli, "download", downloads.append)
    raw = "john.smith@example.com"
    directory = gateway(FakeClient(result=raw), ENABLED="true", INCLUDE_CONTENT="true")

    assert await LLMGateway.acreate_structured_output(raw, raw, str) == raw

    [record] = _records(directory)
    assert record["status"] == "ok"
    assert record["content_included"] is False
    assert raw not in json.dumps(record)
    assert not downloads
