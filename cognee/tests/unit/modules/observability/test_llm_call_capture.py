import asyncio
import json
import re
import socket
import threading
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from cognee.context_global_variables import current_pipeline_stage
from cognee.infrastructure.llm.pipeline_stage import caller_scope, pipeline_stage
from cognee.modules.observability import llm_calls
from cognee.modules.observability.llm_calls import (
    capture_llm_call,
    chunk_scope,
    flush_llm_call_capture,
    get_llm_call_capture_config,
)
from cognee.modules.observability.llm_calls import writer as writer_module
from cognee.modules.operations.usage_accumulator import parent_run_scope

SYSTEM_PROMPT = "Extract a knowledge graph from the text."
TEXT_INPUT = "Marie Curie discovered polonium in Paris."
OUTPUT = '{"nodes": [{"id": "Marie Curie"}]}'


@pytest.fixture
def capture_env(monkeypatch, tmp_path):
    """Capture configured through the environment, with a fresh config and writer per test."""

    def configure(**env):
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
        for key, value in env.items():
            monkeypatch.setenv(f"LLM_CALL_CAPTURE_{key}", value)
        get_llm_call_capture_config.cache_clear()
        llm_calls._logged_config_errors.clear()
        return tmp_path

    yield configure
    if llm_calls._writer is not None:
        llm_calls._writer.close()
    llm_calls._writer = None
    get_llm_call_capture_config.cache_clear()


def _capture(**overrides):
    fields = {
        "started_at": datetime.now(timezone.utc),
        "duration_ms": 12.5,
        "model": "openai/gpt-5-mini",
        "framework": "litellm_native",
        "response_type": "KnowledgeGraph",
        "system_prompt": SYSTEM_PROMPT,
        "text_input": TEXT_INPUT,
        "output": OUTPUT,
        "status": "ok",
        "tokens_in": 40,
        "tokens_out": 12,
    }
    fields.update(overrides)
    capture_llm_call(**fields)


def _records(directory):
    assert flush_llm_call_capture()
    lines = [
        line
        for path in sorted(directory.glob("llm_calls-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    return [json.loads(line) for line in lines]


def test_capture_is_off_by_default_and_writes_nothing(capture_env):
    calls_dir = capture_env() / "calls"
    capture_env(DIRECTORY=str(calls_dir))

    _capture()

    assert llm_calls._writer is None
    assert not calls_dir.exists()


def test_metadata_only_record_keeps_no_text(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))

    _capture()

    [record] = _records(directory)
    assert record["content_included"] is False
    assert record["system_prompt"] is None
    assert record["text_input"] is None
    assert record["output"] is None
    assert record["system_prompt_chars"] == len(SYSTEM_PROMPT)
    assert record["text_input_chars"] == len(TEXT_INPUT)
    assert record["output_chars"] == len(OUTPUT)
    assert len(record["system_prompt_sha256"]) == 64
    assert record["response_type"] == "KnowledgeGraph"
    assert record["tokens_in"] == 40 and record["tokens_out"] == 12
    raw = json.dumps(record)
    for text in ("Marie Curie", "polonium", "Extract a knowledge graph"):
        assert text not in raw


def test_explicitly_disabling_scrubbing_keeps_raw_content(capture_env):
    directory = capture_env(
        ENABLED="true", INCLUDE_CONTENT="true", SCRUB_CONTENT="false", DIRECTORY=str(capture_env())
    )
    email = "casey.sample@example.com"

    _capture(system_prompt=email, text_input=email, output=email)

    [record] = _records(directory)
    assert record["content_included"] is True
    assert "content_scrubbed" not in record
    assert all(record[field] == email for field in ("system_prompt", "text_input", "output"))


def test_stage_and_run_come_from_the_current_context(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    run_id = uuid4()

    token = current_pipeline_stage.set("extraction")
    try:
        with parent_run_scope(run_id):
            _capture()
    finally:
        current_pipeline_stage.reset(token)
    _capture()

    first, second = _records(directory)
    assert first["stage"] == "extraction"
    assert first["run_id"] == str(run_id)
    assert second["stage"] is None
    assert second["run_id"] is None


@pytest.mark.usefixtures("presidio_spacy_model")
def test_chunk_id_comes_from_the_enclosing_chunk_scope(capture_env):
    directory = capture_env(ENABLED="true", INCLUDE_CONTENT="true", DIRECTORY=str(capture_env()))
    first_chunk, second_chunk = uuid4(), uuid4()

    async def extract(chunk_id, text):
        with chunk_scope(chunk_id):
            await asyncio.sleep(0)
            _capture(text_input=text)

    async def run():
        await asyncio.gather(
            extract(first_chunk, "first chunk"), extract(second_chunk, "second chunk")
        )

    asyncio.run(run())
    _capture(text_input="outside")

    records = _records(directory)
    chunk_by_input = {r["text_input"]: r.get("chunk_id") for r in records}
    assert chunk_by_input == {
        "first chunk": str(first_chunk),
        "second chunk": str(second_chunk),
        "outside": None,
    }
    assert "chunk_id" not in next(r for r in records if r["text_input"] == "outside")


def test_failed_call_is_recorded_with_its_error_class(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))

    _capture(output=None, status="error", error_class="RateLimitError", tokens_in=None)

    [record] = _records(directory)
    assert record["status"] == "error"
    assert record["error_class"] == "RateLimitError"
    assert record["output_chars"] is None


def test_every_record_has_a_version_and_its_own_id(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))

    _capture()
    _capture()

    first, second = _records(directory)
    assert first["schema_version"] == llm_calls.SCHEMA_VERSION
    assert first["event_id"] != second["event_id"]


@pytest.mark.parametrize("directory", ["relative/llm_calls", "s3://bucket/llm_calls"])
def test_a_directory_that_is_not_an_absolute_local_path_is_rejected(capture_env, directory):
    capture_env(ENABLED="true", DIRECTORY=directory)

    with pytest.raises(ValueError, match="absolute local path"):
        get_llm_call_capture_config()


def test_capture_never_raises_into_the_caller(capture_env):
    capture_env(ENABLED="true", DIRECTORY="relative/llm_calls")

    _capture()

    assert llm_calls._writer is None


@pytest.mark.parametrize("sink", ["", "prxoy"])
def test_an_invalid_sink_is_ignored_while_capture_is_off(capture_env, caplog, sink):
    capture_env(SINK=sink)

    _capture()

    assert not llm_calls.capture_enabled()
    assert "LLM call capture" not in caplog.text


@pytest.mark.parametrize(
    "setting",
    [{"SINK": ""}, {"SINK": "prxoy"}, {"DIRECTORY": "relative"}, {"INCLUDE_CONTENT": "maybe"}],
)
def test_a_configuration_error_names_its_setting_once(capture_env, caplog, setting):
    capture_env(ENABLED="true", **setting)

    for _ in range(3):
        _capture()

    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert f"LLM_CALL_CAPTURE_{next(iter(setting))}" in warning
    assert llm_calls._writer is None


@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example/capture",
        "http://localhost:8080/capture",
        "http://127.0.0.1:8080/capture",
        "http://[::1]:8080/capture",
    ],
)
def test_https_or_a_local_receiver_is_accepted(capture_env, url):
    capture_env(ENABLED="true", SINK="proxy", PROXY_URL=url, TENANT_ID=str(uuid4()))

    assert get_llm_call_capture_config().proxy_url == url


def test_a_write_error_stops_the_writer_without_raising(capture_env):
    blocker = capture_env() / "not_a_directory"
    blocker.write_text("")
    capture_env(ENABLED="true", DIRECTORY=str(blocker / "calls"))

    _capture()
    assert flush_llm_call_capture() is False
    _capture()

    assert llm_calls._writer._failed is True
    assert llm_calls._writer._discarded >= 1


def test_capture_returns_while_the_writer_is_stuck_on_disk(capture_env, monkeypatch):
    """A disk write that never finishes must not hold up the LLM calls being captured."""
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    write_started, release_disk = threading.Event(), threading.Event()
    real_open = open

    class StuckFile:
        """A file whose write() blocks until the test releases it, like a hung disk."""

        def __init__(self, path):
            self._file = real_open(path, "a", encoding="utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            self._file.close()

        def write(self, text):
            write_started.set()
            release_disk.wait()
            self._file.write(text)

        def flush(self):
            self._file.flush()

    monkeypatch.setattr(writer_module, "open", lambda path, *a, **k: StuckFile(path), raising=False)

    _capture()
    assert write_started.wait(5), "the writer thread never reached the disk"

    caller = threading.Thread(target=lambda: [_capture() for _ in range(100)])
    caller.start()
    caller.join(timeout=5)
    stuck = caller.is_alive()

    release_disk.set()
    caller.join()
    assert not stuck, "capture_llm_call waited on the disk write"
    assert len(_records(directory)) == 101


def test_a_record_without_a_chunk_has_no_chunk_id_key(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    chunk_id = uuid4()

    _capture()
    with chunk_scope(chunk_id):
        _capture()

    without_chunk, with_chunk = _records(directory)
    assert "chunk_id" not in without_chunk
    assert with_chunk["chunk_id"] == str(chunk_id)


def test_a_record_carries_its_caller_and_stage_and_omits_a_missing_caller(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))

    with caller_scope("improve.distill_sessions"), pipeline_stage("extraction"):
        _capture()
    _capture()

    inside, outside = _records(directory)
    assert inside["schema_version"] == 2
    assert (inside["caller"], inside["stage"]) == ("improve.distill_sessions", "extraction")
    assert "caller" not in outside
    assert outside["stage"] is None


def test_flush_reports_a_disk_error_to_a_waiting_and_a_later_caller(capture_env, monkeypatch):
    capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    write_started, fail_disk = threading.Event(), threading.Event()

    class FailingFile:
        """A file whose first write waits for the test, then fails like a full disk."""

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def write(self, text):
            write_started.set()
            fail_disk.wait()
            raise OSError("No space left on device")

        def flush(self):
            pass

    monkeypatch.setattr(writer_module, "open", lambda *a, **k: FailingFile(), raising=False)

    _capture()
    assert write_started.wait(5)
    waiting = {}
    waiter = threading.Thread(target=lambda: waiting.update(result=flush_llm_call_capture()))
    waiter.start()
    fail_disk.set()
    waiter.join(timeout=5)

    assert waiting["result"] is False
    assert flush_llm_call_capture() is False


def test_flush_is_true_once_every_record_is_on_disk(capture_env):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))

    _capture()

    assert flush_llm_call_capture() is True
    assert len(_records(directory)) == 1


def test_metadata_only_capture_skips_the_scrubber(capture_env, monkeypatch):
    directory = capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    scrubbed = []

    def unexpected_scrub(*args):
        scrubbed.append(args)
        raise AssertionError("metadata-only capture must skip the scrubber")

    monkeypatch.setattr(llm_calls, "scrub_llm_call_content", unexpected_scrub)
    _capture()

    [record] = _records(directory)
    assert not scrubbed
    assert not record["content_included"]
    assert "content_scrubbed" not in record


@pytest.mark.usefixtures("presidio_spacy_model")
def test_a_scrub_failure_does_not_discard_later_records(capture_env, monkeypatch):
    directory = capture_env(ENABLED="true", INCLUDE_CONTENT="true", DIRECTORY=str(capture_env()))
    real_scrub = llm_calls.scrub_llm_call_content
    calls = []

    def scrub_failing_first(*args):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("casey.sample@example.com")
        return real_scrub(*args)

    monkeypatch.setattr(llm_calls, "scrub_llm_call_content", scrub_failing_first)
    _capture()
    _capture()

    first, second = _records(directory)
    assert first["content_included"] is False and first["text_input"] is None
    assert second["content_scrubbed"] is True
    assert "casey.sample" not in json.dumps([first, second])


@pytest.mark.usefixtures("presidio_spacy_model")
def test_output_is_recorded_as_it_was_when_the_call_returned(capture_env):
    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str

    directory = capture_env(ENABLED="true", INCLUDE_CONTENT="true", DIRECTORY=str(capture_env()))
    answer = Answer(text="polonium")
    release = threading.Event()
    llm_calls._get_writer(get_llm_call_capture_config()).put_deferred(
        lambda: release.wait(5) and "{}"
    )

    _capture(output=answer)
    answer.text = "changed by the caller"
    release.set()

    [_, record] = _records(directory)
    assert json.loads(record["output"]) == {"text": "polonium"}


@pytest.mark.usefixtures("presidio_spacy_model")
def test_a_full_scrub_backlog_records_metadata_only(capture_env, monkeypatch):
    monkeypatch.setattr(writer_module, "MAX_DEFERRED_RECORDS", 2)
    directory = capture_env(ENABLED="true", INCLUDE_CONTENT="true", DIRECTORY=str(capture_env()))
    release = threading.Event()
    writer = llm_calls._get_writer(get_llm_call_capture_config())
    assert writer.put_deferred(lambda: release.wait(5) and "{}")

    for _ in range(3):
        _capture()
    release.set()

    _blocker, scrubbed, *metadata_only = _records(directory)
    assert scrubbed["content_scrubbed"] is True
    assert len(metadata_only) == 2
    assert all(record["content_included"] is False for record in metadata_only)
    assert all(record["text_input"] is None for record in metadata_only)


@pytest.mark.usefixtures("presidio_spacy_model")
def test_presidio_and_faker_scrub_without_network(monkeypatch):
    def block_network(*args, **kwargs):
        pytest.fail("PII scrubbing attempted a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", block_network)
    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)
    source = "John Smith"
    email = "john.smith@example.com"

    scrubbed = llm_calls.scrub_llm_call_content(
        f"Contact {source} at {email}.",
        json.dumps({"name": source, "email": email}),
        f"{source} wrote from {email}.",
    )

    captured_input = json.loads(scrubbed["text_input"])
    alias = captured_input["name"]
    assert alias != source
    assert captured_input["email"] == "[PII_1]"
    assert scrubbed["system_prompt"] == f"Contact {alias} at [PII_1]."
    assert scrubbed["output"] == f"{alias} wrote from [PII_1]."


@pytest.mark.usefixtures("presidio_spacy_model")
def test_a_detected_name_is_replaced_wherever_it_appears_in_the_call():
    graph = {
        "nodes": [{"id": "john_smith", "name": "John Smith"}, {"id": "jane-doe", "name": "Jane"}],
        "edges": [{"source_node_id": "john_smith", "target_node_id": "jane-doe"}],
    }

    scrubbed = llm_calls.scrub_llm_call_content(
        "Extract people. Never mention SMITH.",
        "John Smith met Jane Doe. Later Smith called jane doe.",
        json.dumps(graph),
    )

    blob = json.dumps(scrubbed).casefold()
    for source in ("john", "smith", "jane", "doe"):
        assert not re.search(rf"(?<![^\W_]){source}(?![^\W_])", blob)
    output = json.loads(scrubbed["output"])
    alias = output["nodes"][0]["name"]
    first, last = alias.split()[0], alias.split()[-1]
    assert output["nodes"][0]["id"] == f"{first}_{last}".lower()
    assert output["edges"][0]["source_node_id"] == output["nodes"][0]["id"]
    assert output["edges"][0]["target_node_id"] == output["nodes"][1]["id"]
    assert scrubbed["text_input"].startswith(f"{alias} met ")
    assert f"Later {last} called " in scrubbed["text_input"]
    assert scrubbed["system_prompt"] == f"Extract people. Never mention {last.upper()}."


@pytest.mark.usefixtures("presidio_spacy_model")
@pytest.mark.parametrize(
    ("name", "rest"),
    [
        ("June Brown", " joined Acme in June 2026 and keeps a brown paper notebook."),
        ("Will Smith", " said the team will mark the release. Will you ship it?"),
    ],
)
def test_a_name_made_of_common_words_leaves_those_words_alone(name, rest):
    system_prompt = "You will mark each edge with its relationship in June."
    output = json.dumps({"nodes": [{"id": "june_2026", "name": "June 2026", "type": "Date"}]})

    scrubbed = llm_calls.scrub_llm_call_content(system_prompt, name + rest, output)

    assert scrubbed["system_prompt"] == system_prompt
    assert scrubbed["output"] == output
    assert scrubbed["text_input"].endswith(rest)
    assert name not in scrubbed["text_input"]


def test_a_full_scrub_backlog_warns_at_most_once_a_minute(capture_env, monkeypatch, caplog):
    monkeypatch.setattr(writer_module, "MAX_DEFERRED_RECORDS", 1)
    clock = iter([0.0, 30.0, 61.0, 62.0])
    monkeypatch.setattr(writer_module, "monotonic", lambda: next(clock))
    capture_env(ENABLED="true", DIRECTORY=str(capture_env()))
    release = threading.Event()
    writer = llm_calls._get_writer(get_llm_call_capture_config())
    assert writer.put_deferred(lambda: release.wait(5) and "{}")

    for _ in range(4):
        assert not writer.put_deferred(lambda: "{}")
    release.set()

    warnings = [r.getMessage() for r in caplog.records if "scrub backlog is full" in r.getMessage()]
    assert len(warnings) == 2
    assert "1 calls recorded as metadata only" in warnings[0]
    assert "2 calls recorded as metadata only" in warnings[1]


@pytest.mark.usefixtures("presidio_spacy_model")
@pytest.mark.parametrize(
    "identifier",
    [
        "DE89 3704 0044 0532 0130 00",
        "GB82WEST12345698765432",
        "RSSMRA85T10A562S",
        "12345678Z",
        "X1234567L",
    ],
)
def test_ibans_and_european_national_ids_are_replaced(identifier):
    scrubbed = llm_calls.scrub_llm_call_content(
        "Extract the account.",
        f"Pay to {identifier} by Friday.",
        json.dumps({"account": identifier, "invoices": 42}),
    )

    assert scrubbed["text_input"] == "Pay to [PII_1] by Friday."
    assert json.loads(scrubbed["output"]) == {"account": "[PII_1]", "invoices": 42}
