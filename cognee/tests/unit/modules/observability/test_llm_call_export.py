"""Tests for the LLM call export to the proxy, against a receiver on localhost."""

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from textwrap import dedent

import pytest

from cognee.modules.observability.llm_calls import proxy_writer
from cognee.modules.observability.llm_calls.proxy_writer import ProxyWriter


class CaptureReceiver:
    """Records request bodies and connections; answers scripted statuses, then 204."""

    def __init__(self) -> None:
        self.bodies: list[bytes] = []
        self.connections: set[tuple] = set()
        self.statuses: list[int] = []
        self.answer_delay_seconds = 0.0
        self.answer = threading.Event()
        self.answer.set()
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                receiver.bodies.append(self.rfile.read(int(self.headers["Content-Length"])))
                receiver.connections.add(self.client_address)
                status = receiver.statuses.pop(0) if receiver.statuses else 200
                time.sleep(receiver.answer_delay_seconds)
                receiver.answer.wait(10)
                self.send_response(status)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/capture"

    def records(self) -> list[dict]:
        return [record for body in self.bodies for record in json.loads(body)["records"]]


@pytest.fixture
def receiver() -> Iterator[CaptureReceiver]:
    capture_receiver = CaptureReceiver()
    thread = threading.Thread(target=capture_receiver.server.serve_forever, daemon=True)
    thread.start()
    yield capture_receiver
    capture_receiver.answer.set()
    capture_receiver.server.shutdown()
    capture_receiver.server.server_close()
    thread.join()


@pytest.fixture
def make_writer(monkeypatch) -> Iterator:
    monkeypatch.delenv("TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    monkeypatch.setattr(proxy_writer, "RETRY_INITIAL_SECONDS", 0.01)
    monkeypatch.setattr(proxy_writer, "RETRY_MAX_SECONDS", 0.01)
    writers: list[ProxyWriter] = []

    def make(url: str) -> ProxyWriter:
        writers.append(ProxyWriter(url))
        return writers[-1]

    yield make
    for writer in writers:
        writer.close()


def _wait_until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


@pytest.mark.parametrize("deferred", [False, True])
def test_large_records_are_split_into_requests_below_the_limit(receiver, make_writer, deferred):
    writer = make_writer(receiver.url)
    records = [{"n": n, "text": "x" * 87_000} for n in range(100)]

    for record in records:
        if deferred:
            assert writer.put_deferred(lambda record=record: record)
        else:
            writer.put(record)

    assert writer.flush(20)
    assert len(receiver.bodies) >= 3
    assert all(len(body) <= proxy_writer.MAX_REQUEST_BYTES for body in receiver.bodies)
    assert receiver.records() == records


def test_a_record_over_the_limit_is_sent_alone(receiver, make_writer, monkeypatch):
    monkeypatch.setattr(proxy_writer, "MAX_REQUEST_BYTES", 100)
    writer = make_writer(receiver.url)
    records = [{"n": 0}, {"n": 1, "text": "x" * 200}, {"n": 2}]

    for record in records:
        writer.put(record)

    assert writer.flush()
    assert [json.loads(body)["records"] for body in receiver.bodies] == [[r] for r in records]


def test_a_receiver_that_answers_after_six_seconds_gets_each_batch_once(receiver, make_writer):
    receiver.answer_delay_seconds = 6
    writer = make_writer(receiver.url)

    writer.put({"n": 0})

    assert writer.flush(10)
    assert receiver.records() == [{"n": 0}]


def test_exit_delivers_the_records_that_were_already_scrubbed(receiver):
    script = dedent("""
        import os, sys, time

        os.environ.pop("TELEMETRY_DISABLED", None)
        os.environ.pop("ENV", None)
        from cognee.modules.observability.llm_calls.proxy_writer import ProxyWriter

        scrubbed = []

        def scrub(n):
            time.sleep(0.6)
            scrubbed.append(n)
            return {"n": n}

        writer = ProxyWriter(sys.argv[1])
        for n in range(20):
            writer.put_deferred(lambda n=n: scrub(n))
        while len(scrubbed) < 2:
            time.sleep(0.01)
        print("scrubbed before exit:", len(scrubbed))
    """)

    result = subprocess.run(
        [sys.executable, "-c", script, receiver.url],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert "scrubbed before exit: 2" in result.stdout
    delivered = [record["n"] for record in receiver.records()]
    assert delivered[:2] == [0, 1]
    assert delivered == list(range(len(delivered)))


@pytest.mark.usefixtures("presidio_spacy_model")
def test_scrubbing_still_works_in_the_exit_hook_of_the_writer():
    script = dedent("""
        import atexit

        @atexit.register
        def scrub_at_exit():
            import numpy
            from blis.py import gemm

            gemm(numpy.ones((64, 64), dtype="f"), numpy.ones((64, 64), dtype="f"))
            print("scrubbed at exit")

        import spacy
        from cognee.modules.observability.llm_calls.scrubber import _get_scrubber

        spacy.load = lambda _: spacy.blank("en")
        _get_scrubber()
    """)

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60, check=False
    )

    assert result.returncode == 0, result.stderr[-500:]
    assert "scrubbed at exit" in result.stdout


@pytest.mark.parametrize("status", [408, 429, 503])
def test_a_temporary_failure_is_retried_with_the_same_batch(receiver, make_writer, status):
    receiver.statuses = [status, 204]
    writer = make_writer(receiver.url)

    writer.put({"n": 0})

    assert writer.flush()
    assert len(receiver.bodies) == 2
    assert receiver.bodies[0] == receiver.bodies[1]


def test_a_batch_that_keeps_failing_is_discarded_and_counted(
    receiver, make_writer, monkeypatch, caplog
):
    monkeypatch.setattr(proxy_writer, "DELIVERY_ATTEMPTS", 3)
    receiver.statuses = [503] * 3
    writer = make_writer(receiver.url)

    writer.put({"n": 0})
    assert not writer.flush()
    writer.put({"n": 1})
    writer.flush()

    assert receiver.records() == [{"n": 0}] * 3 + [{"n": 1}]
    assert writer._sender.lost == 1
    assert "lost 1 records since the last warning: the proxy returned HTTP 503" in caplog.text


def test_a_record_that_cannot_be_encoded_is_lost_alone(receiver, make_writer, caplog):
    writer = make_writer(receiver.url)
    half_an_emoji = "private \ud83d"

    for n in range(10):
        record = {"n": n, "text": half_an_emoji if n == 4 else "é"}
        assert writer.put_deferred(lambda record=record: record)

    assert not writer.flush()
    assert [record["n"] for record in receiver.records()] == [0, 1, 2, 3, 5, 6, 7, 8, 9]
    assert "cannot be encoded (UnicodeEncodeError)" in caplog.text
    assert "private" not in caplog.text


def test_a_full_queue_drops_and_counts_the_oldest_records(
    receiver, make_writer, monkeypatch, caplog
):
    monkeypatch.setattr(proxy_writer, "MAX_QUEUED_RECORDS", 3)
    receiver.answer.clear()
    writer = make_writer(receiver.url)
    writer.put_deferred(lambda: {"n": "in flight"})
    _wait_until(lambda: receiver.bodies)

    for n in range(5):
        writer.put({"n": n})
    receiver.answer.set()

    assert not writer.flush()
    assert [record["n"] for record in receiver.records()] == ["in flight", 2, 3, 4]
    assert writer._sender.lost == 2
    warnings = [r for r in caplog.records if "the queue is full" in r.getMessage()]
    assert len(warnings) == 1


def test_a_sender_that_cannot_start_is_reported_once_and_discards_records(
    make_writer, monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.pem"))
    writer = make_writer("https://proxy.example/capture")

    for n in range(3):
        writer.put({"n": n})
        assert not writer.flush()

    assert writer._sender.lost == 3
    assert not writer._sender._queue
    warnings = [r for r in caplog.records if "could not start" in r.getMessage()]
    assert len([r for r in warnings if r.levelname == "WARNING"]) == 1


def test_requests_share_one_connection(receiver, make_writer):
    writer = make_writer(receiver.url)

    for n in range(3):
        writer.put({"n": n})
        assert writer.flush()

    assert len(receiver.bodies) == 3
    assert len(receiver.connections) == 1


def test_an_opt_out_after_records_were_queued_stops_sending(receiver, make_writer, monkeypatch):
    writer = make_writer(receiver.url)
    writer.put({"n": 0})

    monkeypatch.setenv("TELEMETRY_DISABLED", "1")

    assert not writer.flush()
    assert receiver.bodies == []


def test_an_opt_out_stops_the_retries_of_a_batch(receiver, make_writer, monkeypatch):
    receiver.answer.clear()
    receiver.statuses = [503]
    writer = make_writer(receiver.url)
    writer.put_deferred(lambda: {"n": 0})
    _wait_until(lambda: receiver.bodies)

    monkeypatch.setenv("TELEMETRY_DISABLED", "1")
    receiver.answer.set()

    assert not writer.flush()
    assert len(receiver.bodies) == 1
