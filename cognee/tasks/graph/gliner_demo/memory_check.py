"""Guarded memory check for GLiNER schema discovery (FR-0025 item 12).

Schema discovery runs the whole label bank over one document sketch in a single unbatched
GLiNER call, and its memory grows roughly with the square of the sketch. This module measures
what that call adds to the process, with a watchdog that aborts the process before an
out-of-memory kill can take a shared worker down.

It ships inside the package so it runs in the team image, which has no pytest:

    docker exec cognee-team /app/.venv/bin/python -m cognee.tasks.graph.gliner_demo.memory_check \\
        --limit-gib 5 --max-growth-gib 2

With no PATH it probes a synthetic worst-case document. With PATHs it probes each file the way
``prepare_gliner_schema`` would. It prints names, sizes, timings and the label names that
fired; never document text.

Exit codes: 0 every probe stayed under ``--max-growth-gib``; 1 a probe grew past it (the cap is
not protecting you); 2 bad arguments or an unreadable file; 3 the watchdog aborted at
``--limit-gib`` (the process is killed on purpose; nothing else is harmed).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .schema import MAX_SKETCH_WORDS, make_document_sketch, schema_from_label_bank

GIB = 1024**3
SAMPLE_INTERVAL_SECONDS = 0.05
DEFAULT_LIMIT_GIB = 5.0
DEFAULT_MAX_GROWTH_GIB = 2.0
ABORT_EXIT_CODE = 3


def current_rss_bytes() -> int:
    """Resident memory of this process, on Linux and macOS."""
    if sys.platform.startswith("linux"):
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, check=True
    )
    return int(out.stdout.strip()) * 1024


class RssSampler:
    """Tracks peak RSS on a thread; optionally kills the process above a hard limit."""

    def __init__(self, limit_bytes: int | None = None):
        self.limit_bytes = limit_bytes
        self.peak = current_rss_bytes()
        self.stage = "start"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> RssSampler:  # noqa: PYI034 - typing.Self needs Python 3.11; we support 3.10
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak = max(self.peak, current_rss_bytes())

    def reset_peak(self) -> None:
        self.peak = current_rss_bytes()

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = current_rss_bytes()
            self.peak = max(self.peak, rss)
            if self.limit_bytes is not None and rss > self.limit_bytes:
                print(
                    f"WATCHDOG ABORT stage={self.stage} rss={rss / GIB:.2f}GiB "
                    f"limit={self.limit_bytes / GIB:.2f}GiB",
                    flush=True,
                )
                os._exit(ABORT_EXIT_CODE)
            time.sleep(SAMPLE_INTERVAL_SECONDS)


@dataclass
class ProbeResult:
    name: str
    document_bytes: int
    sketch_words: int
    seconds: float
    growth_bytes: int
    peak_bytes: int
    entity_types: list[str] = field(default_factory=list)
    relation_types: list[str] = field(default_factory=list)

    @property
    def growth_gib(self) -> float:
        return self.growth_bytes / GIB


def probe_document(
    extractor: Any, text: str, name: str, sampler: RssSampler | None = None
) -> ProbeResult:
    """Run schema discovery on ``text`` exactly as ``prepare_gliner_schema`` does.

    Growth is peak RSS during the probe minus RSS just before it, so the model's own footprint
    is excluded. Allocator behaviour can keep memory from one probe resident for the next, which
    only makes later probes look cheaper: probe the largest document first when ordering matters.
    """
    model_words = getattr(getattr(extractor, "config", None), "max_len", None)
    sketch_max_words = min(MAX_SKETCH_WORDS, model_words or MAX_SKETCH_WORDS)
    sketch = make_document_sketch(text, max_words=sketch_max_words)

    own_sampler = sampler is None
    sampler = sampler or RssSampler()
    if own_sampler:
        sampler.__enter__()
    try:
        sampler.stage = f"probe:{name}"
        before = current_rss_bytes()
        sampler.reset_peak()
        started = time.perf_counter()
        schema = schema_from_label_bank(extractor, sketch, threshold=0.5)
        seconds = time.perf_counter() - started
        peak = max(sampler.peak, current_rss_bytes())
    finally:
        if own_sampler:
            sampler.__exit__()

    return ProbeResult(
        name=name,
        document_bytes=len(text.encode("utf-8")),
        sketch_words=len(sketch.split()),
        seconds=seconds,
        growth_bytes=max(0, peak - before),
        peak_bytes=peak,
        entity_types=sorted(schema.entity_types),
        relation_types=sorted(schema.relation_types),
    )


def synthetic_worst_case_document(words: int = 20_000) -> str:
    sentence = "The platform team signed contract AB-1234 worth USD 5000 with Acme Corp in Berlin."
    return " ".join([sentence] * (words // len(sentence.split()) + 1))


def format_result(result: ProbeResult) -> str:
    return (
        f"{result.name}: bytes={result.document_bytes} sketch_words={result.sketch_words} "
        f"seconds={result.seconds:.1f} growth={result.growth_gib:.2f}GiB "
        f"peak={result.peak_bytes / GIB:.2f}GiB "
        f"entities={len(result.entity_types)} relations={len(result.relation_types)} "
        f"entity_types={result.entity_types}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cognee.tasks.graph.gliner_demo.memory_check",
        description="Measure GLiNER schema-discovery memory with an abort watchdog.",
    )
    parser.add_argument("paths", nargs="*", help="Text files to probe (default: synthetic)")
    parser.add_argument(
        "--limit-gib",
        type=float,
        default=DEFAULT_LIMIT_GIB,
        help=f"Abort the process above this RSS (default {DEFAULT_LIMIT_GIB}).",
    )
    parser.add_argument(
        "--max-growth-gib",
        type=float,
        default=DEFAULT_MAX_GROWTH_GIB,
        help=f"Fail if one probe adds more than this (default {DEFAULT_MAX_GROWTH_GIB}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit_gib <= 0 or args.max_growth_gib <= 0:
        print("--limit-gib and --max-growth-gib must be positive.", file=sys.stderr)
        return 2

    documents: list[tuple[str, str]] = []
    for path in args.paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                documents.append((os.path.basename(path), handle.read()))
        except OSError as error:
            print(f"Cannot read {path}: {error.strerror}", file=sys.stderr)
            return 2
    if not documents:
        documents = [("synthetic-worst-case", synthetic_worst_case_document())]

    from .extractor import load_extractor

    with RssSampler(limit_bytes=int(args.limit_gib * GIB)) as sampler:
        sampler.stage = "load-model"
        extractor = load_extractor()
        baseline = current_rss_bytes()
        print(f"model loaded: rss={baseline / GIB:.2f}GiB sketch_cap_words={MAX_SKETCH_WORDS}")

        failed = False
        for name, text in documents:
            result = probe_document(extractor, text, name, sampler)
            print(format_result(result), flush=True)
            if result.growth_gib > args.max_growth_gib:
                print(
                    f"FAIL {name}: schema discovery added {result.growth_gib:.2f}GiB "
                    f"(limit {args.max_growth_gib}GiB)",
                    flush=True,
                )
                failed = True

    print("RESULT:", "FAIL" if failed else "OK", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
