"""FR-0026 experiment 0: what makes LanceDBAdapter.create_data_points slow as a table grows.

Grows one LanceDB table through the real ``LanceDBAdapter.create_data_points`` (local mode) in
fixed-size writes and, per call, times the three parts of the store step separately:

* lookup     - the ``belongs_to_set`` prefetch (``query().where("id IN (...)")``)
* merge      - ``merge_insert("id")`` (the upsert)
* lock wait  - acquiring ``VECTOR_DB_LOCK`` (about zero here: one writer, no contention)

Variants (``--variants``, comma separated):

* ``plain``       today's behaviour: no compaction, no index
* ``optK``        ``table.optimize()`` after every K writes (compaction, 7-day version retention)
* ``pruneK``      ``optK`` plus ``cleanup_older_than=0`` (upper bound of what pruning can gain;
                  the production window would be about 1 hour, G7)
* ``idx+optK``    a BTree index on ``id`` (built after the first write) plus ``optK``
* ``idx``         the index only, never optimized (rows written after it stay unindexed)

Each (variant, write size) runs in its own process so peak RSS is per run. Output is a table on
stdout and, with ``--out``, a JSON file. It writes only to a temporary directory and uses
synthetic rows and a mock embedder: no network, no LLM, no Docker, no cognee databases.

Limits, so the numbers are not oversold: local mode only (the stack runs LanceDB in a subprocess,
which adds a constant IPC cost per call but not growth); one table (the stack has six); one
writer; a mock 384-wide embedder. It answers "does the cost grow with the table, and which lever
flattens it", not "what is the end-to-end rate".

Usage::

    uv run python scripts/benchmarks/lancedb_store_bench.py --rows 30000 --write-sizes 1,8,32
    uv run python scripts/benchmarks/lancedb_store_bench.py --rows 3000 --checkpoints 500,1000,3000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

VECTOR_DIM = 384  # the fastembed default (BAAI/bge-small-en-v1.5)
UPSERT_FRACTION = 0.3  # share of each write that re-upserts an existing id (entities, edge types)
VARIANT_RE = re.compile(r"^(?:(idx)\+)?(?:(opt|prune)(\d+))?$")


class _MockEmbedder:
    """Fixed-width deterministic embedder; no model, no network."""

    def __init__(self, dim: int = VECTOR_DIM):
        self.dim = dim
        self.tokenizer = None

    async def embed_text(self, texts):
        return [[(hash(t) % 97) / 97.0] * self.dim for t in texts]

    def get_vector_size(self) -> int:
        return self.dim

    def get_dimensions(self) -> int:
        return self.dim

    @property
    def model(self) -> str:
        return "mock-bench"


class _Recorder:
    def __init__(self):
        self.lookup = 0.0
        self.merge = 0.0
        self.lock = 0.0

    def reset(self):
        self.lookup = self.merge = self.lock = 0.0


class _TimedLock:
    """Wraps the adapter's asyncio.Lock and times acquisition."""

    def __init__(self, inner, rec: _Recorder):
        self._inner, self._rec = inner, rec

    async def __aenter__(self):
        start = time.perf_counter()
        await self._inner.acquire()
        self._rec.lock += time.perf_counter() - start

    async def __aexit__(self, *exc):
        self._inner.release()


class _TimedQuery:
    def __init__(self, inner, rec):
        self._inner, self._rec = inner, rec

    def where(self, *args, **kwargs):
        self._inner = self._inner.where(*args, **kwargs)
        return self

    async def to_list(self):
        start = time.perf_counter()
        try:
            return await self._inner.to_list()
        finally:
            self._rec.lookup += time.perf_counter() - start


class _TimedMerge:
    def __init__(self, inner, rec):
        self._inner, self._rec = inner, rec

    def when_matched_update_all(self, *a, **k):
        self._inner = self._inner.when_matched_update_all(*a, **k)
        return self

    def when_not_matched_insert_all(self, *a, **k):
        self._inner = self._inner.when_not_matched_insert_all(*a, **k)
        return self

    async def execute(self, data):
        start = time.perf_counter()
        try:
            return await self._inner.execute(data)
        finally:
            self._rec.merge += time.perf_counter() - start


class _TimedTable:
    def __init__(self, inner, rec):
        self._inner, self._rec = inner, rec

    def query(self):
        return _TimedQuery(self._inner.query(), self._rec)

    def merge_insert(self, on):
        return _TimedMerge(self._inner.merge_insert(on), self._rec)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def _count_files(table_dir: Path) -> dict[str, int]:
    def count(sub: str) -> int:
        path = table_dir / sub
        return sum(1 for _ in path.iterdir()) if path.is_dir() else 0

    return {"data_files": count("data"), "versions": count("_versions")}


async def run_one(variant: str, write_size: int, rows: int, checkpoints: list[int], window: int):
    from cognee.infrastructure.databases.vector.lancedb.LanceDBAdapter import LanceDBAdapter
    from cognee.infrastructure.engine import DataPoint

    match = VARIANT_RE.match(variant) if variant != "plain" else None
    if variant != "plain" and not match:
        raise SystemExit(f"unknown variant {variant!r}")
    use_index = bool(match and match.group(1))
    kind = match.group(2) if match else None
    every = int(match.group(3)) if match and match.group(3) else 0

    class BenchPoint(DataPoint):
        text: str
        metadata: dict = {"index_fields": ["text"]}

    rng = random.Random(1234)  # same id/upsert pattern for every variant
    table_name = "BenchPoint_text"
    rec = _Recorder()
    per_call: list[dict] = []
    optimize_seconds = 0.0
    optimize_calls = 0
    index_build_seconds = 0.0
    results: list[dict] = []
    seen_ids: list = []

    with tempfile.TemporaryDirectory(prefix="fr0026-bench-") as tmp:
        adapter = LanceDBAdapter(
            url=str(Path(tmp) / "lance"), api_key=None, embedding_engine=_MockEmbedder()
        )
        adapter.VECTOR_DB_LOCK = _TimedLock(adapter.VECTOR_DB_LOCK, rec)
        real_get_collection = adapter.get_collection

        async def timed_get_collection(name):
            return _TimedTable(await real_get_collection(name), rec)

        adapter.get_collection = timed_get_collection
        await adapter.create_collection(table_name, BenchPoint)

        written = 0
        calls = 0
        next_checkpoint = iter(sorted(checkpoints))
        target = next(next_checkpoint, None)
        while written < rows:
            batch = []
            new_rows = 0
            for _ in range(write_size):
                if seen_ids and rng.random() < UPSERT_FRACTION:
                    point = BenchPoint(
                        id=rng.choice(seen_ids), text=f"upsert {calls} {rng.random()}"
                    )
                else:
                    point = BenchPoint(text=f"chunk {written + new_rows} {rng.random()}")
                    seen_ids.append(point.id)
                    new_rows += 1
                batch.append(point)
            rec.reset()
            start = time.perf_counter()
            await adapter.create_data_points(table_name, batch)
            total = time.perf_counter() - start
            per_call.append(
                {"total": total, "lookup": rec.lookup, "merge": rec.merge, "lock": rec.lock}
            )
            calls += 1
            written += new_rows

            table = await real_get_collection(table_name)
            if use_index and calls == 1:
                from lancedb.index import BTree

                t0 = time.perf_counter()
                await table.create_index("id", config=BTree())
                index_build_seconds += time.perf_counter() - t0
            if every and calls % every == 0:
                t0 = time.perf_counter()
                if kind == "prune":
                    await table.optimize(cleanup_older_than=timedelta(0))
                else:
                    await table.optimize()
                optimize_seconds += time.perf_counter() - t0
                optimize_calls += 1

            if target is not None and written >= target:
                tail = per_call[-window:]
                row = {
                    "rows": written,
                    "calls": calls,
                    "lookup_ms": 1000 * statistics.median(c["lookup"] for c in tail),
                    "merge_ms": 1000 * statistics.median(c["merge"] for c in tail),
                    "lock_ms": 1000 * statistics.median(c["lock"] for c in tail),
                    "call_ms": 1000 * statistics.median(c["total"] for c in tail),
                    "amortized_ms": 1000
                    * (sum(c["total"] for c in per_call) + optimize_seconds + index_build_seconds)
                    / calls,
                    "peak_rss_mib": _peak_rss_mib(),
                }
                results.append(row)
                print(json.dumps({"variant": variant, "write_size": write_size, **row}), flush=True)
                target = next(next_checkpoint, None)

        files = _count_files(Path(tmp) / "lance" / f"{table_name}.lance")
        stats = await (await real_get_collection(table_name)).stats()
        frag = stats["fragment_stats"] if isinstance(stats, dict) else stats.fragment_stats
        files["live_fragments"] = (
            frag["num_fragments"] if isinstance(frag, dict) else frag.num_fragments
        )
        await adapter.close()

    summary = {
        "variant": variant,
        "write_size": write_size,
        "checkpoints": results,
        "optimize_calls": optimize_calls,
        "optimize_seconds": optimize_seconds,
        "index_build_seconds": index_build_seconds,
        **files,
    }
    print("RESULT " + json.dumps(summary), flush=True)


def orchestrate(args) -> None:
    all_results = []
    for write_size in [int(x) for x in args.write_sizes.split(",")]:
        for variant in args.variants.split(","):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--child",
                "--variants",
                variant,
                "--write-sizes",
                str(write_size),
                "--rows",
                str(args.rows),
                "--checkpoints",
                args.checkpoints,
                "--window",
                str(args.window),
            ]
            print(f"== variant={variant} write_size={write_size}", flush=True)
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(proc.stderr[-2000:], file=sys.stderr)
                all_results.append(
                    {"variant": variant, "write_size": write_size, "error": proc.returncode}
                )
                continue
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT "):
                    all_results.append(json.loads(line[len("RESULT ") :]))

    print_table(all_results)
    if args.out:
        Path(args.out).write_text(json.dumps(all_results, indent=2))
        print(f"\nwrote {args.out}")


def print_table(results: list[dict]) -> None:
    print(
        "\nvariant      write  rows    lookup_ms  merge_ms  call_ms  amortized_ms  "
        "peak_rss_MiB  files  versions  live_frags"
    )
    for r in results:
        if "error" in r:
            print(f"{r['variant']:<12} {r['write_size']:<5}  FAILED (exit {r['error']})")
            continue
        for cp in r["checkpoints"]:
            print(
                f"{r['variant']:<12} {r['write_size']:<5}  {cp['rows']:<7} "
                f"{cp['lookup_ms']:<10.1f} {cp['merge_ms']:<9.1f} {cp['call_ms']:<8.1f} "
                f"{cp['amortized_ms']:<13.1f} {cp['peak_rss_mib']:<13.0f} "
                f"{r['data_files']:<6} {r['versions']:<9} {r['live_fragments']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=int, default=30000, help="new rows to write per run")
    parser.add_argument("--write-sizes", default="1,8,32", help="rows per create_data_points call")
    parser.add_argument(
        "--variants", default="plain,opt20,opt100,prune20,idx,idx+opt20", help="see module doc"
    )
    parser.add_argument("--checkpoints", default="1000,10000,30000", help="row counts to report")
    parser.add_argument("--window", type=int, default=100, help="calls per median window")
    parser.add_argument("--out", help="write all results as JSON to this path")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        asyncio.run(
            run_one(
                args.variants,
                int(args.write_sizes),
                args.rows,
                [int(x) for x in args.checkpoints.split(",")],
                args.window,
            )
        )
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
