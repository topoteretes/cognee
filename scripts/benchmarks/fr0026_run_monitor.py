"""Watch a long cognify run on the team stack and decide: still healthy, done, or broken (FR-0026).

Every ``--interval`` seconds it reads the dataset's cognify progress over the API, the API
container's state and logs from Docker, and the LanceDB version counts on disk, then prints one
verdict line and appends one JSON record to ``--log``. It exits when the run is over:

    exit 0   DONE      the pipeline completed and no item is left pending
    exit 1   BROKEN    errored, stalled, API container down or restarted, API unreachable, or
                       the pipeline ended with items still pending

While running, a tick is ``OK`` or ``WARN`` (something to look at that does not stop the run).

BROKEN signals (any one):
  * pipeline status ERRORED (after the run was seen starting, or after the grace period)
  * stale: no ``last_progress_at`` movement and no ``add_data_points`` log activity for
    ``--stale-minutes``, or the API's own ``stalled`` flag is true
  * the container is not running, is unhealthy, was OOM-killed, or restarted since the monitor began
  * the API did not answer ``--max-api-failures`` ticks in a row while the worker is idle, or it
    has been unresponsive for more than ``--unresponsive-max-minutes``
  * pipeline COMPLETED with items still pending (the run ended incomplete)
  * degraded: the window mean store step stayed above ``--slow-ms`` (default 10 s per chunk,
    times ``--chunks-per-batch``) for
    ``--slow-ticks`` checks in a row. A run that still finishes chunks at 40 s each is not
    stale, but it is not healthy either (FR-0026, the two-hour first document).

An unresponsive API is not automatically broken: while ingest discovers files, the worker walks
the source folders synchronously, health checks fail for many minutes, and the worker's CPU time
keeps advancing. That is reported as WARN ("API busy"); an API that does not answer and whose
worker CPU stands still is BROKEN.

LanceDB versions above ``--versions-gate`` are BROKEN: compaction is not keeping up.
WARN signals: memory above ``--mem-warn-gib``, window mean store step above ``--store-warn-ms``
(the G4 bar is 2 s), or a worker kill in the logs.

The store step needs ``COGNEE_STEP_TIMING=true`` on the API container; without it the
``add_data_points`` activity and store-step figures are absent and staleness falls back to the
API's own progress fields alone.

Standard library only. The API key comes from ``COGNEE_API_KEY`` or the system keyring entry
``cognee-team`` / ``COGNEE_API_KEY`` when ``keyring`` is importable.

    python scripts/benchmarks/fr0026_run_monitor.py --dataset git-repository-prose \\
        --log run.jsonl --interval 300
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING_LINE = re.compile(r"add_data_points timing .*?total_ms=([0-9.]+)")
WORKER_KILL = re.compile(r"sigkill|killed worker", re.IGNORECASE)
TERMINAL = ("COMPLETED", "ERRORED")


def lance_version_gate_reason(versions: int, maximum: int) -> str | None:
    """Return a BROKEN reason when a store exceeds the version budget."""
    if versions > maximum:
        return f"LanceDB versions {versions} above {maximum}"
    return None


def storage_growth_ratio(values: list[float], sample_size: int = 25) -> float | None:
    """Median ratio of the latest storage calls to the earliest storage calls."""
    if len(values) < sample_size * 2:
        return None
    first = statistics.median(values[:sample_size])
    last = statistics.median(values[-sample_size:])
    if first <= 0:
        return None
    return last / first


def api_key() -> str:
    key = os.environ.get("COGNEE_API_KEY", "")
    if not key:
        try:
            import keyring

            key = keyring.get_password("cognee-team", "COGNEE_API_KEY") or ""
        except Exception:  # noqa: BLE001 - keyring is optional here
            key = ""
    if not key:
        sys.exit("No API key: set COGNEE_API_KEY or store it in the keyring (cognee-team).")
    return key


def get_json(base: str, path: str, key: str, params: dict | None = None):
    query = f"?{urlencode(params)}" if params else ""
    request = Request(base + path + query, headers={"X-Api-Key": key})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def docker(*args: str, timeout: int = 60) -> str:
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )
    return result.stdout if result.returncode == 0 else ""


def container_state(name: str) -> dict:
    raw = docker("inspect", name)
    if not raw.strip():
        return {"running": False, "health": "missing", "oom": False, "restarts": -1, "started": ""}
    state = json.loads(raw)[0]
    return {
        "running": bool(state["State"].get("Running")),
        "health": (state["State"].get("Health") or {}).get("Status", "none"),
        "oom": bool(state["State"].get("OOMKilled")),
        "restarts": state.get("RestartCount", 0),
        "started": state["State"].get("StartedAt", ""),
    }


def memory_gib(name: str) -> float | None:
    used = docker("stats", name, "--no-stream", "--format", "{{.MemUsage}}").split("/")[0].strip()
    match = re.fullmatch(r"([0-9.]+)\s*(KiB|MiB|GiB|B)", used)
    if not match:
        return None
    scale = {"B": 1 / 2**30, "KiB": 1 / 2**20, "MiB": 1 / 2**10, "GiB": 1.0}
    return round(float(match.group(1)) * scale[match.group(2)], 2)


def worker_cpu_ticks(name: str) -> int | None:
    """User + system CPU ticks of the container's gunicorn worker (None when unreadable)."""
    script = (
        'P=$(for p in /proc/[0-9]*; do c=$(tr "\\0" " " < $p/cmdline 2>/dev/null); '
        'case "$c" in *gunicorn*) basename $p;; esac; done | tail -1); '
        '[ -n "$P" ] && cut -d" " -f14,15 /proc/$P/stat'
    )
    fields = docker("exec", name, "sh", "-c", script).split()
    try:
        return int(fields[0]) + int(fields[1])
    except (IndexError, ValueError):
        return None


def window_logs(name: str, since_iso: str) -> list[str]:
    result = subprocess.run(
        ["docker", "logs", "--since", since_iso, name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # the structured logs go to stderr
        text=True,
        timeout=120,
        check=False,
    )
    return [ANSI.sub("", line) for line in result.stdout.splitlines()]


def lance_versions(container: str, db_root: str, dataset_id: str) -> int:
    """The highest version count of the dataset's tables, read in the container (FR-0036)."""
    script = (
        'for d in "$1"/*/"$2".lance.db/*.lance/_versions; do [ -d "$d" ] && ls "$d" | wc -l; done'
    )
    counts = docker("exec", container, "sh", "-c", script, "sh", db_root, dataset_id).split()
    return max(map(int, counts), default=0)


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dataset", default="git-repository-prose", help="Dataset name.")
    parser.add_argument("--container", default="cognee-team")
    parser.add_argument("--pipeline", default="cognify_pipeline")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between checks.")
    parser.add_argument("--stale-minutes", type=float, default=15.0)
    parser.add_argument("--grace-seconds", type=int, default=240)
    parser.add_argument("--max-api-failures", type=int, default=3)
    parser.add_argument(
        "--unresponsive-max-minutes",
        type=float,
        default=240.0,
        help="How long an unresponsive API with a busy worker is tolerated (file discovery).",
    )
    parser.add_argument("--busy-ticks", type=int, default=200, help="CPU ticks that count as busy.")
    parser.add_argument("--mem-warn-gib", type=float, default=10.0)
    parser.add_argument("--store-warn-ms", type=float, default=2000.0)
    parser.add_argument(
        "--storage-growth-warn",
        type=float,
        default=1.20,
        help="Warn when the median of the latest 25 add_data_points calls is above "
        "this multiple of the first 25 (FR-0031).",
    )
    parser.add_argument(
        "--slow-ms",
        type=float,
        default=10000.0,
        help="Window mean store step above this counts as a slow check.",
    )
    parser.add_argument(
        "--slow-ticks",
        type=int,
        default=3,
        help="Consecutive slow checks that turn the run BROKEN.",
    )
    parser.add_argument(
        "--chunks-per-batch",
        type=int,
        default=1,
        help=(
            "Chunks each store call carries (the run's chunks_per_batch). --store-warn-ms and "
            "--slow-ms are per chunk, so both are multiplied by this: a 16-chunk call at 15 s "
            "is 1 s per chunk, not slow."
        ),
    )
    parser.add_argument(
        "--versions-gate",
        type=int,
        default=400,
        help="Maximum LanceDB versions allowed before the run is BROKEN.",
    )
    parser.add_argument(
        "--db-root",
        default="/cognee-storage/system/databases",
        help="Database folder inside the container.",
    )
    parser.add_argument("--log", help="Append one JSON record per check to this file.")
    parser.add_argument("--once", action="store_true", help="Check once and exit (dry run).")
    args = parser.parse_args()
    if args.chunks_per_batch < 1:
        parser.error("--chunks-per-batch must be at least 1")
    args.store_warn_ms *= args.chunks_per_batch
    args.slow_ms *= args.chunks_per_batch

    base = f"http://127.0.0.1:{args.port}"
    key = api_key()
    # The API can be blocked by file discovery right after an ingest; wait for it while the
    # worker is visibly busy instead of giving up.
    ds = None
    waited = 0.0
    last_ticks: int | None = None
    while ds is None:
        try:
            datasets = get_json(base, "/api/v1/datasets", key)
            match = next((d for d in datasets if d["name"] == args.dataset), None)
            if match is None:
                sys.exit(f"Dataset {args.dataset!r} not found.")
            ds = match["id"]
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            ticks = worker_cpu_ticks(args.container)
            busy = ticks is not None and (last_ticks is None or ticks - last_ticks > 20)
            print(
                f"[{utc_now().strftime('%Y-%m-%dT%H:%M:%SZ')}] WAITING for the API "
                f"({type(exc).__name__}); worker cpu ticks={ticks} busy={busy}",
                flush=True,
            )
            last_ticks = ticks
            waited += 1.0
            if not busy or waited * 60 > args.unresponsive_max_minutes * 60:
                sys.exit("API unreachable and the worker is idle (or the wait ran out).")
            time.sleep(60)

    started_at = utc_now()
    baseline = container_state(args.container)
    prev_tick = started_at
    seen_started = False
    best_completed = -1
    prev_total: int | None = None
    adding = False  # the item count grew: files are still being stored, cognify has not begun
    flat_ticks = 0
    last_advance = started_at
    api_failures = 0
    unresponsive_since: datetime | None = None
    last_ticks = worker_cpu_ticks(args.container)
    slow_streak = 0
    store_history: list[float] = []
    ticks = 0

    while True:
        ticks += 1
        now = utc_now()
        reasons_broken: list[str] = []
        reasons_warn: list[str] = []
        record: dict = {"ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "elapsed_min": None}
        record["elapsed_min"] = round((now - started_at).total_seconds() / 60, 1)

        # --- API view -------------------------------------------------------------
        status = ""
        progress: dict = {}
        completed = pending = total = None
        stalled_flag = False
        try:
            ids = {"dataset": ds, "pipeline": args.pipeline}
            status = get_json(base, "/api/v1/datasets/status", key, ids).get(ds, "?")
            snap = get_json(base, "/api/v1/datasets/status/progress", key, ids).get(ds) or {}
            progress = snap.get("progress") or {}
            stalled_flag = bool(snap.get("stalled"))
            items = get_json(
                base, f"/api/v1/datasets/{ds}/processing-status", key, {"pipeline": args.pipeline}
            )
            total, completed, pending = items["total"], items["completed"], items["pending"]
            api_failures = 0
        except Exception as exc:  # noqa: BLE001 - any failure counts as one missed answer
            api_failures += 1
            record["api_error"] = f"{type(exc).__name__}: {exc}"[:200]
        api_failed = bool(record.get("api_error")) and api_failures > 0
        api_busy = False
        if api_failed:
            ticks = worker_cpu_ticks(args.container)
            api_busy = ticks is not None and (
                last_ticks is None or ticks - last_ticks > args.busy_ticks
            )
            record["worker_cpu_ticks"] = ticks
            last_ticks = ticks if ticks is not None else last_ticks
            unresponsive_since = unresponsive_since or now
            waiting = (now - unresponsive_since).total_seconds() / 60
            if api_busy and waiting <= args.unresponsive_max_minutes:
                reasons_warn.append(
                    f"API busy for {waiting:.0f} min (worker CPU advancing; likely file discovery)"
                )
            elif api_failures >= args.max_api_failures:
                reasons_broken.append(
                    f"API unreachable for {api_failures} checks and the worker "
                    + ("has been busy too long" if api_busy else "is idle")
                )
        else:
            unresponsive_since = None
            last_ticks = worker_cpu_ticks(args.container)

        record.update(status=status, total=total, completed=completed, pending=pending)
        record["progress"] = progress or None
        if "STARTED" in status:
            seen_started = True

        # --- container view ----------------------------------------------------------
        state = container_state(args.container)
        record["container"] = state
        if not state["running"]:
            reasons_broken.append("API container is not running")
        elif state["health"] not in ("healthy", "none") and not (api_failed and api_busy):
            reasons_broken.append(f"API container health is {state['health']}")
        if state["oom"]:
            reasons_broken.append("API container was OOM-killed")
        if state["restarts"] != baseline["restarts"] or state["started"] != baseline["started"]:
            reasons_broken.append("API container restarted since the monitor began")
        mem = memory_gib(args.container) if state["running"] else None
        record["mem_gib"] = mem
        if mem is not None and mem > args.mem_warn_gib:
            reasons_warn.append(f"memory {mem} GiB above {args.mem_warn_gib}")

        # --- log activity and store-step timing over the last window ----------------------
        lines = window_logs(args.container, prev_tick.strftime("%Y-%m-%dT%H:%M:%SZ"))
        store_ms = [float(m.group(1)) for line in lines if (m := TIMING_LINE.search(line))]
        store_history.extend(store_ms)
        kills = sum(1 for line in lines if WORKER_KILL.search(line))
        started_tasks = sum(1 for line in lines if "Coroutine task started" in line)
        record["window"] = {
            "store_calls": len(store_ms),
            "store_mean_ms": round(statistics.fmean(store_ms), 1) if store_ms else None,
            "store_max_ms": round(max(store_ms), 1) if store_ms else None,
            "tasks_started": started_tasks,
            "worker_kills": kills,
        }
        growth_ratio = storage_growth_ratio(store_history)
        record["storage_growth_ratio"] = (
            round(growth_ratio, 3) if growth_ratio is not None else None
        )
        if growth_ratio is not None and growth_ratio > args.storage_growth_warn:
            reasons_warn.append(
                f"storage cost grew to {growth_ratio:.2f}x the first 25 calls "
                "(median latest 25 / median first 25)"
            )
        if store_ms and statistics.fmean(store_ms) > args.store_warn_ms:
            reasons_warn.append(f"store step mean {statistics.fmean(store_ms):.0f} ms")
        if kills:
            reasons_warn.append(f"{kills} worker kill line(s) in the window")
        if store_ms and statistics.fmean(store_ms) > args.slow_ms:
            slow_streak += 1
        elif store_ms:
            slow_streak = 0
        record["slow_streak"] = slow_streak
        if slow_streak >= args.slow_ticks:
            reasons_broken.append(
                f"store step mean above {args.slow_ms:.0f} ms for {slow_streak} checks in a row"
            )

        versions = lance_versions(args.container, args.db_root, ds)
        record["lance_versions_max"] = versions
        version_reason = lance_version_gate_reason(versions, args.versions_gate)
        if version_reason:
            reasons_broken.append(version_reason)

        # --- staleness ---------------------------------------------------------------------
        running = "STARTED" in status or "INITIATED" in status
        last_progress = parse_iso(progress.get("last_progress_at"))
        total_grew = total is not None and prev_total is not None and total > prev_total
        if total_grew:
            adding, flat_ticks = True, 0
        elif total is not None and prev_total is not None:
            flat_ticks += 1
            if flat_ticks >= 3:
                adding = False
        if total is not None:
            prev_total = total
        record["adding_files"] = adding
        moved = (
            (completed is not None and completed > best_completed) or bool(store_ms) or total_grew
        )
        if completed is not None:
            best_completed = max(best_completed, completed)
        if last_progress and (now - last_progress) < timedelta(minutes=args.stale_minutes):
            moved = True
        if moved:
            last_advance = now
        quiet = (now - last_advance).total_seconds() / 60
        record["minutes_without_progress"] = round(quiet, 1)
        if running and stalled_flag:
            reasons_broken.append("API reports the pipeline as stalled")
        if running and quiet >= args.stale_minutes:
            reasons_broken.append(f"no progress or store activity for {quiet:.0f} minutes")

        # --- terminal states -----------------------------------------------------------------
        # A terminal status left by an earlier attempt is not this run's: until the pipeline is
        # seen starting, ignore it during the grace period and while files are still being added.
        in_grace = (now - started_at).total_seconds() < args.grace_seconds or (
            adding and not seen_started
        )
        verdict = "OK"
        done = False
        if any(term in status for term in TERMINAL) and (seen_started or not in_grace):
            if "ERRORED" in status:
                reasons_broken.append("pipeline status is ERRORED")
            elif pending:
                reasons_broken.append(f"pipeline COMPLETED with {pending} item(s) still pending")
            else:
                done = True
        elif not running and not in_grace and not any(t in status for t in TERMINAL):
            reasons_broken.append(f"unexpected pipeline status {status!r}")

        if reasons_broken:
            verdict = "BROKEN"
        elif done:
            verdict = "DONE"
        elif reasons_warn:
            verdict = "WARN"
        record["verdict"] = verdict
        record["reasons"] = reasons_broken + reasons_warn

        summary = (
            f"[{record['ts']} +{record['elapsed_min']}m] {verdict} status={status or '?'} "
            f"items={completed}/{total} mem={mem}GiB versions={versions} "
            f"store_mean={record['window']['store_mean_ms']}ms "
            f"quiet={record['minutes_without_progress']}m"
        )
        if record["reasons"]:
            summary += " | " + "; ".join(record["reasons"])
        print(summary, flush=True)
        if args.log:
            with open(args.log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

        if verdict in ("DONE", "BROKEN") or args.once:
            return 1 if verdict == "BROKEN" else 0
        prev_tick = now
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
