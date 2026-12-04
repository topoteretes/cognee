"""Show per-document progress for a dataset's indexing and cognify pipelines.

Read-only: GETs /datasets and /datasets/{id}/processing-status only. The API key is read from the
keyring inside this process and never printed.

    uv run --with keyring python progress.py                      # one look
    uv run --with keyring python progress.py --watch 60           # repeat, with rate and ETA
    uv run --with keyring python progress.py --dataset other-name
"""

import argparse
import json
import sys
import time
import urllib.request

import keyring

BASE = "http://127.0.0.1:8000"
PIPELINES = ("indexing_pipeline", "cognify_pipeline")


def get(path, key):
    req = urllib.request.Request(BASE + path, headers={"X-Api-Key": key})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="git-repository-prose")
    ap.add_argument("--watch", type=int, metavar="SECONDS", help="Repeat every N seconds.")
    args = ap.parse_args()

    key = keyring.get_password("cognee-team", "COGNEE_API_KEY")
    if not key:
        sys.exit("COGNEE_API_KEY is not in the keyring (service cognee-team).")

    datasets = {d["name"]: d["id"] for d in get("/api/v1/datasets", key)}
    if args.dataset not in datasets:
        sys.exit(f"dataset {args.dataset!r} not found. Known: {', '.join(sorted(datasets))}")
    ds = datasets[args.dataset]

    first = {}
    t0 = time.time()
    while True:
        line = [time.strftime("%H:%M:%S")]
        for p in PIPELINES:
            try:
                d = get(f"/api/v1/datasets/{ds}/processing-status?pipeline={p}", key)
            except Exception as exc:  # noqa: BLE001 - report and keep watching
                line.append(f"{p.split('_')[0]}: {type(exc).__name__}")
                continue
            done, total = d["completed"], d["total"]
            pending = d.get("pending", total - done)
            pct = 100.0 * done / total if total else 0.0
            part = f"{p.split('_')[0]:8} {done:5}/{total} ({pct:5.1f}%) left {pending:5}"
            # rate and ETA once we have two readings of the same pipeline
            if p in first:
                d0, when = first[p]
                mins = (time.time() - when) / 60
                moved = done - d0
                if mins > 0 and moved > 0:
                    rate = moved / mins
                    eta = pending / rate
                    part += f" | {rate:5.2f}/min ETA {eta / 60:4.1f}h"
            else:
                first[p] = (done, time.time())
            line.append(part)
        print("  ".join(line), flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)


main()
