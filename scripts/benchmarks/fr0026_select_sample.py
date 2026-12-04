"""Select the FR-0026 stack-run sample (G3) and copy it into a new dataset.

``report`` plus 49 other documents of a source dataset, drawn across size bands (terciles of
``dataSize``) with a fixed random seed. The script reads the source dataset's data rows over
the API, prints the selection as JSON, and with ``--add`` posts the chosen files' original
``/sources/<n>/...`` paths to ``POST /api/v1/add`` as a new dataset. It never touches the
source dataset and never runs cognify.

Standard library only (the API key comes from ``COGNEE_API_KEY`` or the system keyring entry
``cognee-team`` / ``COGNEE_API_KEY`` when ``keyring`` is importable).

    python scripts/benchmarks/fr0026_select_sample.py --out sample.json
    python scripts/benchmarks/fr0026_select_sample.py --add --target fr0026-sample
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from urllib.parse import quote, unquote, urlencode
from urllib.request import Request, urlopen

DEFAULT_SEED = 20261127
DEFAULT_SOURCE = "git-repository-prose"
DEFAULT_TARGET = "fr0026-sample"
PAGE = 1000


def _api_key() -> str:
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


def _get(base: str, path: str, key: str):
    request = Request(base + path, headers={"X-Api-Key": key})
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_rows(base: str, key: str, dataset_id: str) -> list[dict]:
    rows: list[dict] = []
    while True:
        query = urlencode({"limit": PAGE, "offset": len(rows)})
        page = _get(base, f"/api/v1/datasets/{dataset_id}/data?{query}", key)
        rows.extend(page)
        if len(page) < PAGE:
            return rows


def source_uri(row: dict) -> str | None:
    meta = (row.get("externalMetadata") or {}).get("_cognee") or {}
    return meta.get("source_uri")


def readable_in_container(container: str, paths: list[str]) -> set[str]:
    """Paths that exist as files inside the container (sources get removed after ingestion)."""
    script = 'while IFS= read -r p; do [ -f "$p" ] && printf "%s\\n" "$p"; done'
    result = subprocess.run(
        ["docker", "exec", "-i", container, "sh", "-c", script],
        input="\n".join(paths) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return set(result.stdout.splitlines())


def select(
    rows: list[dict], seed: int, count: int, anchor_name: str, container: str | None
) -> dict:
    usable = [r for r in rows if r.get("dataSize") and source_uri(r)]
    if container:
        present = readable_in_container(container, [container_path(source_uri(r)) for r in usable])
        usable = [r for r in usable if container_path(source_uri(r)) in present]
    # The anchor is the largest document called `anchor_name` (981 chunks in the incident).
    anchors = sorted(
        (r for r in usable if r["name"] == anchor_name), key=lambda r: r["dataSize"], reverse=True
    )
    if not anchors:
        sys.exit(f"No document named {anchor_name!r} with a source path.")
    anchor = anchors[0]

    pool = sorted((r for r in usable if r["id"] != anchor["id"]), key=lambda r: r["dataSize"])
    third = len(pool) // 3
    bands = {"small": pool[:third], "medium": pool[third : 2 * third], "large": pool[2 * third :]}

    rng = random.Random(seed)
    base, extra = divmod(count, len(bands))
    chosen: list[tuple[str, dict]] = []
    for index, (band, members) in enumerate(bands.items()):
        take = base + (1 if index < extra else 0)
        chosen.extend((band, row) for row in rng.sample(members, take))

    def entry(band: str, row: dict) -> dict:
        return {
            "band": band,
            "id": row["id"],
            "name": row["name"],
            "bytes": row["dataSize"],
            "source_uri": source_uri(row),
        }

    return {
        "seed": seed,
        "anchor": entry("anchor", anchor),
        "band_bounds_bytes": {
            band: [members[0]["dataSize"], members[-1]["dataSize"]]
            for band, members in bands.items()
        },
        "documents": [entry(band, row) for band, row in chosen],
    }


def container_path(uri: str) -> str:
    return unquote(uri.removeprefix("file://"))


def add_to_dataset(base: str, key: str, target: str, paths: list[str]) -> dict:
    fields = [("raw_data", path) for path in paths] + [("datasetName", target)]
    request = Request(
        base + "/api/v1/add",
        data=urlencode(fields).encode("utf-8"),
        method="POST",
        headers={"X-Api-Key": key, "Content-Type": "application/x-www-form-urlencoded"},
    )
    with urlopen(request, timeout=900) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="Source dataset name.")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="New dataset name (--add).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=49, help="Documents besides the anchor.")
    parser.add_argument("--anchor", default="report", help="Name of the anchor document.")
    parser.add_argument(
        "--container",
        default="cognee-team",
        help="Container whose /sources mounts must contain each file ('' skips the check).",
    )
    parser.add_argument("--out", help="Write the selection JSON here.")
    parser.add_argument("--add", action="store_true", help="Post the sample to --target.")
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    key = _api_key()
    datasets = _get(base, "/api/v1/datasets", key)
    source = next((d for d in datasets if d["name"] == args.source), None)
    if source is None:
        sys.exit(f"Source dataset {args.source!r} not found.")
    if any(d["name"] == args.target for d in datasets) and args.add:
        sys.exit(f"Target dataset {args.target!r} already exists; refusing to add to it.")

    selection = select(
        fetch_rows(base, key, source["id"]),
        args.seed,
        args.count,
        args.anchor,
        args.container or None,
    )
    selection["source_dataset"] = {"name": source["name"], "id": source["id"]}
    text = json.dumps(selection, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text)

    if args.add:
        paths = [container_path(selection["anchor"]["source_uri"])] + [
            container_path(doc["source_uri"]) for doc in selection["documents"]
        ]
        result = add_to_dataset(base, key, args.target, paths)
        print(json.dumps({"added": len(paths), "target": args.target, "result": result}, indent=2))


if __name__ == "__main__":
    main()
