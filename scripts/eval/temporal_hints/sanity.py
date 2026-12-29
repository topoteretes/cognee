"""List the Timestamps each run made on the unlabelled sanity texts (SDK-961 items 3 and 5).

The texts have no labels, so nothing is scored: the output is for a hand check. Any
Timestamp in the two novels is wrong (they state no calendar date); in the other two, look
for years taken from quantities ("2300 feet", "1000 MW").

    python sanity.py                      # Timestamps per run and text
    python sanity.py --list cognee-512-run1     # each Timestamp with the text around it
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from score import read_jsonl

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results" / "sanity"


def main() -> None:
    args = parse_args()
    texts = {d["name"]: d["text"] for d in read_jsonl(HERE / "data" / "sanity.jsonl")}
    if args.list:
        print_timestamps(read_jsonl(RESULTS_DIR / f"{args.list}.jsonl"), texts)
    else:
        print_counts(sorted(RESULTS_DIR.glob("*.jsonl")))


def print_counts(paths: list[Path]) -> None:
    """One line per run: how many Timestamps each text got."""
    for path in paths:
        counts = Counter()
        for row in read_jsonl(path):
            counts[row["document"]] += len(set(row["timestamps"]))
        print(f"{path.stem:<22}", "  ".join(f"{name} {n}" for name, n in sorted(counts.items())))


def print_timestamps(rows: list[dict], texts: dict[str, str]) -> None:
    """Each Timestamp of a run, with the chunk text around its year."""
    for row in rows:
        chunk = texts[row["document"]][row["start"] : row["end"]]
        for name in sorted(set(row["timestamps"])):
            print(f"{row['document']:<22} {name!r:<26} {year_context(name, chunk)}")


def year_context(name: str, chunk: str) -> str:
    """The text around the first mention of the Timestamp's year in the chunk."""
    year = re.search(r"\d{4}", name)
    found = year and re.search(rf"\b0*{int(year.group())}\b", chunk)
    if not found:
        return "(year not in chunk)"
    return "…" + " ".join(chunk[max(0, found.start() - 60) : found.end() + 60].split()) + "…"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", metavar="RUN", help="a run's file name without .jsonl")
    return parser.parse_args()


if __name__ == "__main__":
    main()
