"""Score benchmark runs against the labelled dates (SDK-961).

For every results file, compares each chunk's Timestamp names with the labelled
dates inside that chunk, by value at day precision or coarser, and prints:
precision (returned dates that are labelled), found (labelled dates returned),
and found among year-less dates (labelled dates whose text states no year, the
ones that need context from earlier chunks).

Labels are taken as corrected by ``corrections.json``: hand-reviewed fixes of
wrong values, labels where either of several dates is right, and labels that
are ignored because no fact can happen on them (names, citations, comparison
baselines, planned or predicted dates).

A season, quarter or half label (``1918-SU``) accepts its year, the closest a
Timestamp can come. BC years and decades are not counted as dates to find, and a
Timestamp made for one is wrong: no Timestamp can state them.
"""

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
YEAR = re.compile(r"\b\d{4}\b")
CALENDAR_DATE = re.compile(r"(\d{4}(?:-\d{2}(?:-\d{2})?)?)(?:[T ]\S*)?")
# A season, quarter or half of a year: no Timestamp can say more than its year.
YEAR_PART = re.compile(r"(\d{4})-(?:SU|SP|FA|WI|Q\d|H\d)")


def main() -> None:
    # Keyed by corpus too: translated corpora reuse their documents' names.
    documents = {(d["corpus"], d["name"]): d for d in read_jsonl(HERE / "data" / "documents.jsonl")}
    apply_corrections(
        documents, json.loads((HERE / "corrections.json").read_text(encoding="utf-8"))
    )
    print(HEADER)
    for path in sorted((HERE / "results").glob("*.jsonl")):
        rows = read_jsonl(path)
        for corpus in ["all", *sorted({row["corpus"] for row in rows})]:
            counts = Counter()
            for row in rows:
                if corpus in ("all", row["corpus"]):
                    count_chunk(counts, row, documents[(row["corpus"], row["document"])])
            print(format_line(path.stem, corpus, counts))


def apply_corrections(documents: dict, corrections: dict[str, list[dict]]) -> None:
    """Set each corrected label's accepted ``values`` (none: the label is ignored).

    ``corrections`` maps a corpus to its hand-reviewed fixes.
    """
    for corpus, fix in ((c, f) for c, fixes in corrections.items() for f in fixes):
        document = documents[(corpus, fix["document"])]
        if fix.get("add"):
            add_label(document, fix)
            continue
        labels = [
            label
            for label in document["dates"]
            if label["start"] == fix["start"]
            and document["text"][label["start"] : label["end"]] == fix["surface"]
        ]
        if not labels:
            raise ValueError(f"no label {fix['surface']!r} at {fix['document']}@{fix['start']}")
        for label in labels:
            label["values"] = fix["values"]


def add_label(document: dict, fix: dict) -> None:
    """Add a label the annotators missed, after checking its text is where ``fix`` says."""
    end = fix["start"] + len(fix["surface"])
    if document["text"][fix["start"] : end] != fix["surface"]:
        raise ValueError(f"no text {fix['surface']!r} at {fix['document']}@{fix['start']}")
    label = {"start": fix["start"], "end": end, "type": "DATE", "value": fix["values"][0]}
    document["dates"].append(label | {"values": fix["values"]})


def count_chunk(counts: Counter, row: dict, document: dict) -> None:
    """Add one chunk's returned and labelled dates to ``counts``."""
    returned = {date for name in row["timestamps"] for date in timestamp_dates(name)}
    labelled = chunk_labels(document, row["start"], row["end"])
    counts["returned"] += len(returned)
    counts["correct"] += len(returned & set().union(*(accepted for accepted, _ in labelled)))
    for accepted, yearless in labelled:
        found = bool(accepted & returned)
        counts["labelled"] += 1
        counts["found"] += found
        counts["yearless"] += yearless
        counts["yearless_found"] += yearless and found


def chunk_labels(document: dict, start: int, end: int) -> set[tuple[frozenset[str], bool]]:
    """(accepted dates, year-less?) of each scorable label that starts inside the chunk.

    A corrected label accepts its ``values`` (several when either is right, none
    when it is ignored); any other label accepts its own value.
    """
    labels = set()
    for label in document["dates"]:
        date = label_date(label["value"])
        accepted = frozenset(label.get("values", [date] if date else []))
        if start <= label["start"] < end and label["type"] in ("DATE", "TIME") and accepted:
            surface = document["text"][label["start"] : label["end"]]
            labels.add((accepted, not YEAR.search(surface)))
    return labels


def label_date(value: str) -> str | None:
    """A label's scorable date: its calendar date, or the year of a season, quarter or half."""
    if match := YEAR_PART.fullmatch(value):
        return match.group(1)
    return date_part(value)


def timestamp_dates(name: str) -> list[str]:
    """The calendar dates a Timestamp name holds: one, or a period's two ends."""
    return [date for part in name.split("/") if (date := date_part(part.strip()))]


def date_part(value: str) -> str | None:
    """``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD`` of a value, without its time of day."""
    match = CALENDAR_DATE.fullmatch(value)
    return match.group(1) if match else None


HEADER = f"{'run':<22} {'corpus':<9} {'precision':>9} {'found':>7} {'yearless':>8}   counts"


def format_line(run: str, corpus: str, counts: Counter) -> str:
    def share(part: str, whole: str) -> str:
        return f"{counts[part] / counts[whole]:.1%}" if counts[whole] else "-"

    shares = f"{share('correct', 'returned'):>9} {share('found', 'labelled'):>7} {share('yearless_found', 'yearless'):>8}"
    wrong = counts["returned"] - counts["correct"]
    totals = (
        f"returned {counts['returned']} (correct {counts['correct']}, wrong {wrong}), "
        f"found {counts['found']}/{counts['labelled']}, "
        f"year-less {counts['yearless_found']}/{counts['yearless']}"
    )
    return f"{run:<22} {corpus:<9} {shares}   {totals}"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


if __name__ == "__main__":
    main()
