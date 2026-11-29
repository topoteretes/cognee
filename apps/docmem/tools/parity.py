"""Compare two docmem installations on one corpus: index it with each, re-index it (nothing may change),
then retrieve the top-k passages for every question with each, and report how far the two agree. A second
phase edits the corpus (a paragraph inserted at the top of one file, one paragraph changed in another, one
file deleted), re-indexes with --prune and compares again.

    python tools/parity.py --ref PYTHON[:PYTHONPATH] --new PYTHON[:PYTHONPATH] \\
        --corpus docs/ --questions questions.txt --out parity/

Each side is a Python interpreter, optionally with a PYTHONPATH that selects its docmem (for example a git
worktree of an older version). Hits are compared by (file, byte offset, length), so the two sides may
number their nodes differently. No LLM is called. Written for the move from cognee to docmem's own store;
it compares any two versions that keep the stream format and ``ask.retrieve``.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def child(db: Path, questions: list[str], k: int) -> None:
    """In a side's interpreter: retrieve for every question and print one JSON list."""
    import asyncio

    from docmem import ask, store

    store.configure(db)

    async def go():
        out = []
        for q in questions:
            hits, _ = await ask.retrieve(q, k)
            out.append(
                [
                    {
                        "uri": h["uri"],
                        "offset": h["offset"],
                        "length": h["length"],
                        "path": h["path"],
                        "distance": h["distance"],
                    }
                    for h in hits
                ]
            )
        return out

    print(json.dumps(asyncio.run(go())))


def side(spec: str):
    python, _, pythonpath = spec.partition(":")
    env = dict(os.environ)
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [pythonpath, env.get("PYTHONPATH")]))
    return python, env


def run(python, env, args, stdin=None, cwd=None) -> str:
    p = subprocess.run(
        [python, *args], input=stdin, capture_output=True, text=True, env=env, cwd=cwd, check=False
    )
    if p.returncode != 0:
        raise SystemExit(
            f"parity: {' '.join(args[:3])} failed ({p.returncode}):\n{p.stderr[-3000:]}"
        )
    return p.stdout


def last_json(text: str) -> dict:
    return json.loads([ln for ln in text.splitlines() if ln.startswith("{")][-1])


def build(name: str, spec: str, a, edited: bool = False) -> dict:
    """Index the corpus with one side (twice, the first time), then retrieve; returns its timings, stats and
    hits. With ``edited``, re-index the side's existing index with --prune instead."""
    python, env = side(spec)
    db = a.out / name / "kb"
    if db.exists() != edited:
        raise SystemExit(f"parity: {db} {'is missing' if edited else 'exists; use a new --out'}")
    cwd = str(a.out)  # not the repository root, whose packages would shadow the side's own
    t = time.time()
    stream = run(python, env, ["-m", "docmem", "scan", str(a.corpus)], cwd=cwd)
    index = ["-m", "docmem", "index", "--db", str(db)] + (["--prune"] if edited else [])
    first = last_json(run(python, env, index, stream, cwd))
    t_index = time.time() - t
    again = last_json(run(python, env, index, stream, cwd))
    stats = json.loads(run(python, env, ["-m", "docmem", "stats", "--db", str(db)], cwd=cwd))
    t = time.time()
    hits = json.loads(
        run(
            python,
            env,
            [
                str(Path(__file__).resolve()),
                "--child",
                "--db",
                str(db),
                "--questions",
                str(a.questions),
                "--k",
                str(a.k),
            ],
            cwd=cwd,
        )
    )
    return {
        "index_seconds": round(t_index, 1),
        "retrieve_seconds": round(time.time() - t, 1),
        "first_index": first,
        "second_index": again,
        "stats": stats,
        "hits": hits,
    }


UPDATE_COUNTS = (
    "docs_new",
    "docs_changed",
    "docs_unchanged",
    "docs_removed",
    "passages_embedded",
    "passages_kept",
    "nodes_deleted",
)


def edit_corpus(corpus: Path) -> dict:
    """The phase-two edits, applied in place; returns what was done."""
    files = sorted(corpus.rglob("*.md"))
    if len(files) < 3:
        raise SystemExit("parity: the edit phase needs a corpus of at least 3 Markdown files")
    top, changed, gone = files[0], files[1], files[-1]
    text = top.read_text(encoding="utf-8")
    head, _, rest = text.partition("\n")
    top.write_text(
        f"{head}\n\nA paragraph added at the top shifts every offset after it.\n{rest}",
        encoding="utf-8",
    )
    paras = changed.read_text(encoding="utf-8").split("\n\n")
    i = max(range(len(paras)), key=lambda j: len(paras[j]))
    paras[i] = paras[i] + " This sentence was added by the parity edit."
    changed.write_text("\n\n".join(paras), encoding="utf-8")
    gone.unlink()
    return {"shifted": top.name, "changed": changed.name, "deleted": gone.name}


def key(h: dict) -> tuple:
    return h["uri"], h["offset"], h["length"]


def compare(ref: dict, new: dict, questions: list[str], k: int) -> dict:
    counts = {
        t: (ref["stats"].get(t), new["stats"].get(t))
        for t in ("DocFile", "DocSection", "DocPassage")
    }
    rows, same_top1, same_order, jac, ddiff = [], 0, 0, [], 0.0
    for q, rh, nh in zip(questions, ref["hits"], new["hits"]):
        rk, nk = [key(h) for h in rh], [key(h) for h in nh]
        same_top1 += bool(rk and nk and rk[0] == nk[0])
        same_order += rk == nk
        union = set(rk) | set(nk)
        jac.append(len(set(rk) & set(nk)) / len(union) if union else 1.0)
        rd = {key(h): h["distance"] for h in rh}
        for h in nh:
            if key(h) in rd:
                ddiff = max(ddiff, abs(h["distance"] - rd[key(h)]))
        if rk != nk:
            rows.append(
                {"question": q, "ref": [h["path"] for h in rh], "new": [h["path"] for h in nh]}
            )
    n = len(questions)
    return {
        "questions": n,
        "k": k,
        "node_counts_equal": all(r == x for r, x in counts.values()),
        "node_counts": counts,
        "reindex_unchanged": {
            "ref": ref["second_index"].get("docs_unchanged"),
            "new": new["second_index"].get("docs_unchanged"),
            "docs": ref["stats"].get("DocFile"),
        },
        "same_top1": same_top1,
        "same_order": same_order,
        "mean_jaccard_at_k": round(sum(jac) / n, 4) if n else None,
        "max_distance_diff": round(ddiff, 6),
        "seconds": {
            s: {"index": d["index_seconds"], "retrieve": d["retrieve_seconds"]}
            for s, d in (("ref", ref), ("new", new))
        },
        "differences": rows,
    }


def read_questions(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(json.loads(line)["question"] if line.startswith("{") else line)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ref", help="reference side: PYTHON[:PYTHONPATH]")
    ap.add_argument("--new", help="side under test: PYTHON[:PYTHONPATH]")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="one question per line, or JSONL with 'question'",
    )
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--db", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    questions = read_questions(a.questions)
    if a.child:
        return child(a.db, questions, a.k)
    if not (a.ref and a.new and a.corpus and a.out):
        ap.error("--ref, --new, --corpus and --out are required")
    a.corpus, a.questions, a.out = a.corpus.resolve(), a.questions.resolve(), a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    import shutil

    # one copy of the corpus, read by both sides and edited between the phases
    work = a.out / "corpus"
    shutil.copytree(a.corpus, work)
    a.corpus = work
    ref, new = build("ref", a.ref, a), build("new", a.new, a)
    report = compare(ref, new, questions, a.k)
    edits = edit_corpus(work)
    ref2, new2 = build("ref", a.ref, a, edited=True), build("new", a.new, a, edited=True)
    report["after_edit"] = compare(ref2, new2, questions, a.k)
    report["after_edit"]["edits"] = edits
    report["after_edit"]["update_counts"] = {
        c: (ref2["first_index"].get(c, 0), new2["first_index"].get(c, 0)) for c in UPDATE_COUNTS
    }
    report["after_edit"]["update_counts_equal"] = all(
        r == n for r, n in report["after_edit"]["update_counts"].values()
    )
    (a.out / "parity.json").write_text(
        json.dumps(
            {"report": report, "ref": ref, "new": new, "ref_edited": ref2, "new_edited": new2},
            indent=1,
        )
    )
    short = {k_: v for k_, v in report.items() if k_ not in ("differences", "after_edit")}
    short["after_edit"] = {k_: v for k_, v in report["after_edit"].items() if k_ != "differences"}
    print(json.dumps(short, indent=1))
    print(
        f"{len(report['differences'])} / {len(report['after_edit']['differences'])} questions with a different "
        f"top-{a.k} order before / after the edit; details in {a.out / 'parity.json'}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
