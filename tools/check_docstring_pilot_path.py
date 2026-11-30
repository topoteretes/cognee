#!/usr/bin/env python3
"""
Check that a docstring-pilot target is one of the selected files.

RES-28 deliberately scopes the docstring automation to a fixed list of files
chosen by a human (the ten pilot files, widened by RES-114 to Run 1 of the
first circle). The list lives in the markdown table of
``.agents/skills/docstring-author/pilot_files.md`` — the same file the
``docstring-author`` skill reads — so the workflow's allowlist and the agent's
instructions cannot drift apart. Any backticked path in a table row counts as selected.

Parsing the allowlist out of prose rather than keeping a second machine-readable
copy is the point: a duplicate list is a list that goes stale, and the failure
mode there is the automation editing a file nobody selected.

Rejection is reported to stdout and, when running under Actions, appended to the
step summary, because a dispatch with a bad ``path`` is a human typo and the
reason has to be visible without opening the job log.

With ``--paths`` the checker validates a comma- or whitespace-separated list of
up to 30 files the same way and emits them as a JSON array (stdout and, under
Actions, a ``targets`` output) for the workflow's matrix fan-out. One bad entry
rejects the whole list, so a run never starts on part of what was asked for.

Exit codes: 0 = path is selected, 1 = path is rejected, 2 = allowlist unreadable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import PurePosixPath

DEFAULT_ALLOWLIST = ".agents/skills/docstring-author/pilot_files.md"

# Only rows of a markdown table count, so the prose above the tables can mention
# paths (CLAUDE.md, the workflow itself) without silently widening the allowlist.
TABLE_ROW_RE = re.compile(r"^\s*\|")
BACKTICKED_RE = re.compile(r"`([^`]+)`")

# One run fans out one matrix job per file. 30 covers RES-114's Run 1 (22 new
# files) in a single dispatch while keeping a run reviewable.
MAX_PATHS = 30


def read_allowlist(allowlist_path: str) -> list[str]:
    """Selected files, in the order they appear in the allowlist's tables."""
    try:
        with open(allowlist_path, encoding="utf-8") as allowlist:
            text = allowlist.read()
    except OSError as error:
        print(f"Could not read the allowlist at {allowlist_path}: {error}", file=sys.stderr)
        raise SystemExit(2)

    selected: list[str] = []
    for line in text.splitlines():
        if not TABLE_ROW_RE.match(line):
            continue
        # The first backticked path in a row is the selected file; the reason
        # cell after it quotes symbols and other files as evidence, and must not
        # widen the allowlist.
        for candidate in BACKTICKED_RE.findall(line):
            if candidate.endswith(".py") and "/" in candidate:
                if candidate not in selected:
                    selected.append(candidate)
                break
    return selected


def normalize(path: str) -> str:
    """Repo-relative POSIX form, or "" for anything that escapes the repo.

    Dispatch inputs are free text. ``./cognee/x.py`` and ``cognee/x.py`` are the
    same file and both should pass; an absolute path or one climbing out with
    ``..`` should not resolve to a selected file by accident.
    """
    cleaned = path.strip().strip("`").replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return ""
    parts = [p for p in PurePosixPath(cleaned).parts if p not in (".",)]
    if any(p == ".." for p in parts):
        return ""
    return "/".join(parts)


def check_path(path: str, selected: list[str], allowlist: str, repo_root: str) -> str:
    """Why ``path`` may not be worked on, or "" when it is a selected file on disk."""
    candidate = normalize(path)
    if not candidate:
        return f"`{path}` is not a repo-relative path. Pass the selected files exactly as listed below."
    if candidate not in selected:
        return (
            f"`{candidate}` is not one of the files selected for the docstring pilot. "
            "The automation may not choose new files; widening the pilot means editing "
            f"`{allowlist}` in a reviewed pull request."
        )
    on_disk = os.path.join(repo_root, candidate)
    if not os.path.isfile(on_disk):
        return (
            f"`{candidate}` is on the selected list but does not exist at `{on_disk}`. It was "
            "probably moved or renamed on the branch being edited; update the allowlist."
        )
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", help="One candidate file path; emits it as the `target` output")
    parser.add_argument(
        "--paths",
        help=(
            f"Comma- or whitespace-separated candidate file paths (at most {MAX_PATHS}); "
            "emits them as a JSON array in the `targets` output"
        ),
    )
    parser.add_argument(
        "--allowlist",
        default=DEFAULT_ALLOWLIST,
        help=f"Markdown file holding the selection table (default: {DEFAULT_ALLOWLIST})",
    )
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Directory the path is resolved against when checking the file exists",
    )
    args = parser.parse_args()
    if (args.path is None) == (args.paths is None):
        parser.error("pass exactly one of --path or --paths")

    selected = read_allowlist(args.allowlist)
    if not selected:
        # An allowlist that yields no files means its tables were removed or the
        # parse broke; stop rather than run against a list it misread.
        return reject(f"The allowlist at `{args.allowlist}` yielded no selected files.", selected)

    if args.path is not None:
        error = check_path(args.path, selected, args.allowlist, args.repo_root)
        if error:
            return reject(f"{error} No pull request was created.", selected)
        candidate = normalize(args.path)
        print(f"`{candidate}` is one of the selected pilot files.")
        write_output("target", candidate)
        return 0

    requested = [p for p in re.split(r"[,\s]+", args.paths) if p]
    if not requested:
        return reject("No file paths were given.", selected)
    if len(requested) > MAX_PATHS:
        return reject(
            f"{len(requested)} files were given; one run takes at most {MAX_PATHS}. "
            "Split them across several runs.",
            selected,
        )
    # Every bad entry is reported at once, so one typo does not hide the next.
    errors = [
        e for e in (check_path(p, selected, args.allowlist, args.repo_root) for p in requested) if e
    ]
    if errors:
        return reject(
            "No pull request was created for any file:\n\n" + "\n".join(f"- {e}" for e in errors),
            selected,
        )
    # A file named twice would start two matrix jobs on the same file.
    targets = list(dict.fromkeys(normalize(p) for p in requested))
    payload = json.dumps(targets)
    print(payload)
    write_output("targets", payload)
    return 0


def reject(reason: str, selected: list[str]) -> int:
    """Report the rejection to stdout and the Actions run summary."""
    lines = [
        "### Docstring pilot — rejected, no pull request created",
        "",
        reason,
        "",
        "Selected files:",
        "",
        *(f"- `{path}`" for path in selected),
    ]
    message = "\n".join(lines)
    print(message)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write(message + "\n")
    # Workflow commands end at a newline; %0A keeps a multi-line reason in one annotation.
    print("::error::" + reason.replace("\n", "%0A"))
    return 1


def write_output(name: str, value: str) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with open(output_path, "a", encoding="utf-8") as handle:
        handle.write(f"{name}={value}\n")


if __name__ == "__main__":
    sys.exit(main())
