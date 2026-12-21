#!/usr/bin/env python3
"""
Check the files a docstring-pilot dispatch names before either pass runs.

The person dispatching the workflow chooses the files. This check only makes
sure each one is a Python file inside the tree being edited, so a typo or a
path that escapes the repository fails in seconds instead of after an agent
run. The bot's pull requests are drafts that a human reviews before merging;
that review, not this check, decides what lands.

Rejection is reported to stdout and, when running under Actions, appended to the
step summary, because a dispatch with a bad ``path`` is a human typo and the
reason has to be visible without opening the job log.

``--path`` checks one file and emits it as the ``target`` output. ``--paths``
checks a comma- or whitespace-separated list of up to 30 files and emits them as
a JSON array (stdout and, under Actions, a ``targets`` output) for the
workflow's matrix fan-out. One bad entry rejects the whole list, so a run never
starts on part of what was asked for.

Exit codes: 0 = accepted, 1 = rejected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import PurePosixPath

# One run fans out one matrix job per file. 30 covers RES-114's Run 1 (22 files)
# in a single dispatch while keeping a run reviewable.
MAX_PATHS = 30


def normalize(path: str) -> str:
    """Repo-relative POSIX form, or "" for anything that escapes the repo.

    Dispatch inputs are free text. ``./cognee/x.py`` and ``cognee/x.py`` are the
    same file and both should pass; an absolute path or one climbing out with
    ``..`` should not resolve to a file outside the tree by accident.
    """
    cleaned = path.strip().strip("`").replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return ""
    parts = [p for p in PurePosixPath(cleaned).parts if p not in (".",)]
    if any(p == ".." for p in parts):
        return ""
    return "/".join(parts)


def check_path(path: str, repo_root: str) -> str:
    """Why ``path`` may not be worked on, or "" when it is a Python file in the tree."""
    candidate = normalize(path)
    if not candidate:
        return f"`{path}` is not a repo-relative path."
    if not candidate.endswith(".py"):
        return f"`{candidate}` is not a Python file."
    on_disk = os.path.join(repo_root, candidate)
    if not os.path.isfile(on_disk):
        return f"`{candidate}` does not exist at `{on_disk}`."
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
        "--repo-root",
        default=".",
        help="Directory the path is resolved against when checking the file exists",
    )
    args = parser.parse_args()
    if (args.path is None) == (args.paths is None):
        parser.error("pass exactly one of --path or --paths")

    if args.path is not None:
        error = check_path(args.path, args.repo_root)
        if error:
            return reject(error)
        candidate = normalize(args.path)
        print(f"`{candidate}` is a Python file in the tree being edited.")
        write_output("target", candidate)
        return 0

    requested = [p for p in re.split(r"[,\s]+", args.paths) if p]
    if not requested:
        return reject("No file paths were given.")
    if len(requested) > MAX_PATHS:
        return reject(
            f"{len(requested)} files were given; one run takes at most {MAX_PATHS}. "
            "Split them across several runs."
        )
    # Every bad entry is reported at once, so one typo does not hide the next.
    errors = [e for e in (check_path(p, args.repo_root) for p in requested) if e]
    if errors:
        return reject("\n".join(f"- {e}" for e in errors))
    # A file named twice would start two matrix jobs on the same file.
    targets = list(dict.fromkeys(normalize(p) for p in requested))
    payload = json.dumps(targets)
    print(payload)
    write_output("targets", payload)
    return 0


def reject(reason: str) -> int:
    """Report the rejection to stdout and the Actions run summary."""
    message = f"### Docstring pilot — rejected, no pull request created\n\n{reason}"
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
