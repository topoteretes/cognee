"""Preview what a documents-only ingest of a host folder would discover (FR-0026, read-only).

Walks the folder with cognee's own ignore matcher (``CogneeIgnore``): the built-in skips, the
team's ``global.cogneeignore`` (copied into a throwaway home so the real ``~/.cognee`` is not
read or written), and the folder's own ``.cogneeignore``. Keeps only ``.md``, ``.mdx`` and
``.html`` files, the same allow-list as ``scripts/cognee_ingest.py --documents-only``. It reads no
file contents, writes nothing outside a temp directory, and talks to no server.

It does not replicate the server's linked-git-worktree pruning (by ``.git`` file); the
``*-worktrees/`` rule covers the usual layout.

    python scripts/benchmarks/fr0026_discovery_preview.py ~/Documents/GIT-HOME --top 15
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GLOBAL_FILE = REPO / "distributed" / "deploy" / "team" / "global.cogneeignore"
DOC_EXTENSIONS = {".md", ".mdx", ".html"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", help="Host folder, for example ~/Documents/GIT-HOME")
    parser.add_argument("--top", type=int, default=15, help="How many largest files to list.")
    parser.add_argument("--list", help="Write every discovered path to this file.")
    args = parser.parse_args()

    root = Path(args.folder).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"Not a directory: {root}")

    with tempfile.TemporaryDirectory() as home:
        (Path(home) / ".cognee").mkdir()
        (Path(home) / ".cognee" / ".cogneeignore").write_text(
            GLOBAL_FILE.read_text(encoding="utf-8"), encoding="utf-8"
        )
        os.environ["HOME"] = home  # read by Path.home() when CogneeIgnore loads the global file
        os.environ["USERPROFILE"] = home
        sys.path.insert(0, str(REPO))
        from cognee.tasks.ingestion.ignore import CogneeIgnore

        ignore = CogneeIgnore(root)

        found: list[tuple[int, Path]] = []
        pruned: Counter[str] = Counter()
        for current, dirs, files in os.walk(root):
            base = Path(current)
            kept = []
            for name in dirs:
                # A dummy child makes the matcher judge the directory itself as a directory.
                skip, _ = ignore.should_skip(base / name / "_")
                if skip:
                    pruned[name] += 1
                else:
                    kept.append(name)
            dirs[:] = kept
            for name in files:
                path = base / name
                if path.suffix.lower() not in DOC_EXTENSIONS:
                    continue
                if ignore.should_skip(path)[0]:
                    continue
                try:
                    found.append((path.stat().st_size, path))
                except OSError:
                    continue

    total = sum(size for size, _ in found)
    print(f"folder:     {root}")
    print(f"discovered: {len(found)} documents, {total:,} bytes")
    top_level: Counter[str] = Counter()
    for _, path in found:
        top_level[path.relative_to(root).parts[0]] += 1
    print("by top-level folder:", dict(top_level.most_common()))
    print("directories pruned by name (top 12):", dict(pruned.most_common(12)))
    print(f"\nlargest {args.top}:")
    for size, path in sorted(found, key=lambda item: -item[0])[: args.top]:
        print(f"  {size:>10,d}  {path.relative_to(root)}")
    if args.list:
        Path(args.list).write_text(
            "\n".join(str(path.relative_to(root)) for _, path in sorted(found, key=lambda i: i[1]))
            + "\n",
            encoding="utf-8",
        )
        print(f"\nfull list written to {args.list}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
