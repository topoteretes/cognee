"""Which lines of its new side a unified diff changed.

The rule is the one ``enola locate --diff`` applies on the new side: an added
line is a changed line. A run of removed lines has no line of its own there;
it is kept as a deletion only when it stands between context lines (a run
directly before or after an added line is the other half of a replacement,
already counted through that line).
"""

import re
from dataclasses import dataclass, field

_HUNK_HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class DiffFile:
    """One file of a diff, on its new side.

    ``lines`` are the added lines, ascending. Each of ``deletions`` is
    ``(line, count)``: ``count`` lines were removed between new-side lines
    ``line - 1`` and ``line``. ``deleted`` is a file the new side does not
    have (``+++ /dev/null``), named by its old path.
    """

    path: str
    lines: list[int] = field(default_factory=list)
    deletions: list[tuple[int, int]] = field(default_factory=list)
    deleted: bool = False


def _path(text: str, prefix: str) -> str:
    """The path of a ``---`` or ``+++`` line: "" for /dev/null, git's prefix dropped."""
    text = text.split("\t", 1)[0].strip()
    if text == "/dev/null":
        return ""
    return text.removeprefix(prefix)


def parse_unified_diff(text: str) -> list[DiffFile]:
    """The files of a unified diff with their changed new-side lines, in diff order.

    Raises ValueError for a hunk header that cannot be read. Text with no
    ``+++`` line yields no file.
    """
    files: list[DiffFile] = []
    current: DiffFile | None = None
    old_path = ""
    old_left = new_left = 0
    line = 0
    pending = 0
    after_added = last_added = False

    def settle(followed_by_added: bool) -> None:
        nonlocal pending
        if (
            pending
            and current is not None
            and not current.deleted
            and not followed_by_added
            and not after_added
        ):
            current.deletions.append((line, pending))
        pending = 0

    for row in text.splitlines():
        if old_left > 0 or new_left > 0:
            # Inside a hunk the header's counts say what a line is, so a removed
            # line that reads "--- x" is not taken for the next file.
            if row.startswith("\\"):
                continue
            if row.startswith("+"):
                new_left -= 1
                settle(True)
                if current is not None:
                    current.lines.append(line)
                line += 1
                last_added = True
            elif row.startswith("-"):
                old_left -= 1
                if pending == 0:
                    after_added = last_added
                pending += 1
                last_added = False
            else:
                old_left -= 1
                new_left -= 1
                settle(False)
                line += 1
                last_added = False
            continue
        if row.startswith("--- "):
            settle(False)
            current, old_path = None, _path(row[4:], "a/")
        elif row.startswith("+++ "):
            new_path = _path(row[4:], "b/")
            if new_path or old_path:
                current = DiffFile(path=new_path or old_path, deleted=not new_path)
                files.append(current)
        elif row.startswith("@@ "):
            settle(False)
            last_added = False
            header = _HUNK_HEADER.match(row)
            if header is None:
                raise ValueError(f"malformed hunk header {row!r}")
            old_left = 1 if header.group(2) is None else int(header.group(2))
            new_left = 1 if header.group(4) is None else int(header.group(4))
            # A side with no lines in the hunk (git diff -U0) names the line
            # before the change, not the first line of it.
            line = int(header.group(3)) + (1 if new_left == 0 else 0)
    settle(False)
    return files
