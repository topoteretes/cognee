"""Drift classification of a folder source (FR-0032): pure, DB-free.

Given the files a fail-closed listing found under the root (relative path ->
content hash) and the source's membership rows, every path lands in exactly
one class. Rows that are not members are never an input here — membership
is the only ownership authority (E9).
"""

from dataclasses import dataclass

CLASS_NEW = "new"
CLASS_CHANGED = "changed"
CLASS_INCOMPLETE = "incomplete"
CLASS_UNCHANGED = "unchanged"
CLASS_MISSING = "missing"
CLASS_SKIPPED = "skipped"

ACTION_ADD = "add"
ACTION_UPDATE = "update"
ACTION_COGNIFY = "cognify"
ACTION_NONE = "none"
ACTION_FORGET = "forget"

_ACTIONS = {
    CLASS_NEW: ACTION_ADD,
    CLASS_CHANGED: ACTION_UPDATE,
    CLASS_INCOMPLETE: ACTION_COGNIFY,
    CLASS_UNCHANGED: ACTION_NONE,
    CLASS_MISSING: ACTION_FORGET,
    CLASS_SKIPPED: ACTION_NONE,
}


@dataclass(frozen=True)
class MemberInfo:
    data_id: str
    content_hash: str
    processed: bool


@dataclass(frozen=True)
class ClassifiedFile:
    relative_path: str
    file_class: str
    planned_action: str
    data_id: str | None = None
    skip_reason: str | None = None


def classify(
    listed: dict[str, str],
    members: dict[str, MemberInfo],
    skipped: list[tuple[str, str]] | None = None,
) -> list[ClassifiedFile]:
    """One row per listed path, per member, and per skipped path, sorted by path.

    ``listed`` maps relative path -> content hash of the file on disk;
    ``members`` maps relative path -> membership info; ``skipped`` carries
    (relative path, reason) for files the ignore/loader rules dropped.
    A member whose path is absent from ``listed`` is ``missing`` — deleted,
    moved, or newly ignored; the caller decides the guards around forgetting.
    """
    rows: list[ClassifiedFile] = []
    for path in sorted(set(listed) | set(members)):
        member = members.get(path)
        if member is None:
            rows.append(ClassifiedFile(path, CLASS_NEW, ACTION_ADD))
        elif path not in listed:
            rows.append(ClassifiedFile(path, CLASS_MISSING, ACTION_FORGET, data_id=member.data_id))
        elif listed[path] != member.content_hash:
            rows.append(ClassifiedFile(path, CLASS_CHANGED, ACTION_UPDATE, data_id=member.data_id))
        elif not member.processed:
            rows.append(
                ClassifiedFile(path, CLASS_INCOMPLETE, ACTION_COGNIFY, data_id=member.data_id)
            )
        else:
            rows.append(ClassifiedFile(path, CLASS_UNCHANGED, ACTION_NONE, data_id=member.data_id))
    for path, reason in skipped or []:
        if path in members:
            # A member the selection now drops is represented by its missing
            # row; a second skipped row for the same path would double-count.
            continue
        rows.append(ClassifiedFile(path, CLASS_SKIPPED, ACTION_NONE, skip_reason=reason))
    return sorted(rows, key=lambda row: row.relative_path)


def class_counts(rows: list[ClassifiedFile]) -> dict[str, int]:
    counts: dict[str, int] = {
        CLASS_NEW: 0,
        CLASS_CHANGED: 0,
        CLASS_INCOMPLETE: 0,
        CLASS_UNCHANGED: 0,
        CLASS_MISSING: 0,
        CLASS_SKIPPED: 0,
    }
    for row in rows:
        counts[row.file_class] = counts.get(row.file_class, 0) + 1
        if row.file_class == CLASS_SKIPPED and row.skip_reason:
            key = f"skipped:{row.skip_reason}"
            counts[key] = counts.get(key, 0) + 1
    return counts
