"""The mount browser behind source creation (FR-0032 D3).

Directories only, inside ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``, no symlinks
followed, ignored folders marked. Mounts change only through deployment
configuration, never through this API.
"""

from pathlib import Path

from cognee.modules.integrations.local_folder.service import (
    BlockedRunError,
    _is_within,
    configured_roots,
    team_slots,
)


def mounts_view() -> dict:
    roots = configured_roots()
    return {
        "roots": [str(root) for root in roots],
        "slots": [
            {"slot": number, "path": str(slot_path), "host_path": host}
            for number, slot_path, host in team_slots()
        ],
        "team_stack": bool(team_slots()),
    }


def _resolve_browse_path(requested: str | None) -> Path:
    roots = configured_roots()
    if requested:
        path = Path(requested).resolve()
    elif roots:
        path = roots[0]
    else:
        path = Path("/").resolve()
    if roots and not any(_is_within(path, allowed) for allowed in roots):
        raise BlockedRunError(
            "root_outside_allowed_roots",
            "Path is outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS.",
        )
    return path


def browse(path: str | None = None) -> dict:
    """Subdirectories of ``path`` (dirs only, symlinks skipped, ignored marked)."""
    from cognee.tasks.ingestion.ignore import CogneeIgnore

    target = _resolve_browse_path(path)
    if not target.exists() or not target.is_dir():
        raise BlockedRunError("root_missing", "Path does not exist or is not a directory.")
    # FR-0033: judge ignored state under the candidate folder's own rules
    # (its `.cogneeignore` if present), not the allowed root's.
    ignore = CogneeIgnore(target)
    entries = []
    for child in sorted(target.iterdir(), key=lambda item: item.name):
        if child.is_symlink() or not child.is_dir():
            continue
        try:
            ignored = ignore.should_prune(child)
        except ValueError:
            ignored = False
        entries.append(
            {
                "name": child.name,
                "path": str(child),
                "ignored": bool(ignored),
            }
        )
    return {
        "path": str(target),
        "entries": entries,
        # FR-0033: lets the wizard warn before submit when the gate file is missing.
        "has_cogneeignore": (target / ".cogneeignore").is_file(),
    }
