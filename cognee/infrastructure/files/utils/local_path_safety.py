from __future__ import annotations

import ntpath
import os
import posixpath
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from cognee.base_config import get_base_config

ALLOWED_LOCAL_FILE_ROOTS_ENV = "COGNEE_ALLOWED_LOCAL_FILE_ROOTS"
STRICT_INGEST_PATHS_ENV = "COGNEE_STRICT_INGEST_PATHS"

_TRUE_VALUES = {"1", "true", "yes", "on"}


def is_strict_ingest_paths_enabled() -> bool:
    """Return True when caller-supplied ingest paths must be server-enforced."""
    return os.getenv(STRICT_INGEST_PATHS_ENV, "").strip().lower() in _TRUE_VALUES


def _canonical_root(value: str | Path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(os.fspath(value))))


def _path_is_within(path: str | Path, root: str | Path) -> bool:
    resolved = os.fspath(path)
    root_str = os.fspath(root).rstrip(os.sep)
    return resolved == root_str or resolved.startswith(root_str + os.sep)


def _managed_ingest_roots() -> tuple[Path, ...]:
    base_config = get_base_config()
    return tuple(
        _canonical_root(value)
        for value in (
            base_config.data_root_directory,
            base_config.system_root_directory,
            base_config.cache_root_directory,
            base_config.logs_root_directory,
            base_config.repos_root_directory,
        )
    )


def get_allowed_local_file_roots() -> tuple[Path, ...] | None:
    """Roots that local file paths must live under, or ``None`` for no restriction.

    The allowlist is opt-in: it is enforced only when
    ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS`` is set (``os.pathsep``-separated
    directories). Unset — the default — any local path is readable, subject to
    ``ACCEPT_LOCAL_FILE_PATH``; this is what lets a local server ingest a
    repository or document tree from wherever it lives on the machine.
    Deployments that expose the API to untrusted callers should set it.
    """
    configured_roots = os.getenv(ALLOWED_LOCAL_FILE_ROOTS_ENV)
    if not configured_roots:
        return None

    root_values = [root for root in configured_roots.split(os.pathsep) if root]

    # Cognee's own storage directories are always allowed: internal reads of
    # stored data (open_data_file) go through the same allowlist, and a
    # restrictive COGNEE_ALLOWED_LOCAL_FILE_ROOTS must not lock cognee out of
    # its own data, system, cache, log, and repo-clone roots. The clones root
    # holds repositories cognee cloned on request; its document files (README,
    # docs) are ingested by path exactly like a local project's, so the same
    # allowlist check they pass through has to admit it.
    root_values.extend(str(root) for root in _managed_ingest_roots())

    # realpath canonicalizes symlinks (and e.g. macOS /tmp -> /private/tmp) without
    # requiring the path to exist, so containment checks below are symlink-safe.
    return tuple(_canonical_root(root) for root in root_values)


def get_configured_local_file_roots() -> tuple[Path, ...]:
    """Configured external roots only (no cognee-managed roots), canonicalized."""
    configured_roots = os.getenv(ALLOWED_LOCAL_FILE_ROOTS_ENV)
    if not configured_roots:
        return ()
    return tuple(_canonical_root(root) for root in configured_roots.split(os.pathsep) if root)


def get_caller_ingest_roots() -> tuple[Path, ...] | None:
    """Roots a caller-supplied ingest path may resolve under.

    In strict mode this is the configured external allowlist only; cognee-managed
    roots are denied for caller-supplied ingest. Unset/non-strict returns None
    (unrestricted by this policy) or the configured roots as normal.
    """
    if not is_strict_ingest_paths_enabled():
        return None
    return get_configured_local_file_roots()


def resolve_local_path(path: str | Path, *, must_exist: bool = False) -> Path:
    # realpath follows symlinks, so a path cannot escape an allowed root through a
    # symlink that points outside it (a lexical abspath check would accept such a
    # path). The realpath + startswith containment check below is the idiom static
    # analyzers (CodeQL py/path-injection) recognize as a path sanitizer.
    resolved = os.path.realpath(os.path.expanduser(os.fspath(path)))
    allowed_roots = get_allowed_local_file_roots()

    if allowed_roots is None:
        resolved_path = Path(resolved)
        if must_exist and not resolved_path.exists():
            raise FileNotFoundError(path)
        return resolved_path

    for root in allowed_roots:
        root_str = os.fspath(root)
        if resolved == root_str:
            resolved_path = Path(root_str)
        elif resolved.startswith(root_str.rstrip(os.sep) + os.sep):
            resolved_path = Path(resolved)
        else:
            continue
        if must_exist and not resolved_path.exists():
            raise FileNotFoundError(path)
        return resolved_path

    raise ValueError("Local file path is outside allowed roots.")


def _normalized_path_segments(value: str) -> list[str]:
    raw = value.replace("\\", "/")
    return [segment for segment in raw.split("/") if segment not in ("", ".")]


def is_path_shaped_ingest_input(value: str | Path) -> bool:
    """Return True when a caller input should be treated as a local path (FR-0007 Q1)."""
    if not isinstance(value, (str, Path)):
        return False

    text = os.fspath(value)
    if "\n" in text or "\r" in text:
        return False

    if text.startswith("file://"):
        return True

    if ".." in _normalized_path_segments(text) and (
        text.startswith("/") or ntpath.isabs(text) or posixpath.isabs(text)
    ):
        # Traversal probes in path form are path-shaped even if not absolute after join.
        return True

    if text.startswith("/"):
        # Avoid classifying ordinary prose like "/ remember..." as a path.
        return not (len(text) > 1 and text[1].isspace())

    return bool(ntpath.isabs(text))


def _candidate_local_path(value: str | Path) -> str | None:
    if not is_path_shaped_ingest_input(value):
        return None
    text = os.fspath(value)
    if text.startswith("file://"):
        parsed = urlparse(text)
        return url2pathname(unquote(parsed.path))
    return text


def resolve_caller_ingest_path(value: str | Path, *, must_exist: bool = False) -> Path | None:
    """Resolve a caller-supplied ingest path under strict policy.

    Returns a canonical Path when allowed, None when ``value`` is not path-shaped.
    Raises ValueError for path-shaped but disallowed inputs in strict mode.
    """
    if not is_strict_ingest_paths_enabled():
        return None

    candidate = _candidate_local_path(value)
    if candidate is None:
        return None

    resolved = os.path.realpath(os.path.expanduser(candidate))

    # Deny cognee-managed roots for caller-supplied ingest.
    for managed_root in _managed_ingest_roots():
        if _path_is_within(resolved, os.fspath(managed_root)):
            raise ValueError("Caller-supplied ingest path targets a managed cognee root.")

    allowed_roots = get_configured_local_file_roots()
    if not allowed_roots:
        raise ValueError("Strict ingest requires configured external file roots.")

    for root in allowed_roots:
        if _path_is_within(resolved, os.fspath(root)):
            resolved_path = Path(resolved)
            if must_exist and not resolved_path.exists():
                raise FileNotFoundError(value)
            return resolved_path

    raise ValueError("Caller-supplied ingest path is outside allowed roots.")
