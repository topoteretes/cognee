"""Gitleaks allowlist generation and reviewed-fingerprint loading (FR-0032 P2).

The single implementation shared by the server-side preflight hook and the
team CLI script: the script loads this module by file path (it must not
import the ``cognee`` package), so this module is stdlib-only and takes the
built-in ignore patterns as an argument.

Only directory rules cognee never ingests become allowlist path regexes;
file rules stay scanned, so the preflight is at least as strict as ingest
for everything that would actually be read. Reviewed fingerprints are
absolute host paths with a ``# reviewed YYYY-MM-DD reviewer: reason``
comment each, in a mode-0600 file.
"""

import json
import re
import stat
from datetime import date
from pathlib import Path

REVIEW_RE = re.compile(
    r"^# reviewed (?P<date>\d{4}-\d{2}-\d{2}) (?P<reviewer>[^:]+): (?P<reason>\S.*)$"
)


def glob_to_regex(body: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)


# Backwards-compatible private name.
_glob_to_regex = glob_to_regex


def directory_allowlist_regexes(
    patterns: list[str], host_path: Path, ignore_case: bool = False
) -> list[str]:
    """Gitleaks path regexes for the directory rules cognee applies, and nothing else.

    Only directory patterns (a trailing ``/``) become allowlist entries, and any pattern that is
    re-included somewhere (``!pattern``) is left out. File rules (``.env``, ``*.pem``, ``*.html``)
    are not allowlisted, so those files are still scanned: the preflight stays at least as strict
    as the ingest for everything that would actually be read.

    Every regex is rooted at ``host_path``. Gitleaks matches against the whole file path, so an
    unrooted ``tmp/`` would allowlist all of a scan folder that itself lies under ``/tmp``.
    """
    reincluded = {p.strip()[1:].strip() for p in patterns if p.strip().startswith("!")}
    prefix = "(?i)" if ignore_case else ""
    root = re.escape(host_path.as_posix().rstrip("/"))  # gitleaks reports "/" separators
    regexes: list[str] = []
    for raw in patterns:
        line = raw.strip()
        if not line or line.startswith(("#", "!")) or not line.endswith("/"):
            continue
        if line in reincluded:
            continue
        body = line.rstrip("/").lstrip("/")
        if not body:
            continue
        converted = glob_to_regex(body)
        # A pattern with a "/" is anchored to the ingestion root, like the server's matcher;
        # any other names a folder at any depth below it.
        depth = "" if "/" in body else "(?:.*/)?"
        regexes.append(f"{prefix}^{root}/{depth}{converted}/")
    return regexes


def gitleaks_config_text(
    host_path: Path, global_patterns: list[str], built_in_patterns: list[str]
) -> tuple[str, int]:
    """A gitleaks config that scans everything except the directories cognee never ingests."""
    local_ignore = host_path / ".cogneeignore"
    local_patterns = (
        [line.strip() for line in local_ignore.read_text(encoding="utf-8").splitlines()]
        if local_ignore.exists()
        else []
    )
    regexes = (
        directory_allowlist_regexes(built_in_patterns, host_path, ignore_case=True)
        + directory_allowlist_regexes(global_patterns, host_path)
        + directory_allowlist_regexes(local_patterns, host_path)
    )
    lines = [
        'title = "cognee ingest preflight"',
        "",
        "[extend]",
        "useDefault = true",
        "",
        "[allowlist]",
        'description = "Directories the cognee ingest skips (built-in, global and local rules)"',
        "paths = [",
        *[f"  {json.dumps(regex)}," for regex in regexes],
        "]",
        "",
    ]
    return "\n".join(lines), len(regexes)


def fingerprint_parts(fingerprint: str) -> tuple[str, str, int]:
    if "\n" in fingerprint or "\r" in fingerprint:
        raise ValueError("fingerprint contains a line break")
    try:
        file_name, rule_id, line_raw = fingerprint.rsplit(":", 2)
        line = int(line_raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("fingerprint must end in :rule-id:line") from exc
    if not file_name or not Path(file_name).is_absolute():
        raise ValueError("fingerprint file must be absolute")
    if not rule_id or any(character.isspace() for character in rule_id):
        raise ValueError("fingerprint rule ID is empty or contains whitespace")
    if line < 1:
        raise ValueError("fingerprint line must be positive")
    return file_name, rule_id, line


def load_reviewed_fingerprints(ignore_path: Path) -> set[str]:
    """Reviewed fingerprints from a mode-0600 suppression file. Raises ValueError."""
    if not ignore_path.exists():
        return set()
    try:
        file_stat = ignore_path.stat()
    except OSError as exc:
        raise ValueError(f"invalid suppression file: cannot inspect {ignore_path}: {exc}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"invalid suppression file: {ignore_path} is not a regular file")
    mode = stat.S_IMODE(file_stat.st_mode)
    if mode != 0o600:
        raise ValueError(
            f"invalid suppression file: {ignore_path} must have mode 0600 (current {mode:04o})"
        )

    fingerprints: set[str] = set()
    reviewed = False
    try:
        lines = ignore_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"invalid suppression file: cannot read {ignore_path}: {exc}") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            reviewed = False
            continue
        if line.startswith("#"):
            matched = REVIEW_RE.fullmatch(line)
            if matched is None:
                raise ValueError(
                    f"invalid suppression file {ignore_path}:{line_number}: "
                    "expected '# reviewed YYYY-MM-DD reviewer: reason'"
                )
            try:
                date.fromisoformat(matched.group("date"))
            except ValueError as exc:
                raise ValueError(
                    f"invalid suppression file {ignore_path}:{line_number}: invalid review date"
                ) from exc
            reviewed = True
            continue
        if not reviewed:
            raise ValueError(
                f"invalid suppression file {ignore_path}:{line_number}: "
                "fingerprint has no review comment"
            )
        if "#" in line:
            raise ValueError(
                f"invalid suppression file {ignore_path}:{line_number}: "
                "trailing comments are not allowed"
            )
        try:
            fingerprint_parts(line)
        except ValueError as exc:
            raise ValueError(
                f"invalid suppression file {ignore_path}:{line_number}: {exc}"
            ) from exc
        if line in fingerprints:
            raise ValueError(
                f"invalid suppression file {ignore_path}:{line_number}: duplicate fingerprint"
            )
        fingerprints.add(line)
    return fingerprints
