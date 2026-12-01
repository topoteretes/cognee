"""Ignore rules for directory ingestion.

Layers, lowest to highest precedence (the last matching rule wins, as in
gitignore): built-in defaults, ``~/.cognee/.cogneeignore``, the ingested
directory's ``.cogneeignore``, then inline ``exclude`` patterns. A file that
survives every rule is finally skipped when no loader can handle it.

Patterns use gitignore syntax: ``#`` comments, ``*``/``?``/``[...]`` within one
path segment, ``**`` across segments, ``!`` negation, a trailing ``/`` for
directories only, and a leading or inner ``/`` to anchor at the ingested
directory. As in git, a file inside an ignored directory cannot be re-included.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePath

from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)

IGNORE_FILE_NAME = ".cogneeignore"

REASON_BUILT_IN = "built-in"
REASON_GLOBAL = "global-cogneeignore"
REASON_DIRECTORY = "directory-cogneeignore"
REASON_INLINE = "inline-exclude"
REASON_NO_LOADER = "no-loader"

_SUMMARY_LABELS = {
    REASON_BUILT_IN: "built-in",
    REASON_GLOBAL: ".cogneeignore",
    REASON_DIRECTORY: ".cogneeignore",
    REASON_INLINE: "--exclude",
    REASON_NO_LOADER: "no loader",
}
_SUMMARY_MAX_LISTED = 5

BUILT_IN_PATTERNS = (
    # OS junk
    ".DS_Store",
    ".localized",
    "Thumbs.db",
    "ehthumbs.db",
    "ehthumbs_vista.db",
    "desktop.ini",
    "._*",
    "__MACOSX/",
    "$RECYCLE.BIN/",
    "System Volume Information/",
    # Version control
    ".git/",
    # Python artifacts
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    # Environment files and secrets
    ".env",
    ".env.*",
    "*.pem",
    "*_credentials*",
    # Virtual environments and dependency trees
    ".venv/",
    "venv/",
    "node_modules/",
    # The ignore file itself is configuration, not content
    IGNORE_FILE_NAME,
)


@dataclass(frozen=True)
class _Rule:
    source: str
    text: str
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    anchored: bool

    def matches(self, parts: tuple[str, ...], is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            return False
        target = "/".join(parts) if self.anchored else parts[-1]
        return self.regex.fullmatch(target) is not None


def _glob_to_regex(pattern: str) -> str:
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        char = pattern[i]
        if char == "*":
            if pattern.startswith("**", i):
                if pattern.startswith("**/", i):
                    out.append("(?:.*/)?")
                    i += 3
                elif i + 2 == n:
                    out.append(".*")
                    i += 2
                else:
                    out.append("[^/]*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        elif char == "[":
            close = pattern.find("]", i + 2)
            if close == -1:
                out.append(re.escape(char))
                i += 1
            else:
                body = pattern[i + 1 : close]
                negate = body[:1] in ("!", "^")
                if negate:
                    body = body[1:]
                out.append("[" + ("^" if negate else "") + body.replace("\\", "\\\\") + "]")
                i = close + 1
        elif char == "\\" and i + 1 < n:
            out.append(re.escape(pattern[i + 1]))
            i += 2
        else:
            out.append(re.escape(char))
            i += 1
    return "".join(out)


def _parse_rules(lines: list[str], source: str, ignore_case: bool = False) -> list[_Rule]:
    rules = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        dir_only = line.endswith("/")
        body = line.rstrip("/")
        anchored = "/" in body
        body = body.lstrip("/")
        if not body:
            continue
        try:
            regex = re.compile(_glob_to_regex(body), re.IGNORECASE if ignore_case else 0)
        except re.error:
            logger.warning("Ignoring invalid %s pattern: %r", source, raw)
            continue
        rules.append(_Rule(source, line, regex, negated, dir_only, anchored))
    return rules


def _read_ignore_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _global_ignore_text() -> str:
    return _read_ignore_file(Path.home() / ".cognee" / IGNORE_FILE_NAME)


class CogneeIgnore:
    """Decides which files discovered by a directory walk are skipped, and why."""

    def __init__(
        self,
        ingestion_root: PurePath,
        exclude: list[str] | None = None,
        use_default_ignores: bool = True,
        has_loader: Callable[[Path], bool] | None = None,
        directory_ignore_text: str | None = None,
    ):
        """``directory_ignore_text`` stands in for ``<root>/.cogneeignore`` when the root is not local."""
        self._root = ingestion_root
        self._has_loader = has_loader

        if directory_ignore_text is None and isinstance(ingestion_root, Path):
            directory_ignore_text = _read_ignore_file(ingestion_root / IGNORE_FILE_NAME)

        global_text = _global_ignore_text()

        self._rules: list[_Rule] = []
        if use_default_ignores:
            self._rules += _parse_rules(list(BUILT_IN_PATTERNS), REASON_BUILT_IN, ignore_case=True)
        self._rules += _parse_rules(global_text.splitlines(), REASON_GLOBAL)
        self._rules += _parse_rules((directory_ignore_text or "").splitlines(), REASON_DIRECTORY)
        self._rules += _parse_rules(list(exclude or []), REASON_INLINE)

        self._skipped: dict[str, dict[str, int]] = {}
        self._pruned: dict[str, int] = {}

    def _ignored_dir_by(self, parts: tuple[str, ...]) -> _Rule | None:
        """Like ``_ignored_by`` for a path that is itself a directory."""
        for depth in range(1, len(parts) + 1):
            prefix = parts[:depth]
            decision = None
            for rule in self._rules:
                if rule.matches(prefix, True):
                    decision = rule
            if decision is not None and not decision.negated:
                return decision
        return None

    def should_prune(self, directory: PurePath) -> bool:
        """True when a walk can skip ``directory`` without listing it.

        Every file below an ignored directory is ignored too (a directory cannot be re-included
        under an ignored parent), so entering it can only waste time. On a large tree, or a slow
        mount, listing ``node_modules`` or a package cache is the whole cost of an ingest.
        """
        rule = self._ignored_dir_by(directory.relative_to(self._root).parts)
        if rule is None:
            return False
        self._pruned[rule.text] = self._pruned.get(rule.text, 0) + 1
        logger.debug("Pruning %s (%s: %s)", directory, rule.source, rule.text)
        return True

    def _ignored_by(self, parts: tuple[str, ...]) -> _Rule | None:
        for depth in range(1, len(parts) + 1):
            prefix = parts[:depth]
            is_dir = depth < len(parts)
            decision = None
            for rule in self._rules:
                if rule.matches(prefix, is_dir):
                    decision = rule
            if decision is not None and not decision.negated:
                return decision
        return None

    def should_skip(self, file_path: PurePath) -> tuple[bool, str]:
        """Return ``(skip, reason)``; reason is one of the ``REASON_*`` constants, or "" when kept."""
        rule = self._ignored_by(file_path.relative_to(self._root).parts)
        if rule is not None:
            return self._record(file_path, rule.source, rule.text)

        if self._has_loader is not None and not self._has_loader(Path(file_path)):
            return self._record(file_path, REASON_NO_LOADER, file_path.suffix or file_path.name)

        return False, ""

    def _record(self, file_path: PurePath, reason: str, detail: str) -> tuple[bool, str]:
        label = _SUMMARY_LABELS[reason]
        details = self._skipped.setdefault(label, {})
        details[detail] = details.get(detail, 0) + 1
        logger.debug("Skipping %s (%s: %s)", file_path, reason, detail)
        return True, reason

    def summary(self) -> str | None:
        """One-line report of what was skipped, or None when nothing was."""
        total = sum(sum(details.values()) for details in self._skipped.values())
        pruned = sum(self._pruned.values())
        if not total and not pruned:
            return None
        sections = []
        if total:
            groups = []
            for label, details in self._skipped.items():
                listed = sorted(details)[:_SUMMARY_MAX_LISTED]
                more = ", ..." if len(details) > _SUMMARY_MAX_LISTED else ""
                groups.append(f"{sum(details.values())} {label}: {', '.join(listed)}{more}")
            sections.append(
                f"Skipped {total} file{'' if total == 1 else 's'} ({'; '.join(groups)})"
            )
        if pruned:
            listed = sorted(self._pruned)[:_SUMMARY_MAX_LISTED]
            more = ", ..." if len(self._pruned) > _SUMMARY_MAX_LISTED else ""
            noun = "directory" if pruned == 1 else "directories"
            text = f"{pruned} ignored {noun} not listed ({', '.join(listed)}{more})"
            sections.append(text if total else f"Skipped {text}")
        return "; ".join(sections)


_scoped_options: ContextVar[tuple[list[str] | None, bool]] = ContextVar(
    "cognee_ingest_ignore_options", default=(None, True)
)
_scoped_documents_only: ContextVar[bool] = ContextVar("cognee_ingest_documents_only", default=False)


@contextmanager
def ingest_ignore_scope(
    exclude: list[str] | None, use_default_ignores: bool, documents_only: bool = False
) -> Iterator[None]:
    """Make the walk options the defaults of every directory walk inside the block.

    ``exclude``/``use_default_ignores`` are the ignore options; ``documents_only`` restricts a
    directory to its prose files (``.md``, ``.mdx``, ``.html``) wherever it is resolved, so the
    pipeline's own up-front expansion does not turn every file of a repository into a work item.

    The pipeline resolves directories in places that add() does not call directly,
    so the options travel in context variables (copied into background tasks).
    """
    options_token = _scoped_options.set((exclude, use_default_ignores))
    documents_token = _scoped_documents_only.set(documents_only)
    try:
        yield
    finally:
        _scoped_documents_only.reset(documents_token)
        _scoped_options.reset(options_token)


def scoped_ignore_options() -> tuple[list[str] | None, bool]:
    return _scoped_options.get()


def scoped_documents_only() -> bool:
    return _scoped_documents_only.get()


def check_named_file_deny_rules(file_path: str | Path) -> tuple[bool, str, str]:
    """Evaluate strict-ingest deny rules for a directly named local file.

    Applies built-in and global ``~/.cognee/.cogneeignore`` rules only.
    Returns ``(denied, reason, detail)``.
    """
    path = Path(file_path)
    global_text = _global_ignore_text()
    rules = _parse_rules(list(BUILT_IN_PATTERNS), REASON_BUILT_IN, ignore_case=True)
    rules += _parse_rules(global_text.splitlines(), REASON_GLOBAL)

    parts = path.parts
    for depth in range(1, len(parts) + 1):
        prefix = parts[:depth]
        is_dir = depth < len(parts)
        decision = None
        for rule in rules:
            if rule.matches(prefix, is_dir):
                decision = rule
        if decision is not None and not decision.negated:
            return True, decision.source, decision.text
    return False, "", ""


def check_upload_filename_deny_rules(filename: str) -> tuple[bool, str, str]:
    """Evaluate strict-ingest deny rules for the filename of an uploaded file.

    An upload has no server-side path, so only the name the client chose can be
    judged, by the same built-in and global ``~/.cognee/.cogneeignore`` rules a
    directly named local file meets. Backslashes count as separators and ``.``/``..``
    segments are dropped, so ``..\\..\\.env`` is judged as ``.env``.
    Returns ``(denied, reason, detail)``.
    """
    segments = [segment for segment in filename.replace("\\", "/").split("/") if segment]
    segments = [segment for segment in segments if segment not in (".", "..")]
    if not segments:
        return False, "", ""
    return check_named_file_deny_rules("/".join(segments))
