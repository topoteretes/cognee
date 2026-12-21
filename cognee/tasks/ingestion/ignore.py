"""Ignore rules for directory ingestion.

Layers, lowest to highest precedence (the last matching rule wins, as in
gitignore): built-in defaults, ``~/.cognee/.cogneeignore``, the ingested
directory's ``.cogneeignore`` (plus nested ``.cogneeignore`` files, shallow to
deep), then inline ``exclude`` patterns. A file that survives every rule is
finally skipped when no loader can handle it.

Patterns use gitignore syntax: ``#`` comments, ``*``/``?``/``[...]`` within one
path segment, ``**`` across segments, ``!`` negation, a trailing ``/`` for
directories only, and a leading or inner ``/`` to anchor at the ingested
directory. As in git, a file inside an ignored directory cannot be re-included.

Folder ingests also pass the FR-0033 reconcile gate before any listing: a
``.cogneeignore`` must exist at the target root (see ``reconcile_cogneeignore``).
``.gitignore`` is never read, written, or treated as a substitute.
"""

import fnmatch
import hashlib
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePath

from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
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
    # macOS metadata, resource forks, and volume artifacts
    ".DS_Store",
    ".localized",
    "._*",
    "__MACOSX/",
    ".AppleDouble/",
    ".LSOverride",
    ".Spotlight-V100/",
    ".fseventsd/",
    ".Trashes/",
    ".TemporaryItems/",
    ".DocumentRevisions-V100/",
    ".AppleDB",
    ".AppleDesktop",
    ".apdisk",
    "Network Trash Folder/",
    "Icon?",
    # Windows thumbnail caches, folder settings, and volume artifacts
    "Thumbs.db",
    "Thumbs.db:encryptable",
    "ehthumbs.db",
    "ehthumbs_vista.db",
    "desktop.ini",
    "$RECYCLE.BIN/",
    "RECYCLER/",
    "System Volume Information/",
    "autorun.inf",
    "IconCache.db",
    "thumbcache_*.db",
    "ntuser.dat*",
    "UsrClass.dat*",
    "hiberfil.sys",
    "pagefile.sys",
    "swapfile.sys",
    "*.lnk",
    "MSOCache/",
    # Linux desktop and filesystem artifacts
    ".directory",
    ".Trash/",
    ".Trash-*/",
    ".thumbnails/",
    ".nfs*",
    ".fuse_hidden*",
    ".xdg-volume-info",
    # Editor temp, backup, lock, and partial-download files (all OSes)
    "*~",
    "*.swp",
    "*.swo",
    "*.un~",
    "#*#",
    ".#*",
    ".~lock.*#",
    "~$*",
    "*.tmp",
    "*.temp",
    "*.part",
    "*.partial",
    "*.crdownload",
    "*.download",
    "*.aria2",
    "*.bak",
    "*.orig",
    # Version control state (the .gitignore file itself is never read or written)
    ".git/",
    ".hg/",
    ".svn/",
    ".bzr/",
    # IDE and editor state
    ".idea/",
    ".vscode/",
    ".fleet/",
    ".history/",
    "*.iml",
    # Python artifacts
    "__pycache__/",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    # Environment files and exact-name secrets
    ".env",
    ".env.*",
    ".envrc",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*_credentials*",
    "credentials",
    "credentials.*",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    ".aws/",
    ".ssh/",
    ".gnupg/",
    ".kube/",
    "id_rsa*",
    "id_ed25519*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".vault-token",
    "*.kdbx",
    # Cognee and tool state (never ingest Cognee's own machine state)
    ".cognee_system/",
    ".cognee_data/",
    ".cognee_cache/",
    ".cognee/",
    ".enola/",
    ".codebase-memory/",
    ".chromadb_data/",
    # Virtual environments, dependency trees, caches, and build/coverage output
    ".venv/",
    "venv/",
    "node_modules/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".nox/",
    ".hypothesis/",
    ".cache/",
    ".eggs/",
    "*.egg-info/",
    "__pypackages__/",
    "site-packages/",
    ".virtualenvs/",
    "venv.bak/",
    "env.bak/",
    ".next/",
    ".nuxt/",
    ".svelte-kit/",
    ".turbo/",
    ".parcel-cache/",
    ".gradle/",
    ".pnpm-store/",
    ".terraform/",
    "*.tfstate",
    "*.tfstate.*",
    "*.tfplan",
    "htmlcov/",
    ".coverage",
    ".coverage.*",
    # Archives, installers, compiled binaries, and database state (no loader reads these)
    "*.zip",
    "*.tar",
    "*.gz",
    "*.tgz",
    "*.bz2",
    "*.xz",
    "*.zst",
    "*.7z",
    "*.rar",
    "*.cab",
    "*.dmg",
    "*.iso",
    "*.img",
    "*.deb",
    "*.rpm",
    "*.msi",
    "*.pkg",
    "*.apk",
    "*.whl",
    "*.egg",
    "*.exe",
    "*.dll",
    "*.so",
    "*.so.*",
    "*.dylib",
    "*.a",
    "*.lib",
    "*.o",
    "*.obj",
    "*.class",
    "*.wasm",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.db-shm",
    "*.db-wal",
    "*.db-journal",
    "*.lance/",
    # The ignore file itself is configuration, not content
    IGNORE_FILE_NAME,
)


TEMPLATE_VERSION = 1

# Standard `.cogneeignore` offered when a folder has none (FR-0033). Conservative
# subset of BUILT_IN_PATTERNS plus prune-friendly directories; generated files
# carry the marker below and are never auto-updated or overwritten.
DEFAULT_COGNEEIGNORE_TEXT = """\
# cognee:generated v1 - edit freely; cognee will not overwrite this file.
# Rules for Cognee ingestion of this folder (gitignore syntax, last match wins).
# A file inside an ignored directory cannot be re-included with "!".
# To ingest something listed here, remove or negate its pattern above the entry.

# --- Operating-system metadata (macOS, Windows, Linux) ---
.DS_Store
.localized
._*
__MACOSX/
.AppleDouble/
.LSOverride
.Spotlight-V100/
.fseventsd/
.Trashes/
.TemporaryItems/
.DocumentRevisions-V100/
Icon?
Thumbs.db
Thumbs.db:encryptable
ehthumbs.db
ehthumbs_vista.db
[Dd]esktop.ini
$RECYCLE.BIN/
RECYCLER/
System Volume Information/
autorun.inf
IconCache.db
thumbcache_*.db
*.lnk
.directory
.Trash/
.Trash-*/
.thumbnails/
.nfs*

# --- Editor temp, backup, and lock files ---
*~
*.swp
*.swo
*.un~
#*#
.#*
.~lock.*#
~$*
*.tmp
*.temp
*.bak
*.orig

# --- Partial downloads ---
*.part
*.partial
*.crdownload
*.download
*.aria2

# --- Version control and IDE state (.gitignore is not read or modified) ---
.git/
.hg/
.svn/
.idea/
.vscode/
.fleet/
.history/
*.iml

# --- Secrets and credentials (exact names; broaden here for this folder) ---
.env
.env.*
.envrc
*.pem
*.key
*.p12
*.pfx
*_credentials*
credentials
credentials.*
secrets.json
secrets.yaml
secrets.yml
.aws/
.ssh/
.gnupg/
.kube/
id_rsa*
id_ed25519*
.netrc
.npmrc
.pypirc
.vault-token
*.kdbx

# --- Dependencies, caches, and generated output ---
node_modules/
.venv/
venv/
__pycache__/
*.pyc
*.pyo
.mypy_cache/
.pytest_cache/
.ruff_cache/
.tox/
.nox/
.hypothesis/
.cache/
.next/
.nuxt/
.svelte-kit/
.turbo/
.parcel-cache/
.gradle/
.pnpm-store/
.terraform/
*.tfstate
*.tfstate.*
htmlcov/
.coverage
.coverage.*

# --- Archives, installers, binaries, and database state ---
*.zip
*.tar
*.gz
*.tgz
*.bz2
*.xz
*.zst
*.7z
*.rar
*.dmg
*.iso
*.img
*.deb
*.rpm
*.msi
*.pkg
*.apk
*.whl
*.exe
*.dll
*.so
*.so.*
*.dylib
*.class
*.wasm
*.db
*.sqlite3
*.db-wal
*.db-shm
*.db-journal
"""


@dataclass(frozen=True)
class _Rule:
    source: str
    text: str
    regex: re.Pattern[str]
    negated: bool
    dir_only: bool
    anchored: bool

    def matches(self, parts: tuple[str, ...], is_dir: bool, base: tuple[str, ...] = ()) -> bool:
        if self.dir_only and not is_dir:
            return False
        if self.anchored:
            if parts[: len(base)] != base:
                return False
            target = "/".join(parts[len(base) :])
        else:
            target = parts[-1]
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


_BUILTIN_RULES_CACHE: list[_Rule] | None = None
_GLOBAL_RULES_CACHE: dict[str, list[_Rule]] = {}


def _builtin_rules() -> list[_Rule]:
    """Parsed built-in patterns, compiled once (FR-0033 perf: per-file deny checks)."""
    global _BUILTIN_RULES_CACHE
    if _BUILTIN_RULES_CACHE is None:
        _BUILTIN_RULES_CACHE = _parse_rules(
            list(BUILT_IN_PATTERNS), REASON_BUILT_IN, ignore_case=True
        )
    return _BUILTIN_RULES_CACHE


def _global_rules() -> list[_Rule]:
    """Parsed global-file rules, cached by content hash (edits still picked up)."""
    text = _global_ignore_text()
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cached = _GLOBAL_RULES_CACHE.get(key)
    if cached is None:
        cached = _parse_rules(text.splitlines(), REASON_GLOBAL)
        _GLOBAL_RULES_CACHE[key] = cached
    return cached


class CogneeIgnore:
    """Decides which files discovered by a directory walk are skipped, and why."""

    def __init__(
        self,
        ingestion_root: PurePath,
        exclude: list[str] | None = None,
        use_default_ignores: bool = True,
        has_loader: Callable[[Path], bool] | None = None,
        directory_ignore_text: str | None = None,
        nested_ignore_texts: dict[str, str] | None = None,
    ):
        """``directory_ignore_text`` stands in for ``<root>/.cogneeignore`` when the root is not local.

        ``nested_ignore_texts`` maps a relative directory (``""`` is the root,
        ``"sub/deep"`` a nested folder) to its ``.cogneeignore`` text for
        non-local roots. For local roots nested files are loaded lazily from
        disk as paths under them are judged (FR-0033).
        """
        self._root = ingestion_root
        self._has_loader = has_loader

        if directory_ignore_text is None and isinstance(ingestion_root, Path):
            directory_ignore_text = _read_ignore_file(ingestion_root / IGNORE_FILE_NAME)

        self._pre_rules: list[_Rule] = []
        if use_default_ignores:
            self._pre_rules += _builtin_rules()
        self._pre_rules += _global_rules()
        self._pre_rules += _parse_rules(
            (directory_ignore_text or "").splitlines(), REASON_DIRECTORY
        )
        self._inline_rules: list[_Rule] = _parse_rules(list(exclude or []), REASON_INLINE)
        self._rules: list[_Rule] = [*self._pre_rules, *self._inline_rules]
        self._nested_texts = nested_ignore_texts or {}
        self._nested_cache: dict[tuple[str, ...], list[_Rule]] = {}

        self._skipped: dict[str, dict[str, int]] = {}
        self._pruned: dict[str, int] = {}

    def _nested_rules_for(self, dir_parts: tuple[str, ...]) -> list[_Rule]:
        """Rules from ``dir_parts``' own ``.cogneeignore`` (root itself excluded)."""
        if not dir_parts:
            return []
        cached = self._nested_cache.get(dir_parts)
        if cached is not None:
            return cached
        text: str | None = self._nested_texts.get("/".join(dir_parts))
        if text is None and isinstance(self._root, Path):
            text = _read_ignore_file(self._root.joinpath(*dir_parts) / IGNORE_FILE_NAME)
        rules = _parse_rules((text or "").splitlines(), REASON_DIRECTORY) if text else []
        self._nested_cache[dir_parts] = rules
        return rules

    def _applicable_rules(self, prefix: tuple[str, ...]) -> list[tuple[_Rule, tuple[str, ...]]]:
        """Ordered (rule, anchor-base) pairs that may judge ``prefix``.

        Base rules first, then nested layers from proper ancestor directories
        (shallow to deep; a folder's own file never judges the folder itself),
        then inline ``exclude``.
        """
        applicable: list[tuple[_Rule, tuple[str, ...]]] = [(rule, ()) for rule in self._pre_rules]
        for depth in range(1, len(prefix)):
            ancestor = prefix[:depth]
            applicable.extend((rule, ancestor) for rule in self._nested_rules_for(ancestor))
        applicable.extend((rule, ()) for rule in self._inline_rules)
        return applicable

    def _ignored_dir_by(self, parts: tuple[str, ...]) -> _Rule | None:
        """Like ``_ignored_by`` for a path that is itself a directory."""
        for depth in range(1, len(parts) + 1):
            prefix = parts[:depth]
            decision = None
            for rule, base in self._applicable_rules(prefix):
                if rule.matches(prefix, True, base):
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
            for rule, base in self._applicable_rules(prefix):
                if rule.matches(prefix, is_dir, base):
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


# --- FR-0033 reconcile gate ---------------------------------------------------
# Before any folder listing, the target root must carry a `.cogneeignore`.
# Present (any content) proceeds untouched; missing requires an approved choice
# (standard template or human custom text) installed atomically at the target
# root. Deny / unwritable / invalid blocks with CogneeIgnoreRequiredError and
# leaves no partial state. `.gitignore` is never consulted.


def cogneeignore_present(root: Path) -> bool:
    return (root / IGNORE_FILE_NAME).is_file()


def cogneeignore_zip_path(root: Path) -> Path | None:
    """A downloaded template archive sitting in ``root`` (exact dotfile absent).

    Browsers strip leading dots from download names, so the UI delivers the
    template as ``cogneeignore.zip`` whose single entry is `.cogneeignore`.
    Detection is case-insensitive on the archive name.
    """
    try:
        for entry in root.iterdir():
            if entry.is_file() and entry.name.lower() in ("cogneeignore.zip", ".cogneeignore.zip"):
                return entry
    except OSError:
        return None
    return None


def validate_ignore_text(text: str) -> list[tuple[int, str]]:
    """Return (1-based line number, line) pairs that are not valid patterns."""
    invalid: list[tuple[int, str]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        body = line.removeprefix("!")
        body = body.rstrip("/").lstrip("/")
        if not body:
            invalid.append((number, raw))
            continue
        try:
            re.compile(_glob_to_regex(body))
        except re.error:
            invalid.append((number, raw))
    return invalid


def reinclude_conflicts(text: str) -> list[str]:
    """``!`` lines in ``text`` that re-include a pattern the global file denies."""
    global_patterns = [
        line.strip()
        for line in _global_ignore_text().splitlines()
        if line.strip() and not line.strip().startswith(("#", "!"))
    ]
    conflicts: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("!"):
            continue
        pattern = line[1:].strip()
        if pattern and any(
            fnmatch.fnmatch(pattern, denied) or fnmatch.fnmatch(denied, pattern)
            for denied in global_patterns
        ):
            conflicts.append(line)
    return conflicts


def _remediation(root: Path) -> str:
    return (
        f"Create the standard file (re-run and choose 'default', or "
        f"`cognee-cli ignore init {root}`), place any custom `.cogneeignore` "
        f"(an empty one is accepted) at `{root / IGNORE_FILE_NAME}`, then retry. "
        "If you download the template from the UI, unzip `cogneeignore.zip` in "
        "that folder (it contains `.cogneeignore`)."
    )


def install_cogneeignore(root: Path, text: str) -> Path:
    """Atomically install ``text`` as ``<root>/.cogneeignore``; never overwrites.

    Returns the target path. If the file appeared meanwhile, returns it
    unchanged (the racing human file wins).
    """
    target = root / IGNORE_FILE_NAME
    fd, temp_name = tempfile.mkstemp(dir=root, prefix=".cogneeignore-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temp_name, target)
        except FileExistsError:
            logger.info("`.cogneeignore` appeared at %s during creation; keeping it", root)
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
    return target


def reconcile_cogneeignore(
    root: Path,
    choice: str | None = None,
    custom_text: str | None = None,
    surface: str = "sdk",
) -> dict[str, object]:
    """Enforce the FR-0033 gate at a local target ``root``.

    ``choice`` is ``"default"``, ``"custom"``, ``"deny"``, or ``None`` (no
    approval available). Returns a result dict with ``state`` (``present`` or
    ``created``), ``created`` bool, ``choice``, and ``template_version``.
    Raises :class:`CogneeIgnoreRequiredError` on deny/unwritable/invalid.
    """
    root = Path(root)
    if cogneeignore_present(root):
        return {
            "state": "present",
            "created": False,
            "choice": choice,
            "template_version": TEMPLATE_VERSION,
        }

    def block(code: str, message: str, *, error: bool = False) -> CogneeIgnoreRequiredError:
        log = logger.error if error else logger.warning
        log(
            "cogneeignore reconcile blocked (%s surface=%s root=%s choice=%s): %s",
            code,
            surface,
            root,
            choice,
            message,
        )
        return CogneeIgnoreRequiredError(
            message, code=code, root=str(root), remediation=_remediation(root)
        )

    if root.is_symlink():
        raise block(
            "cogneeignore_unwritable",
            f"`.cogneeignore` is required at {root / IGNORE_FILE_NAME}, but the target "
            "root is a symlink; Cognee will not write through it.",
            error=True,
        )
    zip_path = cogneeignore_zip_path(root)
    if zip_path is not None:
        raise block(
            "cogneeignore_compressed",
            f"A compressed template archive was detected at {zip_path}, but the gate "
            f"requires the uncompressed `.cogneeignore` at {root / IGNORE_FILE_NAME}. "
            "Unzip the archive in that folder first (it contains `.cogneeignore`; "
            "show hidden files if needed), then retry — folder sync/add can then proceed.",
        )
    if choice is None or choice == "deny":
        raise block(
            "cogneeignore_denied",
            f"`.cogneeignore` is required to ingest {root}. No file was found and "
            "creation was declined, so ingestion is blocked.",
        )
    if choice == "default":
        text = DEFAULT_COGNEEIGNORE_TEXT
    elif choice == "custom":
        text = custom_text if custom_text is not None else ""
    else:
        raise block(
            "cogneeignore_denied",
            f"Unknown cogneeignore choice {choice!r} for {root}; expected "
            "'default', 'custom', or 'deny'.",
        )

    invalid = validate_ignore_text(text)
    if invalid:
        detail = "; ".join(f"line {n}: {raw!r}" for n, raw in invalid)
        raise block(
            "cogneeignore_invalid",
            f"Custom `.cogneeignore` for {root} has invalid patterns ({detail}); "
            "no file was written.",
        )
    conflicts = reinclude_conflicts(text)
    if conflicts:
        raise block(
            "cogneeignore_invalid",
            f"Custom `.cogneeignore` for {root} re-includes globally denied "
            f"patterns: {', '.join(conflicts)}; no file was written.",
        )

    try:
        install_cogneeignore(root, text)
    except OSError as error:
        raise block(
            "cogneeignore_unwritable",
            f"`.cogneeignore` is required at {root / IGNORE_FILE_NAME} but Cognee "
            f"could not create it ({error.__class__.__name__}).",
            error=True,
        ) from error

    created = True
    logger.info(
        "Created `.cogneeignore` at %s (choice=%s surface=%s template_version=%s rules=%s)",
        root / IGNORE_FILE_NAME,
        choice,
        surface,
        TEMPLATE_VERSION,
        sum(1 for line in text.splitlines() if line.strip() and not line.startswith("#")),
    )
    return {
        "state": "created" if created else "present",
        "created": created,
        "choice": choice,
        "template_version": TEMPLATE_VERSION,
    }


_scoped_options: ContextVar[tuple[list[str] | None, bool]] = ContextVar(
    "cognee_ingest_ignore_options", default=(None, True)
)
_scoped_documents_only: ContextVar[bool] = ContextVar("cognee_ingest_documents_only", default=False)
_scoped_reconcile: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "cognee_ingest_cogneeignore_choice", default=(None, None)
)


@contextmanager
def ingest_ignore_scope(
    exclude: list[str] | None,
    use_default_ignores: bool,
    documents_only: bool = False,
    cogneeignore_choice: str | None = None,
    custom_cogneeignore_text: str | None = None,
) -> Iterator[None]:
    """Make the walk options the defaults of every directory walk inside the block.

    ``exclude``/``use_default_ignores`` are the ignore options; ``documents_only`` restricts a
    directory to its prose files (``.md``, ``.mdx``, ``.html``) wherever it is resolved, so the
    pipeline's own up-front expansion does not turn every file of a repository into a work item.
    ``cogneeignore_choice``/``custom_cogneeignore_text`` carry the FR-0033 reconcile decision.

    The pipeline resolves directories in places that add() does not call directly,
    so the options travel in context variables (copied into background tasks).
    """
    options_token = _scoped_options.set((exclude, use_default_ignores))
    documents_token = _scoped_documents_only.set(documents_only)
    reconcile_token = _scoped_reconcile.set((cogneeignore_choice, custom_cogneeignore_text))
    try:
        yield
    finally:
        _scoped_reconcile.reset(reconcile_token)
        _scoped_documents_only.reset(documents_token)
        _scoped_options.reset(options_token)


def scoped_ignore_options() -> tuple[list[str] | None, bool]:
    return _scoped_options.get()


def scoped_documents_only() -> bool:
    return _scoped_documents_only.get()


def scoped_reconcile_options() -> tuple[str | None, str | None]:
    return _scoped_reconcile.get()


def check_named_file_deny_rules(
    file_path: str | Path, include_global: bool = True
) -> tuple[bool, str, str]:
    """Evaluate deny rules for a directly named local file.

    Applies built-in rules always and global ``~/.cognee/.cogneeignore`` rules
    when ``include_global`` (strict ingest). Returns ``(denied, reason, detail)``.
    """
    path = Path(file_path)
    rules = list(_builtin_rules())
    if include_global:
        rules += _global_rules()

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


def check_upload_filename_deny_rules(
    filename: str, include_global: bool = True
) -> tuple[bool, str, str]:
    """Evaluate deny rules for the filename of an uploaded file.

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
    return check_named_file_deny_rules("/".join(segments), include_global=include_global)
