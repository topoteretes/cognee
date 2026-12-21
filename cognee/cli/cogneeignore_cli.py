"""FR-0033 CLI reconcile helpers: prompt, custom editor, and gate enforcement.

Shared by ``remember``, ``add``, presort, and the standalone ``ignore``
command so every folder ingest offers the same default/custom/deny choice
before anything is listed or written.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import cognee.cli.echo as fmt
from cognee.cli.exceptions import CliCommandInnerException
from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
from cognee.tasks.ingestion.ignore import (
    DEFAULT_COGNEEIGNORE_TEXT,
    IGNORE_FILE_NAME,
    TEMPLATE_VERSION,
    cogneeignore_present,
    reconcile_cogneeignore,
)

REMEDIATION = (
    "Create it with `cognee-cli ignore init <folder>`, choose 'default' with "
    "--cogneeignore default, or place any `.cogneeignore` (an empty one is "
    "accepted) at the folder root, then retry. If you download the template "
    "from the UI, unzip `cogneeignore.zip` in that folder (it contains "
    "`.cogneeignore`)."
)


def add_cogneeignore_flags(parser: argparse.ArgumentParser) -> None:
    """Add the shared FR-0033 reconcile flags to a command parser."""
    parser.add_argument(
        "--cogneeignore",
        choices=["default", "custom", "deny"],
        default=None,
        help=(
            "FR-0033: when a folder has no .cogneeignore, create the standard "
            "template ('default'), author a custom file in $EDITOR ('custom'), "
            "or block the ingest ('deny'). Default: prompt on a TTY, otherwise block."
        ),
    )
    parser.add_argument(
        "--cogneeignore-from",
        default=None,
        metavar="FILE",
        help="Copy this existing file into the target folder as its .cogneeignore (custom choice).",
    )


def _editor_custom_text() -> str | None:
    """Open $EDITOR on an empty temp file; return its text, or None if cancelled."""
    editor = os.environ.get("EDITOR", "vi")
    fd, temp_name = tempfile.mkstemp(prefix="cogneeignore-", suffix=".txt")
    os.close(fd)
    try:
        result = subprocess.run([*shlex.split(editor), temp_name], check=False)
        if result.returncode != 0:
            return None
        return Path(temp_name).read_text(encoding="utf-8")
    except OSError:
        return None
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass


def prompt_for_choice(root: Path) -> tuple[str, str | None]:
    """Ask the human default/custom/deny for a folder missing its ignore file."""
    rule_count = sum(
        1
        for line in DEFAULT_COGNEEIGNORE_TEXT.splitlines()
        if line.strip() and not line.startswith("#")
    )
    fmt.warning(f"No .{IGNORE_FILE_NAME} at {root / IGNORE_FILE_NAME}.")
    fmt.echo(
        f"Cognee would create the standard .{IGNORE_FILE_NAME} (template v{TEMPLATE_VERSION}, "
        f"{rule_count} rules: macOS/Windows/Linux OS junk, editor temps, caches, "
        "archives/binaries, secret filenames) in that folder before ingesting it."
    )
    while True:
        answer = input("Choose [1] default template, [2] custom (opens $EDITOR), [3] deny/block: ")
        answer = answer.strip().lower()
        if answer in ("1", "default"):
            return "default", None
        if answer in ("2", "custom"):
            text = _editor_custom_text()
            if text is None:
                fmt.error("Editor cancelled; treating as deny.")
                return "deny", None
            return "custom", text
        if answer in ("3", "deny", "cancel"):
            return "deny", None
        fmt.error("Please enter 1, 2, or 3.")


def _choice_from_args(args: argparse.Namespace, missing: list[Path]) -> tuple[str, str | None]:
    from_file = getattr(args, "cogneeignore_from", None)
    if from_file:
        text = Path(from_file).expanduser().read_text(encoding="utf-8")
        return "custom", text
    choice = getattr(args, "cogneeignore", None)
    if choice == "custom":
        text = _editor_custom_text()
        if text is None:
            return "deny", None
        return "custom", text
    if choice is not None:
        return choice, None
    if sys.stdin.isatty():
        return prompt_for_choice(missing[0])
    return "deny", None


def reconcile_cli_targets(
    args: argparse.Namespace,
    targets: list[str],
    *,
    dry_run: bool = False,
    surface: str = "cli",
) -> None:
    """Enforce the FR-0033 gate for local folder targets before an ingest.

    Installs the approved file at each missing target root. Raises
    ``CliCommandInnerException`` (non-zero CLI exit, stderr message) when the
    human denies, no TTY/flag is available, or installation fails.
    """
    missing = [
        Path(target).expanduser()
        for target in targets
        if isinstance(target, str) and Path(target).expanduser().is_dir()
    ]
    missing = [root for root in missing if not cogneeignore_present(root)]
    if not missing:
        return

    from cognee.tasks.ingestion.ignore import cogneeignore_zip_path

    compressed = {root: cogneeignore_zip_path(root) for root in missing}
    compressed = {root: z for root, z in compressed.items() if z is not None}
    if compressed:
        root, zip_path = next(iter(compressed.items()))
        message = (
            f"Compressed template detected at {zip_path}: unzip it in {root} first "
            "(it contains `.cogneeignore`; show hidden files if needed), then retry — "
            "folder sync/add can then proceed."
        )
        if dry_run:
            fmt.warning(message)
            return
        fmt.error(message)
        raise CliCommandInnerException(f"Blocked: {message}")

    if dry_run:
        fmt.warning(
            f"No .{IGNORE_FILE_NAME} at {missing[0] / IGNORE_FILE_NAME} — "
            "a real ingest would prompt to create the standard template there first."
        )
        return

    choice, custom_text = _choice_from_args(args, missing)
    if choice == "deny":
        raise CliCommandInnerException(
            f"Blocked: `.cogneeignore` is required to ingest {missing[0]} and creation "
            f"was declined or unavailable (non-interactive). {REMEDIATION}"
        )

    for root in missing:
        try:
            result = reconcile_cogneeignore(
                root, choice=choice, custom_text=custom_text, surface=surface
            )
        except CogneeIgnoreRequiredError as error:
            raise CliCommandInnerException(f"Blocked: {error}") from error
        if result["created"]:
            fmt.success(f"Created .{IGNORE_FILE_NAME} at {root / IGNORE_FILE_NAME}")
