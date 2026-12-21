import argparse
import sys
from pathlib import Path

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.cogneeignore_cli import REMEDIATION, prompt_for_choice
from cognee.cli.exceptions import CliCommandException, CliCommandInnerException
from cognee.cli.reference import SupportsCliCommand
from cognee.modules.ingestion.exceptions import CogneeIgnoreRequiredError
from cognee.shared.logging_utils import get_logger

logger = get_logger()


class IgnoreCommand(SupportsCliCommand):
    command_string = "ignore"
    help_string = "Manage the .cogneeignore file Cognee requires at every ingested folder root"
    docs_url = DEFAULT_DOCS_URL
    description = """
The `cognee ignore` command manages the `.cogneeignore` file that every
folder ingestion requires at its root (FR-0033). Cognee never reads or
modifies `.gitignore`.

- `init <folder>` creates the standard template (or a custom file) at
  `<folder>/.cogneeignore` after confirmation.
- `check <folder>` reports whether the file exists and is valid, and how
  many files an ingest would keep.
"""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        subparsers = parser.add_subparsers(dest="ignore_action", help="Ignore actions")

        init_parser = subparsers.add_parser("init", help="Create a .cogneeignore at a folder root")
        init_parser.add_argument("path", help="Folder to create .cogneeignore in")
        init_parser.add_argument(
            "--from",
            dest="from_file",
            default=None,
            metavar="FILE",
            help="Copy this existing file as the custom .cogneeignore",
        )
        init_parser.add_argument(
            "--yes",
            action="store_true",
            help="Create the standard template without prompting",
        )

        check_parser = subparsers.add_parser(
            "check", help="Report .cogneeignore state and ingestable file count"
        )
        check_parser.add_argument("path", help="Folder to check")

    def execute(self, args: argparse.Namespace) -> None:
        try:
            if not getattr(args, "ignore_action", None):
                fmt.error("Please specify an ignore action: init, check")
                return
            if args.ignore_action == "init":
                self._handle_init(args)
            elif args.ignore_action == "check":
                self._handle_check(args)
            else:
                fmt.error(f"Unknown ignore action: {args.ignore_action}")
        except CliCommandInnerException as e:
            raise CliCommandException(str(e), error_code=1) from e
        except CogneeIgnoreRequiredError as e:
            raise CliCommandException(f"Blocked: {e}", error_code=1) from e

    def _handle_init(self, args: argparse.Namespace) -> None:
        from cognee.tasks.ingestion.ignore import (
            cogneeignore_present,
            reconcile_cogneeignore,
        )

        root = Path(args.path).expanduser()
        if not root.is_dir():
            raise CliCommandInnerException(f"Not a folder: {root}")
        if cogneeignore_present(root):
            fmt.echo(f".cogneeignore already exists at {root / '.cogneeignore'} (left unchanged).")
            return
        from cognee.tasks.ingestion.ignore import cogneeignore_zip_path

        zip_path = cogneeignore_zip_path(root)
        if zip_path is not None:
            raise CliCommandInnerException(
                f"Blocked: compressed template detected at {zip_path}: unzip it in "
                f"{root} first (it contains `.cogneeignore`; show hidden files if "
                "needed), then retry — folder sync/add can then proceed."
            )

        if args.from_file:
            choice, custom_text = (
                "custom",
                Path(args.from_file).expanduser().read_text(encoding="utf-8"),
            )
        elif args.yes:
            choice, custom_text = "default", None
        elif sys.stdin.isatty():
            choice, custom_text = prompt_for_choice(root)
            if choice == "deny":
                raise CliCommandInnerException(
                    f"Blocked: creation declined for {root}. {REMEDIATION}"
                )
        else:
            raise CliCommandInnerException(
                f"Blocked: no .cogneeignore at {root} and no TTY to approve creation. {REMEDIATION}"
            )

        reconcile_cogneeignore(root, choice=choice, custom_text=custom_text, surface="cli")
        fmt.success(f"Created .cogneeignore at {root / '.cogneeignore'}")

    def _handle_check(self, args: argparse.Namespace) -> None:
        from cognee.tasks.ingestion.ignore import (
            TEMPLATE_VERSION,
            cogneeignore_present,
            reinclude_conflicts,
            validate_ignore_text,
        )
        from cognee.tasks.ingestion.resolve_data_directories import list_local_directory_files

        root = Path(args.path).expanduser()
        if not root.is_dir():
            raise CliCommandInnerException(f"Not a folder: {root}")
        target = root / ".cogneeignore"
        if not cogneeignore_present(root):
            from cognee.tasks.ingestion.ignore import cogneeignore_zip_path

            zip_path = cogneeignore_zip_path(root)
            if zip_path is not None:
                fmt.warning(
                    f"Compressed template detected at {zip_path}: unzip it in {root} "
                    "first (it contains `.cogneeignore`; show hidden files if needed) — "
                    "folder sync/add can then proceed."
                )
                return
            fmt.warning(f"No .cogneeignore at {target} — folder ingestion would prompt/block.")
            fmt.note(REMEDIATION)
            return

        text = target.read_text(encoding="utf-8", errors="replace")
        invalid = validate_ignore_text(text)
        conflicts = reinclude_conflicts(text)
        generated = f"cognee:generated v{TEMPLATE_VERSION}" in text
        fmt.echo(
            f".cogneeignore present at {target}" + (" (standard template)." if generated else ".")
        )
        if invalid:
            fmt.error("Invalid patterns:")
            for number, raw in invalid:
                fmt.echo(f"  line {number}: {raw!r}")
        if conflicts:
            fmt.error("Re-includes globally denied patterns: " + ", ".join(conflicts))
        kept = list_local_directory_files(root, True, ingesting=False)
        fmt.echo(f"Ingest would keep {len(kept)} file(s) under {root}.")
