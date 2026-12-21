import argparse
import asyncio

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.exceptions import CliCommandException, CliCommandInnerException
from cognee.cli.reference import SupportsCliCommand
from cognee.modules.data.constants import DEFAULT_DATASET_NAME


class AddCommand(SupportsCliCommand):
    command_string = "add"
    help_string = "Add data to Cognee for knowledge graph processing"
    docs_url = DEFAULT_DOCS_URL
    description = """
Add data to Cognee for knowledge graph processing.

This is the first step in the Cognee workflow - it ingests raw data and prepares it
for processing. The function accepts various data formats including text, files, and
binary streams, then stores them in a specified dataset for further processing.

Supported Input Types:
- **Text strings**: Direct text content
- **File paths**: Local file paths (absolute paths starting with "/")
- **File URLs**: "file:///absolute/path" or "file://relative/path"
- **S3 paths**: "s3://bucket-name/path/to/file"
- **Lists**: Multiple files or text strings in a single call

Supported File Formats:
- Text files (.txt, .md, .csv)
- PDFs (.pdf)
- Images (.png, .jpg, .jpeg) - extracted via OCR/vision models
- Audio files (.mp3, .wav) - transcribed to text
- Code files (.py, .js, .ts, etc.) - parsed for structure and content
- Office documents (.docx, .pptx)

After adding data, use `cognee cognify` to process it into knowledge graphs.
    """

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "data",
            nargs="+",
            help="Data to add: text content, file paths (/path/to/file), file URLs (file://path), S3 paths (s3://bucket/file), or mix of these",
        )
        parser.add_argument(
            "--dataset-name",
            "-d",
            default=DEFAULT_DATASET_NAME,
            help="Dataset name to organize your data (default: main_dataset)",
        )
        parser.add_argument(
            "--exclude",
            action="append",
            metavar="PATTERN",
            help=(
                "Gitignore-style pattern to skip when a directory is walked (repeatable). "
                "Files named directly are never skipped."
            ),
        )
        parser.add_argument(
            "--no-default-ignores",
            action="store_true",
            help=(
                "Do not skip the built-in junk (.DS_Store, .git/, .env, __pycache__/, "
                "node_modules/, ...) when walking a directory"
            ),
        )
        from cognee.cli.cogneeignore_cli import add_cogneeignore_flags

        add_cogneeignore_flags(parser)
        parser.add_argument(
            "--documents-only",
            action="store_true",
            help="Repository inputs emit only .md, .mdx, and .html files.",
        )

    def execute(self, args: argparse.Namespace) -> None:
        try:
            # Import cognee here to avoid circular imports
            import cognee
            from cognee.cli.cogneeignore_cli import reconcile_cli_targets

            reconcile_cli_targets(args, [str(item) for item in args.data], surface="cli")

            fmt.echo(f"Adding {len(args.data)} item(s) to dataset '{args.dataset_name}'...")

            # Run the async add function
            async def run_add():
                try:
                    from cognee.cli.user_resolution import resolve_cli_user

                    user = await resolve_cli_user(getattr(args, "user_id", None))

                    # Pass all data items as a list to cognee.add if multiple items
                    if len(args.data) == 1:
                        data_to_add = args.data[0]
                    else:
                        data_to_add = args.data

                    fmt.echo("Processing data...")
                    ignore_kwargs = {}
                    if getattr(args, "exclude", None):
                        ignore_kwargs["exclude"] = args.exclude
                    if getattr(args, "no_default_ignores", False):
                        ignore_kwargs["use_default_ignores"] = False
                    if getattr(args, "documents_only", False):
                        ignore_kwargs["documents_only"] = True
                    await cognee.add(
                        data=data_to_add,
                        dataset_name=args.dataset_name,
                        user=user,
                        **ignore_kwargs,
                    )
                    fmt.success(f"Successfully added data to dataset '{args.dataset_name}'")
                except Exception as e:
                    raise CliCommandInnerException(f"Failed to add data: {e!s}") from e

            asyncio.run(run_add())

        except Exception as e:
            if isinstance(e, CliCommandInnerException):
                raise CliCommandException(str(e), error_code=1) from e
            raise CliCommandException(f"Failed to add data: {e!s}", error_code=1) from e
