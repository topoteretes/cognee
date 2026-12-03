import argparse
import asyncio
import os

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.config import CHUNKER_CHOICES, PROCESSING_MODE_CHOICES, positive_int
from cognee.cli.exceptions import CliCommandException, CliCommandInnerException
from cognee.cli.hints import hint_recall
from cognee.cli.reference import SupportsCliCommand


class CognifyCommand(SupportsCliCommand):
    command_string = "cognify"
    help_string = "Transform ingested data into a structured knowledge graph"
    docs_url = DEFAULT_DOCS_URL
    description = """
Transform ingested data into a structured knowledge graph.

This is the core processing step in Cognee that converts raw text and documents
into an intelligent knowledge graph. It analyzes content, extracts entities and
relationships, and creates semantic connections for enhanced search and reasoning.

Processing Pipeline:
1. **Document Classification**: Identifies document types and structures
2. **Permission Validation**: Ensures user has processing rights
3. **Text Chunking**: Breaks content into semantically meaningful segments
4. **Entity Extraction**: Identifies key concepts, people, places, organizations
5. **Relationship Detection**: Discovers connections between entities
6. **Graph Construction**: Builds semantic knowledge graph with embeddings
7. **Content Summarization**: Creates text summaries for navigation

After successful cognify processing, use `cognee search` to query the knowledge graph.
    """

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--datasets",
            "-d",
            nargs="*",
            help="Dataset name(s) to process. Processes all available data if not specified. Can be multiple: --datasets dataset1 dataset2",
        )
        parser.add_argument(
            "--chunk-size",
            type=int,
            help="Maximum tokens per chunk. Auto-calculated based on LLM if not specified (~512-8192 tokens)",
        )
        parser.add_argument(
            "--ontology-file",
            help="Path to RDF/OWL ontology file for domain-specific entity types. "
            "Multiple files can be given as a comma-separated list.",
        )
        parser.add_argument(
            "--chunker",
            choices=CHUNKER_CHOICES,
            default=None,
            help="Text chunking strategy (default: the DEFAULT_CHUNKER setting, TextChunker "
            "when unset)",
        )
        parser.add_argument(
            "--background",
            "-b",
            action="store_true",
            help="Run processing in background and return immediately (recommended for large datasets)",
        )
        parser.add_argument(
            "--verbose", "-v", action="store_true", help="Show detailed progress information"
        )
        parser.add_argument(
            "--chunks-per-batch",
            type=positive_int,
            help="Number of chunks to process per task batch (try 50 for large single documents).",
        )
        parser.add_argument(
            "--data-per-batch",
            type=positive_int,
            help="Maximum data items processed concurrently within a dataset (default: 20).",
        )
        parser.add_argument(
            "--processing-mode",
            choices=PROCESSING_MODE_CHOICES,
            help=(
                "'sequential' processes one data item and one GLiNER runtime batch at a "
                "time, for low-memory hosts; --chunks-per-batch may be raised with it. Default: "
                "the COGNIFY_PROCESSING_MODE setting (parallel). Cannot be combined with "
                "--data-per-batch above 1."
            ),
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Estimate LLM token usage and cost without running extraction",
        )

    def execute(self, args: argparse.Namespace) -> None:
        try:
            # Import cognee here to avoid circular imports
            import cognee

            if args.ontology_file:
                missing = [
                    path.strip()
                    for path in args.ontology_file.split(",")
                    if not os.path.isfile(path.strip())
                ]
                if missing:
                    raise CliCommandInnerException(f"Ontology file not found: {', '.join(missing)}")

            # Prepare datasets parameter
            datasets = args.datasets if args.datasets else None
            dataset_msg = f" for datasets {datasets}" if datasets else " for all available data"
            dry_run = getattr(args, "dry_run", False)
            action = "Estimating cognification" if dry_run else "Starting cognification"
            fmt.echo(f"{action}{dataset_msg}...")

            if args.verbose and not dry_run:
                fmt.note("This process will analyze your data and build knowledge graphs.")
                fmt.note("Depending on data size, this may take several minutes.")
                if args.background:
                    fmt.note(
                        "Running in background mode - the process will continue after this command exits."
                    )

            # Prepare chunker parameter - will be handled in the async function

            # Run the async cognify function
            async def run_cognify():
                try:
                    from cognee.cli.user_resolution import resolve_cli_user

                    user = await resolve_cli_user(getattr(args, "user_id", None))

                    # Import chunker classes here
                    from cognee.modules.chunking.TextChunker import TextChunker

                    chunker_class = TextChunker if args.chunker == "TextChunker" else None
                    if args.chunker == "LangchainChunker":
                        try:
                            from cognee.modules.chunking.LangchainChunker import LangchainChunker

                            chunker_class = LangchainChunker
                        except ImportError as error:
                            raise CliCommandInnerException(
                                "LangchainChunker needs langchain: pip install 'cognee[langchain]'"
                            ) from error
                    elif args.chunker == "CsvChunker":
                        try:
                            from cognee.modules.chunking.CsvChunker import CsvChunker

                            chunker_class = CsvChunker
                        except ImportError as error:
                            raise CliCommandInnerException(
                                f"CsvChunker could not be imported: {error}"
                            ) from error

                    # Translate --ontology-file into the canonical ontology Config
                    # structure, built with the same factory cognify() uses for
                    # its env-based fallback.
                    config = None
                    if args.ontology_file:
                        from cognee.modules.ontology.get_default_ontology_resolver import (
                            get_ontology_resolver_from_env,
                        )

                        config = {
                            "ontology_config": {
                                "ontology_resolver": get_ontology_resolver_from_env(
                                    ontology_resolver="rdflib",
                                    matching_strategy="fuzzy",
                                    ontology_file_path=args.ontology_file,
                                )
                            }
                        }

                    processing_kwargs = {}
                    if getattr(args, "data_per_batch", None) is not None:
                        processing_kwargs["data_per_batch"] = args.data_per_batch
                    if getattr(args, "processing_mode", None) is not None:
                        processing_kwargs["processing_mode"] = args.processing_mode

                    result = await cognee.cognify(
                        datasets=datasets,
                        user=user,
                        chunker=chunker_class,
                        chunk_size=args.chunk_size,
                        config=config,
                        run_in_background=args.background,
                        chunks_per_batch=getattr(args, "chunks_per_batch", None),
                        dry_run=dry_run,
                        # Only when set, so an omitted flag leaves the call unchanged.
                        **processing_kwargs,
                    )
                    return result
                except Exception as e:
                    raise CliCommandInnerException(f"Failed to cognify: {e!s}") from e

            result = asyncio.run(run_cognify())

            if dry_run:
                fmt.echo(str(result))
                return

            if args.background:
                fmt.success("Cognification started in background!")
                if args.verbose and result:
                    fmt.echo(
                        "Background processing initiated. Use pipeline monitoring to track progress."
                    )
            else:
                fmt.success("Cognification completed successfully!")
                if args.verbose and result:
                    fmt.echo(f"Processing results: {result}")

            # The hint uses the first dataset supplied or a placeholder so it
            # copy-pastes cleanly when the user targeted all data.
            hint_dataset = args.datasets[0] if args.datasets else "<dataset-name>"
            hint_recall(hint_dataset)

        except Exception as e:
            if isinstance(e, CliCommandInnerException):
                raise CliCommandException(str(e), error_code=1) from e
            raise CliCommandException(f"Error during cognification: {e!s}", error_code=1) from e
