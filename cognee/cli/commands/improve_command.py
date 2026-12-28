import argparse
import asyncio
from typing import Any, Optional, get_args

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.exceptions import CliCommandException, CliCommandInnerException
from cognee.cli.reference import SupportsCliCommand
from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.shared.distillation import DistillationMode


def _field(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from an ``ImproveResult``/``StageResult`` or its JSON dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def format_stage_line(stage: Any) -> str:
    """One CLI line for one stage: name, status, then the shared detail text.

    Accepts a ``StageResult`` (in-process) or its serialized dict (``--api-url``).
    """
    from cognee.modules.improve.result import stage_detail_text

    name = str(_field(stage, "stage", "?"))
    status = str(_field(stage, "status", "?"))
    details = []
    detail = stage_detail_text(stage)
    if detail:
        details.append(detail)
    duration_ms = _field(stage, "duration_ms") or 0
    if duration_ms:
        details.append(f"{int(duration_ms)} ms")
    detail_text = f"  {'; '.join(details)}" if details else ""
    return f"  {name:<24} {status:<18}{detail_text}"


def print_improve_result(result: Any, background: bool = False) -> None:
    """Print the outcome of an improve run: a headline plus one line per stage."""
    if background:
        fmt.success("Improvement started in background!")
        return

    status = _field(result, "status")
    stages = _field(result, "stages") or []

    if status == "errored":
        fmt.warning("Knowledge graph improvement finished with errors.")
    elif status == "skipped":
        fmt.warning("Nothing to improve: every stage was skipped.")
    else:
        fmt.success("Knowledge graph improved successfully!")

    for stage in stages:
        fmt.echo(format_stage_line(stage))

    error = _field(result, "error")
    if error and status == "errored" and not any(_field(s, "error") == error for s in stages):
        fmt.echo(f"  error: {error}")


class ImproveCommand(SupportsCliCommand):
    command_string = "improve"
    help_string = "Enrich and improve the knowledge graph"
    docs_url = DEFAULT_DOCS_URL
    description = """
Enrich and improve the knowledge graph.

Runs the self-improvement loop over a dataset: ten stages in a fixed order,
each of which first declines work it cannot do (no LLM calls) and then runs.
Stages 1-8 (feedback weights, session Q&A / trace persistence, agent context,
distillation, user preferences, truth subspace, judging stored coding lessons)
need --session-ids. Judging stored coding lessons also needs the project's
checkout, which only the SDK and the HTTP API take (improve(checkout=...)); from
this command the stage is skipped with no_checkout. The truth
subspace is an opt-in flag; conflict review runs by default
(--no-review-conflicts turns it off) and is skipped without an LLM, and the
global context index runs by default (IMPROVE_GLOBAL_CONTEXT_INDEX). The
result prints one line per stage.
    """

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--dataset-name",
            "-d",
            default=DEFAULT_DATASET_NAME,
            help="Dataset name (default: main_dataset)",
        )
        parser.add_argument(
            "--dataset-id",
            help="Dataset UUID (alternative to --dataset-name)",
        )
        parser.add_argument(
            "--node-name",
            nargs="*",
            help="Deprecated and ignored (it scoped the removed triplet-enrichment stage)",
        )
        parser.add_argument(
            "--session-ids",
            "-s",
            nargs="+",
            help="Session IDs whose feedback and Q&A content should be bridged into the permanent graph",
        )
        parser.add_argument(
            "--distillation-mode",
            choices=get_args(DistillationMode),
            help="Override DISTILLATION_MODE for all sessions in this run",
        )
        parser.add_argument(
            "--feedback-alpha",
            type=float,
            default=None,
            help=(
                "Learning rate in (0, 1] for feedback weight updates "
                "(default: IMPROVE_FEEDBACK_ALPHA, 0.1)"
            ),
        )
        parser.add_argument(
            "--build-global-context-index",
            action="store_true",
            help=(
                "Build the global context index for this run even if "
                "IMPROVE_GLOBAL_CONTEXT_INDEX is false (default: follow that setting)"
            ),
        )
        parser.add_argument(
            "--build-truth-subspace",
            action="store_true",
            help=(
                "Build the truth subspace from the sessions' distilled learnings "
                "(opt-in stage; needs --session-ids and a backend with truth state)"
            ),
        )
        parser.add_argument(
            "--review-conflicts",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Review conflicts using source documents and dates "
                "(default: IMPROVE_REVIEW_CONFLICTS, true; skipped without an LLM)"
            ),
        )
        parser.add_argument(
            "--background",
            "-b",
            action="store_true",
            help=(
                "Run all stages as one background task. The CLI waits for it to "
                "finish before exiting (a short-lived process cannot outlive its "
                "own background work); with a remote server the server owns the "
                "task and the CLI returns immediately"
            ),
        )

    def execute(self, args: argparse.Namespace) -> None:
        try:
            import cognee

            dataset = args.dataset_id if args.dataset_id else args.dataset_name
            fmt.echo(f"Improving knowledge graph for dataset '{dataset}'...")

            feedback_alpha: float | None = getattr(args, "feedback_alpha", None)
            # The flag only forces the stage on; absent, improve() follows its config.
            build_global_context_index = (
                True if getattr(args, "build_global_context_index", False) else None
            )
            build_truth_subspace = bool(getattr(args, "build_truth_subspace", False))
            review_conflicts = getattr(args, "review_conflicts", None)
            if getattr(args, "node_name", None) is not None:
                fmt.warning("--node-name is deprecated and ignored.")

            async def run_improve():
                try:
                    from uuid import UUID

                    dataset_arg = UUID(args.dataset_id) if args.dataset_id else args.dataset_name

                    improve_kwargs = {}
                    if feedback_alpha is not None:
                        improve_kwargs["feedback_alpha"] = feedback_alpha
                    if getattr(args, "distillation_mode", None) is not None:
                        improve_kwargs["distillation_mode"] = args.distillation_mode

                    result = await cognee.improve(
                        dataset=dataset_arg,
                        session_ids=args.session_ids,
                        build_global_context_index=build_global_context_index,
                        build_truth_subspace=build_truth_subspace,
                        review_conflicts=review_conflicts,
                        run_in_background=args.background,
                        **improve_kwargs,
                    )
                    if args.background:
                        # A short-lived CLI process cannot outlive its own
                        # background work: asyncio.run closes the loop on
                        # return, so wait for the detached run here. A remote
                        # server owns its task; its still-running result has
                        # nothing to wait on and passes through untouched.
                        result = await result.wait()
                    return result
                except Exception as e:
                    raise CliCommandInnerException(f"Failed to improve: {e!s}") from e

            result = asyncio.run(run_improve())

            still_running = bool(args.background) and _field(result, "status") == "running"
            print_improve_result(result, background=still_running)

        except Exception as e:
            if isinstance(e, CliCommandInnerException):
                raise CliCommandException(str(e), error_code=1) from e
            raise CliCommandException(f"Error improving: {e!s}", error_code=1) from e
