import argparse
import asyncio
import json

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.exceptions import CliCommandException
from cognee.cli.reference import SupportsCliCommand


class SessionsCommand(SupportsCliCommand):
    command_string = "sessions"
    help_string = "View conversation sessions and Q&A history"
    docs_url = DEFAULT_DOCS_URL
    description = """
View and manage Cognee conversation sessions.

Subcommands:
  get       Retrieve Q&A entries from a session
  delete    Delete a session and everything stored for it
  evaluate-judge
            Check the learning-value judge against the lessons distillation stored
"""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        sub = parser.add_subparsers(dest="sessions_action", title="actions")

        p_get = sub.add_parser("get", help="Retrieve session Q&A history")
        p_get.add_argument(
            "session_id",
            nargs="?",
            default=None,
            help="Session ID (default: the default session)",
        )
        p_get.add_argument(
            "-n",
            "--last-n",
            type=int,
            default=None,
            help="Return only the last N entries",
        )
        p_get.add_argument(
            "-f",
            "--format",
            choices=["pretty", "json"],
            default="pretty",
            dest="output_format",
            help="Output format (default: pretty)",
        )

        p_delete = sub.add_parser(
            "delete",
            help="Delete a session: its Q&A, traces, context and dashboard rows",
        )
        p_delete.add_argument("session_id", help="Session ID to delete")
        p_delete.add_argument(
            "--force", "-f", action="store_true", help="Skip the confirmation prompt"
        )

        p_judge = sub.add_parser(
            "evaluate-judge",
            help="Run the learning-value judge over distilled sessions and report "
            "precision, recall, saving and calibration (writes nothing)",
        )
        p_judge.add_argument("dataset", help="Dataset name or id the sessions were distilled into")
        p_judge.add_argument(
            "--project",
            action="append",
            default=None,
            metavar="NODE_SET",
            help="Only sessions pinned to exactly these node sets (repeat per set); "
            "omit for every project",
        )
        p_judge.add_argument(
            "--turn-by-turn",
            action="store_true",
            help="Also judge every turn on its own (one more LLM call per turn)",
        )
        p_judge.add_argument(
            "-f",
            "--format",
            choices=["pretty", "json"],
            default="pretty",
            dest="output_format",
            help="Output format (default: pretty)",
        )

    def execute(self, args: argparse.Namespace) -> None:
        action = getattr(args, "sessions_action", None)
        if not action:
            fmt.error("No action specified. Use --help to see available actions.")
            raise CliCommandException("No action specified", error_code=1)

        if action == "get":
            self._get(args)
        elif action == "delete":
            self._delete(args)
        elif action == "evaluate-judge":
            self._evaluate_judge(args)

    def _evaluate_judge(self, args: argparse.Namespace) -> None:
        async def run():
            from cognee.cli.user_resolution import resolve_cli_user
            from cognee.modules.session_distillation.learning_judge_evaluation import (
                evaluate_learning_judge,
                render_evaluation,
            )

            user = await resolve_cli_user(getattr(args, "user_id", None))
            report = await evaluate_learning_judge(
                args.dataset,
                user,
                project_node_sets_scope=args.project,
                turn_by_turn=args.turn_by_turn,
            )
            if args.output_format == "json":
                fmt.echo(json.dumps(report.model_dump(mode="json"), indent=2))
            else:
                fmt.echo(render_evaluation(report))

        asyncio.run(run())

    def _delete(self, args: argparse.Namespace) -> None:
        sid = args.session_id
        if not args.force and not fmt.confirm(
            f"Delete session '{sid}' and everything stored for it?"
        ):
            fmt.echo("Deletion cancelled.")
            return

        async def run() -> bool:
            from cognee.api.v1.session import delete_session
            from cognee.cli.user_resolution import resolve_cli_user

            user = await resolve_cli_user(getattr(args, "user_id", None))
            return await delete_session(session_id=sid, user=user)

        if not asyncio.run(run()):
            fmt.error(f"No session '{sid}' found.")
            raise CliCommandException(f"No session '{sid}' found", error_code=1)
        fmt.success(f"Deleted session '{sid}'.")

    def _get(self, args: argparse.Namespace) -> None:
        async def run():
            from cognee.api.v1.session import get_session
            from cognee.cli.user_resolution import resolve_cli_user

            user = await resolve_cli_user(getattr(args, "user_id", None))
            sid = args.session_id

            entries = await get_session(
                session_id=sid,
                last_n=args.last_n,
                user=user,
            )
            if not entries:
                fmt.echo(f"No entries in session '{sid}'.")
                return

            if args.output_format == "json":
                fmt.echo(
                    json.dumps(
                        [e.model_dump(mode="json") for e in entries],
                        indent=2,
                        default=str,
                    )
                )
                return

            for entry in entries:
                fmt.echo(f"[{entry.qa_id or 'no-id'}]")
                if hasattr(entry, "question") and entry.question:
                    fmt.echo(f"  Q: {entry.question}")
                if hasattr(entry, "answer") and entry.answer:
                    fmt.echo(f"  A: {entry.answer}")
                if hasattr(entry, "feedback_score") and entry.feedback_score is not None:
                    fmt.echo(f"  Score: {entry.feedback_score}")
                if hasattr(entry, "feedback_text") and entry.feedback_text:
                    fmt.echo(f"  Feedback: {entry.feedback_text}")
                fmt.echo("")

        asyncio.run(run())
