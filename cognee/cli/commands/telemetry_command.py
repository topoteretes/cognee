import argparse

import cognee.cli.echo as fmt
from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.exceptions import CliCommandException
from cognee.cli.reference import SupportsCliCommand
from cognee.shared.utils import telemetry_pseudonym


class TelemetryCommand(SupportsCliCommand):
    command_string = "telemetry"
    help_string = "Telemetry helpers (pseudonymize sensitive values locally)"
    docs_url = DEFAULT_DOCS_URL
    description = """
Telemetry helpers.

Subcommands:
  pseudonym   Generate the local telemetry pseudonym for a value
"""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        sub = parser.add_subparsers(dest="telemetry_action", title="actions")
        p_pseudonym = sub.add_parser(
            "pseudonym", help="Generate the local telemetry pseudonym for a value"
        )
        p_pseudonym.add_argument("value", help="Sensitive value to pseudonymize")

    def execute(self, args: argparse.Namespace) -> None:
        action = getattr(args, "telemetry_action", None)
        if action != "pseudonym":
            fmt.error("No telemetry action specified. Use --help to see available actions.")
            raise CliCommandException("No telemetry action specified", error_code=1)

        try:
            fmt.echo(telemetry_pseudonym(args.value))
        except RuntimeError as error:
            raise CliCommandException(str(error), error_code=1) from error
