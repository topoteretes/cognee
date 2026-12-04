import argparse

from cognee.cli import DEFAULT_DOCS_URL
from cognee.cli.exceptions import CliCommandException
from cognee.cli.reference import SupportsCliCommand


class CancelCommand(SupportsCliCommand):
    command_string = "cancel"
    help_string = "Cancel a dataset's running background cognify run on an API server"
    docs_url = DEFAULT_DOCS_URL
    description = """
Cancel the running background cognify run of a dataset on a Cognee API server.

The server returns as soon as the cancel is requested. The run then rolls back
the items it had not finished, keeps the ones it completed, and closes as errored
with CancelledPipelineRunError; a new cognify on the dataset skips the completed
items. Only runs started with run_in_background=true can be cancelled.

Runs live in the server process, so this command needs --api-url:

  cognee-cli --api-url http://127.0.0.1:8000 cancel --dataset my_dataset
    """

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--dataset", help="Name of the dataset whose run to cancel")
        parser.add_argument("--dataset-id", help="UUID of the dataset whose run to cancel")

    def execute(self, args: argparse.Namespace) -> None:
        # Reached only without --api-url (api_dispatch handles that mode): a CLI
        # process never drives the server's runs, so there is nothing to cancel here.
        raise CliCommandException(
            "cancel needs --api-url: cognify runs execute in the API server, e.g. "
            "cognee-cli --api-url http://127.0.0.1:8000 cancel --dataset <name>",
            error_code=1,
        )
