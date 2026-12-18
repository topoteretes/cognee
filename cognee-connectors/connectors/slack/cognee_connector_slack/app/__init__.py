"""The Slack ``@cognee`` app, whatever server it runs on.

Commands, replies and Block Kit, the event and interactive dispatch, the privacy scope of
an answer and the Slack Web API calls live here; everything a server keeps (the connection,
member links, memory, sessions, the channel sync) is reached through one protocol,
:class:`~cognee_connector_slack.app.host.SlackHost`. A server hands its host to the
dispatchers: :func:`~cognee_connector_slack.app.events.handle_slack_event` and
:func:`~cognee_connector_slack.app.interactive.handle_slack_interactive`.

Nothing here imports cognee; ``tests/unit/test_slack_app_is_host_free.py`` holds that.
"""

from cognee_connector_slack.app.host import (
    Answer,
    AskResult,
    AskScope,
    MemoryDatasets,
    SlackAccountNotFoundError,
    SlackConnection,
    SlackHost,
    SyncFacts,
)

__all__ = [
    "Answer",
    "AskResult",
    "AskScope",
    "MemoryDatasets",
    "SlackAccountNotFoundError",
    "SlackConnection",
    "SlackHost",
    "SyncFacts",
]
