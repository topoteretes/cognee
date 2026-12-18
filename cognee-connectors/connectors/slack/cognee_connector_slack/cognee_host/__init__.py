"""Plugs the Slack connector into a cognee server.

Everything under ``cognee_host/`` may import cognee; it is installed with the
``cognee`` extra (``pip install "cognee-connector-slack[cognee]"``). The package
``__init__`` never imports this subpackage, and nothing here runs at import: a
host calls :func:`register` and mounts what :func:`routers` lists. The Slack app
itself is :mod:`cognee_connector_slack.app`, which imports no host; this subpackage
is its ``SlackHost`` on cognee (:mod:`.host`) with the routes, the sync and the
OAuth adapters.

Copied from cognee.modules.integrations.slack.__init__ (cognee dev, 2026-11-12),
whose import-time ``use_integration`` calls became the explicit :func:`register`;
the two routers cognee's ``api/client.py`` mounted by hand are what :func:`routers`
returns.
"""

from __future__ import annotations

# Imported eagerly on purpose. ``routers`` is both the submodule that holds the
# route factories and the function a host calls, and importing a submodule binds
# it as an attribute of its package — a function of the same name defined here
# would be replaced by the module the first time anything imported
# ``cognee_connector_slack.cognee_host.routers`` (a test patching a route's
# collaborators does). Re-exporting the function after that import is what makes
# ``from cognee_connector_slack.cognee_host import routers`` the function,
# whatever was imported first.
from cognee_connector_slack.cognee_host.routers import routers


def register() -> None:
    """Register the Slack app and Sign in with Slack with cognee's integration registry."""
    from cognee.modules.integrations.registry import use_integration

    from cognee_connector_slack.cognee_host.adapter import SlackIntegration
    from cognee_connector_slack.cognee_host.member_link import SlackMemberIntegration

    use_integration(SlackIntegration())
    # Sign in with Slack, which links one member to the cognee user who started it.
    use_integration(SlackMemberIntegration())


__all__ = ["register", "routers"]
