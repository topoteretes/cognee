"""Registry of installed third-party OAuth integrations.

Mirrors the ``supported_databases``/``use_vector_adapter`` seam already used
by the graph and vector adapters: a plain module-level dict, populated by
``use_integration()`` at provider-package import time, never by this module
importing providers itself. A provider package that is never imported simply
never registers — callers get an unregistered ``KeyError`` at lookup, not an
import error at startup. All in-tree providers (Slack, GitHub, Linear) use
only core dependencies and register unconditionally from their
``__init__.py``; an out-of-tree provider with optional dependencies would
gate its own import instead.
"""

from cognee.modules.integrations.base import Integration

supported_integrations: dict[str, Integration] = {}


def use_integration(integration: Integration) -> None:
    """Register ``integration`` under its own ``provider`` name."""
    supported_integrations[integration.provider] = integration


def get_integration(provider: str) -> Integration:
    """Look up a registered integration by provider name.

    Raises:
        KeyError: ``provider`` isn't registered — the caller (the generic
        integrations router) translates this into a 404, not a 500, since an
        unknown provider in the URL is a client error, not a server fault.
    """
    return supported_integrations[provider]
