"""Local folder connector package.

Lightweight on purpose: ``integrations.models`` imports this package's
models while ``integrations.credentials`` is still initializing, so the
adapter (which imports the service, which needs the credential store) is
loaded lazily — importing ``integration`` registers the provider, exactly
as the server entrypoint does.
"""

from typing import Any

from cognee.modules.integrations.local_folder.models import (
    LocalFolderSourceMember,
    LocalFolderSyncRun,
    LocalFolderSyncRunFile,
)

__all__ = [
    "LocalFolderIntegration",
    "LocalFolderSourceMember",
    "LocalFolderSyncRun",
    "LocalFolderSyncRunFile",
]


def __getattr__(name: str) -> Any:
    if name == "LocalFolderIntegration":
        from cognee.modules.integrations.local_folder.integration import (
            LocalFolderIntegration,
        )

        return LocalFolderIntegration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
