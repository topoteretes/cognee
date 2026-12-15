"""The ``local_folder`` connector adapter (FR-0032 D1).

A folder source is a connection row whose sync is the drift engine in
``service``: ``sync_now`` means *apply* (the scheduler and the generic sync
route call it with no mode, E13). ``dataset_name`` stays ``None`` so the
generic disconnect route refuses ``delete_data=true`` with 400 (E11) —
removing a source's documents goes only through the local-folder route,
which forgets member rows one by one.
"""

from cognee.modules.integrations.base import Integration
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.users.methods import get_user
from cognee.shared.logging_utils import get_logger

from .service import PROVIDER, SourceConflictError, execute_run

logger = get_logger("local_folder.integration")

from cognee.modules.integrations.registry import use_integration  # noqa: E402


class LocalFolderIntegration(Integration):
    provider = PROVIDER

    def dataset_name(self, credential: IntegrationCredential) -> str | None:
        # None by design (E11): the generic disconnect must never delete the
        # dataset a folder source merely syncs into.
        return None

    async def sync_now(self, credential: IntegrationCredential) -> None:
        """Apply one sync as the connection's owner (scheduler/manual parity)."""
        from cognee.modules.operations import ORIGIN_BACKGROUND, get_operation_origin

        owner = await get_user(credential.user_id)
        trigger = "schedule" if get_operation_origin() == ORIGIN_BACKGROUND else "api"
        try:
            await execute_run(credential, mode="apply", trigger=trigger, actor_user=owner)
        except SourceConflictError:
            # A scheduled slot during an active run is skipped and logged (D5).
            logger.info(
                "Local folder sync slot skipped for connection %s: a run is active",
                credential.id,
            )


# Importing this module registers the provider (the server entrypoint imports
# it alongside the other providers).
use_integration(LocalFolderIntegration())
