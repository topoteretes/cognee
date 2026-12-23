"""Disconnect from the connected Cognee instance and revert to local mode."""

from cognee.shared.logging_utils import get_logger

logger = get_logger("serve.disconnect")


async def disconnect(clear_saved: bool = False) -> None:
    """Disconnect from the connected Cognee instance and revert to local mode.

    Ends the connection that ``cognee.serve()`` opened to Cognee Cloud or to another
    Cognee instance and closes its HTTP session. The connection is held per process, so
    only the current process returns to local mode.

    After calling this, all V2 operations (remember, recall, improve,
    forget) will execute locally again. The other operations that ``serve()`` routes to
    the instance, such as ``add``, ``cognify``, ``search`` and several ``datasets`` methods,
    also run locally against the locally configured storage. Data already stored on the
    instance stays there; disconnecting does not move or delete it.

    When no connection is open, the call prints a notice instead of raising, so it is
    safe to call unconditionally, for example during cleanup.

    Args:
        clear_saved: If True, also delete the saved credentials at
            ``~/.cognee/cloud_credentials.json``. This happens whether or not a
            connection was open. By default credentials
            are preserved so ``cognee.serve()`` can reconnect without
            re-authenticating. While they are preserved, the first local operation in
            a process can log a one-time warning that a saved connection exists.
    """
    from cognee.api.v1.serve.state import get_remote_client, set_remote_client

    client = get_remote_client()
    if client:
        await client.close()
        set_remote_client(None)
        logger.info("Disconnected from Cognee Cloud")
        print("  Disconnected from Cognee Cloud. Operations now run locally.")
    else:
        print("  Not connected to Cognee Cloud.")

    if clear_saved:
        from cognee.api.v1.serve.credentials import clear_credentials

        clear_credentials()
        print("  Saved credentials cleared.")
