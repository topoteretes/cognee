"""Checks and handlers the API server sets up once, at startup.

Separate from ``cognee/api/client.py`` so these checks can be exercised without
importing the FastAPI app and every router behind it.
"""

import asyncio
import signal

from cognee.base_config import get_base_config
from cognee.infrastructure.files.storage.AzureBlobFileStorage import AzureBlobFileStorage
from cognee.infrastructure.files.storage.remote_storage import get_remote_scheme
from cognee.shared.logging_utils import get_logger

logger = get_logger()

# How long uvicorn waits for running requests when it shuts down; then it cancels
# them. Without a limit, one request that never ends keeps the server alive, with
# no port and the databases open. Long enough for a foreground cognify to finish.
GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS = 300


async def validate_azure_storage_roots() -> None:
    """Check configured Azure containers before the API starts serving."""
    config = get_base_config()
    roots = (config.data_root_directory, config.system_root_directory, config.cache_root_directory)
    for root in roots:
        if get_remote_scheme(root) == "az":
            await AzureBlobFileStorage(root).check_container()


def shut_down_when_listener_is_lost() -> None:
    """Shut the server down when its listening socket fails.

    On Windows, asyncio closes the listening socket after a failed accept (a
    client that resets its connection while the event loop is blocked is enough)
    and uvicorn carries on without it: the process keeps the databases open and
    can never be reached again. Other event loops keep listening and never
    report this. asyncio has no error type for it, only the message.

    raise_signal, not os.kill: on Windows os.kill ends the process at once,
    without the shutdown that closes the databases. For the same reason nothing
    is raised when no one handles SIGTERM: uvicorn does not when it runs outside
    the main thread, and the signal would end the program that hosts it.
    """

    def handle(loop: asyncio.AbstractEventLoop, context: dict) -> None:
        loop.default_exception_handler(context)
        if context.get("message") != "Accept failed on a socket":
            return
        if signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            logger.error("The server lost its listening socket: restart it to reach it again")
            return
        logger.error("The server lost its listening socket and is shutting down")
        signal.raise_signal(signal.SIGTERM)

    asyncio.get_running_loop().set_exception_handler(handle)


def report_default_user_login_posture() -> None:
    """Say whether the default account can be logged into. Server startup only.

    The default user is created lazily by every surface, so this lives here
    rather than in ``create_default_user``: only a running server exposes
    ``POST /api/v1/auth/login`` and the UI, so only here is the login posture
    something an operator needs to act on. Plain SDK and CLI use never
    authenticates as this account and so never sees this line.

    Quiet when a password is configured -- that is the working case.
    """
    if get_base_config().default_user_password:
        return

    logger.warning(
        "DEFAULT_USER_PASSWORD is unset: no default-user password login is configured. "
        "A default user created by the SDK or CLI has no password and cannot be logged "
        "into; set DEFAULT_USER_PASSWORD and restart to give it one (needed for the UI "
        "and any HTTP client). An account that already has a password keeps it."
    )
