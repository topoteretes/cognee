import argparse
import asyncio
import base64
import importlib.metadata
import importlib.util
import json
import os
import sys
from collections import deque
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import fastmcp
import httpx
import uvicorn
from fastmcp import FastMCP
from fastmcp.server.http import HostOriginGuardMiddleware
from fastmcp.server.transforms.search import BM25SearchTransform
from fastmcp.server.transforms.search.base import BaseSearchTransform
from mcp import types
from pydantic import Field
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from cognee.api.DTO import validate_retriever_specific_config
from cognee.modules.data.methods.check_dataset_name import check_dataset_name
from cognee.modules.operations import remote_caller_scope
from cognee.modules.storage.utils import JSONEncoder

try:
    from cognee.exceptions.remediation import REMEDIATION_MARKER, find_remediation
except ImportError:  # cognee-mcp pins a released cognee; older cores have no hint table
    REMEDIATION_MARKER = " Fix: "

    def find_remediation(message: str) -> str | None:
        return None


from cognee.shared.logging_utils import get_log_file_location, get_logger, setup_logging

try:
    from .cognee_client import CogneeClient
except ImportError:
    from cognee_client import CogneeClient

try:
    from .api_auth import ApiCredentialVerifier, CloudKeyVerifier
    from .caller import CallerMiddleware, get_caller_id
    from .oauth import (
        CogneeOAuthProvider,
        default_user_with_unclaimed_memory,
        someone_can_sign_in,
        superusers_with_public_password,
    )
except ImportError:
    from api_auth import ApiCredentialVerifier, CloudKeyVerifier
    from caller import CallerMiddleware, get_caller_id
    from oauth import (
        CogneeOAuthProvider,
        default_user_with_unclaimed_memory,
        someone_can_sign_in,
        superusers_with_public_password,
    )

try:
    from .tool_registry import DEFAULT_TAG, MEMORY_TAG, ToolRegistry
except ImportError:
    from tool_registry import DEFAULT_TAG, MEMORY_TAG, ToolRegistry

try:
    from .server_utils import (
        RecallState,
        dataset_owner_id,
        format_dataset_list,
        format_recall_results,
        format_session_detail,
        format_session_list,
        parse_csv_list,
        recall_items,
        recall_marker_state,
        validate_top_k,
    )
except ImportError:
    from server_utils import (
        RecallState,
        dataset_owner_id,
        format_dataset_list,
        format_recall_results,
        format_session_detail,
        format_session_list,
        parse_csv_list,
        recall_items,
        recall_marker_state,
        validate_top_k,
    )


try:
    __version__ = importlib.metadata.version("cognee-mcp")
except importlib.metadata.PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0+unknown"

# Without an explicit version FastMCP reports *its own* package version in
# serverInfo, so every client showed "Cognee v3.4.6" (the FastMCP version)
# and there was no way to tell which cognee-mcp build was running.
mcp = FastMCP("Cognee", version=__version__)
mcp.add_middleware(CallerMiddleware())

# Tools register through this rather than @mcp.tool directly, so each one
# declares its tier at the definition site (see apply_tool_mode()).
registry = ToolRegistry(mcp)

logger = get_logger()

cognee_client: CogneeClient | None = None


def _tool_error_text(prefix: str, error: Exception) -> str:
    """Render a tool failure for the agent, with a fix hint when one is known.

    ``str()`` of a cognee error already ends in ``Fix: ...``; for anything else
    (provider auth failures, unreachable endpoints) the shared first-run table
    supplies the hint, so the agent sees the env var to change, not just a trace.
    """
    text = f"{prefix}: {error!s}"
    if REMEDIATION_MARKER not in text:
        hint = find_remediation(str(error))
        if hint:
            text = f"{text}\nFix: {hint}"
    return text


# Per-dataset error ring buffer (bounded so long-running servers don't accumulate
# unbounded memory). Each entry is (iso_timestamp, error_message). Keyed by the
# caller too: dataset names repeat across users, and an error names its data.
_TASK_ERROR_HISTORY = 50
_task_errors: dict[tuple[str | None, str], deque[tuple[str, str]]] = {}
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Total budget for empty-recall diagnostics. get_recall_state derives every hop's
# timeout from this, so it bounds the work rather than cancelling it mid-flight.
_RECALL_STATE_TIMEOUT_SECONDS = 5.0

# Strong references to in-flight background tasks. asyncio's event loop only keeps
# weak references to tasks, so a fire-and-forget task can be GC'd mid-execution if
# the only reference is a local that went out of scope. Adding here pins them; the
# done_callback removes them on completion. See:
# https://docs.python.org/3/library/asyncio-task.html#asyncio.create_task
_background_tasks: set[asyncio.Task] = set()
_background_task_datasets: dict[asyncio.Task, tuple[str | None, str]] = {}


def _track_background(coro, *, dataset: str | None = None) -> asyncio.Task:
    """Spawn a background task and pin it so the event loop won't GC it."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    if dataset is not None:
        _background_task_datasets[task] = (get_caller_id(), dataset)
        task.add_done_callback(lambda done: _background_task_datasets.pop(done, None))
    return task


def _record_task_error(dataset: str, error: str) -> None:
    """Append a background task error, bounded per-dataset."""
    bucket = _task_errors.setdefault((get_caller_id(), dataset), deque(maxlen=_TASK_ERROR_HISTORY))
    bucket.append((datetime.now(timezone.utc).isoformat(), error))


def _with_task_errors(text: str, labels: list[str]) -> str:
    """Append the caller's background task errors recorded under ``labels``, newest first."""
    caller_id = get_caller_id()
    dataset_errors = [
        error for label in labels for error in _task_errors.get((caller_id, label), [])
    ]
    if not dataset_errors:
        return text
    error_lines = ["\n\nBackground task errors:"]
    for ts, err in sorted(dataset_errors, reverse=True):
        error_lines.append(f"  [{ts}] {err}")
    return text + "\n".join(error_lines)


def _transport_security_kwargs(host: str) -> dict:
    """Build the Host/Origin guard kwargs for mcp.http_app() from env and bind host.

    FastMCP 3 takes these per-app rather than off a mutable settings object, so
    this returns kwargs instead of configuring global state.

    Env vars:
        MCP_DISABLE_DNS_REBINDING_PROTECTION: Set to "true" to disable all
            Host/Origin header validation. Useful for LAN or Docker deployments.
        MCP_ALLOWED_HOSTS: Comma-separated additional Host header patterns
            (e.g. "192.168.1.50:*,myserver.local:*"). Appended to the
            localhost defaults. Requires the ":*" port glob suffix.
        MCP_BASE_URL: The server's public address (see _public_base_url). Its
            host and origin are admitted without listing them again.
    """
    disable = os.getenv("MCP_DISABLE_DNS_REBINDING_PROTECTION", "false").lower() == "true"

    if disable:
        logger.info("MCP transport security: DNS rebinding protection disabled")
        return {"host_origin_protection": False}

    extra_hosts = [h.strip() for h in os.getenv("MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    public_url = urlsplit(os.getenv("MCP_BASE_URL", ""))

    # "auto" only guards loopback binds and explicit allowlists. When the user
    # binds to 0.0.0.0 or a LAN IP, we must provide the full allowed list
    # ourselves and turn the guard on unconditionally.
    localhost_hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    localhost_origins = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]

    allowed_hosts = localhost_hosts + extra_hosts
    # Derive origins from extra hosts so users don't need to set both.
    allowed_origins = localhost_origins + [f"http://{h}" for h in extra_hosts]
    if public_url.netloc:
        # The address clients and the login page's browser use. Its origin is
        # taken as written, so an https address is admitted as https.
        allowed_hosts.append(public_url.netloc)
        allowed_origins.append(f"{public_url.scheme}://{public_url.netloc}")

    if host not in ("127.0.0.1", "localhost", "::1") or extra_hosts or public_url.netloc:
        logger.info(
            "MCP transport security: allowed_hosts=%s",
            allowed_hosts,
        )
        return {
            "host_origin_protection": True,
            "allowed_hosts": allowed_hosts,
            "allowed_origins": allowed_origins,
        }

    # Loopback-only with no extra hosts. Ask for "auto" explicitly rather than
    # falling through to FastMCP's own default, which is False — i.e. no guard
    # at all. DNS rebinding is precisely an attack on loopback services, so the
    # default bind is the one case that must not be left unguarded.
    logger.info("MCP transport security: Host/Origin guard in auto mode (loopback bind)")
    return {"host_origin_protection": "auto"}


TOOL_MODES = ("default", "minimal", "all")

# How many tools search_tools returns. Chosen from the recall sweep in
# tests/test_tool_search_benchmark.py: over a 500-tool catalog, BM25 recall@k
# goes 60% -> 80% between k=5 and k=10 and then plateaus, because the ranker was
# placing the right tool just outside a 5-wide window. Recall is the metric that
# matters — the agent sees every returned schema and picks for itself, so a tool
# missing from the window is unrecoverable while its rank inside the window
# barely costs anything.
#
# With today's small catalog this exceeds the unpinned count, so the window is
# never the binding constraint — but that does NOT mean every search returns
# every tool. BM25 drops zero-scoring tools, and its tokenizer does no
# stemming, so a query only matches tokens it literally contains. Misses come
# from vocabulary, not from k. When adding a tool, put the words an agent would
# actually use — in both singular and plural — in its description.
#
# The window costs context only on turns that call search, never on the
# per-turn tools/list payload.
TOOL_SEARCH_MAX_RESULTS = 10


def apply_tool_mode(mode: str | None = None) -> str:
    """Gate the advertised tool surface behind FastMCP's tool-search transform.

    Every tool stays registered and directly callable by name; the transform
    only changes what ``tools/list`` advertises, replacing the non-pinned tools
    with ``search_tools``/``call_tool``, so a fresh agent sees a handful of
    tools instead of the whole catalog.

    Modes (COGNEE_MCP_TOOL_MODE):
        default: pin the DEFAULT_TAG tools (memory API).
        minimal: pin only the memory API.
        all:     no transform, advertise everything (pre-3.x behavior).

    Returns the mode actually applied.
    """
    mode = (mode or os.getenv("COGNEE_MCP_TOOL_MODE") or "default").lower()

    if mode not in TOOL_MODES:
        logger.warning(
            "Unknown COGNEE_MCP_TOOL_MODE=%r; falling back to 'default'. Valid: %s",
            mode,
            ", ".join(TOOL_MODES),
        )
        mode = "default"

    # Drop any transform a previous call installed: add_transform() appends, so
    # calling this twice would otherwise stack search transforms on top of each
    # other and hide the first one's pinned tools.
    mcp._transforms = [t for t in mcp._transforms if not isinstance(t, BaseSearchTransform)]

    if mode == "all":
        logger.info("MCP tool mode 'all': advertising all %d tools", len(registry.tags))
        return mode

    pinned = registry.names_with_tag(DEFAULT_TAG if mode == "default" else MEMORY_TAG)
    mcp.add_transform(
        BM25SearchTransform(max_results=TOOL_SEARCH_MAX_RESULTS, always_visible=pinned)
    )
    logger.info(
        "MCP tool mode %r: advertising %s + search_tools/call_tool (%d tools searchable)",
        mode,
        pinned,
        len(registry.tags) - len(pinned),
    )
    return mode


def _is_running_in_docker() -> bool:
    """Check if the process is running inside a Docker container."""
    return os.path.exists("/.dockerenv") or os.path.isdir("/app")


def _get_cors_origins() -> list[str]:
    """Parse CORS allowed origins from MCP_CORS_ALLOW_ORIGINS env var."""
    raw = os.getenv("MCP_CORS_ALLOW_ORIGINS", "http://localhost:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


class RemoteCallerMiddleware:
    """Run everything the HTTP app does as a remote caller's.

    Over sse / streamable http every caller is treated as remote, whatever the
    bind address, so the server-side path and database gates refuse what
    they refuse an API request. Every ASGI scope is wrapped, lifespan
    included: streamable http runs tool calls in tasks its session manager
    starts from the lifespan, sse in the connection's request. The flag is set
    from inside the app, so it does not depend on how the server or event
    loop propagates context. The operation origin stays "mcp".
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        with remote_caller_scope():
            await self.app(scope, receive, send)


# The loopback names the MCP SDK accepts in a plain-http issuer address.
_LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _public_base_url(host: str, port: int) -> str:
    """The address clients reach this server at, which sign-in redirects to.

    ``MCP_BASE_URL`` when set. A loopback bind is reachable only on this
    machine, so that is the default: ``http://localhost:<port>`` for a
    ``127.0.0.1`` or ``localhost`` bind, the name every documented client
    configuration uses. The MCP client refuses a server that announces another
    host than the one it dialled, so the two must agree. Behind any other bind
    (Docker's 0.0.0.0, a reverse proxy, a published port) the address cannot be
    known from here.

    Sign-in sends a password and tokens to this address, so outside the machine
    it has to be https. The MCP SDK refuses any other issuer too, with a
    message that does not name the setting.
    """
    base_url = os.getenv("MCP_BASE_URL", "").strip()
    if base_url:
        url = urlsplit(base_url)
        if url.scheme != "https" and url.hostname not in _LOOPBACK_NAMES:
            raise ValueError(
                f"MCP_BASE_URL={base_url} is not https. Sign-in sends passwords and tokens "
                "to this address, so plain http is accepted only for localhost, 127.0.0.1 "
                "and [::1]. Serve the MCP server over https, for example behind a reverse "
                "proxy, and set MCP_BASE_URL to that https address."
            )
        return base_url.rstrip("/")
    if host in ("127.0.0.1", "localhost"):
        return f"http://localhost:{port}"
    if _is_loopback(host):
        return f"http://{'[' + host + ']' if ':' in host else host}:{port}"
    raise ValueError(
        f"MCP_BASE_URL is required when the server binds {host}: set it to the address "
        "clients use to reach this server, e.g. MCP_BASE_URL=http://localhost:8001 or "
        "https://mcp.example.com. Sign-in redirects the browser to it."
    )


def _network_auth(host: str, port: int, *, serve_url: str, serve_api_key: str):
    """Who may call the sse / streamable http transports.

    No network caller is served without proving who they are. What they prove
    it with depends on where the users live:

    - API mode: a credential of the cognee API, checked by that API.
    - Cognee Cloud (--serve-url): the cloud API key this server uses.
    - Direct mode: a sign-in with a cognee account, or one of its API keys.
    """
    if cognee_client.use_api:
        return ApiCredentialVerifier(cognee_client)
    if serve_url:
        if not serve_api_key:
            raise ValueError(
                "The sse and http transports need the Cognee Cloud API key "
                "(--serve-api-key or COGNEE_API_KEY): callers authenticate with it."
            )
        return CloudKeyVerifier(serve_api_key)

    from cognee.base_config import get_base_config

    public_url = _public_base_url(host, port)
    # A private backend can expose registration even when the operator does
    # not intend to open it to everyone who can reach a public MCP server.
    local = _is_loopback(host) and urlsplit(public_url).hostname in _LOOPBACK_NAMES
    return CogneeOAuthProvider(
        base_url=public_url,
        storage_directory=Path(get_base_config().system_root_directory) / "mcp_oauth",
        allow_registration=os.getenv("MCP_ALLOW_REGISTRATION", str(local)).lower() == "true",
    )


def _api_mode_sign_in_notice(api_auth_scheme: str | None) -> str:
    """What an API-mode server says at start about the credential callers send.

    A launcher from before authentication was required (`cognee-cli -ui` of an
    older cognee runs the newest image) starts this server without
    ``--api-auth-scheme x-api-key``. Its clients then send API keys the API
    refuses, and all they see is a 401: the server's log is where the way
    forward can be named.
    """
    notice = (
        "MCP callers authenticate with their own credential of the cognee API, sent as "
        "'Authorization: Bearer <credential>'; the API checks it on every request."
    )
    if api_auth_scheme == "x-api-key":
        return f"{notice} The API is sent it as an API key (X-Api-Key)."
    return (
        f"{notice} The API is sent it as a login token, so an API key gets 401 Unauthorized. "
        "For API keys, start the server with --api-auth-scheme x-api-key "
        "(or COGNEE_API_AUTH_SCHEME=x-api-key). Started by `cognee-cli -ui`? Upgrade to "
        "a cognee release with the API key setting (`pip install -U cognee`), run "
        "`cognee-cli -ui` again, and send a key from the API Keys page."
    )


async def _prepare_sign_in(host: str, auth: CogneeOAuthProvider) -> None:
    """Require an existing account or a working way to create one.

    Sign-in is with a cognee account. Like the API server, the default user
    becomes loginable only when the operator configured its password: it is
    created if missing, and a password it already has is never replaced.

    A superuser whose password is the public ``default_password`` (the default
    user from before SDK-549 or from ``cognee-cli -ui``, under whichever email
    it was created) is an account anyone can sign in as. The server starts with
    it, with a warning, only when both the bind ``host`` and the public address
    are loopback. Any other bind can be reached from elsewhere (Docker always
    binds 0.0.0.0, and the port it is published on cannot be seen from inside),
    and the Host/Origin guard is no access control: a non-browser client sets
    ``Host: localhost`` freely.

    The loopback exception assumes that only this machine's own user reaches
    the port. The server cannot see a reverse proxy, an ``ssh -R`` forward or a
    tunnel that passes requests from elsewhere on to it, nor the other users of
    a shared machine: with any of those the public password has to go first.
    """
    from cognee.base_config import get_base_config
    from cognee.modules.users.methods import get_default_user
    from cognee.modules.users.methods.set_default_user_password_if_unset import (
        set_default_user_password_if_unset,
    )

    public_url = str(auth.base_url)
    password = get_base_config().default_user_password
    if password or auth.allow_registration:
        # Reserve the default account's email before accepting self-registration.
        await get_default_user()
    if password:
        await set_default_user_password_if_unset()
    public_password_accounts = await superusers_with_public_password()
    # Logged before the refusals below: a server that does not start says it too.
    auth.has_unclaimed_memory = (
        await default_user_with_unclaimed_memory(public_password_accounts) is not None
    )
    if auth.has_unclaimed_memory:
        logger.warning(
            "The default user owns memory in this database, and nobody has chosen its "
            "password. Before cognee-mcp 1.0.0 the http and sse transports ran every call as "
            "that account (stdio, the cognee SDK and the CLI still do), so memory stored that "
            "way is there, and an account created on the sign-in page sees none of it. To sign "
            "in to it with an email and password of your own, stop the server and run `python "
            "migrations/migrate_default_user_data.py`: see 'Upgrading to v1.0.0' in "
            "cognee-mcp/README.md. This concerns the http and sse transports only."
        )
    if not await someone_can_sign_in() and not (
        auth.allow_registration and {"login", "register"} <= await auth.login_methods()
    ):
        raise ValueError(
            "Nobody can sign in to this MCP server. Self-registration and login are not "
            "both available. Provide a Cognee API key for an active account, set "
            "DEFAULT_USER_PASSWORD if the API supports login, or use stdio."
        )
    if public_password_accounts:
        message = (
            "At least one superuser still uses the public default password. "
            "DEFAULT_USER_PASSWORD never replaces a stored password. Sign in as each "
            "affected superuser and change its password through the Cognee API with "
            "PATCH /api/v1/users/me. On a docker compose stack with "
            "no data to keep, `docker compose down -v` and a DEFAULT_USER_PASSWORD of your "
            "own in .env start over instead."
        )
        if not _is_loopback(host) or urlsplit(public_url).hostname not in _LOOPBACK_NAMES:
            raise ValueError(
                f"{message} The server binds {host} and is reached at {public_url}, so it "
                "does not start with it."
            )
        logger.warning(
            "%s The server listens on this machine only, so it starts. That holds only "
            "while nothing forwards requests to this port and nobody else uses this "
            "machine: do not put a reverse proxy or a tunnel (nginx, ssh -R, ngrok, "
            "cloudflared) in front of it before the password is changed.",
            message,
        )


def _build_http_app(transport: str, host: str, path: str | None = None):
    """Build the ASGI app for an HTTP-family transport, guard and CORS included.

    Split out from _serve_with_cors so the transport security wiring can be
    asserted in-process, without binding a socket.

    `path` is forwarded to http_app() so --path actually moves the endpoint;
    without it the app always mounted at the FastMCP default while the startup
    banner advertised the requested path, so the logged URL 404'd.
    """
    if mcp.auth is None:
        raise RuntimeError("The sse and http transports are not served without authentication.")

    security_kwargs = _transport_security_kwargs(host)
    extra_middleware: list[Middleware] = []

    # FastMCP installs its Host/Origin (DNS-rebinding) guard only on the
    # streamable-http app. create_sse_app() takes no such option in any released
    # version, so http_app() accepts these kwargs for transport="sse" and drops
    # them — the guard silently never runs while the startup log reports it as
    # applied. Mount the same middleware, with the same allow-lists, ourselves.
    #
    # DNS rebinding targets loopback services specifically, so binding 127.0.0.1
    # is not a mitigation and this must apply to the default bind too.
    if transport == "sse":
        protection = security_kwargs.pop("host_origin_protection", "auto")
        allowed_hosts = security_kwargs.pop("allowed_hosts", None)
        allowed_origins = security_kwargs.pop("allowed_origins", None)
        security_kwargs = {}

        if protection is not False:
            extra_middleware.append(
                Middleware(
                    HostOriginGuardMiddleware,
                    allowed_hosts=allowed_hosts,
                    allowed_origins=allowed_origins,
                    mode="strict" if protection is True else "auto",
                )
            )
        else:
            logger.warning(
                "Host/Origin (DNS-rebinding) protection is disabled on the SSE "
                "transport bound to %s.",
                host,
            )

    app = mcp.http_app(
        transport=transport,
        path=path,
        middleware=extra_middleware or None,
        **security_kwargs,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RemoteCallerMiddleware)
    return app


async def _serve_with_cors(
    transport: str, host: str, port: int, log_level: str, path: str | None = None
):
    """Serve one of FastMCP's HTTP transports under uvicorn.

    FastMCP's own run_http_async() would bind the socket for us but gives no
    seam for the CORS middleware, so we build the ASGI app ourselves.
    """
    app = _build_http_app(transport, host, path)

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level=log_level.lower(),
    )
    server = uvicorn.Server(config)
    await server.serve()


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request):
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Session-aware memory operations (remember, recall, forget)
# ---------------------------------------------------------------------------


DatasetId = Annotated[
    str | None,
    Field(description="Dataset UUID from list_datasets. Ask the user if multiple datasets match."),
]
DatasetIds = Annotated[
    str | None,
    Field(
        description="One or more comma-separated UUIDs from list_datasets. Omit for an unfiltered search."
    ),
]


def _invalid_dataset_id(field: str = "dataset_id") -> list[types.TextContent]:
    text = f"Error: invalid UUID for {field}. Use a dataset ID from list_datasets."
    return [types.TextContent(type="text", text=text)]


def _parse_dataset_id(value: str | None) -> tuple[UUID | None, list[types.TextContent] | None]:
    """Parse a tool's dataset_id as (UUID, None); (None, None) when it is omitted.

    A blank or malformed value is (None, error reply): it must fail the call,
    never select the default dataset.
    """
    if value is None:
        return None, None
    try:
        return UUID(value.strip()), None
    except ValueError:
        return None, _invalid_dataset_id()


def _parse_dataset_ids(
    value: str | None,
) -> tuple[list[UUID] | None, list[types.TextContent] | None]:
    """Parse comma-separated dataset_ids the way ``_parse_dataset_id`` parses one."""
    if value is None:
        return None, None
    try:
        return [UUID(item.strip()) for item in value.split(",")], None
    except ValueError:
        return None, _invalid_dataset_id("dataset_ids")


@registry.tool(tags={DEFAULT_TAG, MEMORY_TAG})
async def remember(
    data: str | None = None,
    filename: str | None = None,
    content_base64: str | None = None,
    session_id: str | None = None,
    custom_prompt: str | None = None,
    background: bool = False,
    ontology_key: str | list[str] | None = None,
    self_improvement: bool = True,
    node_set: list[str] | None = None,
    dataset_id: DatasetId = None,
) -> list:
    """Store data in memory.

    When a dataset is mentioned, use list_datasets and pass its UUID as
    dataset_id. If several match, ask which one. Only use create_dataset
    if the user wants a new dataset. Never retry a failed write without its ID.

    Two modes depending on whether session_id is provided:

    Without session_id (permanent memory): Runs the full add + cognify
    pipeline to ingest data and build the knowledge graph, then the
    self-improvement loop (improve) unless self_improvement=False.

    With session_id (session memory): Stores the data in the session
    cache. Direct mode may also bridge it to the graph in the background;
    API mode uses typed cache entries and does not bridge to the graph.
    Omit session_id when the content should be stored as permanent graph memory.

    Pass either `data` (text) or `filename` + `content_base64` (a file
    upload, up to 10 MB), not both. File uploads are permanent-memory
    only and don't support session_id.

    Parameters
    ----------
    data : str, optional
        The text content to store. Mutually exclusive with
        filename/content_base64.
    filename : str, optional
        Original filename for a file upload. Used to derive the stored
        document's name. Requires content_base64.
    content_base64 : str, optional
        Base64-encoded file content to ingest. Requires filename.
    dataset_id : str, optional
        UUID of a writable dataset from list_datasets or create_dataset.
        Omit only to use this client's default memory.
    session_id : str, optional
        Session ID. Stores in cache; direct mode may also bridge to the graph
        unless self_improvement is False.
    custom_prompt : str, optional
        Custom prompt for entity extraction (permanent mode only).
    self_improvement : bool
        False skips automatic improvement after permanent ingestion; add and
        cognify still run. In direct session mode, False disables the background
        session-to-graph bridge. API session entries are cache-only regardless
        of this flag. Default True.
    ontology_key : str or list[str], optional
        One or more uploaded ontology keys for extraction (permanent mode only).
        API mode uses ontologies uploaded by the authenticated API user. Local
        mode uses the calling user's ontology store. Omit to keep the configured
        server ontology.
    background : bool
        Queue permanent ingestion as a background task and return immediately
        instead of waiting for the pipeline. Use when the caller has a request
        deadline shorter than ingestion takes. Ignored with session_id, which
        is already fast. Errors surface via cognify_status, not the return
        value.
    node_set : list[str], optional
        Node-set names to file the data under, the same names recall filters
        on with node_name. Permanent memory tags the ingested data. With
        session_id the first write that carries one pins it on the session;
        later writes must repeat it or omit it, and a different set is
        refused, so one session never spans two node sets. improve() keeps
        the pinned set on everything it bridges from the session into the
        graph. Used for per-project memory.
    """
    if content_base64 and data:
        return [
            types.TextContent(
                type="text",
                text="Error: pass either `data` or `filename` + `content_base64`, not both.",
            )
        ]
    if not content_base64 and not data:
        return [
            types.TextContent(
                type="text",
                text="Error: provide `data` or `filename` + `content_base64`.",
            )
        ]
    if content_base64 and session_id:
        return [
            types.TextContent(
                type="text",
                text="Error: file uploads (content_base64) don't support session_id.",
            )
        ]

    if content_base64:
        try:
            decoded = base64.b64decode(content_base64, validate=True)
        except Exception as e:
            logger.debug("Falling back after error in remember", exc_info=True)
            return [types.TextContent(type="text", text=f"Error: invalid base64 content ({e}).")]
        if len(decoded) > _MAX_UPLOAD_BYTES:
            return [
                types.TextContent(
                    type="text",
                    text=f"Error: file exceeds 10 MB limit ({len(decoded):,} bytes).",
                )
            ]

    parsed_id, invalid = _parse_dataset_id(dataset_id)
    if invalid:
        return invalid
    if parsed_id:
        target = {"dataset_name": None, "dataset_id": parsed_id}
        dataset_label = str(parsed_id)
    else:
        dataset_label = _agent_scoped_default_dataset()
        target = {"dataset_name": dataset_label}

    # Permanent-memory ingestion runs add + cognify (+ improve), which routinely
    # outruns an MCP host's per-request deadline — the same constraint the
    # cognify tool documents as "background process launched due to MCP timeout
    # limitations". Callers that can't block pass background=True and poll
    # cognify_status instead. Session-cache writes are fast, so they always
    # run inline.
    if background and not session_id:

        async def remember_task_wrapper(**kwargs):
            """Wrapper that captures errors from the background task."""
            try:
                await cognee_client.remember(**kwargs)
            except Exception as e:
                _record_task_error(dataset_label, str(e))
                logger.exception(f"Background remember task failed for dataset '{dataset_label}'")

        _track_background(
            remember_task_wrapper(
                data=data,
                filename=filename,
                content_base64=content_base64,
                **target,
                session_id=None,
                custom_prompt=custom_prompt,
                ontology_key=ontology_key,
                self_improvement=self_improvement,
                node_set=node_set,
            ),
            dataset=dataset_label,
        )
        queued = f"'{filename}'" if content_base64 else "text"
        return [
            types.TextContent(
                type="text",
                text=(
                    f"Background process launched due to MCP timeout limitations.\n"
                    f"Queued {queued} for dataset '{dataset_label}'.\n"
                    f"Check progress with cognify_status, or the log file at: "
                    f"{get_log_file_location()}"
                ),
            )
        ]

    with redirect_stdout(sys.stderr):
        try:
            result = await cognee_client.remember(
                data=data,
                filename=filename,
                content_base64=content_base64,
                **target,
                session_id=session_id,
                custom_prompt=custom_prompt,
                ontology_key=ontology_key,
                self_improvement=self_improvement,
                node_set=node_set,
            )
            status = result.get("status", "completed")
            if session_id:
                text = f"Stored in session cache (session_id={session_id}, status={status})."
            elif content_base64:
                text = (
                    f"Ingested '{filename}' ({len(decoded):,} bytes) into dataset "
                    f"'{dataset_label}' (status={status})."
                )
            else:
                text = f"Stored permanently in knowledge graph (dataset={dataset_label}, status={status})."
            return [types.TextContent(type="text", text=text)]
        except Exception as e:
            error_msg = _tool_error_text("Remember failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]


@registry.tool(tags={DEFAULT_TAG, MEMORY_TAG})
async def recall(
    query: str,
    search_type: str | None = None,
    session_id: str | None = None,
    system_prompt: str | None = None,
    top_k: int | None = None,
    scope: str | None = None,
    code_query: dict | None = None,
    include_references: bool = False,
    only_context: bool = False,
    retriever_specific_config: dict | None = None,
    dataset_ids: DatasetIds = None,
) -> list:
    """Search memory with auto-routing and session awareness.

    When a dataset is mentioned, find its UUID with list_datasets and
    pass dataset_ids. Ask which dataset if ambiguous. Never widen a failed
    search by dropping the filter. For unlisted tools, use search_tools
    then call_tool.

    When session_id is provided without a dataset filter or search_type,
    searches session cache first by keyword matching. Falls through
    to the permanent knowledge graph if no session results match.

    Auto-routing picks the best search strategy when search_type
    is not specified.

    Parameters
    ----------
    query : str
        Natural language query to search for.
    search_type : str, optional
        Override auto-routing with one SearchType name. Completion types
        (answer written by an LLM): HYBRID_COMPLETION (the default when
        routing is off), HYBRID_COMPLETION_DECOMPOSITION (hybrid search, then
        sub-questions planned from the first results and searched again; for
        questions that ask several things or need several pages),
        GRAPH_COMPLETION, GRAPH_COMPLETION_COT,
        GRAPH_COMPLETION_CONTEXT_EXTENSION, GRAPH_COMPLETION_DECOMPOSITION,
        GRAPH_SUMMARY_COMPLETION, RAG_COMPLETION, TEMPORAL, BROAD,
        AGENTIC_COMPLETION. Retrieval-only types (no LLM):
        CHUNKS, CHUNKS_LEXICAL, SUMMARIES, SKILLS, CODE. Other: CYPHER,
        NATURAL_LANGUAGE, CODING_RULES, GRAPH_REPORT, FEELING_LUCKY.
        An unknown name is rejected with a validation error. When omitted
        and no session_id is sent, falls back to COGNEE_MCP_RECALL_SEARCH_TYPE
        if configured on the server, else auto-routing.
    dataset_ids : str, optional
        Comma-separated UUIDs from list_datasets. Omit to search across
        the datasets you can read.
    session_id : str, optional
        Session ID for session-first search: a stored turn that shares a word
        with the query answers it instead of the graph, and an answer written
        by an LLM is stored in the session as a turn. For knowledge lookups
        during a conversation, omit it. When omitted, the call runs in the
        default session, or in a new session of its own when
        COGNEE_MCP_RECALL_FRESH_SESSION is set on the server.
    system_prompt : str, optional
        Override the synthesis prompt for completion searches. When omitted,
        falls back to COGNEE_MCP_RECALL_SYSTEM_PROMPT / _FILE if configured
        on the server.
    top_k : int, optional
        Maximum results to return. When omitted, falls back to
        COGNEE_MCP_RECALL_TOP_K if configured on the server, else 15.
    scope : str, optional
        Comma-separated memory sources to include: 'graph', 'session',
        'session_first', 'trace', 'session_context', 'tools', 'code', 'all',
        'auto'. Defaults to 'auto' (session first when session_id is set,
        else graph). 'tools' and 'code' are explicit opt-in only. 'code' runs
        a deterministic code-graph query and tags results source='code'.
    code_query : dict, optional
        'code' scope only: structured operation and arguments for the
        deterministic code-graph query, e.g. {"operation": "query_facts",
        "property": "language", "limit": 500}. Supported operations:
        query_facts, explore, traverse, find_path, impact_analysis, insights,
        architecture, delta, capabilities, search, neighbors, subgraph, flows,
        hubs, ask. When omitted, 'code' scope runs an 'explore' seeded with the
        query text. If an 'explore' name matches several nodes, the result
        lists them as candidates (id, name, kind, file, repo; the 10 most
        referenced, or every one with "all_candidates": true); call again with
        {"operation": "explore", "id": <the id you meant>}. Most operations take exact node names/IDs or structured
        filters; search and ask take natural-language text.
    include_references : bool
        Show the ids `forget` needs to delete one stored item. Use it when
        asked to forget something specific, then pass a data_id together
        with its dataset_id to `forget`.
        Each hit backed by stored data gets
        `refs: data_id=..., dataset_id=..., document=...` lines, at most 5 per
        hit, best match first. A chunk hit lists the one item its text came
        from, and the default answer the items its `Evidence:` block cites. A
        RAG or graph-completion answer lists every item in its context, and so
        does the default answer when it falls back to graph completion (e.g.
        no chunk index yet). To find one fact, prefer CHUNKS. Session hits
        are not stored data and get no refs. With backend
        access control off, ids are only shown when recall is scoped to a
        single dataset.
    only_context : bool
        Return the context a completion search type retrieved instead of the
        answer written from it. Set search_type with it, since auto-routing
        may pick a type with a different context.
    retriever_specific_config : dict, optional
        Options for the retriever behind search_type, as a JSON object. For
        HYBRID_COMPLETION and HYBRID_COMPLETION_DECOMPOSITION: chunks_top_k,
        entities_top_k and facts_top_k (results per search lane); for
        HYBRID_COMPLETION_DECOMPOSITION also max_subqueries and
        decomposition_system_prompt (the prompt that plans the sub-questions).
        Keys the chosen search type does not read are ignored; known keys get
        the same checks as POST /api/v1/recall. Merged over
        COGNEE_MCP_RECALL_RETRIEVER_CONFIG / _FILE if configured on the server;
        keys sent here win.

    Returns a one-line memory-hit or empty-state summary followed by the original
    result text. Status markers do not count as hits. Empty-state checks are
    best-effort; indexing progress is shown only when available.
    """
    with redirect_stdout(sys.stderr):
        try:
            normalized_top_k = validate_top_k(top_k) if top_k is not None else None
            ids, invalid = _parse_dataset_ids(dataset_ids)
            if invalid:
                return invalid
            scope_list = parse_csv_list(scope)
            if code_query is not None and not isinstance(code_query, dict):
                raise ValueError("code_query must be a JSON object (dict).")
            if retriever_specific_config is not None:
                if not isinstance(retriever_specific_config, dict):
                    raise ValueError("retriever_specific_config must be a JSON object (dict).")
                # The same checks and messages as POST /api/v1/recall, so direct mode
                # (which calls cognee.recall() without them) gets them too, and API
                # mode fails before the round trip. Server-side defaults from the
                # environment are the operator's and are not checked here.
                validate_retriever_specific_config(retriever_specific_config)
            # A misplaced filter must never turn into an unscoped read.
            selectors = {"dataset", "datasets", "dataset_name", "dataset_id", "dataset_ids"}
            for options in (code_query, retriever_specific_config):
                if options and not selectors.isdisjoint(options):
                    raise ValueError("Pass dataset_ids from list_datasets as a top-level argument.")
            results = await cognee_client.recall(
                query_text=query,
                search_type=search_type,
                dataset_ids=ids,
                session_id=session_id,
                system_prompt=system_prompt,
                top_k=normalized_top_k,
                scope=scope_list or None,
                code_query=code_query,
                include_references=include_references,
                only_context=only_context,
                retriever_specific_config=retriever_specific_config,
            )
            empty_state = recall_marker_state(results)
            items = recall_items(results)
            # An ambiguous name is answered: no indexing hint, no diagnostics.
            ambiguous = empty_state is not None and empty_state.state == "ambiguous"
            if not items and not ambiguous and _write_is_queued(ids):
                empty_state = RecallState("indexing")
            elif not items and not ambiguous:
                # One budget for every lookup an empty result triggers.
                try:
                    deadline = asyncio.get_running_loop().time() + _RECALL_STATE_TIMEOUT_SECONDS
                    empty_state = await asyncio.wait_for(
                        _empty_recall_state(ids, empty_state, deadline),
                        timeout=_RECALL_STATE_TIMEOUT_SECONDS,
                    )
                except Exception:
                    logger.debug("Recall empty-state diagnostics unavailable", exc_info=True)
                    empty_state = empty_state or RecallState("none")
            return [
                types.TextContent(
                    type="text",
                    text=format_recall_results(
                        results,
                        json_encoder=JSONEncoder,
                        items=items,
                        empty_state=empty_state,
                        include_references=include_references,
                    ),
                    _meta={
                        "cognee/memory": {
                            "count": len(items),
                            "state": "found"
                            if items
                            else (empty_state or RecallState("none")).state,
                        }
                    },
                )
            ]
        except Exception as e:
            error_msg = _tool_error_text("Recall failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]


@registry.tool(tags={DEFAULT_TAG})
async def code_search(
    operation: Literal[
        "query_facts",
        "explore",
        "traverse",
        "find_path",
        "impact_analysis",
        "insights",
        "architecture",
        "delta",
        "capabilities",
        "search",
        "neighbors",
        "subgraph",
        "flows",
        "hubs",
        "ask",
    ],
    arguments: dict | None = None,
    query: str = "",
    top_k: int = 15,
    dataset_ids: DatasetIds = None,
) -> list:
    """Search Cognee's indexed code graph with a structured operation.

    This tool is for source-code structure, symbols, call/dependency paths,
    impact, architecture, and index changes. It does not search conversational
    memory. Choose an operation and pass its operation-specific fields in
    ``arguments``. For example, use operation="query_facts" with
    arguments={"kinds": ["module", "symbol"], "limit": 100}, or
    operation="impact_analysis" with arguments={"targets": ["UserService"]}.
    If an "explore" name matches several nodes, the result lists them as
    candidates (id, name, kind, file, repo; the 10 most referenced, or every
    one with "all_candidates": true); call again with
    operation="explore" and arguments={"id": <the id you meant>}.
    For a question in plain words ("how does checkout work?"), use
    operation="ask" with the question as ``query``: it returns matching
    symbols, entry-point flows, their neighbourhood and file:line citations.

    Parameters
    ----------
    operation : str
        Code-graph operation: query_facts, explore, traverse, find_path,
        impact_analysis, insights, architecture, delta, capabilities, search,
        neighbors, subgraph, flows, hubs, or ask.
    arguments : dict, optional
        Operation-specific structured arguments. Do not include an "operation"
        key here; select it with the operation parameter.
    dataset_ids : str, optional
        Comma-separated UUIDs from list_datasets. Ask if the target is
        ambiguous. Omit to search across all readable datasets.
    query : str
        Optional seed text, used by explore when no explicit seed is supplied
        in arguments, and the text or question for search and ask.
    top_k : int
        Maximum number of results to return (default: 15).
    """
    code_arguments = arguments or {}
    if "operation" in code_arguments:
        return [
            types.TextContent(
                type="text",
                text='Error: Select the operation with the "operation" parameter, not in arguments.',
            )
        ]
    return await recall(
        query=query,
        search_type="CODE",
        dataset_ids=dataset_ids,
        top_k=top_k,
        scope="code",
        code_query={"operation": operation, **code_arguments},
    )


@registry.tool(tags={DEFAULT_TAG, MEMORY_TAG})
async def forget(
    everything: bool = False,
    data_id: str | None = None,
    dataset_id: DatasetId = None,
    clean_history: bool = False,
    session_id: str | None = None,
) -> list:
    """Delete data from memory.

    Can target a single data item, a specific dataset by UUID,
    everything the user owns, or one session. Removes data from the
    relational DB, graph DB, and vector DB.

    Parameters
    ----------
    everything : bool
        If true, delete ALL data across all datasets.
    data_id : str, optional
        UUID of a single data item to delete. Pair it with dataset_id.
        Use recall with include_references=true to find both IDs.
    dataset_id : str, optional
        UUID from list_datasets. Ask if ambiguous. Omitting data_id
        deletes that entire dataset.
    clean_history : bool
        If true, also delete the user's own search and recall history (in
        every dataset) before the data is deleted; alone, with no target,
        delete only the history. Default false: forgetting one item keeps the
        history; forgetting a dataset or everything purges that data's
        history regardless.
    session_id : str, optional
        Delete this one of your sessions (see list_sessions): its stored
        turns, tool calls and session context. Pass it alone. Lessons improve
        already made from the session stay in the graph; forget those by
        data_id.
    """
    with redirect_stdout(sys.stderr):
        try:
            if session_id is not None:
                if everything or data_id is not None or dataset_id is not None or clean_history:
                    return [
                        types.TextContent(
                            type="text",
                            text=(
                                "Error: pass 'session_id' alone; it deletes one session "
                                "and cannot be combined with other targets."
                            ),
                        )
                    ]
                if error := _session_id_error(session_id):
                    return [types.TextContent(type="text", text=error)]
                session_id = session_id.strip()
                # Deleting only ever reaches the caller's own session; say so for
                # one that is listed but belongs to someone else.
                session = await cognee_client.get_session(session_id, last_n=0)
                if refusal := _write_refusal(session, session_id, "deleted"):
                    return [types.TextContent(type="text", text=f"Error: {refusal}")]
                if await cognee_client.delete_session(session_id):
                    text = (
                        f"Session '{session_id}' deleted: its turns, tool calls and "
                        "session context. Lessons improve made from it stay in the graph."
                    )
                else:
                    text = f"Session '{session_id}' was not found; nothing was deleted."
                return [types.TextContent(type="text", text=text)]
            if everything and (dataset_id is not None or data_id is not None):
                return [
                    types.TextContent(
                        type="text",
                        text="Error: 'everything' cannot be combined with dataset_id or data_id.",
                    )
                ]
            if dataset_id is None and data_id is not None:
                return [
                    types.TextContent(type="text", text="Error: 'data_id' requires 'dataset_id'.")
                ]
            if dataset_id is None and not everything and not clean_history:
                return [
                    types.TextContent(
                        type="text",
                        text=(
                            "Error: Specify 'dataset_id' from list_datasets. To delete one "
                            "session, pass 'session_id'. Use 'clean_history' for your search "
                            "history or 'everything' for all owned memory."
                        ),
                    )
                ]

            parsed_dataset_id, invalid = _parse_dataset_id(dataset_id)
            if invalid:
                return invalid
            try:
                parsed_data_id = UUID(data_id.strip()) if data_id is not None else None
            except ValueError:
                return [types.TextContent(type="text", text="Error: invalid UUID for data_id.")]

            result = await cognee_client.forget(
                everything=everything,
                data_id=parsed_data_id,
                dataset_id=parsed_dataset_id,
                clean_history=clean_history,
            )
            status = result.get("status", "unknown") if isinstance(result, dict) else "completed"
            if everything:
                text = f"All data deleted (status={status})."
            elif clean_history and not parsed_dataset_id:
                # No target: the guards above let this through only for a history-only call.
                text = f"Search history deleted (status={status})."
            elif parsed_data_id and status == "not_found":
                # The receipt says nothing existed for the id: a wrong id or an
                # already-deleted item. Never word that as a deletion.
                text = (
                    f"Data item '{data_id}' was not found in dataset '{parsed_dataset_id}' "
                    "(wrong id, or already deleted); nothing was deleted (status=not_found)."
                )
            elif parsed_data_id:
                text = f"Data item '{data_id}' deleted (status={status})."
            else:
                text = f"Dataset '{parsed_dataset_id}' deleted (status={status})."
            return [types.TextContent(type="text", text=text)]
        except Exception as e:
            error_msg = _tool_error_text("Forget failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]


@registry.tool(tags={DEFAULT_TAG, "improve", "session"})
async def improve(
    session_ids: str | None = None,
    build_global_context_index: bool = False,
    build_truth_subspace: bool = False,
    dataset_id: DatasetId = None,
    run_in_background: bool = False,
) -> list:
    """Run the self-improvement loop over a dataset and report what each stage did.

    Call it with session_ids=<session_id> every few stored turns and when a
    conversation ends, to turn the session into permanent graph memory: its
    Q&A turns, and lessons distilled from it and from the feedback comments
    add_feedback stored. The Cognee Claude Code plugin runs the same call for
    every coding session. It makes LLM calls, so pass run_in_background=True
    and do not run it after every turn. Without a dataset, sessions are
    improved in the dataset they belong to.

    Ten stages run in a fixed order; each first declines work it cannot do
    under the current settings (no LLM calls) and only then runs:
    1. feedback_weights        - scored session answers move graph weights
    2. persist_session_qa      - session Q&A is cognified into the graph
    3. persist_agent_traces    - tool-call trace feedback is cognified
    4. extract_agent_context   - pending traces become agent-profile lessons
    5. distill_sessions        - gated guidance becomes entity-anchored lessons
    6. update_user_preferences - ratings fold into preference weights
    7. build_truth_subspace    - opt-in (build_truth_subspace=True)
    8. judge_stored_lessons    - coding distillation with a checkout; this tool passes none,
                                 so the stage is skipped with `no_checkout`
    9. review_conflicts        - on unless IMPROVE_REVIEW_CONFLICTS=false; needs an LLM
    10. global_context_index   - on unless IMPROVE_GLOBAL_CONTEXT_INDEX=false

    Stages 1-8 need session_ids and are skipped with `no_session_ids`
    otherwise. The reply lists every stage with its status (completed,
    already_completed, skipped, errored) and the skip reason.

    Parameters
    ----------
    session_ids : str, optional
        Comma-separated session IDs to bridge into the permanent graph.
    build_global_context_index : bool
        Also build the global context index.
    build_truth_subspace : bool
        Also build the truth subspace from the sessions' distilled learnings
        (needs session_ids and a graph backend with truth state).
    dataset_id : str, optional
        UUID from list_datasets. Omit for the sessions' dataset or, when
        unbound, this client's default memory.
    run_in_background : bool
        Return at once while the stages go on, for a dataset whose improve
        outlasts a tool call. The reply then lists no stages, and their
        outcome is only logged. No tool reports it. In direct mode the run
        ends with the MCP server.
    """
    parsed_dataset_id, invalid = _parse_dataset_id(dataset_id)
    if invalid:
        return invalid

    with redirect_stdout(sys.stderr):
        try:
            session_list = parse_csv_list(session_ids)
            if session_list:
                # An explicit UUID must agree with the session's original binding.
                bound, refusal = await _dataset_of_sessions(session_list)
                if refusal:
                    return [types.TextContent(type="text", text=f"Error: {refusal}")]
                if bound and parsed_dataset_id and bound != parsed_dataset_id:
                    text = f"Error: these sessions belong to dataset {bound}. Use that UUID."
                    return [types.TextContent(type="text", text=text)]
                parsed_dataset_id = parsed_dataset_id or bound
            dataset_name = None if parsed_dataset_id else _agent_scoped_default_dataset()
            label = str(parsed_dataset_id) if parsed_dataset_id else dataset_name
            result = await cognee_client.improve(
                dataset_name=dataset_name,
                session_ids=session_list,
                build_global_context_index=build_global_context_index,
                build_truth_subspace=build_truth_subspace,
                dataset_id=parsed_dataset_id,
                run_in_background=run_in_background,
            )
            return [types.TextContent(type="text", text=format_improve_result(result, label))]
        except Exception as e:
            error_msg = f"Improve failed: {e!s}"
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]


def format_improve_result(result, dataset_name: str) -> str:
    """Summarize an ImproveResult payload (dict from the API or model_dump) per stage."""
    if not isinstance(result, dict):
        return f"Improve completed for dataset '{dataset_name}'."
    # Deliberately NOT cognee.modules.improve.result.stage_detail_text: this
    # package depends on RELEASED cognee (see pyproject), which may predate
    # that helper — the same reason this formatter tolerates legacy payloads.
    # Keep the detail rule (reason; counts; error) in sync with it by hand.
    status = result.get("status", "completed")
    stages = result.get("stages") or []
    lines = [f"Improve {status} for dataset '{dataset_name}'."]
    if result.get("session_ids"):
        lines[0] += f" Sessions: {len(result['session_ids'])}."
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        detail = []
        if stage.get("reason"):
            detail.append(str(stage["reason"]))
        counts = stage.get("counts") or {}
        if isinstance(counts, dict) and counts:
            detail.append(", ".join(f"{k}={v}" for k, v in counts.items()))
        if stage.get("status") == "errored" and stage.get("error"):
            detail.append(str(stage["error"]))
        suffix = f" ({'; '.join(detail)})" if detail else ""
        lines.append(f"- {stage.get('stage', '?')}: {stage.get('status', '?')}{suffix}")
    if not stages and status == "running":
        lines.append(
            "The chain is running in the background. Its outcome is only logged: by the "
            f"Cognee server when one is connected, otherwise in {get_log_file_location()}"
        )
    if result.get("error") and status == "errored":
        lines.append(f"error: {result['error']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# V1 pipeline status tool
# ---------------------------------------------------------------------------


@registry.tool(
    tags={"status"},
    description=(
        "Check the progress of background ingestion started by remember(background=True). "
        "Reports active and completed pipeline jobs, including failures. "
        "Pass the same dataset_id as remember. Omit only for default memory."
    ),
)
async def cognify_status(
    pipelines: list[str] | None = None,
    dataset_id: DatasetId = None,
) -> list:
    """
    Get the current status of selected pipelines.

    This function retrieves information about current and recently completed
    pipeline operations in the selected dataset. Pass a `dataset_id` from
    `list_datasets` to select a dataset. When omitted
    it defaults to the current MCP client's agent-scoped dataset (e.g.
    "cursor_vscode_memory") so each agent sees its own status.

    Returns
    -------
    list
        A list containing a single TextContent object with the status information as a string.
        The status includes information about active and completed jobs for the
        requested pipelines.

    Notes
    -----
    - By default this checks "cognify_pipeline" (backward compatible)
    - Use `pipelines` to restrict to specific pipeline names
    - Status information includes job progress, execution time, and completion status
    - The status is returned in string format for easy reading
    - The UUID must belong to a dataset the caller can read.
      In API mode, and in Cloud mode (serve URL), status is read from the
      server's `GET /api/v1/datasets/status` endpoint
    """
    parsed_dataset_id, invalid = _parse_dataset_id(dataset_id)
    if invalid:
        return invalid
    dataset_id = str(parsed_dataset_id) if parsed_dataset_id else None
    default_name = _agent_scoped_default_dataset()
    label = dataset_id or default_name
    labels = [label]
    with redirect_stdout(sys.stderr):
        try:
            # Local SDK status takes raw IDs, so limit it to readable datasets too.
            datasets = await cognee_client.list_datasets()
            # A default write is tracked by name and an explicit one by UUID, so
            # the caller's default dataset is looked up under both.
            if dataset_id is None:
                try:
                    dataset = await _own_default_dataset(datasets)
                except ValueError as e:
                    return [types.TextContent(type="text", text=f"Error: {e}")]
                if dataset is not None:
                    labels.append(str(dataset["id"]))
            else:
                dataset = next((d for d in datasets if str(d.get("id")) == dataset_id), None)
                if dataset is not None and await _is_tracked_default(dataset, datasets):
                    labels.append(default_name)
            if dataset is None:
                # A background remember creates the dataset only when it runs.
                if (get_caller_id(), label) in _background_task_datasets.values():
                    text = f"⏳ Dataset '{label}' has no status yet: its remember is queued"
                else:
                    text = f"❌ Dataset '{label}' not found"
                return [types.TextContent(type="text", text=_with_task_errors(text, labels))]

            dataset_id = str(dataset["id"])
            requested_pipelines = list(dict.fromkeys(pipelines or ["cognify_pipeline"]))

            if len(requested_pipelines) == 1:
                status = await cognee_client.get_pipeline_status(
                    [dataset_id], requested_pipelines[0]
                )
            else:
                status: dict[str, dict] = {str(dataset_id): {}}
                for pipeline_name in requested_pipelines:
                    pipeline_status = await cognee_client.get_pipeline_status(
                        [dataset_id], pipeline_name
                    )
                    if str(dataset_id) in pipeline_status:
                        status[str(dataset_id)][pipeline_name] = pipeline_status[str(dataset_id)]

            return [types.TextContent(type="text", text=_with_task_errors(str(status), labels))]
        except NotImplementedError:
            error_msg = "❌ Pipeline status is not available in API mode"
            logger.error(error_msg)
            return [types.TextContent(type="text", text=error_msg)]
        except Exception as e:
            # Still report background errors even if pipeline status fails
            error_msg = _with_task_errors(f"❌ Failed to get cognify status: {e!s}", labels)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=error_msg)]


ReportDays = Annotated[int, Field(ge=1, description="How many days back from now to report on.")]
StaleAfterHours = Annotated[
    float | None,
    Field(
        gt=0,
        description=(
            "Report a data source as stale when its last sync is older than this many hours. "
            "Omit to report the age of each sync without calling any stale."
        ),
    ),
]


async def _memory_report(
    report: str, days: int, dataset_id: str | None, stale_after_hours: float | None = None
) -> list:
    """The ``usage``, ``coverage`` or ``health`` report of the last ``days`` days, as JSON text."""
    parsed_dataset_id, invalid = _parse_dataset_id(dataset_id)
    if invalid:
        return invalid
    until = datetime.now(timezone.utc)
    stale_after = timedelta(hours=stale_after_hours) if stale_after_hours else None
    with redirect_stdout(sys.stderr):
        try:
            result = await cognee_client.get_memory_report(
                report, until - timedelta(days=days), until, parsed_dataset_id, stale_after
            )
        except Exception as e:
            error_msg = _tool_error_text(f"Memory {report} failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    return [types.TextContent(type="text", text=json.dumps(result, indent=2))]


@registry.tool(tags={"status"})
async def memory_usage(days: ReportDays = 7, dataset_id: DatasetId = None) -> list:
    """How memory was used: calls, failures, latency and tokens.

    One entry per day, operation (remember, recall, search, forget, improve),
    user and dataset, over the calls I may see: my own and my agents', and
    those of datasets shared with me. `noop` calls ran and found nothing to
    do. Token fields are null when no call in the entry measured them. Pass
    dataset_id to report on one dataset.
    """
    return await _memory_report("usage", days, dataset_id)


@registry.tool(tags={"status"})
async def memory_coverage(days: ReportDays = 7, dataset_id: DatasetId = None) -> list:
    """How much of what was asked memory could answer: hit rate, miss causes, missed questions.

    Reports recall and search calls as hits (returned stored memory), misses,
    failed and unmeasured, the misses per cause (`no_match`, or the memory
    state reported instead of searching, such as `build_failed`), and the
    questions that missed or were asked again and whether a later call
    answered them. Questions are only my own and my agents'. Pass dataset_id
    to report on one dataset.
    """
    return await _memory_report("coverage", days, dataset_id)


@registry.tool(tags={"status"})
async def memory_health(
    days: ReportDays = 7,
    dataset_id: DatasetId = None,
    stale_after_hours: StaleAfterHours = None,
) -> list:
    """Whether memory is in a state to answer, and whether its data is fresh.

    `status` is `ok` or `degraded`. `sources` lists each connected data source
    with when it last synced, how long ago, its latest sync and `issues`
    (`never_synced`, `sync_degraded`, `sync_failed:<reason>`, `stale`).
    `datasets` gives the memory state of each dataset I can read and when it
    was last built. `failed_runs` are the remember, improve and pipeline runs
    that failed in the last `days` days. Use this when answers look out of
    date or empty.
    """
    return await _memory_report("health", days, dataset_id, stale_after_hours)


# ---------------------------------------------------------------------------
# Sessions: the memory loop the Cognee Claude Code plugin runs
# ---------------------------------------------------------------------------
#
# The plugin keeps one session per coding session: it stores every turn and
# runs improve(session_ids=...) over the session, so the conversation becomes
# permanent graph memory. These tools give any MCP client the same loop through
# the same API (POST /api/v1/remember/entry, /api/v1/sessions, /api/v1/improve).
#
# Two facts of cognee's session model shape them. A session is bound to one
# dataset by its first write, and later writes must use it. And session reads
# show every session the caller may see (its agents' too: on Cognee Cloud the
# plugin writes as an agent of the user), while writes and deletes only reach
# the caller's own; another identity's session is read-only here.

_MAX_SESSION_PAGE = 100
# GET /api/v1/sessions/{id} returns at most the latest 20 turns.
_MAX_SESSION_TURNS = 20
_NOT_YOURS = (
    "Session '{session_id}' belongs to another user or agent (for example the Cognee "
    "Claude Code plugin's agent): it can be read with get_session but not {action} "
    "from here. Start your own session with create_session."
)
_OWNER_UNKNOWN = (
    "Session '{session_id}' exists, but the server did not say whose it is, so it was "
    "not {action}: a write to another user's or agent's session would silently start a "
    "second session under the same id. Start a new session with create_session."
)


def _write_refusal(session: dict | None, session_id: str, action: str) -> str | None:
    """Why the caller may not write to ``session``, or None when it may.

    A write reaches only the caller's own session, so it goes ahead for a
    session that does not exist yet (None) or is known to be the caller's.
    One whose owner is unknown is refused like another identity's.
    """
    if session is None or session.get("owned_by_caller") is True:
        return None
    message = _NOT_YOURS if session.get("owned_by_caller") is False else _OWNER_UNKNOWN
    return message.format(session_id=session_id, action=action)


def _new_session_id() -> str:
    """A fresh session id, prefixed with the calling client like the plugin's
    ``claude_<id>`` sessions, so a session list shows who started it."""
    return f"{_client_slug() or 'mcp'}_{uuid4().hex[:16]}"


def _session_id_error(session_id: str | None) -> str | None:
    """Why ``session_id`` cannot name a session, or None when it can."""
    if not (session_id or "").strip():
        return "Error: 'session_id' is empty."
    if "/" in session_id:
        # The sessions API addresses a session in the URL path, where a "/" ends the id.
        return "Error: a session_id cannot contain '/'."
    return None


def _unlisted_hint(*names: str) -> str:
    """How to reach tools a client may not list: only when the search transform hides them."""
    hidden = [n for n in names if DEFAULT_TAG not in registry.tags.get(n, set())]
    if not hidden or not any(isinstance(t, BaseSearchTransform) for t in mcp._transforms):
        return ""
    return (
        f" ({', '.join(hidden)} may not be listed: find {'it' if len(hidden) == 1 else 'them'} "
        "with search_tools and call through call_tool.)"
    )


async def _dataset_names() -> dict[str, str]:
    """Dataset id -> name, to show names next to ids; empty when unavailable.

    For labels only. A decision that depends on a name reads the datasets
    itself, so a failed read fails the call instead of skipping the check.
    """
    try:
        datasets = await cognee_client.list_datasets()
    except Exception:
        logger.debug("Dataset names unavailable; showing ids only", exc_info=True)
        return {}
    return _names_by_id(datasets)


def _names_by_id(datasets: list[dict]) -> dict[str, str]:
    return {str(d["id"]): str(d.get("name") or "") for d in datasets if d.get("id")}


async def _dataset_of_sessions(session_ids: list[str]) -> tuple[UUID | None, str | None]:
    """The one dataset the caller's ``session_ids`` are bound to, as (UUID, None).

    (None, None) when none of them is bound yet; (None, reason) when one is not
    known to be the caller's or they are bound to different datasets.
    """
    sessions = await asyncio.gather(
        *(cognee_client.get_session(session_id, last_n=0) for session_id in session_ids)
    )
    bound: set[str] = set()
    for session_id, session in zip(session_ids, sessions):
        if refusal := _write_refusal(session, session_id, "improved"):
            return None, refusal
        if session and session.get("dataset_id"):
            bound.add(str(session["dataset_id"]))
    if len(bound) > 1:
        return None, (
            "these sessions belong to different datasets "
            f"({', '.join(sorted(bound))}); improve them one at a time."
        )
    return (UUID(bound.pop()) if bound else None), None


@registry.tool(tags={DEFAULT_TAG, "session"})
async def create_session() -> list:
    """Start a new memory session for this conversation and return its session_id.

    A session is Cognee's short-term memory of one conversation (chat), the
    same memory the Cognee Claude Code plugin keeps for every coding session.
    Use the returned session_id for the rest of the conversation:

    - remember_turn(session_id, question, answer) after each answer worth
      keeping, to store the turn;
    - add_feedback(session_id, qa_id, score, comment) when the user says an
      answer was right or wrong;
    - improve(session_ids=session_id, run_in_background=True) every few turns
      and when the conversation ends, to turn the session into permanent
      graph memory.

    For knowledge lookups call recall(query) without session_id: the
    conversation is already in your context, and a recall with a session_id
    answers from the session's own turns first and stores its lookup in the
    session as a turn.

    Nothing is stored yet: Cognee creates the session with its first stored
    turn, in that turn's dataset. To continue one of your earlier
    conversations, reuse its session_id instead (find it with list_sessions).
    """
    session_id = _new_session_id()
    dataset_name = _agent_scoped_default_dataset()
    text = (
        f"Created session '{session_id}'. Use session_id='{session_id}' for the rest of "
        "this conversation:\n"
        "- remember_turn(session_id, question, answer) after each answer worth keeping\n"
        "- add_feedback(session_id, qa_id, score, comment) when the user says an answer "
        "was right or wrong; the comment is what improve learns from\n"
        f"- improve(session_ids='{session_id}', run_in_background=True) every few turns "
        "and when the conversation ends, to make it permanent memory\n"
        "Use recall(query) without session_id for knowledge lookups.\n"
        f"Nothing is stored until the first turn. Turns go to dataset '{dataset_name}' "
        "unless you pass a dataset_id from list_datasets to remember_turn."
        + _unlisted_hint("add_feedback")
    )
    return [
        types.TextContent(
            type="text",
            text=text,
            _meta={"cognee/session": {"session_id": session_id, "dataset_name": dataset_name}},
        )
    ]


@registry.tool(tags={DEFAULT_TAG, "session"})
async def remember_turn(
    session_id: str,
    question: str,
    answer: str,
    context: str = "",
    node_set: list[str] | None = None,
    dataset_id: DatasetId = None,
) -> list:
    """Store one turn of the conversation, the user's question and your answer, in a session.

    This is how a session gets its content, the way the Cognee Claude Code
    plugin saves every turn: call it after each answer worth remembering.
    improve(session_ids=...) later makes the stored turns permanent graph
    memory. The reply carries the turn's qa_id, which add_feedback takes to
    rate the answer.

    Parameters
    ----------
    session_id : str
        The conversation's session: from create_session, or one of your
        earlier sessions from list_sessions to continue it.
    question : str
        What the user asked, in full or summarized.
    answer : str
        The answer you gave, in full or summarized.
    context : str, optional
        What the answer was based on, e.g. its sources or the memory it used.
    dataset_id : str, optional
        UUID from list_datasets for the first turn in a selected dataset.
        Omit to follow the session or start in this client's default memory.
        A session stays in its original dataset.
    node_set : list[str], optional
        Node-set names to file the session's memory under, e.g. a project.
        The first write that carries one pins it on the session; later writes
        must repeat it or omit it. improve keeps it on what it bridges into
        the graph.
    """
    if error := _session_id_error(session_id):
        return [types.TextContent(type="text", text=error)]
    if not (question or "").strip() or not (answer or "").strip():
        return [
            types.TextContent(
                type="text", text="Error: pass both the user's 'question' and your 'answer'."
            )
        ]
    session_id = session_id.strip()
    parsed_dataset_id, invalid = _parse_dataset_id(dataset_id)
    if invalid:
        return invalid
    dataset_id = str(parsed_dataset_id) if parsed_dataset_id else None
    with redirect_stdout(sys.stderr):
        try:
            # Looked up first, in every mode: a write only ever reaches the caller's
            # own session, so another identity's session with this id would be
            # silently forked; and a bound session takes the dataset it is bound to.
            session = await cognee_client.get_session(session_id, last_n=0)
            if refusal := _write_refusal(session, session_id, "continued"):
                return [types.TextContent(type="text", text=f"Error: {refusal}")]
            bound = (session or {}).get("dataset_id")
            if bound and dataset_id and str(bound) != dataset_id:
                text = (
                    f"Error: session '{session_id}' belongs to dataset {bound}. "
                    "Start a new session to use another dataset."
                )
                return [types.TextContent(type="text", text=text)]
            target_id = dataset_id or (str(bound) if bound else None)
            result = await cognee_client.remember_turn(
                session_id=session_id,
                question=question,
                answer=answer,
                context=context or "",
                dataset_name=None if target_id else _agent_scoped_default_dataset(),
                dataset_id=target_id,
                node_set=node_set,
            )
        except Exception as e:
            error_msg = _tool_error_text("Remember turn failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]

    qa_id = result.get("qa_id")
    if result.get("status") == "errored" or not qa_id:
        reason = result.get("error") or "the server returned no qa_id"
        return [types.TextContent(type="text", text=f"Error: Remember turn failed: {reason}")]
    dataset = result.get("dataset_name")
    if not dataset and not target_id:
        dataset = _agent_scoped_default_dataset()
    text = (
        f"Stored the turn in session '{session_id}' (dataset '{dataset or target_id}', qa_id={qa_id}). "
        f"If the user rates this answer: add_feedback(session_id='{session_id}', "
        f"qa_id='{qa_id}', score=1-5, comment=...)." + _unlisted_hint("add_feedback")
    )
    return [
        types.TextContent(
            type="text",
            text=text,
            _meta={
                "cognee/session": {
                    "session_id": session_id,
                    "qa_id": qa_id,
                    "dataset_name": dataset,
                    "dataset_id": result.get("dataset_id") or target_id,
                }
            },
        )
    ]


@registry.tool(tags={"session"})
async def add_feedback(
    session_id: str,
    qa_id: str,
    score: Annotated[int, Field(ge=1, le=5, strict=True)],
    comment: str | None = None,
) -> list:
    """Rate one answer in a session (feedback: a score and a comment) so improve can learn from it.

    Use it when the user says an answer was right or wrong, or rates it.
    Both are stored on the turn; rating it again replaces both. improve reads
    the comment when it distills lessons from the session, so always say in
    it which part was right or wrong. The score moves graph weights only for
    answers recall generated in the session (they record the graph elements
    they used), and those weights change ranking only when the server sets
    DEFAULT_FEEDBACK_INFLUENCE above 0.

    Parameters
    ----------
    session_id : str
        The session the answer belongs to.
    qa_id : str
        The answer's qa_id, from remember_turn's reply or from get_session.
    score : int
        1 (worst) to 5 (best). A thumbs up is 5, a thumbs down 1.
    comment : str, optional
        Which part of the answer was right or wrong, in a sentence.
    """
    if error := _session_id_error(session_id):
        return [types.TextContent(type="text", text=error)]
    if not (qa_id or "").strip():
        return [types.TextContent(type="text", text="Error: 'qa_id' is empty.")]
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        return [
            types.TextContent(
                type="text", text="Error: 'score' must be a whole number from 1 to 5."
            )
        ]
    session_id, qa_id = session_id.strip(), qa_id.strip()
    with redirect_stdout(sys.stderr):
        try:
            session = await cognee_client.get_session(session_id, last_n=0)
            if session is None:
                return [
                    types.TextContent(
                        type="text",
                        text=f"Error: no session '{session_id}'; nothing was saved.",
                    )
                ]
            if refusal := _write_refusal(session, session_id, "rated"):
                return [types.TextContent(type="text", text=f"Error: {refusal}")]
            result = await cognee_client.add_feedback(
                session_id=session_id,
                qa_id=qa_id,
                score=score,
                comment=comment,
                dataset_id=str(session["dataset_id"]) if session.get("dataset_id") else None,
            )
        except Exception as e:
            error_msg = _tool_error_text("Add feedback failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    if not result.get("updated"):
        return [
            types.TextContent(
                type="text",
                text=(
                    f"Error: session '{session_id}' has no answer with qa_id '{qa_id}'; "
                    "nothing was saved. get_session lists a session's answers and their "
                    "qa_ids." + _unlisted_hint("get_session")
                ),
            )
        ]
    note = "" if comment else " Add a comment next time: it is what improve learns from."
    return [
        types.TextContent(
            type="text",
            text=(
                f"Saved feedback {score}/5 on answer {qa_id} in session '{session_id}'. "
                f"improve(session_ids='{session_id}') reads it.{note}"
            ),
        )
    ]


@registry.tool(tags={"session"})
async def list_sessions(
    time_range: Literal["24h", "7d", "30d", "all"] = "7d",
    status: Literal["running", "completed", "failed", "abandoned"] | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list:
    """List your memory sessions (past conversations, chats), most recently active first.

    Each session is one conversation or coding session a client stored turns
    in, listed with its status, dataset and last activity: your chat history.
    Sessions of your agents (such as the Cognee Claude Code plugin's) and of
    datasets shared with you are listed too, marked read-only: they can be
    read with get_session but not continued, rated or deleted from here. Use
    it to find one of your past conversations to continue (pass its
    session_id to remember_turn), to read one with get_session, to improve
    one, or to delete one with forget(session_id=...).

    Parameters
    ----------
    time_range : str
        Sessions active in the last 24h (day), 7d (week, the default), 30d
        (month), or all.
    status : str, optional
        Only running, completed, failed or abandoned sessions. "abandoned" is a
        running session idle for over 30 minutes.
    limit : int
        Sessions per page, 1-100 (default 20).
    offset : int
        Sessions to skip, to read the next page.
    """
    if not 1 <= limit <= _MAX_SESSION_PAGE:
        return [
            types.TextContent(
                type="text", text=f"Error: 'limit' must be from 1 to {_MAX_SESSION_PAGE}."
            )
        ]
    if offset < 0:
        return [types.TextContent(type="text", text="Error: 'offset' cannot be negative.")]
    with redirect_stdout(sys.stderr):
        try:
            page = await cognee_client.list_sessions(
                time_range=time_range, status=status, limit=limit, offset=offset
            )
            names = await _dataset_names() if page.get("sessions") else {}
        except Exception as e:
            error_msg = _tool_error_text("List sessions failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    return [types.TextContent(type="text", text=format_session_list(page, names, time_range))]


@registry.tool(tags={"session"})
async def get_session(session_id: str, last_n: int = 10) -> list:
    """Read one memory session (one conversation): its latest turns, status and dataset.

    Show the question/answer turns stored in the session, newest last, and its
    latest tool calls, each turn with the qa_id add_feedback takes and any
    rating it already has. Use it to pick up an earlier conversation or to look
    up a qa_id. A session of another user or agent is marked read-only.

    Parameters
    ----------
    session_id : str
        The session to read, e.g. from create_session or list_sessions.
    last_n : int
        How many of the latest turns to show, 1-20 (default 10).
    """
    if error := _session_id_error(session_id):
        return [types.TextContent(type="text", text=error)]
    if not 1 <= last_n <= _MAX_SESSION_TURNS:
        return [
            types.TextContent(
                type="text", text=f"Error: 'last_n' must be from 1 to {_MAX_SESSION_TURNS}."
            )
        ]
    session_id = session_id.strip()
    with redirect_stdout(sys.stderr):
        try:
            record = await cognee_client.get_session(session_id, last_n=last_n)
            names = await _dataset_names() if record and record.get("dataset_id") else {}
        except Exception as e:
            error_msg = _tool_error_text("Get session failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    if record is None:
        return [
            types.TextContent(
                type="text",
                text=(
                    f"No session '{session_id}'. A session exists once a turn is stored in "
                    "it; list_sessions shows yours."
                ),
            )
        ]
    return [types.TextContent(type="text", text=format_session_detail(record, names))]


async def _dataset_caller_id(datasets: list[dict]) -> str | None:
    """Look up the caller only when the listing includes ownership information."""
    if not any(dataset_owner_id(d) for d in datasets):
        return None
    try:
        return await cognee_client.caller_user_id()
    except (httpx.HTTPError, ValueError):
        logger.warning("Dataset ownership unavailable", exc_info=True)
        return None


async def _own_default_dataset(datasets: list[dict]) -> dict | None:
    """The caller's own dataset with this client's default name, or None if it has none.

    A dataset shared with the caller may have the same name, even when it is
    the only one, so a match counts only once its owner ID is the caller's.
    Raises ValueError when ownership cannot be established: the listing has no
    owner IDs, the caller is unknown, or the caller owns several.
    """
    default_name = _agent_scoped_default_dataset()
    matches = [d for d in datasets if d.get("name") == default_name]
    if not matches:
        return None
    caller = await _dataset_caller_id(matches)
    if not caller:
        raise ValueError(
            "cannot identify your default dataset. Pass dataset_id from list_datasets."
        )
    matches = [d for d in matches if dataset_owner_id(d) == caller]
    if len(matches) > 1:
        raise ValueError(
            f"several datasets are named '{default_name}'. Pass dataset_id from list_datasets."
        )
    return matches[0] if matches else None


async def _is_tracked_default(dataset: dict, datasets: list[dict]) -> bool:
    """Whether ``dataset`` is the caller's default and a write was tracked by its name."""
    default_name = _agent_scoped_default_dataset()
    if dataset.get("name") != default_name:
        return False
    tracked = (get_caller_id(), default_name)
    if tracked not in _task_errors and tracked not in _background_task_datasets.values():
        return False
    try:
        return await _own_default_dataset(datasets) is dataset
    except ValueError:
        return False


def _pending_write_labels() -> set[str]:
    """The labels the caller's background remembers that are still running were tracked under."""
    caller_id = get_caller_id()
    return {
        label
        for task, (owner, label) in _background_task_datasets.items()
        if not task.done() and owner == caller_id
    }


def _write_is_queued(dataset_ids: list[UUID] | None) -> bool:
    """Whether a background remember is still running for the datasets a recall reads."""
    pending = _pending_write_labels()
    if dataset_ids is None:
        return bool(pending)
    return not pending.isdisjoint(str(dataset_id) for dataset_id in dataset_ids)


async def _empty_recall_state(
    dataset_ids: list[UUID] | None, marker: RecallState | None, deadline: float
) -> RecallState:
    """Why a recall came back empty: a queued default write, else ``marker`` or the diagnostics.

    A default write is tracked by the default dataset's name, so a recall
    filtered by UUID checks whether one of its IDs is the caller's own default.
    The dataset listing that takes is handed on to the diagnostics.
    """
    visible = None
    if dataset_ids is not None and _agent_scoped_default_dataset() in _pending_write_labels():
        hop = max(0.2, deadline - asyncio.get_running_loop().time())
        visible = await cognee_client.list_datasets(timeout=hop)
        try:
            own_default = await _own_default_dataset(visible)
        except ValueError:
            own_default = None
        if own_default and str(own_default["id"]) in {str(i) for i in dataset_ids}:
            return RecallState("indexing")
    if marker is not None:
        return marker
    return await cognee_client.get_recall_state(
        dataset_ids=dataset_ids, deadline=deadline, visible=visible
    )


@registry.tool(tags={"datasets"})
async def create_dataset(name: str) -> list:
    """Create an empty dataset you own, only when the user requests a new one.

    Pass a new name without spaces or dots. Existing datasets, including
    shared ones, use the UUID from list_datasets. Never create a copy to
    work around missing permissions. Use the returned dataset_id for writes.
    """
    with redirect_stdout(sys.stderr):
        try:
            if not name.strip():
                raise ValueError("Choose a nonempty dataset name.")
            check_dataset_name(name)
            matches = [d for d in await cognee_client.list_datasets() if d.get("name") == name]
            if matches:
                ids = ", ".join(str(d["id"]) for d in matches)
                text = (
                    f"Error: '{name}' already exists ({ids}). No dataset created. "
                    "Check ownership with list_datasets. Ask the user which UUID to use "
                    "or what to name the new dataset."
                )
                return [types.TextContent(type="text", text=text)]
            dataset_id = await cognee_client.create_dataset(name)
        except Exception as e:
            error_msg = _tool_error_text("Create dataset failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    return [
        types.TextContent(
            type="text",
            text=f"Created empty dataset '{name}'. Use dataset_id='{dataset_id}' with remember.",
            _meta={"cognee/dataset": {"dataset_id": str(dataset_id), "name": name}},
        )
    ]


@registry.tool(tags={DEFAULT_TAG, "datasets"})
async def list_datasets() -> list:
    """List the datasets I have access to, including names, UUIDs and ownership.

    Use the matching UUID for both owned and shared datasets. Ask which
    one if the name is ambiguous. Read access alone does not grant write
    access. Pass dataset_ids to recall or code_search and dataset_id to
    remember, remember_turn, cognify_status, improve or forget. If
    create_dataset is unlisted, find it with search_tools and use call_tool.
    """
    with redirect_stdout(sys.stderr):
        try:
            datasets = await cognee_client.list_datasets()
            caller_id = await _dataset_caller_id(datasets)
        except Exception as e:
            error_msg = _tool_error_text("List datasets failed", e)
            logger.exception(error_msg)
            return [types.TextContent(type="text", text=f"Error: {error_msg}")]
    return [types.TextContent(type="text", text=format_dataset_list(datasets, caller_id=caller_id))]


def _sanitize_client_name(name: str) -> str:
    import re

    # Strip parenthetical suffixes that bridges like mcp-remote append, e.g.
    # "cursor-vscode (via mcp-remote 0.1.37)" -> "cursor-vscode".
    cleaned = re.sub(r"\s*\(.*?\)\s*$", "", (name or "").strip())
    s = re.sub(r"[^a-z0-9_]+", "_", cleaned.lower()).strip("_")
    return s or "unknown"


def _is_agent_scoping_enabled() -> bool:
    """Whether per-client default datasets are active.

    Controlled by COGNEE_MCP_AGENT_SCOPED env var (default: 'true').
    When 'false', tools fall back to 'main_dataset' as the default,
    matching the pre-agent-scoping behavior.
    """
    return os.getenv("COGNEE_MCP_AGENT_SCOPED", "true").strip().lower() != "false"


def _agent_scoped_default_dataset() -> str:
    """Return the default dataset for the current MCP request.

    With agent scoping enabled (default), reads client_info.name from the
    active request context and returns '{sanitized}_memory' (e.g.
    'cursor_vscode_memory'). Falls back to 'main_dataset' when:
      - agent scoping is disabled via COGNEE_MCP_AGENT_SCOPED=false, or
      - no client identity is available on the request.

    Only used for implicit, per-client memory. An agent selects a specific
    dataset by UUID.
    """
    if not _is_agent_scoping_enabled():
        return "main_dataset"
    client = _client_slug()
    return f"{client}_memory" if client else "main_dataset"


def _client_slug() -> str | None:
    """The calling client's sanitized name, or None outside a named client session."""
    from fastmcp.server.dependencies import get_context

    # Outside a request there is no context and no session; both raise
    # RuntimeError, which is the "no client identity" case.
    try:
        params = get_context().session.client_params
    except RuntimeError:
        return None
    if params and params.client_info and params.client_info.name:
        return _sanitize_client_name(params.client_info.name)
    return None


async def main():
    global cognee_client

    # Operations run in-process by this MCP server record origin="mcp" in
    # pipeline_runs. (In client mode the remote API records origin="api".)
    # Guarded because cognee-mcp depends on cognee from PyPI (see
    # pyproject.toml), which may predate cognee.modules.operations — origin
    # stamping is optional, booting is not. Loud, not silent: the warning
    # names exactly what is degraded and when the guard can be deleted.
    try:
        from cognee.modules.operations import ORIGIN_MCP, set_operation_origin

        set_operation_origin(ORIGIN_MCP)
    except ImportError:
        logger.warning(
            "Installed cognee has no cognee.modules.operations — pipeline_runs "
            "records from this MCP server will show origin='sdk' instead of "
            "'mcp'. Remove this guard once cognee-mcp requires a cognee release "
            "that ships the operations module (SDK-399)."
        )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--transport",
        choices=["sse", "stdio", "http"],
        default="stdio",
        help="Transport to use for communication with the client. (default: stdio)",
    )

    # HTTP transport options
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the HTTP server to (default: 127.0.0.1)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the HTTP server to (default: 8000)",
    )

    parser.add_argument(
        "--path",
        default=None,
        help="Path for the MCP HTTP endpoint. Defaults per transport: /mcp for "
        "http, /sse for sse. Applies to http and sse only; ignored for stdio.",
    )

    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Log level for the HTTP server (default: info)",
    )

    parser.add_argument(
        "--no-migration",
        default=False,
        action="store_true",
        help="Argument stops database migration from being attempted",
    )

    parser.add_argument(
        "--tool-mode",
        default=None,
        choices=TOOL_MODES,
        help="How many tools to advertise in tools/list. 'default' pins the memory API "
        "and makes the rest discoverable via search_tools; "
        "'minimal' pins only the memory API; 'all' advertises every tool. "
        "Can also be set via COGNEE_MCP_TOOL_MODE. (default: default)",
    )

    # Cognee API connection options
    parser.add_argument(
        "--api-url",
        default=os.getenv("COGNEE_BASE_URL"),
        help="Base URL of a running Cognee FastAPI server or Cognee Cloud tenant "
        "(e.g., https://<tenant>.cognee.ai). If provided, the MCP server connects to the "
        "API instead of using cognee directly. Can also be set via the COGNEE_BASE_URL env var.",
    )

    parser.add_argument(
        "--api-token",
        default=os.getenv("COGNEE_API_KEY"),
        help="Authentication token for the API, sent as X-Api-Key (required if the API has "
        "authentication enabled). Can also be set via the COGNEE_API_KEY env var.",
    )

    parser.add_argument(
        "--api-auth-scheme",
        choices=["bearer", "x-api-key"],
        default=os.getenv("COGNEE_API_AUTH_SCHEME"),
        help="Authentication scheme for API mode: 'bearer' (default, sends Authorization: Bearer <token>) "
        "or 'x-api-key' (sends X-Api-Key: <token>, required for self-hosted API keys). "
        "Can also be set via the COGNEE_API_AUTH_SCHEME env var.",
    )

    # Cognee Cloud connection options
    parser.add_argument(
        "--serve-url",
        default=None,
        help="Cognee Cloud or remote instance URL (e.g., https://your-instance.cognee.ai). "
        "Calls cognee.serve() at startup so all SDK operations route to the cloud. "
        "Can also be set via COGNEE_SERVICE_URL env var.",
    )

    parser.add_argument(
        "--serve-api-key",
        default=None,
        help="API key for the Cognee Cloud instance. Can also be set via COGNEE_API_KEY env var.",
    )

    args = parser.parse_args()

    # Initialize the global CogneeClient
    cognee_client = CogneeClient(
        api_url=args.api_url,
        api_token=args.api_token,
        api_auth_scheme=args.api_auth_scheme,
    )

    host = args.host
    port = int(args.port)
    apply_tool_mode(args.tool_mode)

    # Resolve cloud connection: CLI args take precedence over env vars
    serve_url = args.serve_url or os.environ.get("COGNEE_SERVICE_URL", "")
    serve_api_key = args.serve_api_key or os.environ.get("COGNEE_API_KEY", "")

    # Connect to Cognee Cloud if configured (before migrations — cloud handles its own DB)
    if serve_url and not args.api_url:
        import cognee

        serve_kwargs = {"url": serve_url}
        if serve_api_key:
            serve_kwargs["api_key"] = serve_api_key
        await cognee.serve(**serve_kwargs)
        logger.info(f"Connected to Cognee Cloud: {serve_url}")

    # Skip migrations when in API or Cloud mode (remote handles its own database)
    is_remote = bool(args.api_url) or bool(serve_url)
    if not args.no_migration and not is_remote:
        from cognee.run_migrations import run_migrations

        logger.info("Running database migrations...")

        # Migrations print progress and "table already exists" notices to
        # stdout. In stdio transport stdout is the JSON-RPC channel, so route
        # that output to stderr — the same guard every tool applies around its
        # cognee calls.
        with redirect_stdout(sys.stderr):
            # run_migrations() alone — it tells a fresh database from an
            # existing one (fresh: schema from the models + `alembic stamp
            # head`; existing: Alembic deltas + the graph/vector data chain).
            # Running setup() before it used to spoil that check: create_all
            # built the schema unstamped, so a brand-new database was
            # classified as existing and replayed the full migration history.
            # Vector-store tables are created on first write (add() runs
            # setup()), the same as every SDK flow.
            await run_migrations()

        logger.info("Database migrations done.")
    elif not is_remote:
        logger.info("Skipping DB migrations")

    housekeeping = None
    if args.transport != "stdio":
        mcp.auth = _network_auth(host, port, serve_url=serve_url, serve_api_key=serve_api_key)
        if isinstance(mcp.auth, CogneeOAuthProvider):
            await _prepare_sign_in(host, mcp.auth)
            housekeeping = asyncio.create_task(mcp.auth.remove_expired_entries())
            logger.info(
                "MCP callers sign in with a cognee account at %s, or send a cognee API key "
                "as 'Authorization: Bearer <key>'.",
                mcp.auth.base_url,
            )
        elif isinstance(mcp.auth, ApiCredentialVerifier):
            logger.info(_api_mode_sign_in_notice(args.api_auth_scheme))

    try:
        match args.transport.lower():
            case "sse":
                sse_path = args.path or fastmcp.settings.sse_path
                logger.info(f"Running MCP server with SSE transport on {host}:{port}{sse_path}")
                await _serve_with_cors("sse", host, port, args.log_level, args.path)
            case "http":
                http_path = args.path or fastmcp.settings.streamable_http_path
                logger.info(
                    f"Running MCP server with Streamable HTTP transport on {host}:{port}{http_path}"
                )
                await _serve_with_cors("http", host, port, args.log_level, args.path)
            case _:
                logger.info("Running MCP server with stdio")
                # show_banner=False: the banner is cosmetic and its version check
                # makes a network call on every startup.
                await mcp.run_stdio_async(show_banner=False)
    finally:
        if housekeeping is not None:
            housekeeping.cancel()
        # Drain background tasks with a bounded timeout so a hung cognify can't
        # block shutdown indefinitely. Then close the HTTP client pool.
        if _background_tasks:
            logger.info(f"Awaiting {len(_background_tasks)} background task(s) before shutdown")
            try:
                await asyncio.wait_for(
                    asyncio.gather(*_background_tasks, return_exceptions=True),
                    timeout=10.0,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"{len(_background_tasks)} background task(s) still running at shutdown; cancelling"
                )
                for t in _background_tasks:
                    t.cancel()
        if cognee_client is not None:
            await cognee_client.close()


if __name__ == "__main__":
    logger = setup_logging()

    try:
        asyncio.run(main())
    except Exception as e:
        logger.error(f"Error initializing Cognee MCP server: {e!s}")
        raise
