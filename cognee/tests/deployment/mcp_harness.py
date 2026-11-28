"""Helpers for the MCP Docker HTTP e2e suite (T3 / #3361).

Drive the built ``cognee-mcp`` image over HTTP (Docker CLI + httpx + mcp): image
availability, a free-port picker, a health poller, a container context manager
with guaranteed teardown, the sign-in an MCP client performs, and an MCP
streamable-HTTP client session.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import logging
import secrets
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Iterator
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

# Port the MCP server listens on inside the container (entrypoint default).
CONTAINER_HTTP_PORT = 8000

# The account the suite signs in with: the container gives the default user
# this password at start, like any deployment that sets DEFAULT_USER_PASSWORD.
USER_EMAIL = "default_user@example.com"
USER_PASSWORD = "mcp-e2e-password"


def docker_available() -> bool:
    """Return True when a usable Docker daemon is reachable."""
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "info"],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False
    return True


def image_exists(tag: str) -> bool:
    """Return True when ``tag`` is present in the local image store."""
    return (
        subprocess.run(
            ["docker", "image", "inspect", tag],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def free_port() -> int:
    """Reserve and return a free TCP port on the loopback interface."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_health(url: str, timeout: float = 120.0) -> None:
    """Poll an HTTP health endpoint until it returns 200 or raise ``TimeoutError``."""
    import httpx

    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code == 200:
                return
        except Exception as exc:  # poller intentionally tolerant
            logger.debug("Ignoring exception in wait_for_health", exc_info=True)
            last_error = exc
        time.sleep(1.0)
    raise TimeoutError(
        f"Health check {url!r} did not pass within {timeout:.0f}s; last error: {last_error}"
    )


class MCPContainer:
    """A running ``cognee-mcp`` container in HTTP transport (direct) mode."""

    def __init__(self, name: str, host_port: int):
        self.name = name
        self.host_port = host_port

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.host_port}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"

    @property
    def mcp_url(self) -> str:
        return f"{self.base_url}/mcp"

    def sign_in(self, email: str = USER_EMAIL, password: str = USER_PASSWORD) -> str:
        """Sign in the way an MCP client does and return the access token.

        Registers a client, follows ``/authorize`` to the login page, posts the
        credentials a user would type, and exchanges the returned code.
        """
        import httpx

        redirect_uri = "http://127.0.0.1:1/callback"
        verifier = secrets.token_urlsafe(48)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        with httpx.Client(base_url=self.base_url, timeout=30) as http:
            registration = http.post(
                "/register",
                json={
                    "client_name": "cognee deployment tests",
                    "redirect_uris": [redirect_uri],
                    "grant_types": ["authorization_code", "refresh_token"],
                    "response_types": ["code"],
                    "token_endpoint_auth_method": "none",
                },
            )
            registration.raise_for_status()
            client_id = registration.json()["client_id"]
            authorize = http.get(
                "/authorize",
                params={
                    "response_type": "code",
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                },
            )
            assert authorize.status_code == 302, authorize.text
            login_id = parse_qs(urlsplit(authorize.headers["location"]).query)["login"][0]
            login = http.post(
                "/oauth/login", data={"login": login_id, "email": email, "password": password}
            )
            assert login.status_code == 302, f"sign-in failed ({login.status_code}): {login.text}"
            code = parse_qs(urlsplit(login.headers["location"]).query)["code"][0]
            tokens = http.post(
                "/token",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": redirect_uri,
                    "client_id": client_id,
                    "code_verifier": verifier,
                },
            )
            tokens.raise_for_status()
            return tokens.json()["access_token"]

    def logs(self) -> str:
        """Return combined stdout+stderr from ``docker logs`` (for debugging)."""
        result = subprocess.run(
            ["docker", "logs", self.name],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout + result.stderr


@contextlib.contextmanager
def run_mcp_http_container(
    image: str,
    *,
    extra_env: dict | None = None,
    health_timeout: float = 120.0,
) -> Iterator[MCPContainer]:
    """Start cognee-mcp with ``TRANSPORT_MODE=http``, yield it, always tear down.

    ``LLM_API_KEY`` is a dummy: the exercised session-cache recall matches stored
    text by keyword and needs no model, so the assertions stay deterministic and
    key-free. (A background session-distillation step may log a benign embedding
    error under the dummy key; it does not affect the round-trip.)
    """
    port = free_port()
    name = f"cognee-mcp-t3-{port}"

    env = {
        "TRANSPORT_MODE": "http",
        "LLM_API_KEY": "mock-key",
        "ENV": "local",
        # The published address, which sign-in redirects the browser to.
        "MCP_BASE_URL": f"http://127.0.0.1:{port}",
        "DEFAULT_USER_PASSWORD": USER_PASSWORD,
    }
    if extra_env:
        env.update(extra_env)

    env_args: list[str] = []
    for key, value in env.items():
        env_args += ["-e", f"{key}={value}"]

    subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)

    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"{port}:{CONTAINER_HTTP_PORT}",
            *env_args,
            image,
        ],
        check=True,
    )

    container = MCPContainer(name=name, host_port=port)
    try:
        try:
            wait_for_health(container.health_url, timeout=health_timeout)
        except Exception:
            print(
                f"\n----- docker logs {name} -----\n"
                f"{container.logs()}\n"
                f"------------------------------"
            )
            raise
        yield container
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


@contextlib.asynccontextmanager
async def mcp_client_session(mcp_url: str, access_token: str) -> AsyncIterator[object]:
    """Open an initialized, authenticated MCP client session over streamable HTTP."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    async with (
        streamablehttp_client(mcp_url, headers={"Authorization": f"Bearer {access_token}"}) as (
            read_stream,
            write_stream,
            _get_session_id,
        ),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        yield session
