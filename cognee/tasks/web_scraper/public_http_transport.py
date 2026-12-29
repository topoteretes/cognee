"""HTTP connections pinned to checked addresses, keeping the original Host and SNI.

A URL check followed by the HTTP client's own DNS lookup is open to DNS rebinding:
the name can resolve to a public address for the check and to an internal one for
the connection. This transport resolves and checks the host when it opens the
socket, and connects to an address it checked. Redirects and retries open their
sockets through the same check. The pool stays keyed by the original origin, so
TLS connections are never shared between names that resolve to the same address.

An operator can instead send every connection through an explicit egress proxy,
which then resolves and connects, and must enforce the destination policy itself.
"""

import asyncio
import ssl

import httpcore
import httpx

from .ssrf_protection import require_http_requests_allowed, validate_outbound_url


class PublicNetworkBackend(httpcore.AsyncNetworkBackend):
    def __init__(self):
        self.backend = httpcore.AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout

        def remaining():
            return None if deadline is None else max(0.0, deadline - loop.time())

        authority = f"[{host}]" if ":" in host else host
        try:
            addresses = await asyncio.wait_for(
                validate_outbound_url(f"https://{authority}:{port}/"), remaining()
            )
            for index, address in enumerate(addresses):
                # Split the remaining budget among the remaining addresses, so an
                # address that drops packets cannot use up every attempt.
                budget = remaining()
                attempt_timeout = None if budget is None else budget / (len(addresses) - index)
                try:
                    return await asyncio.wait_for(
                        self.backend.connect_tcp(
                            str(address),
                            port,
                            timeout=attempt_timeout,
                            local_address=local_address,
                            socket_options=socket_options,
                        ),
                        attempt_timeout,
                    )
                except asyncio.TimeoutError as error:
                    if index == len(addresses) - 1:
                        raise httpcore.ConnectTimeout("DNS/connect deadline exceeded") from error
                except (httpcore.ConnectError, httpcore.ConnectTimeout):
                    if index == len(addresses) - 1:
                        raise
        except asyncio.TimeoutError as error:
            raise httpcore.ConnectTimeout("DNS/connect deadline exceeded") from error

    async def connect_unix_socket(self, *args, **kwargs):
        raise httpcore.ConnectError("Unix sockets are not an outbound URL destination")

    async def sleep(self, seconds):
        await self.backend.sleep(seconds)


class PublicHTTPTransport(httpx.AsyncHTTPTransport):
    """HTTPX transport whose every connection goes through ``PublicNetworkBackend``.

    Environment proxies (``HTTP_PROXY``, ``HTTPS_PROXY``) are not used: a proxy
    resolves the host itself, outside this check.

    Args:
        proxy_url: Explicit egress proxy. Every connection goes through it, so the
            proxy resolves and connects and must enforce the destination policy.
            Each request URL is still checked here first.
        ca_bundle: PEM file of certificate authorities to trust, e.g. for a proxy
            that re-signs TLS. It replaces the default trusted CAs. It also
            verifies an ``https://`` proxy's own certificate. Certificate and
            hostname verification stay on.
    """

    def __init__(self, *, proxy_url: str | None = None, ca_bundle: str | None = None):
        ssl_context = ssl.create_default_context(cafile=ca_bundle) if ca_bundle else None
        proxy = None
        if proxy_url is not None:
            # httpcore takes a TLS context for the proxy connection only for an
            # https:// proxy.
            proxy_tls = httpx.URL(proxy_url).scheme == "https"
            proxy = httpx.Proxy(proxy_url, ssl_context=ssl_context if proxy_tls else None)
        super().__init__(trust_env=False, proxy=proxy, verify=ssl_context or True)
        self._proxy_url = proxy_url
        if proxy_url is None:
            # HTTPX does not expose httpcore's network_backend argument. Keep its SSL
            # context, limits and exception mapping, and replace only DNS and TCP.
            # test_public_http_transport covers this hook across dependency upgrades.
            self._pool._network_backend = PublicNetworkBackend()

    async def handle_async_request(self, request):
        require_http_requests_allowed()  # Also applies to reused connections.
        if self._proxy_url is not None:
            # The proxy connects; still refuse a destination this process can see
            # is internal, including each redirect hop.
            try:
                await asyncio.wait_for(
                    validate_outbound_url(str(request.url)),
                    request.extensions.get("timeout", {}).get("connect"),
                )
            except asyncio.TimeoutError as error:
                raise httpx.ConnectTimeout("DNS deadline exceeded", request=request) from error
        return await super().handle_async_request(request)
