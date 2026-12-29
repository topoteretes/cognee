import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
from urllib.parse import unquote, urldefrag, urlparse

import httpx

from cognee.shared.logging_utils import get_logger
from cognee.tasks.web_scraper.public_http_transport import PublicHTTPTransport
from cognee.tasks.web_scraper.ssrf_protection import (
    SSRFProtectionError,
    require_http_requests_allowed,
    validate_outbound_url,
)
from cognee.tasks.web_scraper.types import UrlsToHtmls

logger = get_logger()

try:
    from protego import Protego
except ImportError:
    logger.debug("Failed to import protego, make sure to install using pip install protego>=0.1")
    Protego = None

try:
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import async_playwright
except ImportError:
    logger.debug(
        "Failed to import playwright, make sure to install using pip install playwright>=1.48.0"
    )
    async_playwright = None

# Chromium's own limit; past it the browser fails with ERR_TOO_MANY_REDIRECTS.
MAX_REDIRECTS = 20
# Chromium has no network of its own: every request it makes must be answered by
# the route handler, which fetches it through PublicHTTPTransport. A request that
# skips the handler (WebRTC, a worker, a feature not thought of) goes to a proxy
# nothing listens on, loopback included, and Chromium cannot resolve any name.
BROWSER_PROXY = {"server": "http://127.0.0.1:9"}
BROWSER_ARGS = [
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
    "--host-resolver-rules=MAP * ~NOTFOUND",
    "--proxy-bypass-list=<-loopback>",
]
# Workers send WebSockets that context.route_web_socket() never sees, and their
# requests can come from blob: scripts the route handler never sees either.
# Removing the constructors in every frame stops pages from starting them.
BLOCK_WORKERS_SCRIPT = "delete globalThis.Worker; delete globalThis.SharedWorker;"
# Request headers HTTPX sets itself. Accept-Encoding is dropped so the server only
# uses encodings HTTPX can decode.
SKIPPED_REQUEST_HEADERS = frozenset({"host", "connection", "content-length", "accept-encoding"})
# HTTPX has decoded the body, so its original framing no longer applies.
SKIPPED_RESPONSE_HEADERS = frozenset({"content-encoding", "content-length", "transfer-encoding"})
# A page is rendered for its text. These are its largest downloads and carry none.
BLOCKED_RESOURCE_TYPES = frozenset({"image", "media", "font"})
# Every routed body is held in Python before Playwright takes it, so each one is
# capped (decompressed size). WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES overrides it.
DEFAULT_MAX_BROWSER_RESPONSE_BYTES = 25 * 1024 * 1024


async def _browser_http_client(
    timeout: float, proxy_url: str | None = None, ca_bundle: str | None = None
) -> httpx.AsyncClient:
    """HTTP client for the browser's requests; every connection it opens is checked.

    It follows redirects as a browser does (a 303, or a 301/302 after a POST,
    becomes a GET), and each hop connects through the same check.
    """
    # Building the SSL context reads the CA store, which blocks.
    transport = await asyncio.to_thread(
        PublicHTTPTransport, proxy_url=proxy_url, ca_bundle=ca_bundle
    )
    return httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        trust_env=False,
    )


async def _fetch_for_browser(
    client: httpx.AsyncClient, request, max_bytes: int | None = None
) -> tuple[httpx.Response, bytes]:
    """Fetch a routed browser request through ``client``, following redirects.

    Returns the final response and its decoded body. The response's ``history``
    lists the redirects that led to it.

    Redirects are followed here, one hop at a time, rather than by HTTPX: HTTPX
    reads and decodes the whole body of every redirect before it moves on, with no
    limit. Here a redirect is closed unread, so ``max_bytes`` bounds everything
    read for the request.

    Raises:
        ValueError: if the decoded body is larger than ``max_bytes``. A partial
            body is never returned.
        httpx.TooManyRedirects: after ``client.max_redirects`` redirects.
    """
    headers = {
        name: value
        for name, value in (await request.all_headers()).items()
        if name.lower() not in SKIPPED_REQUEST_HEADERS
    }
    outgoing = client.build_request(
        request.method, request.url, headers=headers, content=request.post_data_buffer
    )
    redirects: list[httpx.Response] = []
    while True:
        response = await client.send(outgoing, stream=True, follow_redirects=False)
        # HTTPX builds the next hop as it would itself (a 303, or a 301/302 after a
        # POST, becomes a GET); it is None when the response is not a redirect.
        if response.next_request is None:
            break
        await response.aclose()
        redirects.append(response)
        if len(redirects) > client.max_redirects:
            raise httpx.TooManyRedirects(
                "Exceeded maximum allowed redirects.", request=response.next_request
            )
        outgoing = response.next_request
    try:
        chunks = []
        size = 0
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if max_bytes is not None and size > max_bytes:
                raise ValueError("Browser response exceeds max_browser_response_bytes")
            chunks.append(chunk)
    finally:
        await response.aclose()
    response.history = redirects
    # Joined once: Playwright takes bytes (not a bytearray), so this is the only copy.
    return response, b"".join(chunks)


def _fulfillment(response: httpx.Response, body: bytes) -> dict:
    """Arguments for ``route.fulfill()`` that hand ``response`` to the browser."""
    headers: dict[str, str] = {}
    for name, value in response.headers.multi_items():
        if name.lower() in SKIPPED_RESPONSE_HEADERS:
            continue
        # Repeated headers are joined with commas. Set-Cookie values contain commas,
        # so they are joined with newlines, which Playwright splits into cookies. A
        # newline in any other header stalls the request in Chromium.
        separator = "\n" if name.lower() == "set-cookie" else ", "
        headers[name] = f"{headers[name]}{separator}{value}" if name in headers else value
    return {"status": response.status_code, "headers": headers, "body": body}


def _is_main_frame_navigation(request, page) -> bool:
    """Return whether ``request`` navigates the main frame of ``page``."""
    if page is None or not request.is_navigation_request():
        return False
    try:
        frame = request.frame
    except PlaywrightError:
        # A popup's first navigation is issued before its frame exists.
        return False
    return frame == page.main_frame


def _navigation_key(url: str) -> str:
    """Return ``url`` in a form that HTTPX's and Chromium's spellings of it share.

    Chromium leaves the fragment out of a request's URL and percent-encodes
    characters such as ``'`` that HTTPX keeps as they are.
    """
    return unquote(urldefrag(url).url)


async def _refuse_websocket(websocket_route) -> None:
    """Close a page's WebSocket before it connects.

    WebSockets do not pass through ``context.route()``, and a page rendered for its
    content has no use for them. Without ``connect_to_server()`` the socket never
    reaches the network.
    """
    logger.warning(f"Blocked Playwright WebSocket to {websocket_route.url}")
    await websocket_route.close()


@dataclass
class RobotsTxtCache:
    """Cache for robots.txt data.

    Attributes:
        protego: Parsed robots.txt object (Protego instance).
        crawl_delay: Delay between requests (in seconds).
        timestamp: Time when the cache entry was created.
    """

    protego: Any
    crawl_delay: float
    timestamp: float = field(default_factory=time.time)


class DefaultUrlCrawler:
    def __init__(
        self,
        *,
        concurrency: int = 5,
        crawl_delay: float = 0.5,
        max_crawl_delay: float | None = float(os.getenv("WEB_SCRAPER_MAX_DELAY", "10.0")),
        timeout: float = float(os.getenv("WEB_SCRAPER_TIMEOUT", "15.0")),
        max_retries: int = 2,
        retry_delay_factor: float = 0.5,
        headers: dict[str, str] | None = None,
        robots_cache_ttl: float = 3600.0,
        proxy_url: str | None = None,
        ca_bundle: str | None = None,
        max_browser_response_bytes: int | None = None,
        browser_route_concurrency: int | None = None,
    ):
        """Initialize the DefaultUrlCrawler.

        Args:
            concurrency: Number of concurrent requests allowed.
            crawl_delay: Minimum seconds between requests to the same domain.
            max_crawl_delay: Maximum crawl delay to respect from robots.txt (None = no limit).
            timeout: Per-request timeout in seconds.
            max_retries: Number of retries for failed requests.
            retry_delay_factor: Multiplier for exponential backoff on retries.
            headers: HTTP headers for requests (defaults to User-Agent: Cognee-Scraper/1.0).
            robots_cache_ttl: Time-to-live for robots.txt cache in seconds.
            proxy_url: Egress proxy for every fetch (defaults to WEB_SCRAPER_PROXY_URL).
                The proxy resolves and connects, so it must enforce the destination
                policy; URLs are still checked here first.
            ca_bundle: PEM file of certificate authorities to trust (defaults to
                WEB_SCRAPER_CA_BUNDLE), e.g. for a proxy that re-signs TLS. It
                replaces the default trusted CAs.
            max_browser_response_bytes: Largest decoded body a Playwright render
                takes for one request (defaults to WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES,
                else 25 MiB). A larger response fails that request; it is never
                truncated.
            browser_route_concurrency: Requests one Playwright page fetches at once
                (defaults to ``concurrency``). The limit is per page. A request keeps
                its slot until the browser has taken the body, so a page holds at
                most this many bodies of up to ``max_browser_response_bytes`` each,
                plus one more: the response to a redirected page navigation, kept
                until the page is navigated to its final URL.
        """
        if max_browser_response_bytes is None:
            configured = os.getenv("WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES")
            max_browser_response_bytes = (
                int(configured) if configured else DEFAULT_MAX_BROWSER_RESPONSE_BYTES
            )
        if browser_route_concurrency is None:
            browser_route_concurrency = concurrency
        if max_browser_response_bytes <= 0:
            raise ValueError("max_browser_response_bytes must be positive")
        if concurrency <= 0 or browser_route_concurrency <= 0:
            raise ValueError("Crawler and browser route concurrency must be positive")
        self.max_browser_response_bytes = max_browser_response_bytes
        self.browser_route_concurrency = browser_route_concurrency
        # Created on the first render; see _render_with_playwright.
        self._browser_executor: ThreadPoolExecutor | None = None
        self.concurrency = concurrency
        self._sem = asyncio.Semaphore(concurrency)
        self.crawl_delay = crawl_delay
        self.max_crawl_delay = max_crawl_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay_factor = retry_delay_factor
        self.headers = headers or {
            "User-Agent": "Cognee-Scraper/1.0 (hello@cognee.ai)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        self.robots_cache_ttl = robots_cache_ttl
        self.proxy_url = proxy_url or os.getenv("WEB_SCRAPER_PROXY_URL") or None
        self.ca_bundle = ca_bundle or os.getenv("WEB_SCRAPER_CA_BUNDLE") or None
        if self.proxy_url:
            logger.warning(
                "Web scraper fetches go through the configured proxy, which resolves "
                "and connects; it must block internal destinations itself."
            )
        self._last_request_time_per_domain: dict[str, float] = {}
        self._robots_cache: dict[str, RobotsTxtCache] = {}
        self._client: httpx.AsyncClient | None = None
        # fetch_urls runs its URLs concurrently; one of them creates the client.
        self._client_lock = asyncio.Lock()
        self._robots_lock = asyncio.Lock()

    async def _ensure_client(self):
        """Initialize the HTTP client if not already created."""
        async with self._client_lock:
            if self._client is not None:
                return
            # Every connection goes to an address PublicHTTPTransport checked when it
            # opened it, so a host that resolves differently after fetch_urls' check
            # (DNS rebinding) cannot reach an internal address. Environment proxies
            # are not used: a proxy would resolve the host itself, outside the check.
            # An explicit proxy_url is used instead when configured.
            # follow_redirects stays disabled so a public URL cannot redirect the
            # server to an internal address, bypassing the SSRF host validation.
            # Building the SSL context reads the CA store, which blocks.
            transport = await asyncio.to_thread(
                PublicHTTPTransport, proxy_url=self.proxy_url, ca_bundle=self.ca_bundle
            )
            self._client = httpx.AsyncClient(
                transport=transport,
                timeout=self.timeout,
                headers=self.headers,
                follow_redirects=False,
                trust_env=False,
            )

    async def close(self):
        """Close the HTTP client and the render threads."""
        if self._browser_executor is not None:
            self._browser_executor.shutdown(wait=False, cancel_futures=True)
            self._browser_executor = None
        if self._client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self):
        """Enter the context manager, initializing the HTTP client."""
        await self._ensure_client()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit the context manager, closing the HTTP client."""
        await self.close()

    @staticmethod
    @lru_cache(maxsize=1024)
    def _domain_from_url(url: str) -> str:
        """Extract the domain (netloc) from a URL.

        Args:
            url: The URL to parse.

        Returns:
            str: The domain (netloc) of the URL.
        """
        try:
            return urlparse(url).netloc
        except Exception:
            logger.debug(
                "Falling back after error in DefaultUrlCrawler._domain_from_url", exc_info=True
            )
            return url

    @staticmethod
    @lru_cache(maxsize=1024)
    def _get_domain_root(url: str) -> str:
        """Get the root URL (scheme and netloc) from a URL.

        Args:
            url: The URL to parse.

        Returns:
            str: The root URL (e.g., "https://example.com").
        """
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    async def _respect_rate_limit(self, url: str, crawl_delay: float | None = None):
        """Enforce rate limiting for requests to the same domain.

        Args:
            url: The URL to check.
            crawl_delay: Custom crawl delay in seconds (if any).
        """
        domain = self._domain_from_url(url)
        last = self._last_request_time_per_domain.get(domain)
        delay = crawl_delay if crawl_delay is not None else self.crawl_delay

        if last is None:
            self._last_request_time_per_domain[domain] = time.time()
            return

        elapsed = time.time() - last
        wait_for = delay - elapsed
        if wait_for > 0:
            logger.info(
                f"Rate limiting: waiting {wait_for:.2f}s before requesting {url} (crawl_delay={delay}s from robots.txt)"
            )
            await asyncio.sleep(wait_for)
            logger.info(f"Rate limit wait completed for {url}")
        self._last_request_time_per_domain[domain] = time.time()

    async def _get_robots_cache(self, domain_root: str) -> RobotsTxtCache | None:
        """Get cached robots.txt data if valid.

        Args:
            domain_root: The root URL (e.g., "https://example.com").

        Returns:
            Optional[RobotsTxtCache]: Cached robots.txt data or None if expired or not found.
        """
        if Protego is None:
            return None

        cached = self._robots_cache.get(domain_root)
        if cached and (time.time() - cached.timestamp) < self.robots_cache_ttl:
            return cached
        return None

    async def _fetch_and_cache_robots(self, domain_root: str) -> RobotsTxtCache:
        """Fetch and cache robots.txt data.

        Args:
            domain_root: The root URL (e.g., "https://example.com").

        Returns:
            RobotsTxtCache: Cached robots.txt data with crawl delay.

        Raises:
            Exception: If fetching robots.txt fails.
        """
        async with self._robots_lock:
            cached = await self._get_robots_cache(domain_root)
            if cached:
                return cached

            robots_url = f"{domain_root}/robots.txt"
            try:
                await self._ensure_client()
                await self._respect_rate_limit(robots_url, self.crawl_delay)
                resp = await self._client.get(robots_url, timeout=5.0)
                content = resp.text if resp.status_code == 200 else ""
            except Exception as e:
                logger.debug(f"Failed to fetch robots.txt from {domain_root}: {e}", exc_info=True)
                content = ""

            protego = Protego.parse(content) if content.strip() else None
            agent = next((v for k, v in self.headers.items() if k.lower() == "user-agent"), "*")

            crawl_delay = self.crawl_delay
            if protego:
                delay = protego.crawl_delay(agent) or protego.crawl_delay("*")
                if delay:
                    # Apply max_crawl_delay cap if configured
                    if self.max_crawl_delay is not None and delay > self.max_crawl_delay:
                        logger.warning(
                            f"robots.txt specifies crawl_delay={delay}s for {domain_root}, "
                            f"capping to max_crawl_delay={self.max_crawl_delay}s"
                        )
                        crawl_delay = self.max_crawl_delay
                    else:
                        crawl_delay = delay

            cache_entry = RobotsTxtCache(protego=protego, crawl_delay=crawl_delay)
            self._robots_cache[domain_root] = cache_entry
            return cache_entry

    async def _is_url_allowed(self, url: str) -> bool:
        """Check if a URL is allowed by robots.txt.

        Args:
            url: The URL to check.

        Returns:
            bool: True if the URL is allowed, False otherwise.
        """
        if Protego is None:
            return True

        try:
            domain_root = self._get_domain_root(url)
            cache = await self._get_robots_cache(domain_root)
            if cache is None:
                cache = await self._fetch_and_cache_robots(domain_root)

            if cache.protego is None:
                return True

            agent = next((v for k, v in self.headers.items() if k.lower() == "user-agent"), "*")
            return cache.protego.can_fetch(agent, url) or cache.protego.can_fetch("*", url)
        except Exception as e:
            logger.debug(f"Error checking robots.txt for {url}: {e}", exc_info=True)
            return True

    async def _get_crawl_delay(self, url: str) -> float:
        """Get the crawl delay for a URL from robots.txt.

        Args:
            url: The URL to check.

        Returns:
            float: Crawl delay in seconds.
        """
        if Protego is None:
            return self.crawl_delay

        try:
            domain_root = self._get_domain_root(url)
            cache = await self._get_robots_cache(domain_root)
            if cache is None:
                cache = await self._fetch_and_cache_robots(domain_root)
            return cache.crawl_delay
        except Exception:
            logger.debug(
                "Falling back after error in DefaultUrlCrawler._get_crawl_delay", exc_info=True
            )
            return self.crawl_delay

    async def _fetch_httpx(self, url: str) -> str:
        """Fetch a URL using HTTPX with retries.

        Args:
            url: The URL to fetch.

        Returns:
            str: The HTML content of the page.

        Raises:
            Exception: If all retry attempts fail.
        """
        await self._ensure_client()
        assert self._client is not None, "HTTP client not initialized"

        attempt = 0
        crawl_delay = await self._get_crawl_delay(url)
        logger.info(f"Fetching URL with httpx (crawl_delay={crawl_delay}s): {url}")

        while True:
            try:
                await self._respect_rate_limit(url, crawl_delay)
                resp = await self._client.get(url, headers=self.headers)
                resp.raise_for_status()
                logger.info(
                    f"Successfully fetched {url} (status={resp.status_code}, size={len(resp.text)} bytes)"
                )
                return resp.text
            except SSRFProtectionError:
                # A blocked target stays blocked; retrying would only repeat the request.
                raise
            except Exception as exc:
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(f"Fetch failed for {url} after {attempt} attempts: {exc}")
                    raise

                delay = self.retry_delay_factor * (2 ** (attempt - 1))
                logger.warning(
                    f"Retrying {url} after {delay:.2f}s (attempt {attempt}) due to {exc}"
                )
                await asyncio.sleep(delay)

    async def _render_with_playwright(
        self, url: str, js_wait: float = 1.0, timeout: float | None = None
    ) -> str:
        """Render ``url`` with Playwright on a render thread with its own event loop.

        A render runs for seconds and drives every request of the page through
        Python. On its own thread it does not hold up the caller's event loop or
        the default executor, which ``loop.getaddrinfo`` (DNS) also uses.
        Playwright still base64- and JSON-encodes each fulfilled body while holding
        the GIL, which pauses every thread for that call; ``max_browser_response_bytes``
        bounds how long.
        """
        if self._browser_executor is None:
            self._browser_executor = ThreadPoolExecutor(
                max_workers=self.concurrency, thread_name_prefix="cognee-browser"
            )
        cancelled = threading.Event()
        lock = threading.Lock()
        running = []

        async def render():
            with lock:
                if cancelled.is_set():
                    raise asyncio.CancelledError
                running.append((asyncio.get_running_loop(), asyncio.current_task()))
            try:
                # _render_browser uses no event-loop state of self (client, locks,
                # semaphores); it builds its own HTTP client on this loop.
                return await self._render_browser(url, js_wait, timeout)
            finally:
                with lock:
                    running.clear()

        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._browser_executor, lambda: asyncio.run(render())
            )
        except asyncio.CancelledError:
            # Cancel the render on its own loop as well as its awaiting caller.
            # The lock prevents scheduling on a loop that is already closing.
            cancelled.set()
            with lock:
                if running:
                    loop, task = running[0]
                    loop.call_soon_threadsafe(task.cancel)
            raise

    async def _render_browser(
        self, url: str, js_wait: float = 1.0, timeout: float | None = None
    ) -> str:
        """Fetch and render a URL using Playwright for JavaScript content.

        Args:
            url: The URL to fetch.
            js_wait: Seconds to wait for JavaScript to load.
            timeout: Timeout for the request (in seconds, defaults to instance timeout).

        Returns:
            str: The rendered HTML content.

        Raises:
            RuntimeError: If Playwright is not installed.
            Exception: If all retry attempts fail.
        """
        if async_playwright is None:
            raise RuntimeError(
                "Playwright is not installed. Install with `pip install playwright` and run `playwright install`."
            )

        timeout_val = timeout or self.timeout
        logger.info(
            f"Rendering URL with Playwright (js_wait={js_wait}s, timeout={timeout_val}s): {url}"
        )

        blocked_navigations: list[SSRFProtectionError] = []
        # The last page navigation that redirected: its final URL and response.
        redirected_navigation: tuple[str, dict] | None = None
        # The response for the navigation to that final URL: (navigation key, fulfillment).
        # It answers one navigation only, so a stale response is never served twice.
        follow_up: tuple[str, dict] | None = None
        page = None
        client = None
        route_slots = None

        async def guard_request(route) -> None:
            # SSRF guard for every browser request: it is fetched through a client
            # that checks the address of every connection, redirect hops included.
            nonlocal redirected_navigation, follow_up
            request = route.request
            if request.resource_type in BLOCKED_RESOURCE_TYPES:
                await route.abort("blockedbyclient")
                return
            is_page_navigation = _is_main_frame_navigation(request, page)
            if (
                is_page_navigation
                and follow_up is not None
                and _navigation_key(request.url) == follow_up[0]
            ):
                fulfillment = follow_up[1]
                follow_up = None
                await route.fulfill(**fulfillment)
                return
            # The slot is held until the browser has taken the body, so at most
            # browser_route_concurrency bodies of this page are in memory at once,
            # plus the redirected navigation's response kept below.
            async with route_slots:
                try:
                    response, body = await _fetch_for_browser(
                        client, request, self.max_browser_response_bytes
                    )
                except SSRFProtectionError as error:
                    logger.warning(f"Blocked Playwright request to {request.url}: {error}")
                    if is_page_navigation:
                        blocked_navigations.append(error)
                    await route.abort("blockedbyclient")
                    return
                except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
                    # ValueError: a URL that cannot be parsed, e.g. a malformed Location
                    # header, or a body over max_browser_response_bytes. An unanswered
                    # route would stall the page until it timed out.
                    logger.warning(f"Playwright request to {request.url} failed: {error}")
                    await route.abort()
                    return
                fulfillment = _fulfillment(response, body)
                if is_page_navigation and response.history:
                    # A response fulfilled onto the first URL would resolve the page's
                    # relative links and origin against it. Stop this navigation and
                    # navigate to the final URL, which is answered with this response.
                    # It replaces any older pending response, which is dropped.
                    redirected_navigation = (str(response.url), fulfillment)
                    follow_up = None
                    await route.abort("aborted")
                    return
                await route.fulfill(**fulfillment)

        attempt = 0
        while True:
            blocked_navigations.clear()
            redirected_navigation = None
            follow_up = None
            route_slots = asyncio.Semaphore(self.browser_route_concurrency)
            try:
                client = await _browser_http_client(timeout_val, self.proxy_url, self.ca_bundle)
                async with client, async_playwright() as p:
                    logger.info(f"Launching headless Chromium browser for {url}")
                    browser = await p.chromium.launch(
                        headless=True, proxy=BROWSER_PROXY, args=BROWSER_ARGS
                    )
                    try:
                        # Service workers can answer requests without passing through
                        # context.route(), so block them while the SSRF guard is active.
                        context = await browser.new_context(service_workers="block")
                        await context.route("**/*", guard_request)
                        await context.route_web_socket("**/*", _refuse_websocket)
                        await context.add_init_script(BLOCK_WORKERS_SCRIPT)
                        page = await context.new_page()
                        logger.info(f"Navigating to {url} and waiting for network idle")
                        # guard_request stops a page navigation that redirects; follow it
                        # here, including ones started by the page's own JavaScript, until
                        # none is left or the render's timeout has passed.
                        deadline = time.monotonic() + timeout_val
                        target = url
                        while True:
                            try:
                                await page.goto(
                                    target,
                                    wait_until="networkidle",
                                    timeout=int(timeout_val * 1000),
                                )
                            except PlaywrightError as exc:
                                if blocked_navigations:
                                    raise blocked_navigations[0] from exc
                                if redirected_navigation is None:
                                    raise
                            else:
                                if js_wait:
                                    logger.info(f"Waiting {js_wait}s for JavaScript to execute")
                                    await asyncio.sleep(js_wait)
                            # Drop a response the last navigation did not use.
                            follow_up = None
                            if redirected_navigation is None or time.monotonic() > deadline:
                                break
                            # Moved, not copied: the body stays referenced only by
                            # follow_up, which drops it once it is served.
                            target = redirected_navigation[0]
                            follow_up = (_navigation_key(target), redirected_navigation[1])
                            redirected_navigation = None
                        content = await page.content()
                        logger.info(
                            f"Successfully rendered {url} with Playwright (size={len(content)} bytes)"
                        )
                        return content
                    finally:
                        await browser.close()
            except SSRFProtectionError:
                # A blocked target stays blocked; retrying would only repeat the request.
                raise
            except Exception as exc:
                attempt += 1
                if attempt > self.max_retries:
                    logger.error(f"Playwright fetch failed for {url}: {exc}")
                    raise
                backoff = self.retry_delay_factor * (2 ** (attempt - 1))
                logger.warning(
                    f"Retrying playwright fetch {url} after {backoff:.2f}s (attempt {attempt})"
                )
                await asyncio.sleep(backoff)

    async def fetch_urls(
        self,
        urls: str | list[str],
        *,
        use_playwright: bool = False,
        playwright_js_wait: float = 0.8,
    ) -> UrlsToHtmls:
        """Fetch and extract content from URLs using BeautifulSoup or Playwright.

        Args:
            urls: A single URL, list of URLs, or dict mapping URLs to extraction rules.
            extraction_rules: Default extraction rules for string or list URLs.
            use_playwright: If True, use Playwright for JavaScript rendering.
            playwright_js_wait: Seconds to wait for JavaScript to load.
            join_all_matches: If True, extract all matching elements for each rule.

        Returns:
            Dict[str, str]: A dictionary mapping URLs to their extracted content.

        Raises:
            ValueError: If extraction_rules are missing when required or if urls is invalid.
            Exception: If fetching or extraction fails.
        """
        require_http_requests_allowed()
        if isinstance(urls, str):
            urls = [urls]
        elif not isinstance(urls, list):
            raise ValueError(f"Invalid urls type: {type(urls)}")

        async def _task(url: str, position: int):
            async with self._sem:
                try:
                    logger.info(f"Processing URL {position} of {len(urls)}")

                    # SSRF guard: validate the target before any outbound request
                    # (including the robots.txt fetch) so internal/reserved hosts
                    # are never contacted.
                    await asyncio.wait_for(validate_outbound_url(url), self.timeout)

                    # Check robots.txt
                    allowed = await self._is_url_allowed(url)
                    if not allowed:
                        logger.warning(f"URL disallowed by robots.txt: {url}")
                        return url, ""

                    logger.info(f"Robots.txt check passed for {url}")

                    # Fetch HTML
                    if use_playwright:
                        logger.info(
                            f"Rendering {url} with Playwright (JS wait: {playwright_js_wait}s)"
                        )
                        html = await self._render_with_playwright(
                            url, js_wait=playwright_js_wait, timeout=self.timeout
                        )
                    else:
                        logger.info(f"Fetching {url} with httpx")
                        html = await self._fetch_httpx(url)

                    logger.info(f"Successfully fetched HTML from {url} ({len(html)} bytes)")

                    return url, html

                except Exception:
                    logger.exception(f"Error processing {url}")
                    return url, ""

        logger.info(f"Creating {len(urls)} async tasks for concurrent fetching")
        tasks = [asyncio.create_task(_task(u, position)) for position, u in enumerate(urls, 1)]
        results = {}
        total = len(tasks)

        for completed, coro in enumerate(asyncio.as_completed(tasks), 1):
            url, html = await coro
            results[url] = html
            logger.info(f"Progress: {completed}/{total} URLs processed")

        logger.info(f"Completed fetching all {len(results)} URL(s)")
        return results
