"""Unit tests for the SSRF guard on DefaultUrlCrawler's Playwright path.

The Playwright objects are faked, so no browser is needed. Like Chromium, the fake
page passes each request it starts (navigation or subresource) through the
context's route handler, and follows a redirect it is handed on its own, without
the handler. The guard fetches through an HTTPX client; here its transport is a
mock that refuses internal hosts the way PublicHTTPTransport does when it connects
(test_public_http_transport covers that transport). A response's ``navigates_to``
stands in for a page whose JavaScript navigates. Like Chromium, the fake page
leaves the fragment out of a request's URL and percent-encodes ``'``, and starts
a page's subresource requests at the same time. Subresources are requested as
``fetch`` requests, and ``images`` as image requests.
"""

import asyncio
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import urldefrag, urlparse

import httpx
import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper.default_url_crawler import DefaultUrlCrawler
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError

PUBLIC = "https://public.example"
INTERNAL = "http://127.0.0.1:8080"


@dataclass
class Page:
    status: int = 200
    location: str | None = None
    body: str = ""
    subresources: list[str] = field(default_factory=list)
    navigates_to: str | None = None
    images: list[str] = field(default_factory=list)


SITE = {
    f"{PUBLIC}/start": Page(status=302, location=f"{INTERNAL}/internal"),
    f"{PUBLIC}/hop": Page(status=302, location=f"{PUBLIC}/page"),
    f"{PUBLIC}/chain": Page(status=302, location=f"{PUBLIC}/chain2"),
    f"{PUBLIC}/chain2": Page(status=307, location=f"{INTERNAL}/internal"),
    f"{PUBLIC}/loop": Page(status=302, location=f"{PUBLIC}/loop"),
    f"{PUBLIC}/form": Page(status=303, location=f"{PUBLIC}/page"),
    f"{PUBLIC}/fragment-hop": Page(status=302, location=f"{PUBLIC}/page#section"),
    f"{PUBLIC}/quote-hop": Page(status=302, location=f"{PUBLIC}/quoted?q='x'"),
    f"{PUBLIC}/quoted?q='x'": Page(body="<p>quoted page</p>"),
    f"{PUBLIC}/quoted?q=%27x%27": Page(body="<p>quoted page</p>"),
    f"{PUBLIC}/bad-location": Page(status=302, location="http://[::1/x"),
    f"{PUBLIC}/page": Page(body="<p>public page</p>"),
    f"{PUBLIC}/with-internal-image": Page(
        body="<p>public page</p>", subresources=[f"{INTERNAL}/img.png"]
    ),
    f"{PUBLIC}/with-redirected-image": Page(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/img-hop"]
    ),
    f"{PUBLIC}/with-bad-redirect-image": Page(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/bad-location"]
    ),
    f"{PUBLIC}/img-hop": Page(status=302, location=f"{PUBLIC}/img.png"),
    f"{PUBLIC}/img.png": Page(body="png"),
    f"{PUBLIC}/with-photo": Page(body="<p>public page</p>", images=[f"{PUBLIC}/img.png"]),
    f"{PUBLIC}/with-large-script": Page(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/large.js"]
    ),
    f"{PUBLIC}/large.js": Page(body="x" * 100),
    f"{PUBLIC}/many-parts": Page(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/part-{i}.js" for i in range(6)]
    ),
    **{f"{PUBLIC}/part-{i}.js": Page(body="part") for i in range(6)},
    f"{PUBLIC}/js-redirect": Page(body="<p>start</p>", navigates_to=f"{PUBLIC}/hop"),
    f"{INTERNAL}/internal": Page(body="<p>internal page</p>"),
    f"{INTERNAL}/img.png": Page(body="png"),
}


class FakePlaywrightError(Exception):
    """Stands in for playwright.async_api.Error."""


class FakeRequest:
    def __init__(
        self,
        url: str,
        navigation: bool,
        method="GET",
        frame=None,
        post_data=None,
        resource_type=None,
    ):
        self.url = url
        self.method = method
        self.frame = frame
        self.post_data_buffer = post_data
        self.resource_type = resource_type or ("document" if navigation else "fetch")
        self._navigation = navigation

    def is_navigation_request(self) -> bool:
        return self._navigation

    async def all_headers(self) -> dict[str, str]:
        return {
            "host": urlparse(self.url).netloc,
            "accept-encoding": "gzip, deflate, br, zstd",
            "user-agent": "Chromium",
        }


class FakeRoute:
    def __init__(self, request: FakeRequest):
        self.request = request
        self.outcome: str | None = None
        self.fulfilled: dict | None = None

    async def abort(self, error_code=None) -> None:
        self.outcome = f"abort:{error_code}"

    async def fulfill(self, status, headers, body) -> None:
        self.outcome = "fulfill"
        self.fulfilled = {"status": status, "headers": headers, "body": body}


class FakePage:
    def __init__(self, context: "FakeContext"):
        self._context = context
        self._html = ""
        self.main_frame = object()

    async def _request(self, url: str, navigation: bool, resource_type=None) -> FakeRoute:
        chromium_url = urldefrag(url).url.replace("'", "%27")
        route = FakeRoute(
            FakeRequest(
                chromium_url, navigation, frame=self.main_frame, resource_type=resource_type
            )
        )
        self._context.routes.append(route)
        await self._context.handler(route)
        return route

    async def _navigate(self, url: str) -> None:
        route = await self._request(url, navigation=True)
        if route.outcome != "fulfill":
            raise FakePlaywrightError(f"net::ERR_FAILED ({route.outcome}) at {url}")
        served = SITE[route.fulfilled["headers"]["x-served-url"]]
        # Chromium follows a redirect it is handed without asking the route handler.
        for _ in range(crawler_module.MAX_REDIRECTS + 1):
            if served.location is None:
                break
            self._context.unrouted.append(served.location)
            served = SITE[served.location]
        else:
            raise FakePlaywrightError(f"net::ERR_TOO_MANY_REDIRECTS at {url}")
        self._html = served.body
        await asyncio.gather(
            *(self._request(subresource, navigation=False) for subresource in served.subresources),
            *(
                self._request(image, navigation=False, resource_type="image")
                for image in served.images
            ),
        )
        if served.navigates_to:
            # A navigation the page starts itself does not fail goto(); if it is
            # stopped, the page stays where it is.
            try:
                await self._navigate(served.navigates_to)
            except FakePlaywrightError:
                pass

    async def goto(self, url: str, wait_until=None, timeout=None) -> None:
        await self._navigate(url)

    async def content(self) -> str:
        return self._html


class FakeWebSocketRoute:
    def __init__(self, url: str):
        self.url = url
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeContext:
    def __init__(self, options: dict):
        self.options = options
        self.handler = None
        self.websocket_handler = None
        self.routes: list[FakeRoute] = []
        self.unrouted: list[str] = []
        self.init_scripts: list[str] = []

    async def route(self, pattern: str, handler) -> None:
        assert pattern == "**/*"
        self.handler = handler

    async def route_web_socket(self, pattern: str, handler) -> None:
        assert pattern == "**/*"
        self.websocket_handler = handler

    async def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    async def new_page(self) -> FakePage:
        return FakePage(self)


class FakeBrowser:
    def __init__(self, playwright: "FakePlaywright"):
        self._playwright = playwright

    async def new_context(self, **options) -> FakeContext:
        context = FakeContext(options)
        self._playwright.contexts.append(context)
        return context

    async def close(self) -> None:
        pass


class FakePlaywright:
    def __init__(self):
        self.chromium = self
        self.launches: list[dict] = []
        self.contexts: list[FakeContext] = []
        # (method, url, headers) of every request the HTTP client sent out.
        self.sent: list[tuple[str, str, httpx.Headers]] = []

    async def launch(self, **options) -> FakeBrowser:
        self.launches.append(options)
        return FakeBrowser(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info) -> bool:
        return False

    @property
    def routes(self) -> list[FakeRoute]:
        return [route for context in self.contexts for route in context.routes]

    @property
    def sent_urls(self) -> list[str]:
        return [url for _, url, _ in self.sent]

    def serve(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url.copy_with(fragment=None))
        if request.url.host == "127.0.0.1":
            # PublicHTTPTransport refuses the connection before anything is sent.
            raise SSRFProtectionError(f"URL host for {url} is blocked.")
        self.sent.append((request.method, url, request.headers))
        page = SITE[url]
        headers = {"x-served-url": url}
        if page.location:
            headers["location"] = page.location
        return httpx.Response(page.status, headers=headers, content=page.body.encode())


@pytest.fixture
def fake_playwright(monkeypatch) -> FakePlaywright:
    fake = FakePlaywright()

    async def browser_http_client(timeout: float, proxy_url=None, ca_bundle=None):
        return httpx.AsyncClient(
            transport=httpx.MockTransport(fake.serve),
            follow_redirects=True,
            max_redirects=crawler_module.MAX_REDIRECTS,
        )

    monkeypatch.setattr(crawler_module, "async_playwright", lambda: fake)
    monkeypatch.setattr(crawler_module, "PlaywrightError", FakePlaywrightError, raising=False)
    monkeypatch.setattr(crawler_module, "_browser_http_client", browser_http_client)
    return fake


def _crawler() -> DefaultUrlCrawler:
    return DefaultUrlCrawler(max_retries=2, retry_delay_factor=0)


@pytest.mark.asyncio
async def test_redirect_to_blocked_host_raises_and_is_not_retried(fake_playwright):
    with pytest.raises(SSRFProtectionError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/start", js_wait=0)

    assert len(fake_playwright.launches) == 1
    (route,) = fake_playwright.routes
    assert route.outcome == "abort:blockedbyclient"
    assert fake_playwright.sent_urls == [f"{PUBLIC}/start"]


@pytest.mark.asyncio
async def test_redirect_chain_to_blocked_host_is_stopped_at_the_last_hop(fake_playwright):
    with pytest.raises(SSRFProtectionError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/chain", js_wait=0)

    (route,) = fake_playwright.routes
    assert route.outcome == "abort:blockedbyclient"
    assert fake_playwright.sent_urls == [f"{PUBLIC}/chain", f"{PUBLIC}/chain2"]


@pytest.mark.asyncio
async def test_redirected_navigation_moves_the_page_to_the_final_url(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/hop", js_wait=0)

    assert html == "<p>public page</p>"
    first, second = fake_playwright.routes
    # The page is navigated to the final URL, so its links resolve against it, and
    # that navigation gets the response already fetched for it.
    assert first.outcome == "abort:aborted"
    assert second.request.url == f"{PUBLIC}/page"
    assert second.outcome == "fulfill"
    assert fake_playwright.sent_urls == [f"{PUBLIC}/hop", f"{PUBLIC}/page"]
    assert fake_playwright.contexts[0].unrouted == []


@pytest.mark.asyncio
async def test_redirect_started_by_page_javascript_is_followed(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/js-redirect", js_wait=0)

    assert html == "<p>public page</p>"
    assert [route.request.url for route in fake_playwright.routes] == [
        f"{PUBLIC}/js-redirect",
        f"{PUBLIC}/hop",
        f"{PUBLIC}/page",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start", "final_fetch", "body"),
    [
        ("fragment-hop", "page", "<p>public page</p>"),
        ("quote-hop", "quoted?q='x'", "<p>quoted page</p>"),
    ],
)
async def test_final_url_spelled_differently_by_chromium_is_served_once(
    fake_playwright, start, final_fetch, body
):
    # Chromium drops the fragment and encodes ' in the follow-up navigation's URL;
    # it must still get the response already fetched, not a second fetch.
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/{start}", js_wait=0)

    assert html == body
    first, second = fake_playwright.routes
    assert first.outcome == "abort:aborted"
    assert second.outcome == "fulfill"
    assert fake_playwright.sent_urls == [f"{PUBLIC}/{start}", f"{PUBLIC}/{final_fetch}"]


@pytest.mark.asyncio
async def test_redirected_subresource_is_fulfilled_with_the_final_response(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/with-redirected-image", js_wait=0)

    route = fake_playwright.routes[1]
    assert route.outcome == "fulfill"
    assert route.fulfilled["status"] == 200
    assert route.fulfilled["body"] == b"png"
    assert fake_playwright.contexts[0].unrouted == []


@pytest.mark.asyncio
async def test_endless_redirects_are_aborted(fake_playwright):
    with pytest.raises(FakePlaywrightError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/loop", js_wait=0)

    assert fake_playwright.routes[0].outcome == "abort:None"
    # Each of the 3 attempts sends the request and MAX_REDIRECTS redirects of it.
    assert len(fake_playwright.sent) == (crawler_module.MAX_REDIRECTS + 1) * 3


@pytest.mark.asyncio
async def test_see_other_redirect_after_post_is_fetched_with_get(fake_playwright):
    client = await crawler_module._browser_http_client(timeout=5)
    request = FakeRequest(f"{PUBLIC}/form", True, method="POST", post_data=b"a=1")

    response, body = await crawler_module._fetch_for_browser(client, request)

    assert body == b"<p>public page</p>"
    assert str(response.url) == f"{PUBLIC}/page"
    assert [(method, url) for method, url, _ in fake_playwright.sent] == [
        ("POST", f"{PUBLIC}/form"),
        ("GET", f"{PUBLIC}/page"),
    ]


class CountingStream(httpx.AsyncByteStream):
    """A response body that records how much of it was read."""

    def __init__(self, chunk: bytes, count: int):
        self.chunk = chunk
        self.count = count
        self.read = 0

    async def __aiter__(self):
        for _ in range(self.count):
            self.read += len(self.chunk)
            yield self.chunk


@pytest.mark.asyncio
async def test_redirect_body_is_not_read():
    # HTTPX reads every redirect's whole body when it follows redirects itself, so
    # a large (or gzip-bomb) 302 body would get past max_bytes.
    redirect_body = CountingStream(b"x" * 1024, 1024)

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/big-redirect":
            return httpx.Response(302, headers={"location": f"{PUBLIC}/page"}, stream=redirect_body)
        return httpx.Response(200, content=b"<p>public page</p>")

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(serve),
        follow_redirects=True,
        max_redirects=crawler_module.MAX_REDIRECTS,
    )
    request = FakeRequest(f"{PUBLIC}/big-redirect", True)

    response, body = await crawler_module._fetch_for_browser(client, request, max_bytes=1024)

    assert body == b"<p>public page</p>"
    assert str(response.url) == f"{PUBLIC}/page"
    assert [hop.status_code for hop in response.history] == [302]
    assert redirect_body.read == 0


@pytest.mark.asyncio
async def test_browser_headers_are_forwarded_except_the_ones_httpx_sets(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/page", js_wait=0)

    (_, _, headers) = fake_playwright.sent[0]
    assert headers["user-agent"] == "Chromium"
    # Chromium accepts encodings HTTPX may not be able to decode (br and zstd need
    # optional packages), so HTTPX advertises the ones it can.
    assert headers["accept-encoding"] == httpx.AsyncClient().headers["accept-encoding"]


def test_decoded_response_drops_its_encoding_and_keeps_repeated_headers():
    response = httpx.Response(
        200,
        headers=[
            ("content-encoding", "identity"),
            ("set-cookie", "a=1"),
            ("set-cookie", "b=2"),
            ("vary", "Accept-Encoding"),
            ("vary", "Origin"),
            ("content-type", "text/html"),
        ],
        content=b"<p>x</p>",
    )

    fulfillment = crawler_module._fulfillment(response, response.content)

    assert fulfillment["status"] == 200
    assert fulfillment["body"] == b"<p>x</p>"
    # Chromium stalls a request whose header value has a newline, except Set-Cookie,
    # which Playwright splits into separate cookies.
    assert fulfillment["headers"] == {
        "set-cookie": "a=1\nb=2",
        "vary": "Accept-Encoding, Origin",
        "content-type": "text/html",
    }


@pytest.mark.asyncio
async def test_blocked_subresource_is_aborted_and_page_still_renders(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-internal-image", js_wait=0)

    assert html == "<p>public page</p>"
    outcomes = {route.request.url: route.outcome for route in fake_playwright.routes}
    assert outcomes == {
        f"{PUBLIC}/with-internal-image": "fulfill",
        f"{INTERNAL}/img.png": "abort:blockedbyclient",
    }


@pytest.mark.asyncio
async def test_redirect_to_a_malformed_location_is_aborted(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-bad-redirect-image", js_wait=0)

    assert html == "<p>public page</p>"
    assert fake_playwright.routes[1].outcome == "abort:None"
    assert len(fake_playwright.launches) == 1


@pytest.mark.asyncio
async def test_browser_has_no_network_of_its_own(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/page", js_wait=0)

    (launch,) = fake_playwright.launches
    assert launch["proxy"] == crawler_module.BROWSER_PROXY
    assert launch["args"] == crawler_module.BROWSER_ARGS
    context = fake_playwright.contexts[0]
    assert context.options.get("service_workers") == "block"
    assert context.init_scripts == [crawler_module.BLOCK_WORKERS_SCRIPT]


@pytest.mark.asyncio
async def test_websockets_are_closed_before_they_connect(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/page", js_wait=0)

    handler = fake_playwright.contexts[0].websocket_handler
    websocket = FakeWebSocketRoute(f"ws://{urlparse(INTERNAL).netloc}/socket")
    await handler(websocket)

    assert websocket.closed


@pytest.mark.asyncio
async def test_images_are_aborted_without_a_fetch(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-photo", js_wait=0)

    assert html == "<p>public page</p>"
    image = fake_playwright.routes[1]
    assert image.request.resource_type == "image"
    assert image.outcome == "abort:blockedbyclient"
    assert fake_playwright.sent_urls == [f"{PUBLIC}/with-photo"]


@pytest.mark.asyncio
async def test_response_over_the_cap_is_aborted_not_truncated(fake_playwright):
    crawler = DefaultUrlCrawler(max_retries=0, max_browser_response_bytes=50)

    html = await crawler._render_with_playwright(f"{PUBLIC}/with-large-script", js_wait=0)

    assert html == "<p>public page</p>"
    script = fake_playwright.routes[1]
    assert script.outcome == "abort:None"
    assert script.fulfilled is None


@pytest.mark.asyncio
async def test_route_slot_is_held_until_the_body_is_handed_to_the_browser(
    fake_playwright, monkeypatch
):
    # A body counts from the moment it is fetched until fulfill() returns, so the
    # slot limit also bounds how many bodies of a page are held in memory.
    held = peak = 0
    serve = fake_playwright.serve

    def counting_serve(request):
        nonlocal held, peak
        response = serve(request)
        if "/part-" in request.url.path:
            held += 1
            peak = max(peak, held)
        return response

    async def slow_fulfill(self, status, headers, body):
        nonlocal held
        await asyncio.sleep(0.01)
        if "/part-" in self.request.url:
            held -= 1
        self.outcome = "fulfill"
        self.fulfilled = {"status": status, "headers": headers, "body": body}

    monkeypatch.setattr(fake_playwright, "serve", counting_serve)
    monkeypatch.setattr(FakeRoute, "fulfill", slow_fulfill)
    crawler = DefaultUrlCrawler(max_retries=0, browser_route_concurrency=2)

    await crawler._render_with_playwright(f"{PUBLIC}/many-parts", js_wait=0)

    assert [route.outcome for route in fake_playwright.routes] == ["fulfill"] * 7
    assert peak == 2


def test_browser_limits_default_and_overrides(monkeypatch):
    monkeypatch.delenv("WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES", raising=False)
    crawler = DefaultUrlCrawler(concurrency=3)
    assert crawler.max_browser_response_bytes == 26214400
    assert crawler.browser_route_concurrency == 3
    assert DefaultUrlCrawler(browser_route_concurrency=16).browser_route_concurrency == 16

    monkeypatch.setenv("WEB_SCRAPER_MAX_BROWSER_RESPONSE_BYTES", "1024")
    assert DefaultUrlCrawler().max_browser_response_bytes == 1024
    assert DefaultUrlCrawler(max_browser_response_bytes=2048).max_browser_response_bytes == 2048
    with pytest.raises(ValueError):
        DefaultUrlCrawler(max_browser_response_bytes=0)
    with pytest.raises(ValueError):
        DefaultUrlCrawler(browser_route_concurrency=0)


@pytest.mark.asyncio
async def test_render_runs_on_its_own_thread(monkeypatch):
    caller = threading.get_ident()

    async def render(self, *args):
        assert threading.get_ident() != caller
        return "rendered"

    monkeypatch.setattr(DefaultUrlCrawler, "_render_browser", render)
    crawler = DefaultUrlCrawler()
    try:
        assert await crawler._render_with_playwright(f"{PUBLIC}/page") == "rendered"
    finally:
        await crawler.close()


@pytest.mark.asyncio
async def test_renders_leave_the_default_executor_free_for_dns_and_can_be_cancelled(
    monkeypatch,
):
    loop = asyncio.get_running_loop()
    previous = loop._default_executor
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    entered = [asyncio.Event(), asyncio.Event()]
    stopped = [asyncio.Event(), asyncio.Event()]

    async def render(self, url, *args):
        index = int(url)
        loop.call_soon_threadsafe(entered[index].set)
        try:
            await asyncio.Event().wait()
        finally:
            loop.call_soon_threadsafe(stopped[index].set)

    monkeypatch.setattr(DefaultUrlCrawler, "_render_browser", render)
    crawler = DefaultUrlCrawler(concurrency=2)
    tasks = [asyncio.create_task(crawler._render_with_playwright(str(i))) for i in range(2)]
    try:
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in entered)), 2)
        # Both renders are running and the default executor has one thread: DNS
        # still resolves.
        assert await asyncio.wait_for(
            loop.getaddrinfo("localhost", 443, type=socket.SOCK_STREAM), 2
        )
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Cancelling the caller also stops the render on its own loop.
        await asyncio.wait_for(asyncio.gather(*(e.wait() for e in stopped)), 2)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await crawler.close()
        loop._default_executor = previous
        pool.shutdown(wait=False)
