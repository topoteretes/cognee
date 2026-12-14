"""Unit tests for the SSRF guard on DefaultUrlCrawler's Playwright path.

The Playwright objects are faked, so no browser is needed. Like Chromium, the fake
page passes each request it starts (navigation or subresource) through the
context's route handler, but follows a redirect it receives on its own: the
request after a redirect does not reach the handler. A guard that hands a
redirect back to the browser is therefore bypassed here as it is in Chromium.
A response's ``navigates_to`` stands in for a page whose JavaScript navigates.
"""

from dataclasses import dataclass, field, replace
from urllib.parse import urlparse

import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper.default_url_crawler import DefaultUrlCrawler
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError

PUBLIC = "https://public.example"
INTERNAL = "http://127.0.0.1:8080"


@dataclass
class FakeResponse:
    status: int = 200
    location: str | None = None
    body: str = ""
    subresources: list[str] = field(default_factory=list)
    navigates_to: str | None = None
    url: str = ""

    @property
    def headers(self) -> dict[str, str]:
        return {"location": self.location} if self.location else {}


SITE = {
    f"{PUBLIC}/start": FakeResponse(status=302, location=f"{INTERNAL}/internal"),
    f"{PUBLIC}/hop": FakeResponse(status=302, location=f"{PUBLIC}/page"),
    f"{PUBLIC}/chain": FakeResponse(status=302, location=f"{PUBLIC}/chain2"),
    f"{PUBLIC}/chain2": FakeResponse(status=307, location=f"{INTERNAL}/internal"),
    f"{PUBLIC}/loop": FakeResponse(status=302, location=f"{PUBLIC}/loop"),
    f"{PUBLIC}/form": FakeResponse(status=303, location=f"{PUBLIC}/page"),
    f"{PUBLIC}/page": FakeResponse(body="<p>public page</p>"),
    f"{PUBLIC}/with-internal-image": FakeResponse(
        body="<p>public page</p>", subresources=[f"{INTERNAL}/img.png"]
    ),
    f"{PUBLIC}/with-redirected-image": FakeResponse(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/img-hop"]
    ),
    f"{PUBLIC}/img-hop": FakeResponse(status=302, location=f"{PUBLIC}/img.png"),
    f"{PUBLIC}/img.png": FakeResponse(body="png"),
    f"{PUBLIC}/with-broken-image": FakeResponse(
        body="<p>public page</p>", subresources=["https://broken.example/img.png"]
    ),
    f"{PUBLIC}/bad-location": FakeResponse(status=302, location="http://[bad/"),
    f"{PUBLIC}/with-bad-redirect-image": FakeResponse(
        body="<p>public page</p>", subresources=[f"{PUBLIC}/bad-location"]
    ),
    f"{PUBLIC}/js-redirect": FakeResponse(body="<p>start</p>", navigates_to=f"{PUBLIC}/hop"),
    f"{INTERNAL}/internal": FakeResponse(body="<p>internal page</p>"),
    f"{INTERNAL}/img.png": FakeResponse(body="png"),
}


class FakePlaywrightError(Exception):
    """Stands in for playwright.async_api.Error."""


class FakeRequest:
    def __init__(self, url: str, navigation: bool, method: str = "GET", frame=None):
        self.url = url
        self.method = method
        self.frame = frame
        self._navigation = navigation

    def is_navigation_request(self) -> bool:
        return self._navigation


class FakeRoute:
    def __init__(self, request: FakeRequest, network: list[str]):
        self.request = request
        self.response: FakeResponse | None = None
        self.outcome: str | None = None
        self.fetches: list[tuple[str, str]] = []
        self._network = network

    async def fetch(self, url=None, method=None, post_data=None, max_redirects=None):
        assert max_redirects == 0, "redirects must be validated, not followed by fetch"
        url = url or self.request.url
        self.fetches.append((method or self.request.method, url))
        self._network.append(url)
        return replace(SITE[url], url=url)

    async def abort(self, error_code=None) -> None:
        self.outcome = f"abort:{error_code}"

    async def fulfill(self, response=None) -> None:
        self.outcome = "fulfill"
        self.response = response


class FakePage:
    def __init__(self, context: "FakeContext"):
        self._context = context
        self._html = ""
        self.main_frame = object()

    async def _request(self, url: str, navigation: bool) -> FakeRoute:
        request = FakeRequest(url, navigation, frame=self.main_frame)
        route = FakeRoute(request, self._context.network)
        self._context.routes.append(route)
        await self._context.handler(route)
        return route

    async def _navigate(self, url: str) -> None:
        route = await self._request(url, navigation=True)
        if route.outcome != "fulfill":
            raise FakePlaywrightError(f"net::ERR_FAILED ({route.outcome}) at {url}")
        response = route.response
        # Chromium follows a redirect it is handed without asking the route handler,
        # up to its own redirect limit.
        for _ in range(crawler_module.MAX_REDIRECTS + 1):
            if response.location is None:
                break
            self._context.network.append(response.location)
            response = SITE[response.location]
        else:
            raise FakePlaywrightError(f"net::ERR_TOO_MANY_REDIRECTS at {url}")
        self._html = response.body
        for subresource in response.subresources:
            await self._request(subresource, navigation=False)
        if response.navigates_to:
            # A navigation the page starts itself does not fail goto(); if it is
            # stopped, the page stays where it is.
            try:
                await self._navigate(response.navigates_to)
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
        self.network: list[str] = []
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
        self.launches = 0
        self.contexts: list[FakeContext] = []
        self.validated: list[str] = []

    async def launch(self, headless=True) -> FakeBrowser:
        self.launches += 1
        return FakeBrowser(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info) -> bool:
        return False

    @property
    def routes(self) -> list[FakeRoute]:
        return [route for context in self.contexts for route in context.routes]

    @property
    def network(self) -> list[str]:
        return [url for context in self.contexts for url in context.network]


@pytest.fixture
def fake_playwright(monkeypatch) -> FakePlaywright:
    fake = FakePlaywright()

    async def fake_validate(url: str) -> None:
        fake.validated.append(url)
        if urlparse(url).hostname == "127.0.0.1":
            raise SSRFProtectionError(f"URL host for {url} is blocked.")
        if urlparse(url).hostname == "broken.example":
            raise ValueError(f"cannot check {url}")

    monkeypatch.setattr(crawler_module, "async_playwright", lambda: fake)
    monkeypatch.setattr(crawler_module, "PlaywrightError", FakePlaywrightError, raising=False)
    monkeypatch.setattr(crawler_module, "validate_outbound_url", fake_validate)
    return fake


def _crawler() -> DefaultUrlCrawler:
    return DefaultUrlCrawler(max_retries=2, retry_delay_factor=0)


def _internal_requests(fake: FakePlaywright) -> list[str]:
    return [url for url in fake.network if url.startswith(INTERNAL)]


@pytest.mark.asyncio
async def test_redirect_to_blocked_host_raises_and_is_not_retried(fake_playwright):
    with pytest.raises(SSRFProtectionError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/start", js_wait=0)

    assert fake_playwright.launches == 1
    assert [route.request.url for route in fake_playwright.routes] == [f"{PUBLIC}/start"]
    assert fake_playwright.routes[0].outcome == "abort:blockedbyclient"
    assert f"{INTERNAL}/internal" in fake_playwright.validated
    assert _internal_requests(fake_playwright) == []


@pytest.mark.asyncio
async def test_redirect_chain_to_blocked_host_is_stopped_at_the_last_hop(fake_playwright):
    with pytest.raises(SSRFProtectionError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/chain", js_wait=0)

    (route,) = fake_playwright.routes
    assert [url for _, url in route.fetches] == [f"{PUBLIC}/chain", f"{PUBLIC}/chain2"]
    assert route.outcome == "abort:blockedbyclient"
    assert f"{INTERNAL}/internal" in fake_playwright.validated
    assert _internal_requests(fake_playwright) == []


@pytest.mark.asyncio
async def test_redirected_navigation_moves_the_page_to_the_validated_final_url(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/hop", js_wait=0)

    assert html == "<p>public page</p>"
    first, second = fake_playwright.routes
    fetched = [url for _, url in first.fetches]
    assert fetched == [f"{PUBLIC}/hop", f"{PUBLIC}/page"]
    assert all(url in fake_playwright.validated for url in fetched)
    # The page is navigated to the final URL, so its links resolve against it, and
    # that navigation gets the response already fetched for it.
    assert first.outcome == "abort:aborted"
    assert second.request.url == f"{PUBLIC}/page"
    assert second.outcome == "fulfill"
    assert second.fetches == []
    assert second.response.location is None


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
async def test_redirected_subresource_is_fulfilled_with_the_final_response(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/with-redirected-image", js_wait=0)

    route = fake_playwright.routes[1]
    assert [url for _, url in route.fetches] == [f"{PUBLIC}/img-hop", f"{PUBLIC}/img.png"]
    assert route.outcome == "fulfill"
    assert route.response.url == f"{PUBLIC}/img.png"


@pytest.mark.asyncio
async def test_endless_redirects_are_aborted(fake_playwright):
    with pytest.raises(FakePlaywrightError):
        await _crawler()._render_with_playwright(f"{PUBLIC}/loop", js_wait=0)

    route = fake_playwright.routes[0]
    assert len(route.fetches) == crawler_module.MAX_REDIRECTS + 1
    assert route.outcome == "abort:None"


@pytest.mark.asyncio
async def test_see_other_redirect_after_post_is_fetched_with_get(fake_playwright):
    route = FakeRoute(FakeRequest(f"{PUBLIC}/form", True, method="POST"), [])

    response = await crawler_module._fetch_following_redirects(route)

    assert response.body == "<p>public page</p>"
    assert route.fetches == [("POST", f"{PUBLIC}/form"), ("GET", f"{PUBLIC}/page")]


@pytest.mark.asyncio
async def test_blocked_subresource_is_aborted_and_page_still_renders(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-internal-image", js_wait=0)

    assert html == "<p>public page</p>"
    outcomes = {route.request.url: route.outcome for route in fake_playwright.routes}
    assert outcomes == {
        f"{PUBLIC}/with-internal-image": "fulfill",
        f"{INTERNAL}/img.png": "abort:blockedbyclient",
    }
    assert _internal_requests(fake_playwright) == []


@pytest.mark.asyncio
async def test_request_that_cannot_be_checked_is_aborted_and_page_still_renders(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-broken-image", js_wait=0)

    assert html == "<p>public page</p>"
    assert fake_playwright.routes[1].outcome == "abort:None"
    assert fake_playwright.launches == 1


@pytest.mark.asyncio
async def test_redirect_to_a_malformed_location_is_aborted(fake_playwright):
    html = await _crawler()._render_with_playwright(f"{PUBLIC}/with-bad-redirect-image", js_wait=0)

    assert html == "<p>public page</p>"
    assert fake_playwright.routes[1].outcome == "abort:None"


@pytest.mark.asyncio
async def test_browser_blocks_service_workers_and_page_workers(fake_playwright):
    await _crawler()._render_with_playwright(f"{PUBLIC}/page", js_wait=0)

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
