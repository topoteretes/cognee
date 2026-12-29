"""Real Chromium behind the crawler's network boundary.

Skipped when Chromium is not installed (``playwright install chromium``).
"""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper.public_http_transport import PublicHTTPTransport
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError


async def _require_chromium():
    playwright = pytest.importorskip("playwright.async_api")
    async with playwright.async_playwright() as driver:
        if not Path(driver.chromium.executable_path).exists():
            pytest.skip("Chromium is not installed; run playwright install chromium")


@pytest.mark.asyncio
async def test_chromium_redirect_never_connects_to_loopback(monkeypatch):
    await _require_chromium()
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    hits = []

    class Canary(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"private")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Canary)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    requests = []

    class PublicRedirect(httpx.AsyncBaseTransport):
        """public.example redirects to the canary; anything else goes out for real."""

        def __init__(self):
            self.real = PublicHTTPTransport()

        async def handle_async_request(self, request):
            requests.append(str(request.url))
            if request.url.host == "public.example":
                location = f"http://127.0.0.1:{server.server_port}/canary"
                return httpx.Response(302, headers={"Location": location})
            return await self.real.handle_async_request(request)

    async def browser_http_client(timeout, proxy_url=None, ca_bundle=None):
        return httpx.AsyncClient(transport=PublicRedirect(), follow_redirects=True, timeout=timeout)

    monkeypatch.setattr(crawler_module, "_browser_http_client", browser_http_client)
    crawler = crawler_module.DefaultUrlCrawler(max_retries=0, timeout=10)
    try:
        # The redirect hop is checked by the real transport when it connects.
        with pytest.raises(SSRFProtectionError):
            await crawler._render_with_playwright("https://public.example/redirect", js_wait=0)
        assert requests[0] == "https://public.example/redirect"
        assert hits == []
    finally:
        await crawler.close()
        await asyncio.to_thread(server.shutdown)
        server.server_close()
        thread.join()


@pytest.mark.asyncio
async def test_many_subresources_render_within_the_route_limit(monkeypatch):
    await _require_chromium()
    active = peak = 0

    async def public_response(request):
        nonlocal active, peak
        if request.url.path == "/":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    "<script>window.loaded = 0</script>"
                    + "".join(f'<script async src="/part-{i}.js"></script>' for i in range(30))
                ),
            )
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.1)
            return httpx.Response(
                200,
                headers={"content-type": "text/javascript"},
                text="window.loaded++;document.title=String(window.loaded)",
            )
        finally:
            active -= 1

    async def browser_http_client(timeout, proxy_url=None, ca_bundle=None):
        return httpx.AsyncClient(
            transport=httpx.MockTransport(public_response), follow_redirects=True
        )

    monkeypatch.setattr(crawler_module, "_browser_http_client", browser_http_client)
    crawler = crawler_module.DefaultUrlCrawler(
        concurrency=1, browser_route_concurrency=10, timeout=5, max_retries=0
    )
    try:
        html = await crawler._render_with_playwright("https://public.example/", js_wait=0)
    finally:
        await crawler.close()
    assert "<title>30</title>" in html
    assert 1 < peak <= 10
