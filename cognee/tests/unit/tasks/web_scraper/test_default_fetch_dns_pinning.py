"""DefaultUrlCrawler's default (non-Playwright) fetch connects only to checked addresses.

DNS is faked through the resolver the SSRF check uses, and TCP through httpcore's
network backend, so the test sees every address a connection is opened to.
"""

import ipaddress

import httpcore
import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper import ssrf_protection as ssrf
from cognee.tasks.web_scraper.default_url_crawler import DefaultUrlCrawler

PUBLIC_IP = ipaddress.ip_address("93.184.216.34")
INTERNAL_IP = ipaddress.ip_address("10.0.0.1")
URL = "http://public.example/page"
PAGE = b"<html><body>public page</body></html>"


class Stream(httpcore.AsyncNetworkStream):
    """Answers /robots.txt with 404 and any other path with PAGE."""

    def __init__(self):
        self.response = b""

    async def write(self, buffer, timeout=None):
        if buffer.startswith(b"GET /robots.txt "):
            self.response = b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"
        else:
            self.response = (
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                + f"Content-Length: {len(PAGE)}\r\n\r\n".encode()
                + PAGE
            )

    async def read(self, max_bytes, timeout=None):
        data, self.response = self.response, b""
        return data

    async def aclose(self):
        pass

    def get_extra_info(self, info):
        return None


@pytest.fixture
def network(monkeypatch):
    """Fake DNS answers (popped per lookup, the last one repeats) and record connects."""
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    answers: list[list] = []
    connects: list[str] = []
    lookups: list[str] = []

    async def resolve(host):
        lookups.append(host)
        return answers.pop(0) if len(answers) > 1 else answers[0]

    async def connect_tcp(self, host, port, **kwargs):
        connects.append(host)
        return Stream()

    monkeypatch.setattr(ssrf, "_resolve_host_ips", resolve)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", connect_tcp)
    return answers, connects, lookups


def _crawler() -> DefaultUrlCrawler:
    return DefaultUrlCrawler(crawl_delay=0, max_retries=2, retry_delay_factor=0)


@pytest.mark.asyncio
async def test_fetch_connects_to_the_checked_address(network):
    answers, connects, _ = network
    answers.append([PUBLIC_IP])
    crawler = _crawler()
    try:
        results = await crawler.fetch_urls(URL)
    finally:
        await crawler.close()

    assert results[URL] == PAGE.decode()
    # robots.txt and the page may share a connection; it goes to the checked address.
    assert connects and set(connects) == {str(PUBLIC_IP)}


@pytest.mark.asyncio
async def test_host_rebound_to_internal_address_after_the_check_is_never_connected(network):
    answers, connects, lookups = network
    # Public when fetch_urls checks the URL, internal for every lookup after.
    answers.extend([[PUBLIC_IP], [INTERNAL_IP]])
    crawler = _crawler()
    try:
        results = await crawler.fetch_urls(URL)
    finally:
        await crawler.close()

    assert results[URL] == ""
    assert connects == []
    # fetch_urls' check, robots.txt (when protego is installed) and one page
    # attempt: a blocked fetch is not retried.
    robots_lookups = 0 if crawler_module.Protego is None else 1
    assert len(lookups) == 2 + robots_lookups


@pytest.mark.asyncio
async def test_environment_proxy_is_not_used(network, monkeypatch):
    # A proxy resolves the host itself, outside the check.
    monkeypatch.setenv("HTTP_PROXY", "http://169.254.169.254:80")
    answers, connects, _ = network
    answers.append([PUBLIC_IP])
    crawler = _crawler()
    try:
        results = await crawler.fetch_urls(URL)
    finally:
        await crawler.close()

    assert results[URL] == PAGE.decode()
    assert set(connects) == {str(PUBLIC_IP)}
