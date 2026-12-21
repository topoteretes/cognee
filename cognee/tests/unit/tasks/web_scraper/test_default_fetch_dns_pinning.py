"""DefaultUrlCrawler's default (non-Playwright) fetch connects only to checked addresses,
or, when configured, only through the explicit egress proxy.

DNS is faked through the resolver the SSRF check uses, and TCP through httpcore's
network backend, so the test sees every address a connection is opened to.
"""

import ipaddress
import ssl

import httpcore
import httpx
import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper import public_http_transport
from cognee.tasks.web_scraper import ssrf_protection as ssrf
from cognee.tasks.web_scraper.default_url_crawler import DefaultUrlCrawler
from cognee.tasks.web_scraper.public_http_transport import PublicHTTPTransport
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError

PUBLIC_IP = ipaddress.ip_address("93.184.216.34")
INTERNAL_IP = ipaddress.ip_address("10.0.0.1")
URL = "http://public.example/page"
PAGE = b"<html><body>public page</body></html>"
PROXY = "http://10.1.2.3:3128"


class Stream(httpcore.AsyncNetworkStream):
    """Answers /robots.txt with 404 and any other path with PAGE."""

    def __init__(self):
        self.response = b""

    async def write(self, buffer, timeout=None):
        # Origin-form ("GET /robots.txt") or, through a proxy, absolute-form.
        if b"/robots.txt " in buffer.split(b"\r\n", 1)[0]:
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


@pytest.mark.asyncio
async def test_configured_proxy_carries_every_fetch(network, monkeypatch):
    monkeypatch.setenv("WEB_SCRAPER_PROXY_URL", PROXY)
    answers, connects, _ = network
    answers.append([PUBLIC_IP])
    crawler = _crawler()
    try:
        results = await crawler.fetch_urls(URL)
    finally:
        await crawler.close()

    assert results[URL] == PAGE.decode()
    assert connects and set(connects) == {"10.1.2.3"}


@pytest.mark.asyncio
async def test_proxy_still_refuses_a_destination_seen_as_internal(network):
    _, connects, _ = network
    async with httpx.AsyncClient(transport=PublicHTTPTransport(proxy_url=PROXY)) as client:
        with pytest.raises(SSRFProtectionError):
            await client.get("http://127.0.0.1/private")

    assert connects == []


@pytest.mark.asyncio
async def test_browser_requests_use_the_configured_proxy(network):
    answers, connects, _ = network
    answers.append([PUBLIC_IP])
    async with await crawler_module._browser_http_client(5, PROXY) as client:
        assert (await client.get(URL)).content == PAGE

    assert connects == ["10.1.2.3"]


def test_ca_bundle_is_trusted_and_verification_stays_on(monkeypatch):
    contexts = []
    real_create_default_context = ssl.create_default_context

    def create_default_context(cafile=None):
        context = real_create_default_context()
        contexts.append((cafile, context))
        return context

    monkeypatch.setattr(public_http_transport.ssl, "create_default_context", create_default_context)
    PublicHTTPTransport(ca_bundle="/etc/company/ca.pem")

    ((cafile, context),) = contexts
    assert cafile == "/etc/company/ca.pem"
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.asyncio
async def test_concurrent_fetches_share_one_client(network, monkeypatch):
    # Without protego no robots.txt lock serializes the first requests.
    monkeypatch.setattr(crawler_module, "Protego", None)
    answers, _, _ = network
    answers.append([PUBLIC_IP])
    transports = []

    def transport(**kwargs):
        transports.append(PublicHTTPTransport(**kwargs))
        return transports[-1]

    monkeypatch.setattr(crawler_module, "PublicHTTPTransport", transport)
    urls = [f"http://public.example/page{i}" for i in range(5)]
    crawler = DefaultUrlCrawler(concurrency=5, crawl_delay=0, max_retries=0)
    try:
        results = await crawler.fetch_urls(urls)
    finally:
        await crawler.close()

    assert all(results[url] == PAGE.decode() for url in urls)
    assert len(transports) == 1


@pytest.mark.parametrize(
    ("proxy_url", "verifies_proxy"),
    [("https://proxy.example:3128", True), ("http://proxy.example:3128", False)],
)
def test_ca_bundle_also_verifies_an_https_proxy(monkeypatch, proxy_url, verifies_proxy):
    contexts = []
    real_create_default_context = ssl.create_default_context

    def create_default_context(cafile=None):
        contexts.append(real_create_default_context())
        return contexts[-1]

    monkeypatch.setattr(public_http_transport.ssl, "create_default_context", create_default_context)
    transport = PublicHTTPTransport(proxy_url=proxy_url, ca_bundle="/etc/company/ca.pem")

    bundle_context = contexts[0]
    assert (transport._pool._proxy_ssl_context is bundle_context) is verifies_proxy
