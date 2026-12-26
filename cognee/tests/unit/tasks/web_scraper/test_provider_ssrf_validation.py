"""Provider-backed scraper paths drop non-public URLs before dispatch.

A blocked URL in a batch is skipped with a warning and the rest are sent. A
batch in which every URL is blocked raises, so a refused request is not
returned as an empty result. The tests below use the real validator with IP
literals, which are checked without a DNS lookup, so they run offline.
"""

import builtins
import sys
import types
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from cognee.tasks.web_scraper import utils as fetching
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError

PUBLIC_URL = "http://8.8.8.8/"
PRIVATE_URLS = ["http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/"]


@pytest.fixture(autouse=True)
def allow_http(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")


def _block_tavily_import(monkeypatch):
    original_import = builtins.__import__

    def import_without_tavily(name, *args, **kwargs):
        if name == "tavily":
            raise ModuleNotFoundError("tavily is intentionally unavailable in this test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_tavily)


def _fake_tavily(monkeypatch):
    """Install a stand-in ``tavily`` module and return its extract mock."""

    async def extract(urls, **kwargs):
        return {"results": [{"url": url, "raw_content": f"content of {url}"} for url in urls]}

    extract_mock = AsyncMock(side_effect=extract)
    module = types.ModuleType("tavily")
    module.AsyncTavilyClient = Mock(return_value=Mock(extract=extract_mock))
    monkeypatch.setitem(sys.modules, "tavily", module)
    return extract_mock


def _fake_keenable_transport(monkeypatch):
    """Route Keenable's HTTP client to an in-memory transport; return the requested URLs."""
    requested = []
    real_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        target = request.url.params["url"]
        requested.append(target)
        return httpx.Response(200, json={"content": f"content of {target}"})

    def client_factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(fetching.httpx, "AsyncClient", client_factory)
    return requested


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_url", PRIVATE_URLS)
async def test_tavily_skips_private_url_and_sends_the_rest(monkeypatch, bad_url):
    extract = _fake_tavily(monkeypatch)

    result = await fetching.fetch_with_tavily([PUBLIC_URL, bad_url])

    assert result == {PUBLIC_URL: f"content of {PUBLIC_URL}"}
    assert extract.await_args.args[0] == [PUBLIC_URL]


@pytest.mark.asyncio
async def test_tavily_all_blocked_raises_without_importing_client(monkeypatch):
    """The error is the first blocked URL's; reaching the import would raise another."""
    _block_tavily_import(monkeypatch)

    with pytest.raises(SSRFProtectionError, match=r"127\.0\.0\.1"):
        await fetching.fetch_with_tavily(PRIVATE_URLS)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_url", PRIVATE_URLS)
async def test_keenable_skips_private_url_and_fetches_the_rest(monkeypatch, bad_url):
    requested = _fake_keenable_transport(monkeypatch)

    result = await fetching.fetch_with_keenable([PUBLIC_URL, bad_url])

    assert result == {PUBLIC_URL: f"content of {PUBLIC_URL}"}
    assert requested == [PUBLIC_URL]


@pytest.mark.asyncio
async def test_keenable_all_blocked_raises_without_creating_client(monkeypatch):
    client = Mock()
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)

    with pytest.raises(SSRFProtectionError, match=r"127\.0\.0\.1"):
        await fetching.fetch_with_keenable(PRIVATE_URLS)
    client.assert_not_called()


@pytest.mark.asyncio
async def test_fetch_page_content_skips_private_url_for_keenable(monkeypatch):
    """Same mixed input as the default crawler: no exception, blocked URL dropped."""
    _fake_keenable_transport(monkeypatch)

    result = await fetching.fetch_page_content(
        ["http://127.0.0.1/", PUBLIC_URL], preferred_tool="keenable"
    )

    assert result == {PUBLIC_URL: f"content of {PUBLIC_URL}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", ["tavily", "keenable"])
async def test_fetch_page_content_raises_for_a_single_blocked_url(monkeypatch, tool):
    """One refused URL is an error for the caller, not an empty result."""
    client = Mock()
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)
    _block_tavily_import(monkeypatch)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_page_content("http://127.0.0.1/", preferred_tool=tool)
    client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("fetch", [fetching.fetch_with_tavily, fetching.fetch_with_keenable])
async def test_disabled_http_requests_still_raise(monkeypatch, fetch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "false")
    client = Mock()
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)
    _block_tavily_import(monkeypatch)

    with pytest.raises(SSRFProtectionError, match="disabled"):
        await fetch([PUBLIC_URL])
    client.assert_not_called()


@pytest.mark.asyncio
async def test_filter_dedupes_and_preserves_order(monkeypatch):
    validate = AsyncMock(return_value=None)
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)
    urls = ["https://example.org/", "https://example.com/", "https://example.org/"]

    allowed = await fetching._filter_outbound_urls(urls)

    assert allowed == ["https://example.org/", "https://example.com/"]
    assert validate.await_count == 2


@pytest.mark.asyncio
async def test_filter_reraises_unexpected_errors(monkeypatch):
    validate = AsyncMock(side_effect=RuntimeError("boom"))
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)

    with pytest.raises(RuntimeError, match="boom"):
        await fetching._filter_outbound_urls([PUBLIC_URL])
