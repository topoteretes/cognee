"""Provider-backed scraper paths validate every URL before dispatch."""

import builtins
from unittest.mock import AsyncMock, Mock

import pytest

from cognee.tasks.web_scraper import utils as fetching
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError

PRIVATE_URLS = ["http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/"]


def _reject_private(url: str) -> None:
    if "127.0.0.1" in url:
        raise SSRFProtectionError("URL resolves to a non-public address.")


def _block_tavily_import(monkeypatch):
    original_import = builtins.__import__

    def import_without_tavily(name, *args, **kwargs):
        if name == "tavily":
            raise ModuleNotFoundError("tavily is intentionally unavailable in this test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_tavily)


@pytest.mark.asyncio
async def test_tavily_validates_urls_before_importing_optional_client(monkeypatch):
    urls = ["https://example.com/", "http://127.0.0.1/"]
    validate = AsyncMock(side_effect=_reject_private)
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)
    _block_tavily_import(monkeypatch)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_tavily(urls)

    assert sorted(c.args[0] for c in validate.await_args_list) == sorted(urls)


@pytest.mark.asyncio
async def test_keenable_validates_all_urls_before_creating_http_client(monkeypatch):
    urls = ["https://example.com/", "http://127.0.0.1/"]
    validate = AsyncMock(side_effect=_reject_private)
    client = Mock()
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_keenable(urls)

    assert sorted(c.args[0] for c in validate.await_args_list) == sorted(urls)
    client.assert_not_called()


@pytest.mark.asyncio
async def test_duplicate_urls_are_validated_once(monkeypatch):
    urls = ["https://example.com/", "https://example.com/", "https://example.org/"]
    validate = AsyncMock(return_value=None)
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)

    await fetching._validate_urls(urls)

    assert sorted(c.args[0] for c in validate.await_args_list) == [
        "https://example.com/",
        "https://example.org/",
    ]


# End-to-end: the real validator, no mocks. IP literals are checked without a DNS
# lookup, so these tests are deterministic offline.


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_url", PRIVATE_URLS)
async def test_tavily_rejects_private_url_end_to_end(monkeypatch, bad_url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    _block_tavily_import(monkeypatch)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_tavily(["http://8.8.8.8/", bad_url])


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_url", PRIVATE_URLS)
async def test_keenable_rejects_private_url_end_to_end(monkeypatch, bad_url):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    client = Mock()
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_keenable(["http://8.8.8.8/", bad_url])

    client.assert_not_called()
