"""Provider-backed scraper paths validate every URL before dispatch."""

import builtins
from unittest.mock import AsyncMock, Mock, call

import pytest

from cognee.tasks.web_scraper import utils as fetching
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError


@pytest.mark.asyncio
async def test_tavily_validates_urls_before_importing_optional_client(monkeypatch):
    urls = ["https://example.com/", "http://127.0.0.1/"]
    validate = AsyncMock(
        side_effect=[None, SSRFProtectionError("URL resolves to a non-public address.")]
    )
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)

    original_import = builtins.__import__

    def import_without_tavily(name, *args, **kwargs):
        if name == "tavily":
            raise ModuleNotFoundError("tavily is intentionally unavailable in this test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_tavily)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_tavily(urls)

    assert validate.await_args_list == [call(url) for url in urls]


@pytest.mark.asyncio
async def test_keenable_validates_all_urls_before_creating_http_client(monkeypatch):
    urls = ["https://example.com/", "http://127.0.0.1/"]
    validate = AsyncMock(
        side_effect=[None, SSRFProtectionError("URL resolves to a non-public address.")]
    )
    client = Mock()
    monkeypatch.setattr(fetching, "validate_outbound_url", validate)
    monkeypatch.setattr(fetching.httpx, "AsyncClient", client)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await fetching.fetch_with_keenable(urls)

    assert validate.await_args_list == [call(url) for url in urls]
    client.assert_not_called()
