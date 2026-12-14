"""Unit tests for the SSRF protection guard used by outbound URL fetching."""

import ipaddress

import pytest

from cognee.tasks.web_scraper import ssrf_protection as ssrf
from cognee.tasks.web_scraper.ssrf_protection import (
    SSRFProtectionError,
    is_http_requests_allowed,
    validate_outbound_url,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://127.0.0.1:6379/",
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata (IMDS)
        "http://10.0.0.5/admin",
        "http://192.168.1.1/",
        "http://172.16.0.1/",
        "http://0.0.0.0/",
        "http://[::1]/",  # IPv6 loopback
    ],
)
async def test_blocks_internal_ip_literals(url, monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    with pytest.raises(SSRFProtectionError):
        await validate_outbound_url(url)


@pytest.mark.asyncio
async def test_allows_public_ip_literal(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    # A public IP literal needs no DNS lookup and must be permitted.
    await validate_outbound_url("http://8.8.8.8/")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "gopher://example.com/",
        "//example.com/no-scheme",
    ],
)
async def test_blocks_disallowed_schemes(url, monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    with pytest.raises(SSRFProtectionError):
        await validate_outbound_url(url)


@pytest.mark.asyncio
async def test_blocks_url_without_host(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")
    with pytest.raises(SSRFProtectionError):
        await validate_outbound_url("http:///path-only")


@pytest.mark.asyncio
async def test_disabled_outbound_http_blocks_even_public(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "false")
    with pytest.raises(SSRFProtectionError, match="disabled"):
        await validate_outbound_url("http://8.8.8.8/")


@pytest.mark.asyncio
async def test_hostname_resolving_to_internal_is_blocked(monkeypatch):
    """A public-looking hostname that resolves to an internal IP must be blocked
    (defends against DNS rebinding / internal DNS names)."""
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")

    async def fake_resolve(host):
        return [ipaddress.ip_address("127.0.0.1")]

    monkeypatch.setattr(ssrf, "_resolve_host_ips", fake_resolve)

    with pytest.raises(SSRFProtectionError, match="non-public"):
        await validate_outbound_url("http://evil.example.com/")


@pytest.mark.asyncio
async def test_hostname_resolving_to_public_is_allowed(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")

    async def fake_resolve(host):
        return [ipaddress.ip_address("93.184.216.34")]  # example.com

    monkeypatch.setattr(ssrf, "_resolve_host_ips", fake_resolve)

    await validate_outbound_url("http://example.com/page")


@pytest.mark.asyncio
async def test_unresolvable_host_is_blocked(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")

    async def fake_resolve(host):
        return []

    monkeypatch.setattr(ssrf, "_resolve_host_ips", fake_resolve)

    with pytest.raises(SSRFProtectionError, match="resolve"):
        await validate_outbound_url("http://nonexistent.invalid/")


@pytest.mark.asyncio
async def test_host_that_is_not_a_valid_idna_name_is_blocked(monkeypatch):
    monkeypatch.setenv("ALLOW_HTTP_REQUESTS", "true")

    # A DNS label is at most 63 characters; the resolver fails to encode a longer one
    # with a UnicodeError rather than a resolution error.
    with pytest.raises(SSRFProtectionError, match="resolve"):
        await validate_outbound_url(f"http://{'a' * 64}.example/")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, True),  # unset -> SDK default enabled
        ("", True),  # blank counts as unset
        ("   ", True),
        ("true", True),
        ("True", True),
        ("1", True),
        ("yes", True),
        ("on", True),
        ("false", False),
        ("False", False),
        ("0", False),
        ("no", False),
        ("off", False),
        ("flase", False),  # anything but a recognised true value disables
        ("enabled ", False),
    ],
)
def test_is_http_requests_allowed_parsing(value, expected, monkeypatch):
    if value is None:
        monkeypatch.delenv("ALLOW_HTTP_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("ALLOW_HTTP_REQUESTS", value)
    assert is_http_requests_allowed() is expected


@pytest.mark.parametrize(
    "ipv4", ["127.0.0.1", "10.0.0.1", "169.254.169.254", "192.168.1.1", "100.64.0.1"]
)
def test_nat64_cannot_hide_a_blocked_ipv4(ipv4):
    translated = ipaddress.IPv6Address(
        int(ipaddress.IPv6Address("64:ff9b::")) | int(ipaddress.IPv4Address(ipv4))
    )
    assert ssrf.is_blocked_ip(translated)


def test_nat64_public_ipv4_remains_public():
    assert not ssrf.is_blocked_ip(ipaddress.ip_address("64:ff9b::5db8:d822"))


@pytest.mark.parametrize("address", ["::ffff:127.0.0.1", "2002:7f00:1::", "2002:a9fe:a9fe::"])
def test_tunneled_ipv6_cannot_hide_non_public_ipv4(address):
    assert ssrf.is_blocked_ip(ipaddress.ip_address(address))
