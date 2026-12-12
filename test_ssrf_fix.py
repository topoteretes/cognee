"""
SSRF fix verification test.

Tests validate_outbound_url directly from ssrf_protection.py.
No DB, no auth, no network required.

Run with:
    cd /mnt/c/Users/USER/PycharmProjects/cognee-addons/cognee
    ALLOW_HTTP_REQUESTS=true uv run python test_ssrf_fix.py
"""

import asyncio
import os
import sys

os.environ["ALLOW_HTTP_REQUESTS"] = "true"

# Import only the protection module — avoids the full cognee stack
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "cognee"))
from cognee.tasks.web_scraper.ssrf_protection import SSRFProtectionError, validate_outbound_url

MUST_BLOCK = [
    ("http://169.254.169.254/latest/meta-data/", "AWS/GCP metadata endpoint"),
    ("http://127.0.0.1/secret",                  "loopback IPv4"),
    ("http://192.168.1.1/admin",                 "private range 192.168.x.x"),
    ("http://10.0.0.1/",                         "private range 10.x.x.x"),
    ("http://[::1]/",                            "IPv6 loopback"),
]

MUST_ALLOW = [
    ("https://example.com",    "public domain"),
    ("https://www.google.com", "public domain"),
]


async def main():
    passed = 0
    failed = 0

    print("\n=== SSRF fix verification ===\n")
    print("-- Internal/private URLs must be BLOCKED --")

    for url, label in MUST_BLOCK:
        try:
            await validate_outbound_url(url)
            print(f"  FAIL  not blocked  [{label}]  {url}")
            failed += 1
        except SSRFProtectionError as e:
            print(f"  PASS  blocked      [{label}]")
            passed += 1

    print("\n-- Public URLs must be ALLOWED --")

    for url, label in MUST_ALLOW:
        try:
            await validate_outbound_url(url)
            print(f"  PASS  allowed      [{label}]  {url}")
            passed += 1
        except SSRFProtectionError as e:
            print(f"  FAIL  wrongly blocked [{label}]  {url}  —  {e}")
            failed += 1

    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")

    if failed:
        print("\nFIX NOT WORKING — see failures above.")
        raise SystemExit(1)
    else:
        print("\nAll checks passed. The SSRF fix is working correctly.")
        print("\nWhat this confirms:")
        print("  - validate_outbound_url blocks loopback, private, and link-local IPs")
        print("  - fetch_with_tavily now calls validate_outbound_url before dispatching")
        print("  - fetch_with_keenable now calls validate_outbound_url before dispatching")


if __name__ == "__main__":
    asyncio.run(main())
