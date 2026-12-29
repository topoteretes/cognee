"""DefaultUrlCrawler obeys the robots.txt group that matches its User-Agent (RFC 9309)."""

import pytest

from cognee.tasks.web_scraper import default_url_crawler as crawler_module
from cognee.tasks.web_scraper.default_url_crawler import DefaultUrlCrawler, RobotsTxtCache

pytestmark = pytest.mark.skipif(crawler_module.Protego is None, reason="protego is not installed")

ROOT = "https://example.com"


async def _allowed(robots_txt: str, path: str) -> bool:
    crawler = DefaultUrlCrawler(crawl_delay=0)
    crawler._robots_cache[ROOT] = RobotsTxtCache(
        protego=crawler_module.Protego.parse(robots_txt), crawl_delay=0
    )
    return await crawler._is_url_allowed(f"{ROOT}{path}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "robots_txt, path, expected",
    [
        ("User-agent: *\nDisallow: /private/\n", "/private/page", False),
        ("User-agent: *\nDisallow: /private/\n", "/public/page", True),
        ("User-agent: Cognee-Scraper\nDisallow: /\n", "/page", False),
        ("User-agent: Other-Bot\nDisallow: /\n", "/page", True),
        # A group naming the crawler replaces the "*" group, it is not widened by it.
        ("User-agent: Cognee-Scraper\nDisallow: /\n\nUser-agent: *\nAllow: /\n", "/page", False),
    ],
    ids=[
        "star-disallowed-path",
        "star-allowed-path",
        "named-group-disallows",
        "other-agent-group",
        "named-group-wins-over-star",
    ],
)
async def test_robots_txt_rules_apply_to_the_default_user_agent(robots_txt, path, expected):
    assert await _allowed(robots_txt, path) is expected
