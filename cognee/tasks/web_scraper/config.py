import os
from typing import Literal

from pydantic import BaseModel, Field


class TavilyConfig(BaseModel):
    api_key: str | None = os.getenv("TAVILY_API_KEY")
    extract_depth: Literal["basic", "advanced"] = "basic"
    proxies: dict[str, str] | None = None
    timeout: int | None = Field(default=10, ge=1, le=60)


class KeenableConfig(BaseModel):
    api_key: str | None = os.getenv("KEENABLE_API_KEY")
    base_url: str = os.getenv("KEENABLE_BASE_URL", "https://api.keenable.ai")
    live: bool = os.getenv("KEENABLE_LIVE_FETCH", "false").lower() in ("true", "1", "yes")
    prompt: str | None = Field(default=None, max_length=2000)
    concurrency: int = Field(default=5, ge=1)
    timeout: int | None = Field(default=30, ge=1, le=120)


class DefaultCrawlerConfig(BaseModel):
    concurrency: int = 5
    crawl_delay: float = 0.5
    max_crawl_delay: float | None = (
        10.0  # Maximum crawl delay to respect from robots.txt (None = no limit)
    )
    timeout: float = float(os.getenv("WEB_SCRAPER_TIMEOUT", "15.0"))
    max_retries: int = 2
    retry_delay_factor: float = 0.5
    headers: dict[str, str] | None = None
    use_playwright: bool = False
    playwright_js_wait: float = 0.8
    robots_cache_ttl: float = 3600.0
    join_all_matches: bool = False
    # Egress proxy and CA bundle; when unset, WEB_SCRAPER_PROXY_URL and
    # WEB_SCRAPER_CA_BUNDLE apply. See DefaultUrlCrawler.
    proxy_url: str | None = None
    ca_bundle: str | None = None
    browser_route_concurrency: int | None = Field(default=None, gt=0)
    max_browser_response_bytes: int | None = Field(default=None, gt=0)
