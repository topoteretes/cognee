"""A MediaWiki site as docmem reads it through its Action API (``api.php``): the pages to scan (by title,
category or the links of a page), their latest revisions' wikitext, and one revision again for read-back.

Any MediaWiki serves this API: Wikipedia, Fandom, a company's internal wiki. Settings, read from the
environment and never written to disk:

- ``DOCMEM_MEDIAWIKI_API``: the site's ``api.php`` (``--api`` of scan-mediawiki names it too).
- ``DOCMEM_MEDIAWIKI_USER`` / ``DOCMEM_MEDIAWIKI_PASSWORD``: a bot password (Special:BotPasswords), for a wiki
  that needs a login. They are sent only to ``DOCMEM_MEDIAWIKI_API``.
- ``DOCMEM_USER_AGENT``: Wikimedia asks for a contact (a URL or an address) in it.

A revision is named by ``<script path>/index.php?oldid=<revision id>``: on English Wikipedia the URI scan-wiki
writes, so both read back the same way. Requests carry ``maxlag``; a "server busy" answer and HTTP 429 wait
and are retried.
"""

import http.cookiejar
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime

from . import sources

INDEX_URI = re.compile(r"^(?P<index>https?://[^?#]+/index\.php)\?oldid=(?P<revid>\d+)$")
BATCH = 50  # titles or revision ids per request: the API's limit for clients without the apihighlimits right
MAXLAG = 5


def api_from_env() -> str:
    api = os.environ.get("DOCMEM_MEDIAWIKI_API", "")
    if not api:
        raise SystemExit("docmem: name the wiki's api.php with --api or DOCMEM_MEDIAWIKI_API")
    return api


def _host(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc.lower()


class Site:
    """One wiki's API, with a session (cookies) and, when credentials are set for it, a login."""

    def __init__(self, api: str):
        self.api = api
        context = sources.tls_context()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            urllib.request.HTTPSHandler(context=context),
        )
        self._info = None
        user = os.environ.get("DOCMEM_MEDIAWIKI_USER")
        configured = os.environ.get("DOCMEM_MEDIAWIKI_API")
        if user and configured and _host(configured) == _host(api):
            self._login(user, os.environ.get("DOCMEM_MEDIAWIKI_PASSWORD", ""))

    # ---------------------------------------------------------------- requests

    def call(self, params: dict, post: bool = False) -> dict:
        """One API request; "maxlag" (the servers are behind) waits and is retried, like HTTP 429."""
        params = {**params, "format": "json", "formatversion": "2", "maxlag": str(MAXLAG)}
        body = urllib.parse.urlencode(params)
        for attempt in range(sources.TRIES):
            raw = (
                sources.fetch(self.api, data=body.encode(), opener=self.opener)
                if post
                else sources.fetch(f"{self.api}?{body}", opener=self.opener)
            )
            if raw is None:
                raise SystemExit(f"docmem: no MediaWiki API at {self.api}")
            data = json.loads(raw)
            err = data.get("error") or {}
            if err.get("code") == "maxlag" and attempt < sources.TRIES - 1:
                time.sleep(MAXLAG)
                continue
            if err:
                raise SystemExit(
                    f"docmem: {self.api} answered {err.get('code')}: {err.get('info')}"
                )
            return data
        raise AssertionError("unreachable")

    def query(self, params: dict):
        """Every result of a query, following "continue"."""
        cont = {}
        while True:
            data = self.call({"action": "query", **params, **cont})
            yield data.get("query") or {}
            if "continue" not in data:
                return
            cont = data["continue"]

    def _login(self, user: str, password: str) -> None:
        token = self.call({"action": "query", "meta": "tokens", "type": "login"})["query"][
            "tokens"
        ]["logintoken"]
        result = (
            self.call(
                {"action": "login", "lgname": user, "lgpassword": password, "lgtoken": token},
                post=True,
            ).get("login")
            or {}
        )
        if result.get("result") != "Success":
            raise SystemExit(
                f"docmem: login to {self.api} as {user} failed: {result.get('reason') or result}"
            )

    # ---------------------------------------------------------------- the site

    def info(self) -> dict:
        """server, articlepath and the index.php revisions are named under."""
        if self._info is None:
            g = self.call({"action": "query", "meta": "siteinfo", "siprop": "general"})["query"][
                "general"
            ]
            server = g["server"]
            if server.startswith("//"):  # protocol-relative: take the API's scheme
                server = urllib.parse.urlsplit(self.api).scheme + ":" + server
            self._info = {
                "server": server,
                "articlepath": g["articlepath"],
                "index": server + g["script"],
            }
        return self._info

    def page_url(self, title: str) -> str:
        i = self.info()
        return i["server"] + i["articlepath"].replace(
            "$1", urllib.parse.quote(title.replace(" ", "_"))
        )

    def revision_uri(self, revid: int) -> str:
        return f"{self.info()['index']}?oldid={revid}"

    def category_pages(self, category: str, depth: int) -> list[str]:
        """Article titles in a category, and in its subcategories down to ``depth`` levels."""
        name = category if ":" in category else f"Category:{category}"
        out, seen, level = [], set(), [name]
        for d in range(depth + 1):
            subcats = []
            for cat in level:
                if cat in seen:
                    continue
                seen.add(cat)
                found = False
                for q in self.query(
                    {
                        "list": "categorymembers",
                        "cmtitle": cat,
                        "cmtype": "page|subcat",
                        "cmlimit": "max",
                    }
                ):
                    for m in q.get("categorymembers") or []:
                        found = True
                        if m["ns"] == 14:
                            subcats.append(m["title"])
                        elif m["ns"] == 0:
                            out.append(m["title"])
                if not found and d == 0:
                    raise SystemExit(f"docmem: {cat} has no members on {self.api} (a typo?)")
            level = subcats
        return out

    def links_of(self, title: str) -> list[str]:
        """The article pages (namespace 0) the current revision of ``title`` links to."""
        out, exists = [], False
        for q in self.query(
            {
                "prop": "links",
                "titles": title,
                "plnamespace": "0",
                "pllimit": "max",
                "redirects": "1",
            }
        ):
            for p in q.get("pages") or []:
                if p.get("missing"):
                    raise SystemExit(f"docmem: no page {title!r} on {self.api}")
                exists = True
                out += [ln["title"] for ln in p.get("links") or []]
        if not exists:
            raise SystemExit(f"docmem: no page {title!r} on {self.api}")
        return out

    def latest(self, titles: list[str]) -> list[dict]:
        """The latest revision of each title (redirects followed): page_id, title, revid, mtime, wikitext. A title
        that does not exist is left out and named in ``missing``."""
        pages, self.missing = {}, []
        for start in range(0, len(titles), BATCH):
            chunk = titles[start : start + BATCH]
            data = self.call(
                {
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": "ids|timestamp|content",
                    "rvslots": "main",
                    "titles": "|".join(chunk),
                    "redirects": "1",
                }
            )
            for p in (data.get("query") or {}).get("pages") or []:
                if p.get("missing") or p.get("invalid") or not p.get("revisions"):
                    self.missing.append(p.get("title"))
                    continue
                rev = p["revisions"][0]
                pages[p["pageid"]] = {
                    "page_id": p["pageid"],
                    "title": p["title"],
                    "ns": p["ns"],
                    "revid": rev["revid"],
                    "mtime": datetime.fromisoformat(
                        rev["timestamp"].replace("Z", "+00:00")
                    ).timestamp(),
                    "wikitext": rev["slots"]["main"]["content"],
                }
        return list(pages.values())

    def revision_text(self, revid: int) -> str | None:
        """The wikitext of one revision, or None when it is gone (deleted or suppressed)."""
        data = self.call(
            {
                "action": "query",
                "prop": "revisions",
                "revids": str(revid),
                "rvprop": "content",
                "rvslots": "main",
            }
        )
        q = data.get("query") or {}
        if q.get("badrevids"):
            return None
        for p in q.get("pages") or []:
            for rev in p.get("revisions") or []:
                if "content" in (rev.get("slots") or {}).get("main", {}):
                    return rev["slots"]["main"]["content"]
        return None
