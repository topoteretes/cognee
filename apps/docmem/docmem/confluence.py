"""A Confluence site as docmem reads it: the pages of a space, one pinned page version, and the URIs that
name page versions.

Confluence Data Center (and Server) and Confluence Cloud both serve the v1 content API used here; on Cloud it
is under ``/wiki``. Settings, read from the environment and never written to disk:

- ``DOCMEM_CONFLUENCE_URL``: the base the site serves ``/rest/api`` under, for example
  ``https://confluence.corp.example`` or ``https://acme.atlassian.net/wiki``.
- ``DOCMEM_CONFLUENCE_TOKEN``: a Data Center personal access token (sent as ``Bearer``); or, with
  ``DOCMEM_CONFLUENCE_USER`` set, a Cloud API token (HTTP Basic, user and token).

Only GET requests are made, and the token goes only to ``DOCMEM_CONFLUENCE_URL``.

A page version's URI is ``<base>/spaces/<space key>/pages/<page id>?version=<n>``. A version never changes,
so passages are read back from exactly the text that was indexed; a scan with ``--prune`` under
``<base>/spaces/<space key>/`` removes a space's older versions and deleted pages.
"""

import base64
import json
import os
import re
import urllib.error
import urllib.parse
from datetime import datetime

from . import sources

URI = re.compile(
    r"^(?P<base>https?://.+?)/spaces/(?P<space>[^/?]+)/pages/(?P<id>\d+)\?version=(?P<version>\d+)$"
)
PAGE_EXPAND = "version,space,body.storage,metadata.labels"
LIST_LIMIT = 50  # pages per listing request: the body of each comes with it


def base_url() -> str:
    base = os.environ.get("DOCMEM_CONFLUENCE_URL", "").rstrip("/")
    if not base:
        raise SystemExit(
            "docmem: set DOCMEM_CONFLUENCE_URL to the Confluence site (the base of /rest/api)"
        )
    return base


def page_uri(base: str, space: str, page_id: str, version: int) -> str:
    return f"{base}/spaces/{urllib.parse.quote(space, safe='')}/pages/{page_id}?version={version}"


def space_root(base: str, space: str) -> str:
    return f"{base}/spaces/{urllib.parse.quote(space, safe='')}/"


def _headers(url: str) -> dict:
    base = base_url()
    if not (url == base or url.startswith(base + "/")):
        raise SystemExit(
            f"docmem: {url} is not on DOCMEM_CONFLUENCE_URL ({base}); the token is sent only there"
        )
    token = os.environ.get("DOCMEM_CONFLUENCE_TOKEN")
    if not token:
        raise SystemExit(
            "docmem: set DOCMEM_CONFLUENCE_TOKEN (a personal access token; with "
            "DOCMEM_CONFLUENCE_USER, a Cloud API token)"
        )
    user = os.environ.get("DOCMEM_CONFLUENCE_USER")
    if user:
        auth = "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()
    else:
        auth = f"Bearer {token}"
    return {"Authorization": auth, "Accept": "application/json"}


def get(url: str) -> dict | None:
    """The JSON at ``url`` on the site, or None on 404."""
    try:
        body = sources.fetch(url, _headers(url))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(
                f"docmem: Confluence refused {url} (HTTP {e.code}): check DOCMEM_CONFLUENCE_TOKEN"
                f"{' and DOCMEM_CONFLUENCE_USER' if os.environ.get('DOCMEM_CONFLUENCE_USER') else ''}"
                f" and the token's access to the space"
            ) from None
        raise
    return None if body is None else json.loads(body)


def _when(version: dict) -> float:
    """Seconds since the epoch of a version's timestamp (Cloud: createdAt or when; Data Center: when)."""
    s = (version or {}).get("createdAt") or (version or {}).get("when") or ""
    if not s:
        return 0.0
    s = s.replace("Z", "+00:00")
    s = re.sub(r"([+-]\d\d)(\d\d)$", r"\1:\2", s)  # +0200 -> +02:00
    return datetime.fromisoformat(s).timestamp()


def page_record(base: str, content: dict) -> dict:
    """The fields docmem keeps of one page version (a content object with PAGE_EXPAND)."""
    version = content.get("version") or {}
    space = (content.get("space") or {}).get("key") or ""
    webui = (content.get("_links") or {}).get("webui") or ""
    labels = ((content.get("metadata") or {}).get("labels") or {}).get("results") or []
    return {
        "id": str(content["id"]),
        "title": content.get("title") or "",
        "space": space,
        "version": int(version.get("number") or 0),
        "mtime": _when(version),
        "url": base + webui if webui else "",
        "labels": [lb.get("name") for lb in labels if lb.get("name")],
        "storage": ((content.get("body") or {}).get("storage") or {}).get("value") or "",
    }


def space_pages(space: str):
    """Every current page of a space, with its body (one request per LIST_LIMIT pages)."""
    base = base_url()
    query = urllib.parse.urlencode(
        {
            "spaceKey": space,
            "type": "page",
            "status": "current",
            "limit": LIST_LIMIT,
            "expand": PAGE_EXPAND,
        }
    )
    url = f"{base}/rest/api/content?{query}"
    while url:
        data = get(url)
        if data is None:
            raise SystemExit(f"docmem: no Confluence space {space!r} at {base}")
        for content in data.get("results") or []:
            yield page_record(base, content)
        nxt = (data.get("_links") or {}).get("next")
        url = (base + nxt if nxt.startswith("/") else nxt) if nxt else None


def page_version(page_id: str, version: int | None = None) -> dict | None:
    """One page: the given version (any, current or historical) or, without one, the current version."""
    base = base_url()
    params = {"expand": PAGE_EXPAND}
    if version is not None:
        params.update(status="historical", version=version)
    content = get(f"{base}/rest/api/content/{page_id}?{urllib.parse.urlencode(params)}")
    if content is None:
        return None
    rec = page_record(base, content)
    if version is not None and rec["version"] != version:
        raise SystemExit(
            f"docmem: Confluence answered version {rec['version']} of page {page_id} when asked for "
            f"version {version}"
        )
    return rec
