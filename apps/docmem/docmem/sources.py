"""Reading a passage back from its source: a file:// URI (docmem.store), a Wikipedia revision or a Confluence
page version (docmem.confluence: its storage format is fetched, checked against the document's SHA-256 and
extracted again, like a revision's wikitext), or a revision of another MediaWiki (docmem.mediawiki: its
wikitext comes from the site's api.php, then the same as a Wikipedia revision).

A Wikipedia document's URI is https://en.wikipedia.org/w/index.php?oldid=N. Its passages are byte ranges of
the markdown that docmem.scan_wiki cuts from the revision's wikitext (extractor "wikiplain/1" or "wikiplain/2",
see docmem.extract); the wikitext is fetched with action=raw, checked against the document's SHA-256, extracted
again with the document's extractor, and the range is sliced out.
Fetched texts are kept in memory only (a small lru_cache), never on disk.

read_span returns (text, status) like docmem.store.read_span: "ok", "changed" (the source no longer matches the
indexed bytes) or "missing" (the revision is gone).

The page title is an argument, not looked up: the markdown starts with "# Title", and the title is part of the
document record the scan wrote (a lookup by revision would return the title as it is now, after any move).
"""

import hashlib
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from functools import lru_cache

from . import store
from .extract import RENDERERS

USER_AGENT = "docmem/0.2 (document index)"  # DOCMEM_USER_AGENT replaces it: Wikimedia asks for a contact in it
WIKI_OLDID = re.compile(r"^https://en\.wikipedia\.org/w/index\.php\?oldid=(\d+)$")
TRIES = 5


def tls_context() -> ssl.SSLContext | None:
    """TLS settings for fetches: DOCMEM_CA_BUNDLE (a PEM file) is trusted when set, as for the LLM calls."""
    ca_bundle = os.environ.get("DOCMEM_CA_BUNDLE")
    if not ca_bundle:
        return None
    if not os.path.isfile(ca_bundle):
        raise SystemExit(f"docmem: DOCMEM_CA_BUNDLE={ca_bundle} is not a file")
    return ssl.create_default_context(cafile=ca_bundle)


def user_agent() -> str:
    return os.environ.get("DOCMEM_USER_AGENT") or USER_AGENT


def fetch(url: str, headers: dict | None = None, data: bytes | None = None, opener=None) -> bytes | None:
    """The body of url (a POST of ``data`` when given), or None on 404. 429 and 503 wait Retry-After (or 1, 2,
    4, 8 s), up to TRIES attempts; connection errors are retried the same way. ``opener`` (an
    urllib OpenerDirector, for a session's cookies) replaces the default one."""
    context = tls_context()
    for attempt in range(TRIES):
        req = urllib.request.Request(url, data=data, headers={"User-Agent": user_agent(), **(headers or {})})
        try:
            with (opener.open(req, timeout=120) if opener else
                  urllib.request.urlopen(req, timeout=120, context=context)) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code not in (429, 503) or attempt == TRIES - 1:
                raise
            retry_after = e.headers.get("Retry-After", "")
            delay = float(retry_after) if retry_after.isdigit() else 2**attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == TRIES - 1:
                raise
            delay = 2**attempt
        time.sleep(delay)
    raise AssertionError("unreachable")


@lru_cache(maxsize=128)
def _markdown(oldid: int, title: str, doc_sha256: str | None, extractor: str):
    """(markdown bytes or None, status) for one revision: action=raw is byte-identical to the dump's text
    (checked on sampled articles), so a hash mismatch means the revision changed, not a format difference."""
    raw = fetch(f"https://en.wikipedia.org/w/index.php?oldid={oldid}&action=raw")
    if raw is None:
        return None, "missing"
    if doc_sha256 is not None and hashlib.sha256(raw).hexdigest() != doc_sha256:
        return None, "changed"
    md, _ = RENDERERS[extractor](title, raw.decode("utf-8"))
    return md.encode("utf-8"), "ok"


@lru_cache(maxsize=16)
def _mediawiki_site(api: str):
    from . import mediawiki

    return mediawiki.Site(api)


@lru_cache(maxsize=128)
def _mediawiki_markdown(index: str, revid: int, title: str, doc_sha256: str | None, extractor: str):
    """(markdown bytes or None, status) for one revision of a wiki other than English Wikipedia, read through
    the api.php beside its index.php."""
    text = _mediawiki_site(index[: -len("index.php")] + "api.php").revision_text(revid)
    if text is None:
        return None, "missing"
    raw = text.encode("utf-8")
    if doc_sha256 is not None and hashlib.sha256(raw).hexdigest() != doc_sha256:
        return None, "changed"
    md, _ = RENDERERS[extractor](title, text)
    return md.encode("utf-8"), "ok"


@lru_cache(maxsize=128)
def _confluence_markdown(base: str, page_id: str, version: int, title: str, doc_sha256: str | None,
                         extractor: str):
    """(markdown bytes or None, status) for one page version, like _markdown for a revision."""
    from . import confluence

    if base != confluence.base_url():
        raise SystemExit(f"docmem: the page is on {base}, but DOCMEM_CONFLUENCE_URL is {confluence.base_url()}")
    page = confluence.page_version(page_id, version)
    if page is None:
        return None, "missing"
    raw = page["storage"].encode("utf-8")
    if doc_sha256 is not None and hashlib.sha256(raw).hexdigest() != doc_sha256:
        return None, "changed"
    md, _ = RENDERERS[extractor](title, page["storage"])
    return md.encode("utf-8"), "ok"


def read_span(
    uri: str,
    offset: int,
    length: int,
    sha256: str | None = None,
    extractor: str | None = None,
    doc_sha256: str | None = None,
    title: str | None = None,
):
    if uri.startswith("file://"):
        return store.read_span(uri, offset, length, sha256)
    from . import confluence, mediawiki

    m = WIKI_OLDID.match(uri)
    c = None if m else confluence.URI.match(uri)
    w = None if m or c else mediawiki.INDEX_URI.match(uri)
    if not m and not c and not w:
        raise ValueError(f"no reader for {uri}")
    if extractor not in RENDERERS:
        raise ValueError(
            f"{uri}: extractor {extractor!r} is not one docmem reads (only {sorted(RENDERERS)})"
        )
    if title is None:
        raise ValueError(f"{uri}: a passage of an extracted text needs the document's title")
    if m:
        md, status = _markdown(int(m.group(1)), title, doc_sha256, extractor)
    elif w:
        md, status = _mediawiki_markdown(w.group("index"), int(w.group("revid")), title, doc_sha256, extractor)
    else:
        md, status = _confluence_markdown(c.group("base"), c.group("id"), int(c.group("version")), title,
                                          doc_sha256, extractor)
    if status != "ok":
        return "", status
    data = md[offset : offset + length]
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        return data.decode("utf-8", "replace"), "changed"
    return data.decode("utf-8", "replace"), "ok"
