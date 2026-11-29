"""Pages of any MediaWiki as a scan stream, through its Action API: scan-wiki's trick without the dump.

    docmem scan-mediawiki --api https://en.wikipedia.org/w/api.php \\
        --title "Apollo program" --category "Apollo program missions" --depth 1 | docmem index --db kb/

Pages are chosen by title (--title, --titles FILE), by category (--category, with --depth levels of
subcategories) or as the article pages one page links to (--links-of). Each page's latest revision is a
document: its wikitext is extracted locally (wikiplain, as scan-wiki) and cut into passages; its URI names the
revision (``index.php?oldid=N``), so the index keeps byte ranges and vectors, never page text, and `docmem ask`
reads the revision again. Links between pages and categories become link targets and categories, as with
scan-wiki.

Before writing the first page, its first passage is read back the way `ask` will read it; a site that does
not serve revisions as expected stops the scan here, with the reason.

--prune: the roots are the whole wiki, as with scan-wiki: pages of that wiki not in this scan leave the
index, and so do earlier revisions of the pages in it.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from . import PROTOCOL, mediawiki, sources
from .extract import RENDERERS
from .scan import scan_bytes

WIKI_EXTRACTORS = sorted(e for e in RENDERERS if e.startswith("wikiplain/"))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def page_records(
    site: mediawiki.Site, page: dict, extractor: str, target_words: int, max_words: int
) -> list[dict]:
    """The stream records of one revision (doc, sections, passages, links, end)."""
    raw = page["wikitext"].encode("utf-8")
    doc = {
        "uri": site.revision_uri(page["revid"]),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
        "mtime": page["mtime"],
        "title": page["title"],
        "format": "wikitext",
        "extractor": extractor,
        "page_id": page["page_id"],
        "revid": page["revid"],
        "url": site.page_url(page["title"]),
    }
    md, links = RENDERERS[extractor](page["title"], page["wikitext"])
    return list(
        scan_bytes(md.encode("utf-8"), doc, page["title"], target_words, max_words, links=links)
    )


def check_read_back(records: list[dict]) -> None:
    """Read the page's first passage back as `ask` will; stop if the site does not give the indexed text."""
    doc = records[0]
    passage = next((r for r in records if r["type"] == "passage"), None)
    if passage is None:
        return
    text, status = sources.read_span(
        doc["uri"],
        passage["offset"],
        passage["length"],
        passage["sha256"],
        extractor=doc["extractor"],
        doc_sha256=doc["sha256"],
        title=doc["title"],
    )
    if status != "ok" or text != passage["text"]:
        raise SystemExit(
            f"docmem scan-mediawiki: reading revision {doc['revid']} of {doc['title']!r} back gave "
            f"{status!r}{' with different text' if status == 'ok' else ''}; the site does not serve "
            f"revisions as docmem reads them, so nothing was written"
        )
    log(f"docmem scan-mediawiki: read-back of {doc['title']!r} revision {doc['revid']} checked")


def selection(site: mediawiki.Site, a) -> list[str]:
    """The titles to scan, in order: --title and --titles, then categories, then the links of pages."""
    titles = list(a.title)
    for path in a.titles:
        titles += [
            ln.strip()
            for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
    for cat in a.category:
        found = site.category_pages(cat, a.depth)
        log(f"docmem scan-mediawiki: {len(found)} pages in {cat} (depth {a.depth})")
        titles += found
    for page in a.links_of:
        found = site.links_of(page)
        log(f"docmem scan-mediawiki: {len(found)} pages linked from {page}")
        titles += found
    return list(dict.fromkeys(titles))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="docmem scan-mediawiki",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--api",
        default=os.environ.get("DOCMEM_MEDIAWIKI_API"),
        help="the wiki's api.php (or DOCMEM_MEDIAWIKI_API)",
    )
    ap.add_argument("--title", action="append", default=[], help="a page title")
    ap.add_argument(
        "--titles", action="append", default=[], help="a file of page titles, one per line"
    )
    ap.add_argument(
        "--category", action="append", default=[], help="the article pages of a category"
    )
    ap.add_argument(
        "--depth", type=int, default=0, help="levels of subcategories --category descends into"
    )
    ap.add_argument(
        "--links-of",
        action="append",
        default=[],
        metavar="TITLE",
        help="the article pages this page links to (add the page itself with --title)",
    )
    ap.add_argument(
        "--extractor",
        choices=WIKI_EXTRACTORS,
        default="wikiplain/2",
        help="wikitext to markdown, as scan-wiki",
    )
    ap.add_argument(
        "--target-words", type=int, default=180, help="merge blocks up to this many words"
    )
    ap.add_argument("--max-words", type=int, default=320, help="split blocks longer than this")
    a = ap.parse_args(argv)
    if not a.api:
        ap.error("give --api (or set DOCMEM_MEDIAWIKI_API)")
    if not (a.title or a.titles or a.category or a.links_of):
        ap.error("give at least one --title, --titles, --category or --links-of")
    site = mediawiki.Site(a.api)
    titles = selection(site, a)
    pages = site.latest(titles)
    if site.missing:
        log(
            f"docmem scan-mediawiki: {len(site.missing)} titles have no page: {', '.join(map(str, site.missing[:10]))}"
        )
    out = sys.stdout
    out.write(json.dumps({"type": "scan_start", "protocol": PROTOCOL}) + "\n")
    uris, checked = [], False
    for page in pages:
        records = page_records(site, page, a.extractor, a.target_words, a.max_words)
        if not checked and any(r["type"] == "passage" for r in records):
            check_read_back(records)
            checked = True
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        uris.append(records[0]["uri"])
    out.write(
        json.dumps({"type": "scan_end", "roots": [site.info()["server"] + "/"], "uris": uris})
        + "\n"
    )
    log(f"docmem scan-mediawiki: {len(uris)} pages from {site.info()['server']}")


if __name__ == "__main__":
    main()
