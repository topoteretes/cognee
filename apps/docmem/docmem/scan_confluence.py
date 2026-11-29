"""Confluence pages as a scan stream, for docmem index: the same trick as scan-wiki, on your own Confluence.

    export DOCMEM_CONFLUENCE_URL=https://confluence.corp.example DOCMEM_CONFLUENCE_TOKEN=...
    docmem scan-confluence --space ENG --space OPS | docmem index --db kb/ --prune

Each page version is a document: its storage format (Confluence's XHTML) is turned into markdown by the
confluence/1 extractor and cut into sections and passages as scan cuts a file. Its URI names the version
(docmem.confluence), so the index keeps byte ranges and vectors, never page text, and `docmem ask` fetches the
version again to read a passage. Page labels become categories; links to other pages become link targets,
so `ask --links` can follow them as it follows Wikipedia links.

Before writing the first page, its first passage is read back the way `ask` will read it; a site that does
not serve page versions as expected stops the scan here, with the reason, instead of after indexing.

--prune with whole spaces: a page's older versions and pages deleted from the space leave the index.
"""

import argparse
import hashlib
import json
import sys

from . import PROTOCOL, confluence, sources
from .extract import confluence as extract
from .scan import scan_bytes


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def page_records(page: dict, base: str, target_words: int, max_words: int) -> list[dict]:
    """The stream records of one page version (doc, sections, passages, links, end)."""
    raw = page["storage"].encode("utf-8")
    doc = {
        "uri": confluence.page_uri(base, page["space"], page["id"], page["version"]),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
        "mtime": page["mtime"],
        "title": page["title"],
        "format": "confluence-storage",
        "extractor": extract.EXTRACTOR,
        "space": page["space"],
        "page_id": page["id"],
        "version": page["version"],
        "url": page["url"],
    }
    md, links = extract.to_markdown_with_links(page["title"], page["storage"])
    for ln in links:  # a link to a page of the same space names no space
        if ln["kind"] == "confluence" and ln["target"].startswith(":"):
            ln["target"] = page["space"] + ln["target"]
    links += [
        {
            "offset": 0,
            "length": 0,
            "anchor": "",
            "target": label,
            "kind": "category",
            "fragment": "",
        }
        for label in page["labels"]
    ]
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
            f"docmem scan-confluence: reading page {doc['page_id']} version {doc['version']} back "
            f"gave {status!r}{' with different text' if status == 'ok' else ''}; the site does not "
            f"serve page versions as docmem reads them, so nothing was written"
        )
    log(f"docmem scan-confluence: read-back of {doc['title']!r} version {doc['version']} checked")


def pages(a):
    for space in a.space:
        yield from confluence.space_pages(space)
    for page_id in a.page:
        page = confluence.page_version(page_id)
        if page is None:
            raise SystemExit(f"docmem scan-confluence: no page {page_id}")
        yield page


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="docmem scan-confluence",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--space", action="append", default=[], help="a space key: every current page of it"
    )
    ap.add_argument("--page", action="append", default=[], help="one page id (its current version)")
    ap.add_argument(
        "--target-words", type=int, default=180, help="merge blocks up to this many words"
    )
    ap.add_argument("--max-words", type=int, default=320, help="split blocks longer than this")
    a = ap.parse_args(argv)
    if not a.space and not a.page:
        ap.error("give at least one --space or --page")
    base = confluence.base_url()
    out = sys.stdout
    out.write(json.dumps({"type": "scan_start", "protocol": PROTOCOL}) + "\n")
    uris, checked, n = [], False, 0
    for page in pages(a):
        records = page_records(page, base, a.target_words, a.max_words)
        if not checked and any(r["type"] == "passage" for r in records):
            check_read_back(records)
            checked = True
        for r in records:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
        uris.append(records[0]["uri"])
        n += 1
    # only whole spaces are roots: a page scanned on its own is never pruned around
    roots = [confluence.space_root(base, s) for s in a.space]
    out.write(json.dumps({"type": "scan_end", "roots": roots, "uris": uris}) + "\n")
    log(
        f"docmem scan-confluence: {n} pages from {len(a.space)} spaces and {len(a.page)} single pages"
    )


if __name__ == "__main__":
    main()
