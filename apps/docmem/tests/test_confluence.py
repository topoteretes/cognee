"""scan-confluence and Confluence read-back against a local stand-in for the v1 content API: the extractor,
the stream, pinned versions, labels and links, the read-back check, and where the token is sent."""

import io
import json
import threading
import urllib.parse
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from docmem import confluence, scan_confluence, sources
from docmem.extract import confluence as extract

TOKEN = "pat-123"


def storage(n: int) -> str:
    return (
        f"<h1>Overview</h1><p>Version {n} of the retry budget page. See "
        '<ac:link><ri:page ri:content-title="Deploys" /></ac:link> and '
        '<ac:link><ri:page ri:space-key="OPS" ri:content-title="On-call" />'
        "<ac:plain-text-link-body><![CDATA[the rota]]></ac:plain-text-link-body></ac:link>.</p>"
        '<ac:structured-macro ac:name="code"><ac:plain-text-body><![CDATA[if a > b:\n    retry()]]>'
        "</ac:plain-text-body></ac:structured-macro>"
    )


class Site:
    """Pages of space ENG: {id: {version: (title, storage)}}; the newest version is current."""

    def __init__(self):
        self.pages = {
            "101": {1: ("Retry Budget", storage(1))},
            "102": {3: ("Deploys", "<p>Deploys happen on <strong>Tuesdays</strong>.</p>")},
            "103": {1: ("Empty", "")},
        }
        self.labels = {"101": ["sre", "budgets"]}
        self.requests = []

    def content(self, base, page_id, version):
        title, body = self.pages[page_id][version]
        return {
            "id": page_id,
            "type": "page",
            "title": title,
            "space": {"key": "ENG"},
            "version": {"number": version, "when": "2026-11-20T10:00:00.000+0200"},
            "body": {"storage": {"value": body, "representation": "storage"}},
            "metadata": {
                "labels": {"results": [{"name": n} for n in self.labels.get(page_id, [])]}
            },
            "_links": {"webui": f"/display/ENG/{urllib.parse.quote(title)}"},
        }


@pytest.fixture
def site(monkeypatch):
    s = Site()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            s.requests.append((self.path, self.headers.get("Authorization")))
            if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                return self.reply(401, {"message": "unauthorized"})
            url = urllib.parse.urlsplit(self.path)
            q = dict(urllib.parse.parse_qsl(url.query))
            if url.path == "/rest/api/content":
                if q.get("spaceKey") != "ENG":
                    return self.reply(404, {})
                ids = sorted(s.pages)
                start, limit = int(q.get("start", 0)), 2  # two per response: paging is exercised
                results = [s.content(base, i, max(s.pages[i])) for i in ids[start : start + limit]]
                links = {}
                if start + limit < len(ids):
                    links["next"] = "/rest/api/content?" + urllib.parse.urlencode(
                        {**q, "start": start + limit}
                    )
                return self.reply(200, {"results": results, "_links": links})
            if url.path.startswith("/rest/api/content/"):
                page_id = url.path.rsplit("/", 1)[1]
                versions = s.pages.get(page_id) or {}
                version = (
                    int(q["version"])
                    if q.get("status") == "historical"
                    else max(versions, default=0)
                )
                if version not in versions:
                    return self.reply(404, {})
                return self.reply(200, s.content(base, page_id, version))
            self.reply(404, {})

        def reply(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("DOCMEM_CONFLUENCE_URL", base)
    monkeypatch.setenv("DOCMEM_CONFLUENCE_TOKEN", TOKEN)
    monkeypatch.delenv("DOCMEM_CONFLUENCE_USER", raising=False)
    monkeypatch.setattr(sources, "TRIES", 1)
    sources._confluence_markdown.cache_clear()
    s.base = base
    yield s
    server.shutdown()


def scan(*argv) -> list[dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        scan_confluence.main(list(argv))
    return [json.loads(line) for line in buf.getvalue().splitlines()]


# ---- the extractor ----------------------------------------------------------------------------------


def test_extractor_markdown_and_link_offsets():
    md, links = extract.to_markdown_with_links("Retry Budget", storage(1))
    assert md.startswith(
        "# Retry Budget\n\n## Overview\n\nVersion 1 of the retry budget page. See Deploys and the rota."
    )
    assert "```\nif a > b:\n    retry()\n```" in md
    data = md.encode()
    assert [(ln["kind"], ln["target"], ln["anchor"]) for ln in links] == [
        ("confluence", ":Deploys", "Deploys"),
        ("confluence", "OPS:On-call", "the rota"),
    ]
    assert all(
        data[ln["offset"] : ln["offset"] + ln["length"]].decode() == ln["anchor"] for ln in links
    )
    assert extract.to_markdown_with_links("Retry Budget", storage(1)) == (md, links)


def test_extractor_keeps_list_items_and_table_rows_on_one_line():
    md, _ = extract.to_markdown_with_links(
        "T",
        "<ul><li><p>one</p></li><li><p>two</p><ul><li><p>deep</p></li></ul></li></ul>"
        "<table><tr><th><p>A</p></th><th><p>B</p></th></tr><tr><td><p>1</p><p>x</p></td><td>2</td></tr></table>",
    )
    assert md == "# T\n\n- one\n- two\n  - deep\n\nA | B\n1 x | 2\n"


# ---- the scan ---------------------------------------------------------------------------------------


def test_scan_space_pins_versions_and_keeps_labels_and_links(site):
    recs = scan("--space", "ENG")
    docs = [r for r in recs if r["type"] == "doc"]
    assert [d["uri"] for d in docs] == [
        f"{site.base}/spaces/ENG/pages/{i}?version={v}"
        for i, v in (("101", 1), ("102", 3), ("103", 1))
    ]
    d101 = docs[0]
    assert (
        d101["extractor"] == "confluence/1"
        and d101["space"] == "ENG"
        and d101["url"].endswith("Retry%20Budget")
    )
    links = [r for r in recs if r["type"] == "link" and r["uri"] == d101["uri"]]
    assert {(ln["kind"], ln["target"]) for ln in links} == {
        ("confluence", "ENG:Deploys"),
        ("confluence", "OPS:On-call"),
        ("category", "sre"),
        ("category", "budgets"),
    }
    assert recs[-1] == {
        "type": "scan_end",
        "roots": [f"{site.base}/spaces/ENG/"],
        "uris": [d["uri"] for d in docs],
    }
    # the read-back check fetched one historical version, with the token
    assert any("status=historical" in p and auth == f"Bearer {TOKEN}" for p, auth in site.requests)


def test_passages_are_read_back_from_their_version_after_the_page_changed(site):
    recs = scan("--page", "101")
    doc = recs[1]
    passage = next(r for r in recs if r["type"] == "passage")
    site.pages["101"][2] = (
        "Retry Budget",
        storage(2),
    )  # a newer version: the indexed one still reads
    sources._confluence_markdown.cache_clear()
    args = {"extractor": doc["extractor"], "doc_sha256": doc["sha256"], "title": doc["title"]}
    assert sources.read_span(
        doc["uri"], passage["offset"], passage["length"], passage["sha256"], **args
    ) == (passage["text"], "ok")
    del site.pages["101"][1]  # the version is gone
    sources._confluence_markdown.cache_clear()
    assert sources.read_span(
        doc["uri"], passage["offset"], passage["length"], passage["sha256"], **args
    ) == ("", "missing")


def test_a_site_that_serves_other_text_stops_the_scan(site, monkeypatch):
    real = confluence.page_version

    def wrong(page_id, version=None):
        page = real(page_id, version)
        if version is not None:
            page["storage"] = "<p>something else</p>"
        return page

    monkeypatch.setattr(confluence, "page_version", wrong)
    with pytest.raises(SystemExit, match="does not serve page versions"):
        scan("--page", "101")


def test_a_refused_token_names_the_setting(site, monkeypatch):
    monkeypatch.setenv("DOCMEM_CONFLUENCE_TOKEN", "wrong")
    with pytest.raises(SystemExit, match="HTTP 401.*DOCMEM_CONFLUENCE_TOKEN"):
        scan("--space", "ENG")


def test_the_token_is_sent_only_to_the_configured_site(site):
    uri = "https://elsewhere.example/spaces/ENG/pages/101?version=1"
    with pytest.raises(SystemExit, match="DOCMEM_CONFLUENCE_URL"):
        sources.read_span(uri, 0, 10, extractor="confluence/1", title="Retry Budget")
    assert not any("elsewhere" in p for p, _ in site.requests)


def test_cloud_basic_auth_when_a_user_is_set(site, monkeypatch):
    monkeypatch.setenv("DOCMEM_CONFLUENCE_USER", "me@example.com")
    assert confluence._headers(site.base + "/rest/api/content")["Authorization"].startswith(
        "Basic "
    )
