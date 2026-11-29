"""scan-mediawiki and MediaWiki read-back against a local stand-in for api.php: selection by title, category
(with subcategories and paging) and links, pinned revisions, read-back through the API, maxlag retries, and
the bot-password login of a private wiki."""

import io
import json
import threading
import urllib.parse
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from docmem import mediawiki, scan_mediawiki, sources

APOLLO_11 = (
    "'''Apollo 11''' was the first crewed Moon landing, by [[Neil Armstrong]] and [[Buzz Aldrin]].\n\n"
    "== Launch ==\nIt launched on a [[Saturn V]].\n\n[[Category:Crewed Apollo missions]]\n"
)
APOLLO_12 = (
    "'''Apollo 12''' landed near [[Surveyor 3]].\n\n== Crew ==\n[[Pete Conrad]] commanded.\n"
)


class Wiki:
    def __init__(self):
        self.revs = {
            101: ("Apollo 11", APOLLO_11),
            201: ("Apollo 12", APOLLO_12),
            301: (
                "Apollo program",
                "The '''Apollo program''' flew [[Apollo 11]] and [[Apollo 12]].",
            ),
        }
        self.latest = {"Apollo 11": 101, "Apollo 12": 201, "Apollo program": 301}
        self.ids = {"Apollo 11": 11, "Apollo 12": 12, "Apollo program": 1}
        self.redirects = {"Apollo XI": "Apollo 11"}
        self.cats = {
            "Category:Apollo program missions": [(14, "Category:Crewed Apollo missions")],
            "Category:Crewed Apollo missions": [(0, "Apollo 11"), (0, "Apollo 12")],
        }
        self.private = False
        self.maxlag_once = False
        self.requests = []


@pytest.fixture
def wiki(monkeypatch):
    w = Wiki()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            self.answer(dict(urllib.parse.parse_qsl(body)))

        def do_GET(self):
            self.answer(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query)))

        def answer(self, q):
            w.requests.append((q, self.headers.get("Cookie")))
            logged_in = "session=ok" in (self.headers.get("Cookie") or "")
            if w.maxlag_once:
                w.maxlag_once = False
                return self.reply({"error": {"code": "maxlag", "info": "Waiting for a replica"}})
            if q.get("meta") == "tokens":
                return self.reply({"query": {"tokens": {"logintoken": "tok+\\"}}}, cookie="pre=1")
            if q.get("action") == "login":
                ok = (
                    q.get("lgname") == "bot@docmem"
                    and q.get("lgpassword") == "secret"
                    and q.get("lgtoken") == "tok+\\"
                )
                return self.reply(
                    {"login": {"result": "Success" if ok else "Failed", "reason": "bad password"}},
                    cookie="session=ok" if ok else None,
                )
            if w.private and not logged_in:
                return self.reply(
                    {"error": {"code": "readapidenied", "info": "You need read permission"}}
                )
            if q.get("meta") == "siteinfo":
                return self.reply(
                    {
                        "query": {
                            "general": {
                                "server": f"http://127.0.0.1:{port}",
                                "articlepath": "/wiki/$1",
                                "script": "/w/index.php",
                            }
                        }
                    }
                )
            if q.get("list") == "categorymembers":
                members = w.cats.get(q["cmtitle"], [])
                start = int(q.get("cmcontinue", 0))
                out = {
                    "query": {
                        "categorymembers": [
                            {"ns": ns, "title": t} for ns, t in members[start : start + 1]
                        ]
                    }
                }
                if start + 1 < len(members):  # one member per answer: continuation is exercised
                    out["continue"] = {"cmcontinue": str(start + 1), "continue": "-||"}
                return self.reply(out)
            if q.get("prop") == "links":
                title = w.redirects.get(q["titles"], q["titles"])
                if title not in w.latest:
                    return self.reply({"query": {"pages": [{"title": title, "missing": True}]}})
                text = w.revs[w.latest[title]][1]
                links = sorted(
                    {
                        ln.split("|")[0]
                        for ln in text.split("[[")[1:]
                        for ln in [ln.split("]]")[0]]
                        if not ln.startswith("Category:")
                    }
                )
                return self.reply(
                    {
                        "query": {
                            "pages": [
                                {"title": title, "links": [{"ns": 0, "title": t} for t in links]}
                            ]
                        }
                    }
                )
            if q.get("prop") == "revisions" and "revids" in q:
                rid = int(q["revids"])
                if rid not in w.revs:
                    return self.reply(
                        {"query": {"badrevids": {str(rid): {"revid": rid, "missing": True}}}}
                    )
                return self.reply(
                    {
                        "query": {
                            "pages": [
                                {"revisions": [{"slots": {"main": {"content": w.revs[rid][1]}}}]}
                            ]
                        }
                    }
                )
            if q.get("prop") == "revisions":
                pages = []
                for t in q["titles"].split("|"):
                    t = w.redirects.get(t, t)
                    if t not in w.latest:
                        pages.append({"title": t, "missing": True})
                        continue
                    rid = w.latest[t]
                    pages.append(
                        {
                            "pageid": w.ids[t],
                            "ns": 0,
                            "title": t,
                            "revisions": [
                                {
                                    "revid": rid,
                                    "timestamp": "2026-11-01T12:00:00Z",
                                    "slots": {"main": {"content": w.revs[rid][1]}},
                                }
                            ],
                        }
                    )
                return self.reply({"query": {"pages": pages}})
            self.reply({"error": {"code": "badquery", "info": str(q)}})

        def reply(self, obj, cookie=None):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if cookie:
                self.send_header("Set-Cookie", cookie + "; Path=/")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    w.api = f"http://127.0.0.1:{port}/w/api.php"
    w.index = f"http://127.0.0.1:{port}/w/index.php"
    for k in ("DOCMEM_MEDIAWIKI_API", "DOCMEM_MEDIAWIKI_USER", "DOCMEM_MEDIAWIKI_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sources, "TRIES", 3)
    monkeypatch.setattr(mediawiki.time, "sleep", lambda s: None)
    sources._mediawiki_markdown.cache_clear()
    sources._mediawiki_site.cache_clear()
    yield w
    server.shutdown()


def scan(*argv) -> list[dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        scan_mediawiki.main(list(argv))
    return [json.loads(line) for line in buf.getvalue().splitlines()]


def test_selects_by_title_category_and_links_and_pins_revisions(wiki):
    recs = scan(
        "--api",
        wiki.api,
        "--title",
        "Apollo program",
        "--category",
        "Apollo program missions",
        "--depth",
        "1",
        "--links-of",
        "Apollo program",
        "--title",
        "Apollo XI",
    )
    docs = [r for r in recs if r["type"] == "doc"]
    assert [(d["title"], d["uri"]) for d in docs] == [
        ("Apollo program", f"{wiki.index}?oldid=301"),
        ("Apollo 11", f"{wiki.index}?oldid=101"),
        ("Apollo 12", f"{wiki.index}?oldid=201"),
    ]  # the redirect and the repeats are one page each
    a11 = docs[1]
    assert a11["extractor"] == "wikiplain/2" and a11["url"].endswith("/wiki/Apollo_11")
    links = {
        (r["kind"], r["target"]) for r in recs if r["type"] == "link" and r["uri"] == a11["uri"]
    }
    assert {
        ("wiki", "Neil Armstrong"),
        ("wiki", "Saturn V"),
        ("category", "Crewed Apollo missions"),
    } <= links
    assert recs[-1]["roots"] == [f"http://127.0.0.1:{wiki.api.split(':')[2].split('/')[0]}/"]
    assert any("revids" in q for q, _ in wiki.requests)  # the read-back check went through the API


def test_passages_read_back_from_their_revision_after_an_edit(wiki):
    recs = scan("--api", wiki.api, "--title", "Apollo 11")
    doc, passage = recs[1], next(r for r in recs if r["type"] == "passage")
    wiki.revs[102] = ("Apollo 11", APOLLO_11.replace("first", "first ever"))
    wiki.latest["Apollo 11"] = 102  # a newer revision: the indexed one still reads
    args = {"extractor": doc["extractor"], "doc_sha256": doc["sha256"], "title": doc["title"]}
    assert sources.read_span(
        doc["uri"], passage["offset"], passage["length"], passage["sha256"], **args
    ) == (passage["text"], "ok")
    del wiki.revs[101]
    sources._mediawiki_markdown.cache_clear()
    assert sources.read_span(
        doc["uri"], passage["offset"], passage["length"], passage["sha256"], **args
    ) == ("", "missing")


def test_maxlag_is_waited_out(wiki):
    wiki.maxlag_once = True
    assert [
        r["title"] for r in scan("--api", wiki.api, "--title", "Apollo 12") if r["type"] == "doc"
    ] == ["Apollo 12"]


def test_a_missing_category_is_an_error_not_an_empty_scan(wiki):
    with pytest.raises(SystemExit, match="no members"):
        scan("--api", wiki.api, "--category", "Apolo program missions")


def test_private_wiki_logs_in_with_a_bot_password(wiki, monkeypatch):
    wiki.private = True
    with pytest.raises(SystemExit, match="readapidenied"):
        scan("--api", wiki.api, "--title", "Apollo 11")
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_API", wiki.api)
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_USER", "bot@docmem")
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_PASSWORD", "secret")
    docs = [r for r in scan("--api", wiki.api, "--title", "Apollo 11") if r["type"] == "doc"]
    assert [d["title"] for d in docs] == ["Apollo 11"]


def test_credentials_go_only_to_the_configured_wiki(wiki, monkeypatch):
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_API", "https://wiki.corp.example/w/api.php")
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_USER", "bot@docmem")
    monkeypatch.setenv("DOCMEM_MEDIAWIKI_PASSWORD", "secret")
    scan("--api", wiki.api, "--title", "Apollo 12")
    assert not any(q.get("action") == "login" or "lgpassword" in q for q, _ in wiki.requests)
