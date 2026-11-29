"""Confluence storage format (the XHTML Confluence stores a page version as) to markdown and its links.

``to_markdown_with_links(title, storage)`` is deterministic: docmem.sources.read_span fetches the same page
version again and slices the indexed byte ranges out of this function's output, so a change to the output
is a new EXTRACTOR name, never an edit of this one.

What becomes what:

- ``h1``..``h6`` -> ``##``..``######`` (the page title is the one ``#``); paragraphs and other blocks are
  separated by a blank line.
- list items -> ``- `` lines, indented two spaces per level; tasks the same.
- table rows -> one line each, cells joined by `` | ``.
- the code and noformat macros -> a fenced block of their text; other macros -> their rich-text body (their
  parameters are dropped).
- ``ac:link`` to a page -> its link text (or the page title) and a link record ``{"kind": "confluence",
  "target": "<space key>:<title>"}``; the space key is "" for a page of the same space. ``a href`` and
  ``ri:url`` -> their text and a ``{"kind": "url"}`` record. Images, attachments' file names, user mentions
  and emoticons are dropped.

Link records carry the byte offset and length of their anchor text in the markdown, as docmem.links does.
"""

import html
import re
from html.parser import HTMLParser

EXTRACTOR = "confluence/1"

_BLOCKS = {
    "p",
    "div",
    "blockquote",
    "section",
    "pre",
    "ac:layout",
    "ac:layout-section",
    "ac:layout-cell",
    "ac:rich-text-body",
    "ac:task-body",
}  # inside a table row a block is a space; in a list, a line
_SKIP = {
    "ac:parameter",
    "ac:image",
    "ac:emoticon",
    "ac:task-status",
    "ac:task-id",
    "ac:placeholder",
    "style",
    "script",
    "ri:user",
    "ac:adf-fallback",
}
_CODE_MACROS = {"code", "noformat"}
# CDATA is turned into this element before parsing: HTMLParser's own CDATA handling differs between Python
# releases, and the output must be the same bytes on every one.
_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_CDATA_TAG = "docmem-cdata"


class _Writer(HTMLParser):
    def __init__(self, title: str):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.nbytes = 0
        self.pending_space = False
        self.skip = 0
        self.lists = 0
        self.cells: list[int] = []  # cells written in each open table row
        self.macros: list[str] = []  # names of the open structured macros
        self.links: list[dict] = []  # open anchors
        self.out_links: list[dict] = []
        self.cdata: list[str] | None = None  # the text of an open CDATA section
        self.fresh_item = False  # a list marker was just written, with no text after it yet
        self._emit(f"# {title}")
        self._block()

    # ------------------------------------------------------------------ output

    def _emit(self, s: str) -> None:
        self.parts.append(s)
        self.nbytes += len(s.encode("utf-8"))

    def _tail(self) -> str:
        return self.parts[-1] if self.parts else ""

    def _at_line_start(self) -> bool:
        return not self.parts or self._tail().endswith("\n")

    def _text(self, s: str) -> None:
        """Inline text: whitespace runs become one space, none at a line start."""
        s = s.replace("\xa0", " ")
        if not s:
            return
        words = s.split()
        if not words:
            self.pending_space = True
            return
        if s[0].isspace():
            self.pending_space = True
        if self.pending_space and not self._at_line_start() and not self._tail().endswith(" "):
            self._emit(" ")
        self.pending_space = False
        for link in self.links:
            if link["start"] is None:
                link["start"] = self.nbytes
        self.fresh_item = False
        self._emit(" ".join(words))
        if s[-1].isspace():
            self.pending_space = True

    def _line(self) -> None:
        if not self._at_line_start():
            self._emit("\n")
        self.pending_space = False

    def _block(self) -> None:
        if not self.parts:
            return
        if self.cells:  # within a table row: cells and their paragraphs stay on the row's line
            self.pending_space = True
            return
        if (
            self.lists
        ):  # within a list: a paragraph of an item is a new line, the item's first one none
            if not self.fresh_item:
                self._line()
            return
        self._line()
        if not "".join(self.parts[-2:]).endswith("\n\n"):
            self._emit("\n")

    def _raw_block(self, text: str) -> None:
        self._line()
        if not self.lists and not self.cells and not "".join(self.parts[-2:]).endswith("\n\n"):
            self._emit("\n")
        self._emit("```\n" + text.strip("\n") + "\n```")
        self.fresh_item = False
        self._block()

    # ------------------------------------------------------------------ parser events

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == _CDATA_TAG:
            self.cdata = []
            return
        if self.skip:
            if tag in _SKIP:
                self.skip += 1
            return
        if tag in _SKIP:
            self.skip = 1
            return
        if tag == "ac:structured-macro":
            self.macros.append(a.get("ac:name", ""))
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._block()
            self._emit("#" * min(int(tag[1]) + 1, 6) + " ")
        elif tag in _BLOCKS:
            self._block()
        elif tag == "br":
            self._line()
        elif tag == "hr":
            self._block()
            self._emit("---")
            self._block()
        elif tag in ("ul", "ol", "ac:task-list"):
            if not self.lists:
                self._block()
            self.lists += 1
        elif tag in ("li", "ac:task"):
            self._line()
            self._emit("  " * (self.lists - 1) + "- ")
            self.fresh_item = True
        elif tag == "table":
            self._block()
        elif tag == "tr":
            self._line()
            self.cells.append(0)
        elif tag in ("td", "th"):
            if self.cells:
                if self.cells[-1]:
                    self._emit(" | ")
                    self.pending_space = False
                self.cells[-1] += 1
        elif tag == "a":
            href = a.get("href") or ""
            self.links.append(
                {"start": None, "kind": "url" if href else None, "target": href, "fallback": ""}
            )
        elif tag == "ac:link":
            self.links.append({"start": None, "kind": None, "target": "", "fallback": ""})
        elif tag == "ri:page" and self.links:
            title = a.get("ri:content-title") or ""
            self.links[-1].update(
                kind="confluence", target=f"{a.get('ri:space-key') or ''}:{title}", fallback=title
            )
        elif tag == "ri:url" and self.links:
            self.links[-1].update(
                kind="url", target=a.get("ri:value") or "", fallback=a.get("ri:value") or ""
            )
        elif tag == "ri:attachment" and self.links:
            self.links[-1]["fallback"] = a.get("ri:filename") or ""

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in ("br", "hr", "ri:page", "ri:url", "ri:attachment") and tag not in _SKIP:
            self.handle_endtag(tag)
        elif tag in _SKIP and self.skip:
            self.skip -= 1

    def handle_endtag(self, tag):
        if tag == _CDATA_TAG:
            text, self.cdata = "".join(self.cdata or []), None
            self._cdata(text)
            return
        if self.skip:
            if tag in _SKIP:
                self.skip -= 1
            return
        if tag == "ac:structured-macro":
            if self.macros:
                self.macros.pop()
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6") or tag in _BLOCKS or tag == "table":
            self._block()
        elif tag in ("ul", "ol", "ac:task-list"):
            self.lists = max(0, self.lists - 1)
            if not self.lists:
                self._block()
        elif tag in ("li", "ac:task"):
            self._line()
        elif tag == "tr":
            self._line()
            if self.cells:
                self.cells.pop()
        elif tag in ("a", "ac:link") and self.links:
            link = self.links.pop()
            if link["start"] is None and link["fallback"]:
                self.links.append(link)  # the fallback text is the anchor
                self._text(link["fallback"])
                self.links.pop()
            if link["start"] is not None and link["kind"] and link["target"]:
                self.out_links.append(
                    {
                        "offset": link["start"],
                        "length": self.nbytes - link["start"],
                        "anchor": "",
                        "target": link["target"],
                        "kind": link["kind"],
                        "fragment": "",
                    }
                )

    def handle_data(self, data):
        if self.cdata is not None:
            self.cdata.append(data)
        elif not self.skip:
            self._text(data)

    def _cdata(self, text: str) -> None:
        """A CDATA section: a code macro's text (kept as it is) or a plain-text link body."""
        if self.skip:
            return
        if self.macros and self.macros[-1] in _CODE_MACROS and not self.links:
            self._raw_block(text)
        else:
            self._text(text)

    def result(self) -> tuple[str, list[dict]]:
        md = "".join(self.parts).rstrip("\n") + "\n"
        data = md.encode("utf-8")
        for link in self.out_links:
            link["anchor"] = data[link["offset"] : link["offset"] + link["length"]].decode(
                "utf-8", "replace"
            )
        return md, self.out_links


def to_markdown_with_links(title: str, storage: str) -> tuple[str, list[dict]]:
    """(markdown, links) of one page version's storage-format body."""
    w = _Writer(title)
    w.feed(
        _CDATA.sub(
            lambda m: f"<{_CDATA_TAG}>{html.escape(m.group(1), quote=False)}</{_CDATA_TAG}>",
            storage,
        )
    )
    w.close()
    return w.result()
