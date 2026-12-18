"""An ``@cognee`` answer in Slack's Block Kit: its text, its sources and its rating buttons.

The LLM writes Markdown and Slack reads mrkdwn, so every answer goes through one renderer
(``to_mrkdwn``, and ``to_plain`` for the notification text). The answer is the thread reply
under the question: its paragraphs, one numbered "Sources · N" line per fact, a line saying
what it read, and 👍 / 👎. ``mention.ask`` posts it; the host decides which search results
answered (``SlackHost.search``).
"""

import re
from datetime import date, datetime, timezone
from typing import Any

from cognee_connector_slack.app.host import Answer
from cognee_connector_slack.source import split_title

# Referenced by interactive.py; 👍 and 👎 on the 1..5 scale feedback uses.
RATE_UP_ACTION_ID = "cognee_answer_up"
RATE_DOWN_ACTION_ID = "cognee_answer_down"
RATINGS = {RATE_UP_ACTION_ID: 5, RATE_DOWN_ACTION_ID: 1}


def _escaped(text: str) -> str:
    """``text`` shown as written: Slack's control sequences (``<!channel>``, a disguised
    ``<url|label>`` link, a mention) become plain characters (G48)."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _linkable(url: str) -> bool:
    """Only an https URL becomes a link. Slack's link syntax is ``<url|label>``: a URL
    carrying a space, ``<``, ``>`` or ``|`` (escaped or not) would close it early (G79)."""
    return url.startswith("https://") and not any(
        mark in url for mark in (" ", "<", ">", "|", "&lt;", "&gt;")
    )


# -- Markdown to mrkdwn --------------------------------------------------------------------

_ANSWER_HEADING = re.compile(r"\A\s*#{1,6}[ \t]*answer[ \t]*:?[ \t]*(?:\n+|\Z)", re.IGNORECASE)
_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]+`", re.DOTALL)
_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_BULLET = re.compile(r"^([ \t]*)[-*][ \t]+", re.MULTILINE)
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__")
_ITALIC = re.compile(r"(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])")
_STRIKE = re.compile(r"~~(?=\S)(.+?)(?<=\S)~~")
# Stands in for Slack's bold ``*`` until italics are converted, so ``*x*`` from a bold or a
# heading is not read as Markdown italics.
_STRONG = "\x01"
_KEPT = re.compile("\x00(\\d+)\x00")


def to_mrkdwn(markdown: str) -> str:
    """``markdown`` as Slack mrkdwn, escaped like any text Cognee posts (G48).

    A heading becomes a bold line, and a leading one that only says "Answer" goes (the
    answer is already the reply to the question); bold, italics, strikethrough, bullets and
    https links are converted; code is kept as written.
    """
    return _render(markdown, plain=False)


def to_plain(markdown: str) -> str:
    """``markdown`` as plain text for a message's ``text`` (notifications, screen readers):
    the same rules as ``to_mrkdwn``, without any markers. Still escaped."""
    return _render(markdown, plain=True)


def _render(markdown: str, *, plain: bool) -> str:
    kept: list[str] = []

    def keep(text: str) -> str:
        kept.append(text)
        return f"\x00{len(kept) - 1}\x00"

    def code(match: re.Match) -> str:
        text = match.group(0)
        return keep(text.strip("`").strip("\n") if plain else text)

    def link(match: re.Match) -> str:
        label, url = _inline(match.group(1), plain), match.group(2)
        return keep(f"<{url}|{label}>" if _linkable(url) and not plain else label)

    text = _escaped(_ANSWER_HEADING.sub("", markdown, count=1))
    text = _CODE.sub(code, text)
    text = _LINK.sub(link, text)
    text = _HEADING.sub(lambda match: _strong(match.group(1), plain), text)
    text = _BULLET.sub(lambda match: f"{match.group(1)}• ", text)
    text = _inline(text, plain)
    # A kept piece can hold another (a link label with code in it): restore until none.
    while _KEPT.search(text):
        text = _KEPT.sub(lambda match: kept[int(match.group(1))], text)
    return text.strip()


def _strong(text: str, plain: bool) -> str:
    return text if plain else f"{_STRONG}{text}{_STRONG}"


def _inline(text: str, plain: bool) -> str:
    text = _BOLD.sub(lambda match: _strong(match.group(1) or match.group(2), plain), text)
    text = _ITALIC.sub(lambda match: match.group(1) if plain else f"_{match.group(1)}_", text)
    text = _STRIKE.sub(lambda match: match.group(1) if plain else f"~{match.group(1)}~", text)
    return text.replace(_STRONG, "*")


# Slack's Block Kit limits: a text object holds at most 3,000 characters and a context
# block at most 10 elements. Over them Slack refuses the whole message, answer included.
_SLACK_TEXT_LIMIT = 3000
_CONTEXT_ELEMENTS = 10
_SOURCES_LEAD = "Sources · {count}"
_SOURCES_GAP = "   "
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _sources(cited: list[dict[str, Any]]) -> list[str]:
    """The documents one answer read, numbered, in element texts within Slack's limit.

    Read from the payloads of the chunks it read (``cited``): a connector chunk carries its
    document's title (``document_title``), link (``document_url``, a Slack permalink for a
    synced message, SDK-1500) and where it sits (``document_parent``, a channel's ``#name``). Each
    document is named once, in the order the search ranked them (G10), as
    ``1 <link|#channel · author · Nov 12>`` (``_label``). A document without a title is
    left out: its stored file name tells a member nothing. Every source is shown: the
    numbers fill one element after another (G86); only a label that alone would pass
    Slack's limit is shortened.
    """
    entries: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    for chunk_payload in cited:
        title, url = chunk_payload.get("document_title"), chunk_payload.get("document_url")
        if not isinstance(title, str) or not title.strip():
            continue
        key = str(chunk_payload.get("document_id") or title)
        if key in seen:
            continue
        seen.add(key)
        valid_url = url if isinstance(url, str) and _linkable(url) else None
        entries.append(
            (_label(title.strip(), valid_url, chunk_payload.get("document_parent")), valid_url)
        )
    if not entries:
        return []

    lead = _SOURCES_LEAD.format(count=len(entries))
    links = []
    for number, (label, url) in enumerate(entries, 1):
        frame = len(f"{number} <{url}|>") if url else len(f"{number} ")
        fitted = _fitted(label, _SLACK_TEXT_LIMIT - len(lead) - len(_SOURCES_GAP) - frame)
        links.append(f"{number} <{url}|{fitted}>" if url else f"{number} {fitted}")

    elements: list[str] = []
    current = lead
    for link in links:
        joined = f"{current}{_SOURCES_GAP}{link}"
        if len(joined) <= _SLACK_TEXT_LIMIT:
            current = joined
        else:
            elements.append(current)
            current = link
    elements.append(current)
    return elements


def _label(title: str, url: str | None, parent: Any) -> str:
    """Where, who and when for a synced Slack message (``#general · ana · Nov 5``), read
    from its title (``split_title``) and its channel; any other document by its title."""
    parts = split_title(title) if url and "slack.com/archives/" in url else None
    if parts is None:
        return title
    _, author, day = parts
    where = [parent] if isinstance(parent, str) and parent else []
    return " · ".join([*where, author, _day(day)])


def _day(day: date) -> str:
    """``Nov 5``, with the year when it is not this one. Month names are fixed, not the
    process locale's."""
    shown = f"{_MONTHS[day.month - 1]} {day.day}"
    return shown if day.year == datetime.now(timezone.utc).year else f"{shown}, {day.year}"


def _fitted(title: str, room: int) -> str:
    """``title`` escaped, shortened with an ellipsis when escaped it would pass ``room``."""
    label = _escaped(title)
    while len(label) > room and title:
        title = title[: len(title) - (len(label) - room) - 1].rstrip()
        label = _escaped(title) + "…"
    return label


_WHITESPACE = re.compile(r"\s")


def _sections(text: str) -> list[str]:
    """``text`` as consecutive pieces within Slack's text limit, nothing left out.

    Cut at the last whitespace that fits; a run of more characters than the limit without
    any is cut at the limit, never inside an escape such as ``&amp;``.
    """
    pieces = []
    while len(text) > _SLACK_TEXT_LIMIT:
        spaces = [match.start() for match in _WHITESPACE.finditer(text, 1, _SLACK_TEXT_LIMIT + 1)]
        if spaces:
            cut = spaces[-1]
            # Never inside a link (``<url|a label>``): Slack would show both halves raw.
            opened = text.rfind("<", 0, cut)
            if opened > text.rfind(">", 0, cut) and opened > 0:
                cut = opened
        else:
            cut = _SLACK_TEXT_LIMIT
            escape = text.rfind("&", cut - len("&amp;"), cut)
            if escape > 0 and ";" not in text[escape:cut]:
                cut = escape
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    return [*pieces, text] if text else pieces


def format_answer(answers: list[Answer]) -> tuple[str, list[dict[str, Any]]]:
    """Build an ``@cognee`` answer as ``(fallback_text, blocks)`` from the first three
    ``answers``.

    ``blocks`` is each answer rendered as mrkdwn (``to_mrkdwn``) in as many sections as it
    needs (``_sections``), each followed by the documents it read (``_sources``), with a
    divider between answers. No header: the answer is the reply to the question.
    ``fallback_text`` is the same answers as plain text (``to_plain``).
    """
    shown = [(answer.text, _sources(answer.cited)) for answer in answers[:3]]
    if not shown:
        return "No relevant information found.", []

    blocks: list[dict[str, Any]] = []
    for fact, sources in shown:
        # Slack refuses the whole message over its text limit, so a long answer takes as
        # many sections as it needs (at most 50 blocks a message: about 140,000 characters
        # over three answers before Slack would refuse it).
        blocks += [
            {"type": "section", "text": {"type": "mrkdwn", "text": piece}}
            for piece in _sections(to_mrkdwn(fact))
        ]
        for first in range(0, len(sources), _CONTEXT_ELEMENTS):
            texts = sources[first : first + _CONTEXT_ELEMENTS]
            blocks.append(
                {"type": "context", "elements": [{"type": "mrkdwn", "text": t} for t in texts]}
            )
        blocks.append({"type": "divider"})
    blocks.pop()  # no trailing divider after the last answer
    return "\n\n".join(to_plain(fact) for fact, _ in shown), blocks


def finish_answer(
    blocks: list[dict[str, Any]], *, footer: str, rating_ref: str | None
) -> list[dict[str, Any]]:
    """``blocks`` with the line saying what the answer read, and 👍 / 👎 when the answer
    could be kept for rating (``rating_ref``, the answer's id from ``record_answer``)."""
    finished = [*blocks, {"type": "context", "elements": [{"type": "mrkdwn", "text": footer}]}]
    if rating_ref is None:
        return finished
    buttons = [
        {
            "type": "button",
            "text": {"type": "plain_text", "text": emoji, "emoji": True},
            "action_id": action_id,
            "value": rating_ref,
        }
        for emoji, action_id in (("👍", RATE_UP_ACTION_ID), ("👎", RATE_DOWN_ACTION_ID))
    ]
    return [*finished, {"type": "actions", "elements": buttons}]
