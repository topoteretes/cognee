"""Date hints for graph extraction, and absolute-date normalization.

Each chunk gets two lists for the graph prompt, and the LLM does the dating:
date hints, the chunk's date-like phrases as written ("27 April", "six weeks
later"), in the document's language and never resolved; and year context, the
last years (numbers from 1000 to 2999) earlier in the document with the text around them, so
a date without a year can take one that fits. Nothing here reads the clock, and
the chunk text itself is never modified.

``normalize_absolute_date`` is the other half: it turns a date the LLM left
in prose ("23 March 1947") into the normalized shape ``timestamp_from_text``
accepts, at the precision the expression states.
"""

import functools
import re
from collections import deque
from dataclasses import dataclass, replace

from dateparser.data import language_order
from dateparser.date import DateDataParser
from dateparser.languages.loader import default_loader
from dateparser.search import search_dates

from cognee.tasks.translation.config import get_translation_config
from cognee.tasks.translation.detect_language import detect_language
from cognee.tasks.translation.exceptions import LanguageDetectionError

# A year: a four-digit number from 1000 to 2999, or a quantity that looks like one.
# Ports, ids and token counts outside that range (8080, 4096) are not years.
_STATED_YEAR = re.compile(r"\b[12]\d{3}\b")
_SETTINGS = {
    "RETURN_AS_TIMEZONE_AWARE": True,
    "RETURN_TIME_AS_PERIOD": True,
    "TIMEZONE": "UTC",
    "TO_TIMEZONE": "UTC",
}
# Absolute dates only: "four weeks later" must not resolve against today, and
# "March" alone must not inherit the current year.
_ABSOLUTE_SETTINGS = {
    "PARSERS": ["absolute-time"],
    "REQUIRE_PARTS": ["year"],
    "PREFER_DAY_OF_MONTH": "first",
    "RETURN_TIME_AS_PERIOD": True,
}
_FORMATS = {"time": "%Y-%m-%d %H:%M:%S", "day": "%Y-%m-%d", "month": "%Y-%m", "year": "%Y"}
# langdetect codes that dateparser names differently; every other langdetect code is
# also a dateparser language code.
_DATEPARSER_LANGUAGES = {"zh-cn": "zh-Hans", "zh-tw": "zh-Hant", "no": "nb"}
# dateparser's locale keys whose words mark a possible relative date ("six weeks later").
_UNIT_KEYS = ("hour", "day", "week", "month", "year")
# Time words dateparser's data lacks (parts of the day, seasons, "fortnight"), per
# language. "fall" is left out (usually the verb); "nights" is the one plural that dates
# things ("two nights later").
_EXTRA_UNIT_WORDS = {
    "en": ("morning", "afternoon", "evening", "night", "nights", "fortnight")
    + ("spring", "summer", "autumn", "winter"),
}
_UNIT_CONTEXT_WORDS = 4  # words kept on each side of a time-unit word
_YEAR_MENTIONS = 5  # the last years (``_STATED_YEAR``) before a chunk that its prompt shows
_SNIPPET_CHARS = 150  # text kept on each side of such a number
# dateparser's locale keys for the month names, short forms and inflections included.
_MONTH_KEYS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)  # fmt: skip
_DAY_AND_MONTH = r"(?<![\d./])\d{1,2}[./]\d{1,2}(?![\d/])"  # 11/04, 11.04, 11.04.
_CLOCK_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")  # 14:30, 9:05


@dataclass(frozen=True)
class TemporalHints:
    """A chunk's date material for the graph prompt.

    ``date_hints`` are the chunk's date-like phrases as written, never resolved;
    ``year_context`` lists the last years (1000 to 2999) earlier in the document, each
    with the text around it. ``chunks_to_redate`` compares them after an edit.
    """

    date_hints: tuple[str, ...] = ()
    year_context: tuple[str, ...] = ()


@dataclass(frozen=True)
class RedatingChunk:
    """One chunk of an edited document, in final order, as re-dating sees it.

    ``old_hints`` is None for a fresh chunk, which is extracted anyway.
    ``timestamp_years`` are the years of a surviving chunk's stored Timestamps,
    read only for chunks whose context years changed.
    """

    text: str
    new_hints: TemporalHints
    old_hints: TemporalHints | None = None
    timestamp_years: frozenset[str] = frozenset()


def chunks_to_redate(chunks: list[RedatingChunk], language: str | None) -> set[int]:
    """Positions of surviving chunks that must be extracted again after an edit.

    A chunk whose own hints changed (the document's language changed) always is.
    Otherwise only a changed year in its context can change its dates: one that
    left counts if a stored Timestamp shows the chunk used it, one that entered if
    the chunk has a date that could take it (see ``_reached_by_added_years``).
    """
    surviving = [i for i, chunk in enumerate(chunks) if chunk.old_hints is not None]
    own_changed = {
        i for i in surviving if chunks[i].old_hints.date_hints != chunks[i].new_hints.date_hints
    }
    return (
        own_changed
        | _dated_from_lost_years(chunks, surviving)
        | _reached_by_added_years(chunks, language)
    )


def timestamp_years(timestamp_strs: list[str]) -> frozenset[str]:
    """The years of stored Timestamps ("1805-12-02", both ends of "1803/1815")."""
    return frozenset(year for value in timestamp_strs for year in _STATED_YEAR.findall(value))


def context_year_changes(old: TemporalHints, new: TemporalHints) -> tuple[set[str], set[str]]:
    """The years that left and that entered a chunk's year context, text around them aside."""
    old_years, new_years = _years_in_context(old), _years_in_context(new)
    return old_years - new_years, new_years - old_years


def _years_in_context(hints: TemporalHints) -> set[str]:
    """The years of a chunk's year context, without the text around them."""
    return {_snippet_year(snippet) for snippet in hints.year_context}


def _dated_from_lost_years(chunks: list[RedatingChunk], surviving: list[int]) -> set[int]:
    """Surviving chunks with a Timestamp in a year that left their context.

    A chunk that states that year itself took it from its own text, which did not change.
    """
    redate = set()
    for i in surviving:
        lost, _added = context_year_changes(chunks[i].old_hints, chunks[i].new_hints)
        used = (lost & chunks[i].timestamp_years) - set(_STATED_YEAR.findall(chunks[i].text))
        if used:
            redate.add(i)
    return redate


def _reached_by_added_years(chunks: list[RedatingChunk], language: str | None) -> set[int]:
    """Surviving chunks whose dates a year that entered their context can change.

    Without a usable language the chunks have no date hints, so nothing can take it.
    """
    if language is None:
        return set()
    added = set()
    for chunk in chunks:
        if chunk.old_hints is not None:
            added |= context_year_changes(chunk.old_hints, chunk.new_hints)[1]
    redate = set()
    for year in added:
        redate |= _walk_added_year(chunks, year, language)
    return redate


def _walk_added_year(chunks: list[RedatingChunk], year: str, language: str) -> set[int]:
    """The surviving chunks after ``year``'s mention that it can date.

    Walks the chunks whose context newly holds the year, in order. A month without
    a year can take it; a relative date or a time can, once a month before it in the
    walk changes (a fresh chunk's dates change anyway). The walk ends at the first
    chunk that states a year, which its dates and the later chunks' take instead, and
    after the first surviving chunk with a Timestamp: a year was available there, so
    later chunks date from it, not from this one.
    """
    redate, month_before = set(), False
    for i, chunk in enumerate(chunks):
        if year not in _years_in_context(chunk.new_hints):
            continue
        if chunk.old_hints is not None and year in _years_in_context(chunk.old_hints):
            continue
        if _STATED_YEAR.search(chunk.text):
            break  # its dates take its own year, and so do the chunks after it
        hints = [hint for hint in chunk.new_hints.date_hints if not _STATED_YEAR.search(hint)]
        names_month = any(names_a_month(hint, language) for hint in hints)
        relative = any(is_relative_or_time(hint, language) for hint in hints)
        if chunk.old_hints is not None and (names_month or (month_before and relative)):
            redate.add(i)
        month_before = month_before or names_month
        if chunk.old_hints is not None and chunk.timestamp_years:
            break
    return redate


@dataclass(frozen=True)
class DocumentHintState:
    """What the next chunk's hints need from the chunks before it, in one document.

    ``language`` is set at the first chunk (``detected`` tells "not yet" from "none
    usable"). Completed snippets are kept in ``snippets``. ``tail`` holds the text
    needed for new or unfinished snippets, with ``pending`` pointing to unfinished years.
    """

    language: str | None = None
    detected: bool = False
    snippets: tuple[str, ...] = ()
    tail: str = ""
    pending: tuple[int, ...] = ()


def document_language(text: str) -> str | None:
    """dateparser's code for the language of ``text``, or None when none is usable.

    None when detection fails (too little text), is less sure than the translation
    confidence threshold, or finds a language dateparser has no data for: the document
    then gets year context but no date hints.
    """
    try:
        detected = detect_language(text)
    except LanguageDetectionError:
        return None
    if detected.confidence < get_translation_config().confidence_threshold:
        return None
    code = _DATEPARSER_LANGUAGES.get(detected.language_code, detected.language_code)
    return code if code in language_order else None


def date_hints(text: str, language: str) -> tuple[str, ...]:
    """The chunk's date-like phrases and time-unit snippets, as written, in text order."""
    located = [(text.find(phrase), phrase) for phrase in date_phrases(text, language)]
    located += time_unit_snippets(text, language)
    ordered = sorted(located, key=lambda item: item[0])
    return tuple(dict.fromkeys(phrase for _, phrase in ordered))


def date_phrases(text: str, language: str) -> list[str]:
    """Every phrase dateparser's search finds in ``text``, unfiltered and unresolved.

    Some are not dates ("May I?"); the prompt tells the model to skip those.
    """
    try:
        matches = search_dates(
            text, languages=[language], settings=_SETTINGS, add_detected_language=False
        )
    except OverflowError:
        # dateparser converts every match to UTC, and "9999-12-31 23:00 EST" lands past
        # datetime.max. The phrases are optional; the chunk is not.
        return []
    return [span.strip() for span, _ in matches or []]


def time_unit_snippets(text: str, language: str) -> list[tuple[int, str]]:
    """(position, snippet) for every time-unit word, with the words around it.

    A time-unit word marks a possible relative date ("six weeks later"), which the
    date search does not find.
    """
    snippets = []
    for match in _time_unit_pattern(language).finditer(text):
        before = text[: match.start()].split()[-_UNIT_CONTEXT_WORDS:]
        after = text[match.end() :].split()[:_UNIT_CONTEXT_WORDS]
        snippets.append((match.start(), " ".join([*before, match.group(), *after])))
    return snippets


@functools.cache
def _time_unit_pattern(language: str) -> re.Pattern:
    """The time-unit words of ``language`` in dateparser's data, plus our own extras.

    Words of three letters or more match as whole words; one- or two-letter
    abbreviations ("h", "d") only right after a number ("3 h"), since alone they are
    ordinary words in many languages.
    """
    info = default_loader.get_locale(language).info
    words = {word for key in _UNIT_KEYS for word in info.get(key, [])}
    words |= set(_EXTRA_UNIT_WORDS.get(language, ()))
    full = "|".join(sorted((re.escape(w) for w in words if len(w) >= 3), key=len, reverse=True))
    short = "|".join(sorted((re.escape(w) for w in words if len(w) < 3), key=len, reverse=True))
    # An empty alternative would match every number, or the empty string everywhere.
    parts = [rf"\b(?:{full})\b"] if full else []
    # Start at the first digit so a failed match does not retry each suffix.
    parts += [rf"(?<!\d)\d+ ?(?:{short})\b"] if short else []
    return re.compile("|".join(parts) or r"(?!)", re.IGNORECASE)


def names_a_month(hint: str, language: str) -> bool:
    """Whether a date hint names a month, with or without a day: "April 11", "11/04".

    Such a date can take its year from the year context. Junk the date search
    returns ("sat by", "We") names none.
    """
    return _month_pattern(language).search(hint) is not None


def is_relative_or_time(hint: str, language: str) -> bool:
    """Whether a date hint is relative ("two days later") or a clock time ("14:30")."""
    return bool(_time_unit_pattern(language).search(hint) or _CLOCK_TIME.search(hint))


@functools.cache
def _month_pattern(language: str) -> re.Pattern:
    """The month names of ``language`` in dateparser's data, or a numeric day and month.

    Case-insensitive, so the verb "may" passes too: it costs at most one re-extraction.
    """
    info = default_loader.get_locale(language).info
    names = {name for key in _MONTH_KEYS for name in info.get(key, [])}
    alternatives = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    parts = [rf"\b(?:{alternatives})\b"] if alternatives else []
    return re.compile("|".join([*parts, _DAY_AND_MONTH]), re.IGNORECASE)


def year_context(state: DocumentHintState, text: str) -> tuple[str, ...]:
    """The remembered year mentions before the chunk ``text``, each with its snippet.

    Unfinished snippets use the start of this chunk for their remaining right context.
    """
    surrounding = state.tail + text[:_SNIPPET_CHARS]
    return (*state.snippets, *(_year_snippet(surrounding, at) for at in state.pending))


def _year_snippet(text: str, at: int) -> str:
    """``- 1815: "…text around the mention…"``, on one line."""
    around = text[max(0, at - _SNIPPET_CHARS) : at + 4 + _SNIPPET_CHARS]
    return f'- {text[at : at + 4]}: "…{" ".join(around.split())}…"'


def _snippet_year(snippet: str) -> str:
    """The year a ``_year_snippet`` line is about: ``- 1815: "…"`` gives ``1815``."""
    return snippet[2:6]


def remember_year_mentions(state: DocumentHintState, text: str) -> DocumentHintState:
    """Scan the new chunk and retain only the recent year context it adds."""
    surrounding = state.tail + text
    # A year can start up to three characters before the boundary.
    scan_from = max(0, len(state.tail) - 3)
    mentions = deque(state.pending, maxlen=_YEAR_MENTIONS)
    mentions.extend(match.start() for match in _STATED_YEAR.finditer(surrounding, scan_from))
    return _store_year_mentions(state, surrounding, mentions)


def _store_year_mentions(
    state: DocumentHintState, text: str, mentions: deque[int]
) -> DocumentHintState:
    """Keep the latest snippets and the text needed to finish any pending ones."""
    complete_through = len(text) - 4 - _SNIPPET_CHARS
    finished = tuple(_year_snippet(text, at) for at in mentions if at <= complete_through)
    pending = tuple(at for at in mentions if at > complete_through)
    snippets = state.snippets + finished
    keep = _YEAR_MENTIONS - len(pending)
    tail = text[-(2 * _SNIPPET_CHARS + 4) :]
    offset = len(text) - len(tail)
    return replace(
        state,
        snippets=snippets[-keep:] if keep else (),
        tail=tail,
        pending=tuple(at - offset for at in pending),
    )


def _format_date(value, period: str) -> str:
    return value.strftime(_FORMATS.get(period, "%Y-%m-%d"))


def normalize_absolute_date(text: str) -> str | None:
    """Normalize a date expression to the shapes ``timestamp_from_text`` accepts.

    "23 March 1947" becomes "1947-03-23" and "March 1947" becomes "1947-03":
    the output precision follows dateparser's own period detection, so a month
    name never fabricates a day. Relative or year-less expressions return None.
    The year must be written as four digits: dateparser would otherwise read
    the day in "July 24" as the year 2024, and ``REQUIRE_PARTS`` does not
    catch that.
    """
    if not _STATED_YEAR.search(text):
        return None
    date_data = DateDataParser(languages=["en"], settings=_ABSOLUTE_SETTINGS).get_date_data(text)
    if date_data.date_obj is None:
        return None
    return _format_date(date_data.date_obj, date_data.period)


def next_chunk_hints(
    text: str, state: DocumentHintState
) -> tuple[TemporalHints, DocumentHintState]:
    """The hints for the next chunk of a document, and the state for the chunk after it.

    The document's language is detected once, at its first chunk; without a usable
    language the chunk still gets its year context.
    """
    if not state.detected:
        state = replace(state, language=document_language(text), detected=True)
    hints = TemporalHints(
        date_hints=date_hints(text, state.language) if state.language else (),
        year_context=year_context(state, text),
    )
    return hints, remember_year_mentions(state, text)


def document_temporal_hints(chunk_texts: list[str]) -> list[TemporalHints]:
    """Hints for every chunk of one document, in document order.

    A pure function of the texts: the state (language, recent year mentions) is a
    local that advances from one chunk to the next, so the same texts always yield the
    same hints, however the chunks are later batched for extraction. Nothing carries
    across documents — call once per document.
    """
    state = DocumentHintState()
    hints: list[TemporalHints] = []
    for text in chunk_texts:
        chunk_hints, state = next_chunk_hints(text, state)
        hints.append(chunk_hints)
    return hints


def attach_temporal_hints(chunks) -> None:
    """Compute ``document_temporal_hints`` for ``chunks`` (one document, in order)
    and store each chunk's hints on it, where extraction reads them."""
    for chunk, hints in zip(chunks, document_temporal_hints([chunk.text for chunk in chunks])):
        chunk._temporal_hints = hints


def chunk_temporal_hints(chunk) -> TemporalHints | None:
    """The hints attached to ``chunk``, or None when no document-level pass ran."""
    return getattr(chunk, "_temporal_hints", None)
