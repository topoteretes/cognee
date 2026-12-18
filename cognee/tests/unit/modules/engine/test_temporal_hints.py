import re
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.utils.temporal_hints import (
    DocumentHintState,
    TemporalHints,
    attach_temporal_hints,
    chunk_temporal_hints,
    date_hints,
    document_language,
    document_temporal_hints,
    is_relative_or_time,
    names_a_month,
    normalize_absolute_date,
    remember_year_mentions,
    time_unit_snippets,
    year_context,
)


@pytest.mark.parametrize(
    ("name", "normalized"),
    [
        ("23 March 1947", "1947-03-23"),
        ("March 1947", "1947-03"),
        ("April 27, 1791", "1791-04-27"),
        ("05:32 on 27 April 1986", "1986-04-27 05:32:00"),
        ("the 1950s", None),
        ("spring of 1943", None),
        # day-only spans must not become a two-digit year (July 24 -> 2024-07)
        ("July 24", None),
        ("24 July", None),
        ("July 13", None),
        ("May 5", None),
        ("four weeks later", None),
        ("that spring", None),
    ],
)
def test_normalize_absolute_date(name, normalized):
    assert normalize_absolute_date(name) == normalized


def _chunk(document, text):
    return DocumentChunk(
        id=uuid4(),
        text=text,
        chunk_size=len(text.split()),
        chunk_index=0,
        cut_type="paragraph_end",
        is_part_of=document,
    )


def _document():
    return TextDocument(
        id=uuid4(),
        name="doc.txt",
        raw_data_location="doc.txt",
        external_metadata=None,
        mime_type="text/plain",
    )


FIRST = "On 26 April 1986 the reactor exploded."
SECOND = "The following night of 27 April, engineers worked."


@pytest.mark.parametrize("edge", ["9999-12-31 23:00 EST", "0001-01-01T00:00:00+01:00"])
def test_document_hints_survive_a_date_beyond_the_calendar_in_utc(edge):
    # Converting these to UTC leaves datetime's range; the chunk gets no date
    # phrases and the year context from earlier chunks carries on.
    hints = document_temporal_hints([FIRST, f"The sentinel is {edge}.", SECOND])
    assert hints[1].date_hints == ()
    assert hints[2].year_context[0].startswith("- 1986:")


def test_document_hints_carry_years_forward_and_are_a_pure_function():
    hints = document_temporal_hints([FIRST, SECOND])
    assert hints[0].year_context == ()
    assert hints[1].year_context[0].startswith("- 1986:")
    assert "27 April" in hints[1].date_hints[0]
    # Same texts, same hints: nothing is remembered between calls.
    assert document_temporal_hints([FIRST, SECOND]) == hints
    # Years only flow forward: reversed, the year-less chunk has nothing to lean on.
    assert document_temporal_hints([SECOND, FIRST])[0].year_context == ()
    # And they never cross into another document.
    assert document_temporal_hints([SECOND])[0].year_context == ()


def test_attach_temporal_hints_stores_each_chunks_hints_on_it():
    document = _document()
    first, second = _chunk(document, FIRST), _chunk(document, SECOND)
    assert chunk_temporal_hints(first) is None  # no document pass has run yet

    attach_temporal_hints([first, second])

    assert chunk_temporal_hints(first).year_context == ()
    assert chunk_temporal_hints(second) == document_temporal_hints([FIRST, SECOND])[1]
    # Private attribute: the hints are prompt input, never a node property.
    assert "_temporal_hints" not in second.model_dump()


def _fixed_clock(today: datetime):
    """A ``datetime`` whose ``now()`` is always ``today``."""

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return today.replace(tzinfo=tz)

    return FixedDatetime


def test_hints_do_not_depend_on_the_day_they_are_computed(monkeypatch):
    texts = ["In November, 1805, Prince Vasili left.", "An hour later Tikhon came in March."]
    clock_modules = ["parser", "date", "freshness_date_parser", "search.search"]

    runs = []
    for today in (
        datetime(2026, 1, 3, tzinfo=timezone.utc),
        datetime(2031, 9, 28, tzinfo=timezone.utc),
    ):
        for module in clock_modules:
            monkeypatch.setattr(f"dateparser.{module}.datetime", _fixed_clock(today))
        runs.append(document_temporal_hints(texts))

    assert runs[0] == runs[1]


def test_without_a_detectable_language_a_document_gets_year_context_only():
    # The first chunk decides the language, and "1805." has no letters to detect.
    first, second = document_temporal_hints(["1805.", "In May they marched on."])

    assert first.date_hints == second.date_hints == ()
    assert second.year_context[0].startswith("- 1805:")


def test_hints_with_the_same_content_are_equal():
    hints = TemporalHints(date_hints=("27 April",), year_context=('- 1986: "…in 1986…"',))

    assert hints == TemporalHints(date_hints=("27 April",), year_context=('- 1986: "…in 1986…"',))
    assert hints != TemporalHints(date_hints=("27 April",), year_context=('- 1985: "…in 1985…"',))


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("The army crossed the river in the spring and reached the city.", "en"),
        ("Der Besuch begann am 23. März 1947 und dauerte lange.", "de"),
        # langdetect says zh-cn; dateparser calls it zh-Hans
        ("这是一个关于历史的测试文本，我们在这里写了很多字。", "zh-Hans"),
        ("Hi", None),  # too short to detect
        ("1805 1806", None),  # no letters: detection fails
    ],
)
def test_document_language_is_dateparsers_code_or_none(text, language):
    assert document_language(text) == language


def test_date_hints_list_phrases_as_written_and_never_resolve_them():
    hints = date_hints("In November, 1805, Prince Vasili left. An hour later Tikhon came.", "en")

    assert hints[:2] == ("In November, 1805", "An hour later")
    assert not any(re.search(r"\d{4}-\d{2}", hint) for hint in hints)


def test_date_hints_add_a_snippet_around_a_time_unit_word():
    assert "Six weeks later he was married." in date_hints("Six weeks later he was married.", "en")


@pytest.mark.parametrize("number", ["3", "12", "1200"])
def test_a_short_unit_abbreviation_counts_only_after_a_number(number):
    text = f"Plan h was ready. It took {number} h to cross."

    assert time_unit_snippets(text, "en") == [
        (text.index(number), f"was ready. It took {number} h to cross.")
    ]


def test_date_hints_use_the_documents_language():
    text = "Der Besuch begann am 23. März 1947. Am 27. April kehrten sie zurück."

    assert date_hints(text, "de") == ("am 23. März 1947", "Am 27. April")


def _year_contexts(texts: list[str]) -> list[tuple[str, ...]]:
    """Each chunk's year context, folding the state over the texts as the chunker does."""
    state, contexts = DocumentHintState(), []
    for text in texts:
        contexts.append(year_context(state, text))
        state = remember_year_mentions(state, text)
    return contexts


def test_a_year_from_an_earlier_chunk_reaches_the_next_one_with_its_text():
    first, second = _year_contexts(
        ["In 1805 the army occupied Braunau. ", "On 11 October a regiment halted."]
    )

    assert first == ()
    assert second == (
        '- 1805: "…In 1805 the army occupied Braunau. On 11 October a regiment halted.…"',
    )


def test_a_quantity_is_listed_with_its_unit_so_the_model_can_reject_it():
    _, second = _year_contexts(["The ridge rose 2300 feet. ", "In May the climate was mild."])

    assert second[0].startswith('- 2300: "…The ridge rose 2300 feet.')


def test_a_number_outside_the_year_range_is_not_listed():
    _, second = _year_contexts(
        ["Founded in 1805, the server now listens on port 8080. ", "In May it moved."]
    )

    assert [line[2:6] for line in second] == ["1805"]


def test_old_year_context_survives_without_retaining_intervening_text():
    filler = "Ordinary text without a year. " * 100
    state = remember_year_mentions(DocumentHintState(), "The expedition began in 1947. ")
    expected = year_context(state, filler)
    for _ in range(20):
        state = remember_year_mentions(state, filler)
        assert len(state.tail) == 304
        assert year_context(state, filler) == state.snippets == expected


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_year_split_between_chunks_is_carried_forward_once(cut):
    first, second, third = _year_contexts(
        ["The expedition began in " + "1947"[:cut], "1947"[cut:] + ". ", "On 27 April."]
    )
    assert first == second == ()
    assert third == ('- 1947: "…The expedition began in 1947. On 27 April.…"',)


@pytest.mark.parametrize("separator", [" ", " More text. " * 20])
def test_only_the_last_five_years_before_a_chunk_are_listed(separator):
    years = separator.join(f"In {year} it rained." for year in range(1801, 1808))

    _, second = _year_contexts([years + " ", "Then it stopped."])

    assert [line[2:6] for line in second] == ["1803", "1804", "1805", "1806", "1807"]


@pytest.mark.parametrize(
    ("hint", "language"),
    [("April 11", "en"), ("in April", "en"), ("on 11/04", "en"), ("am 3. Mai", "de"),
     ("3 апреля", "ru")],
)  # fmt: skip
def test_a_hint_with_a_month_in_the_documents_language_names_a_month(hint, language):
    assert names_a_month(hint, language)


@pytest.mark.parametrize("hint", ["sat by", "We", "now", "Two days later the", "1/2/3"])
def test_junk_and_relative_hints_name_no_month(hint):
    assert not names_a_month(hint, "en")


def test_relative_and_clock_time_hints_are_told_apart_from_junk():
    assert is_relative_or_time("Two days later the", "en")
    assert is_relative_or_time("zwei Tage später", "de")
    assert is_relative_or_time("at 14:30", "en")
    assert not is_relative_or_time("sat by", "en")
    assert not is_relative_or_time("We", "en")
