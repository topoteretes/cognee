"""Pseudonymize local capture content before it is saved."""

from __future__ import annotations

import atexit
import calendar
import json
import re
from collections.abc import Callable, Iterator
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faker import Faker
    from presidio_analyzer import AnalyzerEngine

_JSON_SCALAR = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
_NAME_SEPARATORS = (" ", "_", "-", ".", "")
_SPACY_MODEL = "en_core_web_sm"
_CALENDAR_WORDS = {word.lower() for word in (*calendar.month_name[1:], *calendar.day_name) if word}
_ENTITIES = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "URL",
    "IP_ADDRESS",
    "IBAN_CODE",
    "IT_FISCAL_CODE",
    "ES_NIF",
    "ES_NIE",
)


@cache
def _get_scrubber() -> tuple[AnalyzerEngine, Faker, frozenset[str]]:
    import spacy
    from blis import cy as spacy_math
    from faker import Faker
    from presidio_analyzer import AnalyzerEngine, PatternRecognizer, RecognizerRegistry
    from presidio_analyzer.nlp_engine import SpacyNlpEngine
    from presidio_analyzer.predefined_recognizers import (
        CreditCardRecognizer,
        EmailRecognizer,
        EsNieRecognizer,
        EsNifRecognizer,
        IbanRecognizer,
        IpRecognizer,
        ItFiscalCodeRecognizer,
        PhoneRecognizer,
        UrlRecognizer,
        UsSsnRecognizer,
    )
    from spacy.lang.en.stop_words import STOP_WORDS

    # Its exit hook runs before the capture writer's, and scrubbing after it aborts the process.
    atexit.unregister(spacy_math.finalize)

    engine = SpacyNlpEngine(models=[{"lang_code": "en", "model_name": _SPACY_MODEL}])
    # Loading the installed model directly bypasses Presidio's automatic download.
    engine.nlp = {"en": spacy.load(_SPACY_MODEL)}

    registry = RecognizerRegistry(
        recognizers=[
            # Use Presidio's email pattern without its public suffix list fetch.
            PatternRecognizer(
                supported_entity="EMAIL_ADDRESS",
                patterns=EmailRecognizer.PATTERNS,
                context=EmailRecognizer.CONTEXT,
            ),
            CreditCardRecognizer(),
            IpRecognizer(),
            PhoneRecognizer(),
            UrlRecognizer(),
            UsSsnRecognizer(),
            # Checksummed ids that contain letters, so ordinary numbers never match.
            IbanRecognizer(),
            ItFiscalCodeRecognizer(supported_language="en"),
            EsNifRecognizer(supported_language="en"),
            EsNieRecognizer(supported_language="en"),
        ],
    )
    registry.add_nlp_recognizer(engine)
    return AnalyzerEngine(nlp_engine=engine, registry=registry), Faker("en_US"), STOP_WORDS


def _json_scalars(text: str) -> Iterator[str] | None:
    """Decoded JSON string and number tokens, or None when the text is not JSON."""
    try:
        json.loads(text, parse_int=str, parse_float=str)
    except json.JSONDecodeError:
        return None
    return (
        json.loads(token) if token.startswith('"') else token
        for token in _JSON_SCALAR.findall(text)
    )


def _name_parts(name: str) -> list[str]:
    return [part for part in re.split(r"[^\w'’]+", name) if part]


def _apply_case(matched: str, replacement: str) -> str:
    if matched.islower():
        return replacement.lower()
    if matched.isupper() and len(matched) > 1:
        return replacement.upper()
    return replacement


def scrub_llm_call_content(
    system_prompt: str, text_input: str, output: str | None
) -> dict[str, str | None]:
    """Replace every detected identifier in the prompt, input, and output of one call.

    Detection runs on all three fields first. Every occurrence of each detected value
    is then replaced in all of them, so a name found once is also replaced where the
    model missed it, such as in lowercase text, in graph ids like ``first_last``, or
    as a capitalized lone surname. A person keeps one Faker alias across the call.
    """
    analyzer, faker, common_words = _get_scrubber()
    fields = {"system_prompt": system_prompt, "text_input": text_input, "output": output}

    detected: dict[str, str] = {}
    spellings: dict[str, str] = {}
    for text in fields.values():
        if text is None:
            continue
        scalars = _json_scalars(text)
        for value in [text] if scalars is None else scalars:
            findings = analyzer.analyze(text=value, language="en", entities=list(_ENTITIES))
            for finding in findings:
                # Like Presidio's anonymizer, drop a finding inside a longer one (a URL in an email).
                if any(
                    other.start <= finding.start
                    and finding.end <= other.end
                    and other.end - other.start > finding.end - finding.start
                    for other in findings
                ):
                    continue
                found = value[finding.start : finding.end].strip()
                if found:
                    detected.setdefault(found.lower(), finding.entity_type)
                    spellings.setdefault(found.lower(), found)

    known_name_parts = {
        part.lower()
        for found, entity in detected.items()
        if entity == "PERSON"
        for part in _name_parts(found)
    }
    placeholders: dict[str, str] = {}
    for found, entity in detected.items():
        if entity != "PERSON":
            placeholders[found] = f"[PII_{len(placeholders) + 1}]"
    # Full names and joined ids match in any letter case.
    aliases: dict[str, str] = {}
    # A lone name word matches only capitalized or in capitals, never as a common or calendar word,
    # so June Brown's alias leaves "June 2026" and "brown paper" alone.
    lone_words: dict[str, str] = {}
    # Longer names first, so a full name claims its parts before a lone surname does.
    for found, entity in sorted(detected.items(), key=lambda item: -len(item[0])):
        if entity != "PERSON" or found in aliases:
            continue
        alias = f"{faker.first_name()} {faker.last_name()}"
        while alias in aliases.values() or any(
            part.lower() in known_name_parts for part in _name_parts(alias)
        ):
            alias = f"{faker.first_name()} {faker.last_name()}"
        parts, alias_parts = _name_parts(found), _name_parts(alias)
        if len(parts) > 1:
            aliases[found] = alias
            for separator in _NAME_SEPARATORS:
                aliases.setdefault(separator.join(parts).lower(), separator.join(alias_parts))
        spelled_parts = _name_parts(spellings[found])
        for index, part in enumerate(spelled_parts):
            if len(part) < 2 or part.lower() in common_words | _CALENDAR_WORDS:
                continue
            alias_part = alias_parts[min(index, len(alias_parts) - 1)]
            lone_words.setdefault(part[0].upper() + part[1:], alias_part)
            lone_words.setdefault(part.upper(), alias_part.upper())
            if len(spelled_parts) == 1:
                # A name detected on its own is replaced as spelled, too.
                lone_words.setdefault(part, _apply_case(part, alias_part))

    if not placeholders and not aliases and not lone_words:
        return fields

    alternatives = [(value, f"(?i:{re.escape(value)})") for value in {**aliases, **placeholders}]
    alternatives += [(word, re.escape(word)) for word in lone_words]
    pattern = re.compile(
        r"(?<![^\W_])(?:"
        + "|".join(regex for value, regex in sorted(alternatives, key=lambda item: -len(item[0])))
        + r")(?![^\W_])"
    )

    def substitute(match: re.Match[str]) -> str:
        if match.group() in lone_words:
            return lone_words[match.group()]
        key = match.group().lower()
        if key in placeholders:
            return placeholders[key]
        return _apply_case(match.group(), aliases[key])

    def replace(text: str) -> str:
        return pattern.sub(substitute, text)

    return {
        name: None if text is None else _scrub_field(text, replace) for name, text in fields.items()
    }


def _scrub_field(text: str, replace: Callable[[str], str]) -> str:
    if _json_scalars(text) is None:
        return replace(text)

    def scrub_json_scalar(match: re.Match[str]) -> str:
        token = match.group()
        value = json.loads(token) if token.startswith('"') else token
        cleaned = replace(value)
        return token if cleaned == value else json.dumps(cleaned, ensure_ascii=True)

    # Edit JSON tokens in place to preserve structure, escapes, and untouched numbers.
    return _JSON_SCALAR.sub(scrub_json_scalar, text)
