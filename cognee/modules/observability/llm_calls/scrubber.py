"""Pseudonymize local capture content before it is saved."""

from __future__ import annotations

import json
import re
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faker import Faker
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine

_JSON_SCALAR = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
_SPACY_MODEL = "en_core_web_sm"
_ENTITIES = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "URL",
    "IP_ADDRESS",
)


@cache
def _get_scrubber() -> tuple[AnalyzerEngine, AnonymizerEngine, Faker]:
    import spacy
    from faker import Faker
    from presidio_analyzer import AnalyzerEngine, PatternRecognizer, RecognizerRegistry
    from presidio_analyzer.nlp_engine import SpacyNlpEngine
    from presidio_analyzer.predefined_recognizers import (
        CreditCardRecognizer,
        EmailRecognizer,
        IpRecognizer,
        PhoneRecognizer,
        UrlRecognizer,
        UsSsnRecognizer,
    )
    from presidio_anonymizer import AnonymizerEngine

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
        ],
    )
    registry.add_nlp_recognizer(engine)
    analyzer = AnalyzerEngine(nlp_engine=engine, registry=registry)
    return analyzer, AnonymizerEngine(), Faker("en_US")


def scrub_llm_call_content(
    system_prompt: str, text_input: str, output: str | None
) -> dict[str, str | None]:
    """Reuse pseudonyms across the prompt, input, and output of one call."""
    from presidio_anonymizer.entities import OperatorConfig

    analyzer, anonymizer, faker = _get_scrubber()
    names: dict[str, str] = {}
    replacements: dict[str, str] = {}

    def fake_name(name: str) -> str:
        identity = name.casefold()
        if identity not in names:
            alias = faker.name()
            while alias.casefold() == identity or alias in names.values():
                alias = faker.name()
            names[identity] = alias
        return names[identity]

    def placeholder(value: str) -> str:
        return replacements.setdefault(value, f"[PII_{len(replacements) + 1}]")

    operators = {
        "PERSON": OperatorConfig("custom", {"lambda": fake_name}),
        "DEFAULT": OperatorConfig("custom", {"lambda": placeholder}),
    }

    def scrub_text(text: str) -> str:
        findings = analyzer.analyze(text=text, language="en", entities=list(_ENTITIES))
        if not findings:
            return text
        return anonymizer.anonymize(text, findings, operators=operators).text

    def scrub_json_scalar(match: re.Match[str]) -> str:
        token = match.group()
        value = json.loads(token) if token.startswith('"') else token
        cleaned = scrub_text(value)
        return token if cleaned == value else json.dumps(cleaned, ensure_ascii=True)

    def scrub_field(text: str) -> str:
        try:
            json.loads(text, parse_int=str, parse_float=str)
        except json.JSONDecodeError:
            return scrub_text(text)
        # Edit JSON tokens in place to preserve structure, escapes, and untouched numbers.
        return _JSON_SCALAR.sub(scrub_json_scalar, text)

    return {
        "system_prompt": scrub_field(system_prompt),
        "text_input": scrub_field(text_input),
        "output": None if output is None else scrub_field(output),
    }
