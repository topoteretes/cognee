"""Scrub local capture content with a fresh replacement map for each LLM call."""

from __future__ import annotations

import json
import re
from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scrubadub import Scrubber

_JSON_SCALAR = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')


@cache
def _get_scrubber() -> Scrubber:
    from scrubadub import Scrubber
    from scrubadub.detectors import (
        CredentialDetector,
        CreditCardDetector,
        EmailDetector,
        PhoneDetector,
        TwitterDetector,
        UrlDetector,
    )
    from scrubadub.detectors.en_US import SocialSecurityNumberDetector

    return Scrubber(
        locale="en_US",
        detector_list=[
            CredentialDetector,
            CreditCardDetector,
            EmailDetector,
            PhoneDetector,
            SocialSecurityNumberDetector,
            TwitterDetector,
            UrlDetector,
        ],
        post_processor_list=[],
    )


def scrub_llm_call_content(
    system_prompt: str, text_input: str, output: str | None
) -> dict[str, str | None]:
    """Replace detected PII across fields with the same placeholder for each exact match."""
    scrubber = _get_scrubber()
    replacements: dict[str, str] = {}

    def scrub_text(text: str) -> str:
        parts = []
        position = 0
        # Some detectors require leading whitespace, including at a JSON token boundary.
        for match in scrubber.iter_filth(f" {text} ", run_post_processors=False):
            start, end = max(0, match.beg - 1), min(len(text), match.end - 1)
            sensitive = text[start:end]
            placeholder = replacements.setdefault(sensitive, f"[PII_{len(replacements) + 1}]")
            parts.extend((text[position:start], placeholder))
            position = end
        parts.append(text[position:])
        return "".join(parts)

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
