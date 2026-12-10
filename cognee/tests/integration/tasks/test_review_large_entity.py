"""Conflict review of an entity too large for a packed call, with the configured LLM.

The review input is built in memory: no cognify run and no database.
"""

import os
from datetime import date, timedelta

import pytest

from cognee.infrastructure.llm.utils import get_llm_tokenizer
from cognee.tasks.memify.review_conflicts import review_entities
from cognee.tasks.memify.review_conflicts.build_review_prompt import ReviewPrompt
from cognee.tasks.memify.review_conflicts.models import (
    AcceptedConflict,
    ConflictsToWrite,
    ReviewScope,
)
from cognee.tasks.memify.review_conflicts.schema import ReviewResponse
from cognee.tests.unit.tasks.memify.review_conflicts.review_builders import fact

pytestmark = pytest.mark.skipif(not os.environ.get("LLM_API_KEY"), reason="LLM_API_KEY not set")


@pytest.mark.asyncio
async def test_large_entity_is_reviewed_with_its_newest_value(monkeypatch):
    scope = build_large_entity_scope()
    calls = record_review_calls(monkeypatch)
    accepted, skipped = await run_review(scope)
    assert "acme" not in skipped
    assert current_values(scope, accepted) == {"paris"}
    print_call_sizes(calls)


# Acme's section alone exceeds the 8,000-token packing budget with this many facts.
BERLIN_FACTS = 300
PARIS_FACTS = 60


def build_large_entity_scope() -> ReviewScope:
    """Acme is in Berlin in hundreds of documents, and in Paris in the newest ones."""
    nodes = {
        "acme": {"type": "Entity", "name": "Acme", "types": ["Company"]},
        "berlin": {"type": "Entity", "name": "Berlin", "types": ["City"]},
        "paris": {"type": "Entity", "name": "Paris", "types": ["City"]},
    }
    return ReviewScope("dataset", {"acme": nodes["acme"]}, located_in_facts(), nodes=nodes)


def located_in_facts() -> dict[str, dict]:
    """One claim per document, five days apart: Berlin first, then Paris."""
    facts = {}
    for number, city in enumerate(["berlin"] * BERLIN_FACTS + ["paris"] * PARIS_FACTS):
        stated = (date(2020, 1, 1) + timedelta(days=5 * number)).isoformat()
        text = f"Acme is based in {city.title()}"
        facts[f"loc-{number}"] = fact(
            f"loc-{number}", city, stated, relationship="located_in", text=text
        )
    return facts


def record_review_calls(monkeypatch) -> list[tuple[ReviewPrompt, ReviewResponse]]:
    """Keep each prompt the reviewer sends with its parsed answer."""
    calls = []
    ask = review_entities._ask_llm

    async def ask_and_record(prompt: ReviewPrompt, system_prompt: str) -> ReviewResponse:
        response = await ask(prompt, system_prompt)
        calls.append((prompt, response))
        return response

    monkeypatch.setattr(review_entities, "_ask_llm", ask_and_record)
    return calls


async def run_review(scope: ReviewScope) -> tuple[list[AcceptedConflict], list[str]]:
    """The conflicts every call accepted, and the subjects skipped; nothing is written."""
    accepted, failed, skipped = [], [], []
    async for item in review_entities.review_entities(scope, failed, skipped):
        if isinstance(item, ConflictsToWrite):
            accepted.extend(item.accepted_conflicts)
    assert not failed, f"Review failed for {failed}"
    return accepted, skipped


def current_values(scope: ReviewScope, accepted: list[AcceptedConflict]) -> set[str]:
    """The values of the facts a conflict about Acme marks current."""
    return {
        scope.facts[fact_id]["target"]
        for item in accepted
        if str(item.conflict.about_id) == "acme"
        for fact_id, status in item.fact_statuses.items()
        if status == "current"
    }


def print_call_sizes(calls: list[tuple[ReviewPrompt, ReviewResponse]]) -> None:
    """Per call: its prompt's and answer's tokens, the answer measured as parsed JSON."""
    tokenizer = get_llm_tokenizer()
    for prompt, response in calls:
        answer = tokenizer.count_tokens(response.model_dump_json())
        print(f"prompt {tokenizer.count_tokens(prompt.text)} tokens, answer {answer} tokens")
