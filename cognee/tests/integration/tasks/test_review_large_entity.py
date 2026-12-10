"""Conflict review of an entity with hundreds of facts, with the configured LLM.

The review input is built in memory: no cognify run and no database.
"""

import os

import pytest

from cognee.infrastructure.llm.utils import get_llm_tokenizer
from cognee.tasks.memify.review_conflicts import review_entities
from cognee.tasks.memify.review_conflicts.build_review_prompt import ReviewPrompt
from cognee.tasks.memify.review_conflicts.models import AcceptedConflict, ConflictsToWrite
from cognee.tasks.memify.review_conflicts.schema import ReviewResponse
from cognee.tests.unit.tasks.memify.review_conflicts.review_builders import build_located_in_scope

pytestmark = pytest.mark.skipif(not os.environ.get("LLM_API_KEY"), reason="LLM_API_KEY not set")

# Far more facts than a model copies reliably as one label each, in a section that still
# fits one packed call.
BERLIN_FACTS = 250
PARIS_FACTS = 50


@pytest.mark.asyncio
async def test_every_fact_of_a_large_entity_gets_its_values_status(monkeypatch):
    scope = build_located_in_scope(BERLIN_FACTS, PARIS_FACTS)
    calls = record_review_calls(monkeypatch)
    accepted, skipped = await run_review(scope)
    assert skipped == []
    assert_only_paris_is_current(scope, accepted)
    print_call_sizes(calls)


# Even merged, each fact adds its dated source to its line: this section is larger than a
# packed call's whole input.
OVERSIZED_BERLIN_FACTS = 500
OVERSIZED_PARIS_FACTS = 100


@pytest.mark.asyncio
async def test_entity_too_large_for_a_packed_call_is_reviewed_alone(monkeypatch):
    scope = build_located_in_scope(OVERSIZED_BERLIN_FACTS, OVERSIZED_PARIS_FACTS)
    calls = record_review_calls(monkeypatch)
    accepted, skipped = await run_review(scope)
    assert skipped == []
    assert_reviewed_in_a_call_of_its_own(calls)
    assert_only_paris_is_current(scope, accepted)
    print_call_sizes(calls)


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


async def run_review(scope) -> tuple[list[AcceptedConflict], list[str]]:
    """The conflicts every call accepted, and the subjects skipped; nothing is written."""
    accepted, failed, skipped = [], [], []
    async for item in review_entities.review_entities(scope, failed, skipped):
        if isinstance(item, ConflictsToWrite):
            accepted.extend(item.accepted_conflicts)
    assert not failed, f"Review failed for {failed}"
    return accepted, skipped


def assert_reviewed_in_a_call_of_its_own(calls: list[tuple[ReviewPrompt, ReviewResponse]]) -> None:
    """One call, larger than a packed call's whole input: the section was not packed."""
    assert len(calls) == 1
    prompt_tokens = get_llm_tokenizer().count_tokens(calls[0][0].text)
    assert prompt_tokens > review_entities.REVIEW_INPUT_TOKENS


def assert_only_paris_is_current(scope, accepted: list[AcceptedConflict]) -> None:
    """Every fact about Acme gets a status, and only the Paris facts are current."""
    statuses = statuses_about_acme(accepted)
    assert set(statuses) == set(scope.facts)
    current = {scope.facts[fact_id]["target"] for fact_id, s in statuses.items() if s == "current"}
    assert current == {"paris"}


def statuses_about_acme(accepted: list[AcceptedConflict]) -> dict[str, str]:
    """Each fact's status in the conflicts about Acme."""
    return {
        fact_id: status
        for item in accepted
        if str(item.conflict.about_id) == "acme"
        for fact_id, status in item.fact_statuses.items()
    }


def print_call_sizes(calls: list[tuple[ReviewPrompt, ReviewResponse]]) -> None:
    """Per call: its prompt's and answer's tokens, the answer measured as parsed JSON."""
    tokenizer = get_llm_tokenizer()
    for prompt, response in calls:
        answer = tokenizer.count_tokens(response.model_dump_json())
        print(f"prompt {tokenizer.count_tokens(prompt.text)} tokens, answer {answer} tokens")
