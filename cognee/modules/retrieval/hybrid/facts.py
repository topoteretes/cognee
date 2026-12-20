from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from cognee.modules.graph.models.EdgeType import EdgeType
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text
from cognee.modules.retrieval.utils.results import first_display_value, payload, result_id

MIN_FACT_WORD_COUNT = 3

# Prefix emitted in the text for chunk-to-entity "contains" edges.
CONTAINS_FACT_PREFIX = "Document chunk mentions "


def connection_edge_type_id(edge: dict) -> str | None:
    """The id of a graph edge's retrieval text, the key bullets and facts dedupe on.

    The text is the nonblank edge_text (top-level, then nested in properties),
    falling back to relationship_name.
    """
    properties = edge.get("properties")
    nested_edge_text = properties.get("edge_text") if isinstance(properties, dict) else None
    retrieval_text = get_edge_retrieval_text(
        first_display_value(edge.get("edge_text"), nested_edge_text),
        edge.get("relationship_name"),
    )
    return str(EdgeType.id_for(retrieval_text)) if retrieval_text else None


@dataclass(frozen=True)
class FactCandidates:
    """The related-fact candidates of one fetch, apart from the entities they dedupe against.

    ``facts`` are the edges of the neighbourhood read for the matched entities (their own
    edges and those between their neighbours), nearest to the query first
    (``build_entities``). Kept apart from the selection so a retriever that
    cuts its entity list after the fetch (the temporal rerank, its fallback slice) can
    select facts against the entities it finally shows, not the wider candidate set: a
    fact dropped as "already under entity X" must not vanish with X.
    """

    facts: list = field(default_factory=list)
    facts_top_k: int = 0


def fact_candidates(bullets: list[dict]) -> list[dict]:
    """Edge bullets as fact candidates: the id their text is deduped on, the text, and
    the user explanations covering the fact (``attach_fact_explanations``)."""
    return [
        {
            "id": bullet["edge_type_id"],
            "text": bullet["text"],
            **({"conflicts": bullet["conflicts"]} if bullet.get("conflicts") else {}),
        }
        for bullet in bullets
        if bullet.get("edge_type_id")
    ]


def leading_fact_bullets(bullets: Iterable[dict], reach: int) -> list[dict]:
    """The bullets up to and including the ``reach``-th one ``select_facts`` could take.

    A bullet ``select_facts`` could take has an id, a text of ``MIN_FACT_WORD_COUNT`` words
    or more, and an id no earlier such bullet has. Each later bullet with an id met before
    is skipped there: that id was taken or excluded already. So when ``reach`` is the fact
    budget plus the size of the exclusion set, selection over this prefix and over all
    ``bullets`` is the same. Only the prefix is read from ``bullets``.
    """
    kept: list[dict] = []
    seen: set[str] = set()
    for bullet in bullets:
        kept.append(bullet)
        fact_id = bullet.get("edge_type_id")
        if not fact_id or fact_id in seen or len(bullet["text"].split()) < MIN_FACT_WORD_COUNT:
            continue
        seen.add(fact_id)
        if len(seen) >= reach:
            break
    return kept


def select_facts_from_candidates(candidates: FactCandidates, entities: list[dict]) -> list[dict]:
    """The one assembly step: facts for the final ``entities``, minus the edges they show."""
    bullet_ids = {
        edge["edge_type_id"]
        for entity in entities
        for edge in entity.get("edges", [])
        if edge.get("edge_type_id")
    }
    return select_facts(candidates.facts, bullet_ids, candidates.facts_top_k)


def select_facts(edge_hits: list[Any], exclude_ids: set[str], facts_top_k: int) -> list[dict]:
    facts = []
    used_ids = set(exclude_ids)
    for hit in edge_hits or []:
        if len(facts) >= facts_top_k:
            break

        hit_id = result_id(hit)
        hit_payload = payload(hit)
        text = first_display_value(hit_payload.get("text"), hit_payload.get("relationship_name"))
        if not hit_id or not text or hit_id in used_ids:
            continue
        if len(text.split()) < MIN_FACT_WORD_COUNT:
            continue

        used_ids.add(hit_id)
        fact = {"id": hit_id, "text": _fact_display_text(text)}
        if hit_payload.get("conflicts"):
            fact["conflicts"] = hit_payload["conflicts"]
        facts.append(fact)
    return facts


def _fact_display_text(text: str) -> str:
    """Contains-edge texts read awkwardly outside their chunk; render them as 'Name: description'."""
    if not text.startswith(CONTAINS_FACT_PREFIX):
        return text
    stripped = text[len(CONTAINS_FACT_PREFIX) :]
    return stripped[:1].upper() + stripped[1:]


def format_facts(facts: list[dict], *, exclude_texts=()) -> str:
    texts = [
        fact["text"]
        for fact in facts or []
        if fact.get("text") and fact["text"] not in exclude_texts
    ]
    if not texts:
        return ""
    return "## Related facts\n" + "\n".join(f"- {text}" for text in texts)
