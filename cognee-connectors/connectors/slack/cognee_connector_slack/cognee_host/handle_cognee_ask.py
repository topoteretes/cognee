"""Which results of a cognee search answered an ``@cognee`` question, and the answers
kept for rating.

Copied from cognee.modules.integrations.slack.handle_cognee_ask (cognee dev, 2026-11-12).

``cognee.search(..., verbose=True, include_references=True)`` returns one dict per dataset
searched; :func:`answers_from` keeps those that retrieved something, as the app's
:class:`~cognee_connector_slack.app.host.Answer` values, which the app renders
(:mod:`cognee_connector_slack.app.answer`). A posted answer is kept as session Q&A so its
asker can rate it (``record_answer``, ``rate_answer``).
"""

import logging
from typing import Any
from uuid import UUID

from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.modules.retrieval.hybrid.context import extract_context_object_ids
from cognee.modules.retrieval.utils.used_graph_elements import extract_from_scored_results
from cognee.modules.search.models.SearchResultPayload import SearchResultPayload

from cognee_connector_slack.app.host import Answer

logger = logging.getLogger(__name__)


def answers_from(results: list[Any]) -> list[Answer]:
    """The answers of ``results`` that retrieved something (``_retrieved_something``), in
    order, each with the chunks it read. A result of a shape this code does not recognize
    is skipped rather than raising: it should not crash the whole answer."""
    return [
        Answer(text=fact, cited=_cited_chunks(result))
        for result in results
        if isinstance(result, dict)
        and _retrieved_something(result)
        and (fact := _extract_fact(result))
    ]


def used_graph_elements(results: list[Any]) -> dict[str, list[str]] | None:
    """The node and edge ids the results of one search read, for feedback weights."""
    nodes: set[str] = set()
    edges: set[str] = set()
    for result in results:
        read = result.get("objects_result")
        # Hybrid returns its sections as a dict; a chunk search returns its scored chunks.
        if isinstance(read, dict):
            used = extract_context_object_ids(read) or {}
        else:
            used = extract_from_scored_results(read or []) or {}
        nodes |= set(used.get("node_ids", []))
        edges |= set(used.get("edge_ids", []))
    if not nodes and not edges:
        return None
    return {"node_ids": sorted(nodes), "edge_ids": sorted(edges)}


# The header of the Evidence block the engine appends to an answer asked with
# ``include_references`` (``append_chunk_evidence``): its bullets carry data and chunk
# ids, so the answer is shown without it and its documents as links (``_sources``).
_EVIDENCE_HEADER = "\n\nEvidence:"


def _extract_fact(result: Any) -> str | None:
    """Pull the answer text out of one ``cognee.search(..., verbose=True)`` result.

    Each result is a dict per dataset searched, with the completion in ``"text_result"``:
    a string or a list of strings (``HYBRID_COMPLETION`` returns ``["<answer>"]``), the
    first non-empty one is used, without the engine's Evidence block. Anything else is
    skipped rather than raising, since a shape this code doesn't recognize shouldn't
    crash the whole answer.
    """
    value = result.get("text_result") if isinstance(result, dict) else None
    if isinstance(value, list):
        value = next((item for item in value if isinstance(item, str) and item), None)
    if not isinstance(value, str):
        return None
    return value.split(_EVIDENCE_HEADER, 1)[0].strip() or None


def _cited_chunks(result: Any) -> list[dict[str, Any]]:
    """The payloads of the chunks one answer read, in the order the search ranked them.

    ``objects_result`` holds them as a list (RAG) or under ``"chunks"`` (hybrid, temporal);
    anything else reads as no chunks.
    """
    objects = result.get("objects_result") if isinstance(result, dict) else None
    chunks = objects.get("chunks") if isinstance(objects, dict) else objects
    payloads = []
    for chunk in chunks if isinstance(chunks, list) else []:
        chunk_payload = (
            chunk.get("payload", chunk)
            if isinstance(chunk, dict)
            else getattr(chunk, "payload", None)
        )
        if isinstance(chunk_payload, dict):
            payloads.append(chunk_payload)
    return payloads


def _retrieved_something(result: dict[str, Any]) -> bool:
    """Whether the search of one dataset found anything to answer from.

    A completion is written even over an empty context ("the provided context does not
    mention..."), so only the retrieval context tells an answer from a miss, whatever the
    answer says. The rule is the search's own (``SearchResultPayload.retrieved_nothing``),
    applied to the verbose result's fields.
    """
    return not SearchResultPayload.model_construct(
        context=result.get("context_result"),
        completion=result.get("text_result"),
        result_object=result.get("objects_result"),
        error=result.get("error"),
    ).retrieved_nothing()


# -- Rating ------------------------------------------------------------------------------


def answer_session_id(team_id: str, member: str) -> str:
    """The session the answers given to one Slack member are recorded in, for rating."""
    return f"slack:{team_id}:{member}"


async def record_answer(
    credential: Any,
    member: str,
    *,
    question: str,
    answer: str,
    used_graph_element_ids: dict[str, list[str]] | None,
) -> str | None:
    """Record a posted answer as session Q&A and return its id, the rating buttons' value;
    ``None`` with the session cache off (``CACHING=false``).

    Kept under the workspace's owner, who owns the workspace dataset the feedback weights
    are written to (``apply_answer_feedback``), in the asker's own session, so only the
    asker can rate it (``rate_answer``). The cache's own expiry applies; nothing here adds
    one.
    """
    return await get_session_manager().add_qa(
        user_id=str(credential.user_id),
        question=question,
        context="",
        answer=answer,
        session_id=answer_session_id(str(credential.provider_account_id), member),
        used_graph_element_ids=used_graph_element_ids,
    )


async def rate_answer(credential: Any, member: str, qa_id: str, score: int) -> bool:
    """Record ``member``'s rating (1..5) of the answer ``qa_id`` and apply it to the graph.

    ``member`` is the Slack user of the signed click, never anything the button carries: an
    answer is found only in its asker's own session, so anyone else's click, or a forged
    id, finds nothing and returns ``False``. A second click stores its score in place of
    the first. The feedback stage applies a changed score as a new step from the current
    weights, without undoing the first; the same score again changes nothing.
    """
    rated = await get_session_manager().add_feedback(
        user_id=str(credential.user_id),
        qa_id=qa_id,
        feedback_score=score,
        session_id=answer_session_id(str(credential.provider_account_id), member),
    )
    if rated:
        await apply_answer_feedback(credential, member)
    return rated


async def apply_answer_feedback(credential: Any, member: str) -> None:
    """Move the feedback weights of the graph elements ``member``'s rated answers used.

    The improve stage's own pipeline (``feedback_weights``), run as the workspace's owner
    over the workspace dataset; elements of another dataset (a direct message's answer
    reads the member's own too) are not in it and are left alone. The rating is stored
    whatever happens here, so a failure is logged; nothing applies it until the member
    rates that session again.
    """
    from cognee.memify_pipelines.apply_feedback_weights import apply_feedback_weights_pipeline
    from cognee.modules.users.methods import get_user

    from cognee_connector_slack.cognee_host.sync import dataset_name_for_credential

    team_id = str(credential.provider_account_id)
    try:
        await apply_feedback_weights_pipeline(
            user=await get_user(credential.user_id),
            session_ids=[answer_session_id(team_id, member)],
            dataset=dataset_name_for_credential(credential),
        )
    except Exception:  # the rating is stored; applying it waits for the next rating
        logger.exception("Applying a Slack answer's rating failed for team %s", team_id)


async def forget_answer_records(team_id: str, owner_id: UUID, *, every_owner: bool = False) -> None:
    """Delete the answers recorded for rating from ``team_id``'s workspace that are kept
    under ``owner_id``, or under any owner the workspace had with ``every_owner``.

    A channel answer's record quotes the workspace's memory and lives in the session cache
    and its vector index, outside every dataset, so deleting the datasets leaves it. The
    owner's records are listed from the cache itself, since their ``session_records`` rows
    are written best-effort (as ``forget(everything=True)`` does); those rows still find the
    records kept under an earlier owner. Nothing is recorded while the session cache is off.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.session_lifecycle.delete_session import delete_sessions
    from cognee.modules.session_lifecycle.models import SessionRecord
    from sqlalchemy import select

    sessions_cache = get_session_manager()
    if not sessions_cache.is_available:
        return
    prefix = answer_session_id(team_id, "")
    sessions = {
        (owner_id, session)
        for session in await sessions_cache.list_session_ids(user_id=str(owner_id))
        if session.startswith(prefix)
    }
    query = select(SessionRecord.user_id, SessionRecord.session_id).where(
        SessionRecord.session_id.startswith(prefix, autoescape=True)
    )
    if not every_owner:
        query = query.where(SessionRecord.user_id == owner_id)
    async with get_relational_engine().get_async_session() as db:
        sessions.update((owner, session) for owner, session in (await db.execute(query)).all())
    if sessions:
        await delete_sessions(sorted(sessions, key=str))
