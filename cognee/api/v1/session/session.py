from typing import cast
from uuid import UUID

from cognee.context_global_variables import session_user
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.cache.models import SessionQAEntry
from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
from cognee.infrastructure.session.get_session_manager import get_session_manager
from cognee.modules.users.exceptions.exceptions import UserNotFoundError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.session_id import normalize_session_id, require_session_id

logger = get_logger("session_api_sdk")


async def _resolve_user(user: User | None) -> User:
    if user is not None:
        if getattr(user, "id", None) is None:
            raise CogneeValidationError(
                message="Session user must have an id.",
                name="SessionPreconditionError",
            )
        return user
    ctx_user = session_user.get()
    if ctx_user is not None and getattr(ctx_user, "id", None) is not None:
        return ctx_user
    try:
        return await get_default_user()
    except (DatabaseNotCreatedError, UserNotFoundError) as error:
        raise CogneeValidationError(
            message=(
                "Session prerequisites not met: no default user found. "
                "Initialize Cognee before using session APIs by running "
                "`await cognee.add(...)` followed by `await cognee.cognify()`."
            ),
            name="SessionPreconditionError",
        ) from error


async def _default_dataset_id(user: User) -> UUID:
    """The caller's existing ``main_dataset`` id.

    Read-only — never creates a dataset. Raises when none exists: a bare
    default-session read has nothing to be scoped to before any data was
    added, and silently reading an unscoped global session instead would
    hide the real problem."""
    from cognee.modules.data.constants import DEFAULT_DATASET_NAME
    from cognee.modules.data.methods import get_datasets_by_name

    datasets = await get_datasets_by_name([DEFAULT_DATASET_NAME], cast(UUID, user.id))
    if not datasets:
        raise CogneeValidationError(
            message=(
                "Session prerequisites not met: no main_dataset exists for this user, "
                "so there is no default session to read. Add data first "
                "(`await cognee.add(...)` or `await cognee.remember(...)`), run inside "
                "a dataset context, or pass an explicit session_id."
            ),
            name="SessionPreconditionError",
        )
    return cast(UUID, datasets[0].id)


async def get_session(
    session_id: str | None = None,
    last_n: int | None = None,
    user: User | None = None,
) -> list[SessionQAEntry]:
    """Return a session's Q&A entries.

    These are the turns stored in the session, by session-aware answers or by
    ``remember()`` QA entries. Each entry carries the question, context and answer, its ``qa_id``, any
    feedback, and the graph node and edge ids the answer used. Pass the
    ``qa_id`` to ``add_feedback`` to rate a turn. ``improve()`` reads the same
    turns to apply those ratings to the graph.

    ``session_id=None`` resolves to the same per-dataset default session the
    write side uses — from the active dataset context, or, for a bare call,
    the caller's existing ``main_dataset``, so a default-session write is
    readable back through this function. A bare call with no main_dataset
    raises: there is no default session before any data was added. Passing
    the literal ``"default_session"`` always reads the global (legacy)
    session.

    Args:
        session_id: Session to read; see above for ``None``. An empty or blank value
            means the same as ``None``; surrounding spaces are removed.
        last_n: If set, return only the latest N entries; otherwise all of them.
        user: User that owns the session. If None, uses session/context user or default user.

    Returns:
        The session's entries. Empty when the session has no entries or
        caching is disabled. Entries that fail validation are skipped with a warning.
    """
    session_id = normalize_session_id(session_id)
    resolved_user = await _resolve_user(user)
    user_id = str(resolved_user.id)

    sm = get_session_manager()
    if session_id is None and sm.dataset_id is None:
        # Bare read outside any dataset context: scope to the caller's
        # main_dataset so the session that dataset-scoped writes used is
        # found. Read-only; raises when no main_dataset exists.
        sm = get_session_manager(dataset_id=await _default_dataset_id(resolved_user))
    raw = await sm.get_session(
        user_id=user_id,
        session_id=session_id,
        last_n=last_n,
        formatted=False,
    )

    if not raw:
        return []

    result: list[SessionQAEntry] = []
    for entry in raw:
        if isinstance(entry, dict):
            try:
                result.append(SessionQAEntry.model_validate(entry))
            except Exception as e:
                logger.warning("get_session: skip invalid entry: %s", e, exc_info=True)
        elif isinstance(entry, SessionQAEntry):
            result.append(entry)
        else:
            logger.warning("get_session: skip non-dict non-SessionQAEntry entry: %s", type(entry))
    return result


async def add_feedback(
    session_id: str,
    qa_id: str,
    feedback_text: str | None = None,
    feedback_score: int | None = None,
    user: User | None = None,
) -> bool:
    """Add or update feedback for a QA entry so ``improve()`` can learn from it.

    The score is stored on the entry, and the entry is marked for feedback
    weighting again, so a re-rated answer is re-applied. When ``improve()``
    runs with this session on a graph backend that supports feedback weights,
    it moves the ``feedback_weight`` of the nodes and edges that answer used
    toward the rating. Graph retrieval in ``recall()`` and ``search()`` blends
    those weights into ranking when ``feedback_influence`` (or the
    ``DEFAULT_FEEDBACK_INFLUENCE`` default) is > 0. An
    explicit score here takes precedence over a rating inferred from the user's
    next message.

    Args:
        session_id: Session identifier; surrounding spaces are removed, and a blank
            one is refused.
        qa_id: QA entry identifier, as returned in ``get_session`` entries.
        feedback_text: Optional free-text feedback.
        feedback_score: Optional rating from 1 (worst) to 5 (best).
            ``feedback_text`` alone does not change graph weights.
        user: User that owns the session. If None, uses session/context user or default user.

    Returns:
        True if the entry was updated, False if the QA entry was not found or
        caching is disabled. Any other failure (unreachable cache, misconfigured
        backend, invalid parameters) raises instead of being reported as False.
    """
    session_id = require_session_id(session_id)
    resolved_user = await _resolve_user(user)
    user_id = str(resolved_user.id)

    sm = get_session_manager()
    return await sm.add_feedback(
        user_id=user_id,
        session_id=session_id,
        qa_id=qa_id,
        feedback_text=feedback_text,
        feedback_score=feedback_score,
    )


async def delete_feedback(
    session_id: str,
    qa_id: str,
    user: User | None = None,
) -> bool:
    """
    Clear feedback for a QA entry (sets feedback_text and feedback_score to None).

    Graph weights an earlier ``improve()`` already moved from this feedback
    are not reverted.

    Args:
        session_id: Session identifier; surrounding spaces are removed, and a blank
            one is refused.
        qa_id: QA entry identifier to clear feedback for.
        user: User that owns the session. If None, uses session/context user or default user.

    Returns:
        True if feedback was cleared, False if the QA entry was not found or
        caching is disabled. Any other failure (unreachable cache, misconfigured
        backend, invalid parameters) raises instead of being reported as False.
    """
    session_id = require_session_id(session_id)
    resolved_user = await _resolve_user(user)
    user_id = str(resolved_user.id)

    sm = get_session_manager()
    return await sm.delete_feedback(
        user_id=user_id,
        session_id=session_id,
        qa_id=qa_id,
    )


async def delete_session(session_id: str, user: User | None = None) -> bool:
    """Delete one session and everything cognee keeps for it.

    Removes the session's Q&A turns, agent-trace steps, session context and
    improve() watermarks from the session cache, its Q&A vectors, and its
    dashboard and per-model usage rows, so it no longer appears in recall,
    improve() or the sessions API. Only the caller's own sessions: the cache
    is keyed by the owning user.

    Lessons already distilled from the session into a dataset are ordinary
    documents and stay; remove them with ``forget(data_id=...)``.

    Args:
        session_id: The session to delete. Required: there is no default, so a blank
            one is refused; surrounding spaces are removed.
        user: User that owns the session. If None, uses session/context user or default user.

    Returns:
        True if the session existed and was deleted, False if nothing was
        stored under it. Raises when session memory is disabled
        (``CACHING=false``) and on any cache or database failure.
    """
    from cognee.modules.session_lifecycle.delete_session import (
        delete_session as delete_session_everywhere,
    )

    session_id = require_session_id(session_id)
    resolved_user = await _resolve_user(user)
    return await delete_session_everywhere(cast(UUID, resolved_user.id), session_id)
