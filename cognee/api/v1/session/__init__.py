import types

from cognee.infrastructure.databases.cache.models import SessionQAEntry
from cognee.modules.session_distillation import (
    DistillationResult,
    LearningJudgement,
    distill_session,
    judge_learning_value,
)

from .session import add_feedback, delete_feedback, delete_session, get_session

session = types.SimpleNamespace(
    get_session=get_session,
    add_feedback=add_feedback,
    delete_feedback=delete_feedback,
    delete_session=delete_session,
    distill_session=distill_session,
    judge_learning_value=judge_learning_value,
)

__all__ = [
    "DistillationResult",
    "LearningJudgement",
    "SessionQAEntry",
    "add_feedback",
    "delete_feedback",
    "delete_session",
    "distill_session",
    "get_session",
    "judge_learning_value",
    "session",
]
