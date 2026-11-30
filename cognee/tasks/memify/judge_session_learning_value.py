from uuid import UUID

from cognee.modules.session_distillation.learning_judge import (
    LearningJudgement,
    judge_learning_value,
)
from cognee.modules.users.models import User


async def judge_session_learning_value(
    data: str | list[str],
    dataset: str | UUID | None = None,
    user: User | None = None,
    dry_run: bool = False,
    threshold: float | None = None,
):
    """The learning-value judge as a pipeline task: one judgement per session id.

    ``data`` is a session id or a list of them (the pipeline runner hands a task its
    input whole or in batches). Each session is judged with
    ``cognee.modules.session_distillation.learning_judge.judge_learning_value``,
    which describes the judgement, ``dry_run`` and ``threshold``; a judgement that
    fails raises and fails the task.

    Example::

        from cognee.pipelines import Task
        from cognee.tasks.memify import judge_session_learning_value

        await cognee.run_custom_pipeline(
            tasks=[Task(judge_session_learning_value, dataset="agent_sessions", dry_run=True)],
            data=["claude_1234"],
            dataset="agent_sessions",
        )

    Yields:
        LearningJudgement for each session, in the order given.
    """
    if dataset is None:
        raise ValueError("judge_session_learning_value needs the dataset the lessons land in")
    for session_id in [data] if isinstance(data, str) else data:
        judgement: LearningJudgement = await judge_learning_value(
            session_id, dataset, user, dry_run=dry_run, threshold=threshold
        )
        yield judgement
