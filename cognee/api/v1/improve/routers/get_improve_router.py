from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import Field, model_validator

from cognee import __version__ as cognee_version
from cognee.api.DTO import InDTO
from cognee.exceptions import CogneeApiError
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.improve import ImproveResult
from cognee.modules.session_distillation.learning_judge import LearningJudgement
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.usage_logger import log_usage
from cognee.shared.utils import send_telemetry

logger = get_logger()


# Deprecated (SDK-1115) and removed in the next release: custom memify tasks
# and the options scoping them. improve() runs the tasks as its custom_tasks
# stage; without tasks, data and node_name are ignored.
_LEGACY_IMPROVE_FIELDS = ("extraction_tasks", "enrichment_tasks", "data", "node_name")


class ImprovePayloadDTO(InDTO):
    extraction_tasks: list[str] | None = Field(default=None, examples=[[]], deprecated=True)
    enrichment_tasks: list[str] | None = Field(default=None, examples=[[]], deprecated=True)
    data: str | None = Field(default=None, deprecated=True)
    dataset_name: str | None = Field(default=None)
    dataset_id: UUID | Literal[""] | None = Field(default=None, examples=[""])
    node_name: list[str] | None = Field(default=None, examples=[[]], deprecated=True)
    run_in_background: bool | None = Field(default=False)
    # None follows the server's IMPROVE_GLOBAL_CONTEXT_INDEX (default true).
    build_global_context_index: bool | None = Field(default=None)
    build_truth_subspace: bool | None = Field(default=False)
    review_conflicts: bool | None = None
    # Learning rate for the feedback-weight stage. Omitted (None) means the
    # server's IMPROVE_FEEDBACK_ALPHA applies; the stage's formula is fixed,
    # only the rate is tunable.
    feedback_alpha: float | None = Field(default=None, gt=0, le=1)
    # Session IDs to bridge into the permanent graph. Without them the
    # session-kind stages (feedback weights, Q&A / trace persistence,
    # distillation, preferences, truth subspace) are skipped with
    # ``no_session_ids`` and only the graph-kind stages can run.
    session_ids: list[str] | None = Field(default=None, examples=[[]])


class LearningJudgePayloadDTO(InDTO):
    dataset_id: UUID | None = Field(
        default=None,
        examples=[None],
        description="Dataset UUID. Pass exactly one of dataset_id and dataset_name.",
    )
    dataset_name: str | None = Field(
        default=None,
        examples=["agent_sessions"],
        description="Name of one of your own datasets; use dataset_id for a shared one.",
    )
    session_id: str = Field(
        ...,
        min_length=1,
        examples=["claude_1234"],
        description="One of your own sessions (sessions are stored per user).",
    )
    dry_run: bool = Field(
        default=False,
        description="Judge without moving the judge's watermark and without a record.",
    )
    threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        examples=[None],
        description="Decide 'learn' at this probability. Omit for the server's setting.",
    )

    @model_validator(mode="after")
    def _one_dataset(self):
        if (self.dataset_id is None) == (self.dataset_name is None):
            raise ValueError("Pass exactly one of dataset_id and dataset_name.")
        return self


def get_improve_router() -> APIRouter:
    router = APIRouter()

    @router.post(
        "",
        summary="Improve: enrich and index the graph, optionally bridging sessions into it",
        response_model=ImproveResult,
    )
    @log_usage(function_name="POST /v1/improve", log_type="api_endpoint")
    async def improve(payload: ImprovePayloadDTO, user: User = Depends(get_authenticated_user)):
        """
        Run the self-improvement loop over a dataset and report what each stage did.

        The nine stages run in a fixed order; each first *gates* (declines work it
        cannot do under the current settings, with no LLM calls) and only then runs:
        `feedback_weights`, `persist_session_qa`, `persist_agent_traces`,
        `extract_agent_context`, `distill_sessions`, `update_user_preferences`,
        `build_truth_subspace`, `review_conflicts`, `global_context_index`.
        Stages 1-7 need `sessionIds`; stage 7 is opt-in via `build_truth_subspace`; stages 8
        and 9 run by default and can be switched off per call.

        ## Request Parameters
        - **dataset_name** (Optional[str]): Dataset name.
        - **dataset_id** (Optional[UUID]): Dataset UUID.
        - **extraction_tasks**, **enrichment_tasks**, **data**, **node_name**: Deprecated and
          removed in the next release. Built-in task names still run after the stages (result
          stage `custom_tasks`); `data` and `node_name` scope them and are ignored without
          tasks. Use a custom pipeline instead.
        - **run_in_background** (Optional[bool]): Run all stages as one background
          task and return immediately with `status == "running"` (default: False).
        - **build_global_context_index** (Optional[bool]): Build the global context index.
          Omitted or null follows the server's `IMPROVE_GLOBAL_CONTEXT_INDEX` (default: true);
          false skips the stage for this call.
        - **review_conflicts** (Optional[bool]): Review conflicts using source documents and
          dates. Omitted or null follows `IMPROVE_REVIEW_CONFLICTS` (default true); skipped
          without an LLM.
        - **build_truth_subspace** (Optional[bool]): Build the truth subspace from the
          sessions' distilled learnings (default: False; needs `sessionIds` and a
          backend with truth state).
        - **feedback_alpha** (Optional[float]): Learning rate in (0, 1] for the
          feedback-weight stage. Omitted means the server's `IMPROVE_FEEDBACK_ALPHA`.
        - **sessionIds** (Optional[List[str]]): Session identifiers whose cached memory
          is bridged into the permanent graph.

        Either dataset_name or dataset_id must be provided.

        ## Response
        An `ImproveResult`: `status` (`completed`, `errored`, `skipped`, `running`) and
        one `stages[]` entry per stage, in order, each with `status`
        (`completed` / `already_completed` / `skipped` / `errored`), a `reason` when
        skipped, `counts`, `duration_ms` and the pipeline `run` when the stage is a
        pipeline. A non-fatal stage error is reported inside the body with a 200;
        inspect `status`. A stage that fails because the LLM budget is exhausted
        ends the run: the stages after it are `skipped` with reason
        `budget_exhausted`.

        ## Error Codes
        - **400 Bad Request**: Neither dataset_id nor dataset_name provided
        - **402 Payment Required**: The fatal `persist_session_qa` stage stopped
          on an exhausted LLM budget. Same body as the 409 below.
        - **409 Conflict**: The fatal `persist_session_qa` stage failed — for a
          Cognee error the body carries the abort reason and the partial
          `improve_result` (what ran before the abort); a non-Cognee error
          returns a deliberately generic body (details go to the logs, never
          the wire). Other Cognee errors return their own status codes.
        """
        send_telemetry(
            "Improve API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/improve",
                "cognee_version": cognee_version,
            },
        )

        if not payload.dataset_id and not payload.dataset_name:
            raise HTTPException(
                status_code=400,
                detail="Either datasetId or datasetName must be provided.",
            )

        try:
            from cognee.api.v1.improve import improve as cognee_improve

            improve_kwargs = {}
            if payload.feedback_alpha is not None:
                improve_kwargs["feedback_alpha"] = payload.feedback_alpha

            # model_dump, not attribute access: reading a deprecated field warns.
            legacy = {
                key: value
                for key, value in payload.model_dump(include=set(_LEGACY_IMPROVE_FIELDS)).items()
                if value is not None
            }
            if legacy:
                logger.warning(
                    "POST /v1/improve: %s are deprecated and will be removed in the next release",
                    ", ".join(sorted(legacy)),
                )
                improve_kwargs.update(legacy)

            improve_run = await cognee_improve(
                dataset=payload.dataset_id if payload.dataset_id else payload.dataset_name,
                session_ids=payload.session_ids,
                build_global_context_index=payload.build_global_context_index,
                build_truth_subspace=bool(payload.build_truth_subspace),
                review_conflicts=payload.review_conflicts,
                user=user,
                run_in_background=bool(payload.run_in_background),
                **improve_kwargs,
            )

            return improve_run
        except CogneeApiError as error:
            partial = getattr(error, "improve_result", None)
            if partial is not None:
                # The fatal-stage abort (_abort_run attaches the partial result):
                # the documented 409, with what ran before the abort in the body
                # — the exception alone would reach clients as a bare 500. An
                # abort on an exhausted LLM budget keeps its own 402, so a
                # client can tell "pay" from "retry" by the status alone.
                logger.exception("Improve run aborted by its fatal stage")
                status_code = 402 if getattr(error, "status_code", None) == 402 else 409
                return JSONResponse(
                    status_code=status_code,
                    content={
                        "error": str(getattr(error, "message", None) or error),
                        "improve_result": partial.model_dump(mode="json"),
                    },
                )
            # Other Cognee errors carry their own status code and actionable
            # message; the global handler in cognee/api/client.py returns them.
            raise
        except Exception:
            # Generic body on purpose: an unexpected exception's text can leak
            # internals; the details go to the server log. Config mistakes
            # (e.g. an IMPROVE_STAGES_DISABLED typo) fail loudly at startup
            # instead of reaching this handler per call.
            logger.exception("Improve endpoint error")
            return JSONResponse(
                status_code=409,
                content={"error": "An error occurred during graph improvement."},
            )

    @router.post(
        "/learning-judge",
        summary="Judge whether a session's new turns are worth learning from",
        response_model=LearningJudgement,
    )
    @log_usage(function_name="POST /v1/improve/learning-judge", log_type="api_endpoint")
    async def judge_session_learning_value(
        payload: LearningJudgePayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """
        Decide cheaply whether to run `improve` for a session: one small LLM call over
        the session's turns since the last judgement.

        The session is the caller's own; the dataset is the one its lessons would land
        in and needs read permission. The health endpoint advertises this as the
        `learning_judge_v1` capability.

        ## Request Parameters
        - **dataset_id** (Optional[UUID]): Dataset UUID.
        - **dataset_name** (Optional[str]): Name of one of the caller's own datasets.
          Exactly one of the two must be given.
        - **session_id** (str): The session to judge.
        - **dry_run** (bool): Judge without moving the judge's watermark and without
          writing a record (default: false).
        - **threshold** (Optional[float]): Decide `learn` at this probability, 0 to 1.
          Omitted means the server's `IMPROVE_LEARNING_JUDGE_THRESHOLD` (default 0.5).

        ## Response
        Keys are snake_case.
        - **status**: `judged`, or `no_new_turns` (no LLM call was made)
        - **decision**: `learn` when `probability >= threshold`, else `skip`
        - **probability**: the model's own estimate (0 to 1) that distilling the turns
          would store a lesson; `probability_source` is `self_reported`. Null without
          new turns.
        - **threshold**: the threshold used
        - **worth_learning**, **kinds**, **reason**: the model's yes/no, the lesson
          kinds it expects and one sentence pointing at the turn it relies on
        - **signals**: exact counts over every new turn (tool calls and failures,
          failures followed by a success of the same tool or on the same file, error
          groups and how many were fixed, edited files, verify commands and failures,
          requests starting with a negation, text lengths)
        - **turns_judged**, **turns_left_out**, **tool_calls_left_out**: what the model
          was shown and what the excerpt bounds left out
        - **model**, **llm_called**, **started_at**, **duration_ms**
        - **judged_through**: the qa_id of the last turn covered
        - **watermark_advanced**: false with `dry_run` and without new turns

        A failed or unreadable judgement is an error, never a `skip`, and leaves the
        watermark where it was, so the same turns are judged again on the next call.

        ## Error Codes
        - **404 Not Found**: Dataset doesn't exist or the caller cannot read it
        - **422 Unprocessable Entity**: Neither or both of dataset_id and dataset_name
        - **500 Internal Server Error**: The judgement failed (details in the server
          log); Cognee errors such as an exhausted LLM budget keep their own status
        """
        send_telemetry(
            "Improve API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/improve/learning-judge",
                "cognee_version": cognee_version,
            },
        )

        try:
            from cognee.modules.session_distillation.learning_judge import judge_learning_value

            return await judge_learning_value(
                payload.session_id,
                payload.dataset_id or payload.dataset_name,
                user,
                dry_run=payload.dry_run,
                threshold=payload.threshold,
            )
        except DatasetNotFoundError as error:
            return JSONResponse(status_code=404, content={"message": error.message})
        except CogneeApiError:
            raise
        except Exception:
            # Generic body on purpose, as for improve: details go to the server log.
            logger.exception("Learning-value judge endpoint error")
            return JSONResponse(
                status_code=500,
                content={"error": "The learning-value judgement failed."},
            )

    return router
