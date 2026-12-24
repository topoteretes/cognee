from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import Field

from cognee import __version__ as cognee_version
from cognee.api.DTO import InDTO
from cognee.exceptions import CogneeApiError
from cognee.modules.improve import ImproveResult
from cognee.modules.improve.config import GlobalContextIndexConfig, ReviewConflictsConfig
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.distillation import DistillationMode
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
    # How much one step of the index build reads and writes. A key left out, or
    # the whole object, means the server's IMPROVE_INDEX_* setting applies.
    global_context_index_config: GlobalContextIndexConfig | None = Field(
        default=None,
        examples=[{"documents_per_page": 50, "rows_per_write": 100}],
        description=(
            "How much one step of the index build holds. The keys inside are snake_case, "
            "'documents_per_page' and 'rows_per_write', as in the SDK; each an integer "
            "of at least 1."
        ),
    )
    build_truth_subspace: bool | None = Field(default=False)
    review_conflicts: bool | None = None
    distillation_mode: DistillationMode | None = None
    # Learning rate for the feedback-weight stage. Omitted (None) means the
    # server's IMPROVE_FEEDBACK_ALPHA applies; the stage's formula is fixed,
    # only the rate is tunable.
    feedback_alpha: float | None = Field(default=None, gt=0, le=1)
    # How much conflict review reads and runs at once. A key left out, or the
    # whole object, means the server's IMPROVE_REVIEW_* setting applies.
    review_conflicts_config: ReviewConflictsConfig | None = Field(
        default=None,
        examples=[{"evidence_rows_per_batch": 1000, "concurrent_batches": 1}],
        description=(
            "How much conflict review reads and runs at once. The keys inside are snake_case, "
            "'evidence_rows_per_batch' and 'concurrent_batches', as in the SDK; each an "
            "integer of at least 1."
        ),
    )
    # Session IDs to bridge into the permanent graph. Without them the
    # session-kind stages (feedback weights, Q&A / trace persistence,
    # distillation, preferences, truth subspace) are skipped with
    # ``no_session_ids`` and only the graph-kind stages can run.
    session_ids: list[str] | None = Field(default=None, examples=[[]])
    # Path of the project's checkout folder on the server, for the quality gate of
    # coding lessons. Read only when the server accepts local file paths.
    checkout: str | None = Field(default=None, examples=[None])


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

        The ten stages run in a fixed order; each first *gates* (declines work it
        cannot do under the current settings, with no LLM calls) and only then runs:
        `feedback_weights`, `persist_session_qa`, `persist_agent_traces`,
        `extract_agent_context`, `distill_sessions`, `update_user_preferences`,
        `build_truth_subspace`, `judge_stored_lessons`, `review_conflicts`,
        `global_context_index`.
        Stages 1-8 need `sessionIds`; stage 7 is opt-in via `build_truth_subspace`; stage 8
        needs `checkout` and coding distillation; stages 9 and 10 run by default and can be
        switched off per call.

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
        - **global_context_index_config** (Optional[object]): How much one step of the
          index build holds, each an integer of at least 1. `documents_per_page`:
          documents one graph read covers (`IMPROVE_INDEX_DOCUMENTS_PER_PAGE`, default
          50). `rows_per_write`: index nodes one write holds and routing rows one step
          copies (`IMPROVE_INDEX_ROWS_PER_WRITE`, default 100). Larger values use more
          memory and make fewer reads and writes; the index stored is the same. A key
          left out takes the server's setting. The keys inside the object are snake_case,
          also when the body is camelCase.
        - **review_conflicts** (Optional[bool]): Review conflicts using source documents and
          dates. Omitted or null follows `IMPROVE_REVIEW_CONFLICTS` (default true); skipped
          without an LLM.
        - **build_truth_subspace** (Optional[bool]): Build the truth subspace from the
          sessions' distilled learnings (default: False; needs `sessionIds` and a
          backend with truth state).
        - **feedback_alpha** (Optional[float]): Learning rate in (0, 1] for the
          feedback-weight stage. Omitted means the server's `IMPROVE_FEEDBACK_ALPHA`.
        - **review_conflicts_config** (Optional[object]): How much conflict review reads
          and runs at once, each an integer of at least 1. `evidence_rows_per_batch`:
          evidence rows one batch reads, so about how many facts are in memory at once
          (`IMPROVE_REVIEW_EVIDENCE_ROWS_PER_BATCH`, default 1000).
          `concurrent_batches`: batches in flight at once; their LLM calls wait together
          and the stored result is the same (`IMPROVE_REVIEW_CONCURRENT_BATCHES`,
          default 1). A key left out takes the server's setting. The keys inside the
          object are snake_case, also when the body is camelCase.
        - **sessionIds** (Optional[List[str]]): Session identifiers whose cached memory
          is bridged into the permanent graph.
        - **distillation_mode** (Optional[str]): Choose `coding` or `default` for this run.
          Omitted or null follows the server's `DISTILLATION_MODE`.
        - **checkout** (Optional[str]): Path of the project's checkout folder on the server.
          In coding mode, when enola can read it, the lessons of the run
          are held to the quality gate and stored with stamps of the code they name, and
          the `distill_sessions` stage reports the stored and rejected lessons in `lessons`.
          Ignored when the server does not accept local file paths.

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
            if payload.distillation_mode is not None:
                improve_kwargs["distillation_mode"] = payload.distillation_mode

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
                global_context_index_config=payload.global_context_index_config or {},
                build_truth_subspace=bool(payload.build_truth_subspace),
                review_conflicts=payload.review_conflicts,
                review_conflicts_config=payload.review_conflicts_config or {},
                checkout=payload.checkout,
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

    return router
