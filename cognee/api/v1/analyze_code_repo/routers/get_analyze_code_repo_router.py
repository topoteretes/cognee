from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import ConfigDict, Field, model_validator

from cognee import __version__ as cognee_version
from cognee.api.DTO import ErrorResponse, InDTO
from cognee.api.v1.analyze_code_repo.analyze_code_repo import CodeAnalysisResult
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.usage_logger import log_usage
from cognee.shared.utils import send_telemetry
from cognee.tasks.code_graph.analysis import ANALYSES


class CodeAnalysisPayloadDTO(InDTO):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"analysis": "check", "params": {"base": "main"}, "dataset": "my_repo"},
                {"analysis": "impact", "params": {"target": "SessionStore"}},
            ]
        },
    )

    analysis: str = Field(description=f"One of: {', '.join(sorted(ANALYSES))}.")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="The analysis's own parameters (snake_case or camelCase); see the "
        "route description for each analysis's fields.",
    )
    dataset: str | None = Field(
        default=None,
        description="Dataset name. Defaults to `main_dataset` when neither `dataset` nor "
        "`datasetId` is given.",
    )
    dataset_id: UUID | None = Field(
        default=None, description="Dataset UUID, alternative to `dataset`."
    )
    data_id: UUID | None = Field(
        default=None,
        description="The `code_repo` data item. Not needed when the dataset holds one repository.",
    )

    @model_validator(mode="after")
    def _one_dataset_reference(self) -> "CodeAnalysisPayloadDTO":
        if self.dataset and self.dataset_id:
            raise ValueError("Provide either dataset or datasetId, not both.")
        return self


def _analyses_description() -> str:
    """One line per analysis: its name, where it runs and its parameters."""
    lines = []
    for name in sorted(ANALYSES):
        model = ANALYSES[name]
        fields = ", ".join(
            f"`{field}`" + ("" if not info.is_required() else " (required)")
            for field, info in model.model_fields.items()
        )
        summary = (model.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
        summary = " ".join(summary.split())
        scopes = " or ".join(sorted(model.scopes))
        lines.append(f"- **{name}** ({scopes}): {summary} Parameters: {fields or 'none'}.")
    return "\n".join(lines)


def get_analyze_code_repo_router() -> APIRouter:
    router = APIRouter()

    @router.post(
        "/analyze",
        summary="Analyze code: run an enola analysis (review, impact, plan, ...) on a repository",
        response_model=CodeAnalysisResult,
        responses={
            403: {"model": ErrorResponse},
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    @log_usage(function_name="POST /v1/code/analyze", log_type="api_endpoint")
    async def analyze_code_repo_endpoint(
        payload: CodeAnalysisPayloadDTO, user: User = Depends(get_authenticated_user)
    ):
        """Run one read-only enola analysis on a code repository of a dataset.

        The repository is the one the dataset's `code_repo` data item points at; a
        request never names a path. A dataset with several repositories is one enola
        cluster: the analyses marked `cluster` below run over all of them, the others
        answer 422 `multi_repository_dataset`. Requires write permission on the
        dataset. A local repository is analysed only where the server would ingest
        that path (`ACCEPT_LOCAL_FILE_PATH`).

        `check` also stores its verdict in the dataset's code graph; read it back with
        `POST /api/v1/search` and `code_query={"operation": "review"}`.

        ## Request Parameters
        - **analysis** (str): Name of the analysis (listed below).
        - **params** (dict): The analysis's own parameters, snake_case or camelCase.
        - **dataset** (Optional[str]): Dataset name; `main_dataset` when neither
          `dataset` nor `datasetId` is given.
        - **datasetId** (Optional[UUID]): Dataset UUID, alternative to `dataset`.
        - **dataId** (Optional[UUID]): The `code_repo` data item. Not needed when the
          dataset holds one repository.

        ## Response
        `output` is enola's JSON (its text for `constraints_lint` and `baseline_show`,
        the JSONL records for `constraints_mine`), `exit_code` enola's exit code
        (`check`: 1 regression, 3 declined; `constraints_lint`: 1 validation problems;
        `baseline_show`: 3 not comparable), `data_ids` the repositories covered,
        `enola_version` the binary that answered, `review` what `check` stored with
        its verdict.

        ## Error Codes
        - **403 Forbidden**: no write permission, or a server path this caller may not use
        - **404 Not Found**: the dataset does not exist or is not accessible
        - **422 Unprocessable Entity**: `code` names the reason: `unknown_analysis`,
          `invalid_argument` (`param` names the field), `no_code_repository`,
          `repository_unavailable`, `not_indexed`, `multi_repository_dataset`,
          `single_repository_dataset`, `shallow_clone`; without a `code`, enola could
          not run the analysis and `detail` carries the tail of its output
          (`EnolaCommandError`)
        """
        send_telemetry(
            "Code Analyze API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/code/analyze",
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.analyze_code_repo import analyze_code_repo

        # Typed errors (CogneeApiError) carry their own status and are rendered
        # by the app-level handler, with `code`/`param` when they have them.
        return await analyze_code_repo(
            payload.analysis,
            payload.params,
            dataset=payload.dataset_id or payload.dataset or "main_dataset",
            data_id=payload.data_id,
            user=user,
        )

    # The analyses and their parameters come from the registry, so the schema
    # cannot drift from what the route accepts.
    router.routes[-1].description += f"\n\n## Analyses\n{_analyses_description()}"

    return router
