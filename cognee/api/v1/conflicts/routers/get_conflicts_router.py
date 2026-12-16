"""Inspect competing facts and record the dataset's accepted information."""

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import Field

from cognee.api.DTO import InDTO
from cognee.modules.conflicts.methods import list_conflicts, resolve_conflict
from cognee.modules.conflicts.models import ConflictDetail
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User


class ResolveConflictRequest(InDTO):
    dataset_id: UUID = Field(
        description="Dataset containing the conflict. Requires write permission."
    )
    selected_fact_id: UUID | None = Field(
        default=None,
        description="Fact id from the conflict's facts list to accept. Send this or "
        "explanation, never both.",
    )
    reason: str | None = Field(
        default=None, description="Optional note on why selectedFactId was accepted."
    )
    fact_ids: list[UUID] | None = Field(
        default=None,
        description="The ids of the facts the conflict listed when the explanation was "
        "written. Required with explanation, refused with selectedFactId.",
    )
    explanation: str | None = Field(
        default=None,
        description="Why several of the listed facts are correct, or what is correct when "
        "none is. Send this or selectedFactId, never both. Written from the next release; "
        "until then it returns 422 ExplanationsNotEnabled.",
    )


def get_conflicts_router() -> APIRouter:
    router = APIRouter()

    @router.get("", response_model=list[ConflictDetail])
    async def get_conflicts(
        dataset_id: UUID = Query(description="Dataset to inspect. Requires read permission."),
        status: Literal["resolved", "unresolved"] | None = Query(default=None),
        user: User = Depends(get_authenticated_user),
    ):
        """List conflicts, candidate fact ids, source evidence and previous decisions.

        A dataset with no matching FactConflict nodes returns an empty list. A caller
        without read permission on the dataset gets 403.

        ## Query Parameters
        - **dataset_id** (UUID): Dataset to inspect. Requires read permission.
        - **status** (Optional[Literal['resolved', 'unresolved']]): Restricts the listing to
          conflicts in that state; omitted, conflicts in both states are returned. One of:
          'resolved', 'unresolved'.
        """
        return await list_conflicts(dataset_id, status=status, user=user)

    @router.post("/{conflict_id}/resolve", response_model=ConflictDetail)
    async def choose_fact(
        conflict_id: UUID,
        request: ResolveConflictRequest,
        user: User = Depends(get_authenticated_user),
    ):
        """Accept one competing fact, or explain why the listed facts stand, and mark the
        conflict resolved.

        Send exactly one of selectedFactId and explanation; a request with neither, with
        both, with a blank explanation, or with a reason next to an explanation returns
        422, and an explanation whose factIds are not the facts the conflict lists now
        returns 409. With selectedFactId the other facts are rejected: they remain stored for
        inspection, but normal retrieval uses the selected information. With explanation
        nothing is rejected: it closes the conflict and retrieval presents it next to
        the listed facts.

        Repeating a decision over the same facts is idempotent; a choice repeated after a
        review listed new evidence also rejects that evidence. Deciding again revises the
        decision. Automatic conflict review preserves the user decision.
        A caller without write permission on the dataset gets 403.

        ## Path Parameters
        - **conflict_id** (UUID): Id of the FactConflict to resolve (from GET
          /api/v1/conflicts). It must exist in the dataset named by datasetId; otherwise the
          request returns 404.

        ## Request Parameters
        - **datasetId** (UUID): Dataset containing the conflict. Requires write permission.
        - **factIds** (Optional[List[UUID]]): The ids of the facts the conflict listed when
          the explanation was written; required with explanation. If the conflict lists
          other facts now, the request returns 409: read it again and resend.
        - **explanation** (Optional[str]): Why several of the listed facts are correct, or
          what is correct when none is. Send it instead of selectedFactId. Written from the
          next release; until then it returns 422 ExplanationsNotEnabled.
        - **reason** (Optional[str]): Optional note on why selectedFactId was accepted.
        - **selectedFactId** (Optional[UUID]): Fact id from the conflict's facts list to
          accept; any other id returns 422. Send it instead of explanation.
        """
        return await resolve_conflict(
            conflict_id,
            dataset_id=request.dataset_id,
            selected_fact_id=request.selected_fact_id,
            reason=request.reason,
            explanation=request.explanation,
            fact_ids=request.fact_ids,
            user=user,
        )

    return router
