"""HTTP binding of the Open Memory Protocol runtime surface this store offers."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User


class LookupRequest(BaseModel):
    """RUNTIME.md 4.3 ``LookupRequest``; field names are the protocol's."""

    identifier: str = Field(description="The memory's identifier.")
    rev: str | None = Field(
        default=None,
        description="The revision to read. Absent: the current head, one entry per head.",
    )
    origin: str | None = Field(
        default=None,
        description="The origin the identifier belongs to. Absent: this store's own.",
    )


# HTTP status of each ``LookupResponse`` error.
_ERROR_STATUS = {"not_found": 404, "unavailable": 503}


def get_omp_router() -> APIRouter:
    router = APIRouter()

    @router.get(
        "/info",
        summary="Open Memory Protocol capability declaration",
        response_model=dict,
    )
    async def info_endpoint():
        """What this server implements of the Open Memory Protocol runtime.

        Public, like `/health`: it states capabilities and no data.

        ## Response
        `protocol_version`; `runtime.calls` with `true`, `false` or
        `"harness-only"` per call (`lookup` is never `false`);
        `runtime.bindings`; and Cognee's own `cogx_version`, the version of the
        export payload this server reads and writes.
        """
        from cognee.api.v1.omp import omp_info

        return omp_info()

    @router.post(
        "/lookup",
        summary="Read one memory by identifier",
        response_model=dict,
        responses={
            404: {"description": '`{"error": "not_found"}`'},
            503: {"description": '`{"error": "unavailable"}`'},
        },
    )
    async def lookup_endpoint(request: LookupRequest, user: User = Depends(get_authenticated_user)):
        """Return exactly one memory, in every dataset the caller may read.

        ## Request Parameters
        - **identifier** (str): The memory's identifier.
        - **rev** (Optional[str]): The revision to read; absent, the current head.
        - **origin** (Optional[str]): The origin the identifier belongs to; absent,
          this server's own.

        ## Response
        `{"results": [{"memory": {...}, "conflict": "..."}]}`: one entry per head
        when the memory has several, each with the conflict id. The memory object
        never carries `scope`, `access` or `checksum`.

        ## Error Codes
        - **404** `{"error": "not_found"}`: unknown, forgotten, not readable by the
          caller, or a revision whose content is no longer kept. The cases are not
          distinguishable.
        - **503** `{"error": "unavailable"}`: held but still being stored; retry.
        """
        from cognee.api.v1.omp import lookup

        answer = await lookup(request.identifier, request.rev, request.origin, user=user)
        return JSONResponse(status_code=_ERROR_STATUS.get(answer.get("error"), 200), content=answer)

    return router
