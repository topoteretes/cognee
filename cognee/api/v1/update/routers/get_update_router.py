from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, status
from fastapi import UploadFile as UF
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import WithJsonSchema

from cognee import __version__ as cognee_version
from cognee.api.DTO import ErrorResponse
from cognee.api.v1.update.result import UpdateResult
from cognee.exceptions import CogneeApiError
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.utils import send_telemetry

# NOTE: Needed because of: https://github.com/fastapi/fastapi/discussions/14975
#       Once issue is resolved on Swagger side it can be removed.
UploadFile = Annotated[UF, WithJsonSchema({"type": "string", "format": "binary"})]

logger = get_logger()


def get_update_router() -> APIRouter:
    router = APIRouter()

    @router.patch(
        "",
        response_model=UpdateResult,
        responses={
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {
                "model": UpdateResult | ErrorResponse,
                "description": (
                    "The rebuild's cognify run errored (an UpdateResult with status "
                    '"failed", naming the error) or an unexpected error occurred.'
                ),
            },
        },
    )
    async def update(
        data_id: UUID = Query(
            ...,
            description=(
                "UUID of the existing document to update "
                "(returned by GET /api/v1/datasets/{dataset_id}/data)."
            ),
            examples=["9c4e4a4b-2b1a-4f6e-9d3a-1c2b3d4e5f6a"],
        ),
        dataset_id: UUID = Query(
            ...,
            description="UUID of the dataset containing the document to update.",
            examples=["a1b2c3d4-e5f6-7890-abcd-ef1234567890"],
        ),
        data: list[UploadFile] = File(
            ...,
            description=(
                "New version of the document that replaces the existing one. With "
                "chunk_level_diff enabled (default) only the chunks affected by the "
                "edit are replaced; otherwise the document is deleted and re-ingested."
            ),
        ),
        node_set: list[str] | None = Form(
            default=[""],
            examples=[["user_memories"]],
            description=(
                "Node identifiers used to organize and filter data points in the graph. "
                "Omit to keep the document's stored node set; passing one replaces it and "
                "runs the full rebuild."
            ),
        ),
        chunk_level_diff: bool = Query(
            default=True,
            description=(
                "Diff the new content against the stored text and re-ingest only the "
                "affected chunks. Falls back to the full rebuild (memory dropped, row refreshed) "
                "when chunk-level preconditions are not met."
            ),
        ),
        processing_mode: str | None = Form(
            default=None,
            description=(
                "Processing mode of the full rebuild's cognify run ('parallel' or "
                "'sequential'); omit for the server default."
            ),
        ),
        data_per_batch: int | None = Form(
            default=None,
            description="Documents processed at once by the rebuild; must be positive.",
        ),
        chunks_per_batch: int | None = Form(
            default=None,
            description="Chunks per batch in the rebuild; must be positive.",
        ),
        user: User = Depends(get_authenticated_user),
    ):
        """
        Update data in a dataset.

        This endpoint updates existing documents in a specified dataset by providing the data_id of the existing document
        to update and the new document with the changes as the data.
        The document is updated, analyzed, and the changes are integrated into the knowledge graph.

        ## Request Parameters
        - **data_id** (UUID, required, query): UUID of the existing document to update (returned by GET /api/v1/datasets/{dataset_id}/data)
        - **dataset_id** (UUID, required, query): UUID of the dataset containing the document to update
        - **data** (List[UploadFile]): New version of the document that replaces the existing one.
        - **node_set** (Optional[List[str]]): List of node identifiers used to organize and filter
          data points in the knowledge graph. Not an access-control mechanism. Omitted keeps
          the stored node set, label and metadata of the document (the update is a PATCH for
          document metadata); passing it replaces the node set.
        - **chunk_level_diff** (bool, query, default true): Replace only the chunks affected
                 by the edit instead of re-ingesting the whole document.

        ## Response
        One body on every path (`UpdateResult`), a superset of the chunk-level summary
        returned before:
        - **status**: `"incremental"` (chunks replaced), `"unchanged"` (no content change),
          `"full_rebuild"` (memory dropped and rebuilt from the new content) or `"failed"` (the rebuild's
          cognify run errored; `error` says why, and the call can be retried).
        - **regions**, **deleted_chunks**, **added_chunks**, **reused_chunks**,
          **redated_chunks**, **kept_chunks**, **reindexed_chunks**, **total_chunks**:
          the chunk-level counters; `null` on a rebuild, which has no diff.
        - **data_id**, **dataset_id**: the document, the handle to retry with.
        - **duration_seconds**: wall-clock time of the update.
        - **pipeline_run_id**: the run to inspect; `null` for a no-op.
        - **fallback**: set on every rebuild; its `reason` names why the chunk-level path
          did not run (`disabled`, `unsupported_metadata`, `custom_extraction_config`,
          `per_call_db_config`, `unsupported_backend`, `unsupported_chunker`,
          `no_baseline`, `chunks_not_tiling`, `unreadable_text`) and `detail` says it in
          a sentence.
        - **error**: `error_class` and `message` when `status` is `"failed"`.

        ## Error Codes
        - **422 Unprocessable Content**: data_id or dataset_id missing or not a valid UUID
        - **403 Forbidden**: User lacks write permission on the dataset
        - **404 Not Found**: data_id resolves to no document in the dataset
        - **500 Internal Server Error**: the rebuild's cognify run errored (body is the
          `UpdateResult` with status `"failed"`) or an unexpected error occurred

        ## Notes
        - Chunk-level updates keep unaffected chunks, their entities, and their summaries
          untouched; only the edited region is re-extracted.
        """
        send_telemetry(
            "Update API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "PATCH /v1/update",
                "dataset_id": str(dataset_id),
                "data_id": str(data_id),
                "node_set": str(node_set),
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.update import update as cognee_update

        try:
            result = await cognee_update(
                data_id=data_id,
                data=data,
                dataset_id=dataset_id,
                user=user,
                node_set=node_set if node_set and node_set != [""] else None,
                chunk_level_diff=chunk_level_diff,
                processing_mode=processing_mode,
                data_per_batch=data_per_batch,
                chunks_per_batch=chunks_per_batch,
            )

            if result["status"] == "failed":
                # Same body as a success, so the client can read the error and
                # retry this document; the status code still says it failed.
                return JSONResponse(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content=jsonable_encoder(result),
                )
            return result

        except CogneeApiError:
            # Typed API errors (e.g. UpdateTargetNotFoundError -> 404) carry
            # their own status codes — let the app-level handler map them
            # instead of flattening everything into a 500.
            raise
        except ValueError as error:
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content=ErrorResponse(
                    error="Invalid processing options", detail=str(error)
                ).model_dump(),
            )
        except Exception as error:
            logger.exception("Update failed")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error="Internal server error",
                    detail=str(error),
                ).model_dump(),
            )

    return router
