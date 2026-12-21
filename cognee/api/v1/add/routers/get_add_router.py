from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import WithJsonSchema

from cognee import __version__ as cognee_version
from cognee.api.codegraph_config_field import (
    CODEGRAPH_CONFIG_DESCRIPTION,
    parse_codegraph_config,
)
from cognee.api.DTO import ErrorResponse
from cognee.api.upload_fields import OptionalUploadFile, drop_blank_uploads
from cognee.api.v1.exceptions import DocumentUpdateRequiredError
from cognee.exceptions import CogneeApiError
from cognee.modules.pipelines.models import PipelineRunErrored
from cognee.modules.pipelines.models.PipelineRunInfo import PipelineRunInfo
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.usage_logger import log_usage
from cognee.shared.utils import send_telemetry
from cognee.tasks.ingestion.data_item import (
    pair_labels_with_data,
    parse_external_metadata,
    parse_labels,
)
from cognee.tasks.ingestion.dlt_config import parse_dlt_config

logger = get_logger()

# Swagger UI prefills newly added array items from the ITEM-level example;
# without one it inserts the literal "string". An empty item example keeps
# "Add item" runnable (empty entries are filtered out server-side).
EmptyExampleStr = Annotated[str, WithJsonSchema({"type": "string", "example": ""})]


def get_add_router() -> APIRouter:
    router = APIRouter()

    @router.post(
        "",
        summary="Add (low level): ingest files, text or URLs into a dataset without building the graph",
        response_model=PipelineRunInfo,
        responses={
            400: {"model": ErrorResponse},
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    @log_usage(function_name="POST /v1/add", log_type="api_endpoint")
    async def add(
        data: list[OptionalUploadFile] = File(default=None),
        raw_data: list[EmptyExampleStr] | None = Form(
            default=None,
            examples=[[]],
            description=(
                "Data given as strings instead of uploads, one entry each: raw text to "
                "ingest, a local file or directory path on the server's filesystem or an "
                "s3:// object read with the server's AWS credentials (both refused "
                "over HTTP unless the server sets ACCEPT_LOCAL_FILE_PATH=true), a web URL "
                "to fetch, a GitHub/GitLab repository URL, "
                "which is shallow-cloned and indexed as a code graph by cognify (both "
                "require ALLOW_HTTP_REQUESTS=true on the server), or a database "
                "connection string (postgresql://, mysql://, sqlite:///, ...), refused "
                "over the API with 422 DatabaseIngestionDisabled unless the server sets "
                "ALLOW_DATABASE_INGESTION=true, and then only for a database on a "
                "public server, or on a private address when the server also sets "
                "ALLOW_PRIVATE_DATABASE_HOSTS=true (422 DatabaseSourceRefused "
                "otherwise). Combined with "
                "'data': uploads come first, then these entries; labels and "
                "external_metadata pair with that combined order. Empty entries are "
                "ignored."
            ),
        ),
        labels: str | None = Form(
            default=None,
            examples=[""],
            description=(
                'Per-item labels, e.g. ["finance", "people", ""] — the Nth label applies '
                "to the Nth data item (uploads first, then raw_data entries), one entry "
                "per item, an empty entry skips that item. The comma-separated form "
                '"finance,people," is accepted equivalently (it is what Swagger UI sends '
                "when you type a JSON array here), so labels cannot contain commas unless "
                "the client sends real JSON. Stored on each item's data record and "
                "returned when listing dataset data."
            ),
        ),
        external_metadata: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "JSON array of per-file metadata objects, e.g. "
                '[{"source": "crm", "ticket": 42}, null]. Paired positionally like labels: '
                "the Nth entry applies to the Nth uploaded file (null or {} skips that "
                "file), and one entry per file is required when any is given. Merged into "
                "the file's stored external_metadata (your keys win over loader-derived "
                "ones; 'node_set' is reserved) and returned when listing dataset data."
            ),
        ),
        dlt_config: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "JSON object of options for table sources (CSV files and database "
                'connection strings), e.g. {"primary_key": "id", "write_disposition": '
                '"replace"}. Keys: primary_key, write_disposition, query, '
                "max_rows_per_table, column_value_columns, temporal_columns. Applies to "
                "every table source in the request; an unknown key is rejected."
            ),
        ),
        datasetName: str | None = Form(
            default=None,
            examples=["default_dataset"],
            description=(
                "Name of the target dataset (created if it does not exist). "
                "Required unless datasetId is provided."
            ),
        ),
        # Note: Literal is needed for Swagger use
        datasetId: UUID | Literal[""] | None = Form(
            default=None,
            examples=[""],
            description=(
                "Providing dataset ID is mandatory for sharing a dataset between users. Datasets provided by name will only be resolvable by dataset owner."
            ),
        ),
        node_set: list[str] | None = Form(default=[""], example=[""]),
        run_in_background: bool | None = Form(default=False),
        documents_only: bool = Form(
            default=False,
            description=(
                "If true, repository directory or URL inputs emit only .md, .mdx, "
                "and .html files and skip code and unrelated file types."
            ),
        ),
        cogneeignore_choice: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "FR-0033 folder gate: when a directory target has no .cogneeignore, "
                "'default' creates the standard template at the target, 'custom' creates "
                "custom_cogneeignore_text, 'deny' blocks. Omit to block with remediation."
            ),
        ),
        custom_cogneeignore_text: str | None = Form(
            default=None,
            examples=[""],
            description="File content for cogneeignore_choice='custom' (empty is valid).",
        ),
        codegraph_config: str | None = Form(
            default=None,
            examples=[""],
            description=(
                CODEGRAPH_CONFIG_DESCRIPTION + " add() reads the first three. With "
                "'treat_as_repository' the call takes repository specs in 'raw_data' and "
                "no file uploads; labels and external_metadata pair with the specs and "
                "apply to every record a repository produces."
            ),
        ),
        user: User = Depends(get_authenticated_user),
    ):
        """
        Add data to a dataset for processing and knowledge graph construction.

        This endpoint accepts file uploads and string inputs (text, server-side file
        paths, web URLs, GitHub/GitLab repository URLs) and adds them to a specified
        dataset for processing. The data is ingested, analyzed, and integrated into
        the knowledge graph.

        ## Request Parameters
        - **data** (List[UploadFile]): Files to upload.
        - **raw_data** (Optional[List[str]]): String inputs, one entry each:
          - Raw text to ingest
          - A file, directory or s3:// path read with the server's own access: refused
            over HTTP unless ACCEPT_LOCAL_FILE_PATH=true (then COGNEE_ALLOWED_LOCAL_FILE_ROOTS
            limits where local paths may point)
          - A web URL, fetched as a page (requires ALLOW_HTTP_REQUESTS=true on the server)
          - A GitHub/GitLab repository URL, shallow-cloned and indexed as a code graph
            (same requirement)
          - A database connection string (postgresql://, mysql://, sqlite:///, ...),
            read with the server's own network position. Disabled over the API by
            default: the request fails with 422 DatabaseIngestionDisabled unless the
            server sets ALLOW_DATABASE_INGESTION=true (the SDK, CLI and MCP server
            ingest databases without the setting). With the setting on, the API admits
            only a database on a public server: a host that is, or resolves to, a
            loopback, private or otherwise non-public address fails with 422
            DatabaseSourceRefused, unless the server also sets
            ALLOW_PRIVATE_DATABASE_HOSTS=true, which admits loopback and private
            addresses. Cognee's own databases are refused either way, and a
            sqlite:/// path must be an existing file.
          At least one of data or raw_data is required. Uploads come first, then
          raw_data entries; labels and external_metadata pair with that combined order.
        - **labels** (Optional[str]): JSON array of per-item labels, e.g.
                 ["finance", "people", ""], paired positionally with the data items
                 (one entry per item; an empty entry skips that item). Stored on each
                 item's data record.
        - **external_metadata** (Optional[str]): JSON array of per-item metadata objects,
                 e.g. [{"source": "crm"}, null], paired positionally with the data items
                 (one entry per item; null or {} skips that item). Merged into each
                 item's stored external_metadata.
        - **codegraph_config** (Optional[str]): JSON object of options for code repositories:
                 `include_documents` (false leaves a repository's README and docs out),
                 `repo_credentials` (a token for private repository URLs) and
                 `treat_as_repository` (every raw_data entry is a repository path or git
                 URL, also where none is detected: an ssh remote, a forge URL without .git).
                 A repository's label and external_metadata apply to its manifest and to
                 each of its document records.
        - **dlt_config** (Optional[str]): JSON object of options for table sources (CSV
                 files and database connection strings), e.g. {"primary_key": "id"}.
                 An unknown key is rejected with 400.
        - **datasetName** (Optional[str]): Name of the dataset to add data to
        - **datasetId** (Optional[UUID]): UUID of an already existing dataset
        - **node_set** Optional[list[str]]: List of node identifiers used to organize and filter
          data points in the knowledge graph. Not an access-control mechanism.
        - **run_in_background** (Optional[bool]): Run add pipeline asynchronously (default: False).

        Either datasetName or datasetId must be provided.

        ## Response
        Returns information about the add operation containing:
        - Status of the operation
        - Details about the processed data
        - Any relevant metadata from the ingestion process

        ## Error Codes
        - **400 Bad Request**: Neither datasetId nor datasetName provided, or neither
          data nor raw_data provided
        - **409 Conflict**: A file in the request already exists in the dataset with
          different content. This endpoint never updates a document; send the new
          version to `PATCH /api/v1/update?data_id=...&dataset_id=...` so the document
          keeps its id. Re-adding identical content is a no-op, not an error.
        - **403 Forbidden**: User doesn't have permission to add to dataset
          or a server-side path in raw_data while ACCEPT_LOCAL_FILE_PATH is unset or false
          (IngestionError naming the setting)

        ## Notes
        - To add data to datasets not owned by the user, use dataset_id (when ENABLE_BACKEND_ACCESS_CONTROL is set to True)
        - datasetId value can only be the UUID of an already existing dataset
        """
        # Swagger UI submits an untouched file list as one blank part; treat it
        # as "no uploads" (and reject its "string" placeholder with a clear 400).
        data = drop_blank_uploads(data)

        send_telemetry(
            "Add API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/add",
                "node_set": node_set,
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.add import add as cognee_add

        if not datasetId and not datasetName:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    error="Either datasetId or datasetName must be provided.",
                ).model_dump(),
            )

        # String inputs join the uploads as one item list, uploads first. Drop
        # empty entries — Swagger UI submits untouched array items as "".
        raw_items = [item.strip() for item in (raw_data or []) if item and item.strip()]
        code_options = parse_codegraph_config(codegraph_config)
        if code_options.get("treat_as_repository") and data:
            # Declared repositories are specs, not uploads. Labels and metadata pair
            # with the specs like any other entries, and each repository gives its
            # pair to every record it produces.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "codegraph_config 'treat_as_repository' takes repository paths or git "
                    "URLs via 'raw_data': no file uploads."
                ),
            )
        data = [*(data or []), *raw_items]

        # Labels and metadata ride on DataItems, which ingestion unwraps to
        # store them on each item's Data record. Invalid JSON or a count
        # mismatch raises a CogneeApiError (400), returned by the global handler.
        data = pair_labels_with_data(
            data, parse_labels(labels), parse_external_metadata(external_metadata)
        )
        dlt_options = parse_dlt_config(dlt_config)

        if not data:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    error="Provide at least one file in 'data' or one entry in 'raw_data'.",
                ).model_dump(),
            )

        try:
            add_run = await cognee_add(
                data,
                datasetName,
                user=user,
                dataset_id=datasetId,
                run_in_background=run_in_background or False,
                documents_only=documents_only,
                **({"cogneeignore_choice": cogneeignore_choice} if cogneeignore_choice else {}),
                **(
                    {"custom_cogneeignore_text": custom_cogneeignore_text}
                    if custom_cogneeignore_text is not None and cogneeignore_choice == "custom"
                    else {}
                ),
                node_set=node_set
                if node_set != [""]
                else None,  # Transform default node_set endpoint value to None
                dlt_config=dlt_options,
                **({"codegraph_config": code_options} if code_options else {}),
            )

            if isinstance(add_run, PipelineRunErrored):
                # The failing task's error is carried on ``payload`` (set to
                # ``repr(error)`` by the pipeline runner). Surface it directly so
                # the client gets an actionable message instead of an empty body
                # or the model's repr.
                detail = add_run.payload if isinstance(add_run.payload, str) else None
                return JSONResponse(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    content=ErrorResponse(
                        error="Pipeline run errored",
                        detail=detail or str(add_run),
                    ).model_dump(),
                )
            return add_run
        except DocumentUpdateRequiredError as error:
            # An existing file with new content is an update, which has its own
            # endpoint; say so with the endpoint rather than failing as a 500.
            # Before the CogneeApiError re-raise: this one carries an HTTP
            # wording of its own that the generic handler would not use.
            return JSONResponse(
                status_code=status.HTTP_409_CONFLICT,
                content=ErrorResponse(
                    error="Document already exists; use the update endpoint",
                    detail=error.api_message,
                ).model_dump(),
            )
        except CogneeApiError:
            raise
        except Exception as error:
            logger.exception("Add failed")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error="Internal server error",
                    detail=str(error),
                ).model_dump(),
            )

    return router
