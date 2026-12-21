import json
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, WithJsonSchema

from cognee import __version__ as cognee_version
from cognee.api.codegraph_config_field import (
    CODEGRAPH_CONFIG_DESCRIPTION,
    parse_codegraph_config,
)
from cognee.api.upload_fields import OptionalUploadFile, drop_blank_uploads
from cognee.exceptions import CogneeApiError
from cognee.memory import FeedbackEntry, QAEntry, SkillRunEntry, TraceEntry
from cognee.modules.cognify.processing_mode import (
    DEFAULT_REMEMBER_CHUNKS_PER_BATCH,
    ProcessingMode,
    ProcessingModeError,
    check_processing_request,
    resolve_processing_mode,
)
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

logger = get_logger()

# Swagger UI prefills newly added array items from the ITEM-level example;
# without one it inserts the literal "string". An empty item example keeps
# "Add item" runnable (empty entries are filtered out server-side).
EmptyExampleStr = Annotated[str, WithJsonSchema({"type": "string", "example": ""})]


async def _import_cogx_archives(
    uploads,
    dataset_name,
    dataset_id,
    import_mode,
    user,
    run_in_background: bool = False,
):
    """Import uploaded COGX archive tarballs (produced by ``cognee.push()``)."""
    import tarfile
    import tempfile

    from cognee.modules.migration import COGXArchiveSource, import_memory_source
    from cognee.modules.migration.archive import unpack_archive
    from cognee.modules.migration.sources.base import IMPORT_MODES
    from cognee.modules.pipelines.layers.resolve_authorized_user_datasets import (
        resolve_authorized_user_datasets,
    )

    if import_mode and import_mode not in IMPORT_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown import_mode {import_mode!r}. Expected one of {IMPORT_MODES}.",
        )

    try:
        if not dataset_name:
            # The endpoint contract accepts datasetId in place of datasetName;
            # resolve the name the same way the main remember path does.
            _, authorized_datasets = await resolve_authorized_user_datasets(dataset_id, user)
            dataset_name = authorized_datasets[0].name

        results = []
        for upload in uploads:
            with tempfile.TemporaryDirectory() as temporary_directory:
                archive_root = unpack_archive(upload.file, temporary_directory)
                source = COGXArchiveSource(archive_root, mode=import_mode or "preserve")
                results.append(
                    await import_memory_source(
                        source,
                        dataset_name=dataset_name,
                        user=user,
                        run_in_background=run_in_background,
                    )
                )
        if not results:
            raise HTTPException(status_code=400, detail="No archive files were processed.")

        aggregate = results[-1].to_dict()
        aggregate["items_processed"] = sum(result.items_processed for result in results)
        items = [item for result in results for item in result.items]
        if items:
            aggregate["items"] = items
        return jsonable_encoder(aggregate)
    except HTTPException:
        raise
    except CogneeApiError:
        # Cognee errors (e.g. permission denied) carry their own status code
        # and actionable message; the global handler in cognee/api/client.py
        # returns them.
        raise
    except (ValueError, tarfile.TarError):
        # Log the detail server-side; the response stays generic so exception
        # text / stack frames are not exposed to the caller (CodeQL py/stack-trace-exposure).
        logger.exception("COGX archive import validation error")
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid COGX archive."},
        )
    except Exception:
        logger.exception("COGX archive import error")
        return JSONResponse(
            status_code=409,
            content={"error": "An error occurred during COGX archive import."},
        )


def get_remember_router() -> APIRouter:
    router = APIRouter()

    @router.post(
        "",
        summary="Remember: ingest data and build the knowledge graph (add + cognify + improve)",
        response_model=dict,
    )
    @log_usage(function_name="POST /v1/remember", log_type="api_endpoint")
    async def remember(
        data: list[OptionalUploadFile] = File(default=None),
        raw_data: list[EmptyExampleStr] | None = Form(
            default=None,
            examples=[[]],
            description=(
                "Data given as strings instead of uploads, one entry each: raw text to "
                "remember, a local file or directory path on the server's filesystem or an "
                "s3:// object read with the server's AWS credentials (both refused "
                "over HTTP unless the server sets ACCEPT_LOCAL_FILE_PATH=true), a web URL "
                "to fetch, a GitHub/GitLab repository URL, "
                "which is shallow-cloned and indexed as a code graph (both require "
                "ALLOW_HTTP_REQUESTS=true on the server), or a database connection "
                "string (postgresql://, mysql://, sqlite:///, ...), refused over the "
                "API with 422 DatabaseIngestionDisabled unless the server sets "
                "ALLOW_DATABASE_INGESTION=true, and then only for a database on a "
                "public server, or on a private address when the server also sets "
                "ALLOW_PRIVATE_DATABASE_HOSTS=true (422 DatabaseSourceRefused "
                "otherwise). Combined with 'data': "
                "uploads come first, then these entries; labels and external_metadata "
                "pair with that combined order. Empty entries are ignored. With "
                "content_type='code' every entry is a repository spec (git URL or "
                "server-local repo path) and one code graph is built per entry; "
                "rejected with content_type='skills' or 'cogx-archive', which take "
                "file uploads."
            ),
        ),
        labels: str | None = Form(
            default=None,
            examples=[""],
            description=(
                'Per-file labels, e.g. ["finance", "people", ""] — the Nth label applies '
                "to the Nth uploaded file, one entry per file, an empty entry skips that "
                'file. The comma-separated form "finance,people," is accepted '
                "equivalently (it is what Swagger UI sends when you type a JSON array "
                "here), so labels cannot contain commas unless the client sends real "
                "JSON. Stored on each file's data record and returned when listing "
                "dataset data. A declared repository (content_type='code' or "
                "'treat_as_repository') pairs it with its raw_data entry and gives it to "
                "every record it produces. Rejected with session_id or any other content_type."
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
                "ones; 'node_set' is reserved). Declared repositories pair it like labels. "
                "Rejected with session_id or any other content_type."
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
        datasetId: UUID | Literal[""] | None = Form(default=None, examples=[""]),
        # examples=[""] keeps Swagger try-it-out runnable: without an example,
        # Swagger UI auto-generates the literal "string" and submits it.
        session_id: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "Session to attribute this memory to (e.g. claude-code-1718000000). "
                "When set, the data is stored in the session cache (and bridged into the "
                "permanent graph in the background) and the session appears in the sessions "
                "dashboard. Leave empty for a direct add+cognify."
            ),
        ),
        node_set: list[EmptyExampleStr] | None = Form(
            default=None,
            examples=[[]],
            description=(
                "Tags the ingested data with named node sets (e.g. per-agent or per-project "
                "groups). Extracted graph nodes are linked to these sets, and recall/search "
                "can later be restricted to them via their node_name parameter. Leave empty "
                "to skip tagging."
            ),
        ),
        self_improvement: bool | None = Form(
            default=None,
            description=(
                "False skips automatic improvement after ingestion, or the background "
                "graph bridge for session text. Ingestion/session storage still runs. "
                "Omit to preserve the core default (currently true)."
            ),
        ),
        run_in_background: bool | None = Form(
            default=False,
            description=(
                "If true, the request returns immediately (status 'running' with a "
                "pipeline_run_id) while ingestion and graph building continue server-side — "
                "poll GET /v1/datasets/status to track completion. If false, the request "
                "blocks until the knowledge graph is fully built, which can take minutes "
                "for large files."
            ),
        ),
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
        custom_prompt: str | None = Form(
            default="",
            description=(
                "Replaces the default entity-extraction prompt used during graph building. "
                "Use it to steer which entities and relationships get extracted (e.g. focus "
                "on technical concepts, people, or contracts). Leave empty for the default "
                "prompt."
            ),
        ),
        chunk_size: int | None = Form(
            default=4096,
            description=(
                "Maximum tokens per text chunk during ingestion (default: 4096). Each chunk "
                "is processed by the LLM separately for entity extraction: larger chunks give "
                "more context per extraction but fewer, coarser passes; smaller chunks give "
                "finer-grained extraction at higher LLM cost."
            ),
        ),
        chunks_per_batch: int | None = Form(
            default=None,
            ge=1,
            description=(
                "Number of chunks processed per cognify task batch (default: 36, or 1 when "
                "the effective processing mode is sequential). Controls ingestion "
                "parallelism/throughput; rarely needs changing."
            ),
        ),
        data_per_batch: int | None = Form(
            default=None,
            ge=1,
            description=(
                "Maximum data items cognify processes concurrently (default: 20, or 1 when "
                "the effective processing mode is sequential). Also bounds the add stage, "
                "as it does for the SDK's remember(data_per_batch=...)."
            ),
        ),
        processing_mode: ProcessingMode | None = Form(
            default=None,
            description=(
                "'sequential' makes the cognify stage process one data item and (with the GLiNER "
                "extractor) one runtime batch at a time, for low-memory hosts. 'parallel' keeps "
                "the existing behaviour. Omit to use the server's COGNIFY_PROCESSING_MODE "
                "setting (parallel by default). Does not change the add stage. 'sequential' with "
                "data_per_batch above 1 is rejected with 400 before anything is stored; "
                "chunks_per_batch may be raised with it. Not supported with session_id or "
                "content_type."
            ),
        ),
        ontology_key: list[EmptyExampleStr] | None = Form(
            default=None,
            examples=[[]],
            description=(
                "Keys of previously uploaded ontologies (see /v1/ontologies) to ground "
                "entity extraction. Leave empty to ingest without an ontology."
            ),
        ),
        graph_model: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "JSON-serialised graph model schema (same format as the cognify endpoint), "
                'e.g. {"title": "CompanyGraph", "type": "object", "properties": {...}}. '
                "Must include a top-level 'title' key. Leave empty to use the default "
                "KnowledgeGraph model — a restrictive schema here can produce an empty graph. "
                "Invalid JSON or an unconvertible schema is rejected with 400."
            ),
        ),
        content_type: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "Set to 'skills' to ingest SKILL.md files as dataset-scoped Skill nodes, "
                "or 'code' to index whole code repositories (pass git URLs or server-local "
                "repo paths via 'raw_data') as an architectural code graph through the "
                "enola-backed pipeline. "
                "Leave empty for normal ingestion."
            ),
        ),
        import_mode: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "COGX archive imports only: 'preserve' (default), 'hybrid', or 're-derive'."
            ),
        ),
        skills_text: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "content_type='skills' only: inline SKILL.md markdown to ingest without a file "
                "upload (no-code path). When set and no files are uploaded, it is written to a "
                "temporary SKILL.md and ingested via the normal skills pipeline. Pair with "
                "skill_name to control the resulting skill name."
            ),
        ),
        skill_name: str | None = Form(
            default=None,
            examples=[""],
            description=(
                "content_type='skills' + skills_text only: name/slug for the inline skill "
                "(defaults to 'skill')."
            ),
        ),
        index_vectors: bool | None = Form(
            default=None,
            description=(
                "content_type='code' only: also embed the extracted code facts so "
                "semantic/completion retrievers can see them (requires an embedding "
                "provider). Default false — the code graph pipeline is deterministic "
                "and makes no LLM or embedding calls, and SearchType.CODE uses graph "
                "indexes only."
            ),
        ),
        codegraph_config: str | None = Form(
            default=None,
            examples=[""],
            description=(
                CODEGRAPH_CONFIG_DESCRIPTION + " With 'treat_as_repository' the call takes "
                "repository specs in 'raw_data' and no file uploads, and each repository is "
                "one data item, its id on the result item. Normal ingestion only: rejected "
                "with session_id, and with any content_type but 'code'."
            ),
        ),
        user: User = Depends(get_authenticated_user),
    ):
        """
        Ingest data and build the knowledge graph in a single call.

        This endpoint combines the add and cognify steps. Data is ingested
        first, then automatically processed into a structured knowledge graph.

        ## Request Parameters
        - **data** (List[UploadFile]): Files to upload and process.
        - **raw_data** (Optional[List[str]]): String inputs, one entry each: raw text, a
          local file or directory path on the server or an s3:// object read with the
          server's AWS credentials (both refused over HTTP unless the server sets
          ACCEPT_LOCAL_FILE_PATH=true), a web URL fetched as a page, a GitHub/GitLab
          repository URL, shallow-cloned and indexed as a code graph (both require ALLOW_HTTP_REQUESTS=true on the server), or a database
          connection string (postgresql://, mysql://, sqlite:///, ...). Database
          ingestion is disabled over the API by default: the request fails with
          422 DatabaseIngestionDisabled unless the server sets
          ALLOW_DATABASE_INGESTION=true (the SDK, CLI and MCP server ingest databases
          without the setting). With the setting on, the API admits only a database
          on a public server: a host that is, or resolves to, a loopback, private or
          otherwise non-public address fails with 422 DatabaseSourceRefused, unless
          the server also sets ALLOW_PRIVATE_DATABASE_HOSTS=true, which admits
          loopback and private addresses. Cognee's
          own databases are refused either way, and a sqlite:/// path must be an
          existing file. Uploads come first,
          then raw_data entries; labels and external_metadata pair with that combined
          order. Normal ingestion only — rejected with content_type. At least one of data
          or raw_data is required for normal ingestion.
        - **labels** (Optional[str]): JSON array of per-file labels, e.g.
          ["finance", "people", ""], paired positionally with the uploaded files (one
          entry per file; an empty entry skips that file). Stored on each file's data
          record. A declared repository (content_type='code' or `treat_as_repository`)
          pairs it with its raw_data entry and gives it to every record it produces.
          Rejected with session_id or any other content_type.
        - **external_metadata** (Optional[str]): JSON array of per-file metadata objects,
          e.g. [{"source": "crm"}, null], paired positionally with the uploaded files
          (one entry per file; null or {} skips that file). Merged into each file's
          stored external_metadata. Declared repositories pair it like labels.
          Rejected with session_id or any other content_type.
        - **datasetName** (Optional[str]): Name of the target dataset.
        - **datasetId** (Optional[UUID]): UUID of an existing dataset.
        - **session_id** (Optional[str]): Session to attribute this memory to. When set,
          data is stored in the session cache and bridged into the permanent graph in the
          background; the session is tracked in the sessions dashboard. When omitted,
          data is ingested directly via add + cognify.
        - **node_set** (Optional[List[str]]): Node identifiers for graph organisation.
        - **run_in_background** (Optional[bool]): Run the cognify step asynchronously (default: False).
        - **self_improvement** (Optional[bool]): Run the improve loop after cognify
          (default: True). False gives a plain add + cognify ingestion.
        - **custom_prompt** (Optional[str]): Custom prompt for entity extraction.
        - **chunk_size** (Optional[int]): Maximum tokens per chunk (default: 4096).
        - **chunks_per_batch** (Optional[int]): Chunks per cognify batch (default 36; in sequential mode the COGNIFY_SEQUENTIAL_CHUNKS_PER_BATCH setting, 16 by default).
        - **data_per_batch** (Optional[int]): Data items cognify processes concurrently (default 20; 1 in sequential mode).
        - **processing_mode** (Optional[str]): `sequential` or `parallel`; see the field description. Applies to the cognify stage only.
        - **ontology_key** (Optional[List[str]]): Reference to one or more previously uploaded ontology files to use for knowledge graph construction.
        - **graph_model** (Optional[str]): JSON-serialised graph model schema (same dict format accepted by the cognify endpoint).
        - **content_type** (Optional[str]): Set to "skills" to ingest SKILL.md files as
          Skill nodes, or "code" to index whole repositories — each raw_data entry is
          then a git URL or server-local repo path and one code graph is built per
          entry (poll progress via GET /v1/datasets/status?pipeline=cognify_pipeline);
          each repository is one data item, its id on the result item;
          omit for normal ingestion.
        - **codegraph_config** (Optional[str]): JSON object of options for code repositories:
          `include_documents`, `treat_as_repository`, `repo_credentials`, `index_vectors`,
          `batch_size`. With `treat_as_repository` each raw_data entry is a git URL or
          server-local repo path. `content_type="code"` is a deprecated spelling of
          `{"treat_as_repository": true, "include_documents": false}`.
        - **index_vectors** (Optional[bool]): content_type="code" only — also embed the
          extracted code facts for semantic retrievers (default false, no LLM/embedding
          calls otherwise).

        Either datasetName or datasetId must be provided.
        - **import_mode** (Optional[str]): COGX archive imports only: 'preserve' (default),
          'hybrid', or 're-derive'.
        - **skill_name** (Optional[str]): content_type='skills' + skills_text only: name/slug for
          the inline skill (defaults to 'skill').
        - **skills_text** (Optional[str]): content_type='skills' only: inline SKILL.md markdown to
          ingest without a file upload (no-code path). When set and no files are uploaded, it is
          written to a temporary SKILL.md and ingested via the normal skills pipeline. Pair with
          skill_name to control the resulting skill name.

        ## Error Codes
        - **400 Bad Request**: Neither datasetId nor datasetName provided, unsupported
          content_type, invalid graph_model JSON/schema, or invalid code-ingestion
          combination (no raw_data repository specs, file uploads or session_id with
          content_type="code", index_vectors without it, or local repo paths unless
          the server sets ACCEPT_LOCAL_FILE_PATH=true)
        - **422 Unprocessable Content**: A database connection string in raw_data while
          ALLOW_DATABASE_INGESTION is unset or false (DatabaseIngestionDisabled), or one
          that names cognee's own storage or a server that is not public
          (DatabaseSourceRefused, SqliteSourceRefused)
        - **403 Forbidden**: A server-side path in raw_data while ACCEPT_LOCAL_FILE_PATH is
          unset or false (IngestionError naming the setting)
        - **409 Conflict**: Error during processing
        """
        # Swagger UI submits an untouched file list as one blank part; treat it
        # as "no uploads" (and reject its "string" placeholder with a clear 400).
        data = drop_blank_uploads(data)

        send_telemetry(
            "Remember API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/remember",
                "node_set": node_set,
                "cognee_version": cognee_version,
            },
        )

        if not datasetId and not datasetName:
            raise HTTPException(
                status_code=400,
                detail="Either datasetId or datasetName must be provided.",
            )

        # String inputs join the uploads as one item list, uploads first. Drop
        # empty entries — Swagger UI submits untouched array items as "". For
        # content_type='code' the entries are the repository specs and are
        # consumed by the code branch below instead. The skills and archive
        # paths never run string inputs through add(), so they would be
        # silently dropped there — reject instead.
        raw_items = [item.strip() for item in (raw_data or []) if item and item.strip()]
        code_options = parse_codegraph_config(codegraph_config)
        if code_options and (session_id or (content_type and content_type != "code")):
            raise HTTPException(
                status_code=400,
                detail=(
                    "codegraph_config is only supported for normal ingestion — remove "
                    "session_id and content_type to use it."
                ),
            )
        # A call that declares its repositories, by either spelling: raw_data holds
        # the repository specs, and nothing is uploaded.
        declares_repositories = content_type == "code" or bool(
            code_options.get("treat_as_repository")
        )
        declared_by = (
            "content_type='code'"
            if content_type == "code"
            else "codegraph_config 'treat_as_repository'"
        )
        if raw_items and content_type and content_type != "code":
            raise HTTPException(
                status_code=400,
                detail=(
                    "raw_data is only supported for normal ingestion and content_type='code' "
                    "(repository paths or git URLs) — 'skills' and 'cogx-archive' take file "
                    "uploads."
                ),
            )
        # None (not []) when nothing was sent: the skills and archive paths
        # below distinguish "no uploads" by falsiness either way, and
        # remember() sees the same value it always did.
        if not declares_repositories:
            data = [*(data or []), *raw_items] or None

        # Invalid JSON raises a CogneeApiError (400) via the global handler.
        parsed_labels = parse_labels(labels)
        parsed_metadata = parse_external_metadata(external_metadata)

        # Labels and metadata live on the Data records that add+cognify ingestion
        # creates, declared repositories included (content_type='code'). The
        # session-cache, skills, and archive paths never create those records, so
        # they would be silently dropped — reject instead.
        if (any(parsed_labels or []) or any(entry for entry in (parsed_metadata or []))) and (
            session_id or (content_type and content_type != "code")
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "labels and external_metadata are only supported for normal ingestion "
                    "and declared repositories — remove session_id and content_type to use them."
                ),
            )

        # An ontology grounds entity extraction and the session-cache path never
        # extracts, so the keys would be accepted and silently ignored. The MCP
        # client rejects this too, but a direct HTTP caller bypasses that and the
        # server owns its own invariants. Checked here, beside the labels rule and
        # outside the try below, which rewraps raised errors as a 409.
        if session_id and any(key for key in (ontology_key or [])):
            raise HTTPException(
                status_code=400,
                detail=(
                    "ontology_key is only supported for permanent writes — "
                    "remove session_id to ground extraction with an ontology."
                ),
            )

        # processing_mode / data_per_batch / chunks_per_batch shape the cognify stage. Reject
        # an invalid or conflicting combination here, before any file is stored. Outside the
        # try below, which rewraps raised errors as a 409.
        try:
            check_processing_request(processing_mode, data_per_batch, chunks_per_batch)
        except ProcessingModeError as error:
            # 400, like every other bad-input answer of this app (its global handler reports
            # request validation errors as 400), and like /cognify's answer to the same mistake.
            raise HTTPException(status_code=400, detail=str(error)) from error
        if (session_id or content_type) and (
            processing_mode is not None or data_per_batch is not None
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "processing_mode and data_per_batch only apply to normal ingestion — "
                    "remove session_id and content_type to use them."
                ),
            )
        # The 36 default belongs to parallel mode: it must not mask sequential mode (or a
        # COGNIFY_PROCESSING_MODE=sequential deployment) by being passed as an explicit value.
        if chunks_per_batch is None and resolve_processing_mode(processing_mode) == "parallel":
            chunks_per_batch = DEFAULT_REMEMBER_CHUNKS_PER_BATCH

        # Labels and metadata ride on DataItems, which ingestion unwraps to
        # store them on each file's Data record. A count mismatch raises a
        # CogneeApiError (400), returned by the global handler.
        # Declared repositories pair theirs with the specs, below.
        if not declares_repositories:
            data = pair_labels_with_data(data, parsed_labels, parsed_metadata)

        if content_type == "cogx-archive":
            if not data:
                raise HTTPException(
                    status_code=400,
                    detail="content_type 'cogx-archive' requires an uploaded archive file.",
                )
            return await _import_cogx_archives(
                data,
                datasetName,
                datasetId if datasetId else None,
                import_mode,
                user,
                run_in_background=run_in_background or False,
            )

        if content_type and content_type not in ("skills", "code", "cogx-archive"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported content_type '{content_type}'. "
                    "Use 'skills', 'code', 'cogx-archive', or leave it empty for "
                    "normal ingestion."
                ),
            )

        if index_vectors and content_type != "code":
            raise HTTPException(
                status_code=400,
                detail="index_vectors is only supported with content_type='code'.",
            )

        if declares_repositories:
            if session_id:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "session_id is not applicable to content_type='code'; code graphs "
                        "are stored in the permanent graph, not a session cache."
                    ),
                )
            if data:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{declared_by} does not accept file uploads — pass repository "
                        "paths or git URLs via 'raw_data'. To ingest individual code "
                        "files, upload them under their real filename without it."
                    ),
                )
            # The raw_data entries are the repository specs.
            if not raw_items:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{declared_by} requires at least one repository path or "
                        "git URL in 'raw_data'."
                    ),
                )

            from cognee.tasks.code_graph.resolve_repo import is_remote_repo
            from cognee.tasks.ingestion.save_data_item_to_storage import (
                local_file_paths_accepted,
            )

            # Local paths are read from the server's own filesystem. That is the
            # intended setup for a local server sharing the caller's checkout, but
            # a server that disables local file ingestion must not hand out a
            # read-any-directory primitive through this route either.
            if not local_file_paths_accepted() and any(
                not is_remote_repo(spec) for spec in raw_items
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Local repository paths are not accepted over HTTP on this server "
                        "(set ACCEPT_LOCAL_FILE_PATH=true to allow them) — pass a git URL instead."
                    ),
                )
            # Each spec carries its own label and metadata, which go on every record
            # its repository produces. A count mismatch raises a CogneeApiError (400).
            repo_specs = pair_labels_with_data(raw_items, parsed_labels, parsed_metadata)

        # After the field-specific checks above, so a misused code-only field
        # is reported as such rather than as "nothing to ingest".
        if not content_type and not declares_repositories and not data:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one file in 'data' or one entry in 'raw_data'.",
            )

        # Multipart uploads historically forwarded the core default explicitly;
        # raw_data requests preserve omission so the core remember() default
        # remains authoritative for that path.
        if self_improvement is None and data and not raw_data:
            self_improvement = True

        from cognee.api.v1.ontologies.ontologies import OntologyService
        from cognee.api.v1.remember import remember as cognee_remember

        # Only the form field's JSON text is parsed here. remember() checks the schema
        # before storing anything and raises a CogneeValidationError (400) for a bad one,
        # which the handler below re-raises to the app-level handler.
        graph_model_schema = None
        if graph_model:
            try:
                graph_model_schema = json.loads(graph_model)
            except json.JSONDecodeError as parse_err:
                raise HTTPException(
                    status_code=400,
                    detail=f"graph_model is not valid JSON: {parse_err}",
                )

        try:
            config_to_use = None
            # Drop empty entries — Swagger UI submits untouched array items as "".
            ontology_keys = [key for key in (ontology_key or []) if key]
            if ontology_keys:
                ontology_service = OntologyService()
                # File objects keep the upload's filename and content type so the
                # resolver can pick the right RDF parser (Turtle, JSON-LD, ...).
                ontology_streams = await ontology_service.get_ontology_files(ontology_keys, user)

                from cognee.modules.ontology.ontology_config import Config
                from cognee.modules.ontology.rdf_xml.RDFLibOntologyResolver import (
                    RDFLibOntologyResolver,
                )

                config_to_use: Config = {
                    "ontology_config": {
                        "ontology_resolver": RDFLibOntologyResolver(ontology_file=ontology_streams)
                    }
                }

            result = await cognee_remember(
                # Declared repositories are the payload: there are no uploads.
                repo_specs if declares_repositories else data,
                dataset_name=datasetName,
                session_id=session_id or None,
                user=user,
                dataset_id=datasetId if datasetId else None,
                node_set=[tag for tag in (node_set or []) if tag] or None,
                run_in_background=run_in_background or False,
                documents_only=documents_only,
                **({"cogneeignore_choice": cogneeignore_choice} if cogneeignore_choice else {}),
                **(
                    {"custom_cogneeignore_text": custom_cogneeignore_text}
                    if custom_cogneeignore_text is not None and cogneeignore_choice == "custom"
                    else {}
                ),
                **({"self_improvement": self_improvement} if self_improvement is not None else {}),
                custom_prompt=custom_prompt or None,
                chunk_size=chunk_size,
                chunks_per_batch=chunks_per_batch,
                **({"data_per_batch": data_per_batch} if data_per_batch is not None else {}),
                **({"processing_mode": processing_mode} if processing_mode is not None else {}),
                # Swagger UI submits every rendered form field, so an untouched
                # content_type arrives as "" — treat it as omitted.
                content_type=content_type or None,
                skills_text=skills_text or None,
                skill_name=skill_name or None,
                # index_vectors may only reach remember() for code — it raises
                # for any other content_type, including None. Only when sent: an
                # omitted field must not read as False against a codegraph_config
                # that sets the key.
                **(
                    {"index_vectors": index_vectors}
                    if content_type == "code" and index_vectors is not None
                    else {}
                ),
                **({"codegraph_config": code_options} if code_options else {}),
                **({"config": config_to_use} if config_to_use else {}),
                **({"graph_model": graph_model_schema} if graph_model else {}),
                # HTTP contract: an errored blocking run is reported as the 409
                # body below, not as an exception.
                raise_on_error=False,
            )

            # A blocking run that ended errored must not look like a success
            # to status-code-checking clients.
            if result.status == "errored":
                return JSONResponse(
                    status_code=409,
                    content=jsonable_encoder(result.to_dict()),
                )

            return jsonable_encoder(result.to_dict())
        except CogneeApiError:
            # Cognee errors carry their own status code and actionable message;
            # the global handler in cognee/api/client.py returns them.
            raise
        except ValueError as error:
            logger.exception("Remember endpoint validation error")
            return JSONResponse(
                status_code=409,
                content={"error": f"Invalid request data for remember operation: {error}"},
            )
        except Exception as error:
            logger.exception("Remember endpoint error")
            return JSONResponse(
                status_code=409,
                content={"error": f"An error occurred during remember: {error}"},
            )

    class RememberEntryRequest(BaseModel):
        """JSON body for the typed-entry remember endpoint.

        ``entry`` is a discriminated union — set ``type`` to ``qa``,
        ``trace``, ``feedback``, or ``skill_run`` and include the
        corresponding fields.
        """

        entry: Annotated[
            QAEntry | TraceEntry | FeedbackEntry | SkillRunEntry,
            Field(discriminator="type"),
        ]
        dataset_name: str = "main_dataset"
        dataset_id: UUID | None = Field(
            default=None,
            description=(
                "UUID of an existing writable dataset. Takes precedence over dataset_name "
                "and is required to target a shared dataset by ID."
            ),
        )
        session_id: str | None = Field(
            default=None,
            examples=["claude-code-1718000000"],
            description="Required for qa/trace/feedback entries; optional for skill_run entries.",
        )
        self_improvement: bool | None = Field(
            default=None,
            description=(
                "Accepted for compatibility and ignored: no typed entry, skill_run "
                "included, runs automatic graph improvement. "
                "This does not control explicit skill_improvement."
            ),
        )
        skill_improvement: dict | None = None

        client_event_id: UUID | None = Field(
            default=None,
            description="Stable capture event ID for QA/trace retries. Requires capture_idempotency_v1.",
        )

    @router.post(
        "/entry",
        summary="Remember a session entry (QA, trace, feedback) into the session cache",
        response_model=dict,
    )
    @log_usage(function_name="POST /v1/remember/entry", log_type="api_endpoint")
    async def remember_entry(
        payload: RememberEntryRequest,
        user: User = Depends(get_authenticated_user),
    ):
        """Store a typed memory entry in the session cache.

        Accepts a discriminated union of ``QAEntry``, ``TraceEntry``,
        ``FeedbackEntry``, or ``SkillRunEntry`` and dispatches to the
        matching ``remember`` path. Session-backed entries require
        ``session_id``; ``SkillRunEntry`` can persist with or without one.

        ## Request Parameters
        - **dataset_id** (Optional[UUID]): UUID of an existing writable dataset. Takes precedence
          over dataset_name and is required to target a shared dataset by ID.
        - **dataset_name** (str): Name of the target dataset. Defaults to 'main_dataset'.
        - **entry** (Union[QAEntry, TraceEntry, FeedbackEntry, SkillRunEntry]): Typed memory
          entry (qa, trace, feedback, or skill_run) to store, dispatched by its type field.
        - **self_improvement** (Optional[bool]): Accepted for compatibility and ignored: no typed
          entry, skill_run included, runs automatic graph improvement. This does not control
          explicit skill_improvement.
        - **session_id** (Optional[str]): Required for qa/trace/feedback entries; optional for
          skill_run entries.
        - **skill_improvement** (Optional[dict]): Skill improvement details forwarded to
          remember when recording a skill run.

        - **client_event_id** (Optional[UUID]): Stable event UUID for QA/trace capture retries.
          Requires a SQL cache, an existing writable dataset, and a session bound to that dataset.
          Use different IDs for separate events, even if their payloads are identical.
          Cannot be combined with skill_improvement.

        ## Response
        With client_event_id, returns a stable receipt containing ``status=session_stored``,
        resolved ``dataset_name``, ``dataset_id``, ``session_ids``, ``entry_type``, ``entry_id``,
        ``client_event_id`` and ``payload_hash``. It has no pipeline_run_id, items_processed or
        elapsed_seconds. Authenticated retries return their own original receipt even after
        dataset/session deletion; receipts attest to past acceptance, not current existence.
        Reusing an event ID with different content returns HTTP 409 / capture_payload_conflict.
        A node_set different from the one pinned on the session returns HTTP 409 /
        session_node_set_conflict; start a new session for a different node_set.
        HTTP 400 codes include capture_session_dataset_mismatch, capture_invalid_entry and
        capture_skill_improvement_unsupported. A temporarily unavailable binding/cache returns 503.
        Admission requires write permission (403); unknown dataset names return 404 without creation.

        Without client_event_id, the returned ``RememberResult`` includes ``entry_type`` and
        ``entry_id`` — the ``qa_id``/``trace_id`` returned by the cache
        (or the ``qa_id`` a feedback was attached to). Use this to chain
        feedback to a freshly stored QA.
        """
        send_telemetry(
            "Remember Entry API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/remember/entry",
                "entry_type": payload.entry.type,
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.remember import remember as cognee_remember

        try:
            if payload.client_event_id is not None:
                from cognee.infrastructure.databases.cache.sql.capture import CaptureConflictError
                from cognee.infrastructure.session.capture import (
                    CaptureRequestError,
                    remember_capture,
                )

                if payload.skill_improvement is not None:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": "skill_improvement is not supported for idempotent capture",
                            "code": "capture_skill_improvement_unsupported",
                        },
                    )
                try:
                    return await remember_capture(
                        entry=payload.entry,
                        client_event_id=payload.client_event_id,
                        dataset_name=payload.dataset_name,
                        dataset_id=payload.dataset_id,
                        session_id=payload.session_id,
                        user=user,
                    )
                except CaptureRequestError as error:
                    return JSONResponse(
                        status_code=400, content={"error": str(error), "code": error.code}
                    )
                except CaptureConflictError:
                    return JSONResponse(
                        status_code=409,
                        content={
                            "error": "client_event_id already belongs to another payload",
                            "code": "capture_payload_conflict",
                        },
                    )
            result = await cognee_remember(
                payload.entry,
                dataset_name=payload.dataset_name,
                dataset_id=payload.dataset_id,
                session_id=payload.session_id,
                user=user,
                skill_improvement=payload.skill_improvement,
                **(
                    {"self_improvement": payload.self_improvement}
                    if payload.self_improvement is not None
                    else {}
                ),
            )
            return jsonable_encoder(result.to_dict())
        except ValueError as error:
            # Known validation errors: missing session_id, user not found, etc.
            logger.warning("Remember entry validation failed: %s", error)
            return JSONResponse(status_code=400, content={"error": "Invalid remember request."})
        except RuntimeError as error:
            # Session cache unavailable
            logger.error("Remember entry runtime failure: %s", error)
            return JSONResponse(
                status_code=503,
                content={"error": "Remember service temporarily unavailable."},
            )
        except CogneeApiError:
            # Cognee errors carry their own status code and actionable message;
            # the global handler in cognee/api/client.py returns them.
            raise
        except Exception:
            logger.exception("Remember entry endpoint error")
            return JSONResponse(
                status_code=409,
                content={"error": "An error occurred during remember."},
            )

    return router
