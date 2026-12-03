from datetime import datetime
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field

from cognee import __version__ as cognee_version
from cognee.api.DTO import InDTO, OutDTO, RetrieverSpecificConfig
from cognee.api.sse import SSE_MEDIA_TYPE, sse_headers, wants_event_stream
from cognee.api.v1.recall.recall import RecallResponse
from cognee.api.v1.recall.recall_stream import begin_recall_stream
from cognee.exceptions import CogneeApiError
from cognee.modules.recall.types.RecallCited import ExpandItem
from cognee.modules.search.operations import get_history
from cognee.modules.search.types import SearchResult, SearchType
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.usage_logger import log_usage
from cognee.shared.utils import send_telemetry


class RecallPayloadDTO(InDTO):
    # Omitted or null means auto-route, matching ``cognee.recall`` and the CLI.
    # As in the SDK, a null search_type with session_id and no datasets also
    # lets a session hit short-circuit the graph search; pass a value to pin a
    # strategy and disable that. See docs/recall-vs-search.md.
    search_type: SearchType | None = Field(
        default=None,
        description=(
            "Search strategy, e.g. HYBRID_COMPLETION, GRAPH_COMPLETION, RAG_COMPLETION, CHUNKS. "
            "Omit (or pass null) to let cognee auto-route the query (rule-based, no LLM "
            "call, HYBRID_COMPLETION fallback; see docs/recall-vs-search.md for the rule "
            "table). Pass a value to pin one."
        ),
    )
    datasets: list[str] | None = Field(
        default=None,
        examples=[["default_dataset"]],
        description=(
            "Dataset names to search within. Omit (null) to search all datasets "
            "you have read access to."
        ),
    )
    dataset_ids: list[UUID] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Dataset UUIDs to search within; takes precedence over 'datasets' names "
            "when both are provided. Leave empty to resolve by name."
        ),
    )
    query: str = Field(
        ...,
        examples=["What is in the document?"],
        description="The question to answer. Required; there is no default query.",
    )
    system_prompt: str | None = Field(
        default="Answer the question using the provided context. Be as brief as possible."
    )
    node_type: str | None = Field(
        default=None,
        examples=[None],
        description=(
            "What the names in node_name are. Omitted: node-set tags (the node_set values "
            "passed to /v1/add or /v1/remember). Otherwise the class name of a graph node "
            "type, such as 'SchemaColumn', 'TextDocument' or 'Entity': the graph search is "
            "scoped to the named nodes of that type and their one-hop neighbours, and the "
            "router picks only a search type that applies such a scope. Case-sensitive; "
            "an unknown name is a 422."
        ),
    )
    node_name: list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Names to scope the graph search to, read according to node_type: node-set "
            "tags when node_type is omitted, else the names of nodes of that type (for "
            "SchemaColumn, '<table>:<column>'). Omit to search all nodes."
        ),
    )
    top_k: int | None = Field(default=15)
    only_context: bool = Field(
        default=False,
        description=(
            "Return what the LLM would have received instead of its answer. For"
            " completion search types each item's text is the user prompt (conversation"
            " history, then question plus retrieval context through the retriever's"
            " template, then the session guidance block) and its system_prompt field"
            " carries the retriever's task template. Retrieval-only types return their"
            " context. No LLM call is made and nothing is written to the session."
        ),
    )
    verbose: bool = Field(default=False)
    include_references: bool = Field(
        default=False,
        description="Include source/provenance references in completion results.",
    )
    session_id: str | None = Field(
        default=None,
        examples=[None],
        description=(
            "Session whose cached QA and trace entries should be searched. With "
            "search_type omitted the session becomes a search source: alone it "
            "short-circuits the graph on a hit, alongside datasets both contribute. "
            "Pinning search_type leaves the graph as the only source. An empty or "
            "blank value means no session, the same as null; surrounding spaces are removed."
        ),
    )
    scope: str | list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Which memory sources to include: 'graph', 'session', 'session_first', "
            "'trace', 'session_context', 'tools', 'code', 'all', 'auto', or a list of "
            "these. Defaults to 'auto' (session first when session_id is set, else "
            "graph). 'session_first' asks for that short-circuit explicitly — a session "
            "hit answers alone — instead of getting it by omitting search_type. "
            "'tools' and 'code' are explicit opt-in only — never implied by 'auto' or "
            "'all'. 'tools' requires TOOL_CALLS_ENABLED on the server; 'code' runs a "
            "deterministic code-graph query (see code_query) and tags results "
            "source='code'."
        ),
    )
    tool_connections: list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Names of authorized external database connections for the 'tools' scope. "
            "Omit to use every connection visible to the caller."
        ),
    )
    stream: bool | None = Field(
        default=None,
        description=(
            "Stream the answer as server-sent events. When omitted, the "
            "`Accept` header decides: streaming happens only for a client that "
            "ranks `text/event-stream` above `application/json`, so `*/*` and "
            "the two listed together both stay on the JSON response."
        ),
    )
    tools_trigger: str = Field(
        default="always",
        description=(
            "When the 'tools' scope runs: 'always', or 'on_empty' to query the "
            "external database only when every other requested source returned nothing."
        ),
    )
    code_query: dict | None = Field(
        default=None,
        examples=[None],
        description=(
            "'code' scope only: structured operation and arguments for the "
            "deterministic code-graph query (same format and operations as /v1/search "
            'code_query, e.g. {"operation": "impact_analysis", "seeds": ["UserService"]} '
            'or {"operation": "ask", "question": "where are tokens validated?"}). '
            "Omit to run the default 'explore' operation with the query text as seed. "
            "A seed the code graph cannot resolve, a dataset without a code graph, or "
            "flows on a graph without them contribute no results rather than failing "
            "the recall; an unknown operation or invalid argument answers 422 with a "
            "stable 'code' and 'param'."
        ),
    )
    result_mode: Literal["full", "cited"] = Field(
        default="full",
        description=(
            "'full' returns results as before. 'cited' returns the only_context "
            "HYBRID_COMPLETION prompt with a tag line, "
            "[mem:<kind>/<dataset_id>/<record_id>@<version>], before every passage, entity "
            "and fact, and the tagged records (rank, score, distance, chars, version, "
            "conflicts, passage sources) in metadata.records. Requires only_context=true and "
            "graph-only sources. A dataset without passages (a code graph) is left out. With "
            "access control off and several datasets the tags leave the dataset out: "
            "[mem:<kind>/<record_id>@<version>]."
        ),
    )
    expand_items: list[ExpandItem | str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Records to read by id later (1 to 20), each a tag as the cited prompt shows it "
            "or {dataset_id, record_kind, record_id}. Read by id alone: the query, top_k, "
            "node_name and datasets are ignored, so send an empty query. An entity comes "
            "back with every one-hop edge and its sources. A passage's version matches the "
            "cited one when retriever_specific_config is the cited call's. One result per "
            "item, in request order; each result's metadata.status is 'available', "
            "'missing' or 'forbidden'."
        ),
    )
    record_context_usage: bool = Field(
        default=False,
        description="Opt in to stamping returned guidance as used; default recall is read-only.",
    )
    context_profile: str = Field(
        default="qa",
        description=(
            "Profile to render for the 'session_context' scope: 'qa' (conversational) or "
            "'agent' (tool/workflow). Ignored by other scopes."
        ),
    )
    response_schema: dict | None = Field(
        default=None,
        examples=[None],
        description=(
            "JSON Schema for structured completion output (typically "
            "MyModel.model_json_schema()). The completion is validated against it "
            "and each result carries the validated payload in its 'structured' "
            "field. Supported by completion-style search types only. Structural "
            "subset: objects, primitives, arrays, enums, optionals, $defs "
            "references; value constraints (minLength, ...) are not enforced "
            "server-side."
        ),
    )
    retriever_specific_config: RetrieverSpecificConfig = None


def get_recall_router() -> APIRouter:
    router = APIRouter()

    class RecallHistoryItem(OutDTO):
        id: UUID
        text: str
        user: str
        created_at: datetime
        # Null when the recall was not scoped to a single dataset.
        dataset_id: UUID | None = None

    @router.get(
        "",
        summary="List the caller's recent recall history",
        response_model=list[RecallHistoryItem],
    )
    async def get_recall_history(user: User = Depends(get_authenticated_user)):
        """Get search/recall history for the authenticated user."""
        send_telemetry(
            "Recall API Endpoint Invoked",
            user,
            additional_properties={"endpoint": "GET /v1/recall", "cognee_version": cognee_version},
        )

        try:
            history = await get_history(user.id, limit=0)
            return history
        except CogneeApiError:
            raise
        except Exception:
            logger = get_logger()
            logger.exception("Recall history error")
            return JSONResponse(
                status_code=500,
                content={"error": "An error occurred while fetching recall history."},
            )

    @router.post(
        "",
        summary="Recall: query memory with auto-routed search type and session-first lookup",
        response_model=list[RecallResponse],
    )
    @log_usage(function_name="POST /v1/recall", log_type="api_endpoint")
    async def recall(
        payload: RecallPayloadDTO,
        request: Request,
        user: User = Depends(get_authenticated_user),
    ):
        """
        Recall information from the knowledge graph.

        This is a memory-oriented alias for the search endpoint. All search
        types and options from v1 are supported.

        ## Request Parameters
        Field names are shown camelCased in the schema (e.g. searchType, datasetIds,
        topK); both camelCase and snake_case are accepted.

        - **search_type** (Optional[SearchType]): Type of search to perform. Omit
          (default: null) to auto-route the query with the rule-based router
          (HYBRID_COMPLETION fallback); pass a value to pin one.
        - **datasets** (Optional[List[str]]): Dataset names to search within
        - **dataset_ids** (Optional[List[UUID]]): Dataset UUIDs to search within;
          take precedence over dataset names when both are provided
        - **query** (str): The search query string
        - **system_prompt** (Optional[str]): System prompt for completion searches
        - **node_type** (Optional[str]): What node_name names. Omitted: node-set
          tags. Otherwise the class name of a graph node type ('SchemaColumn',
          'TextDocument', 'Entity'): the named nodes of that type and their one-hop
          neighbours. An unknown name is a 422.
        - **node_name** (Optional[List[str]]): Names to scope the graph search to,
          read according to node_type (node-set tags by default)
        - **top_k** (Optional[int]): Maximum results (default: 15)
        - **only_context** (bool): Return what the LLM would have received instead of
          its answer — for completion types each item's text is the user prompt
          (conversation history, question plus retrieval context, session guidance)
          and its system_prompt field the retriever's task template; retrieval-only
          types return their context
        - **verbose** (bool): Verbose output
        - **include_references** (bool): Include source/provenance references in
          completion results (default: true)
        - **stream** (Optional[bool]): Stream the answer as server-sent events
          (`text/event-stream`). Defaults to content negotiation on `Accept`.
        - **session_id** (Optional[str]): Session whose cached QA and trace entries
          should be searched
        - **scope** (Optional[str | List[str]]): Memory sources to include: "graph",
          "session", "session_first", "trace", "session_context", "tools", "code",
          "all", "auto", or a list of these (default: "auto" — session first when
          session_id is set, else graph). "session_first" requests that short-circuit
          explicitly rather than by omitting searchType. "code" is explicit opt-in only
          and returns deterministic code-graph facts tagged source="code"
          (e.g. scope=["graph", "code"])
        - **code_query** (Optional[dict]): "code" scope only — operation and arguments
          for the code-graph query (same format as /v1/search code_query); omit for
          the default "explore" with the query text as seed
        - **response_schema** (Optional[dict]): JSON Schema for structured
          completion output; validated results land in each result's
          ``structured`` field. 422 on schemas outside the supported subset.
        - **retriever_specific_config** (Optional[dict]): Options for the retriever
          behind search_type, as the SDK's ``recall(retriever_specific_config=...)``
          takes them; known keys are checked for type and upper bound, and an invalid
          value or ``response_model`` is rejected with 400 (send response_schema).
        - **contextProfile** (str): Profile to render for the 'session_context' scope: 'qa'
          (conversational) or 'agent' (tool/workflow). Ignored by other scopes. Defaults to 'qa'.
        - **toolConnections** (Optional[List[str]]): Names of authorized external database
          connections for the 'tools' scope. Omit to use every connection visible to the caller.
        - **toolsTrigger** (str): When the 'tools' scope runs: 'always', or 'on_empty' to query the
          external database only when every other requested source returned nothing. Defaults to
          'always'.
        - **resultMode** (str): 'full' (default) or 'cited'. 'cited' needs onlyContext=true and
          graph-only sources, runs HYBRID_COMPLETION and returns the regular prompt with a tag
          line, [mem:<kind>/<dataset_id>/<record_id>@<version>], before every passage, entity
          and fact, and the tagged records (rank, score, distance, chars, version, conflicts,
          and passage sources) in metadata.records. An ontology concept the query names is
          shown without a tag. A request hybrid would hand to GRAPH_COMPLETION (a typed
          nodeType, or a server started with DEFAULT_FEEDBACK_INFLUENCE > 0) answers 422
          CitedRequiresHybridError; a dataset without passages is left out, and the 422 comes
          only when no searched dataset has any. With access control off and several datasets
          the tags leave the dataset out. Servers that support it list
          "recall_cited_v1" in GET /health capabilities.
        - **expandItems** (Optional[List[str | dict]]): 1 to 20 records to read by id later,
          each a tag as the cited prompt shows it or {datasetId, recordKind, recordId}
          (snake_case too). Records are read by id alone; the query, topK, nodeName and
          datasets are ignored (send an empty query), and an entity comes back with every
          one-hop edge and its sources. A passage's version matches the cited one when
          retrieverSpecificConfig is the cited call's. One result per item, in request
          order; each result's metadata.status is 'available', 'missing' or 'forbidden'.
          Not combined with resultMode='cited'.

        ## Error Codes
        - **402/403/404/409/422**: Cognee errors (payment required, permission
          denied, missing user, session-dataset conflict, prerequisites not met) return their own
          status code and message via the global error handler
        - **409 Conflict**: Unexpected non-Cognee error during recall
        """
        send_telemetry(
            "Recall API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/recall",
                "search_type": str(payload.search_type.value) if payload.search_type else "auto",
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.recall import recall as cognee_recall
        from cognee.modules.recall.methods.model_from_json_schema import model_from_json_schema
        from cognee.modules.search.methods.node_type_resolution import resolve_node_type

        response_model = (
            model_from_json_schema(payload.response_schema)
            if payload.response_schema is not None
            else None
        )
        # The wire carries the class name; the SDK takes the class. Resolved before
        # the recall so an unknown name is a 422 on both transports.
        node_type = resolve_node_type(payload.node_type)

        # One call, two transports: the streaming path must not build its own
        # argument list, or the two drift the moment a parameter is added.
        def _run_recall():
            return cognee_recall(
                query_text=payload.query,
                query_type=payload.search_type,
                user=user,
                datasets=payload.datasets,
                dataset_ids=payload.dataset_ids,
                system_prompt=payload.system_prompt,
                node_type=node_type,
                node_name=payload.node_name,
                top_k=payload.top_k,
                verbose=payload.verbose,
                only_context=payload.only_context,
                session_id=payload.session_id,
                scope=payload.scope,
                context_profile=payload.context_profile,
                record_context_usage=payload.record_context_usage,
                include_references=payload.include_references,
                response_model=response_model,
                tool_connections=payload.tool_connections,
                tools_trigger=payload.tools_trigger,
                code_query=payload.code_query,
                result_mode=payload.result_mode,
                expand_items=payload.expand_items,
                retriever_specific_config=payload.retriever_specific_config,
            )

        streaming = wants_event_stream(request.headers.get("accept"), payload.stream)

        try:
            if streaming:
                # Negotiated inside this handler rather than on a route of its
                # own: anything mounted separately would miss the dependencies
                # attached to this path — on Cloud that includes the pre-flight
                # credit guard, so a separate endpoint would answer for free.
                #
                # Inside the same try as the JSON path on purpose. begin_recall_stream
                # waits for the recall to produce output or fail, and re-raises a
                # failure unchanged, so the handlers below give a streamed request
                # the same 402/403/409/422 the JSON one would have received.
                started = await begin_recall_stream(_run_recall)
                return StreamingResponse(
                    started.frames(), media_type=SSE_MEDIA_TYPE, headers=sse_headers()
                )

            results = await _run_recall()
            return jsonable_encoder(results)
        except CogneeApiError:
            # Cognee errors carry their own status code and actionable message;
            # the global handler in cognee/api/client.py returns them.
            raise
        except ValueError as error:
            # normalize_scope rejects unknown scope names with ValueError;
            # surface it as a 422 with the valid values instead of an opaque
            # 409. The message is rebuilt here rather than echoed from the
            # exception: any ValueError raised deeper in the recall path lands
            # in this handler too, and its text must not reach the client.
            from cognee.memory.entries import _VALID_SCOPES

            logger = get_logger()
            logger.warning("Recall request validation failed: %s", error)
            return JSONResponse(
                status_code=422,
                content={
                    "error": "Invalid recall request. If a scope was given, valid values are: "
                    f"{sorted(_VALID_SCOPES)}."
                },
            )
        except Exception:
            logger = get_logger()
            logger.exception("Recall endpoint error")
            return JSONResponse(
                status_code=409,
                content={"error": "An error occurred during recall."},
            )

    return router
