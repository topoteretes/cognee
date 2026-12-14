from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import Field

from cognee import __version__ as cognee_version
from cognee.api.DTO import ErrorResponse, InDTO, OutDTO, RetrieverSpecificConfig
from cognee.exceptions import CogneeApiError
from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.search.operations import delete_user_search_history, get_history
from cognee.modules.search.types import SearchResult, SearchType
from cognee.modules.users.methods import get_authenticated_user
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.usage_logger import log_usage
from cognee.shared.utils import send_telemetry

logger = get_logger()


# Note: Datasets sent by name will only map to datasets owned by the request sender
#       To search for datasets not owned by the request sender dataset UUID is needed
class SearchPayloadDTO(InDTO):
    search_type: SearchType = Field(
        default=SearchType.HYBRID_COMPLETION,
        description=(
            "Retrieval strategy. Common values: HYBRID_COMPLETION (default, passages + entities +"
            " LLM answer), GRAPH_COMPLETION (graph context + LLM answer), CODE (deterministic"
            " code graph), RAG_COMPLETION, CHUNKS, SUMMARIES, TEMPORAL, FEELING_LUCKY"
            " (auto-select), AGENTIC_COMPLETION (enables skills/tools/max_iter)."
        ),
    )
    datasets: list[str] | None = Field(
        default=None,
        examples=[["default_dataset"]],
        description=(
            "Dataset names to search. Names only resolve to datasets owned by the caller;"
            " use dataset_ids for datasets shared with you."
        ),
    )
    dataset_ids: list[UUID] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Dataset UUIDs to search (required for datasets shared with you)."
            " When provided, the datasets name list is ignored."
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
            "What the names in node_name are. Omitted: node-set tags (the node_set values"
            " used during add/remember). Otherwise the class name of a graph node type,"
            " such as 'SchemaColumn', 'TextDocument' or 'Entity': the search is scoped to"
            " the named nodes of that type and their one-hop neighbours. Case-sensitive;"
            " an unknown name is a 422."
        ),
    )
    node_name: list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Names to scope the search to, read according to node_type: node-set tags"
            " when node_type is omitted, else the names of nodes of that type"
            " (for SchemaColumn, '<table>:<column>')."
        ),
    )
    top_k: int | None = Field(default=15)
    only_context: bool = Field(
        default=False,
        description=(
            "Return what the LLM would have received instead of its answer. For"
            " completion search types the result is the user prompt (conversation"
            " history, then question plus retrieval context through the retriever's"
            " template, then the session guidance block); the system prompt (the"
            " retriever's task template) is system_prompt_result with verbose=true. The session layer comes from"
            " session_id (the default session when omitted). Retrieval-only types"
            " return their context. No LLM call is made and nothing is written to the"
            " session."
        ),
    )
    session_id: str | None = Field(
        default=None,
        examples=[None],
        description=(
            "Session whose history and guidance feed the completion (or the"
            " only_context prompt). Omit to use the default session."
        ),
    )
    verbose: bool = Field(
        default=False,
        description=(
            "Return detailed result information including the graph representation when available."
        ),
    )
    skills: list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Skill names to load into the agentic retriever."
            " Requires search_type=AGENTIC_COMPLETION; leave null otherwise."
        ),
    )
    tools: list[str] | None = Field(
        default=None,
        examples=[None],
        description=(
            "Whitelist of tool names available to the agentic retriever."
            " Requires search_type=AGENTIC_COMPLETION."
        ),
    )
    max_iter: int | None = Field(
        default=None,
        examples=[None],
        description=(
            "Maximum agentic tool-call iterations before forcing a final answer"
            " (positive integer; AGENTIC_COMPLETION only)."
        ),
    )
    include_references: bool = Field(
        default=False,
        description="Attach source references to completion-type results.",
    )
    code_query: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Structured arguments for search_type=CODE. Set operation to query_facts, "
            "explore, traverse, find_path, impact_analysis, insights, architecture, "
            "delta, capabilities, search, neighbors, subgraph, flows, hubs, or ask "
            "(ask answers a natural-language question with seeds, flows, a one-hop "
            "neighbourhood and file:line citations). Add diagram='mermaid' (or 'dot', or "
            "true) to receive the result rendered as diagram source under "
            "search_result[0].diagram; architecture includes a Mermaid diagram unless "
            "diagram=false. A rejected request answers 422 with a stable 'code' "
            "(unknown_operation, invalid_argument, not_found, ambiguous, no_code_graph, "
            "feature_unavailable) and, when one argument is at fault, its 'param'."
        ),
    )
    max_routed_datasets: int | None = Field(
        default=None,
        ge=1,
        examples=[None],
        description=(
            "How many datasets a search that names no dataset is routed to, for this request "
            "only. Omit to use the server's DATASET_ROUTING_TOP_K (default 3); rejected "
            "together with datasets or dataset_ids."
        ),
    )
    retriever_specific_config: RetrieverSpecificConfig = None


def get_search_router() -> APIRouter:
    router = APIRouter()

    class SearchHistoryItem(OutDTO):
        id: UUID
        text: str
        user: str
        created_at: datetime
        # Null when the search was not scoped to a single dataset.
        dataset_id: UUID | None = None

    class SearchHistoryDeleted(OutDTO):
        queries_deleted: int
        results_deleted: int

    @router.delete(
        "/history",
        summary="Delete the caller's own search history",
        response_model=SearchHistoryDeleted,
        responses={
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    async def delete_search_history(user: User = Depends(get_authenticated_user)):
        """
        Delete the authenticated user's search and recall history.

        Removes every query the caller ran and every result returned to them,
        the rows GET /api/v1/search and GET /api/v1/recall list. Only the
        caller's own history: the endpoint takes no user parameter, so no
        user, admin or tenant owner can delete anyone else's.

        ## Response
        - **queries_deleted**: Query rows removed
        - **results_deleted**: Result rows removed
        """
        send_telemetry(
            "Search API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "DELETE /v1/search/history",
                "cognee_version": cognee_version,
            },
        )
        return await delete_user_search_history(user.id)

    @router.get(
        "",
        summary="List the caller's recent search history",
        response_model=list[SearchHistoryItem],
        responses={
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    async def get_search_history(user: User = Depends(get_authenticated_user)):
        """
        Get search history for the authenticated user.

        This endpoint retrieves the search history for the authenticated user,
        returning a list of previously executed searches with their timestamps.

        ## Response
        Returns a list of search history items containing:
        - **id**: Unique identifier for the search
        - **text**: The search query text
        - **user**: User who performed the search
        - **created_at**: When the search was performed

        ## Error Codes
        - **500 Internal Server Error**: Error retrieving search history
        """
        send_telemetry(
            "Search API Endpoint Invoked",
            user,
            additional_properties={"endpoint": "GET /v1/search", "cognee_version": cognee_version},
        )

        try:
            history = await get_history(user.id, limit=0)

            return history
        except CogneeApiError:
            raise
        except Exception as error:
            logger.exception("get_search_router.get_search_history failed, returning HTTP 500")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error="Internal server error",
                    detail=str(error),
                ).model_dump(),
            )

    @router.post(
        "",
        summary="Search (low level): run one SearchType over the caller's datasets",
        response_model=list[SearchResult] | list,
        responses={
            403: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    @log_usage(function_name="POST /v1/search", log_type="api_endpoint")
    async def search(payload: SearchPayloadDTO, user: User = Depends(get_authenticated_user)):
        """
        Search for nodes in the graph database.

        This endpoint performs semantic search across the knowledge graph to find
        relevant nodes based on the provided query. It supports different search
        types and can be scoped to specific datasets.

        ## Request Parameters
        - **search_type** (SearchType): Type of search to perform (default: HYBRID_COMPLETION). Use AGENTIC_COMPLETION to enable skills, tools and max_iter.
        - **datasets** (Optional[List[str]]): List of dataset names to search within
        - **dataset_ids** (Optional[List[UUID]]): List of dataset UUIDs to search within
        - **query** (str): The search query string
        - **system_prompt** Optional[str]: System prompt to be used for Completion type searches in Cognee
        - **node_type** (Optional[str]): What node_name names. Omitted: node-set tags. Otherwise the class name of a graph node type ('SchemaColumn', 'TextDocument', 'Entity'): the named nodes of that type and their one-hop neighbours. An unknown name is a 422.
        - **node_name** Optional[list[str]]: Names to scope the search to, read according to node_type (node-set tags by default).
        - **top_k** (Optional[int]): Maximum number of results to return (default: 15)
        - **only_context** bool: Return what the LLM would have received instead of its answer. For completion type searches the result is the user prompt (conversation history, then question plus retrieval context through the retriever's template, then the session guidance block); the system prompt (the retriever's task template) is `system_prompt_result` with verbose=true. Retrieval-only types return their context. No LLM call is made.
        - **session_id** (Optional[str]): Session whose history and guidance feed the completion or the only_context prompt; the default session when omitted.
        - **verbose** (bool): Return detailed result information including the graph representation when available (default: false)
        - **skills** (Optional[List[str]]): Skill names to load into the agentic retriever (AGENTIC_COMPLETION only)
        - **tools** (Optional[List[str]]): Tool whitelist for AGENTIC_COMPLETION searches
        - **max_iter** (Optional[int]): Max agentic iterations, must be >= 1 (AGENTIC_COMPLETION only)
        - **include_references** (bool): Attach source references to completion-type results (default: true)
        - **code_query** (Optional[dict]): Structured operation arguments for CODE search
        - **max_routed_datasets** (Optional[int]): How many datasets a search that names no dataset is routed to, for this request only (>= 1; default: the server's DATASET_ROUTING_TOP_K). Rejected with datasets or dataset_ids
        - **retriever_specific_config** (Optional[dict]): Options for the retriever behind search_type, as the SDK's `search(retriever_specific_config=...)` takes them; known keys are checked for type, the token, megabyte and iteration counts also for an upper bound, and an invalid value or `response_model` is rejected with 400

        ## Response
        Returns a list of search results containing relevant nodes from the graph.

        ## Error Codes
        - **402/403/404/409/422**: Cognee errors (payment required, permission
          denied, missing user, session-dataset conflict, prerequisites not met)
          return their own status code and message via the global error handler
        - **500 Internal Server Error**: Unexpected error during search

        ## Notes
        - Datasets sent by name will only map to datasets owned by the request sender
        - To search datasets not owned by the request sender, dataset UUID is needed
        - If dataset_ids is provided, the datasets name list is ignored
        """
        from cognee.modules.search.methods.node_type_resolution import resolve_node_type

        # The wire carries the class name; the SDK takes the class. Resolved before
        # telemetry so only a validated name is ever recorded: an unknown one is a
        # 422 through the global handler and no event is sent, like a body that fails
        # validation.
        node_type = resolve_node_type(payload.node_type)

        send_telemetry(
            "Search API Endpoint Invoked",
            user,
            additional_properties={
                "endpoint": "POST /v1/search",
                "search_type": str(payload.search_type),
                "datasets": payload.datasets,
                "dataset_ids": [str(dataset_id) for dataset_id in payload.dataset_ids or []],
                # Request fields are recorded by size, matching the recall
                # endpoint's convention (see recall.py telemetry).
                "query": len(payload.query or ""),
                "system_prompt": len(payload.system_prompt or ""),
                # The resolved class name; None for the node-set default.
                "node_type": node_type.__name__ if node_type is not NodeSet else None,
                "node_name": len(payload.node_name or []),
                "top_k": payload.top_k,
                "only_context": payload.only_context,
                "session_id": payload.session_id,
                "verbose": payload.verbose,
                "skills": payload.skills,
                "tools": payload.tools,
                "max_iter": payload.max_iter,
                "include_references": payload.include_references,
                "code_query": len(str(payload.code_query)) if payload.code_query else 0,
                "retriever_specific_config": len(payload.retriever_specific_config or {}),
                "cognee_version": cognee_version,
            },
        )

        from cognee.api.v1.search import search as cognee_search

        try:
            results = await cognee_search(
                query_text=payload.query,
                query_type=payload.search_type,
                user=user,
                datasets=payload.datasets
                if not payload.dataset_ids
                else None,  # If dataset_ids are provided, ignore datasets by name to avoid confusion and potential mismatches.
                dataset_ids=payload.dataset_ids,
                system_prompt=payload.system_prompt,
                node_type=node_type,
                node_name=payload.node_name,
                top_k=payload.top_k,
                verbose=payload.verbose,
                only_context=payload.only_context,
                session_id=payload.session_id,
                skills=payload.skills,
                tools=payload.tools,
                max_iter=payload.max_iter,
                include_references=payload.include_references,
                code_query=payload.code_query,
                retriever_specific_config=payload.retriever_specific_config,
                max_routed_datasets=payload.max_routed_datasets,
            )

            return jsonable_encoder(results)
        except CogneeApiError:
            # Cognee errors (permission denied, payment required, prerequisites,
            # session-dataset conflicts, ...) carry their own status code and
            # actionable message; the global handler in cognee/api/client.py
            # returns them to the caller.
            raise
        except Exception as error:
            logger.exception("get_search_router.search failed, returning HTTP 500")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error="Internal server error",
                    detail=str(error),
                ).model_dump(),
            )

    return router
