"""
Cognee Client abstraction that supports both direct function calls and HTTP API calls.

This module provides a unified interface for interacting with Cognee, supporting:
- Direct mode: Directly imports and calls cognee functions (default behavior)
- API mode: Makes HTTP requests to a running Cognee FastAPI server
"""

import asyncio
import base64
import hashlib
import http.cookiejar
import io
import json
import mimetypes
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
from starlette.datastructures import UploadFile

from cognee.shared.logging_utils import get_logger

try:
    from .server_utils import (
        RecallState,
        classify_recall_state,
        normalize_delete_mode,
        validate_top_k,
    )
except ImportError:
    from server_utils import (
        RecallState,
        classify_recall_state,
        normalize_delete_mode,
        validate_top_k,
    )

try:
    from .retrieval_utils import get_chunk_neighbors_from_graph, get_document_from_graph
except ImportError:
    from retrieval_utils import get_chunk_neighbors_from_graph, get_document_from_graph

try:
    from .caller import CLOUD_CALLER, caller_user_kwargs, get_caller_token, get_caller_user
except ImportError:
    from caller import CLOUD_CALLER, caller_user_kwargs, get_caller_token, get_caller_user

logger = get_logger()

# Read-only GETs (dataset list/status) should fail fast rather than inherit the
# 300s client timeout intended for long POSTs like cognify: a hung or black-holed
# GET would otherwise freeze the caller for a full 5 minutes.
READ_TIMEOUT_SECONDS = 30.0
# Session writes (a Q&A turn is embedded on the way in, a deletion clears the
# session's vectors) are quick but not as quick as a read.
SESSION_WRITE_TIMEOUT_SECONDS = 60.0
# The time windows GET /api/v1/sessions takes as `range`; "all" has no start.
SESSION_RANGES = {"24h": timedelta(hours=24), "7d": timedelta(days=7), "30d": timedelta(days=30)}


class CogneeRequestError(httpx.HTTPStatusError):
    """A Cognee API answered with an error, with the server's own reason.

    An ``httpx.HTTPStatusError``, like ``raise_for_status()``'s, so callers that
    handle those keep working (the hosted server resets a stale tenant on them);
    its message adds the reason ``raise_for_status()`` leaves out.
    """

    def __init__(self, message: str, response: httpx.Response):
        super().__init__(message, request=response.request, response=response)

    @property
    def status_code(self) -> int:
        return self.response.status_code


def _raise_for_status(response: httpx.Response, action: str) -> None:
    """Raise ``CogneeRequestError`` for a non-2xx answer, quoting its reason."""
    if response.is_success:
        return
    try:
        body: Any = response.json()
    except ValueError:
        body = response.text
    detail: Any = body
    if isinstance(body, dict):
        detail = body.get("error") or body.get("detail") or body.get("message") or ""
    if not isinstance(detail, str):
        detail = json.dumps(detail, default=str)
    detail = " ".join(detail.split())[:300]
    reason = f": {detail}" if detail else ""
    raise CogneeRequestError(f"{action} failed (HTTP {response.status_code}){reason}", response)


def _detail_404(response: httpx.Response) -> Any:
    """The JSON ``detail`` of a 404, or None for any other answer."""
    if response.status_code != 404:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("detail") if isinstance(body, dict) else None


def _is_missing_route(response: httpx.Response) -> bool:
    """A 404 from routing (FastAPI's bare "Not Found"): a server without the
    sessions API, not a session that does not exist."""
    return _detail_404(response) == "Not Found"


def _is_no_such_session(response: httpx.Response) -> bool:
    """The sessions endpoints' own 404 for a session the caller does not have.

    Any other 404 (a gateway's for a tenant that is gone, with an empty body) is
    an error, not an answer: it must raise rather than read as "no session".
    """
    return _detail_404(response) == "session not found"


def _session_path(session_id: str) -> str:
    return f"/api/v1/sessions/{quote(session_id, safe='')}"


def _status_values(tree: Any) -> Any:
    """Replace the SDK's ``PipelineRunStatus`` members with their string values.

    API mode receives these values as strings over HTTP. Direct mode returns the
    same form, so callers such as ``classify_recall_state`` see one shape.
    """
    if isinstance(tree, dict):
        return {key: _status_values(value) for key, value in tree.items()}
    return getattr(tree, "value", tree)


def _default_recall_system_prompt() -> str | None:
    """Return the server-side default synthesis prompt for recall, if configured.

    Opt-in via environment:
      COGNEE_MCP_RECALL_SYSTEM_PROMPT       inline prompt text
      COGNEE_MCP_RECALL_SYSTEM_PROMPT_FILE  path to a file holding the prompt

    Returns None when neither is set, leaving current behaviour untouched.
    """
    inline = os.environ.get("COGNEE_MCP_RECALL_SYSTEM_PROMPT")
    if inline and inline.strip():
        return inline.strip()

    path = os.environ.get("COGNEE_MCP_RECALL_SYSTEM_PROMPT_FILE")
    if path:
        try:
            with open(path, encoding="utf-8") as handle:
                text = handle.read().strip()
        except OSError as error:
            logger.warning(
                "Could not read COGNEE_MCP_RECALL_SYSTEM_PROMPT_FILE %s: %s", path, error
            )
            return None
        if text:
            return text
    return None


def _default_recall_search_type() -> str | None:
    """Return the server-side default search type for recall, if configured.

    Opt-in via COGNEE_MCP_RECALL_SEARCH_TYPE, for example
    HYBRID_COMPLETION_DECOMPOSITION. Used only when the caller names no
    search type and sends no session_id, so clients that cannot be told which
    search type to use (chat apps where the model writes the tool call) still
    get it. A call with a session_id is left alone: core reads the session
    cache only when no search type is given, so filling one in would silently
    turn off session recall for that caller.
    Returns None when unset, leaving auto-routing in place.
    """
    value = (os.environ.get("COGNEE_MCP_RECALL_SEARCH_TYPE") or "").strip()
    return value.upper() or None


def _default_recall_top_k() -> int:
    """Return the default top_k for recall: COGNEE_MCP_RECALL_TOP_K, else 15.

    An unusable value is logged and ignored rather than failing every recall.
    """
    raw = (os.environ.get("COGNEE_MCP_RECALL_TOP_K") or "").strip()
    if raw:
        try:
            return validate_top_k(raw)
        except ValueError as error:
            logger.warning("Ignoring COGNEE_MCP_RECALL_TOP_K=%r: %s", raw, error)
    return 15


def _fresh_recall_session_id() -> str | None:
    """Return a new session id for one recall call, if COGNEE_MCP_RECALL_FRESH_SESSION is on.

    A recall without a session_id runs in the tenant's default session, which every
    call made with the same API key shares, so earlier questions and answers come
    back as conversation history. With the setting on, a call that sends no
    session_id gets a session of its own. Off (the default) leaves requests unchanged.
    """
    flag = (os.environ.get("COGNEE_MCP_RECALL_FRESH_SESSION") or "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return f"mcp-recall-{uuid4().hex}"
    return None


def _default_recall_retriever_config() -> dict | None:
    """Return the server-side default retriever_specific_config for recall, if configured.

    Opt-in via environment:
      COGNEE_MCP_RECALL_RETRIEVER_CONFIG       inline JSON object
      COGNEE_MCP_RECALL_RETRIEVER_CONFIG_FILE  path to a JSON file holding the object

    The object is the retriever_specific_config that /api/v1/recall and
    cognee.recall() take, for example {"max_subqueries": 4, "chunks_top_k": 20}.
    A "decomposition_system_prompt_file" key is read (relative to the JSON file
    when given in the file form) and sent as "decomposition_system_prompt", so a
    long planning prompt can live in its own text file. Keys the chosen search
    type does not read are ignored by cognee.

    Returns None when neither is set or the configuration cannot be read.
    """
    inline = (os.environ.get("COGNEE_MCP_RECALL_RETRIEVER_CONFIG") or "").strip()
    path = (os.environ.get("COGNEE_MCP_RECALL_RETRIEVER_CONFIG_FILE") or "").strip()
    if not inline and not path:
        return None
    source = (
        "COGNEE_MCP_RECALL_RETRIEVER_CONFIG"
        if inline
        else "COGNEE_MCP_RECALL_RETRIEVER_CONFIG_FILE"
    )
    try:
        if inline:
            config, base = json.loads(inline), None
        else:
            file = Path(path).expanduser()
            config, base = json.loads(file.read_text(encoding="utf-8")), file.parent
        if not isinstance(config, dict):
            raise ValueError("expected a JSON object")
        prompt_file = config.pop("decomposition_system_prompt_file", None)
        if prompt_file:
            prompt_path = Path(str(prompt_file)).expanduser()
            if not prompt_path.is_absolute() and base is not None:
                prompt_path = base / prompt_path
            config["decomposition_system_prompt"] = prompt_path.read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as error:  # json.JSONDecodeError is a ValueError
        logger.warning("Ignoring %s: %s", source, error)
        return None
    return config or None


async def get_api_user_id(
    client: httpx.AsyncClient, headers: dict[str, str], *, api_url: str = ""
) -> str | None:
    """Ask the issuing API for the credential owner, relative to the client's base URL."""
    response = await client.get(
        f"{api_url}/api/v1/users/me",
        headers=headers,
        timeout=READ_TIMEOUT_SECONDS,
        follow_redirects=False,
    )
    if response.status_code in (401, 403):
        return None
    response.raise_for_status()
    return str(response.json()["id"])


class CogneeClient:
    """
    Unified client for interacting with Cognee via direct calls or HTTP API.

    Parameters
    ----------
    api_url : str, optional
        Base URL of the Cognee API server (e.g., "http://localhost:8000").
        If None, uses direct cognee function calls.
    api_token : str, optional
        Authentication token for the API (optional, required if API has authentication enabled).
    api_auth_scheme : str, optional
        Authentication scheme: "bearer" (default for non-tenant URLs) or "x-api-key"
        (required for self-hosted API keys). Can also be set via COGNEE_API_AUTH_SCHEME env var.
    """

    def __init__(
        self,
        api_url: str | None = None,
        api_token: str | None = None,
        api_auth_scheme: str | None = None,
    ):
        self.api_url = api_url.rstrip("/") if api_url else None
        self.api_token = api_token
        resolved_scheme = api_auth_scheme or os.environ.get("COGNEE_API_AUTH_SCHEME")
        self.api_auth_scheme = resolved_scheme.lower().strip() if resolved_scheme else None
        self.use_api = bool(api_url)
        # Whether the server's QAEntry schema has ``node_set``; probed once (see
        # _server_takes_entry_node_set).
        self._entry_node_set_supported: bool | None = None

        # Extract tenant ID from tenant URL pattern: tenant-<uuid>.*.cognee.ai
        self.tenant_id: str | None = None
        if self.api_url:
            import re

            match = re.search(r"tenant-([0-9a-f-]{36})", self.api_url)
            if match:
                self.tenant_id = match.group(1)

        if self.use_api:
            logger.info(f"Cognee client initialized in API mode: {self.api_url}")
            if self.tenant_id:
                logger.info(f"Tenant ID extracted from URL: {self.tenant_id}")
            # follow_redirects=True is required: the cloud API serves collection
            # routes with a trailing slash (e.g. /api/v1/datasets/) and 307-redirects
            # the slash-less form. Without following redirects, GETs like
            # list_datasets() silently read the empty redirect body as "no data".
            # One client serves every caller of the sse / http transports, so it
            # keeps no cookies (one caller's would authenticate the next) and
            # sends no API key to another host on a redirect.
            self.client = httpx.AsyncClient(
                timeout=300.0,  # 5 minute timeout for long operations
                follow_redirects=True,
                cookies=_NoCookies(),
                event_hooks={"request": [self._drop_credentials_off_origin]},
            )
        else:
            logger.info("Cognee client initialized in direct mode")
            # Import cognee only if we're using direct mode
            import cognee as _cognee

            self.cognee = _cognee

    async def _drop_credentials_off_origin(self, request: httpx.Request) -> None:
        """Remove the API key headers from a request that left the API's origin.

        httpx removes ``Authorization`` when a redirect changes origin, but not
        ``X-Api-Key`` or ``X-Tenant-Id``, which carry the caller's own key.
        """
        api = httpx.URL(self.api_url)
        if (request.url.scheme, request.url.host, request.url.port) != (
            api.scheme,
            api.host,
            api.port,
        ):
            request.headers.pop("X-Api-Key", None)
            request.headers.pop("X-Tenant-Id", None)

    def _get_headers(self, include_content_type: bool = True) -> dict[str, str]:
        """Get headers for API requests.

        The credential is the caller's own over sse / streamable http, where
        every caller presents one, and the configured api_token over stdio.
        """
        headers: dict[str, str] = {}
        if include_content_type:
            headers["Content-Type"] = "application/json"
        caller_token = get_caller_token()
        headers.update(self._auth_headers(caller_token.token if caller_token else self.api_token))
        return headers

    def _auth_headers(self, credential: str | None) -> dict[str, str]:
        """Headers that present ``credential`` to the API.

        Uses X-Api-Key (+ optional X-Tenant-Id) when api_auth_scheme is "x-api-key"
        or for tenant APIs (cloud), and falls back to Bearer token when
        api_auth_scheme is "bearer" or by default for local/self-hosted backends.
        """
        if not credential:
            return {}
        if self.api_auth_scheme == "x-api-key" or (self.api_auth_scheme is None and self.tenant_id):
            headers = {"X-Api-Key": credential}
            if self.tenant_id:
                headers["X-Tenant-Id"] = self.tenant_id
            return headers
        return {"Authorization": f"Bearer {credential}"}

    async def get_credential_owner(self, credential: str) -> str | None:
        """The id of the API user ``credential`` belongs to, or None (API mode).

        The id, not the email: an email can be changed or later taken by another
        account, and per-caller state is kept under this value.

        Asked of the API on every MCP request: the API owns the users, and a
        key revoked there stops working here at once. A redirect is not
        followed: only the API's own answer says whose credential it is.

        ``/api/v1/users/me`` is served by the cognee API and by a Cognee Cloud
        tenant alike, and both refuse it without a valid credential even when
        the API has authentication off, so a worthless token is never taken
        for the API's default user.
        """
        return await get_api_user_id(
            self.client, self._auth_headers(credential), api_url=self.api_url
        )

    @staticmethod
    def _json_or_success(response: httpx.Response) -> dict[str, Any]:
        """Return a JSON body when present, otherwise a generic success shape."""
        if not response.content:
            return {"status": "success"}
        try:
            parsed = response.json()
        except ValueError:
            return {"status": "success", "message": response.text}
        if isinstance(parsed, dict):
            return parsed
        return {"status": "success", "result": parsed}

    @staticmethod
    def _text_upload(data: Any) -> dict[str, tuple[str, str, str]]:
        """Create a content-addressed text upload for API-mode ingestion."""
        content = str(data)
        digest = hashlib.md5(content.encode("utf-8")).hexdigest()
        return {"data": (f"text_{digest}.txt", content, "text/plain")}

    @staticmethod
    def _decode_upload(filename: str, content_base64: str) -> tuple[str, bytes]:
        """Decode a base64 file upload and sanitize its filename.

        Strips any directory components from `filename` (defends against
        path traversal via multipart form fields) and falls back to a
        generic name/extension when the caller didn't provide a usable one,
        so the file always lands with a safe, non-empty basename.
        """
        raw_bytes = base64.b64decode(content_base64, validate=True)

        safe_name = Path(filename or "").name or "upload"
        if not Path(safe_name).suffix:
            safe_name += ".txt"

        return safe_name, raw_bytes

    @staticmethod
    def _file_upload(filename: str, content_base64: str) -> dict[str, tuple[str, bytes, str]]:
        """Create a real file upload (preserving basename) for API-mode ingestion."""
        safe_name, raw_bytes = CogneeClient._decode_upload(filename, content_base64)
        mime_type, _ = mimetypes.guess_type(safe_name)
        return {"data": (safe_name, raw_bytes, mime_type or "application/octet-stream")}

    @staticmethod
    def _path_upload(path: str) -> dict[str, tuple[str, bytes, str]]:
        """Create a real file upload (preserving basename) for an existing filesystem path."""
        safe_name = Path(path).name or "upload"
        with open(path, "rb") as f:
            raw_bytes = f.read()
        mime_type, _ = mimetypes.guess_type(safe_name)
        return {"data": (safe_name, raw_bytes, mime_type or "application/octet-stream")}

    @staticmethod
    def _build_upload(
        data: Any = None,
        filename: str | None = None,
        content_base64: str | None = None,
    ) -> dict[str, tuple[str, Any, str]]:
        """Pick the multipart upload for an API-mode ingestion payload.

        Base64 uploads and readable local files keep their original
        basename; anything else is uploaded as content-addressed
        text so repeated writes don't collide.
        """
        if content_base64:
            return CogneeClient._file_upload(filename, content_base64)
        if isinstance(data, (str, Path)):
            # The file is read here, on the MCP host, so it has to pass the same
            # guards direct-mode ingestion applies to this string. With the gate
            # closed, screen_server_paths refuses a server path without a lookup
            # and anything else is text; open, an existing file inside
            # COGNEE_ALLOWED_LOCAL_FILE_ROOTS is uploaded as the file.
            from cognee.tasks.ingestion.save_data_item_to_storage import (
                _resolve_local_file_uri,
                local_file_paths_accepted,
            )
            from cognee.tasks.ingestion.screen_server_paths import screen_server_paths

            if not local_file_paths_accepted():
                screen_server_paths(data)
            elif os.path.isfile(data) and _resolve_local_file_uri(data) is not None:
                return CogneeClient._path_upload(data)
        return CogneeClient._text_upload(data)

    async def add(
        self, data: Any, dataset_name: str = "main_dataset", node_set: list[str] | None = None
    ) -> dict[str, Any]:
        """
        Add data to Cognee for processing.

        Parameters
        ----------
        data : Any
            Data to add (text, file path, etc.)
        dataset_name : str
            Name of the dataset to add data to
        node_set : List[str], optional
            List of node identifiers for graph organization

        Returns
        -------
        Dict[str, Any]
            Result of the add operation
        """
        if self.use_api:
            endpoint = f"{self.api_url}/api/v1/add"

            files = self._build_upload(data)
            form_data = {
                "datasetName": dataset_name,
            }
            if node_set is not None:
                form_data["node_set"] = json.dumps(node_set)

            response = await self.client.post(
                endpoint,
                files=files,
                data=form_data,
                headers=self._get_headers(include_content_type=False),
            )
            response.raise_for_status()
            return response.json()
        else:
            with redirect_stdout(sys.stderr):
                await self.cognee.add(
                    data, dataset_name=dataset_name, node_set=node_set, **await caller_user_kwargs()
                )
                return {"status": "success", "message": "Data added successfully"}

    async def cognify(
        self,
        datasets: list[str] | None = None,
        custom_prompt: str | None = None,
        graph_model: Any = None,
    ) -> dict[str, Any]:
        """
        Transform data into a knowledge graph.

        Parameters
        ----------
        datasets : List[str], optional
            List of dataset names to process
        custom_prompt : str, optional
            Custom prompt for entity extraction
        graph_model : Any, optional
            Custom graph model (only used in direct mode)

        Returns
        -------
        Dict[str, Any]
            Result of the cognify operation
        """
        if self.use_api:
            # API mode: Make HTTP request
            endpoint = f"{self.api_url}/api/v1/cognify"
            payload = {
                "datasets": datasets or ["main_dataset"],
                # Kick cognify off server-side and return immediately instead of
                # holding the HTTP request open for the whole (minutes-long)
                # pipeline. The MCP cognify tool already runs in the background
                # and directs the caller to poll dataset status for completion.
                "run_in_background": True,
            }
            if custom_prompt:
                payload["custom_prompt"] = custom_prompt

            response = await self.client.post(endpoint, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        else:
            # Direct mode: Call cognee directly
            with redirect_stdout(sys.stderr):
                kwargs = await caller_user_kwargs()
                if datasets:
                    kwargs["datasets"] = datasets
                if custom_prompt:
                    kwargs["custom_prompt"] = custom_prompt
                if graph_model:
                    kwargs["graph_model"] = graph_model

                await self.cognee.cognify(**kwargs)
                return {"status": "success", "message": "Cognify completed successfully"}

    def _read_scope(self, dataset_ids: list[UUID] | None) -> dict[str, Any]:
        """Send the ID filter, or let Cognee resolve all readable datasets."""
        if dataset_ids is None:
            return {}
        if not dataset_ids:
            raise ValueError("dataset_ids must contain at least one UUID.")
        return {
            "dataset_ids": [str(value) for value in dataset_ids] if self.use_api else dataset_ids
        }

    @staticmethod
    def _write_target(dataset_name: str | None, dataset_id: UUID | str | None) -> str | None:
        """The name a write goes to, or None when it is addressed by dataset_id.

        A write names its dataset one way: an ID, a name, or neither for main_dataset.
        """
        if dataset_id and dataset_name:
            raise ValueError("Pass dataset_id or dataset_name, not both.")
        return None if dataset_id else dataset_name or "main_dataset"

    async def search(
        self,
        query_text: str,
        query_type: str,
        *,
        dataset_ids: list[UUID] | None = None,
        system_prompt: str | None = None,
        top_k: int = 15,
    ) -> Any:
        """
        Search the knowledge graph.

        Parameters
        ----------
        query_text : str
            The search query
        query_type : str
            Type of search (e.g., "GRAPH_COMPLETION", "INSIGHTS", etc.)
        dataset_ids : List[UUID], optional
            IDs of readable datasets, including shared ones. Omit to search
            every dataset the caller can read.
        system_prompt : str, optional
            System prompt for completion searches
        top_k : int
            Maximum number of results

        Returns
        -------
        Any
            Search results
        """
        if self.use_api:
            # API mode: Make HTTP request
            endpoint = f"{self.api_url}/api/v1/search"
            payload = {"query": query_text, "search_type": query_type.upper(), "top_k": top_k}
            payload.update(self._read_scope(dataset_ids))
            if system_prompt:
                payload["system_prompt"] = system_prompt

            response = await self.client.post(endpoint, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        else:
            # Direct mode: Call cognee directly
            from cognee.modules.search.types import SearchType

            with redirect_stdout(sys.stderr):
                search_kwargs = {
                    "query_type": SearchType[query_type.upper()],
                    "query_text": query_text,
                    "top_k": top_k,
                    **await caller_user_kwargs(),
                }
                search_kwargs.update(self._read_scope(dataset_ids))
                if system_prompt:
                    search_kwargs["system_prompt"] = system_prompt
                results = await self.cognee.search(**search_kwargs)
                return results

    async def delete(self, data_id: UUID, dataset_id: UUID, mode: str = "soft") -> dict[str, Any]:
        """
        Delete data from a dataset.

        Parameters
        ----------
        data_id : UUID
            ID of the data to delete
        dataset_id : UUID
            ID of the dataset containing the data

        Returns
        -------
        Dict[str, Any]
            Result of the deletion
        """
        normalized_mode = normalize_delete_mode(mode)

        if self.use_api:
            # The deprecated delete endpoint still carries the mode contract.
            # Fall back to the datasets endpoint for older backends that removed it.
            endpoint = f"{self.api_url}/api/v1/delete"
            response = await self.client.delete(
                endpoint,
                params={
                    "data_id": str(data_id),
                    "dataset_id": str(dataset_id),
                    "mode": normalized_mode,
                },
                headers=self._get_headers(),
            )
            if response.status_code in {404, 405}:
                endpoint = f"{self.api_url}/api/v1/datasets/{dataset_id!s}/data/{data_id!s}"
                response = await self.client.delete(endpoint, headers=self._get_headers())
            response.raise_for_status()
            return self._json_or_success(response)
        else:
            # Direct mode: Call cognee directly
            with redirect_stdout(sys.stderr):
                user = await get_caller_user()
                result = await self.cognee.datasets.delete_data(
                    dataset_id=dataset_id,
                    data_id=data_id,
                    mode=normalized_mode,
                    user=user,
                )
                return result or {"status": "success"}

    async def prune_data(self) -> dict[str, Any]:
        """
        Prune all data from the knowledge graph.

        Returns
        -------
        Dict[str, Any]
            Result of the prune operation
        """
        if self.use_api:
            # Note: The API doesn't expose a prune endpoint, so we'll need to handle this
            # For now, raise an error
            raise NotImplementedError("Prune operation is not available via API")
        else:
            # Direct mode: Call cognee directly
            with redirect_stdout(sys.stderr):
                await self.cognee.prune.prune_data()
                return {"status": "success", "message": "Data pruned successfully"}

    async def prune_system(self, metadata: bool = True) -> dict[str, Any]:
        """
        Prune system data from the knowledge graph.

        Parameters
        ----------
        metadata : bool
            Whether to prune metadata

        Returns
        -------
        Dict[str, Any]
            Result of the prune operation
        """
        if self.use_api:
            # Note: The API doesn't expose a prune endpoint
            raise NotImplementedError("Prune system operation is not available via API")
        else:
            # Direct mode: Call cognee directly
            with redirect_stdout(sys.stderr):
                await self.cognee.prune.prune_system(metadata=metadata)
                return {"status": "success", "message": "System pruned successfully"}

    async def get_pipeline_status(
        self, dataset_ids: list[UUID], pipeline_name: str
    ) -> dict[str, Any]:
        """
        Get the status of a pipeline run.

        Parameters
        ----------
        dataset_ids : List[UUID]
            List of dataset IDs
        pipeline_name : str
            Name of the pipeline

        Returns
        -------
        Dict[str, Any]
            Status information keyed by dataset ID
        """
        if self.use_api:
            # API mode: query the server's dataset-status endpoint, which
            # reports the pipeline run state keyed by dataset id. The endpoint
            # defaults to cognify_pipeline when `pipeline` is omitted, so the
            # requested name has to be sent or the caller silently receives
            # cognify_pipeline's status under whatever name it asked for.
            endpoint = f"{self.api_url}/api/v1/datasets/status"
            params = [("dataset", str(d)) for d in dataset_ids]
            if pipeline_name:
                params.append(("pipeline", pipeline_name))
            response = await self.client.get(
                endpoint, params=params, headers=self._get_headers(), timeout=READ_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            return response.json()
        else:
            # Direct mode: the SDK reads the local store, or the remote
            # instance when the server was started with a serve URL. It is the
            # lookup the status endpoint uses, so the deprecated
            # code_graph_pipeline alias behaves as in API mode. No name
            # means the SDK default, as API mode leaves it to the server.
            # Ids from list_datasets() arrive as strings; the SDK takes UUIDs.
            with redirect_stdout(sys.stderr):
                status = await self.cognee.datasets.get_status(
                    [UUID(str(d)) for d in dataset_ids], [pipeline_name] if pipeline_name else None
                )
            return _status_values(status)

    async def get_memory_report(
        self, report: str, since: datetime, until: datetime, dataset_id: UUID | None = None
    ) -> dict[str, Any]:
        """Memory usage (``report="stats"``) or memory gaps (``"gaps"``) in ``[since, until)``.

        The answer of ``GET /api/v1/activity/<report>``, read from that route in
        API mode and from the same aggregates over the local store in direct mode.
        """
        if self.use_api:
            params = {"since": since.isoformat(), "until": until.isoformat()}
            if dataset_id is not None:
                params["dataset_id"] = str(dataset_id)
            response = await self.client.get(
                f"{self.api_url}/api/v1/activity/{report}",
                params=params,
                headers=self._get_headers(),
                timeout=READ_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response.json()

        from cognee.modules.operations.memory_gaps import get_memory_gaps
        from cognee.modules.operations.memory_stats import get_memory_stats

        with redirect_stdout(sys.stderr):
            user_id = (await get_caller_user()).id
            window = {"since": since.isoformat(), "until": until.isoformat()}
            if report == "stats":
                stats = await get_memory_stats(user_id, since, until, dataset_id)
                return {**window, "stats": stats}
            return {**window, **await get_memory_gaps(user_id, since, until, dataset_id)}

    async def list_datasets(self, *, timeout: float | None = None) -> list[dict[str, Any]]:
        """
        List all datasets.

        Parameters
        ----------
        timeout : float, optional
            Read timeout for the API call. Defaults to READ_TIMEOUT_SECONDS.
            Callers working to a deadline pass what is left of their budget --
            the default is far longer than a diagnostic caller can afford.

        Returns
        -------
        List[Dict[str, Any]]
            List of datasets
        """
        if self.use_api:
            # API mode: Make HTTP request
            # Canonical collection route has a trailing slash; calling it
            # directly avoids a 307 redirect (and the http:// downgrade that
            # used to black-hole this call — see CLO-320).
            endpoint = f"{self.api_url}/api/v1/datasets/"
            response = await self.client.get(
                endpoint,
                headers=self._get_headers(),
                timeout=READ_TIMEOUT_SECONDS if timeout is None else timeout,
            )
            response.raise_for_status()
            return response.json()
        else:
            # Direct mode: every dataset the caller can read, as in API
            # mode. The SDK routes to the remote instance under a serve URL.
            with redirect_stdout(sys.stderr):
                datasets = await self.cognee.datasets.list_datasets(**await caller_user_kwargs())
                return [
                    {
                        "id": str(d.id),
                        "name": d.name,
                        "created_at": str(d.created_at) if d.created_at else None,
                        "owner_id": str(d.owner_id) if getattr(d, "owner_id", None) else None,
                    }
                    for d in datasets
                ]

    async def create_dataset(self, name: str) -> UUID:
        """Create an empty dataset for this caller and return its UUID."""
        response = await self._service_request("POST", "/api/v1/datasets", json_body={"name": name})
        if response is not None:
            response.raise_for_status()
            dataset_id = UUID(response.json()["id"])
            # POST also returns existing rows by owner and name. Only advertise
            # an ID that the caller can actually see in the active tenant.
            visible = await self.list_datasets()
            if not any(str(d["id"]) == str(dataset_id) and d["name"] == name for d in visible):
                raise ValueError("The returned dataset is not visible in the current tenant.")
            return dataset_id

        from cognee.modules.data.methods.create_authorized_dataset import create_authorized_dataset

        with redirect_stdout(sys.stderr):
            # The network caller, or the default user over stdio.
            dataset = await create_authorized_dataset(name, await get_caller_user())
            return dataset.id

    async def get_document(
        self,
        document_id: str,
        include_metadata: bool = True,
        max_chunks: int = 0,
    ) -> dict[str, Any]:
        """Retrieve a full document with its chunks from the graph database."""
        if self.use_api:
            raise NotImplementedError("get_document is not available in API mode")

        from cognee.infrastructure.databases.unified import get_unified_engine

        with redirect_stdout(sys.stderr):
            unified = await get_unified_engine()
            return await get_document_from_graph(
                unified.graph,
                document_id,
                include_metadata=include_metadata,
                max_chunks=max_chunks,
            )

    async def get_chunk_neighbors(
        self,
        chunk_id: str,
        neighbor_count: int = 2,
        include_target: bool = True,
        direction: str = "both",
    ) -> dict[str, Any]:
        """Retrieve neighboring chunks around a target chunk from its parent document."""
        if self.use_api:
            raise NotImplementedError("get_chunk_neighbors is not available in API mode")

        from cognee.infrastructure.databases.unified import get_unified_engine

        with redirect_stdout(sys.stderr):
            unified = await get_unified_engine()
            return await get_chunk_neighbors_from_graph(
                unified.graph,
                chunk_id,
                neighbor_count=neighbor_count,
                include_target=include_target,
                direction=direction,
            )

    async def _server_takes_entry_node_set(self) -> bool | None:
        """Whether the server's ``QAEntry`` schema has a ``node_set`` property.

        A server older than SDK-336 ignores unknown entry fields, so a tagged
        session write would be stored untagged and still succeed. Probed once
        per client from ``/openapi.json``, the check the plugins make. ``None``
        means unknown (no schema served, or no ``QAEntry`` in it) and is not
        cached, so a later call can still find out.
        """
        if self._entry_node_set_supported is not None:
            return self._entry_node_set_supported
        try:
            response = await self.client.get(
                f"{self.api_url}/openapi.json", headers=self._get_headers()
            )
            response.raise_for_status()
            schema = response.json()["components"]["schemas"]["QAEntry"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            logger.warning("remember: could not read the server schema to check node_set support")
            return None
        self._entry_node_set_supported = "node_set" in schema.get("properties", {})
        return self._entry_node_set_supported

    # -- V2 API methods -----------------------------------------------------

    async def remember(
        self,
        data: Any,
        dataset_name: str | None = None,
        session_id: str | None = None,
        custom_prompt: str | None = None,
        filename: str | None = None,
        content_base64: str | None = None,
        ontology_key: str | list[str] | None = None,
        self_improvement: bool = True,
        node_set: list[str] | None = None,
        dataset_id: UUID | None = None,
    ) -> dict[str, Any]:
        """Store data in memory via remember().

        A dataset_id selects an existing writable dataset, including a shared
        one. A dataset_name selects or creates one the caller owns. Pass one of
        them, or neither for main_dataset.

        With session_id: direct mode may bridge cache entries to the graph;
        self_improvement=False disables that bridge. API typed entries stay
        cache-only for every value.
        Without session_id: full add + cognify pipeline (permanent), followed
        by the improve loop unless ``self_improvement`` is False.

        Pass either `data` (text) or `filename` + `content_base64` (file
        upload), not both. File uploads are permanent-memory only.
        ontology_key selects one or more uploaded ontologies for permanent
        extraction; local mode resolves keys for the calling user (the
        default user over stdio).
        node_set tags permanent data and, with session_id, pins the session's
        node set (the typed entry's ``node_set`` field in API mode, the
        call-level kwarg in local mode); a different set on a pinned session
        is refused by the server with HTTP 409. In API mode a session
        ``node_set`` needs a server that has it on ``QAEntry``; against an
        older server the call raises instead of storing the entry untagged.
        """
        dataset_name = self._write_target(dataset_name, dataset_id)
        if content_base64 and data:
            raise ValueError("Pass either `data` or `filename` + `content_base64`, not both.")
        if content_base64 and session_id:
            raise ValueError("File uploads (content_base64) do not support session_id.")

        ontology_keys = [ontology_key] if isinstance(ontology_key, str) else ontology_key
        ontology_keys = [key.strip() for key in (ontology_keys or []) if key.strip()]
        if ontology_keys and session_id:
            raise ValueError(
                "ontology_key is only supported for permanent memory; omit session_id."
            )

        if self.use_api:
            if session_id:
                if custom_prompt:
                    logger.warning(
                        "remember: custom_prompt is not supported with session_id in API mode "
                        "(the /remember/entry endpoint does not forward custom_prompt)"
                    )
                    raise ValueError(
                        "custom_prompt is not supported when session_id is provided in API mode"
                    )
                # Session mode: POST a JSON QAEntry so the backend receives
                # real text, not a multipart-file placeholder that triggers
                # the _SESSION_PLACEHOLDER_PREFIXES skip in _add_to_session.
                return await self._post_qa_entry(
                    session_id=session_id,
                    question="",
                    answer=str(data),
                    dataset_name=dataset_name,
                    dataset_id=str(dataset_id) if dataset_id else None,
                    node_set=node_set,
                    self_improvement=self_improvement,
                )

            endpoint = f"{self.api_url}/api/v1/remember"
            files = self._build_upload(data, filename, content_base64)
            form_data: dict[str, Any] = (
                {"datasetId": str(dataset_id)} if dataset_id else {"datasetName": dataset_name}
            )
            if custom_prompt:
                form_data["custom_prompt"] = custom_prompt
            if ontology_keys:
                form_data["ontology_key"] = ontology_keys
            if node_set:
                form_data["node_set"] = list(node_set)
            if not self_improvement:
                form_data["self_improvement"] = "false"
            response = await self.client.post(
                endpoint,
                files=files,
                data=form_data,
                headers=self._get_headers(include_content_type=False),
            )
            response.raise_for_status()
            return response.json()
        else:
            with redirect_stdout(sys.stderr):
                ontology_config = None
                if ontology_keys:
                    from cognee.api.v1.ontologies.ontologies import OntologyService
                    from cognee.modules.engine.operations.setup import setup
                    from cognee.modules.ontology.rdf_xml.RDFLibOntologyResolver import (
                        RDFLibOntologyResolver,
                    )

                    # Look the ontology up under the same user the write will use:
                    # the network caller, or over stdio the default user, which
                    # remember() resolves itself when no user is passed. Pinning
                    # the default user only on this branch gave the same tool
                    # call two user-resolution paths, differing on an unrelated
                    # argument.
                    # setup() first -- the user lookup queries the database, and
                    # remember() is careful to initialise before resolving a user.
                    await setup()
                    user = await get_caller_user()
                    # Same loader as the REST cognify/remember routers: the stored
                    # upload keeps its detected format, filename and content type,
                    # so Turtle/JSON-LD ontologies are parsed with the right parser.
                    ontology_files = await OntologyService().get_ontology_files(ontology_keys, user)
                    ontology_config = {
                        "ontology_resolver": RDFLibOntologyResolver(ontology_file=ontology_files)
                    }

                if content_base64:
                    # An upload, like the API's: never a path on this server,
                    # which a network caller (sse/http) would be refused.
                    safe_name, raw_bytes = self._decode_upload(filename, content_base64)
                    remember_data = UploadFile(file=io.BytesIO(raw_bytes), filename=safe_name)
                else:
                    remember_data = data

                kwargs = {"data": remember_data, **await caller_user_kwargs()}
                if dataset_id:
                    kwargs["dataset_id"] = dataset_id
                else:
                    kwargs["dataset_name"] = dataset_name
                if ontology_config is not None:
                    kwargs["config"] = {"ontology_config": ontology_config}
                if session_id:
                    kwargs["session_id"] = session_id
                if custom_prompt:
                    kwargs["custom_prompt"] = custom_prompt
                if not self_improvement:
                    kwargs["self_improvement"] = False
                if node_set:
                    kwargs["node_set"] = list(node_set)

                result = await self.cognee.remember(**kwargs)

                return {
                    "status": getattr(result, "status", "completed"),
                    "dataset_name": getattr(result, "dataset_name", None)
                    if dataset_id
                    else dataset_name,
                    **({"dataset_id": str(dataset_id)} if dataset_id else {}),
                    "session_id": session_id,
                }

    async def get_recall_state(
        self,
        dataset_ids: list[UUID] | None = None,
        *,
        deadline: float | None = None,
        visible: list[dict[str, Any]] | None = None,
    ) -> RecallState:
        """Best-effort empty-result diagnostics; never fetch documents or run an LLM.

        Only datasets the caller can read are resolved, and these reads are
        skipped entirely for successful hits. ``visible`` is a dataset listing
        the caller already fetched, used instead of fetching it again.

        `deadline` is an ``asyncio`` event-loop timestamp. Every hop is bounded
        by what is left of it, so the sum of the inner timeouts can never exceed
        the caller's budget: three sequential calls each defaulting to their own
        timeout (the first to READ_TIMEOUT_SECONDS) meant an outer wait_for was
        cancelling work rather than bounding it, and in local mode that
        cancellation also aborted the graph-count cache write, so every later
        empty recall re-paid the same abandoned traversal.
        """

        def remaining(minimum: float = 0.2) -> float | None:
            if deadline is None:
                return None
            return max(minimum, deadline - asyncio.get_running_loop().time())

        # Not code_graph_pipeline: code repositories are built under
        # cognify_pipeline, and the server answers that deprecated name with the
        # same cognify run, so asking for both would count one build twice.
        pipelines = ["add_pipeline", "cognify_pipeline"]
        if visible is None:
            hop = remaining()
            visible = await self.list_datasets(timeout=hop if hop is not None else 2.0)
        if dataset_ids is not None:
            wanted = {str(dataset_id) for dataset_id in dataset_ids}
            selected = [d for d in visible if str(d.get("id")) in wanted]
        else:
            selected = visible
        if not selected:
            return RecallState("none")

        if self.use_api:
            params = [("dataset", str(d["id"])) for d in selected]
            params.extend(("pipeline", pipeline) for pipeline in pipelines)
            response = await self.client.get(
                f"{self.api_url}/api/v1/datasets/status/progress",
                params=params,
                headers=self._get_headers(),
                timeout=remaining() or 2.0,
            )
            response.raise_for_status()
            return classify_recall_state(response.json())

        # Direct mode: the SDK reads the local store, or the remote instance
        # when the server was started with a serve URL.
        progress = await self.cognee.datasets.get_progress(
            [UUID(d["id"]) for d in selected], pipelines
        )
        return classify_recall_state(_status_values(progress))

    async def recall(
        self,
        query_text: str,
        search_type: str | None = None,
        *,
        dataset_ids: list[UUID] | None = None,
        session_id: str | None = None,
        system_prompt: str | None = None,
        top_k: int | None = None,
        scope: list[str] | str | None = None,
        code_query: dict | None = None,
        include_references: bool = False,
        only_context: bool = False,
        retriever_specific_config: dict | None = None,
    ) -> Any:
        """Search memory via recall() with auto-routing and session awareness.

        dataset_ids limits the search to those datasets, owned or shared. Omit
        it to search every dataset the caller can read.

        Server-side defaults (COGNEE_MCP_RECALL_*) fill in what the caller leaves
        out; retriever_specific_config keys sent by the caller override the
        configured ones.
        """
        if not system_prompt:
            system_prompt = _default_recall_system_prompt()
        if not search_type and not session_id:
            search_type = _default_recall_search_type()
        if top_k is None:
            top_k = _default_recall_top_k()
        default_config = _default_recall_retriever_config()
        if default_config or retriever_specific_config:
            retriever_specific_config = {
                **(default_config or {}),
                **(retriever_specific_config or {}),
            }
        # Only for a call that sends no session of its own.
        fresh_session_id = None if session_id else _fresh_recall_session_id()
        if self.use_api:
            endpoint = f"{self.api_url}/api/v1/recall"
            payload = {"query": query_text, "top_k": top_k, "search_type": None}
            if search_type:
                payload["search_type"] = search_type.upper()
            payload.update(self._read_scope(dataset_ids))
            if session_id or fresh_session_id:
                payload["session_id"] = session_id or fresh_session_id
            if system_prompt:
                payload["system_prompt"] = system_prompt
            if scope:
                payload["scope"] = scope
            if code_query is not None:
                payload["code_query"] = code_query
            if include_references:
                payload["include_references"] = True
            if only_context:
                payload["only_context"] = True
            if retriever_specific_config:
                payload["retriever_specific_config"] = retriever_specific_config
            response = await self.client.post(endpoint, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        else:
            with redirect_stdout(sys.stderr):
                kwargs = {"top_k": top_k, "auto_route": True}
                if search_type:
                    from cognee.modules.search.types import SearchType

                    kwargs["query_type"] = SearchType[search_type.upper()]
                kwargs.update(self._read_scope(dataset_ids))
                if session_id or fresh_session_id:
                    kwargs["session_id"] = session_id or fresh_session_id
                if system_prompt:
                    kwargs["system_prompt"] = system_prompt
                if scope:
                    kwargs["scope"] = scope
                if code_query is not None:
                    kwargs["code_query"] = code_query
                if include_references:
                    kwargs["include_references"] = True
                if only_context:
                    kwargs["only_context"] = True
                if retriever_specific_config:
                    kwargs["retriever_specific_config"] = retriever_specific_config
                return await self.cognee.recall(
                    query_text=query_text, **kwargs, **await caller_user_kwargs()
                )

    async def forget(
        self,
        *,
        everything: bool = False,
        data_id: UUID | None = None,
        dataset_id: UUID | None = None,
        clean_history: bool = False,
    ) -> dict[str, Any]:
        """Delete data via forget().

        Mirrors cognee.forget()'s targeting options rather than a subset of
        them: whole-dataset (by id), a single data item, everything,
        or the caller's own search history (``clean_history``, alone or with
        a target). Keyword-only: a positional value must never land on
        ``everything``.
        """
        if self.use_api:
            endpoint = f"{self.api_url}/api/v1/forget"
            payload = {"everything": everything}
            if data_id:
                payload["data_id"] = str(data_id)
            if dataset_id:
                payload["dataset_id"] = str(dataset_id)
            if clean_history:
                payload["clean_history"] = True
            response = await self.client.post(endpoint, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        else:
            with redirect_stdout(sys.stderr):
                return await self.cognee.forget(
                    **await caller_user_kwargs(),
                    everything=everything,
                    data_id=data_id,
                    dataset_id=dataset_id,
                    clean_history=clean_history,
                )

    async def improve(
        self,
        dataset_name: str | None = None,
        session_ids: list[str] | None = None,
        build_global_context_index: bool = False,
        build_truth_subspace: bool = False,
        dataset_id: UUID | None = None,
        run_in_background: bool = False,
    ) -> dict[str, Any]:
        """Run the improve loop and return the ImproveResult as a JSON-shaped dict.

        Pass ``dataset_id`` or ``dataset_name``, or neither for main_dataset.
        ``run_in_background`` returns the result as ``running`` while the stages go on.

        Both modes return the same shape: ``status`` plus one ``stages`` entry
        per stage (name, status, reason, counts). An older server that still
        returns the legacy memify run mapping is passed through unchanged.
        """
        dataset_name = self._write_target(dataset_name, dataset_id)
        if self.use_api:
            endpoint = f"{self.api_url}/api/v1/improve"
            payload: dict[str, Any] = (
                {"dataset_id": str(dataset_id)} if dataset_id else {"dataset_name": dataset_name}
            )
            if session_ids:
                payload["session_ids"] = session_ids
            if build_global_context_index:
                payload["build_global_context_index"] = True
            if build_truth_subspace:
                payload["build_truth_subspace"] = True
            if run_in_background:
                payload["run_in_background"] = True
            response = await self.client.post(endpoint, json=payload, headers=self._get_headers())
            response.raise_for_status()
            return response.json()
        else:
            with redirect_stdout(sys.stderr):
                kwargs: dict[str, Any] = {
                    "dataset": dataset_id or dataset_name,
                    **await caller_user_kwargs(),
                }
                if session_ids:
                    kwargs["session_ids"] = session_ids
                if build_global_context_index:
                    kwargs["build_global_context_index"] = True
                if build_truth_subspace:
                    kwargs["build_truth_subspace"] = True
                if run_in_background:
                    kwargs["run_in_background"] = True
                result = await self.cognee.improve(**kwargs)
                if hasattr(result, "model_dump"):
                    return result.model_dump(mode="json")
                return {"status": "completed", "result": str(result)}

    # -- Sessions -----------------------------------------------------------
    #
    # The session memory the Claude Code plugin keeps: typed Q&A turns and
    # feedback go through POST /api/v1/remember/entry, sessions are read and
    # deleted through /api/v1/sessions. Direct mode runs the SDK in-process,
    # except under cognee.serve(): the SDK sends typed entries to the remote
    # instance but has no remote form of the session reads, so those use the
    # serve connection's URL and key over HTTP, exactly as API mode does.

    def _serve_connection(self) -> Any:
        """The ``cognee.serve()`` connection direct mode routes to, else None."""
        if self.use_api:
            return None
        from cognee.api.v1.serve.state import get_remote_client

        return get_remote_client()

    async def _service_request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: list[tuple[str, Any]] | None = None,
        timeout: float = READ_TIMEOUT_SECONDS,
    ) -> httpx.Response | None:
        """Send one request to the Cognee API behind this client.

        API mode uses the client's own connection and headers; direct mode
        under ``cognee.serve()`` uses the serve connection. Local direct mode
        has no API to call: the result is None and the caller runs the SDK.
        """
        if self.use_api:
            return await self.client.request(
                method,
                f"{self.api_url}{path}",
                json=json_body,
                params=params,
                headers=self._get_headers(),
                timeout=timeout,
            )
        remote = self._serve_connection()
        if remote is None:
            return None
        return await self._serve_http_client().request(
            method,
            f"{str(remote.service_url).rstrip('/')}{path}",
            json=json_body,
            params=params,
            headers={"X-Api-Key": remote.api_key},
            timeout=timeout,
        )

    def _serve_http_client(self) -> httpx.AsyncClient:
        """The one HTTP client for requests to the serve connection, closed by ``close()``.

        Made on first use, not in ``__init__``: only direct mode under
        ``cognee.serve()`` needs it. The URL and key go on each request, so a
        new serve connection reuses it.
        """
        client = self.__dict__.get("_serve_http")
        if client is None:
            # follow_redirects as in API mode; trust_env as the SDK's own client does.
            client = httpx.AsyncClient(follow_redirects=True, trust_env=True)
            self.__dict__["_serve_http"] = client
        return client

    async def _post_qa_entry(
        self,
        *,
        session_id: str,
        question: str,
        answer: str,
        context: str = "",
        dataset_name: str | None,
        dataset_id: str | None = None,
        node_set: list[str] | None = None,
        self_improvement: bool = True,
    ) -> dict[str, Any]:
        """POST one typed QA entry to /api/v1/remember/entry (API mode).

        The one place that builds the entry's wire format, for ``remember``
        with a session and for ``remember_turn``. Returns the server's reply.
        """
        entry: dict[str, Any] = {
            "type": "qa",
            "question": question,
            "answer": answer,
            "context": context,
        }
        if node_set:
            if await self._server_takes_entry_node_set() is False:
                raise ValueError(
                    "This Cognee server does not support node_set on session "
                    "entries and would store the entry untagged. Upgrade the "
                    "server, or omit node_set."
                )
            entry["node_set"] = list(node_set)
        payload: dict[str, Any] = {
            "entry": entry,
            "session_id": session_id,
        }
        if dataset_id:
            payload["dataset_id"] = str(dataset_id)
        elif dataset_name is not None:
            payload["dataset_name"] = dataset_name
        if not self_improvement:
            payload["self_improvement"] = False
        response = await self._service_request(
            "POST",
            "/api/v1/remember/entry",
            json_body=payload,
            timeout=SESSION_WRITE_TIMEOUT_SECONDS,
        )
        _raise_for_status(response, "Storing the session entry")
        return self._json_or_success(response)

    async def remember_turn(
        self,
        *,
        session_id: str,
        question: str,
        answer: str,
        context: str = "",
        dataset_name: str | None = None,
        dataset_id: str | None = None,
        node_set: list[str] | None = None,
    ) -> dict[str, Any]:
        """Store one question/answer turn in a session, as a typed QA entry.

        Returns ``status``, ``qa_id`` (the id ``add_feedback`` takes),
        ``dataset_name``, ``dataset_id``, ``session_id`` and ``error``. A
        session is bound to a dataset by its first write; the server refuses a
        later turn that names another one. Pass ``dataset_id`` or
        ``dataset_name``, or neither for main_dataset. ``node_set`` pins the
        session's node set like ``remember``'s does.
        """
        dataset_name = self._write_target(dataset_name, dataset_id)
        if self.use_api:
            result = await self._post_qa_entry(
                session_id=session_id,
                question=question,
                answer=answer,
                context=context or "",
                dataset_name=dataset_name,
                dataset_id=dataset_id,
                node_set=node_set,
            )
        else:
            # The SDK sends a typed entry to the remote instance under serve().
            from cognee.memory import QAEntry

            with redirect_stdout(sys.stderr):
                remembered = await self.cognee.remember(
                    QAEntry(
                        question=question,
                        answer=answer,
                        context=context or "",
                        node_set=list(node_set) if node_set else None,
                    ),
                    session_id=session_id,
                    **(
                        {"dataset_id": UUID(str(dataset_id))}
                        if dataset_id
                        else {"dataset_name": dataset_name}
                    ),
                    **await caller_user_kwargs(),
                )
            to_dict = getattr(remembered, "to_dict", None)
            result = to_dict() if callable(to_dict) else dict(remembered or {})
        return {
            "status": result.get("status", "session_stored"),
            "qa_id": result.get("entry_id"),
            "dataset_name": result.get("dataset_name") or dataset_name,
            "dataset_id": result.get("dataset_id") or dataset_id,
            "session_id": session_id,
            "error": result.get("error"),
        }

    async def caller_user_id(self) -> str | None:
        """The id of the user this client acts as, or None when it cannot be told.

        Session reads show the sessions the caller may see, which include its
        agents' (the Claude Code plugin writes as an agent of the user on
        Cognee Cloud) and those in datasets shared with it; writes and deletes
        only ever reach the caller's own. This id tells the two apart.
        """
        # A network client serves multiple users. Authentication has already
        # resolved this request's identity, except for the shared Cloud key.
        token = get_caller_token()
        if token is not None and token.client_id != CLOUD_CALLER:
            return token.subject
        cached = self.__dict__.get("_caller_user_id")
        if cached:
            return cached
        user_id = None
        response = await self._service_request("GET", "/api/v1/users/me")
        if response is not None:
            if response.is_success:
                body = response.json()
                user_id = body.get("id") if isinstance(body, dict) else None
            else:
                logger.warning("Could not read the caller's user (HTTP %s)", response.status_code)
        else:
            from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
            from cognee.modules.users.exceptions.exceptions import UserNotFoundError

            with redirect_stdout(sys.stderr):
                try:
                    user_id = (await get_caller_user()).id
                except (DatabaseNotCreatedError, UserNotFoundError):
                    user_id = None
        if user_id:
            # Only stdio and a single Cloud account use the client-wide cache.
            self.__dict__["_caller_user_id"] = str(user_id)
            return str(user_id)
        return None

    def _mark_owner(self, record: dict[str, Any], caller: str | None) -> dict[str, Any]:
        owner = record.get("user_id")
        record["owned_by_caller"] = (str(owner) == caller) if owner and caller else None
        return record

    async def add_feedback(
        self,
        *,
        session_id: str,
        qa_id: str,
        score: int,
        comment: str | None = None,
        dataset_id: str | None = None,
    ) -> dict[str, Any]:
        """Rate one answer of the caller's session (1 worst, 5 best).

        Returns ``updated`` (False when the session has no such answer) and the
        server's ``error`` text. Look the session up with ``get_session`` first
        and call this only for an existing session of the caller's, passing its
        ``dataset_id``: in API and serve mode a feedback entry for a session the
        server does not know still binds that session to a dataset (creating
        main_dataset if needed) before finding no answer.
        """
        # "" rather than None: cognee reads None as "keep the stored text", and a
        # new rating should not keep the comment of the one it replaces.
        feedback_text = comment or ""
        if self.use_api or self._serve_connection() is not None:
            payload: dict[str, Any] = {
                "entry": {
                    "type": "feedback",
                    "qa_id": qa_id,
                    "feedback_text": feedback_text,
                    "feedback_score": score,
                },
                "session_id": session_id,
            }
            if dataset_id:
                payload["dataset_id"] = str(dataset_id)
            response = await self._service_request(
                "POST",
                "/api/v1/remember/entry",
                json_body=payload,
                timeout=SESSION_WRITE_TIMEOUT_SECONDS,
            )
            _raise_for_status(response, "Saving the feedback")
            result = self._json_or_success(response)
            errored = result.get("status") == "errored"
            return {"updated": not errored, "error": result.get("error") if errored else None}

        # Local: the session API rates the answer in place and binds nothing.
        with redirect_stdout(sys.stderr):
            updated = await self.cognee.session.add_feedback(
                session_id=session_id,
                qa_id=qa_id,
                feedback_text=feedback_text,
                feedback_score=score,
                **await caller_user_kwargs(),
            )
        return {"updated": bool(updated), "error": None}

    async def list_sessions(
        self,
        *,
        time_range: str = "7d",
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Sessions the caller can see, last activity first.

        Same envelope in every mode: ``sessions`` (session records with their
        ``effective_status`` and ``owned_by_caller``), ``total``, ``limit``,
        ``offset``, ``has_more``.
        """
        params: list[tuple[str, Any]] = [
            ("range", time_range),
            ("limit", limit),
            ("offset", offset),
        ]
        if status:
            params.append(("status", status))
        response = await self._service_request("GET", "/api/v1/sessions", params=params)
        if response is not None:
            if _is_missing_route(response):
                raise CogneeRequestError(
                    "This Cognee server has no sessions API (GET /api/v1/sessions); update it.",
                    response,
                )
            _raise_for_status(response, "Listing sessions")
            page = response.json()
            caller = await self.caller_user_id() if page.get("sessions") else None
            for record in page.get("sessions") or []:
                if isinstance(record, dict):
                    self._mark_owner(record, caller)
            return page

        from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
        from cognee.modules.session_lifecycle.metrics import list_session_rows
        from cognee.modules.users.exceptions.exceptions import UserNotFoundError
        from cognee.modules.users.methods import get_visible_user_ids
        from cognee.modules.users.permissions.methods import get_permitted_dataset_ids

        empty = {"sessions": [], "total": 0, "limit": limit, "offset": offset, "has_more": False}
        window = SESSION_RANGES.get(time_range)
        with redirect_stdout(sys.stderr):
            try:
                user = await get_caller_user()
            except (DatabaseNotCreatedError, UserNotFoundError):
                return empty  # nothing was ever stored, so there are no sessions
            # The visibility the sessions API applies: the caller's sessions, its
            # agents', and those in datasets it may read.
            page = await list_session_rows(
                user_ids=await get_visible_user_ids(user.id),
                permitted_dataset_ids=await get_permitted_dataset_ids(user.id),
                since=datetime.now(timezone.utc) - window if window else None,
                status_filter=status,
                limit=limit,
                offset=offset,
            )
        return {
            "sessions": [self._mark_owner(row.to_dict(), str(user.id)) for row in page.sessions],
            "total": page.total,
            "limit": page.limit,
            "offset": page.offset,
            "has_more": page.has_more,
        }

    async def get_session(self, session_id: str, *, last_n: int = 10) -> dict[str, Any] | None:
        """One session the caller can see, with its latest turns, or None.

        The record carries ``qas`` (each with its ``qa_id`` and any feedback),
        ``traces``, the session's ``dataset_id`` and ``owned_by_caller``
        (False for an agent's or another user's session, which can be read but
        not written to; None when the caller's id cannot be told). An API also
        returns ``label``, ``msg_count`` and ``tool_calls``, and at most the last
        20 turns.

        ``last_n=0`` is the lookup the write tools make before a write: it asks
        for the session record only (``include_entries=false``), so the server
        does not read the session's turns. A server without that parameter
        ignores it and sends them anyway.
        """
        response = await self._service_request(
            "GET",
            _session_path(session_id),
            params=None if last_n > 0 else [("include_entries", "false")],
        )
        if response is not None:
            if _is_missing_route(response):
                raise CogneeRequestError(
                    "This Cognee server has no sessions API (GET /api/v1/sessions/{id}); "
                    "update it.",
                    response,
                )
            if _is_no_such_session(response):
                return None
            _raise_for_status(response, "Reading the session")
            record = response.json()
            if not isinstance(record, dict):
                raise CogneeRequestError(
                    "Reading the session failed: the server did not return a session record",
                    response,
                )
            for key in ("qas", "traces"):
                entries = record.get(key)
                if isinstance(entries, list):
                    record[key] = entries[-last_n:] if last_n > 0 else []
            if isinstance(record.get("owned_by_caller"), bool):
                return record  # the server compared the session's user with the caller
            # A server older than owned_by_caller: compare the ids here.
            return self._mark_owner(record, await self.caller_user_id())

        from cognee.infrastructure.databases.exceptions import DatabaseNotCreatedError
        from cognee.infrastructure.session.get_session_manager import get_session_manager
        from cognee.modules.session_lifecycle.metrics import get_session_row
        from cognee.modules.users.exceptions.exceptions import UserNotFoundError
        from cognee.modules.users.methods import get_visible_user_ids
        from cognee.modules.users.permissions.methods import get_permitted_dataset_ids

        with redirect_stdout(sys.stderr):
            try:
                user = await get_caller_user()
            except (DatabaseNotCreatedError, UserNotFoundError):
                return None
            # The same id may also exist under an agent of the caller's;
            # get_session_row returns the caller's own session when there is one.
            row = await get_session_row(
                session_id=session_id,
                user_id=user.id,
                user_ids=await get_visible_user_ids(user.id),
                permitted_dataset_ids=await get_permitted_dataset_ids(user.id),
            )
            if row is None:
                return None
            # Read under the session's owner, as the sessions API does: the cache
            # is keyed by the user who wrote the session.
            owner = str(row.user_id)
            qas: list = []
            traces: list = []
            if last_n > 0:
                manager = get_session_manager()
                qas = await manager.get_session(
                    user_id=owner, session_id=session_id, last_n=last_n, formatted=False
                )
                try:
                    traces = await manager.get_agent_trace_session(
                        user_id=owner, session_id=session_id
                    )
                except Exception:
                    logger.debug(
                        "Trace steps unavailable for session %s", session_id, exc_info=True
                    )
        record = row.to_dict()
        record["qas"] = [
            entry.model_dump(mode="json") if hasattr(entry, "model_dump") else entry
            for entry in (qas or [])[-last_n:]
        ]
        record["traces"] = (
            [
                step.model_dump(mode="json") if hasattr(step, "model_dump") else step
                for step in (traces or [])[-last_n:]
            ]
            if last_n > 0
            else []
        )
        return self._mark_owner(record, str(user.id))

    async def delete_session(self, session_id: str) -> bool:
        """Delete one of the caller's own sessions; False when it has none.

        Removes its turns, trace steps, session context and usage rows. Lessons
        an ``improve`` already distilled from it stay in the graph.
        """
        response = await self._service_request(
            "DELETE", _session_path(session_id), timeout=SESSION_WRITE_TIMEOUT_SECONDS
        )
        if response is not None:
            if _is_missing_route(response):
                raise CogneeRequestError(
                    "This Cognee server cannot delete sessions "
                    "(DELETE /api/v1/sessions/{id}); update it.",
                    response,
                )
            if _is_no_such_session(response):
                return False
            _raise_for_status(response, "Deleting the session")
            return True
        with redirect_stdout(sys.stderr):
            return bool(
                await self.cognee.session.delete_session(session_id, **await caller_user_kwargs())
            )

    async def close(self):
        """Close the HTTP clients: API mode's, and the serve connection's if one was made."""
        if self.use_api and hasattr(self, "client"):
            await self.client.aclose()
        serve_http = self.__dict__.pop("_serve_http", None)
        if serve_http is not None:
            await serve_http.aclose()


class _NoCookies(http.cookiejar.CookieJar):
    """A cookie jar that never stores a cookie (see ``CogneeClient.__init__``)."""

    def set_cookie(self, cookie: http.cookiejar.Cookie) -> None:
        return None

    def extract_cookies(self, response: Any, request: Any) -> None:
        return None
