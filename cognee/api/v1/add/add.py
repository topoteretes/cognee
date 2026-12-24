from typing import Any
from uuid import UUID

from fastapi import UploadFile

from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.vector.embeddings.config import EmbeddingConfig
from cognee.infrastructure.llm.config import LLMConfig
from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.engine.operations.setup import setup
from cognee.modules.observability import (
    COGNEE_DATASET_NAME,
    MEMORY_COLLECTION,
    MEMORY_OPERATION,
    MEMORY_SYSTEM,
    increment_items_stored,
    new_span,
    record_operation_duration,
)
from cognee.modules.pipelines import Task, run_pipeline
from cognee.modules.pipelines.layers.pipeline_execution_mode import get_pipeline_executor
from cognee.modules.pipelines.layers.resolve_authorized_user_dataset import (
    resolve_authorized_user_dataset,
)
from cognee.modules.pipelines.models.PipelineRunInfo import (
    PipelineRunAlreadyCompleted,
    PipelineRunCompleted,
)
from cognee.modules.pipelines.operations.reserve_pipeline_run import ReservedPipelineRun
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import ADD_PIPELINE_NAME
from cognee.tasks.code_graph.config import (
    CodeGraphConfig,
    add_codegraph_options,
    validate_codegraph_config,
)
from cognee.tasks.ingestion import ingest_data, resolve_data_directories
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.dlt_config import resolve_dlt_options, with_csv_loader_options
from cognee.tasks.ingestion.ignore import ingest_ignore_scope
from cognee.tasks.ingestion.refuse_changed_existing_documents import (
    refuse_changed_existing_documents,
)
from cognee.tasks.ingestion.resolve_dlt_sources import resolve_dlt_sources
from cognee.tasks.ingestion.screen_server_paths import screen_server_paths
from cognee.tasks.ingestion.strict_ingest_preflight import preflight_strict_ingest
from cognee.tasks.ingestion.utils import materialize_stream_for_background

logger = get_logger()


async def add(
    data: str | list[str] | UploadFile | list[UploadFile] | DataItem | list[DataItem] | Any,
    dataset_name: str = DEFAULT_DATASET_NAME,
    user: User = None,
    node_set: list[str] | None = None,
    vector_db_config: dict | None = None,
    graph_db_config: dict | None = None,
    dataset_id: UUID | None = None,
    preferred_loaders: dict[str, dict[str, Any]]
    | list[str | dict[str, dict[str, Any]]]
    | None = None,
    dlt_config: dict | None = None,
    incremental_loading: bool = True,
    data_per_batch: int | None = 20,
    importance_weight: float | None = 0.5,
    run_in_background: bool = False,
    llm_config: LLMConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    data_cache: bool = True,
    skip_connection_test: bool = False,
    exclude: list[str] | None = None,
    use_default_ignores: bool = True,
    cogneeignore_choice: str | None = None,
    custom_cogneeignore_text: str | None = None,
    documents_only: bool = False,
    codegraph_config: CodeGraphConfig | None = None,
    branch: str | None = None,
    reserved_run: ReservedPipelineRun | None = None,
    **kwargs,
):
    """
    Ingest data into a dataset, ready for cognify() to turn into memory.

    add() is the staging step of the memory API: one call takes text, files, folders,
    uploads, web pages, code repositories or database tables, and leaves each one as a
    stored document in the dataset, with its original, its text, its metadata and a
    stable ``data_id``. It builds no graph and computes no embeddings; ``cognify()``
    does that over what add() stored, and ``remember()`` runs add() + cognify() (and
    improve()) in one call. Reach for add() directly to stage data before a separate
    cognify(), or for the options remember() does not forward (``skip_connection_test``,
    the dlt option ``column_value_columns``).

    What add() handles for you:
        - **Dataset and permissions**: the dataset is looked up among the user's own
          datasets by name (or by ``dataset_id``, which also reaches a dataset shared
          with the user) and must grant the user write permission. A name that does not
          exist yet creates the dataset and gives its creator read, write, delete and
          share permission on it.
        - **Loading**: folders are expanded (subfolders included) and every item is
          handed to the loader registered for its type, so the dataset holds the item's
          text next to its original; ``preferred_loaders`` steers that choice.
        - **Storage and identity**: originals and text are stored under cognee's data
          root (local or S3). Items are matched by content hash within the dataset, so
          adding the same content again returns the stored document's ``data_id``
          instead of duplicating it.
        - **Run tracking**: ingestion is a pipeline run on the dataset (``add_pipeline``),
          recorded and reported like cognify's runs, and it takes the same per-dataset
          lock, so within one process add, cognify and forget on one dataset run one
          after another.

    What you must provide:
        - An LLM key only for images, audio and video: their loaders need an LLM to
          describe or transcribe them, and they raise when none is configured. Otherwise
          add() makes no LLM call and validates only the embedding side of the provider
          config, so text, documents, code, web pages and databases ingest on a keyless
          install.
        - A ``user`` when acting for someone; without one the default user is used
          (created on first use).
        - Then ``cognify()`` (or ``remember()``) to make the data searchable.

    While connected to a running instance through ``cognee.serve()``, add() forwards
    only ``data`` and ``dataset_name`` to that server, and the other options are not
    sent (``branch`` raises instead of being dropped).

    add() creates documents; it never updates one. A file that already exists in
    the dataset (the same path, or the same filename for an upload) with different
    content raises ``DocumentUpdateRequiredError``: replace the stored version with
    ``update(data_id=..., data=..., dataset_id=...)`` so the document keeps its id
    and its graph is replaced in place. Re-adding identical content is a no-op.

    Supported Input Types:
        - **Text strings**: any string that is not a path, URL or connection string is
          stored as a text document
        - **File paths and folders**: local paths as strings in these formats:
            * Absolute paths: "/path/to/document.pdf"
            * File URLs: "file:///path/to/document.pdf" or "file://relative/path.txt"
            * S3 paths: "s3://bucket-name/path/to/file.pdf"
          Paths are read with the server's own access, so API requests refuse them
          unless ``ACCEPT_LOCAL_FILE_PATH=true``; the SDK and CLI accept them by default.
        - **File uploads**: FastAPI ``UploadFile`` objects, which is what ``POST /api/v1/add``
          hands in for its multipart ``data`` field; each is stored under its upload
          filename. Plain open file objects (``open(path, "rb")``, ``BytesIO``) are not
          accepted: pass the file's path instead.
        - **Web URLs**: "https://example.com/page" is fetched and ingested as a page,
          through Tavily when ``TAVILY_API_KEY`` is set, else Keenable when
          ``KEENABLE_API_KEY`` is set, else the built-in crawler. API calls need
          ``ALLOW_HTTP_REQUESTS=true`` on the server; the refusal comes before any work
          starts, also with ``run_in_background=True``.
        - **Code repository URLs**: "https://github.com/<owner>/<repo>" (or a gitlab.com
          project, or any URL ending in .git) is shallow-cloned and ingested as ONE
          code-repo item that cognify runs through the enola code graph pipeline
          (cross-file edges), plus the repo's documents; same as adding a local code
          project directory. Requires git on PATH, and ALLOW_HTTP_REQUESTS=true on
          the server for API calls. Pass
          ``branch`` to clone a branch other than the remote's default.
        - **Database connection strings**: "postgresql://...", "mysql://...",
          "sqlite:///path/to/file.db" and the other schemes in
          ``create_dlt_source.DB_CONNECTION_PATTERNS`` are read through dlt, with
          ``dlt_config["query"]`` as an optional single-table filter. The connection is
          made from the machine running cognee: the SDK, CLI and MCP server ingest a
          database by default, the API server refuses it (422
          ``DatabaseIngestionDisabled``) unless ``ALLOW_DATABASE_INGESTION=true``, and
          ``false`` refuses it everywhere. A network caller (the API, MCP over sse /
          http) may reach only a database on a public server, or also one on a
          private address with ``ALLOW_PRIVATE_DATABASE_HOSTS=true``; the SDK, CLI and
          MCP over stdio always reach ``localhost`` and private addresses. Cognee's own databases
          are refused whatever the setting, and a sqlite:/// path must be an existing
          file.
        - **Lists**: Multiple files or text strings in a single call

    Supported File Formats:
        - Text files (.txt, .md); CSV files are read through dlt as table rows
        - PDFs (.pdf)
        - Images (.png, .jpg, .jpeg) - described by the configured LLM's vision model
        - Audio files (.mp3, .wav) - transcribed by the configured LLM provider
        - Code files (.py, .js, .ts, etc.) - stored as code, so cognify builds a code
          graph from them without an LLM; ``preferred_loaders=["text_loader"]`` treats
          one as a plain document instead
        - Office documents (.docx, .pptx) - with the ``docs`` or ``docling`` extra

    Workflow:
        1. **Checks before any write**: remote-fetch permission, server-path screening,
           provider config, and the dataset's write permission (creating it if new).
        2. **Source expansion**: database connection strings and dlt resources become
           individual items.
        3. **Changed-file check**: a file the dataset holds with other content refuses
           the whole call (see above), before any item is written; folders are checked
           file by file.
        4. **Ingestion**: the pipeline expands folders, repository URLs and CSV files,
           then each item is loaded, stored and recorded as a ``Data`` row of the
           dataset, tagged with ``node_set`` and ``importance_weight``.

    Args:
        data: The data to ingest. Can be:
            - Single text string: "Your text content here"
            - Absolute file path: "/path/to/document.pdf"
            - File URL: "file:///absolute/path/to/document.pdf" or "file://relative/path.txt"
            - S3 path: "s3://my-bucket/documents/file.pdf"
            - List of mixed types: ["text content", "/path/file.pdf", "file://doc.txt"]
            - File upload: a FastAPI UploadFile, as POST /api/v1/add receives it
            - url: A web link url (https or http); a GitHub/GitLab repository URL is
              cloned and indexed as a code graph instead of fetched as a page
        dataset_name: Name of the dataset to store data in. Defaults to "main_dataset".
                    A dataset is the unit of permissions, of cognify() runs and, with
                    backend access control on, of isolated graph and vector stores, so
                    separate datasets keep different knowledge domains apart.
        user: User object for authentication and permissions. Uses default user if None.
              Default user: "default_user@example.com" (created automatically on first use).
        node_set: Optional NodeSet names to tag these documents with. cognify() links
                 their documents and chunks to those NodeSet nodes, so
                 ``recall(node_name=...)`` / ``search(node_name=...)`` can scope retrieval
                 to them. Not an access-control mechanism. Re-adding an existing document
                 without ``node_set`` keeps its stored tags; ``[]`` clears them.
        vector_db_config: Optional configuration for vector database (for custom setups).
        graph_db_config: Optional configuration for graph database (for custom setups).
        dataset_id: Optional specific dataset UUID to use instead of dataset_name; the
                    way to write to a dataset another user shared with you. An id that
                    matches no dataset raises ``DatasetNotFoundError``.
        preferred_loaders: Loader names to try first, each optionally with that loader's
                           options, as a dict ``{"dlt_csv_loader": {...}}`` or a list
                           ``["csv_loader"]`` / ``[{"dlt_csv_loader": {...}}]`` (strings and
                           dicts may be mixed; a loader named twice keeps its last options).
                           Web-page extraction rules go here too, with the ``scraping``
                           extra: ``{"beautiful_soup_loader": {"extraction_rules": ...}}``.
        dlt_config: Options that apply only to dlt sources (connection strings, dlt
                    resources, CSV files): ``primary_key``, ``write_disposition``,
                    ``query``, ``max_rows_per_table``, ``column_value_columns``,
                    ``temporal_columns``. See ``cognee.tasks.ingestion.dlt_config``.
                    The same options are still accepted as bare keyword arguments;
                    giving one both ways raises.
        run_in_background: If True, starts ingestion asynchronously and returns immediately.
                           DLT orphan cleanup is skipped; propagating upstream deletions
                           requires a successful foreground sync.
                           If False (default), waits for completion before returning.
        codegraph_config: Options for code repositories (``CodeGraphConfig``).
                 ``repo_credentials``: a token used to clone private GitHub/GitLab
                 repository URLs in ``data``. It reaches git only through environment
                 config, never the URL or the stored rows. ``include_documents``
                 (default True): set it False to index a repository's code graph
                 only, leaving its README and docs un-ingested. ``repo_credentials``
                 or ``include_documents=False`` requires ``data`` to hold a
                 repository, and the repository is then
                 cloned before add() returns, also with ``run_in_background=True``.
                 ``treat_as_repository`` (default False): every item in ``data`` is a
                 repository spec, cloned or used in place without detection. Use it
                 for what detection cannot see: a Bitbucket or self-hosted forge URL
                 without ``.git``, an ssh remote (``git@host:owner/repo``), or a
                 source tree with no build manifest and no ``.git``. An item that is
                 neither a directory nor a git remote raises. While connected to a
                 remote instance the options are sent to it, and declared
                 repositories travel as specs the server clones or reads itself. The
                 keys ``cognify()`` reads are accepted and ignored.
        importance_weight: The documents' importance, 0 to 1 (default 0.5). It is stored
                           on each document and carried to its chunks, and the hybrid
                           retriever (the default search type) scales a chunk's ranking
                           score by a factor from 0.75 (weight 0) to 1.25 (weight 1).
        extraction_rules / tavily_config / soup_crawler_config: accepted and ignored.
                           Pass extraction rules through ``preferred_loaders`` (above);
                           Tavily is configured by ``TAVILY_API_KEY``.
        exclude: Gitignore-style patterns (e.g. ["*.pdf", "drafts/"]) skipped when a directory is
                 walked. Highest precedence, above any .cogneeignore file. Files passed by name
                 are filtered by the built-in deny rules (a junk-named file is refused).
        use_default_ignores: Set False to disable the built-in skips (.DS_Store, .git/, .env,
                 __pycache__/, node_modules/, ...). A .cogneeignore file in the directory (or
                 ~/.cognee/.cogneeignore) can also re-include them with `!` patterns.
        cogneeignore_choice: FR-0033 folder gate. Every folder ingest requires a
                 `.cogneeignore` at the target root. When one is missing: "default" creates
                 the standard template at the target, "custom" creates
                 `custom_cogneeignore_text` (empty when None), "deny" blocks. None (default)
                 blocks with a structured `cogneeignore_denied` error naming the remediation.
        custom_cogneeignore_text: File content for cogneeignore_choice="custom".
        branch: Branch to clone for the GitHub/GitLab repository URL(s) in ``data``, instead of
                the remote's default. Each branch is cloned into its own directory, so adds on
                different branches never touch each other's clone. A dataset holds one branch of
                a URL at a time: adding it on another branch re-indexes the code graph, but the
                documents ingested from the previous branch stay. A missing branch raises
                ``CodeRepositoryError``; not supported while connected to a remote instance.
        reserved_run: An add run recorded as started before this call
                (``reserve_pipeline_run``), which this call's run continues instead of
                starting its own, under the same run id and ownership lock. ``remember()``
                reserves it so the dataset's status shows the run from the moment it
                answers. It must be reserved for the dataset this call writes; not supported
                while connected to a remote instance.

    Returns:
        PipelineRunInfo: Information about the ingestion pipeline execution including:
            - Pipeline run ID for tracking
            - Dataset ID where data was stored
            - Processing status and any errors
            - ``data_ids``: the id of every data item this call stored (or found
              already present with identical content) — use these for later
              ``update()`` / ``datasets.delete_data()`` calls instead of
              re-deriving ids from content. They do not line up with the inputs:
              a directory yields one id per file, and duplicates and items that
              failed are left out. ``None`` with ``run_in_background=True``,
              since the items are not stored yet when ``add()`` returns
            - Execution timestamps and metadata

    Next Steps:
        After successfully adding data, call `cognify()` to process the ingested content:

        ```python
        import cognee

        # Step 1: Add your data (text content or file path)
        await cognee.add("Your document content")  # Raw text
        # OR
        await cognee.add("/path/to/your/file.pdf")  # File path

        # Step 2: Process into knowledge graph
        await cognee.cognify()

        # Step 3: Search and query
        results = await cognee.search("What insights can you find?")
        ```

    Example Usage:
        ```python
        # Add a single text document
        await cognee.add("Natural language processing is a field of AI...")

        # Add multiple files with different path formats
        await cognee.add([
            "/absolute/path/to/research_paper.pdf",        # Absolute path
            "file://relative/path/to/dataset.csv",         # Relative file URL
            "file:///absolute/path/to/report.docx",        # Absolute file URL
            "s3://my-bucket/documents/data.json",           # S3 path
            "Additional context text"                       # Raw text content
        ])

        # Add to a specific dataset
        await cognee.add(
            data="Project documentation content",
            dataset_name="project_docs"
        )

        # Add a single file
        await cognee.add("/home/user/documents/analysis.pdf")

        # Add a single url with BeautifulSoup extraction rules (needs the scraping extra)
        extraction_rules = {
            "title": {"selector": "title"},
            "paragraphs": {"selector": "p", "all": True},
        }
        await cognee.add(
            "https://example.com",
            preferred_loaders=[{"beautiful_soup_loader": {"extraction_rules": extraction_rules}}],
        )

        # Add a single url and tavily extract ingestion method
        Make sure to set TAVILY_API_KEY = YOUR_TAVILY_API_KEY as a environment variable
        await cognee.add("https://example.com")

        # Add a single url and keenable extract ingestion method
        Make sure to set KEENABLE_API_KEY = YOUR_KEENABLE_API_KEY as a environment variable
        (Tavily takes precedence if both keys are set.)
        await cognee.add("https://example.com")

        # Add multiple urls
        await cognee.add(["https://example.com","https://books.toscrape.com"])
        ```

    Environment Variables:
        - LLM_API_KEY: API key for your LLM provider (OpenAI, Anthropic, etc.). add()
          needs it only for images, audio and video; when unset, the cognify() that
          follows runs on local models (GLiNER extraction, fastembed embeddings).

        Optional:
        - LLM_PROVIDER: "openai" (default), "anthropic", "gemini", "ollama", "mistral", "bedrock"
        - LLM_MODEL: Model name (default: "openai/gpt-6-luna")
        - DEFAULT_USER_EMAIL: Custom default user email
        - DEFAULT_USER_PASSWORD: Custom default user password
        - VECTOR_DB_PROVIDER: "lancedb" (default), "pgvector"
        - GRAPH_DATABASE_PROVIDER: "ladybug" (default), "neo4j"
        - TAVILY_API_KEY: YOUR_TAVILY_API_KEY
        - KEENABLE_API_KEY: YOUR_KEENABLE_API_KEY

    """
    # Route to remote instance if connected via serve()
    from cognee.api.v1.serve.state import get_remote_client

    codegraph_config = validate_codegraph_config(codegraph_config)

    client = get_remote_client()
    if client is not None:
        if reserved_run is not None:
            raise ValueError(
                "reserved_run is not supported while connected to a remote Cognee instance: "
                "the remote runs the pipeline and records its own run."
            )
        if branch is not None:
            # client.add() sends only the data and the dataset name, so the remote would
            # clone the default branch instead.
            raise ValueError(
                "branch is not supported while connected to a remote Cognee instance. "
                "Call cognee.disconnect() to clone the branch locally."
            )
        # Only what add would do differently: the client refuses a server that
        # predates the field, which a config restating the defaults (or holding
        # only cognify()'s keys) must not trip.
        result = await client.add(
            data, dataset_name, codegraph_config=add_codegraph_options(codegraph_config)
        )
        # Wrap in a simple namespace so callers expecting .model_dump() still work
        from types import SimpleNamespace

        return SimpleNamespace(**result)

    if branch is not None:
        from cognee.tasks.code_graph.resolve_repo import check_branch_name

        # Before anything is written, and before the name can reach git.
        check_branch_name(branch)

    from cognee.tasks.web_scraper.ssrf_protection import require_http_requests_allowed_for

    # Before any work starts: with run_in_background the fetch runs after this call
    # has returned, where its refusal would never reach the caller.
    require_http_requests_allowed_for(data)

    # With the server-path gate closed, decide here, once, what each caller
    # string is: before anything is written (a refused call leaves no dataset
    # behind) and before anything below (CSV detection, the changed-document
    # check, the pipeline) could look it up on disk.
    # Declared repository specs are not screened as text or paths: an ssh remote
    # is not a server path. Their own gate refuses the local ones here, like the
    # screen does: before anything is written, so a refused call leaves no
    # dataset behind.
    from cognee.tasks.ingestion.resolve_data_directories import is_documents_only_enabled

    include_documents = codegraph_config.get("include_documents", True)
    treat_as_repository = codegraph_config.get("treat_as_repository", False)
    # Both ask for a code graph, which the pin refuses.
    if is_documents_only_enabled() and (treat_as_repository or not include_documents):
        from cognee.modules.ingestion.exceptions import IngestionError

        raise IngestionError(
            message="Codegraph repository ingestion is refused by COGNEE_DOCUMENTS_ONLY=true.",
            status_code=400,
        )
    if treat_as_repository:
        from cognee.tasks.code_graph.code_repo import require_access_for_declared_repositories

        require_access_for_declared_repositories(data)
    else:
        data = screen_server_paths(data)

    from cognee.modules.ingestion.exceptions import IngestionError
    from cognee.modules.integrations.local_folder.preflight import (
        IngestPreflightBlockedError,
        preflight_ingest_data,
    )

    # Strict ingest (COGNEE_STRICT_INGEST_PATHS) + FR-0033 folder gate: refuse the
    # whole request before anything is created, so a refused request leaves no
    # empty dataset behind. The reconcile choice travels in the ignore scope so
    # the preflight gate sees the caller's approved decision.
    with ingest_ignore_scope(
        exclude,
        use_default_ignores,
        documents_only,
        cogneeignore_choice=cogneeignore_choice,
        custom_cogneeignore_text=custom_cogneeignore_text,
    ):
        preflight_strict_ingest(data)

        # Ingest preflight hook (FR-0032): with a hook registered (the team stack's
        # secret scan), server-path files and staged upload bytes are scanned
        # before anything is stored; a block refuses the request whole with 400.
        # Inside the scope, so a folder is scanned with the ignore options it is
        # ingested with. No hook registered (upstream default) costs one env read.
        try:
            await preflight_ingest_data(data)
        except IngestPreflightBlockedError as error:
            raise IngestionError(message=str(error), status_code=400) from error

    if preferred_loaders is not None:
        # A dict is one entry mapping loader names to their options; iterating it
        # directly would yield only the names and drop the options.
        if isinstance(preferred_loaders, dict):
            preferred_loaders = [preferred_loaders]
        transformed = {}
        for item in preferred_loaders:
            if isinstance(item, dict):
                transformed.update(item)
            else:
                transformed[item] = {}
        preferred_loaders = transformed

    # DLT options, from dlt_config and the bare keyword arguments. The CSV
    # route reads them from the loader's preferred_loaders entry; the
    # DB-source route from resolve_dlt_sources below.
    dlt_options = resolve_dlt_options(dlt_config, kwargs)
    preferred_loaders = with_csv_loader_options(preferred_loaders, dlt_options)

    # add() stages data and makes no LLM call of its own, so it validates the
    # embedding side of the provider config only. Whether the run needs an LLM
    # is decided where the LLM is used: remember() and cognify() from their
    # task lists, and the media loaders -- the one ingestion step that calls
    # the LLM -- at the moment they would (``require_llm_for_media``). Keyless
    # ingestion (local GLiNER extractor, local embedder) is a supported mode,
    # and a guess made here about a file whose loader is not resolved yet was
    # blocking it.
    from cognee.modules.preflight import validate_provider_config

    validate_provider_config(needs_llm=False)

    await setup()

    # The pipeline-run log writers INSERT the operation-record columns
    # (user_id, outcome, tokens, ...), so an existing database must be at the
    # current Alembic head before the first write — same gate as cognify().
    from cognee.modules.migrations.startup import run_migrations_and_block

    await run_migrations_and_block(dataset_id or dataset_name, user)

    import time as _time

    _add_start_ns = _time.monotonic_ns()

    with new_span("memory.store") as _span:
        _span.set_attribute(MEMORY_SYSTEM, "cognee")
        _span.set_attribute(MEMORY_OPERATION, "store")
        _span.set_attribute(MEMORY_COLLECTION, dataset_name or "main_dataset")
        _span.set_attribute(COGNEE_DATASET_NAME, dataset_name or "main_dataset")

    user, authorized_dataset = await resolve_authorized_user_dataset(
        dataset_name=dataset_name, dataset_id=dataset_id, user=user
    )

    # The dataset is resolved (created if needed) and write-checked above; hand
    # its id to the ingestion task so it does not resolve the name again on
    # every item (the pipeline also passes the dataset via ctx — this keeps the
    # non-pipeline fallback on the cheap branch too).
    tasks = [
        Task(
            resolve_data_directories,
            include_subdirectories=True,
            branch=branch,
            needs_llm=False,
            documents_only=documents_only,
        ),
        Task(
            ingest_data,
            dataset_name,
            user,
            node_set,
            authorized_dataset.id,
            preferred_loaders,
            importance_weight,
            needs_llm=False,
        ),
    ]

    # The pipeline runner resolves directories and repository URLs itself, but with
    # the defaults: no credentials, documents included. A call that sets a
    # codegraph_config option runs the same resolver here first, with the options; the
    # runner and the task above then see already-resolved items and pass them through.
    if codegraph_config.get("repo_credentials") or not include_documents or treat_as_repository:
        with ingest_ignore_scope(
            exclude,
            use_default_ignores,
            documents_only,
            cogneeignore_choice=cogneeignore_choice,
            custom_cogneeignore_text=custom_cogneeignore_text,
        ):
            data = await resolve_data_directories(
                data,
                include_subdirectories=True,
                user=user,
                dataset_id=authorized_dataset.id,
                credentials=codegraph_config.get("repo_credentials"),
                include_documents=include_documents,
                treat_as_repository=treat_as_repository,
                branch=branch,
            )
        repositories = [
            item
            for item in data
            if isinstance(item, DataItem)
            and (item.system_metadata or {}).get("source") == "code_repo"
        ]
        # Under documents_only or the pin a repository is its documents, with no manifest.
        documents = [item for item in data if isinstance(item, DataItem) and item.cognee_path]
        if not repositories and not documents:
            raise CogneeValidationError(
                "codegraph_config applies to repositories, but nothing in data is one: pass a "
                "GitHub/GitLab repository URL or a local code project directory."
            )
        if codegraph_config.get("repo_credentials") and any(
            "repo_url" not in item.system_metadata for item in repositories
        ):
            raise CogneeValidationError(
                "repo_credentials applies to repository URLs, not to a local directory, "
                "which is read in place."
            )

    # Expand DLT resources (and auto-detected CSV/connection strings) into
    # standard DataItems before the pipeline sees them. orphan_cleanup (when
    # not None) deletes dlt rows no longer present in the source and records
    # the dlt loads each document source committed; it is deferred until after
    # the fresh rows are committed to avoid a data-loss window on a mid-ingest
    # failure.
    # The dataset's stored name, not the caller's argument: a DLT manifest's
    # identity is seeded from (dataset name, source name), and update()'s
    # rebuild re-adds by dataset_id alone. Passing None there would mint a
    # second manifest for the same source.
    data, orphan_cleanup = await resolve_dlt_sources(
        data,
        dataset_name=authorized_dataset.name,
        user=user,
        dataset_id=authorized_dataset.id,
        **dlt_options,
    )

    # A file the dataset already holds with other content is an update in
    # disguise: refuse the whole request now, before the pipeline writes the
    # items ahead of it one by one, and point at update().
    # The scope carries exclude/use_default_ignores to every directory walk
    # below (this check and both pipeline resolution points).
    with ingest_ignore_scope(
        exclude,
        use_default_ignores,
        documents_only,
        cogneeignore_choice=cogneeignore_choice,
        custom_cogneeignore_text=custom_cogneeignore_text,
    ):
        await refuse_changed_existing_documents(
            data, user, authorized_dataset, documents_only=documents_only
        )

        # Background runs must not depend on caller/request-scoped stream lifetimes.
        # Materialize stream-like inputs into owned in-memory buffers up front.
        if run_in_background:
            # The detached pipeline has not committed when this call returns.
            # Never delete the previous data without proof its replacement succeeded.
            if orphan_cleanup is not None:
                logger.warning(
                    "Skipping DLT orphan cleanup for background ingestion: upstream deletions are "
                    "not propagated and document syncs record no committed loads, so the next sync "
                    "reads every staged row again; reload the affected source in the foreground."
                )
                orphan_cleanup = None
            data = await materialize_stream_for_background(data)

        pipeline_executor_func = get_pipeline_executor(run_in_background=run_in_background)

        result = await pipeline_executor_func(
            pipeline=run_pipeline,
            tasks=tasks,
            datasets=[authorized_dataset.id],
            data=data,
            user=user,
            pipeline_name=ADD_PIPELINE_NAME,
            vector_db_config=vector_db_config,
            graph_db_config=graph_db_config,
            incremental_loading=incremental_loading,
            data_per_batch=data_per_batch,
            llm_config=llm_config,
            embedding_config=embedding_config,
            data_cache=data_cache,
            skip_connection_test=skip_connection_test,
            reserved_run=reserved_run,
            # run_tasks resolves repository URLs itself, before this task list runs.
            extras={"repo_branch": branch},
        )

    # run_pipeline_blocking returns {dataset_id: PipelineRunInfo} but callers
    # expect a single PipelineRunInfo (add always processes one dataset).
    if isinstance(result, dict) and len(result) == 1:
        result = next(iter(result.values()))

    # Executors may return an error result rather than raise. Only a successful
    # foreground completion proves it is safe to remove the previous records.
    if orphan_cleanup is not None and isinstance(
        result, (PipelineRunCompleted, PipelineRunAlreadyCompleted)
    ):
        await orphan_cleanup()

    _duration_ms = (_time.monotonic_ns() - _add_start_ns) / 1_000_000
    _attrs = {
        "memory.system": "cognee",
        "memory.operation": "store",
        "memory.collection": dataset_name or "main_dataset",
    }
    record_operation_duration(_duration_ms, _attrs)
    item_count = len(data) if hasattr(data, "__len__") else 1
    increment_items_stored(item_count, _attrs)

    return result
