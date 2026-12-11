from fastapi import status

from cognee.exceptions import (
    CogneeApiError,
    CogneeConfigurationError,
    CogneeSystemError,
    CogneeValidationError,
)


class DatabaseNotCreatedError(CogneeSystemError):
    """
    Represents an error indicating that the database has not been created. This error should
    be raised when an attempt is made to access the database before it has been initialized.

    Inherits from CogneeSystemError. Overrides the constructor to include a default message and
    status code.
    """

    def __init__(
        self,
        message: str = "The database has not been created yet. Please call `await setup()` first.",
        name: str = "DatabaseNotCreatedError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
        log: bool = True,
        log_level: str = "ERROR",
    ):
        super().__init__(message, name, status_code, log=log, log_level=log_level)


class UnsupportedGraphOperation(CogneeApiError):
    """Raised when a graph adapter does not implement a narrow optional operation."""

    def __init__(
        self,
        message: str = "This graph backend does not support this operation.",
        name: str = "UnsupportedGraphOperation",
        status_code: int = status.HTTP_501_NOT_IMPLEMENTED,
    ):
        super().__init__(message, name, status_code)


class UnsupportedProvenanceCapability(CogneeApiError):
    """Raised when an adapter does not implement graph provenance operations."""

    def __init__(
        self,
        message: str = "This backend does not support graph provenance yet.",
        name: str = "UnsupportedProvenanceCapability",
        status_code: int = status.HTTP_501_NOT_IMPLEMENTED,
    ):
        super().__init__(message, name, status_code, log=False)


class EntityNotFoundError(CogneeValidationError):
    """
    Represents an error when a requested entity is not found in the database. This class
    inherits from CogneeValidationError.

    Public methods:

    - __init__ : Initializes the EntityNotFoundError with a specific message, name, and
    status code.

    Instance variables:

    - message: A string containing the error message.
    - name: A string representing the name of the error type.
    - status_code: An integer indicating the HTTP status code associated with the error.
    """

    def __init__(
        self,
        message: str = "The requested entity does not exist.",
        name: str = "EntityNotFoundError",
        status_code=status.HTTP_404_NOT_FOUND,
    ):
        # log=False: this is raised in routine control flow (caught in user
        # resolution, migrations, pruning, graph projection, etc.), so logging
        # every occurrence at ERROR would be noise. super() still populates
        # Exception.args and preserves chaining.
        super().__init__(message, name, status_code, log=False)


class EntityAlreadyExistsError(CogneeValidationError):
    """
    Represents an error when an entity creation is attempted but the entity already exists.

    This class is derived from CogneeValidationError and is used to signal a conflict in operations
    involving resource creation.
    """

    def __init__(
        self,
        message: str = "The entity already exists.",
        name: str = "EntityAlreadyExistsError",
        status_code=status.HTTP_409_CONFLICT,
    ):
        super().__init__(message, name, status_code)


class NodesetFilterNotSupportedError(CogneeConfigurationError):
    """
    Raise an exception when a nodeset filter is not supported by the current database.

    This exception inherits from `CogneeConfigurationError` and is designed to provide information
    about the specific issue of unsupported nodeset filters in the context of graph
    databases.
    """

    def __init__(
        self,
        message: str = "The nodeset filter is not supported in the current graph database.",
        name: str = "NodeSetFilterNotSupportedError",
        status_code=status.HTTP_404_NOT_FOUND,
    ):
        # log=False: a missing nodeset filter is a capability difference between
        # backends, not an application error worth logging on every raise.
        super().__init__(message, name, status_code, log=False)


class EmbeddingException(CogneeConfigurationError):
    """
    Custom exception for handling embedding-related errors.

    This exception class is designed to indicate issues specifically related to embeddings
    within the application. It extends the base exception class CogneeConfigurationError allows
    for customization of the error message, name, and status code.
    """

    def __init__(
        self,
        message: str = "Embedding Exception.",
        name: str = "EmbeddingException",
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class EmbeddingTimeoutError(EmbeddingException):
    """The embedding provider did not answer before the request deadline.

    This is not a configuration rejection: the settings may be correct and the
    request may succeed when retried, but the provider was too slow. Reporting
    it as 504 lets a caller distinguish it from a 422 (bad endpoint, model or
    input) and back off or raise the deadline instead of changing settings.
    """

    def __init__(
        self,
        message: str = "Embedding request timed out.",
        name: str = "EmbeddingTimeoutError",
    ):
        super().__init__(message, name, status.HTTP_504_GATEWAY_TIMEOUT)


class EmbeddingContextWindowTooSmallError(EmbeddingException):
    """Raised when over-length embedding input cannot be split any further."""

    def __init__(
        self,
        message: str = "Text is too short to split further but exceeds context window.",
        name: str = "EmbeddingContextWindowTooSmallError",
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class EmbeddingEncodingError(EmbeddingException):
    """Raised when base64 vectors were requested but the server answered otherwise.

    The route does not support base64, whether picked by default for OpenAI's API or
    set via EMBEDDING_ENCODING_FORMAT: a provider or proxy translated the request into
    its own format (Bedrock answers with 1-bit binary vectors, as a list), the payload
    does not decode as little-endian float32, or the server refused the parameter. Only
    the openai_compatible engine raises this for a refusal; the LiteLLM engine re-raises
    litellm's 400/422 and logs ENCODING_FORMAT_HINT. Terminal: the same request gets the
    same answer, so the engines never retry it.
    """

    def __init__(self, detail: str):
        super().__init__(
            f"The embedding server did not return base64 vectors ({detail}). This "
            "provider or route does not support base64 embeddings. Fix: set "
            "EMBEDDING_ENCODING_FORMAT=float in your .env file or environment, or "
            "remove the setting if you set it to base64.",
            name="EmbeddingEncodingError",
        )


class EmbeddingCredentialsError(EmbeddingException):
    """
    Raised when the embedding endpoint rejects the request's credentials.

    Covers both directions: credentials the server does not accept (401) and
    credentials it accepts but does not permit for this model or organization
    (403). Neither can clear inside a retry window, so engines raise this
    instead of the provider's own class: keeping the failure inside the
    ``CogneeApiError`` family is what lets the API return an actionable 422
    rather than a 500, while listing it as terminal is what stops the backoff
    ladder. The provider's own message is carried through as *message*.
    """

    def __init__(
        self,
        message: str = "Embedding endpoint rejected the credentials.",
        name: str = "EmbeddingCredentialsError",
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class MissingQueryParameterError(CogneeValidationError):
    """
    Raised when neither 'query_text' nor 'query_vector' is provided,
    and at least one is required to perform the operation.
    """

    def __init__(
        self,
        name: str = "MissingQueryParameterError",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        message = "One of query_text or query_vector must be provided!"
        super().__init__(message, name, status_code)


class MutuallyExclusiveQueryParametersError(CogneeValidationError):
    """
    Raised when both 'text' and 'embedding' are provided to the search function,
    but only one type of input is allowed at a time.
    """

    def __init__(
        self,
        name: str = "MutuallyExclusiveQueryParametersError",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        message = "The search function accepts either text or embedding as input, but not both."
        super().__init__(message, name, status_code)


class CacheConnectionError(CogneeConfigurationError):
    """
    Raised when connection to the cache database (e.g., Redis) fails.

    This error indicates that the cache service is unavailable or misconfigured.
    """

    def __init__(
        self,
        message: str = "Failed to connect to cache database. Please check your cache configuration.",
        name: str = "CacheConnectionError",
        status_code: int = status.HTTP_503_SERVICE_UNAVAILABLE,
    ):
        super().__init__(message, name, status_code)


class SessionQAEntryValidationError(CogneeValidationError):
    """
    Raised when SessionQAEntry model validation fails (e.g., during update_qa_entry).

    This error indicates that the merged QA entry data does not conform to the
    SessionQAEntry schema (missing required fields, invalid feedback_score, etc.).
    """

    def __init__(
        self,
        message: str = "Session QA entry validation failed. Wrong SessionQAEntry is used during session CRUD operations.",
        name: str = "SessionQAEntryValidationError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class SessionParameterValidationError(CogneeValidationError):
    """
    Raised when SessionManager receives invalid parameters (user_id, session_id, qa_id).

    This error indicates that one or more required session parameters are empty
    or invalid (e.g., empty string, whitespace-only).
    """

    def __init__(
        self,
        message: str = "Invalid session parameter. user_id, session_id, and qa_id must be non-empty strings.",
        name: str = "SessionParameterValidationError",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        super().__init__(message, name, status_code)


class SharedLadybugLockRequiresRedisError(CogneeConfigurationError):
    """
    Raised when shared Ladybug locking is requested without configuring the Redis backend.
    """

    def __init__(
        self,
        message: str = (
            "Shared Ladybug lock requires Redis cache backend. Configure Redis to enable shared Ladybug locking."
        ),
        name: str = "SharedLadybugLockRequiresRedisError",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        super().__init__(message, name, status_code)


SharedKuzuLockRequiresRedisError = SharedLadybugLockRequiresRedisError


class TursoDatabaseInUseError(CogneeConfigurationError):
    """
    Raised when a Turso database file is already open in another process.

    The Turso engine (pyturso 0.8.x) locks a database file to the one process that
    opened it, until that process exits, so a second cognee process on the same
    files cannot open them. Stock SQLite allows this; the Turso backend does not.
    """

    def __init__(
        self,
        database_path: str = "",
        name: str = "TursoDatabaseInUseError",
        status_code: int = status.HTTP_409_CONFLICT,
    ):
        where = f" '{database_path}'" if database_path else ""
        message = (
            f"The Turso database file{where} is already open in another process. "
            "The Turso backend allows one process per database file, and the lock is held "
            "until that process exits. Stop the other cognee process using these files (an "
            "API server, CLI command, or script), or give each process its own "
            "SYSTEM_ROOT_DIRECTORY. See docs/turso-local.md."
        )
        super().__init__(message, name, status_code)


class DatabaseOnObjectStoreError(CogneeConfigurationError):
    """Raised when a database provider cannot use its configured object-store location."""

    def __init__(
        self,
        provider: str,
        location: str,
        name: str = "DatabaseOnObjectStoreError",
        status_code: int = status.HTTP_400_BAD_REQUEST,
    ):
        message = (
            f"The {provider} database can't be kept on an object store ({location}). "
            "Use Postgres, pgvector, Neo4j or LanceDB, or set SYSTEM_ROOT_DIRECTORY "
            "to a local directory."
        )
        super().__init__(message, name, status_code)


class DatabaseCredentialsError(CogneeConfigurationError):
    """
    Raised when database credentials are incomplete or invalid.

    This error indicates that required authentication parameters (e.g., username
    or password) are missing or malformed for a database connection.
    """

    def __init__(
        self,
        message: str = "Database credentials are incomplete or invalid. Please check your configuration.",
        name: str = "DatabaseCredentialsError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class Neo4jMultiDatabaseSupportError(CogneeConfigurationError):
    """
    Raised when per-dataset Neo4j databases cannot be provisioned because the
    connected server does not support multi-database management.

    ``CREATE DATABASE`` is available on Neo4j Enterprise and AuraDB only;
    Community edition serves exactly one database per server.
    """

    def __init__(
        self,
        message: str = (
            "The configured Neo4j server cannot provision per-dataset databases: "
            "multi-database management (CREATE DATABASE) is available on Neo4j "
            "Enterprise and AuraDB only."
        ),
        name: str = "Neo4jMultiDatabaseSupportError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        super().__init__(message, name, status_code)


class PostgresGraphPreviousLayoutError(CogneeConfigurationError):
    """A Postgres graph is still stored in the tables of the previous layout."""

    def __init__(
        self,
        name: str = "PostgresGraphPreviousLayoutError",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ):
        super().__init__(
            message=(
                "This Postgres database still holds a graph in the previous layout "
                "(graph_node, graph_edge and their source-ref tables), which this release "
                "of cognee neither reads nor writes. It has to be converted before use."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                "Run cognee's migrations (cognee.run_migrations() or cognee-cli upgrade), "
                "which convert the dataset to the current layout."
            ),
        )


class PostgresGraphLayoutError(CogneeConfigurationError):
    """A Postgres graph still keeps its source refs in the array columns of an earlier release."""

    def __init__(
        self,
        name: str = "PostgresGraphLayoutError",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ):
        super().__init__(
            message=(
                "This Postgres graph is stored in an earlier layout: its source refs are in "
                "the source_ref_keys columns of graph_node and graph_edge, which this "
                "release of cognee neither reads nor writes."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                "Run cognee's migrations (cognee.run_migrations() or cognee-cli upgrade). "
                "If an older migration raised this, upgrade to cognee 1.6.8 first, then to "
                "the current release."
            ),
        )


class DatasetDatabaseLimitError(CogneeValidationError):
    """The database provider refused another per-dataset database."""

    def __init__(self):
        super().__init__(
            message="The workspace has reached its database limit and cannot create another database.",
            name="DatasetDatabaseLimitError",
            status_code=status.HTTP_409_CONFLICT,
            remediation="Use an existing dataset, remove datasets you no longer need, or contact support to increase workspace capacity.",
        )


class DatasetStorageMissingError(CogneeValidationError):
    """Registered dataset storage is absent; the registry does not prove it was empty."""

    def __init__(self):
        super().__init__(
            message="The dataset's registered storage is missing. Its graph and vectors must be restored or rebuilt before processing can continue.",
            name="DatasetStorageMissingError",
            status_code=status.HTTP_409_CONFLICT,
            remediation="Contact support to restore the missing storage. To rebuild from source instead, keep your original documents, delete this dataset, add the documents again, and run cognify. Adding under the same name without deleting cannot repair the missing storage.",
        )
