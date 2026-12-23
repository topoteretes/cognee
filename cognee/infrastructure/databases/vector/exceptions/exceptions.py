from fastapi import status

from cognee.exceptions import CogneeConfigurationError, CogneeValidationError


class SharedDatabasePruneError(RuntimeError):
    """Raised when vector-only pruning cannot be isolated from relational data."""


class EmbeddingDimensionMismatchError(CogneeValidationError):
    """The configured embedding model is not the one that built a dataset.

    Raised for a different vector width, and for a different model of the same
    width: equal widths do not put two models' vectors in one space.
    """

    def __init__(
        self,
        dataset_id,
        stored_model: str | None,
        stored_dimensions: int,
        configured_model: str | None,
        configured_dimensions: int,
        name: str = "EmbeddingDimensionMismatchError",
        status_code: int = status.HTTP_409_CONFLICT,
    ):
        self.dataset_id = dataset_id
        self.stored_model = stored_model
        self.stored_dimensions = stored_dimensions
        self.configured_model = configured_model
        self.configured_dimensions = configured_dimensions

        built_with = (
            f"'{stored_model}' ({stored_dimensions} dimensions)"
            if stored_model
            else f"an earlier embedding model ({stored_dimensions} dimensions)"
        )
        configured = (
            f"is '{configured_model}'"
            if stored_dimensions == configured_dimensions
            else f"'{configured_model}' produces {configured_dimensions}"
        )
        keep_using = (
            f"Set EMBEDDING_MODEL back to '{stored_model}'"
            if stored_model
            else f"Set EMBEDDING_MODEL back to the {stored_dimensions}-dimensional model that built it"
        )
        super().__init__(
            message=(
                f"Dataset {dataset_id} was embedded with {built_with}, but the configured "
                f"embedding model {configured}. "
                "A dataset's vectors must all come from one model."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                "If cognee was just upgraded, run `cognee-cli upgrade` first: a pending "
                "migration may re-embed this dataset with the current model. Otherwise: "
                f"{keep_using} to keep using this dataset, or delete the dataset "
                "(forget(dataset=...) / cognee-cli forget) and ingest it again with the "
                "current model."
            ),
        )


class DatasetReembedIncompleteError(CogneeValidationError):
    """A re-embed of the dataset started and did not finish, so its vectors are in two states."""

    def __init__(
        self,
        dataset_id,
        target_model: str | None,
        name: str = "DatasetReembedIncompleteError",
        status_code: int = status.HTTP_409_CONFLICT,
    ):
        self.dataset_id = dataset_id
        self.target_model = target_model
        super().__init__(
            message=(
                f"Dataset {dataset_id} is being re-embedded with '{target_model}', or a "
                "re-embed of it stopped before it finished. It cannot be used until the "
                "re-embed completes."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                "If a cognee upgrade or a reembed_dataset call is re-embedding it now, wait "
                "for that to finish. If none is running, continue where it stopped: run "
                "`cognee-cli upgrade` if it began during an upgrade, else run reembed_dataset "
                f"for it again with '{target_model}'."
            ),
        )


class CollectionNotReembeddableError(CogneeValidationError):
    """A collection holds a row that was not embedded from its own ``text``."""

    def __init__(
        self,
        collection_name: str,
        data_point_id,
        name: str = "CollectionNotReembeddableError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
    ):
        self.collection_name = collection_name
        self.data_point_id = data_point_id
        super().__init__(
            message=(
                f"Row {data_point_id} of collection '{collection_name}' has no text in its "
                "payload, so its vector cannot be computed again from the store. No "
                "collection was changed."
            ),
            name=name,
            status_code=status_code,
        )


class StoredVectorWidthMismatchError(CogneeValidationError):
    """A table's vectors are not the configured embedding width, so its schema cannot be migrated.

    A payload schema migration keeps every vector; a width change is a re-embedding.
    """

    def __init__(
        self,
        collection_name: str,
        stored_dimensions: int | None,
        configured_dimensions: int,
        name: str = "StoredVectorWidthMismatchError",
        status_code: int = status.HTTP_409_CONFLICT,
    ):
        self.collection_name = collection_name
        self.stored_dimensions = stored_dimensions
        self.configured_dimensions = configured_dimensions
        if stored_dimensions is None:
            # A variable-length list column, which no cognee release writes.
            stored = "a variable-length vector column with no fixed width"
            remediation = (
                "Delete the dataset (forget(dataset=...) / cognee-cli forget) and ingest it "
                "again with the current model."
            )
        else:
            stored = f"{stored_dimensions}-dimensional vectors"
            remediation = (
                "Set EMBEDDING_MODEL back to the model that built this store to keep using it, "
                "or delete the dataset (forget(dataset=...) / cognee-cli forget) and ingest it "
                "again with the current model."
            )
        super().__init__(
            message=(
                f"LanceDB collection '{collection_name}' holds {stored}, but the configured "
                f"embedding model produces {configured_dimensions} dimensions. A schema "
                "migration keeps the stored vectors, so it cannot bring this table to the "
                "current model."
            ),
            name=name,
            status_code=status_code,
            remediation=remediation,
        )


class PgvectorVersionError(CogneeConfigurationError):
    """The database's pgvector extension is older than the adapter requires."""

    def __init__(
        self,
        installed: str,
        required: str,
        name: str = "PgvectorVersionError",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ):
        self.installed = installed
        self.required = required
        super().__init__(
            message=(
                f"The database's pgvector extension is version {installed}; cognee needs "
                f"{required} or newer (it stores vectors as halfvec and searches them with "
                "iterative index scans)."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                f"Install pgvector {required} or newer on the Postgres server, then run "
                "ALTER EXTENSION vector UPDATE; in this database."
            ),
        )


class CollectionNotFoundError(CogneeValidationError):
    """
    Represents an error that occurs when a requested collection cannot be found.

    This class extends the CogneeValidationError to handle specific cases where a requested
    collection is unavailable. It can be initialized with a custom message and allows for
    logging options including log level and whether to log the error.
    """

    def __init__(
        self,
        message,
        name: str = "CollectionNotFoundError",
        status_code: int = status.HTTP_422_UNPROCESSABLE_CONTENT,
        log=True,
        log_level="DEBUG",
    ):
        super().__init__(message, name, status_code, log, log_level)


class CollectionVectorLengthSettingError(CogneeConfigurationError):
    """``VECTOR_COLLECTION_DIMENSIONS`` cannot be applied as it is set."""

    def __init__(
        self,
        message: str,
        name: str = "CollectionVectorLengthSettingError",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ):
        super().__init__(
            message=message,
            name=name,
            status_code=status_code,
            remediation=(
                "Correct VECTOR_COLLECTION_DIMENSIONS: a JSON object from collection names "
                '(<Class>_<field>, such as "Entity_name") to a vector length between 1 and '
                "the embedding model's length, on the LanceDB or pgvector vector store."
            ),
        )


class CollectionVectorLengthMismatchError(CogneeValidationError):
    """A collection holds vectors of another length than the one it is set to have now.

    A collection keeps the length it was created with; only a re-embed changes it.
    """

    def __init__(
        self,
        collection_name: str,
        stored_dimensions: int,
        configured_dimensions: int,
        name: str = "CollectionVectorLengthMismatchError",
        status_code: int = status.HTTP_409_CONFLICT,
    ):
        self.collection_name = collection_name
        self.stored_dimensions = stored_dimensions
        self.configured_dimensions = configured_dimensions
        super().__init__(
            message=(
                f"Collection '{collection_name}' holds vectors of {stored_dimensions} numbers, "
                f"but it is set to take {configured_dimensions} (its VECTOR_COLLECTION_DIMENSIONS "
                "entry, or the embedding model's length when it has none). A collection keeps "
                "the length it was created with."
            ),
            name=name,
            status_code=status_code,
            remediation=(
                f"Set '{collection_name}' back to {stored_dimensions} in "
                "VECTOR_COLLECTION_DIMENSIONS (or remove the entry, if that is the model's "
                "length), or run reembed_dataset (cognee.modules.data.methods) for the dataset "
                "to rebuild its collections at the lengths now set."
            ),
        )
