"""Shorter vectors for chosen collections (``VECTOR_COLLECTION_DIMENSIONS``).

Every text is embedded once, at the embedding model's length. A collection named in
the setting keeps the first N numbers of each vector, made unit length again
(``shorten_vector``), and a query is cut the same way for each collection it searches
or scores. That is only right for an embedding model trained so that the first
numbers of a vector carry its meaning on their own (Matryoshka representation
learning); for any other model a cut vector ranks poorly.

A collection keeps the length it was created with. A length that disagrees with a
stored collection is refused on every write and search
(``CollectionVectorLengthMismatchError``), and ``reembed_dataset`` rebuilds a dataset's
collections at the lengths set now. LanceDB and pgvector apply the setting; a vector engine of any other kind refuses to start while it is set.
"""

import re
from collections.abc import Iterable, Sequence

import numpy as np

from .config import get_vectordb_config
from .exceptions import CollectionVectorLengthMismatchError, CollectionVectorLengthSettingError

# A collection is named ``<Class>_<field>`` after a DataPoint class and one of its
# index fields.
_COLLECTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+")
# The vector stores that apply the setting.
_SUPPORTED_PROVIDERS = ("lancedb", "pgvector")


def check_collection_dimensions_setting(lengths: dict[str, int]) -> None:
    """Refuse an entry whose name cannot be a collection's or whose length is below 1."""
    for collection_name, length in lengths.items():
        if not _COLLECTION_NAME.fullmatch(collection_name):
            raise CollectionVectorLengthSettingError(
                f"VECTOR_COLLECTION_DIMENSIONS names {collection_name!r}, which is not a "
                "collection name (<Class>_<field>)."
            )
        if length < 1:
            raise CollectionVectorLengthSettingError(
                f"VECTOR_COLLECTION_DIMENSIONS sets {collection_name!r} to {length}; a vector "
                "length is at least 1."
            )


def require_collection_lengths_apply(vector_db_provider: str, in_tree: bool, model_length) -> None:
    """Refuse to build a vector engine that cannot apply the setting as it is set.

    Called when a vector engine is built. ``in_tree`` is False for an adapter
    registered from outside cognee; ``model_length`` gives the embedding model's
    length and is only called when the setting names a collection.
    """
    lengths = get_vectordb_config().vector_collection_dimensions
    if not lengths:
        return
    if not in_tree or vector_db_provider.lower() not in _SUPPORTED_PROVIDERS:
        raise CollectionVectorLengthSettingError(
            f"VECTOR_COLLECTION_DIMENSIONS is set, but the {vector_db_provider!r} vector store "
            "does not support shorter vectors per collection; only LanceDB and pgvector do."
        )
    longest = model_length()
    for collection_name, length in lengths.items():
        if length > longest:
            raise CollectionVectorLengthSettingError(
                f"VECTOR_COLLECTION_DIMENSIONS sets {collection_name!r} to {length}, longer "
                f"than the embedding model's {longest}."
            )
    # Imported here: both modules import the vector package.
    from cognee.modules.search.dataset_routing.store import DATASET_ROUTE_COLLECTION
    from cognee.tasks.memify.global_context_index.constants import (
        GLOBAL_CONTEXT_SUMMARY_COLLECTION,
    )

    if lengths.get(DATASET_ROUTE_COLLECTION) != lengths.get(GLOBAL_CONTEXT_SUMMARY_COLLECTION):
        raise CollectionVectorLengthSettingError(
            f"VECTOR_COLLECTION_DIMENSIONS must give {DATASET_ROUTE_COLLECTION!r} and "
            f"{GLOBAL_CONTEXT_SUMMARY_COLLECTION!r} the same length, or name neither: the "
            "dataset routing rows are copies of the global context summary vectors."
        )


def collection_vector_length(collection_name: str, model_length: int) -> int:
    """The length of a collection's vectors: its setting, else the model's."""
    return get_vectordb_config().vector_collection_dimensions.get(collection_name, model_length)


def shorten_vector(vector: Sequence[float], length: int) -> Sequence[float]:
    """The first ``length`` numbers of ``vector``, made unit length again.

    A vector that already has that length is returned unchanged.
    """
    if len(vector) == length:
        return vector
    if len(vector) < length:
        raise ValueError(f"A vector of {len(vector)} numbers cannot be cut to {length}.")
    head = np.asarray(vector[:length], dtype=np.float64)
    norm = float(np.linalg.norm(head))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(f"The first {length} numbers of a vector cannot be made unit length.")
    return (head / norm).tolist()


def require_collection_length(collection_name: str, stored_length: int, model_length: int) -> int:
    """The collection's length; raises when the stored collection has another one."""
    expected = collection_vector_length(collection_name, model_length)
    if stored_length != expected:
        raise CollectionVectorLengthMismatchError(collection_name, stored_length, expected)
    return expected


def query_for_collection(
    collection_name: str, query_vector: Sequence[float], stored_length: int
) -> Sequence[float]:
    """A query vector of the model's length, cut for a stored collection of ``stored_length``.

    Raises ``CollectionVectorLengthMismatchError`` when the collection is set to
    another length than it holds.
    """
    require_collection_length(collection_name, stored_length, len(query_vector))
    return shorten_vector(query_vector, stored_length)


def model_length_widths(widths: Iterable[tuple[str, int]]) -> list[int]:
    """The widths of the collections that keep the model's length, from (name, width).

    A collection the setting names holds cut vectors, which say nothing of the
    model's length, so a store's model width is read from the others only.
    """
    lengths = get_vectordb_config().vector_collection_dimensions
    return [width for name, width in widths if name not in lengths]
