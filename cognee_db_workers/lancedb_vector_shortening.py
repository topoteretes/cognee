"""Shorten the vectors in a LanceDB table while retaining their stored precision.

Shared by the in-process adapter and the subprocess worker. Must not import cognee.

Each batch is read from the source version and staged with only its vector column
changed. The staged row count is checked before committing the overwrite. The
commit gets one attempt against the source version so a concurrent commit leaves
the newer version live. A table already at the requested width is left alone.
"""

from __future__ import annotations

import math

import pyarrow as pa

VECTOR_COLUMN = "vector"
#: Rows per read batch; bounds the memory one rewrite holds, not what is rewritten.
DEFAULT_BATCH_SIZE = 8192


class VectorShorteningError(RuntimeError):
    """Vector shortening failed before publishing its replacement."""


def _vector_type(schema: pa.Schema) -> pa.DataType | None:
    index = schema.get_field_index(VECTOR_COLUMN)
    return schema.field(index).type if index >= 0 else None


def _target_schema(schema: pa.Schema, value_type: pa.DataType, dimensions: int) -> pa.Schema:
    field = schema.field(VECTOR_COLUMN)
    return schema.set(
        schema.get_field_index(VECTOR_COLUMN),
        field.with_type(pa.list_(pa.field("item", value_type), dimensions)),
    )


def needs_shortening(schema: pa.Schema, dimensions: int) -> bool:
    """Whether a fixed-size float vector column differs from the requested width."""
    vector_type = _vector_type(schema)
    return (
        vector_type is not None
        and pa.types.is_fixed_size_list(vector_type)
        and pa.types.is_floating(vector_type.value_type)
        and vector_type.list_size != dimensions
    )


def _normalized_prefix(vector: list[float] | None, width: int) -> list[float] | None:
    if vector is None:
        return None
    prefix = vector[:width]
    norm = math.hypot(*prefix)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError(f"The first {width} vector dimensions cannot be made unit length.")
    return [value / norm for value in prefix]


def shorten_vectors(
    dataset,
    dimensions: int,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Shorten vectors and normalize their prefixes at the stored precision.

    A staging mismatch or conflicting commit raises ``VectorShorteningError``
    and leaves the live table intact.
    """
    import lance

    schema = dataset.schema
    if not needs_shortening(schema, dimensions):
        return

    vector_type = _vector_type(schema)
    if not 0 < dimensions < vector_type.list_size:
        raise ValueError(f"Cannot shorten vectors from {vector_type.list_size} to {dimensions}.")
    old_rows = dataset.count_rows()
    target = _target_schema(schema, vector_type.value_type, dimensions)
    vector_index = schema.get_field_index(VECTOR_COLUMN)
    target_vector = target.field(VECTOR_COLUMN)

    def batches():
        for batch in dataset.to_batches(batch_size=batch_size):
            vectors = batch.column(vector_index)
            prefixes = [_normalized_prefix(vector, dimensions) for vector in vectors.to_pylist()]
            converted = pa.array(prefixes, type=target_vector.type)
            yield batch.set_column(vector_index, target_vector, converted)

    reader = pa.RecordBatchReader.from_batches(target, batches())
    transaction = lance.fragment.write_fragments(
        reader, dataset, schema=target, mode="overwrite", return_transaction=True
    )
    staged_rows = sum(fragment.physical_rows for fragment in transaction.operation.fragments)
    if staged_rows != old_rows:
        raise VectorShorteningError(f"Staged {staged_rows} rows, expected {old_rows}.")
    try:
        lance.LanceDataset.commit(dataset, transaction, max_retries=0)
    except lance.commit.CommitConflictError as error:
        raise VectorShorteningError(
            "Another writer committed while the table was being rewritten; run again."
        ) from error
