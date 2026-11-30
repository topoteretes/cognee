"""Rewrite the precision or width of a LanceDB table's ``vector`` column, shared by the
in-process adapter and the subprocess worker. Pure pyarrow plus the pylance dataset it is
handed. Must not import cognee.

cognee stores vectors at half precision (``float16``); tables written by earlier releases
hold them at single precision (``float32``), twice the size. Lance's in-place column cast
keeps the old values in the same data files until a fragment is rewritten, which a table
of one fragment never is, so the table is written again.

Each batch is read from the source version and staged with only its vector column
changed. The staged row count is checked before committing the overwrite. The
commit gets one attempt against the source version so a concurrent commit leaves
the newer version live. A table already at the requested format is left alone.
"""

from __future__ import annotations

import math

import pyarrow as pa

VECTOR_COLUMN = "vector"
#: Rows per read batch; bounds the memory one rewrite holds, not what is rewritten.
DEFAULT_BATCH_SIZE = 8192
_FLOAT_TYPES = {"float16": pa.float16(), "float32": pa.float32()}


class VectorPrecisionRewriteError(RuntimeError):
    """A vector rewrite failed before publishing its replacement."""


def _vector_type(schema: pa.Schema) -> pa.DataType | None:
    index = schema.get_field_index(VECTOR_COLUMN)
    return schema.field(index).type if index >= 0 else None


def _target_schema(schema: pa.Schema, value_type: pa.DataType, dimensions: int) -> pa.Schema:
    field = schema.field(VECTOR_COLUMN)
    return schema.set(
        schema.get_field_index(VECTOR_COLUMN),
        field.with_type(pa.list_(pa.field("item", value_type), dimensions)),
    )


def needs_rewrite(
    schema: pa.Schema, value_type: pa.DataType | None, dimensions: int | None = None
) -> bool:
    """Whether a fixed-size float vector column differs from the requested format."""
    vector_type = _vector_type(schema)
    return (
        vector_type is not None
        and pa.types.is_fixed_size_list(vector_type)
        and pa.types.is_floating(vector_type.value_type)
        and (
            (value_type is not None and vector_type.value_type != value_type)
            or (dimensions is not None and vector_type.list_size != dimensions)
        )
    )


def _normalized_prefix(vector: list[float] | None, width: int) -> list[float] | None:
    if vector is None:
        return None
    prefix = vector[:width]
    norm = math.hypot(*prefix)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError(f"The first {width} vector dimensions cannot be made unit length.")
    return [value / norm for value in prefix]


def rewrite_vector_precision(
    dataset,
    value_type: str | None,
    dimensions: int | None = None,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict:
    """Convert vector precision or shorten vectors and normalize their prefixes.

    Returns ``{"rows": <rows>, "rewritten": <bool>}``. A staging mismatch or conflicting
    commit raises ``VectorPrecisionRewriteError`` and leaves the live table intact.
    """
    import lance

    requested_type = _FLOAT_TYPES[value_type] if value_type is not None else None
    schema = dataset.schema
    if not needs_rewrite(schema, requested_type, dimensions):
        return {"rows": dataset.count_rows(), "rewritten": False}

    vector_type = _vector_type(schema)
    width = vector_type.list_size if dimensions is None else dimensions
    if not 0 < width <= vector_type.list_size:
        raise ValueError(f"Cannot shorten vectors from {vector_type.list_size} to {width}.")
    old_rows = dataset.count_rows()
    target = _target_schema(schema, requested_type or vector_type.value_type, width)
    vector_index = schema.get_field_index(VECTOR_COLUMN)
    target_vector = target.field(VECTOR_COLUMN)

    def batches():
        for batch in dataset.to_batches(batch_size=batch_size):
            vectors = batch.column(vector_index)
            if width == vector_type.list_size:
                converted = vectors.cast(target_vector.type)
            else:
                prefixes = [_normalized_prefix(vector, width) for vector in vectors.to_pylist()]
                converted = pa.array(prefixes, type=target_vector.type)
            yield batch.set_column(vector_index, target_vector, converted)

    reader = pa.RecordBatchReader.from_batches(target, batches())
    transaction = lance.fragment.write_fragments(
        reader, dataset, schema=target, mode="overwrite", return_transaction=True
    )
    staged_rows = sum(fragment.physical_rows for fragment in transaction.operation.fragments)
    if staged_rows != old_rows:
        raise VectorPrecisionRewriteError(f"Staged {staged_rows} rows, expected {old_rows}.")
    try:
        lance.LanceDataset.commit(dataset, transaction, max_retries=0)
    except lance.commit.CommitConflictError as error:
        raise VectorPrecisionRewriteError(
            "Another writer committed while the table was being rewritten; run again."
        ) from error

    return {"rows": old_rows, "rewritten": True}
