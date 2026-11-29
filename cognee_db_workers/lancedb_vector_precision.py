"""Rewrite a LanceDB table's ``vector`` column at another float precision, shared by the
in-process adapter and the subprocess worker. Pure pyarrow plus the pylance dataset it is
handed. Must not import cognee.

cognee stores vectors at half precision (``float16``); tables written by earlier releases
hold them at single precision (``float32``), twice the size. Lance's in-place column cast
keeps the old values in the same data files until a fragment is rewritten, which a table
of one fragment never is, so the table is written again instead:

1. Every row is read from the version current at the start, batch by batch, with the
   vector column cast, and written as a new version of the same table (an overwrite).
   Nothing is committed until every batch is written, so a failure leaves the table as
   it was, and the next run starts again from the beginning.
2. The new version is checked against the old one: the same number of rows and the
   same ids. If they differ, the old version is restored and the run fails.
3. A write another writer committed while the rewrite ran would be replaced by it: Lance
   commits an overwrite over any version. So the new version must directly follow the
   one the rewrite read. If another came between, the version before the rewrite's own,
   which holds that write, is restored and the run fails, so it is repeated, rather than
   losing the write.

The old version stays readable until it is cleaned up (the adapter's compaction prunes
superseded versions after its retention window), so the old data is complete until the
new is verified. A table already at the target precision is left alone.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

VECTOR_COLUMN = "vector"
ID_COLUMN = "id"
#: Rows per read batch; bounds the memory one rewrite holds, not what is rewritten.
DEFAULT_BATCH_SIZE = 8192
_FLOAT_TYPES = {"float16": pa.float16(), "float32": pa.float32()}


class VectorPrecisionRewriteError(RuntimeError):
    """The rewritten table did not hold the rows of the old one; the old one was restored."""


def _vector_type(schema: pa.Schema) -> pa.DataType | None:
    index = schema.get_field_index(VECTOR_COLUMN)
    return schema.field(index).type if index >= 0 else None


def _target_schema(schema: pa.Schema, value_type: pa.DataType) -> pa.Schema:
    vector_type = _vector_type(schema)
    field = schema.field(VECTOR_COLUMN)
    return schema.set(
        schema.get_field_index(VECTOR_COLUMN),
        field.with_type(pa.list_(pa.field("item", value_type), vector_type.list_size)),
    )


def needs_rewrite(schema: pa.Schema, value_type: pa.DataType) -> bool:
    """Whether the table's vector column is a fixed-size list of another float type."""
    vector_type = _vector_type(schema)
    return (
        vector_type is not None
        and pa.types.is_fixed_size_list(vector_type)
        and pa.types.is_floating(vector_type.value_type)
        and vector_type.value_type != value_type
    )


def _sorted_ids(dataset) -> pa.Array:
    ids = dataset.to_table(columns=[ID_COLUMN]).column(ID_COLUMN).combine_chunks()
    return pc.take(ids, pc.array_sort_indices(ids))


def rewrite_vector_precision(
    dataset, value_type: str, *, batch_size: int = DEFAULT_BATCH_SIZE
) -> dict:
    """Store the table's vectors as ``value_type``: ``"float16"`` or ``"float32"``.

    Returns ``{"rows": <rows>, "rewritten": <bool>}``. Raises
    ``VectorPrecisionRewriteError`` (after restoring the old version) if the new version
    does not hold the same ids as the old one.
    """
    import lance

    value_type = _FLOAT_TYPES[value_type]
    schema = dataset.schema
    if not needs_rewrite(schema, value_type):
        return {"rows": dataset.count_rows(), "rewritten": False}

    old_version = dataset.version
    old_rows = dataset.count_rows()
    old_ids = _sorted_ids(dataset)
    target = _target_schema(schema, value_type)
    vector_index = schema.get_field_index(VECTOR_COLUMN)
    target_vector = target.field(VECTOR_COLUMN)

    def batches():
        for batch in dataset.to_batches(batch_size=batch_size):
            yield batch.set_column(
                vector_index, target_vector, batch.column(vector_index).cast(target_vector.type)
            )

    reader = pa.RecordBatchReader.from_batches(target, batches())
    new = lance.write_dataset(reader, dataset, schema=target, mode="overwrite")

    if new.version != old_version + 1:
        _restore_before(new)
        raise VectorPrecisionRewriteError(
            f"Another writer committed version(s) {old_version + 1} to {new.version - 1} "
            f"while the table was rewritten from version {old_version}; version "
            f"{new.version - 1} was restored, and the rewrite is to be run again."
        )
    if new.count_rows() != old_rows or not _sorted_ids(new).equals(old_ids):
        _restore_before(new)
        raise VectorPrecisionRewriteError(
            f"The rewritten table holds {new.count_rows()} rows against {old_rows}, or other "
            f"ids; version {old_version} was restored."
        )
    return {"rows": old_rows, "rewritten": True}


def _restore_before(new) -> None:
    """Make the version before the rewritten one ``new`` the latest again.

    Refused when another writer has committed on top of ``new``: the restore would undo
    that write too. The error names the versions to recover from.
    """
    if new.latest_version != new.version:
        raise VectorPrecisionRewriteError(
            f"Another writer committed on top of the rewritten version {new.version}, so it "
            f"was not undone: version {new.version - 1} holds the table as it was before "
            f"the rewrite, versions {new.version + 1} to {new.latest_version} the writes "
            "made after it."
        )
    new.checkout_version(new.version - 1).restore()
