from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any


@dataclass
class DltRowData:
    """Carries per-row information from ingest_dlt_source back to ingest_data."""

    table_name: str
    primary_key_columns: list[str]  # Several for a composite key.
    primary_key_value: str  # The key columns' values, joined with ":".
    row_data: dict
    content_hash: str
    schema_info: object  # list[dict] for SQLite, dict for Postgres
    schema_hash: str  # Hash of schema structure for evolution detection
    foreign_keys: list
    dlt_db_name: str
    dataset_name: str
    # Set for a row of a table source read through its row state (``dlt_row_state``): the
    # row's key and the hash of its staged cells, both as the staging database computes them.
    row_key: str | None = None
    detection_hash: str | None = None
    # The key of the row each of its foreign keys points at, as the staging database
    # computes it, by the position of the key among its table's foreign keys
    # (``dlt_row_state.foreign_key_groups``). None for a key with an empty cell.
    fk_target_keys: dict[int, str | None] | None = None


class DltRows(list[DltRowData]):
    """Rows plus the tables successfully loaded and read back, including empty ones.

    An empty incremental run with no load jobs is not an empty source. Keeping
    this evidence separate lets document cleanup distinguish it from a table
    emptied by a successful hard-delete merge.

    ``emptied_tables`` are the loaded tables whose staged rows cognee deleted after an
    earlier ``replace`` load read them (``ingest_dlt_source._empty_staged_tables``), on a
    load that is not a ``replace`` itself. Their staged rows are what arrived since, not
    the table: the rows cognee stored for it are the rest of it.
    """

    def __init__(
        self,
        rows: Iterable[DltRowData],
        *,
        loaded_tables: Iterable[str],
        emptied_tables: Iterable[str] = (),
        source_tables: Iterable[str] | None = None,
        changes: Any = None,
        after_commit: Callable[[], Awaitable[None]] | None = None,
    ):
        super().__init__(rows)
        self.loaded_tables = frozenset(loaded_tables)
        self.emptied_tables = frozenset(emptied_tables)
        # The tables the source has now, when the load read a whole database: a stored
        # table that is not among them was dropped or renamed. None when the load may
        # have read part of a source.
        self.source_tables = None if source_tables is None else frozenset(source_tables)
        # For a table source read through its row state (``dlt_row_state.SourceChanges``):
        # what the rows are, the whole source or its changes, and what was found with them.
        self.changes = changes
        # What is left to do in staging once the add stored what these rows became: the
        # rows read from a table read by a cursor are deleted then, not before, since dlt
        # does not send them again.
        self.after_commit = after_commit
