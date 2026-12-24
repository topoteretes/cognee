from collections.abc import Iterable
from dataclasses import dataclass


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
    ):
        super().__init__(rows)
        self.loaded_tables = frozenset(loaded_tables)
        self.emptied_tables = frozenset(emptied_tables)
