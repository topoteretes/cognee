"""What cognee has applied of a DLT table source, kept next to its staged rows.

A table source (a database, a CSV file) is staged whole on each sync. Reading every staged
row to find the few that changed costs a full read, hash and manifest per sync, whatever
changed. This module keeps, in the dataset's staging database, one short record per applied
row (its key, a hash of its staged cells and the id of its graph node), and compares the
staged rows with it in the database, so only the rows that differ are read.

Two hashes with two jobs. The *detection hash* is computed in SQL over a staged row's cells
and only says whether the row may differ from the one applied. A row's node id still comes
from its content hash, computed in Python as before (``ingest_dlt_source._row_content_hash``),
for the rows the comparison reports. The two need not agree: a detection hash that differs
for a row whose content hash did not only costs one read.

The graph remains the record of what is applied, and these records follow it in two steps.
A sync writes what its manifest will leave applied as *pending* records, named by the
manifest's content hash. The next sync makes them the applied records once it finds that
cognify completed that very manifest (``RowState.promote``): an add knows nothing of what a
later cognify does, and records written before the graph was would hide a change after a
failed run. The applied records are trusted only while the manifest stored for the source
is the one they describe, or one built on it that still waits (``RowState.continues``).
Anything else resets them, and that sync reads the source whole.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import bindparam, text

from cognee.modules.data.methods.get_existing_data_ids import id_batches
from cognee.shared.logging_utils import get_logger

from .dlt_row_data import DltRowData
from .dlt_utils import tables_gone_from_source
from .exceptions.exceptions import DLTIngestionError, InvalidDLTArgumentError
from .ingest_dlt_source import (
    _DETECTION_HASH_COLUMN,
    _DLT_LOAD_ID_COLUMN,
    _FK_TARGET_KEY_PREFIX,
    _ROW_KEY_COLUMN,
    StagedSource,
    _compute_schema_hash,
    _delete_staged_loads,
    _document_loads_schema,
    _emptied_staged_tables,
    _empty_staged_tables,
    _is_dlt_column,
    _own_columns,
    _qualified_table,
    _quote_identifier,
    _read_rows_from_tables,
    _read_single_table,
    _resolve_primary_key,
    _staged_load_ids,
    _staging,
    _staging_connection,
)

logger = get_logger("dlt_row_state")

_ROWS_TABLE = "_cognee_row_state"
_PENDING_TABLE = "_cognee_row_pending"
_SOURCES_TABLE = "_cognee_row_sources"
# The columns the comparison adds to the rows it returns.
ROW_KEY_COLUMN = _ROW_KEY_COLUMN
DETECTION_HASH_COLUMN = _DETECTION_HASH_COLUMN
# SQLite has no hash function of its own: this one is registered on the connection.
_SQLITE_HASH_FUNCTION = "cognee_row_hash"
# SQLite takes a limited number of arguments per function call.
_SQLITE_JSON_ARRAY_ARGUMENTS = 50


def emission_fingerprint(**settings: Any) -> str:
    """Hash of the settings that decide what is emitted for a row. Records made under other
    settings say nothing about what the graph holds for the row now."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def table_columns(table_info: dict) -> list[str]:
    """The names of a staged table's own columns: dlt's bookkeeping columns left out."""
    columns = table_info.get("columns", [])
    names = [column["name"] for column in columns] if isinstance(columns, list) else list(columns)
    return [name for name in names if not _is_dlt_column(name)]


def column_types(table_info: dict) -> dict[str, str]:
    """Each column's type as the schema reports it, by column name."""
    columns = table_info.get("columns", [])
    if isinstance(columns, list):
        return {column["name"]: str(column.get("type")) for column in columns}
    return {
        name: str(info.get("type") if isinstance(info, dict) else info)
        for name, info in columns.items()
    }


async def _keep_latest_cursor_rows(staged: StagedSource, table_name: str, keys: list[str]) -> None:
    """Delete the staged rows of a table read by a cursor that a later load staged again.

    The rows a sync read stay staged until its add has stored what was read from them
    (``SourceRead.empty_read_cursor_rows``). When that add fails and a row changes again
    before the next sync, the table holds both versions. A cursor only moves forward, so
    the one the latest load staged has the latest cursor value: it is the row.
    """
    table = _qualified_table(staged.relational_config, table_name)
    load = f"CAST({_quote_identifier(_DLT_LOAD_ID_COLUMN)} AS DOUBLE PRECISION)"
    async with _staging_connection(staged) as conn:
        loads = await conn.execute(text(f"SELECT COUNT(DISTINCT {load}) FROM {table}"))
        if loads.scalar_one() < 2:
            return
        # Compared as a set: a row's key is an expression no index covers.
        await conn.execute(
            text(
                f"DELETE FROM {table} WHERE ({row_key_sql(keys)}, {load}) NOT IN "
                f"(SELECT {row_key_sql(keys)}, MAX({load}) FROM {table} "
                f"GROUP BY {row_key_sql(keys)})"
            )
        )


def key_columns(table_name: str, table_info: dict, primary_key: str | None) -> list[str]:
    """The columns a staged table's rows are keyed on, resolved as reading them does."""
    return _resolve_primary_key(primary_key, table_info, table_columns(table_info), table_name)


def foreign_key_groups(foreign_keys: list, keys: dict[str, list[str]]) -> list:
    """A table's foreign keys as ``(target table, [(column, target column), ...], target
    key columns or None)``, in a fixed order: a row's ``fk_target_keys`` go by position."""
    from .resolve_dlt_sources import _fk_keys

    return list(_fk_keys(foreign_keys, keys))


def _is_sqlite(staged: StagedSource) -> bool:
    return staged.relational_config.db_provider == "sqlite"


def row_key_sql(columns: list[str], alias: str = "") -> str:
    """SQL for a row's key: its key columns' values as text, joined with ":"."""
    prefix = f"{alias}." if alias else ""
    return " || ':' || ".join(
        f"coalesce(CAST({prefix}{_quote_identifier(column)} AS TEXT), '')" for column in columns
    )


def detection_hash_sql(staged: StagedSource, table_info: dict, alias: str) -> str:
    """SQL for a row's detection hash: a hash over every one of its own cells.

    JSON keeps a NULL apart from an empty value and a value apart from its neighbour. On
    PostgreSQL the row is taken whole as ``jsonb`` (keys in a fixed order) less dlt's
    columns, which change with every load. On SQLite the cells go in column-name order,
    each as the SQL literal ``quote`` writes for it, which exists for every type.
    """
    columns = table_info.get("columns", [])
    names = [column["name"] for column in columns] if isinstance(columns, list) else list(columns)
    if _is_sqlite(staged):
        own = sorted(name for name in names if not _is_dlt_column(name))
        groups = [
            "json_array("
            + ", ".join(f"quote({alias}.{_quote_identifier(column)})" for column in group)
            + ")"
            for group in (
                own[start : start + _SQLITE_JSON_ARRAY_ARGUMENTS]
                for start in range(0, len(own), _SQLITE_JSON_ARRAY_ARGUMENTS)
            )
        ]
        return f"{_SQLITE_HASH_FUNCTION}(json_array({', '.join(groups)}))"
    dropped = "".join(
        " - '" + name.replace("'", "''") + "'" for name in sorted(names) if _is_dlt_column(name)
    )
    return f"md5(CAST(to_jsonb({alias}){dropped} AS TEXT))"


async def prepare_connection(staged: StagedSource, conn) -> None:
    """Make a staging connection compute detection hashes the same way every time."""
    if _is_sqlite(staged):
        raw = await conn.get_raw_connection()
        await raw.driver_connection.create_function(
            _SQLITE_HASH_FUNCTION,
            1,
            lambda value: hashlib.md5(str(value).encode()).hexdigest(),
            deterministic=True,
        )
    else:
        # A timestamp's text follows the session's time zone. LOCAL, so a pooled
        # connection takes it for this transaction only.
        await conn.execute(text("SET LOCAL TimeZone = 'UTC'"))


def _state_table(staged: StagedSource, name: str) -> str:
    schema_name = _document_loads_schema(staged)
    table = _quote_identifier(name)
    return table if schema_name is None else f"{_quote_identifier(schema_name)}.{table}"


@dataclass(frozen=True)
class StoredManifest:
    """The manifest cognee stores for a table source, as a sync needs to know it.

    Built by the caller of ``ingest_dlt_source``, which knows the user the source's
    ``Data`` id is made for. ``content_hash`` is the id a manifest goes by here: the hash
    ingestion records on the ``Data`` row, None when nothing is stored (or the graph asked
    for the source to be built whole, ``REBUILD_KEY``). ``settings`` is whatever of the
    caller's decides what is emitted for a row.
    """

    source_name: str
    content_hash: str | None
    completed: bool
    settings: dict
    raw_data_location: str | None = None
    system_metadata: dict | None = None
    # Whether a manifest is stored for the source at all: it is, with no ``content_hash``,
    # when the source has to be built whole.
    exists: bool = False


# Set in a stored manifest's ``system_metadata`` by cognify when the graph does not hold
# the source as its manifest of changes assumes: the next sync reads the source whole.
REBUILD_KEY = "dlt_rebuild"
# Set in a stored manifest's ``system_metadata`` by cognify before it deletes rows that
# other, unchanged rows have edges to. The run holds those edges until it has written
# the rows that replace them, so a run that did not complete may have lost them: cognify
# then refuses the manifest, and the next sync reads the source whole.
MOVED_LINKS_KEY = "dlt_moved_links"


@dataclass(frozen=True)
class AppliedRow:
    """One row of a source as cognee applied it."""

    table_name: str
    row_key: str
    node_id: str


@dataclass(frozen=True)
class WaitingRow:
    """One pending record: a node a manifest that waits for cognify emitted for a row
    (``current``: the node it leaves applied for the row), or an applied row it deletes."""

    table_name: str
    row_key: str
    node_id: str
    detection_hash: str | None
    current: bool


@dataclass
class SourceChanges:
    """What a sync read of a table source through its row state.

    The rows the sync returns are the ones to emit: the whole source when ``base`` is
    None, else the rows that are new or changed since the manifest ``base`` was applied.
    """

    staged: StagedSource
    stored: StoredManifest
    emission: str
    base: str | None
    # Every staged table: schema_info, foreign_keys, dlt_db_name, primary_key, row_count.
    tables: dict[str, dict]
    # The node id applied for the unchanged row a changed row's foreign key points at, by
    # (target table, the key's values joined as ``_resolve_fk_references`` joins them).
    target_node_ids: dict[tuple[str, str], str] = field(default_factory=dict)
    # Unchanged rows that changed rows point at through a foreign key to columns their
    # table is not keyed on (a UNIQUE column): the row records cannot find those, so the
    # rows are read. With the node id applied for each, by (table, row key).
    kept_rows: list[DltRowData] = field(default_factory=list)
    node_ids: dict[tuple[str, str], str] = field(default_factory=dict)
    # Applied rows that are no longer staged.
    removed: list[AppliedRow] = field(default_factory=list)
    # The nodes the graph may hold for each row emitted now, by (table, row key): the one
    # applied for it, and every one a manifest that still waits for cognify emitted.
    replaces: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    # Nodes a waiting manifest emitted for rows that are no longer staged.
    dropped_node_ids: set[str] = field(default_factory=set)
    # Whether a manifest of changes waits for cognify, and this one takes over its rows.
    carries_waiting: bool = False
    # Tables applied for the source that it no longer has (dropped, or renamed): their
    # rows are among ``removed``.
    gone_tables: frozenset[str] = frozenset()
    # The rows of the manifest that waits which this sync did not read and which are not
    # known to be gone, as that manifest holds them: they go into the new one. With the
    # pending record of each (``record``).
    carried_rows: list[dict] = field(default_factory=list)
    carried_records: list[dict] = field(default_factory=list)

    async def record(self, manifest_id: str, emitted: list[dict]) -> None:
        """Record what the manifest built from these changes will leave applied.

        ``emitted`` rows are dicts of ``table_name``, ``row_key``, ``detection_hash`` and
        ``node_id``. Called once the manifest's content hash is known.
        """
        async with (
            _staging(self.staged.pipeline_name, self.staged.dlt_db_name),
            _staging_connection(self.staged) as conn,
        ):
            state = await RowState.open(self.staged, conn, self.stored.source_name)
            await state.write_pending(
                manifest_id,
                self.base,
                self.emission,
                [*emitted, *self.carried_records],
                self.removed,
                carry=self.carries_waiting,
            )


class RowState:
    """The row records of one source, inside a staging connection."""

    def __init__(self, staged: StagedSource, conn, source_name: str):
        self.staged = staged
        self.conn = conn
        self.source_name = source_name
        self.rows = _state_table(staged, _ROWS_TABLE)
        self.pending = _state_table(staged, _PENDING_TABLE)
        self.sources = _state_table(staged, _SOURCES_TABLE)
        self.applied_id: str | None = None
        self.applied_emission: str | None = None
        self.pending_id: str | None = None
        self.pending_base: str | None = None
        self.pending_emission: str | None = None

    @property
    def _source(self) -> dict:
        return {"s": self.source_name}

    @classmethod
    async def open(cls, staged: StagedSource, conn, source_name: str) -> "RowState":
        """Create the tables if they are missing and read what is recorded for the source."""
        state = cls(staged, conn, source_name)
        row_columns = (
            "source_name VARCHAR NOT NULL, table_name VARCHAR NOT NULL, "
            "row_key VARCHAR NOT NULL, detection_hash VARCHAR, node_id VARCHAR NOT NULL"
        )
        await conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {state.rows} ({row_columns}, "
                "PRIMARY KEY (source_name, table_name, row_key))"
            )
        )
        # One record per node a waiting manifest emitted for a row, or per applied row it
        # deletes. ``current``: 1 for the node the manifest leaves applied for the row,
        # 0 for a deleted row and for a node an earlier waiting manifest emitted.
        await conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {state.pending} ({row_columns}, "
                "current INTEGER NOT NULL, "
                "PRIMARY KEY (source_name, table_name, row_key, node_id))"
            )
        )
        await conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {state.sources} (source_name VARCHAR NOT NULL "
                "PRIMARY KEY, applied_id VARCHAR, applied_emission VARCHAR, "
                "pending_id VARCHAR, pending_base VARCHAR, pending_emission VARCHAR)"
            )
        )
        recorded = (
            await conn.execute(
                text(
                    "SELECT applied_id, applied_emission, pending_id, pending_base, "
                    f"pending_emission FROM {state.sources} WHERE source_name = :s"
                ),
                state._source,
            )
        ).first()
        if recorded is not None:
            (
                state.applied_id,
                state.applied_emission,
                state.pending_id,
                state.pending_base,
                state.pending_emission,
            ) = recorded
        return state

    async def _write_source(self) -> None:
        await self.conn.execute(
            text(f"DELETE FROM {self.sources} WHERE source_name = :s"), self._source
        )
        if self.applied_id is None and self.pending_id is None:
            return
        await self.conn.execute(
            text(
                f"INSERT INTO {self.sources} (source_name, applied_id, applied_emission, "
                "pending_id, pending_base, pending_emission) "
                "VALUES (:s, :applied, :applied_emission, :pending, :base, :pending_emission)"
            ),
            {
                **self._source,
                "applied": self.applied_id,
                "applied_emission": self.applied_emission,
                "pending": self.pending_id,
                "base": self.pending_base,
                "pending_emission": self.pending_emission,
            },
        )

    def waits_for(self, manifest_id: str | None) -> bool:
        """Whether the pending records are those of this manifest, built on what is applied."""
        return (
            manifest_id is not None
            and self.pending_id == manifest_id
            and self.pending_base == self.applied_id
        )

    @staticmethod
    def _emission(recorded: str | None) -> dict:
        return json.loads(recorded) if recorded else {}

    @property
    def applied_structure(self) -> dict[str, str]:
        """The fingerprint of each table's key and foreign keys the applied records were
        made under, by table name."""
        return self._emission(self.applied_emission).get("tables", {})

    def continues(self, stored: StoredManifest, settings: str) -> bool:
        """Whether the applied records describe what the stored manifest was built on or
        left behind, under these output settings: cognify completed the manifest they were
        made from, or the manifest is one built on them that still waits."""
        if (
            self.applied_id is None
            or self._emission(self.applied_emission).get("settings") != settings
        ):
            return False
        if stored.content_hash == self.applied_id:
            return stored.completed
        return (
            self.waits_for(stored.content_hash)
            and self._emission(self.pending_emission).get("settings") == settings
        )

    async def clear_pending(self) -> None:
        """Drop pending records no stored manifest goes with (its add did not finish)."""
        await self.conn.execute(
            text(f"DELETE FROM {self.pending} WHERE source_name = :s"), self._source
        )
        self.pending_id = self.pending_base = self.pending_emission = None
        await self._write_source()

    async def reset(self) -> None:
        """Forget what is recorded for the source: the next comparison finds every row new."""
        await self.conn.execute(
            text(f"DELETE FROM {self.rows} WHERE source_name = :s"), self._source
        )
        self.applied_id = self.applied_emission = None
        await self.clear_pending()

    async def promote(self) -> None:
        """Make the pending records the applied ones: cognify completed their manifest.

        A whole manifest lists every row of the source, so its records replace the applied
        ones; one of changes replaces the rows it emitted and removes the ones it deleted.
        """
        if self.pending_base is None:
            await self.conn.execute(
                text(f"DELETE FROM {self.rows} WHERE source_name = :s"), self._source
            )
        else:
            await self.conn.execute(
                text(
                    f"DELETE FROM {self.rows} WHERE source_name = :s AND EXISTS ("
                    f"SELECT 1 FROM {self.pending} waiting "
                    f"WHERE waiting.source_name = {self.rows}.source_name "
                    f"AND waiting.table_name = {self.rows}.table_name "
                    f"AND waiting.row_key = {self.rows}.row_key)"
                ),
                self._source,
            )
        await self.conn.execute(
            text(
                f"INSERT INTO {self.rows} (source_name, table_name, row_key, detection_hash, "
                "node_id) SELECT source_name, table_name, row_key, detection_hash, node_id "
                f"FROM {self.pending} WHERE source_name = :s AND current = 1"
            ),
            self._source,
        )
        self.applied_id, self.applied_emission = self.pending_id, self.pending_emission
        await self.clear_pending()

    async def waiting_rows(self) -> list[WaitingRow]:
        """Every pending record of the source."""
        result = await self.conn.execute(
            text(
                "SELECT table_name, row_key, node_id, detection_hash, current "
                f"FROM {self.pending} WHERE source_name = :s"
            ),
            self._source,
        )
        return [
            WaitingRow(table_name, row_key, node_id, detection_hash, bool(current))
            for table_name, row_key, node_id, detection_hash, current in result
        ]

    async def waiting_keys(self, table_name: str, keys: list[str], staged_in: str | None) -> list:
        """The keys of the rows of a table a waiting manifest leaves applied. With
        ``staged_in``, the table that holds the keys of all its rows, only those of them
        that are still in it."""
        still_there = ""
        if staged_in is not None:
            table = _qualified_table(self.staged.relational_config, staged_in)
            still_there = f" AND row_key IN (SELECT {row_key_sql(keys, 't')} FROM {table} t)"
        result = await self.conn.execute(
            text(
                f"SELECT row_key FROM {self.pending} WHERE source_name = :s "
                f"AND table_name = :t AND current = 1{still_there}"
            ),
            {**self._source, "t": table_name},
        )
        return list(result.scalars())

    async def write_pending(
        self,
        manifest_id: str,
        base: str | None,
        emission: str,
        emitted: list[dict],
        removed: list[AppliedRow],
        *,
        carry: bool,
    ) -> None:
        """Make the pending records say what ``manifest_id`` will leave applied.

        With ``carry`` the manifest takes over the rows of one that still waits: the
        nodes that one emitted stay recorded, as not current, so a later manifest still
        names them for deletion should the graph hold them.
        """
        if carry:
            await self.conn.execute(
                text(f"UPDATE {self.pending} SET current = 0 WHERE source_name = :s"),
                self._source,
            )
        else:
            await self.conn.execute(
                text(f"DELETE FROM {self.pending} WHERE source_name = :s"), self._source
            )
        records = [
            {**self._source, "t": row["table_name"], "k": row["row_key"]}
            | {"h": row["detection_hash"], "n": row["node_id"], "c": 1}
            for row in emitted
        ] + [
            {**self._source, "t": row.table_name, "k": row.row_key, "h": None}
            | {"n": row.node_id, "c": 0}
            for row in removed
        ]
        for batch in id_batches(records):
            if carry:
                # The same row and node may be recorded already.
                for table_name in {record["t"] for record in batch}:
                    of_table = [record for record in batch if record["t"] == table_name]
                    await self.conn.execute(
                        text(
                            f"DELETE FROM {self.pending} WHERE source_name = :s "
                            "AND table_name = :t AND row_key IN :keys AND node_id IN :nodes"
                        ).bindparams(
                            bindparam("keys", value=[r["k"] for r in of_table], expanding=True),
                            bindparam("nodes", value=[r["n"] for r in of_table], expanding=True),
                        ),
                        {**self._source, "t": table_name},
                    )
            await self.conn.execute(
                text(
                    f"INSERT INTO {self.pending} (source_name, table_name, row_key, "
                    "detection_hash, node_id, current) VALUES (:s, :t, :k, :h, :n, :c)"
                ),
                batch,
            )
        self.pending_id, self.pending_base, self.pending_emission = manifest_id, base, emission
        await self._write_source()

    async def keys_are_unique(self, table_name: str, keys: list[str]) -> tuple[int, bool]:
        """(rows staged in the table, whether no two of them share a key)."""
        table = _qualified_table(self.staged.relational_config, table_name)
        rows, distinct = (
            await self.conn.execute(
                text(
                    f"SELECT COUNT(*), COUNT(DISTINCT k) FROM "
                    f"(SELECT {row_key_sql(keys)} AS k FROM {table}) staged"
                )
            )
        ).one()
        return rows, rows == distinct

    def keyed_rows_sql(
        self, table_name: str, table_info: dict, keys: list[str], fk_groups: list = ()
    ) -> str:
        """SQL for every staged row of a table with its key, its detection hash and, for
        each foreign key to the key of another table (``fk_groups``, by position), the
        key of the row it points at: the same text that row's own key is."""
        table = _qualified_table(self.staged.relational_config, table_name)
        targets = ""
        for position, (_, pairs, target_key_columns) in enumerate(fk_groups):
            if target_key_columns is None:
                continue
            columns = [column for column, _ in pairs]
            empty = " OR ".join(f"t.{_quote_identifier(column)} IS NULL" for column in columns)
            targets += (
                f", CASE WHEN {empty} THEN NULL ELSE {row_key_sql(columns, 't')} END "
                f"AS {_FK_TARGET_KEY_PREFIX}{position}"
            )
        return (
            f"SELECT t.*, {row_key_sql(keys, 't')} AS {ROW_KEY_COLUMN}, "
            f"{detection_hash_sql(self.staged, table_info, 't')} AS {DETECTION_HASH_COLUMN}"
            f"{targets} FROM {table} t"
        )

    def changed_rows_sql(
        self,
        table_name: str,
        table_info: dict,
        keys: list[str],
        fk_groups: list = (),
        *,
        with_waiting: bool,
    ) -> str:
        """SQL for the staged rows of a table that are not applied with their detection
        hash: new rows and rows whose cells changed. ``with_waiting`` adds the rows the
        pending records name. Binds ``:s`` and ``:t``."""
        waiting = (
            f" OR EXISTS (SELECT 1 FROM {self.pending} waiting WHERE waiting.source_name = :s "
            f"AND waiting.table_name = :t AND waiting.row_key = staged.{ROW_KEY_COLUMN})"
            if with_waiting
            else ""
        )
        keyed = self.keyed_rows_sql(table_name, table_info, keys, fk_groups)
        return (
            f"SELECT staged.* FROM ({keyed}) staged "
            f"LEFT JOIN {self.rows} applied ON applied.source_name = :s "
            f"AND applied.table_name = :t AND applied.row_key = staged.{ROW_KEY_COLUMN} "
            "WHERE applied.row_key IS NULL "
            f"OR applied.detection_hash <> staged.{DETECTION_HASH_COLUMN}{waiting}"
        )

    def linked_rows_sql(
        self,
        table_name: str,
        table_info: dict,
        keys: list[str],
        other_table: str,
        other_keys: list[str],
        pairs: list[tuple[str, str]],
    ) -> str:
        """SQL for the staged rows of a table that share values with given rows of another:
        each ``(column, other column)`` pair equal, for a row of ``other_table`` whose key
        is in the expanding ``:keys``. Compared as text, which both sides are cast to the
        same way, so a key declared across two column types still matches."""
        other = _qualified_table(self.staged.relational_config, other_table)
        match = " AND ".join(
            f"CAST(o.{_quote_identifier(other_column)} AS TEXT) = "
            f"CAST(staged.{_quote_identifier(column)} AS TEXT)"
            for column, other_column in pairs
        )
        return (
            f"SELECT staged.* FROM ({self.keyed_rows_sql(table_name, table_info, keys)}) staged "
            f"WHERE EXISTS (SELECT 1 FROM {other} o WHERE {match} "
            f"AND {row_key_sql(other_keys, 'o')} IN :keys)"
        )

    async def removed_rows(
        self, table_name: str, keys: list[str], staged_in: str
    ) -> list[AppliedRow]:
        """The applied rows of a table whose key is no longer in ``staged_in``: the staged
        table itself, or the one that holds the keys of all its rows.

        The two sets of keys are subtracted as sets (``EXCEPT``). A staged row's key is
        an expression over its columns, which no index covers: looked up once per applied
        row, as ``NOT EXISTS`` does on SQLite, it reads the staged table once per applied
        row.
        """
        table = _qualified_table(self.staged.relational_config, staged_in)
        result = await self.conn.execute(
            text(
                f"SELECT applied.row_key, applied.node_id FROM {self.rows} applied "
                "WHERE applied.source_name = :s AND applied.table_name = :t "
                f"AND applied.row_key IN (SELECT gone.row_key FROM {self.rows} gone "
                "WHERE gone.source_name = :s AND gone.table_name = :t "
                f"EXCEPT SELECT {row_key_sql(keys, 't')} FROM {table} t)"
            ),
            {**self._source, "t": table_name},
        )
        return [AppliedRow(table_name, row_key, node_id) for row_key, node_id in result]

    async def applied_rows(self, table_name: str) -> list[AppliedRow]:
        """Every applied row of a table."""
        result = await self.conn.execute(
            text(
                f"SELECT row_key, node_id FROM {self.rows} "
                "WHERE source_name = :s AND table_name = :t"
            ),
            {**self._source, "t": table_name},
        )
        return [AppliedRow(table_name, row_key, node_id) for row_key, node_id in result]

    async def applied_count(self, table_name: str) -> int:
        """How many rows of a table are applied."""
        result = await self.conn.execute(
            text(f"SELECT COUNT(*) FROM {self.rows} WHERE source_name = :s AND table_name = :t"),
            {**self._source, "t": table_name},
        )
        return result.scalar_one()

    async def applied(self, table_name: str, row_keys: list[str]) -> dict[str, str]:
        """The node id applied for each of these keys of a table that has one."""
        found: dict[str, str] = {}
        for batch in id_batches(row_keys):
            result = await self.conn.execute(
                text(
                    f"SELECT row_key, node_id FROM {self.rows} WHERE source_name = :s "
                    "AND table_name = :t AND row_key IN :keys"
                ).bindparams(bindparam("keys", value=batch, expanding=True)),
                {**self._source, "t": table_name},
            )
            found.update({row_key: node_id for row_key, node_id in result})
        return found


class SourceRead:
    """One sync's read of a table source, one load at a time.

    A source is staged a table at a time where its foreign keys allow
    (``ingest_dlt_source._load_parts``), and each load is read, and under a ``replace``
    disposition emptied, before the next is staged: staging never holds more of the
    source than one load. A load is read in one of three ways, decided by the first:

    * ``changes``: the row records continue the stored manifest, and only the rows that
      differ from them are read;
    * ``whole``: every row, with its key and detection hash, and the records start over;
    * ``plain``: every row as it is, without records: nothing is stored to compare with
      (``stored`` is None), a row limit shows part of the source, or two rows of a table
      share a key.

    ``read`` returns False when a load shows that the loads before it were read the wrong
    way (a table's key or foreign keys changed, or its rows came to share a key): every
    load is then staged and read again.

    ``emptied`` collects the staged tables cognee emptied after an earlier ``replace``
    load, on a sync that is not one (``DltRows.emptied_tables``): they hold what arrived
    since, not the tables. An applied row that is not staged in one of them is therefore
    not gone, and such a load cannot stand for the whole source when the records have to
    be started over. The applied rows of a table no load of the sync staged stand too: a
    sync may read some of a source's tables.
    """

    def __init__(
        self,
        stored: StoredManifest | None,
        primary_key: str | None,
        max_rows: int,
        *,
        empty_after_read: bool,
        has_cursors: bool = False,
    ):
        self.has_cursors = has_cursors
        # Whether tables read by a cursor are staged with every row: nothing is stored to
        # add the new rows to, or the source is read whole.
        self.read_everything = stored is None or stored.content_hash is None or max_rows > 0
        self.stored = stored
        self.primary_key = primary_key
        self.max_rows = max_rows
        self.empty_after_read = empty_after_read
        self.mode: str | None = "plain" if stored is None or max_rows > 0 else None
        self._stored_table_records: dict[str, dict] | None = None
        self.settings = emission_fingerprint(settings=stored.settings) if stored else ""
        self._start_over()

    def _start_over(self) -> None:
        self.started = False
        self.rows: list[DltRowData] = []
        self.keys: dict[str, list[str]] = {}
        self.tables: dict[str, dict] = {}
        self.structure: dict[str, str] = {}
        self.changed: dict[str, dict[str, DltRowData]] = {}
        # (table, key) of the rows a waiting manifest changed that this sync staged no
        # row for, in a table whose staged rows are not all its rows.
        self.carried: set[tuple[str, str]] = set()
        self.changes: SourceChanges | None = None
        self.emptied: frozenset[str] = frozenset()
        # (staged load, {table read by a cursor: the dlt loads its staged rows came with}).
        self.read_cursor_loads: list[tuple[StagedSource, dict[str, list[str]]]] = []
        # The fingerprint the applied records hold for each table, as the first load found
        # them: a table this sync does not stage keeps its own.
        self.applied_structure: dict[str, str] = {}

    @property
    def emission(self) -> str:
        return json.dumps(
            {"settings": self.settings, "tables": {**self.applied_structure, **self.structure}},
            sort_keys=True,
        )

    async def _stored_tables(self) -> dict[str, dict]:
        """The tables the stored manifest holds for the source, each with its key and
        size, as a manifest of changes records them. Read once, when a sync shows it reads
        some of the source's tables: the others are known from here."""
        if self._stored_table_records is None:
            from .dlt_utils import load_dlt_manifest

            manifest = await load_dlt_manifest(self.stored.raw_data_location)
            tables = {name: dict(table) for name, table in manifest.get("tables", {}).items()}
            if "base" not in manifest:
                # A manifest of every row keeps a table's key with its rows.
                for table in tables.values():
                    table["row_count"] = 0
                for row in manifest.get("rows", []):
                    table = tables[row["table_name"]]
                    table["primary_key"] = row["primary_key_column"]
                    table["row_count"] += 1
            self._stored_table_records = {
                name: table for name, table in tables.items() if table.get("primary_key")
            }
        return self._stored_table_records

    async def read(self, staged: StagedSource) -> bool:
        try:
            read_again = await self._read(staged)
        except InvalidDLTArgumentError:
            raise
        except Exception as error:
            raise DLTIngestionError(
                message=f"Failed to read rows from DLT database '{staged.dlt_db_name}': {error}"
            ) from error
        if read_again:
            self.read_everything = True
            return False
        cursor_tables = [name for name in staged.key_tables if name in staged.schema]
        if self.empty_after_read:
            # The next replace load rewrites these tables from the source: the rows just
            # read are all cognee keeps of them.
            await _empty_staged_tables(
                staged, [name for name in staged.schema if name not in cursor_tables]
            )
        if staged.key_tables:
            # The keys of a table read by a cursor are read again by every sync.
            await _empty_staged_tables(staged, list(staged.key_tables.values()), record=False)
        if cursor_tables:
            # A table read by a cursor is appended to, and dlt will not send these rows
            # again: they stay staged until the add has stored what was read from them
            # (``empty_read_cursor_rows``), so an add that fails finds them at its retry.
            self.read_cursor_loads.append((staged, await _staged_load_ids(staged, cursor_tables)))
        return True

    async def empty_read_cursor_rows(self) -> None:
        """Delete the rows this sync read from tables read by a cursor, by the dlt loads
        they came with. Called once the add stored the manifest built from them."""
        for staged, loads in self.read_cursor_loads:
            await _delete_staged_loads(staged, loads)

    async def _read(self, staged: StagedSource) -> bool:
        """Read one load. True when every load has to be staged and read again."""
        if not staged.schema:
            return False
        # The tables of this load cognee emptied after an earlier replace load: on a sync
        # that is not a replace they hold what arrived since, not the tables.
        emptied = frozenset() if self.empty_after_read else await _emptied_staged_tables(staged)
        self.emptied |= emptied
        for table_name in staged.key_tables:
            if table_name in staged.schema:
                await _keep_latest_cursor_rows(
                    staged,
                    table_name,
                    key_columns(table_name, staged.schema[table_name], self.primary_key),
                )
        if self.mode != "plain":
            async with _staging_connection(staged) as conn:
                await prepare_connection(staged, conn)
                state = await RowState.open(staged, conn, self.stored.source_name)
                if not self.started:
                    await self._first_load(state, staged)
                if self.mode == "whole" and self.has_cursors and not self.read_everything:
                    # The cursor tables were staged with their new rows only.
                    self._start_over()
                    return True
                outcome = await self._read_tracked(state, staged, conn, emptied)
            if outcome is not None:
                return outcome
        elif self.stored is not None and not self.started:
            async with _staging_connection(staged) as conn:
                await (await RowState.open(staged, conn, self.stored.source_name)).reset()
        self.started = True
        self.rows.extend(
            await _read_rows_from_tables(
                dlt_db_name=staged.dlt_db_name,
                dataset_name=staged.dataset_name,
                schema=staged.schema,
                primary_key=self.primary_key,
                relational_config=staged.relational_config,
                max_rows_per_table=self.max_rows,
            )
        )
        return False

    async def _first_load(self, state: "RowState", staged: StagedSource) -> None:
        """Decide how the source is read, and bring the records to that."""
        stored = self.stored
        if state.waits_for(stored.content_hash) and stored.completed:
            await state.promote()
        if self.mode is None:
            self.mode = "changes" if state.continues(stored, self.settings) else "whole"
        self.started = True
        if self.mode == "whole":
            await state.reset()
            self.changes = SourceChanges(staged, stored, "", base=None, tables=self.tables)
            return
        self.applied_structure = dict(state.applied_structure)
        # A manifest of changes that still waits for cognify: this one takes over its rows.
        carries_waiting = state.waits_for(stored.content_hash)
        if state.pending_id is not None and not carries_waiting:
            await state.clear_pending()
        self.changes = SourceChanges(
            staged,
            stored,
            "",
            base=state.applied_id,
            tables=self.tables,
            carries_waiting=carries_waiting,
        )

    async def _read_tracked(
        self, state: "RowState", staged: StagedSource, conn, emptied: frozenset[str]
    ) -> bool | None:
        """Read one load with the row records. None when its rows cannot be tracked and
        are to be read plain; else whether every load has to be read again."""
        if self.mode == "whole" and emptied and self.stored.exists:
            raise InvalidDLTArgumentError(
                message=(
                    f"DLT source '{self.stored.source_name}' has to be read whole (its output "
                    "settings or tables changed, or its last sync was not applied), and its "
                    f"staged table(s) {sorted(emptied)} hold only what arrived since an "
                    "earlier load with write_disposition='replace'. Load the source with "
                    "write_disposition='replace' instead."
                )
            )
        for table_name, table_info in staged.schema.items():
            keys = key_columns(table_name, table_info, self.primary_key)
            # A table read by a cursor is staged in part: the keys of all its rows are in
            # the table staged next to it.
            all_rows = staged.key_tables.get(table_name, table_name)
            row_count, unique = await state.keys_are_unique(all_rows, keys)
            if not unique:
                logger.info(
                    "Table '%s': rows share a key, so the rows of source '%s' are not "
                    "tracked one by one; every sync reads the source whole.",
                    table_name,
                    self.stored.source_name,
                )
                await state.reset()
                # Read whole so far, the rows already read stand; read by their changes,
                # the loads before this one showed only some of their rows.
                read_again = self.mode == "changes"
                self.mode = "plain"
                if read_again:
                    self._start_over()
                    return True
                self.changes = None
                return None
            self.keys[table_name] = keys
            self.tables[table_name] = {
                "schema_info": _own_columns(table_info),
                "foreign_keys": table_info.get("foreign_keys", []),
                "dlt_db_name": staged.dlt_db_name,
                "primary_key": ", ".join(keys),
                "row_count": row_count,
            }
            self.structure[table_name] = emission_fingerprint(
                key=keys, foreign_keys=table_info.get("foreign_keys", [])
            )
            if (
                self.mode == "changes"
                and state.applied_structure.get(table_name, self.structure[table_name])
                != self.structure[table_name]
            ):
                # What every row of the table is keyed on or linked by changed: the rows
                # that did not change are no longer what the graph holds for them.
                self.mode = "whole"
                self._start_over()
                return True

        async def read(table_name: str, sql: str, **binds) -> list[DltRowData]:
            statement = text(sql)
            for name, value in binds.items():
                statement = statement.bindparams(
                    bindparam(name, value=value, expanding=isinstance(value, list))
                )
            return await _read_single_table(
                conn=conn,
                table_name=table_name,
                table_info=staged.schema[table_name],
                primary_key=self.primary_key,
                dataset_name=staged.dataset_name,
                dlt_db_name=staged.dlt_db_name,
                relational_config=staged.relational_config,
                select=statement,
            )

        if self.mode == "whole":
            for table_name, table_info in staged.schema.items():
                self.rows.extend(
                    await read(
                        table_name,
                        state.keyed_rows_sql(table_name, table_info, self.keys[table_name]),
                    )
                )
            return False

        changes = self.changes
        keys = self.keys
        if any(
            fk.get("ref_table") not in keys
            for name in staged.schema
            for fk in self.tables[name]["foreign_keys"]
        ):
            # A foreign key into a table this sync does not stage: its rows are the applied
            # ones, found by the key the stored manifest records for the table.
            keys = {
                **{
                    name: table["primary_key"].split(", ")
                    for name, table in (await self._stored_tables()).items()
                },
                **keys,
            }
        fk_groups = {
            name: foreign_key_groups(self.tables[name]["foreign_keys"], keys)
            for name in staged.schema
        }
        for table_name, table_info in staged.schema.items():
            found = await read(
                table_name,
                state.changed_rows_sql(
                    table_name,
                    table_info,
                    self.keys[table_name],
                    fk_groups[table_name],
                    with_waiting=changes.carries_waiting,
                ),
                s=self.stored.source_name,
                t=table_name,
            )
            self.changed[table_name] = {row.row_key: row for row in found}
            self.rows.extend(found)
            applied = await state.applied(table_name, list(self.changed[table_name]))
            for row_key, node_id in applied.items():
                changes.replaces.setdefault((table_name, row_key), set()).add(node_id)
            # The staged rows of a table read by a cursor, or emptied after a replace
            # load, are what arrived since. A row a waiting manifest changed is not
            # among them, and is not gone for that: by a cursor, while its key is.
            partly_staged = table_name in emptied or table_name in staged.key_tables
            waiting = []
            if changes.carries_waiting and partly_staged:
                waiting = [
                    row_key
                    for row_key in await state.waiting_keys(
                        table_name, self.keys[table_name], staged.key_tables.get(table_name)
                    )
                    if row_key not in self.changed[table_name]
                ]
                self.carried.update((table_name, row_key) for row_key in waiting)
            if table_name in emptied:
                # What is staged is what arrived since: the applied rows that are not
                # staged stand, and the table is them and the rows that are new.
                new_waiting = len(waiting) - len(await state.applied(table_name, waiting))
                self.tables[table_name]["row_count"] = (
                    await state.applied_count(table_name) + len(found) - len(applied) + new_waiting
                )
            else:
                changes.removed.extend(
                    await state.removed_rows(
                        table_name,
                        self.keys[table_name],
                        staged_in=staged.key_tables.get(table_name, table_name),
                    )
                )

        # The unchanged rows the changed ones point at. One a foreign key finds by its
        # table's key is found among the applied rows, by that key: its table was staged
        # by this load or an earlier one. One it finds by other columns is read from its
        # staged table, which this load staged with it.
        for table_name in staged.schema:
            rows_of_table = self.changed[table_name]
            for position, (ref_table, pairs, target_key_columns) in enumerate(
                fk_groups[table_name]
            ):
                if not rows_of_table:
                    continue
                if target_key_columns is None:
                    if ref_table not in staged.schema:
                        continue
                    reverse = [(ref_column, column) for column, ref_column in pairs]
                    sql = state.linked_rows_sql(
                        ref_table,
                        staged.schema[ref_table],
                        self.keys[ref_table],
                        table_name,
                        self.keys[table_name],
                        reverse,
                    )
                    targets: dict[str, DltRowData] = {}
                    for batch in id_batches(list(rows_of_table)):
                        for row in await read(ref_table, sql, keys=batch):
                            if row.row_key not in self.changed[ref_table]:
                                targets[row.row_key] = row
                    changes.kept_rows.extend(targets.values())
                    applied = await state.applied(ref_table, list(targets))
                    changes.node_ids.update(
                        {(ref_table, row_key): node_id for row_key, node_id in applied.items()}
                    )
                    continue
                pointed_at: dict[str, str] = {}
                for row in rows_of_table.values():
                    target_key = (row.fk_target_keys or {}).get(position)
                    if target_key is not None and target_key not in self.changed.get(ref_table, {}):
                        pointed_at[target_key] = ":".join(
                            str(row.row_data.get(column)) for column, _ in pairs
                        )
                applied = await state.applied(ref_table, list(pointed_at))
                changes.target_node_ids.update(
                    {
                        (ref_table, pointed_at[target_key]): node_id
                        for target_key, node_id in applied.items()
                    }
                )
        return False

    async def finish(self, staged: StagedSource) -> tuple[list[DltRowData], SourceChanges | None]:
        """The rows read and, for a source read with its row records, what was found with
        them. ``staged`` is the source as all its loads staged it."""
        changes = self.changes
        if changes is None or not self.tables:
            return self.rows, None
        changes.staged = staged
        if changes.base is None:
            changes.emission = self.emission
            return self.rows, changes
        unstaged = set(self.applied_structure) - set(self.tables)
        # A table the source no longer has is not kept: its applied rows are removed.
        gone = tables_gone_from_source(unstaged, staged.source_tables)
        for table_name in gone:
            del self.applied_structure[table_name]
        changes.gone_tables = frozenset(gone)
        changes.emission = self.emission
        if unstaged - gone:
            # The tables this sync did not stage: the source still has them, as stored.
            for name, table in (await self._stored_tables()).items():
                if name not in gone:
                    self.tables.setdefault(name, table)
        async with _staging_connection(staged) as conn:
            state = await RowState.open(staged, conn, self.stored.source_name)
            for table_name in sorted(gone):
                changes.removed.extend(await state.applied_rows(table_name))
            carried: list[WaitingRow] = []
            if changes.carries_waiting:
                for waiting in await state.waiting_rows():
                    key = (waiting.table_name, waiting.row_key)
                    if waiting.row_key in self.changed.get(waiting.table_name, {}):
                        changes.replaces.setdefault(key, set()).add(waiting.node_id)
                    elif waiting.current and (
                        key in self.carried
                        # A table this sync did not stage, which the source still has.
                        or (waiting.table_name not in staged.schema and key[0] not in gone)
                    ):
                        carried.append(waiting)
                    else:
                        changes.dropped_node_ids.add(waiting.node_id)
        if carried:
            await self._carry(changes, carried)
        return self.rows, changes

    async def _carry(self, changes: SourceChanges, carried: list[WaitingRow]) -> None:
        """Take the rows of the waiting manifest this sync did not read from that manifest.

        One manifest is stored per source, so this sync's replaces the one that waits,
        and has to hold its rows too. Staging no longer has them (it was emptied after a
        replace load, the rows a cursor read were deleted, or the table was not staged),
        and the stored manifest holds each as it is to be emitted.
        """
        from .dlt_utils import load_dlt_manifest

        manifest = await load_dlt_manifest(self.stored.raw_data_location)
        stored_rows = {row["node_id"]: row for row in manifest.get("rows", [])}
        missing = [waiting.node_id for waiting in carried if waiting.node_id not in stored_rows]
        if missing:
            raise DLTIngestionError(
                message=(
                    f"DLT source '{self.stored.source_name}': {len(missing)} row(s) that wait "
                    "for cognify are not in the manifest stored for the source, so this sync "
                    "cannot keep them. Load the source with write_disposition='replace'."
                )
            )
        changes.carried_rows = [stored_rows[waiting.node_id] for waiting in carried]
        changes.carried_records = [
            {
                "table_name": waiting.table_name,
                "row_key": waiting.row_key,
                "detection_hash": waiting.detection_hash,
                "node_id": waiting.node_id,
            }
            for waiting in carried
        ]
