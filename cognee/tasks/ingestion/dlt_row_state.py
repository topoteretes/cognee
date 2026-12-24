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
from .exceptions.exceptions import InvalidDLTArgumentError
from .ingest_dlt_source import (
    _DETECTION_HASH_COLUMN,
    _FK_TARGET_KEY_PREFIX,
    _ROW_KEY_COLUMN,
    StagedSource,
    _compute_schema_hash,
    _document_loads_schema,
    _is_dlt_column,
    _own_columns,
    _qualified_table,
    _quote_identifier,
    _read_single_table,
    _resolve_primary_key,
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


@dataclass(frozen=True)
class AppliedRow:
    """One row of a source as cognee applied it."""

    table_name: str
    row_key: str
    node_id: str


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
                emitted,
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

    def continues(self, stored: StoredManifest, emission: str) -> bool:
        """Whether the applied records describe what the stored manifest was built on or
        left behind: cognify completed the manifest they were made from, or the manifest is
        one built on them that still waits."""
        if self.applied_id is None or self.applied_emission != emission:
            return False
        if stored.content_hash == self.applied_id:
            return stored.completed
        return self.waits_for(stored.content_hash) and self.pending_emission == emission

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

    async def waiting_nodes(self) -> list[AppliedRow]:
        """Every row and node the pending records name."""
        result = await self.conn.execute(
            text(f"SELECT table_name, row_key, node_id FROM {self.pending} WHERE source_name = :s"),
            self._source,
        )
        return [AppliedRow(*record) for record in result]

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

    async def removed_rows(self, table_name: str, keys: list[str]) -> list[AppliedRow]:
        """The applied rows of a table that are no longer staged."""
        table = _qualified_table(self.staged.relational_config, table_name)
        result = await self.conn.execute(
            text(
                f"SELECT applied.row_key, applied.node_id FROM {self.rows} applied "
                "WHERE applied.source_name = :s AND applied.table_name = :t AND NOT EXISTS "
                f"(SELECT 1 FROM {table} t WHERE {row_key_sql(keys, 't')} = applied.row_key)"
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


async def read_source_changes(
    staged: StagedSource,
    stored: StoredManifest,
    primary_key: str | None,
    emptied: frozenset[str] = frozenset(),
) -> tuple[list[DltRowData], SourceChanges] | None:
    """Read a staged table source through its row state.

    Returns the rows to emit and what was found with them: the changes since the stored
    manifest when the row records continue it, else the whole source, with the records
    started over. None when the records cannot describe the source, because two staged
    rows of a table share a key: its rows are then read as they are without them.

    ``emptied`` are the staged tables cognee emptied after an earlier ``replace`` load,
    on a load that is not one (``DltRows.emptied_tables``): they hold what arrived since,
    not the tables. An applied row that is not staged in one of them is therefore not
    gone, and such a load cannot stand for the whole source when the records have to be
    started over.

    Called under the staging locks of the load, before its staged rows are emptied.
    """
    async with _staging_connection(staged) as conn:
        await prepare_connection(staged, conn)
        state = await RowState.open(staged, conn, stored.source_name)

        keys: dict[str, list[str]] = {}
        tables: dict[str, dict] = {}
        for table_name, table_info in staged.schema.items():
            keys[table_name] = key_columns(table_name, table_info, primary_key)
            row_count, unique = await state.keys_are_unique(table_name, keys[table_name])
            if not unique:
                logger.info(
                    "Table '%s': rows share a key, so the rows of source '%s' are not "
                    "tracked one by one; every sync reads the source whole.",
                    table_name,
                    stored.source_name,
                )
                await state.reset()
                return None
            tables[table_name] = {
                "schema_info": _own_columns(table_info),
                "foreign_keys": table_info.get("foreign_keys", []),
                "dlt_db_name": staged.dlt_db_name,
                "primary_key": ", ".join(keys[table_name]),
                "row_count": row_count,
            }
        emission = emission_fingerprint(
            settings=stored.settings,
            tables={
                name: [meta["primary_key"], meta["foreign_keys"], meta["schema_info"]]
                for name, meta in tables.items()
            },
        )

        async def read(table_name: str, sql: str, **binds) -> list[DltRowData]:
            statement = text(sql)
            for name, value in binds.items():
                if isinstance(value, list):
                    statement = statement.bindparams(bindparam(name, value=value, expanding=True))
                else:
                    statement = statement.bindparams(bindparam(name, value=value))
            return await _read_single_table(
                conn=conn,
                table_name=table_name,
                table_info=staged.schema[table_name],
                primary_key=primary_key,
                dataset_name=staged.dataset_name,
                dlt_db_name=staged.dlt_db_name,
                relational_config=staged.relational_config,
                select=statement,
            )

        if state.waits_for(stored.content_hash) and stored.completed:
            await state.promote()

        if not state.continues(stored, emission):
            if emptied and stored.exists:
                raise InvalidDLTArgumentError(
                    message=(
                        f"DLT source '{stored.source_name}' has to be read whole (its output "
                        "settings or tables changed, or its last sync was not applied), and "
                        f"its staged table(s) {sorted(emptied)} hold only what arrived since "
                        "an earlier load with write_disposition='replace'. Load the source "
                        "with write_disposition='replace' instead."
                    )
                )
            await state.reset()
            rows: list[DltRowData] = []
            for table_name, table_info in staged.schema.items():
                rows.extend(
                    await read(
                        table_name,
                        state.keyed_rows_sql(table_name, table_info, keys[table_name]),
                    )
                )
            return rows, SourceChanges(staged, stored, emission, base=None, tables=tables)

        # A manifest of changes that still waits for cognify: this one takes over its rows.
        carries_waiting = state.waits_for(stored.content_hash)
        if state.pending_id is not None and not carries_waiting:
            await state.clear_pending()

        changes = SourceChanges(
            staged,
            stored,
            emission,
            base=state.applied_id,
            tables=tables,
            carries_waiting=carries_waiting,
        )
        fk_groups = {
            name: foreign_key_groups(meta["foreign_keys"], keys) for name, meta in tables.items()
        }

        changed: dict[str, dict[str, DltRowData]] = {}
        for table_name, table_info in staged.schema.items():
            found = await read(
                table_name,
                state.changed_rows_sql(
                    table_name,
                    table_info,
                    keys[table_name],
                    fk_groups[table_name],
                    with_waiting=carries_waiting,
                ),
                s=stored.source_name,
                t=table_name,
            )
            changed[table_name] = {row.row_key: row for row in found}
            applied = await state.applied(table_name, list(changed[table_name]))
            for row_key, node_id in applied.items():
                changes.replaces.setdefault((table_name, row_key), set()).add(node_id)
            if table_name in emptied:
                # What is staged is what arrived since: the applied rows that are not
                # staged stand, and the table is them and the rows that are new.
                tables[table_name]["row_count"] = (
                    await state.applied_count(table_name) + len(found) - len(applied)
                )
            else:
                changes.removed.extend(await state.removed_rows(table_name, keys[table_name]))
        if carries_waiting:
            for waiting in await state.waiting_nodes():
                if waiting.row_key in changed.get(waiting.table_name, {}):
                    changes.replaces.setdefault((waiting.table_name, waiting.row_key), set()).add(
                        waiting.node_id
                    )
                else:
                    changes.dropped_node_ids.add(waiting.node_id)

        # The unchanged rows the changed ones point at. One a foreign key finds by its
        # table's key is found among the applied rows, by that key. One it finds by other
        # columns is read from its staged table.
        for table_name, rows_of_table in changed.items():
            for position, (ref_table, pairs, target_key_columns) in enumerate(
                fk_groups[table_name]
            ):
                if ref_table not in staged.schema or not rows_of_table:
                    continue
                if target_key_columns is None:
                    reverse = [(ref_column, column) for column, ref_column in pairs]
                    sql = state.linked_rows_sql(
                        ref_table,
                        staged.schema[ref_table],
                        keys[ref_table],
                        table_name,
                        keys[table_name],
                        reverse,
                    )
                    targets: dict[str, DltRowData] = {}
                    for batch in id_batches(list(rows_of_table)):
                        for row in await read(ref_table, sql, keys=batch):
                            if row.row_key not in changed[ref_table]:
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
                    if target_key is not None and target_key not in changed[ref_table]:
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

        emitted = [row for rows_of_table in changed.values() for row in rows_of_table.values()]
        return emitted, changes


async def reset_row_state(staged: StagedSource, source_name: str) -> None:
    """Forget what is recorded for a source whose rows are read without its row state."""
    async with _staging_connection(staged) as conn:
        await (await RowState.open(staged, conn, source_name)).reset()
