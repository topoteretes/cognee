"""Hand name-keyed dlt staging to the dataset that imported its rows.

Earlier releases staged a dlt source in ``dlt_database_<dataset name>``, through pipelines
named after the dataset name, so datasets that shared a name shared both. Staging is now
``dlt_database_<dataset id>``, through pipelines named after the dataset id.

The staging copy is what a document source's next sync compares the dataset with: a stored
document whose row is not staged was deleted at its source, and is forgotten. A source that
imports a part of its documents per sync would stage that part into an empty copy, and the
rest of the dataset's documents would be forgotten. So the dataset keeps the copy it has,
and its pipelines their sync cursors. For the dataset the entry runs on (every dataset in
global mode), when its stored dlt records identify it as the sole owner:

- in the staging database of its name, each pipeline's stored state is renamed to the
  pipeline's id-keyed name, which dlt restores it under, so the source's next sync
  continues from its cursor (``_rename_pipeline_states``);
- that database is renamed to the id-keyed name: on Postgres the database, on SQLite the
  file and the dataset files dlt attached to it.

A name match alone establishes no ownership. A plain-text dataset can share a name with
a connector dataset. Only the owner's migration moves the database. Unclaimed staging
stays in place. Multiple claimants or inconsistent staged rows stop the migration before
changing the database or removing the pipeline directories.

After a hand-over dlt restores state from the database, so its old working directories
can go. A dataset that has already staged under its id keeps that copy.

The names are derived the way those releases derived them, frozen here. A dataset whose
name is spelled like a dataset id (32 hex characters) keeps its old staging: its name is
also the name of an id-keyed staging database. Staging of a dataset deleted before this
ran has no dataset to be found by, and stays.

``downgrade`` changes nothing, and is there so that the entries before this one can still
be reverted. Rolling back to 1.6.12 leaves staging under the id. Its next partial sync
starts from empty name-keyed staging and can delete previously imported documents.

A hand-over that fails raises and the entry fails, which blocks the dataset's writes until
a later run completes it: a sync into empty staging would forget the dataset's documents.
A deletion is not needed for anything to work. One that fails (a permission, a session
that cannot be ended) is logged and skipped, and what it would have deleted stays on disk.
"""

import asyncio
import base64
import binascii
import hashlib
import json
import re
import shutil
import sqlite3
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.drop_name_keyed_dlt_staging")

_FROZEN_STAGING_DB_PREFIX = "dlt_database_"
_FROZEN_ID_KEYED_NAME = re.compile(r"[0-9a-f]{32}")
_FROZEN_ID_KEYED_STAGING = re.compile(rf"{_FROZEN_STAGING_DB_PREFIX}[0-9a-f]{{32}}")
_FROZEN_PIPELINE_DIRS = "ingest_dlt_*"
_FROZEN_PIPELINE_PREFIX = "ingest_dlt_"
# The one pipeline every source without a scope stages through, whatever its dataset.
_FROZEN_UNSCOPED_PIPELINE = "ingest_dlt_source"
_FROZEN_STATE_TABLE = "_dlt_pipeline_state"
# What SQLite keeps beside a database file: its write-ahead log and that log's index, or
# the journal of a write that was cut off. They hold rows the file does not hold yet.
_SQLITE_SIDE_FILES = ("-wal", "-shm", "-journal")
_FROZEN_SAFE_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")


def _frozen_safe_ident(dataset_name: str) -> str | None:
    """The dlt dataset name those releases staged a dataset under; None for a name they
    refused to stage."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", dataset_name).strip("_").lower()
    name = "".join(ch if ch in _FROZEN_SAFE_IDENT_CHARS else "_" for ch in name)
    if not name:
        return None
    if name[0].isdigit() or name == "pg" or name.startswith("pg_") or name == "information_schema":
        name = f"d_{name}"
    return name[:63]


def _frozen_pipeline_name(key: str, scope: str) -> str:
    """The dlt pipeline of one scope in one dataset. ``key`` was the dataset's name in
    those releases and is its id (as a string) now."""
    digest = hashlib.sha256(json.dumps([key, scope]).encode()).hexdigest()[:32]
    return f"{_FROZEN_PIPELINE_PREFIX}{digest}"


async def _datasets(dataset_id: UUID | None) -> list[tuple[UUID, str]]:
    """The id and name of the dataset ``dataset_id``; of every dataset for None."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Dataset

    query = select(Dataset.id, Dataset.name)
    if dataset_id is not None:
        query = query.where(Dataset.id == dataset_id)
    async with get_relational_engine().get_async_session() as session:
        return [(row.id, row.name) for row in await session.execute(query)]


@dataclass
class _StagingClaim:
    """The tables and document keys recorded by one dataset's successful imports."""

    documents: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    databases: set[str] = field(default_factory=set)
    # A manifest records a single total across its tables. Older imports
    # stored one Data record per row, so each table has its own count.
    row_counts: Counter[tuple[str, ...]] = field(default_factory=Counter)


async def _staging_claims(dataset_ids: list[UUID]) -> dict[UUID, _StagingClaim]:
    """Only system metadata is authoritative. External metadata is user-writable."""
    from sqlalchemy import select

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    claims: dict[UUID, _StagingClaim] = defaultdict(_StagingClaim)
    statement = select(Data.dataset_id, Data.system_metadata).where(
        Data.dataset_id.in_(dataset_ids), Data.system_metadata.is_not(None)
    )
    async with get_relational_engine().get_async_session() as session:
        async for dataset_id, meta in await session.stream(statement):
            if isinstance(meta, str):
                meta = json.loads(meta)
            if not isinstance(meta, dict) or not meta.get("source"):
                continue
            table = meta.get("table_name")
            if meta["source"] == "dlt_source":
                # A relational source stores one manifest for all its tables.
                claims[dataset_id].row_counts[tuple(meta["tables"])] += meta["row_count"]
                claims[dataset_id].databases.add(meta["dlt_db_name"])
            elif meta["source"] == "dlt":
                claims[dataset_id].row_counts[(meta["table_name"],)] += 1
            elif table:
                claims[dataset_id].documents[table][meta.get("external_id")] += 1
    return claims


async def _verify_staging(
    config: Any, db_name: str, safe_name: str, dataset_id: UUID, claim: _StagingClaim
) -> None:
    """Check the live tables before changing a cursor. Stale staging can outlive its owner.

    The staging schema dlt uses during a merge is a transient copy of the last batch.
    Only the destination tables represent the complete corpus. PostgreSQL Data rows
    carry schema-qualified names, SQLite rows carry bare table names.
    """
    from sqlalchemy import column, func, inspect, null, select, text
    from sqlalchemy import table as sql_table
    from sqlalchemy.ext.asyncio import create_async_engine

    if claim.databases - {db_name}:
        raise RuntimeError(
            f"Manifest database disagrees with {db_name}. Staging was left in place."
        )
    datasets = _staging_dataset_names(safe_name)
    seen = set()
    manifest_tables = {name for tables in claim.row_counts for name in tables}
    counts = {}

    async def check_table(connection, table: str, schema: str | None = None) -> None:
        name = f"{schema}.{table}" if schema else table
        if name in seen or (name not in claim.documents and name not in manifest_tables):
            raise RuntimeError(f"Unclaimed table in {db_name}. Staging was left in place.")
        seen.add(name)
        staged = sql_table(table, column("id"), column("_dlt_load_id"), schema=schema)
        if name in manifest_tables:
            counts[name] = await connection.scalar(select(func.count()).select_from(staged))
        if name in claim.documents:
            # forget(data_id=...) removes a Data row but leaves the source row.
            # A surviving sibling from that same load identifies its owner. A
            # different load may belong to a deleted namesake, so never assume it.
            # Some document tables have no id or load column. They must match
            # exactly, since a missing identifier cannot establish ownership.
            columns = await connection.run_sync(
                lambda conn: {c["name"] for c in inspect(conn).get_columns(table, schema=schema)}
            )
            keys = select(
                staged.c.id if "id" in columns else null(),
                staged.c["_dlt_load_id"] if "_dlt_load_id" in columns else null(),
            ).select_from(staged)
            remaining = claim.documents[name]
            matched_loads, extra_loads = set(), set()
            async for key, load in await connection.stream(keys):
                external_id = str(key) if key else None
                if remaining[external_id]:
                    remaining[external_id] -= 1
                    if external_id is not None and load is not None:
                        matched_loads.add(load)
                else:
                    extra_loads.add(load)
            if any(remaining.values()):
                raise RuntimeError(
                    f"Stored documents are missing from {db_name}, table {name}. "
                    "Staging was left in place."
                )
            if not extra_loads <= matched_loads:
                raise RuntimeError(
                    f"Unclaimed document load in {db_name}, table {name}. "
                    "Staging was left in place."
                )

    if config.db_provider == "postgres":
        from cognee.infrastructure.databases.postgres.admin import create_pg_database_engine

        engine = create_pg_database_engine(
            db_name, config.db_host, config.db_port, config.db_username, config.db_password
        )
        try:
            async with engine.connect() as connection:
                tables = await connection.execute(
                    text(
                        "SELECT table_schema, table_name FROM information_schema.tables "
                        "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') "
                        "AND table_type = 'BASE TABLE'"
                    )
                )
                transient = {f"{dataset}_staging" for dataset in datasets}
                for schema, table in tables:
                    if not table.startswith("_dlt_") and schema not in transient:
                        await check_table(connection, table, schema)
        finally:
            await engine.dispose()
    else:
        # A retry can find an attached file already renamed, with the base file still
        # under the old name. Inspect that file too.
        for dataset in datasets:
            path = Path(config.db_path, f"{db_name}__{dataset}")
            if not path.is_file():
                path = Path(
                    config.db_path, f"{_FROZEN_STAGING_DB_PREFIX}{dataset_id.hex}__{dataset}"
                )
            if not path.is_file():
                continue
            engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
            try:
                async with engine.connect() as connection:
                    tables = await connection.scalars(
                        text("SELECT name FROM sqlite_master WHERE type='table'")
                    )
                    for table in tables:
                        if not table.startswith(("_dlt_", "sqlite_")):
                            await check_table(connection, table)
            finally:
                await engine.dispose()

    if seen != claim.documents.keys() | manifest_tables:
        raise RuntimeError(f"Missing imported tables in {db_name}. Staging was left in place.")
    for tables, expected in claim.row_counts.items():
        actual = sum(counts[name] for name in tables)
        if actual != expected:
            raise RuntimeError(
                f"Manifest row count disagrees in {db_name} for {tables}. "
                f"Expected {expected} rows, found {actual}. Staging was left in place."
            )


async def _staging_database_exists(db_name: str) -> bool:
    """Whether Postgres has the staging database, asked of the relational database cognee
    is already connected to.

    Renaming or dropping needs a connection to the server's ``postgres`` database, which
    a role or pooler limited to cognee's own database cannot open. A dataset that never
    staged through dlt has no staging database, and for it that connection is never
    opened: the entry would otherwise fail there, and a failed entry stops the dataset's
    writes.
    """
    from sqlalchemy import text

    from cognee.infrastructure.databases.relational import get_relational_engine

    async with get_relational_engine().engine.connect() as connection:
        return bool(
            await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": db_name}
            )
        )


def _staging_dataset_names(safe_name: str) -> list[str]:
    """The dataset as staged and as dlt normalizes it."""
    datasets = {safe_name}
    try:
        from dlt.common.normalizers.naming.snake_case import NamingConvention
    except ImportError:
        pass  # without dlt the name it would normalize to is not known
    else:
        datasets.add(NamingConvention().normalize_identifier(safe_name))
    return sorted(datasets)


def _staging_file_names(db_name: str, safe_name: str) -> list[str]:
    """The files of a SQLite staging database: the dataset files dlt attached to it, under
    the name as staged and as dlt normalizes it, then the database itself. Never by
    prefix, which would also match a dataset whose name starts with this one."""
    names = []
    for dataset in _staging_dataset_names(safe_name):
        names += [f"{db_name}__{dataset}", f"{db_name}__{dataset}_staging"]
    return [*names, db_name]


async def _staging_exists(relational_config: Any, db_name: str, safe_name: str) -> bool:
    """Whether any of a staging database is there: a database on Postgres, a file on SQLite."""
    if relational_config.db_provider == "postgres":
        return await _staging_database_exists(db_name)
    if relational_config.db_provider == "sqlite":
        return any(
            Path(relational_config.db_path, name).is_file()
            for name in _staging_file_names(db_name, safe_name)
        )
    return False


async def _has_staged_under_id(relational_config: Any, id_keyed_db_name: str) -> bool:
    """Whether the dataset already has an id-keyed staging database. On SQLite that is the
    database's own file, not a dataset file: a hand-over renames the database last, so one
    that stopped half way does not count as done."""
    if relational_config.db_provider == "postgres":
        return await _staging_database_exists(id_keyed_db_name)
    return Path(relational_config.db_path, id_keyed_db_name).is_file()


def _delete_staging_files(staging_dir: str, db_name: str, safe_name: str) -> list[str]:
    """Remove a SQLite staging database and the dataset files dlt attached to it, each
    with what SQLite keeps beside it. The names removed."""
    deleted = []
    for name in _staging_file_names(db_name, safe_name):
        for suffix in ("", *_SQLITE_SIDE_FILES):
            path = Path(staging_dir, f"{name}{suffix}")
            if path.is_file():
                path.unlink()
                deleted.append(path.name)
    return deleted


def _settle_sqlite_file(path: Path) -> None:
    """Fold what SQLite keeps beside a database file into the file, so that the file alone
    holds its rows and can be renamed.

    The last connection to close does that and removes the side files. A process that
    was killed leaves them, and so does one that still has the database open: renamed
    without them, the database would lose the rows only they hold. Opening and reading
    the database applies a cut-off write's journal, the checkpoint writes the log into
    the file, and closing removes both. Side files that are still there afterwards mean
    another connection is open, and the file is not renamed under it.
    """
    connection = sqlite3.connect(path)
    try:
        connection.execute("SELECT count(*) FROM sqlite_master").fetchall()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    finally:
        connection.close()
    left = [
        f"{path.name}{suffix}" for suffix in _SQLITE_SIDE_FILES if Path(f"{path}{suffix}").exists()
    ]
    if left:
        raise RuntimeError(
            f"The dlt staging file '{path.name}' is in use and cannot be renamed: SQLite "
            f"still keeps {', '.join(left)} beside it."
        )


def _rename_staging_files(staging_dir: str, db_name: str, new_db_name: str, safe_name: str) -> None:
    """Rename a SQLite staging database and its dataset files to ``new_db_name``.

    The dataset files go first and the database last: while the database has its old
    name the staging counts as not handed over, so a rename that stopped half way is
    taken up again by the next run.
    """
    for name in _staging_file_names(db_name, safe_name):
        source = Path(staging_dir, name)
        if not source.is_file():
            continue
        target = Path(staging_dir, f"{new_db_name}{name.removeprefix(db_name)}")
        if target.exists():
            raise FileExistsError(
                f"Cannot rename the dlt staging file '{name}': '{target.name}' already exists."
            )
        _settle_sqlite_file(source)
        source.rename(target)


def _decode_state(stored: str) -> dict:
    """A pipeline state as dlt stores it: base64 of zlib-compressed JSON, or the JSON
    itself, which dlt still reads."""
    try:
        stored = zlib.decompress(base64.b64decode(stored, validate=True)).decode()
    except binascii.Error:
        pass
    return json.loads(stored)


def _encode_state(state: dict) -> str:
    return base64.b64encode(zlib.compress(json.dumps(state).encode(), level=9)).decode("ascii")


def _proven_scope(state: dict, pipeline_name: str, dataset_name: str) -> str | None:
    """The scope a pipeline named after ``dataset_name`` was given, or None.

    A pipeline's name is a hash of its dataset and scope, and the scope is stored
    nowhere. A connector scopes a pipeline by its resource, and the state names the
    sources and resources it keeps a cursor for: the one whose hash is the pipeline's
    name is its scope.
    """
    names = set()
    for source_name, source in (state.get("sources") or {}).items():
        names.add(source_name)
        names.update((source or {}).get("resources") or ())
    for name in sorted(names):
        if _frozen_pipeline_name(dataset_name, name) == pipeline_name:
            return name
    return None


async def _rename_pipeline_states(
    engine: Any, table: str, dataset_name: str, dataset_id: UUID
) -> list[str]:
    """In one staging dataset's state table, rename the states of the pipelines named
    after ``dataset_name`` to their id-keyed names. The old names of those renamed.

    dlt restores a pipeline's state from this table by the pipeline's name, and refuses a
    state that names another pipeline, so the name is changed on the row and in the state.
    Every row of a pipeline is renamed, one at a time: a state can be large. A pipeline
    whose scope its states do not prove keeps its name, and its source starts from the
    beginning; nothing of it is lost, its rows stay staged. The pipeline of sources
    without a scope has the same name in every dataset, and is restored as it is.
    """
    from sqlalchemy import text

    # SQLite does not index _dlt_id. Rowid addresses each state directly.
    identity = "rowid" if engine.dialect.name == "sqlite" else "_dlt_id"
    renamed = []
    async with engine.begin() as connection:
        pipeline_names = await connection.scalars(
            text(f"SELECT DISTINCT pipeline_name FROM {table}")
        )
        for pipeline_name in sorted(pipeline_names.all()):
            if (
                not pipeline_name.startswith(_FROZEN_PIPELINE_PREFIX)
                or pipeline_name == _FROZEN_UNSCOPED_PIPELINE
            ):
                continue
            row_ids = (
                await connection.scalars(
                    text(f"SELECT {identity} FROM {table} WHERE pipeline_name = :name"),
                    {"name": pipeline_name},
                )
            ).all()

            async def state_of(row_id: str | int) -> dict:
                stored = await connection.scalar(
                    text(f"SELECT state FROM {table} WHERE {identity} = :id"), {"id": row_id}
                )
                return await asyncio.to_thread(_decode_state, stored)

            scope = None
            for row_id in row_ids:
                scope = _proven_scope(await state_of(row_id), pipeline_name, dataset_name)
                if scope is not None:
                    break
            if scope is None:
                continue
            new_name = _frozen_pipeline_name(str(dataset_id), scope)
            for row_id in row_ids:
                state = {**await state_of(row_id), "pipeline_name": new_name}
                await connection.execute(
                    text(
                        f"UPDATE {table} SET pipeline_name = :name, state = :state "
                        f"WHERE {identity} = :id"
                    ),
                    {
                        "name": new_name,
                        "state": await asyncio.to_thread(_encode_state, state),
                        "id": row_id,
                    },
                )
            renamed.append(pipeline_name)
    return renamed


async def _rename_pipeline_states_in_staging(
    relational_config: Any, db_name: str, safe_name: str, dataset_name: str, dataset_id: UUID
) -> list[str]:
    """Rename the pipeline states in every dlt dataset of the staging database ``db_name``."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    renamed = []
    if relational_config.db_provider == "postgres":
        from cognee.infrastructure.databases.postgres.admin import create_pg_database_engine

        engine = create_pg_database_engine(
            db_name,
            relational_config.db_host,
            relational_config.db_port,
            relational_config.db_username,
            relational_config.db_password,
        )
        try:
            async with engine.connect() as connection:
                # A dlt dataset is a schema, and each keeps a state table of its own.
                schemas = await connection.scalars(
                    text(
                        "SELECT table_schema FROM information_schema.tables "
                        "WHERE table_name = :table"
                    ),
                    {"table": _FROZEN_STATE_TABLE},
                )
                schemas = sorted(schemas.all())
            for schema in schemas:
                quoted_schema = schema.replace('"', '""')
                renamed += await _rename_pipeline_states(
                    engine, f'"{quoted_schema}"."{_FROZEN_STATE_TABLE}"', dataset_name, dataset_id
                )
        finally:
            await engine.dispose()
        return renamed

    # On SQLite a dlt dataset is a file attached to the database.
    for name in _staging_file_names(db_name, safe_name)[:-1]:
        path = Path(relational_config.db_path, name)
        if not path.is_file():
            continue
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
        try:
            async with engine.connect() as connection:
                has_states = await connection.scalar(
                    text("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = :table"),
                    {"table": _FROZEN_STATE_TABLE},
                )
            if has_states:
                renamed += await _rename_pipeline_states(
                    engine, _FROZEN_STATE_TABLE, dataset_name, dataset_id
                )
        finally:
            await engine.dispose()
    return renamed


async def _hand_over_staging(
    relational_config: Any, db_name: str, safe_name: str, dataset_name: str, dataset_id: UUID
) -> list[str]:
    """Make the name-keyed staging ``db_name`` the id-keyed staging of ``dataset_id``.

    The states are renamed while the staging still has its old name, and the staging is
    renamed last: a run that failed in between finds the name-keyed staging again and
    takes it from there, the states it already renamed left as they are. What was done.
    """
    new_db_name = f"{_FROZEN_STAGING_DB_PREFIX}{dataset_id.hex}"
    pipelines = await _rename_pipeline_states_in_staging(
        relational_config, db_name, safe_name, dataset_name, dataset_id
    )
    if relational_config.db_provider == "postgres":
        from cognee.infrastructure.databases.postgres.admin import rename_pg_database

        await rename_pg_database(
            db_name=db_name,
            new_name=new_db_name,
            host=relational_config.db_host,
            port=relational_config.db_port,
            username=relational_config.db_username,
            password=relational_config.db_password,
        )
    else:
        await asyncio.to_thread(
            _rename_staging_files, relational_config.db_path, db_name, new_db_name, safe_name
        )
    return [f"{db_name} renamed to {new_db_name}", *(f"state of {name}" for name in pipelines)]


async def _delete_staging(relational_config: Any, db_name: str, safe_name: str) -> list[str]:
    """Delete the name-keyed staging ``db_name``. The names deleted."""
    if relational_config.db_provider == "postgres":
        from cognee.infrastructure.databases.postgres.admin import drop_pg_database_if_exists

        await drop_pg_database_if_exists(
            db_name=db_name,
            host=relational_config.db_host,
            port=relational_config.db_port,
            username=relational_config.db_username,
            password=relational_config.db_password,
        )
        return [db_name]
    return await asyncio.to_thread(
        _delete_staging_files, relational_config.db_path, db_name, safe_name
    )


def _delete_pipeline_dirs(safe_name: str) -> list[str]:
    """Remove the pipeline directories that loaded into the name-keyed staging of
    ``safe_name``; their names.

    Such a pipeline's state names the dataset and no id-keyed staging database: the
    destination has been named after the staging database only since staging is keyed by
    id. A pipeline that has loaded since then is in use and is kept.
    """
    try:
        from dlt.common.pipeline import get_dlt_pipelines_dir
    except ImportError:
        return []  # dlt is not installed, so there is no pipelines directory to resolve

    from cognee.tasks.ingestion.dlt_utils import apply_dlt_runtime_defaults

    apply_dlt_runtime_defaults()
    deleted = []
    for pipeline_dir in sorted(Path(get_dlt_pipelines_dir()).glob(_FROZEN_PIPELINE_DIRS)):
        try:
            state = json.loads((pipeline_dir / "state.json").read_text())
        except (ValueError, OSError):
            continue  # dlt writes its state atomically: this is not a pipeline's directory
        if not isinstance(state, dict) or state.get("dataset_name") != safe_name:
            continue
        if _FROZEN_ID_KEYED_STAGING.fullmatch(state.get("destination_name") or ""):
            continue
        shutil.rmtree(pipeline_dir)
        deleted.append(pipeline_dir.name)
    return deleted


async def migrate(context: MigrationContext) -> None:
    from cognee.infrastructure.databases.relational import get_relational_config

    relational_config = get_relational_config()
    own = await _datasets(context.dataset_id)
    # Read only for a name that has staging: most datasets never staged through dlt.
    every_dataset = own if context.dataset_id is None else None
    safe_names = {_frozen_safe_ident(name) for _, name in own}
    for safe_name in sorted(name for name in safe_names if name is not None):
        if _FROZEN_ID_KEYED_NAME.fullmatch(safe_name):
            continue
        db_name = f"{_FROZEN_STAGING_DB_PREFIX}{safe_name}"
        remove_superseded = False
        if await _staging_exists(relational_config, db_name, safe_name):
            if every_dataset is None:
                every_dataset = await _datasets(None)
            sharing = {
                dataset_id: name
                for dataset_id, name in every_dataset
                if _frozen_safe_ident(name) == safe_name
            }
            claims = await _staging_claims(list(sharing))
            if not claims:
                logger.warning(
                    "No dataset claims %s. Leaving the staging and pipelines in place.", db_name
                )
                continue
            # The runner visits every dataset independently. A plain-text namesake
            # must neither move nor clean up the owner's staging, in either order.
            if context.dataset_id is not None and context.dataset_id not in claims:
                continue
            if len(claims) != 1:
                raise RuntimeError(
                    f"Multiple datasets claim {db_name}. Staging was left in place. "
                    "Resolve ownership before retrying cognee-cli upgrade."
                )
            dataset_id, claim = next(iter(claims.items()))
            id_keyed = f"{_FROZEN_STAGING_DB_PREFIX}{dataset_id.hex}"
            remove_superseded = await _has_staged_under_id(relational_config, id_keyed)
            if not remove_superseded:
                await _verify_staging(relational_config, db_name, safe_name, dataset_id, claim)
                handed_over = await _hand_over_staging(
                    relational_config, db_name, safe_name, sharing[dataset_id], dataset_id
                )
                logger.info(
                    "Handed the dlt staging written under the dataset name '%s' over to "
                    "the dataset's id: %s",
                    safe_name,
                    ", ".join(handed_over),
                )
        deleted = []
        try:
            if remove_superseded:
                deleted += await _delete_staging(relational_config, db_name, safe_name)
            deleted += await asyncio.to_thread(_delete_pipeline_dirs, safe_name)
        except Exception:
            # Leftovers nothing reads: not a reason to fail the entry (module docstring).
            logger.warning(
                "Could not delete all of the dlt staging written under the dataset name '%s'; "
                "it is left in place and nothing reads it. Deleted before the failure: %s",
                safe_name,
                ", ".join(deleted) or "nothing",
                exc_info=True,
            )
            continue
        if deleted:
            logger.info(
                "Deleted the dlt staging written under the dataset name '%s': %s",
                safe_name,
                ", ".join(deleted),
            )


async def downgrade(context: MigrationContext) -> None:
    """Nothing to restore: see the module docstring."""
