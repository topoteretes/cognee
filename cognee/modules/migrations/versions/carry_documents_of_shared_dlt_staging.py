"""Carry the documents of the datasets that shared name-keyed dlt staging.

``drop_name_keyed_dlt_staging`` hands name-keyed staging to the one dataset of its name that
imported through dlt. When several did, the staging stays in place and each of them stages
from the beginning under its id. A document sync forgets a stored document whose row is not
staged, so the first partial sync of such a dataset (the one new message of a real-time
source, a windowed backfill, a run cut short) would forget every document it did not stage
again.

For each dataset that imported into name-keyed staging that is still in place, this records
the documents it holds (the table and external id cognee wrote into their system metadata) in
``_cognee_carried_documents`` of its id-keyed staging: on PostgreSQL in the ``public`` schema
of the staging database, created here when missing, on SQLite in the database file dlt
attaches its datasets to. Not next to ``_cognee_document_loads``, in dlt's dataset: dlt
normalizes that name its own way, and only dlt's first run there makes it. A sync never
forgets a carried document for being missing from staging, and tracks it as usual once its
row is staged again or a replace load stages its whole table
(``resolve_dlt_sources._sync_document_source``).

Name-keyed staging outlives that entry only when it was not handed over: the one dataset
that received it carries nothing, since its staging moved to its id. Owners are not counted
again: a namesake deleted since that entry ran does not hand the staging to the one left.
A table the dataset staged under its id since carries nothing either: its syncs compare that
table with its staged rows, and what it holds now is what they kept. A dataset with no dlt
records carries nothing.

A run adds to what an earlier run recorded and never removes it: once the dataset staged a
table, a carried document of that table that is not staged again could not be told from one
deleted at its source. For the same reason ``downgrade`` keeps the record; the releases
before this one do not read it. A failure fails the entry, which blocks the dataset's writes
until a later run records the documents: a sync before that could forget them.
"""

import asyncio
import contextlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import JSON, String, Uuid, column, select, table, text

from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.carry_documents_of_shared_dlt_staging")

_FROZEN_STAGING_DB_PREFIX = "dlt_database_"
_FROZEN_ID_KEYED_NAME = re.compile(r"[0-9a-f]{32}")
_FROZEN_SAFE_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")
# How the manifest of a database or CSV import is marked. Every other record imported
# through dlt names the staged table it was read from.
_FROZEN_MANIFEST_SOURCE = "dlt_source"
# The longest name Postgres gives a database.
_POSTGRES_MAX_NAME_LENGTH = 63
# Where the sync reads carried documents (ingest_dlt_source.CARRIED_DOCUMENTS_TABLE).
_FROZEN_CARRIED_TABLE = "_cognee_carried_documents"
_FROZEN_CARRIED_SCHEMA = "public"
# The dataset dlt stages a merge in, next to the one it merges into: its tables say
# nothing about what the dataset holds.
_FROZEN_DLT_STAGING_SUFFIX = "_staging"

_frozen_datasets = table("datasets", column("id", Uuid), column("name", String))
_frozen_data = table("data", column("dataset_id", Uuid), column("system_metadata", JSON))


def _frozen_safe_ident(dataset_name: str) -> str | None:
    """The dlt dataset name the releases before 1.6.13 staged a dataset under; None for a
    name they refused to stage."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", dataset_name).strip("_").lower()
    name = "".join(ch if ch in _FROZEN_SAFE_IDENT_CHARS else "_" for ch in name)
    if not name:
        return None
    if name[0].isdigit() or name == "pg" or name.startswith("pg_") or name == "information_schema":
        name = f"d_{name}"
    return name[:63]


def _system_metadata(stored: Any) -> dict | None:
    """A Data row's system metadata, read as JSON; None when it is not an object. A value
    stored as JSON text is decoded, as drop_name_keyed_dlt_staging decodes it when it
    decides who owns the staging."""
    if isinstance(stored, str):
        try:
            stored = json.loads(stored)
        except ValueError:
            return None
    return stored if isinstance(stored, dict) else None


async def _datasets(dataset_id: UUID | None) -> list[tuple[UUID, str]]:
    """The id and name of the dataset ``dataset_id``; of every dataset for None."""
    from cognee.infrastructure.databases.relational import get_relational_engine

    query = select(_frozen_datasets.c.id, _frozen_datasets.c.name)
    if dataset_id is not None:
        query = query.where(_frozen_datasets.c.id == dataset_id)
    async with get_relational_engine().get_async_session() as session:
        return [(row.id, row.name) for row in await session.execute(query)]


async def _dlt_owners(dataset_ids: list[UUID]) -> set[UUID]:
    """The datasets of ``dataset_ids`` that hold records imported through dlt.

    Read from system metadata, which only cognee writes: external metadata is the user's.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine

    owners: set[UUID] = set()
    statement = select(_frozen_data.c.dataset_id, _frozen_data.c.system_metadata).where(
        _frozen_data.c.dataset_id.in_(dataset_ids), _frozen_data.c.system_metadata.is_not(None)
    )
    async with get_relational_engine().get_async_session() as session:
        async for dataset_id, stored in await session.stream(statement):
            meta = _system_metadata(stored)
            if not meta or not meta.get("source"):
                continue
            if meta["source"] == _FROZEN_MANIFEST_SOURCE or meta.get("table_name"):
                owners.add(dataset_id)
    return owners


async def _documents(dataset_id: UUID) -> set[tuple[str, str, str]]:
    """The (source, table, external id) of every document the dataset holds from dlt."""
    from cognee.infrastructure.databases.relational import get_relational_engine

    documents: set[tuple[str, str, str]] = set()
    statement = select(_frozen_data.c.system_metadata).where(
        _frozen_data.c.dataset_id == dataset_id, _frozen_data.c.system_metadata.is_not(None)
    )
    async with get_relational_engine().get_async_session() as session:
        async for (stored,) in await session.stream(statement):
            meta = _system_metadata(stored)
            if not meta:
                continue
            source, table_name, external_id = (
                meta.get("source"),
                meta.get("table_name"),
                meta.get("external_id"),
            )
            if source and table_name and external_id:
                documents.add((source, table_name, str(external_id)))
    return documents


async def _pg_database_exists(db_name: str) -> bool:
    """Asked of the relational database cognee is already connected to, so a dataset with
    no staging opens no maintenance connection."""
    from cognee.infrastructure.databases.relational import get_relational_engine

    if len(db_name) > _POSTGRES_MAX_NAME_LENGTH:
        return False
    async with get_relational_engine().engine.connect() as connection:
        return bool(
            await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": db_name}
            )
        )


def _sqlite_name_keyed_files(db_name: str, safe_name: str) -> list[str]:
    """The files of a SQLite name-keyed staging database: the database and the dataset files
    dlt attached to it, under the name as staged and as dlt normalizes it."""
    datasets = {safe_name}
    try:
        from dlt.common.normalizers.naming.snake_case import NamingConvention
    except ImportError:
        pass  # without dlt the name it would normalize to is not known
    else:
        datasets.add(NamingConvention().normalize_identifier(safe_name))
    names = [db_name]
    for dataset in sorted(datasets):
        names += [f"{db_name}__{dataset}", f"{db_name}__{dataset}_staging"]
    return names


async def _name_keyed_staging_exists(relational_config: Any, safe_name: str) -> bool:
    db_name = f"{_FROZEN_STAGING_DB_PREFIX}{safe_name}"
    if relational_config.db_provider == "postgres":
        return await _pg_database_exists(db_name)
    if relational_config.db_provider == "sqlite":
        return any(
            Path(relational_config.db_path, name).is_file()
            for name in _sqlite_name_keyed_files(db_name, safe_name)
        )
    return False


def _sqlite_tables(paths: list[Path]) -> set[str]:
    tables: set[str] = set()
    for path in paths:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
            tables.update(
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            )
    return tables


async def _tables_staged_under_id(relational_config: Any, db_name: str) -> set[str]:
    """The tables dlt staged into the id-keyed staging ``db_name``, in any dataset but the
    one it stages merges in. This entry creates the database and its own table in it (in
    ``public`` on PostgreSQL), never a dlt dataset."""
    if relational_config.db_provider == "sqlite":
        # dlt attaches a file per dataset; the name ends in the dataset id, so the prefix
        # matches no other dataset's files.
        paths = [
            path
            for path in Path(relational_config.db_path).glob(f"{db_name}__*")
            if not path.name.endswith(("-wal", "-shm", "-journal", _FROZEN_DLT_STAGING_SUFFIX))
        ]
        return await asyncio.to_thread(_sqlite_tables, paths)
    if not await _pg_database_exists(db_name):
        return set()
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
            result = await connection.execute(
                text(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    "WHERE table_schema NOT IN ('public', 'information_schema', 'pg_catalog')"
                )
            )
            return {
                table_name
                for table_schema, table_name in result
                if not table_schema.endswith(_FROZEN_DLT_STAGING_SUFFIX)
            }
    finally:
        await engine.dispose()


def _carried_engine(relational_config: Any, db_name: str):
    """An engine on the id-keyed staging database; the caller disposes it."""
    if relational_config.db_provider == "sqlite":
        from sqlalchemy.ext.asyncio import create_async_engine

        return create_async_engine(
            f"sqlite+aiosqlite:///{Path(relational_config.db_path, db_name)}"
        )
    from cognee.infrastructure.databases.postgres.admin import create_pg_database_engine

    return create_pg_database_engine(
        db_name,
        relational_config.db_host,
        relational_config.db_port,
        relational_config.db_username,
        relational_config.db_password,
    )


def _carried_table(relational_config: Any) -> str:
    if relational_config.db_provider == "sqlite":
        return f'"{_FROZEN_CARRIED_TABLE}"'
    return f'"{_FROZEN_CARRIED_SCHEMA}"."{_FROZEN_CARRIED_TABLE}"'


async def _record(
    relational_config: Any,
    db_name: str,
    dataset_id: UUID,
    documents: set[tuple[str, str, str]],
) -> None:
    """Add the dataset's carried documents to its id-keyed staging, keeping any an earlier
    run recorded (module docstring)."""
    if relational_config.db_provider == "postgres":
        from cognee.infrastructure.databases.postgres.admin import (
            create_pg_database_if_not_exists,
        )

        await create_pg_database_if_not_exists(
            db_name=db_name,
            host=relational_config.db_host,
            port=relational_config.db_port,
            username=relational_config.db_username,
            password=relational_config.db_password,
        )
    carried = _carried_table(relational_config)
    engine = _carried_engine(relational_config, db_name)
    try:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS {carried} (dataset_id VARCHAR NOT NULL, "
                    "source VARCHAR NOT NULL, table_name VARCHAR NOT NULL, "
                    "external_id VARCHAR NOT NULL, "
                    "PRIMARY KEY (dataset_id, source, table_name, external_id))"
                )
            )
            await connection.execute(
                text(
                    f"INSERT INTO {carried} (dataset_id, source, table_name, external_id) "
                    "VALUES (:dataset, :source, :table_name, :external_id) "
                    "ON CONFLICT DO NOTHING"
                ),
                [
                    {
                        "dataset": str(dataset_id),
                        "source": source,
                        "table_name": table_name,
                        "external_id": external_id,
                    }
                    for source, table_name, external_id in sorted(documents)
                ],
            )
    finally:
        await engine.dispose()


async def _carry(
    relational_config: Any,
    dataset_id: UUID,
    safe_name: str,
    every_dataset: list[tuple[UUID, str]],
) -> None:
    """Record the dataset's documents of the tables it has not staged under its id, when it
    imported into the name-keyed staging of ``safe_name`` (module docstring)."""
    sharing = [
        other for other, other_name in every_dataset if _frozen_safe_ident(other_name) == safe_name
    ]
    if dataset_id not in await _dlt_owners(sharing):
        return
    db_name = f"{_FROZEN_STAGING_DB_PREFIX}{dataset_id.hex}"
    staged_tables = await _tables_staged_under_id(relational_config, db_name)
    documents = {
        document for document in await _documents(dataset_id) if document[1] not in staged_tables
    }
    if not documents:
        return
    await _record(relational_config, db_name, dataset_id, documents)
    logger.info(
        "Dataset %s imported into dlt staging of its name that it did not receive: its %d "
        "document(s) are carried until a sync stages them again.",
        dataset_id,
        len(documents),
    )


async def migrate(context: MigrationContext) -> None:
    from cognee.infrastructure.databases.relational import get_relational_config

    relational_config = get_relational_config()
    if relational_config.db_provider not in ("postgres", "sqlite"):
        return
    own = await _datasets(context.dataset_id)
    every_dataset = own if context.dataset_id is None else None
    for dataset_id, name in own:
        safe_name = _frozen_safe_ident(name)
        # A name spelled like a dataset id is also the name of an id-keyed staging database:
        # drop_name_keyed_dlt_staging leaves it alone, and so does this.
        if safe_name is None or _FROZEN_ID_KEYED_NAME.fullmatch(safe_name):
            continue
        if not await _name_keyed_staging_exists(relational_config, safe_name):
            continue
        if every_dataset is None:
            # Read only for a name that has staging: most datasets never staged through dlt.
            every_dataset = await _datasets(None)
        await _carry(relational_config, dataset_id, safe_name, every_dataset)


async def downgrade(context: MigrationContext) -> None:
    """Keep the carried documents: the releases before this one do not read them, and a
    later run could not record again those of a table staged since (module docstring)."""
