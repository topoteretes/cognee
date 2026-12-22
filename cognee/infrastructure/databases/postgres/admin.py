"""Postgres admin operations against the cluster's 'postgres' maintenance database.

These helpers handle the boilerplate of opening an AUTOCOMMIT connection to the
admin DB, running a CREATE/DROP DATABASE statement, and disposing of the
maintenance engine. Callers supply connection credentials directly; this module
is intentionally agnostic about which subsystem (graph, vector, dlt) the
credentials came from.
"""

import json
import logging
import os
import re
from uuid import UUID

from sqlalchemy import URL, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.schema import DDLElement

from cognee.infrastructure.databases.exceptions.exceptions import (
    DatasetDatabaseLimitError,
    DatasetStorageMissingError,
)
from cognee.infrastructure.databases.postgres.deadlock import iter_error_chain

logger = logging.getLogger(__name__)

_MAINTENANCE_DB_NAME = "postgres"
_INVALID_CATALOG_NAME_SQLSTATE = "3D000"
_confirmed_databases: set[tuple[str, int, str]] = set()

# Advisory locks that make the create helpers atomic across every process in
# the cluster: a fixed namespace hash plus the hash of the resource being
# provisioned. Session-level for CREATE DATABASE, which cannot run inside a
# transaction; transaction-level for schema DDL, released with the transaction.
_ACQUIRE_PROVISIONING_LOCK = (
    "SELECT pg_advisory_lock(hashtext('cognee_provisioning'), hashtext(:key))"
)
_RELEASE_PROVISIONING_LOCK = (
    "SELECT pg_advisory_unlock(hashtext('cognee_provisioning'), hashtext(:key))"
)
_ACQUIRE_PROVISIONING_XACT_LOCK = (
    "SELECT pg_advisory_xact_lock(hashtext('cognee_provisioning'), hashtext(:key))"
)
# Ends the sessions connected to a database that this role may signal: DROP DATABASE and
# ALTER DATABASE ... RENAME both refuse a database another session is connected to.
_TERMINATE_PERMITTED_SESSIONS = (
    "SELECT pg_terminate_backend(pid) "
    "FROM pg_stat_activity AS activity "
    "JOIN pg_roles AS target_role ON target_role.oid = activity.usesysid "
    "WHERE datname = :db AND pid <> pg_backend_pid() "
    "AND (current_setting('is_superuser')::boolean OR "
    "(NOT target_role.rolsuper AND "
    "(pg_has_role(activity.usesysid, 'USAGE') OR "
    "pg_has_role('pg_signal_backend', 'USAGE'))))"
)
# Dataset databases are named after dataset UUIDs (hyphens, leading digits), so
# this is looser than an unquoted Postgres identifier; the compiled DDL below
# always quotes the name via compiler.preparer.quote, which is what actually
# prevents injection. The regex still rejects quotes, whitespace, and other
# metacharacters as defense in depth, and enforces the 63-byte name limit.
_POSTGRES_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_$-]{0,62}$")


def _validate_database_identifier(db_name: str) -> str:
    if not _POSTGRES_IDENTIFIER_RE.fullmatch(db_name):
        raise ValueError("Invalid Postgres database name")
    return db_name


class CreateDatabase(DDLElement):
    def __init__(self, db_name: str) -> None:
        self.db_name = _validate_database_identifier(db_name)


class DropDatabaseIfExists(DDLElement):
    def __init__(self, db_name: str) -> None:
        self.db_name = _validate_database_identifier(db_name)


class RenameDatabase(DDLElement):
    def __init__(self, db_name: str, new_name: str) -> None:
        self.db_name = _validate_database_identifier(db_name)
        self.new_name = _validate_database_identifier(new_name)


@compiles(CreateDatabase)
def _compile_create_database(element: CreateDatabase, compiler, **kwargs) -> str:
    return "CREATE DATABASE " + compiler.preparer.quote(element.db_name)


@compiles(DropDatabaseIfExists)
def _compile_drop_database_if_exists(element: DropDatabaseIfExists, compiler, **kwargs) -> str:
    return "DROP DATABASE IF EXISTS " + compiler.preparer.quote(element.db_name)


@compiles(RenameDatabase)
def _compile_rename_database(element: RenameDatabase, compiler, **kwargs) -> str:
    quote = compiler.preparer.quote
    return f"ALTER DATABASE {quote(element.db_name)} RENAME TO {quote(element.new_name)}"


def dataset_schema_name(dataset_id: UUID | str) -> str:
    """Postgres schema name used to isolate a dataset in shared-database mode.

    Returns ``ds_<dataset_id_hex>`` — a valid, lower-case Postgres identifier
    (``ds_`` + 32 hex chars = 35 chars, well under the 63-char limit). The
    leading ``ds_`` keeps the name a valid identifier even though a raw UUID
    starts with a digit, and namespaces these schemas so they never collide
    with ``public`` or cognee's relational tables.
    """
    raw = dataset_id.hex if isinstance(dataset_id, UUID) else str(dataset_id).replace("-", "")
    return f"ds_{raw}"


def _admin_connect_args() -> dict:
    """SSL/connect args for the maintenance engine, from DATABASE_CONNECT_ARGS.

    Managed Postgres (e.g. Neon, RDS) requires SSL,
    but asyncpg uses ``ssl`` not ``sslmode``. Returns {} for in-cluster Postgres
    (env unset) so this stays a no-op there.
    """
    raw = os.environ.get("DATABASE_CONNECT_ARGS")
    if not raw:
        return {}
    try:
        args = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    out = {}
    if args.get("ssl") is not None:
        out["ssl"] = args["ssl"]
    elif args.get("sslmode") is not None:  # map libpq sslmode -> asyncpg ssl
        out["ssl"] = args["sslmode"]
    return out


def _direct_host(host: str) -> str:
    """CREATE/DROP DATABASE can't run through Neon's PgBouncer pooler — use the
    direct endpoint. No-op for non-Neon hosts."""
    return host.replace("-pooler.", ".") if host and "-pooler." in host else host


def _build_maintenance_url(host: str, port: int | str, username: str, password: str) -> URL:
    return URL.create(
        "postgresql+asyncpg",
        username=username,
        password=password,
        host=_direct_host(host),
        port=int(port),
        database=_MAINTENANCE_DB_NAME,
    )


def _build_db_url(db_name: str, host: str, port: int | str, username: str, password: str) -> URL:
    """Connection URL to a specific (already existing) database.

    Unlike ``_build_maintenance_url`` this targets ``db_name`` directly, since
    schema DDL (CREATE/DROP SCHEMA) runs inside the target database rather than
    against the cluster's maintenance database.
    """
    return URL.create(
        "postgresql+asyncpg",
        username=username,
        password=password,
        host=_direct_host(host),
        port=int(port),
        database=db_name,
    )


async def lock_provisioning(connection: AsyncConnection, key: str) -> None:
    """Serialize the provisioning of ``key`` for the rest of this transaction.

    Take it before DDL that checks and then creates (``CREATE SCHEMA`` or ``CREATE
    EXTENSION IF NOT EXISTS``, ``create_all(checkfirst=True)``): the check is not
    race-free. Needs an open transaction: an AUTOCOMMIT connection releases the lock
    at once. Advisory locks are per database, so it serializes the callers connected
    to the same database.
    """
    await connection.execute(text(_ACQUIRE_PROVISIONING_XACT_LOCK), {"key": key})


async def create_pg_schema_if_not_exists(
    db_name: str,
    schema: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
    with_vector_extension: bool = False,
) -> None:
    """Create a Postgres schema inside ``db_name`` if it does not already exist.

    Used by the shared-database dataset handlers, which isolate each dataset in
    its own schema (``ds_<dataset_id>``) inside one shared database instead of
    provisioning a whole database per dataset. When ``with_vector_extension`` is
    set the pgvector extension is ensured in the database (it installs into the
    database's ``public`` schema and is reachable from any schema via the
    search path).

    Safe to call concurrently: IF NOT EXISTS is not race-free in Postgres (two
    transactions that both pass the check collide on the catalog's unique
    index), so creators are serialized on an advisory lock keyed by the shared
    database, which also covers the extension.
    """
    engine = create_async_engine(
        _build_db_url(db_name, host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        async with engine.begin() as connection:
            await lock_provisioning(connection, db_name)
            if with_vector_extension:
                await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}";'))
    finally:
        await engine.dispose()


async def drop_pg_schema_tables(engine: AsyncEngine, schema: str) -> None:
    """Drop every table of ``schema``, one transaction per table.

    A drop locks the table, its indexes and its TOAST table until its transaction ends,
    and a pgvector collection of 16 partitions is 83 such relations. Dropped in one
    transaction, a dataset's collections can exceed Postgres' lock table
    (``max_locks_per_transaction`` times ``max_connections``, 6,400 by default): 100
    collections of 16 partitions failed with "out of shared memory", where 60 passed.
    A partitioned table goes with its partitions, so only the parent is named.

    The drop is no longer one atomic step: a failure leaves the tables it had not
    reached, and running it again drops those.
    """
    async with engine.connect() as connection:
        tables = (
            (
                await connection.execute(
                    text(
                        "SELECT c.relname FROM pg_class c "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = :schema AND c.relkind IN ('r', 'p') "
                        "AND NOT c.relispartition"
                    ),
                    {"schema": schema},
                )
            )
            .scalars()
            .all()
        )
    for table in tables:
        async with engine.begin() as connection:
            await connection.execute(text(f'DROP TABLE IF EXISTS "{schema}"."{table}" CASCADE'))


async def drop_pg_schema_if_exists(
    db_name: str,
    schema: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
) -> None:
    """Drop a dataset schema (and everything in it) from ``db_name``.

    The schema's tables are dropped first, one transaction each (see
    ``drop_pg_schema_tables``); ``DROP SCHEMA ... CASCADE`` then removes the schema and
    whatever else the dataset created in it. This is the shared-database handlers'
    cleanup, as ``drop_pg_database_if_exists`` is the database-per-dataset mode's.
    """
    engine = create_async_engine(
        _build_db_url(db_name, host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        await drop_pg_schema_tables(engine, schema)
        async with engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE;'))
    finally:
        await engine.dispose()


async def ensure_pg_database_exists(
    db_name: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
    *,
    use_cache: bool = True,
) -> None:
    """Confirm registered storage without recreating it or acquiring a DDL lock.

    Successful checks are memoized per process and invalidated by Cognee's drop
    helper. This is a provisioning preflight, not continuous drift detection:
    later external deletion is reported by the normal store connection path.
    Missing storage and connection failures are never cached. Deletion uses
    ``use_cache=False`` to detect storage removed outside this process.
    """
    key = (_direct_host(host), int(port), db_name)
    if use_cache and key in _confirmed_databases:
        return
    _confirmed_databases.discard(key)
    engine = create_async_engine(
        _build_maintenance_url(host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :db"), {"db": db_name}
            )
            if not result.scalar():
                raise DatasetStorageMissingError()
        _confirmed_databases.add(key)
    finally:
        await engine.dispose()


async def _database_accepts_connection(
    db_name: str, host: str, port: int | str, username: str, password: str
) -> bool:
    """Return False only when PostgreSQL reports a missing database."""
    if not db_name:
        raise ValueError("Invalid Postgres database name")
    # Existing names can contain characters such as dots. Only DDL needs our
    # identifier restrictions, which CreateDatabase enforces before creation.
    engine = create_async_engine(
        _build_db_url(db_name, host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        connection = await engine.connect()
    except Exception as error:
        # Initial connections can raise a raw asyncpg error before SQLAlchemy wraps it.
        if any(
            getattr(cause, "sqlstate", None) == _INVALID_CATALOG_NAME_SQLSTATE
            for cause in iter_error_chain(error)
        ):
            return False
        raise
    else:
        await connection.close()
        return True
    finally:
        await engine.dispose()


async def create_pg_database_if_not_exists(
    db_name: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
) -> bool:
    """Create a Postgres database if it does not already exist.

    Connect to the target first so its owner can use an existing database
    without CONNECT on the maintenance database. Only SQLSTATE 3D000 (missing
    database) triggers provisioning. Other connection errors propagate.

    On the maintenance database, a session-level advisory lock serializes the
    existence check and ``CREATE DATABASE`` in AUTOCOMMIT mode. Concurrent
    callers create the database once, even if several found it missing.

    Returns:
        True if the database was created, False if it already existed.
    """
    if await _database_accepts_connection(db_name, host, port, username, password):
        return False
    engine = create_async_engine(
        _build_maintenance_url(host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        connection = await engine.connect()
        try:
            connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
            await connection.execute(text(_ACQUIRE_PROVISIONING_LOCK), {"key": db_name})
            try:
                result = await connection.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :db"),
                    {"db": db_name},
                )
                if result.scalar():
                    return False
                try:
                    await connection.execute(CreateDatabase(db_name))
                except DBAPIError as error:
                    # Neon's control-plane quota arrives through asyncpg as XX000
                    # (HTTP 422 embedded in its message), not a Postgres quota code.
                    # Match only this observed provider error; auth/network/SQL errors
                    # retain their original type and are never reported as capacity.
                    if "databases limit exceeded" in str(error.orig).lower():
                        logger.warning(
                            "Database provider refused CREATE DATABASE: database limit exceeded"
                        )
                        raise DatasetDatabaseLimitError() from error
                    raise
                return True
            finally:
                await connection.execute(text(_RELEASE_PROVISIONING_LOCK), {"key": db_name})
        finally:
            await connection.close()
    finally:
        await engine.dispose()


async def drop_pg_database_if_exists(
    db_name: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
) -> None:
    """Drop a Postgres database after terminating backends this role can signal.

    Connects to the cluster's 'postgres' maintenance database in AUTOCOMMIT
    mode, terminates permitted sessions connected to ``db_name``, then runs
    ``DROP DATABASE IF EXISTS``. Superusers can signal all roles; other callers
    need the target role's privileges or pg_signal_backend, and cannot signal
    superuser sessions. If an unpermitted session still uses the database, DROP
    must fail visibly so cleanup can be retried once that session closes.
    """
    _confirmed_databases.discard((_direct_host(host), int(port), db_name))
    engine = create_async_engine(
        _build_maintenance_url(host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        connection = await engine.connect()
        try:
            connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
            await connection.execute(text(_TERMINATE_PERMITTED_SESSIONS), {"db": db_name})
            await connection.execute(DropDatabaseIfExists(db_name))
        finally:
            await connection.close()
    finally:
        try:
            await engine.dispose()
        finally:
            # A concurrent check can repopulate this while DROP/close awaits.
            _confirmed_databases.discard((_direct_host(host), int(port), db_name))


async def rename_pg_database(
    db_name: str,
    new_name: str,
    host: str,
    port: int | str,
    username: str,
    password: str,
) -> None:
    """Rename a Postgres database after terminating backends this role can signal.

    Connects to the cluster's 'postgres' maintenance database in AUTOCOMMIT mode, like
    ``drop_pg_database_if_exists``, and runs ``ALTER DATABASE ... RENAME TO``. Postgres
    refuses the rename while a session is connected to ``db_name`` or when ``new_name``
    exists, and that error is raised: the database keeps its name.
    """
    for name in (db_name, new_name):
        _confirmed_databases.discard((_direct_host(host), int(port), name))
    engine = create_async_engine(
        _build_maintenance_url(host, port, username, password),
        connect_args=_admin_connect_args(),
    )
    try:
        connection = await engine.connect()
        try:
            connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
            await connection.execute(text(_TERMINATE_PERMITTED_SESSIONS), {"db": db_name})
            await connection.execute(RenameDatabase(db_name, new_name))
        finally:
            await connection.close()
    finally:
        await engine.dispose()


def create_pg_database_engine(
    db_name: str, host: str, port: int | str, username: str, password: str
) -> AsyncEngine:
    """An engine on the existing database ``db_name``, reached like the maintenance
    database is (direct endpoint, ``DATABASE_CONNECT_ARGS``). The caller disposes it."""
    return create_async_engine(
        _build_db_url(db_name, host, port, username, password),
        connect_args=_admin_connect_args(),
    )
