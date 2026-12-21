import asyncio
import contextvars
import dataclasses
import hashlib
import json
import os
import re
import threading
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from sqlalchemy import URL, bindparam, inspect, select, text
from sqlalchemy.ext.asyncio import create_async_engine

from cognee.infrastructure.databases.postgres.admin import (
    create_pg_database_if_not_exists,
    drop_pg_database_if_exists,
)
from cognee.infrastructure.databases.relational.config import get_relational_config
from cognee.infrastructure.locks.loop_agnostic_lock import LoopAgnosticLock
from cognee.modules.data.models import Data
from cognee.modules.graph.methods.sanitize_relational_payload import sanitize_relational_payload
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.dlt_row_data import DltRowData, DltRows
from cognee.tasks.ingestion.dlt_utils import (
    BLANKED_CONTENT,
    CURSOR_TABLES_ATTR,
    DOCUMENT_COLUMN_HINTS,
    FORGET_TABLE_ATTR,
    KEYS_TABLE_PREFIX,
    NODE_SET_COLUMN,
    STRUCTURE_COLUMN,
    UNSCOPED_PIPELINE_NAME,
    apply_dlt_runtime_defaults,
    document_source_tag,
    pipeline_name_for_scope,
    pipeline_name_for_source,
    whole_source_tables,
)
from cognee.tasks.ingestion.exceptions.exceptions import (
    DLTIngestionError,
    InvalidDLTArgumentError,
    UnsupportedDBProviderError,
)
from cognee.tasks.ingestion.get_dlt_destination import get_dlt_destination

try:
    import dlt
except ImportError:
    dlt = None

logger = get_logger("ingest_dlt_source")

# dlt staging locks, one per pipeline and one per staging dataset. Loop-agnostic and
# module-level, so they outlive any single event loop. One entry per pipeline or dataset
# name this process staged, never evicted: a lock dropped while another run holds or waits
# for it would let a third run in.
_staging_locks: dict[str, LoopAgnosticLock] = {}
_staging_locks_mutex = threading.Lock()


def _staging_lock(key: str) -> LoopAgnosticLock:
    with _staging_locks_mutex:
        return _staging_locks.setdefault(key, LoopAgnosticLock())


@asynccontextmanager
async def _staging(pipeline_name: str, dlt_db_name: str) -> AsyncIterator[None]:
    """Exclusive use of one staging dataset and one dlt pipeline's working directory.

    A staging dataset is one database (``dlt_staging_db_name``) every pipeline of that
    dataset loads into, and that a drop removes. A pipeline's working directory is not
    safe for concurrent runs: normalize's package cleanup deletes folders under the other
    run's feet. Runs on other datasets and pipelines go on meanwhile, so a connector that
    waits on its provider (Slack's rate limits) holds up only its own dataset. Taken
    dataset first, then pipeline, by every caller: waiting for a busy dataset holds no
    pipeline, so a drop queued behind a run never keeps the pipeline every CSV and
    database source shares.
    """
    async with (
        _staging_lock(f"dataset:{dlt_db_name}"),
        _staging_lock(f"pipeline:{pipeline_name}"),
    ):
        yield


# The staging databases whose lock the current execution holds for a delete
# (``claim_dlt_staging``), so the delete's own ``drop_dlt_dataset`` does not meet it.
# Same pattern as ``held_datasets`` of the dataset lock.
_claimed_staging: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "claimed_dlt_staging", default=frozenset()
)


@asynccontextmanager
async def claim_dlt_staging(dataset_id: UUID) -> AsyncIterator[None]:
    """Hold the staging of dataset ``dataset_id`` for a delete, after any dlt run on it.

    A delete enters this before it removes anything and stays in it until the dataset is
    gone. A dlt run on the dataset holds the same lock, so the delete queues behind it, as
    it queues behind a pipeline run on the dataset; once in, no run can start on the
    staging the delete is about to drop.

    A run holds the lock for its whole walk, which a connector's provider can stretch to
    many minutes. The delete has removed nothing while it waits, so one that is cancelled
    meanwhile leaves the dataset whole. It needs no database context: a caller waits here
    before it takes a dataset queue slot, and after the dataset's lock, the order a CSV
    load takes the two in.

    Re-entrant per execution context, like ``dataset_lock``: ``drop_dlt_dataset`` under a
    delete that holds the claim runs in it.
    """
    db_name = dlt_staging_db_name(dataset_id)
    if db_name in _claimed_staging.get():
        yield
        return

    async with _staging_lock(f"dataset:{db_name}"):
        token = _claimed_staging.set(_claimed_staging.get() | {db_name})
        try:
            yield
        finally:
            _claimed_staging.reset(token)


# The threads dlt walks run on. A walk holds a thread for its whole length and bridges back
# to the event loop on every row (``extraction_checkpoint``), where the coroutine may need
# the loop's default executor (``getaddrinfo`` for a new Postgres connection). On the
# default executor, walks on enough datasets took every thread that coroutine needs and the
# process wedged; on threads of their own they never can. A walk works on one dataset, so
# the pool is as large as the number of datasets this process works on at once
# (``DATASET_QUEUE_MAX_CONCURRENT``). A walk waiting for a thread holds only its own
# dataset's and pipeline's staging locks, which nothing else but work on them needs.
_walk_pool: ThreadPoolExecutor | None = None
_walk_pool_mutex = threading.Lock()


def _walk_executor() -> ThreadPoolExecutor:
    global _walk_pool
    with _walk_pool_mutex:
        if _walk_pool is None:
            from cognee.infrastructure.databases.dataset_queue.queue import (
                get_dataset_queue_settings,
            )

            size = max(1, int(get_dataset_queue_settings().max_concurrent))
            _walk_pool = ThreadPoolExecutor(max_workers=size, thread_name_prefix="cognee-dlt-walk")
            logger.info("dlt walks run on a pool of %s threads", size)
        return _walk_pool


def reset_walk_pool() -> None:
    """Drop the walk pool, so the next walk builds one from the current settings. Walks in
    flight finish on the old pool."""
    global _walk_pool
    with _walk_pool_mutex:
        pool, _walk_pool = _walk_pool, None
    if pool is not None:
        pool.shutdown(wait=False)


async def _run_walk(pipeline, dlt_source, run_kwargs: dict) -> Any:
    """``pipeline.run`` on a walk thread, with the caller's context, as ``to_thread`` gives.

    A thread cannot be stopped, so a cancelled caller waits for a walk that already started
    before it lets the cancellation through: the staging locks around this call then live as
    long as the walk does, and no second run starts on its pipeline meanwhile. A walk still
    waiting for a thread is dropped at once.
    """
    context = contextvars.copy_context()
    walk = _walk_executor().submit(context.run, pipeline.run, dlt_source, **run_kwargs)
    try:
        return await asyncio.shield(asyncio.wrap_future(walk))
    except asyncio.CancelledError:
        if not walk.cancel():
            finished = asyncio.wrap_future(walk)
            while not walk.done():
                try:
                    await asyncio.wait({finished})
                except asyncio.CancelledError:
                    pass  # cancelled again: the walk still has to end first
        raise


# Marks a resource whose rows already pass through the NUL step, so staging it again does not
# add the step a second time.
_NUL_STRIPPED_ATTR = "cognee_nul_stripped"

# Strict identifier pattern — only allow alphanumerics, underscores, dots, and hyphens
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def strip_nul_from_rows(dlt_source) -> None:
    """Remove NUL characters from every row a document source yields, before dlt stages it.

    PostgreSQL rejects NUL in text, so one document with it fails the load of its whole dlt
    package, and every retry of that pending package. Every document connector emits the same
    row contract and is staged here, so the rule lives here once, and it is the one the graph
    and vector adapters use: the character is removed, not replaced.
    """
    resources = getattr(dlt_source, "resources", None)
    for resource in resources.values() if resources is not None else [dlt_source]:
        if not getattr(resource, _NUL_STRIPPED_ATTR, False):
            resource.add_map(sanitize_relational_payload)
            setattr(resource, _NUL_STRIPPED_ATTR, True)


VALID_WRITE_DISPOSITIONS = ("merge", "append", "replace")


_STAGING_DB_PREFIX = "dlt_database_"


def dlt_staging_db_name(dataset_id: UUID) -> str:
    """The staging database of one dataset: a Postgres database, or the SQLite file dlt
    attaches its ``__<dataset>`` and ``__<dataset>_staging`` files to.

    Keyed by the dataset id, never by its name: a name is unique only per owner, so two
    users' ``main_dataset`` would stage same-named tables in one database and each would
    read the other's rows back.
    """
    if not isinstance(dataset_id, UUID):
        raise InvalidDLTArgumentError(
            message="dlt ingestion needs the id (a UUID) of the dataset it stages for, "
            f"got {type(dataset_id).__name__}."
        )
    return f"{_STAGING_DB_PREFIX}{dataset_id.hex}"


def require_valid_write_disposition(write_disposition) -> None:
    if write_disposition not in VALID_WRITE_DISPOSITIONS:
        raise InvalidDLTArgumentError(
            message=f"Invalid write_disposition '{write_disposition}'. "
            f"Must be one of: {VALID_WRITE_DISPOSITIONS}"
        )


async def ingest_dlt_source(
    dlt_source,
    dataset_name: str,
    dataset_id: UUID,
    primary_key: str | None = None,
    write_disposition: str | None = "replace",
    max_rows_per_table: int | None = None,
    stored_manifest: Any | None = None,
) -> DltRows:
    """
    Ingests a dlt (re)source by running the dlt pipeline on it.
    Returns a list of DltRowData, one per row in the ingested tables.

    With ``stored_manifest`` (``dlt_row_state.StoredManifest``: what cognee stores for
    this source), the staged rows are compared in the staging database with the rows
    cognee applied, and only the ones that are new or changed are returned
    (``dlt_row_state``); ``DltRows.changes`` says what was found with them. A row limit
    leaves the source read as it is: part of a source says nothing about the rest.

    Supports both SQLite and PostgreSQL as the dlt destination, based on
    the cognee relational config.

    Parameters:
        dlt_source: The dlt resource or source to ingest.
        dataset_name: The name of the dataset. Names the dlt dataset inside the staging
                      database (on Postgres its schema), so it stays part of a staged
                      table's name.
        dataset_id: The id of the dataset. Keys the staging database and the dlt
                    pipeline, so datasets that share a name never share staging.
        primary_key: Optional primary key column name. If not provided, auto-detected
                     from schema or defaults to 'id' or first column.
        write_disposition: DLT write disposition. One of:
            - "replace" (default): Drop and recreate the table on each run.
            - "merge": Upsert rows by primary key. Existing rows with the same
              PK are updated; new rows are inserted.
            - "append": Always insert new rows without deduplication.
            - None: each resource runs under the disposition it declares. For
              sources whose resources declare "merge" (see
              ``document_write_disposition``).
    Returns:
        List[DltRowData]: Per-row data objects for downstream processing.
    """
    from cognee.tasks.ingestion.config import get_ingestion_config

    default_max_rows = get_ingestion_config().dlt_max_rows_per_table
    effective_max_rows = max_rows_per_table if max_rows_per_table is not None else default_max_rows

    from .dlt_row_state import SourceRead

    reader = SourceRead(
        stored_manifest,
        primary_key,
        effective_max_rows,
        empty_after_read=write_disposition == "replace",
        has_cursors=bool(getattr(dlt_source, CURSOR_TABLES_ATTR, None)),
    )
    staged, (row_data_list, changes) = await _stage_dlt_source(
        dlt_source, dataset_name, dataset_id, primary_key, write_disposition, reader
    )
    return DltRows(
        row_data_list,
        loaded_tables=staged.schema,
        emptied_tables=reader.emptied,
        source_tables=staged.source_tables,
        changes=changes,
        after_commit=reader.empty_read_cursor_rows if reader.read_cursor_loads else None,
    )


# cognee's own table in a staging dataset, like ``_DOCUMENT_LOADS_TABLE``: the staged tables
# whose rows cognee deleted after a ``replace`` load read them. It lives with the tables it
# describes, is written in the transaction that empties them, and goes when the staging copy
# is dropped. A table stays in it for good: the rows a later merge or append load stages are
# the ones that arrived since, never the whole table again.
_EMPTIED_TABLES_TABLE = "_cognee_emptied_tables"


def _emptied_tables_table(staged: "StagedSource") -> str:
    schema_name = _document_loads_schema(staged)
    table = _quote_identifier(_EMPTIED_TABLES_TABLE)
    return table if schema_name is None else f"{_quote_identifier(schema_name)}.{table}"


async def _empty_staged_tables(
    staged: "StagedSource", names: list[str] | None = None, record: bool = True
) -> None:
    """Delete every row of the tables a load staged (or of ``names`` among them, as
    staged), record that for the source's own tables (``_EMPTIED_TABLES_TABLE``) unless
    ``record`` is False, and give their space back.

    Called under the staging locks of the load. On PostgreSQL a truncate returns the
    space at once. On SQLite the deleted rows stay readable in the file's free pages, and
    the file keeps its size, until it is vacuumed.
    """
    if names is None:
        names = [*staged.schema, *staged.key_tables.values()]
    if not names:
        return
    tables = [_qualified_table(staged.relational_config, table) for table in names]
    emptied = _emptied_tables_table(staged)
    recorded = sorted(name for name in names if name in staged.schema) if record else []
    sqlite = staged.relational_config.db_provider == "sqlite"
    async with _staging_connection(staged) as conn:
        if sqlite:
            for table in tables:
                await conn.execute(text(f"DELETE FROM {table}"))
        else:
            await conn.execute(text(f"TRUNCATE TABLE {', '.join(tables)}"))
        if recorded:
            await conn.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS {emptied} "
                    "(table_name VARCHAR NOT NULL PRIMARY KEY)"
                )
            )
            await conn.execute(
                text(f"DELETE FROM {emptied} WHERE table_name IN :tables").bindparams(
                    bindparam("tables", value=recorded, expanding=True)
                )
            )
            await conn.execute(
                text(f"INSERT INTO {emptied} (table_name) VALUES (:table_name)"),
                [{"table_name": table_name} for table_name in recorded],
            )
    if sqlite:
        await asyncio.to_thread(_vacuum_sqlite_staging, staged)


async def _staged_load_ids(staged: "StagedSource", tables: list[str]) -> dict[str, list[str]]:
    """The dlt loads the rows staged in each of these tables came with."""
    loads: dict[str, list[str]] = {}
    async with _staging_connection(staged) as conn:
        for table_name in tables:
            table = _qualified_table(staged.relational_config, table_name)
            result = await conn.execute(
                text(f"SELECT DISTINCT {_quote_identifier(_DLT_LOAD_ID_COLUMN)} FROM {table}")
            )
            loads[table_name] = [load_id for load_id in result.scalars().all() if load_id]
    return loads


async def _delete_staged_loads(staged: "StagedSource", loads: dict[str, list[str]]) -> None:
    """Delete the staged rows of these dlt loads, by table, and give their space back.

    Takes the staging locks of the pipeline: a load that staged rows since is not among
    these loads, and its rows stay for the sync that reads them.
    """
    if not any(loads.values()):
        return
    async with _staging(staged.pipeline_name, staged.dlt_db_name):
        async with _staging_connection(staged) as conn:
            for table_name, load_ids in loads.items():
                if not load_ids:
                    continue
                table = _qualified_table(staged.relational_config, table_name)
                await conn.execute(
                    text(
                        f"DELETE FROM {table} "
                        f"WHERE {_quote_identifier(_DLT_LOAD_ID_COLUMN)} IN :loads"
                    ).bindparams(bindparam("loads", value=load_ids, expanding=True))
                )
        if staged.relational_config.db_provider == "sqlite":
            await asyncio.to_thread(_vacuum_sqlite_staging, staged)


async def _emptied_staged_tables(staged: "StagedSource") -> frozenset[str]:
    """The tables of ``staged`` whose rows cognee deleted after an earlier load."""
    if not staged.schema:
        return frozenset()
    schema_name = _document_loads_schema(staged)
    async with _staging_connection(staged) as conn:
        exists = await conn.run_sync(
            lambda sync_conn: inspect(sync_conn).has_table(
                _EMPTIED_TABLES_TABLE, schema=schema_name
            )
        )
        if not exists:
            return frozenset()
        result = await conn.execute(
            text(
                f"SELECT table_name FROM {_emptied_tables_table(staged)} "
                "WHERE table_name IN :tables"
            ).bindparams(bindparam("tables", value=list(staged.schema), expanding=True))
        )
        return frozenset(row[0] for row in result)


def _vacuum_sqlite_staging(staged: "StagedSource") -> None:
    import sqlite3

    path = os.path.join(
        staged.relational_config.db_path, f"{staged.dlt_db_name}__{staged.dataset_name}"
    )
    connection = sqlite3.connect(path)
    try:
        connection.execute("VACUUM")
    finally:
        connection.close()


async def _require_dataset(dataset_id: UUID) -> None:
    """Raise ``DatasetNotFoundError`` when no dataset has the id ``dataset_id``.

    A load is started for a dataset that exists (``add`` resolves or creates it first),
    so one that is missing was deleted while the load waited for its staging lock.
    """
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.exceptions import DatasetNotFoundError
    from cognee.modules.data.models import Dataset

    async with get_relational_engine().get_async_session() as session:
        found = await session.scalar(select(Dataset.id).where(Dataset.id == dataset_id))
    if found is None:
        raise DatasetNotFoundError(
            message=f"Dataset {dataset_id} was deleted while a load into it waited to start."
        )


@dataclass(frozen=True)
class StagedSource:
    """Where a dlt run staged a source, and the tables it scoped the source to."""

    dlt_db_name: str
    dataset_name: str
    pipeline_name: str
    schema: dict
    relational_config: Any
    # For a table read by a cursor: the staged table that holds the keys of all its rows,
    # by the table's name as ``schema`` has it. Not part of ``schema``.
    key_tables: dict = field(default_factory=dict)
    # The tables the source has now, when it is a whole database (``whole_source_tables``).
    source_tables: frozenset[str] | None = None


async def stage_dlt_source(
    dlt_source,
    dataset_name: str,
    dataset_id: UUID,
    primary_key: str | None,
    write_disposition: str | None,
) -> StagedSource:
    """Run the dlt pipeline on a (re)source into the dataset's staging database.

    ``schema`` holds the tables the source loaded this run, plus, for a document source,
    the tables of its current resources (``ingest_dlt_source`` describes the arguments).
    """
    staged, _ = await _stage_dlt_source(
        dlt_source, dataset_name, dataset_id, primary_key, write_disposition
    )
    return staged


async def _stage_dlt_source(
    dlt_source,
    dataset_name: str,
    dataset_id: UUID,
    primary_key: str | None,
    write_disposition: str | None,
    reader: Any | None = None,
) -> tuple[StagedSource, Any]:
    """``stage_dlt_source``, and what ``reader`` made of the staged source.

    With a ``reader`` (``dlt_row_state.SourceRead``) the source is staged in parts
    (``_load_parts``), and ``reader.read`` takes each load before the next is staged,
    while the staging locks are still held: the rows it reads are the ones that load
    staged, and what it removes is no other load's. When it returns False every part is
    staged again. ``reader.finish`` gets the source as all its loads staged it.
    """
    apply_dlt_runtime_defaults()

    if write_disposition is not None:
        require_valid_write_disposition(write_disposition)

    original_dataset_name = dataset_name
    dataset_name = _to_safe_ident(dataset_name)

    relational_config = get_relational_config()
    dlt_db_name = dlt_staging_db_name(dataset_id)

    destination = get_dlt_destination(dlt_db_name=dlt_db_name)
    if destination is None:
        raise UnsupportedDBProviderError(
            message=f"Unsupported db_provider for DLT ingestion: {relational_config.db_provider}. "
            "Only 'sqlite' and 'postgres' are supported."
        )

    # Build run kwargs based on disposition. A disposition passed to run()
    # overrides the one every resource declares, so None passes nothing.
    run_kwargs = {}
    if write_disposition is not None:
        run_kwargs["write_disposition"] = write_disposition
    # Only pass primary_key for merge disposition (required for upsert).
    # When the user didn't provide an explicit primary_key, omit it so dlt
    # can auto-detect PKs from the source schema per table. Resources running
    # under their own disposition (None) keep their own key too.
    if write_disposition == "merge" and primary_key:
        run_kwargs["primary_key"] = primary_key
    if document_source_tag(dlt_source):
        # Declared before the load so a list or object valued reserved column is
        # stored as json on the row; without the hint dlt normalizes it into a
        # child table or flattened columns.
        run_kwargs["columns"] = DOCUMENT_COLUMN_HINTS
        strip_nul_from_rows(dlt_source)

    async def _load(pipeline, dlt_source, everything: bool = False) -> StagedSource:
        """Run the pipeline for ``dlt_source`` and say what it staged. ``everything``
        makes a table read by a cursor forget the cursor and stage every row."""
        selected = getattr(getattr(dlt_source, "resources", None), "selected", {})
        cursors = {table: keys for table, keys in cursor_tables.items() if table in selected}
        kwargs = dict(run_kwargs)
        if cursors:
            # A disposition passed to run() overrides every resource's own. The cursor
            # tables and their keys declare theirs, so the caller's goes on the rest.
            disposition = kwargs.pop("write_disposition", None)
            if disposition is not None:
                for name, resource in selected.items():
                    if name not in cursors and name not in cursors.values():
                        resource.apply_hints(write_disposition=disposition)
            if everything:
                kwargs["refresh"] = "drop_data"
        try:
            # dlt's pipeline.run() is synchronous and potentially long-running;
            # run it on a walk thread to avoid blocking the async event loop.
            load_info = await _run_walk(pipeline, dlt_source, kwargs)
        except Exception as e:
            raise DLTIngestionError(
                message=f"DLT pipeline execution failed for dataset '{original_dataset_name}': {e}"
            ) from e
        forgotten = getattr(dlt_source, FORGET_TABLE_ATTR, None)
        if forgotten:
            scope = forgotten.removeprefix(f"{original_dataset_name}.")
            owner_name = pipeline_name_for_scope(scope, dataset_id)
            try:
                async with AsyncExitStack() as stack:
                    if owner_name != pipeline_name:
                        # <dataset>.<table> loads a pipeline of its own; the bare table's
                        # pipeline may be loading it right now. The dataset lock is already
                        # held, so only the pipeline's is taken, in the documented order.
                        await stack.enter_async_context(_staging_lock(f"pipeline:{owner_name}"))
                    await asyncio.to_thread(
                        _purge_forgotten_table, pipeline, owner_name, destination, scope
                    )
            except Exception as e:
                raise DLTIngestionError(
                    message=f"Table '{forgotten}' was emptied but its staging copy or state "
                    f"could not be deleted for dataset '{original_dataset_name}'; "
                    f"forget it again: {e}"
                ) from e
        key_hints = _dlt_key_hints(_source_tables(pipeline, dlt_source))

        # An incremental source can emit no rows (or only update its cursor),
        # so its load package need not contain a table job. Its previously
        # staged documents still need reconciling into Cognee: a failed
        # cognify or a removed local item must be recoverable without editing
        # the remote file. Scope by the CURRENT resource, never the pipeline's
        # whole accumulated schema, which can also contain Gmail/other folders.
        retained_tables: set[str] = set()
        if document_source_tag(dlt_source):
            resources = getattr(dlt_source, "resources", None)
            resource_names = set(resources.selected) if resources is not None else {dlt_source.name}
            retained_tables = {
                name
                for name, table in pipeline.default_schema.tables.items()
                if table.get("resource") in resource_names and not table.get("parent")
            }

        # Scope the read-back to the tables this source actually loaded. The
        # staging DB is shared by the sources of one dataset, so it can still hold
        # tables from other sources ingested earlier; reading those would leak rows
        # across sources.
        # Completed jobs identify tables written this time; document sources also
        # reconcile their own retained tables on a zero-change run (above).
        loaded_tables: set = set(retained_tables)
        # A cursor with nothing new writes no job, and neither does an emptied table's
        # keys: both tables are still this load's.
        naming = _loaded_schema(pipeline, dlt_source).naming if cursors else None
        for name in (*cursors, *cursors.values()):
            loaded_tables.add(naming.normalize_table_identifier(name))
        if load_info is not None:
            for package in load_info.load_packages:
                for job in package.jobs.get("completed_jobs", []):
                    loaded_tables.add(job.job_file_info.table_name)

        # Validate load_info for failed jobs
        if load_info is not None:
            for package in load_info.load_packages:
                failed_jobs = [job for job in package.jobs.get("failed_jobs", [])]
                if failed_jobs:
                    failure_messages = [
                        f"Table '{job.job_file_info.table_name}': {job.failed_message}"
                        for job in failed_jobs
                    ]
                    raise DLTIngestionError(
                        message=f"DLT load had {len(failed_jobs)} failed job(s) for dataset "
                        f"'{original_dataset_name}':\n" + "\n".join(failure_messages)
                    )

        # Extract schema from the dlt database
        try:
            _, filtered_schema = await _extract_dlt_schema(
                relational_config, dlt_db_name, dataset_name, loaded_tables
            )
        except Exception as e:
            raise DLTIngestionError(
                message=f"Failed to extract schema from DLT database '{dlt_db_name}': {e}"
            ) from e
        _apply_key_hints(filtered_schema, key_hints)
        key_tables = {}
        for qualified_name in list(filtered_schema):
            prefix, _, table_name = qualified_name.rpartition(".")
            if table_name.startswith(KEYS_TABLE_PREFIX):
                del filtered_schema[qualified_name]
                of_table = table_name.removeprefix(KEYS_TABLE_PREFIX)
                key_tables[f"{prefix}.{of_table}" if prefix else of_table] = qualified_name

        # Once the load is known to be good: a load with a failed job keeps the rows it
        # had. The delete only takes rows older than the newest completed load's, and no
        # load writes or restores one of those. Before the caller uses the staged rows,
        # so a failure here leaves them as the load staged them.
        try:
            await asyncio.to_thread(_prune_pipeline_state, pipeline)
        except Exception as e:
            raise DLTIngestionError(
                message=f"The dlt load for dataset '{original_dataset_name}' finished but its "
                f"older pipeline state rows could not be deleted: {e}"
            ) from e

        staged = StagedSource(
            dlt_db_name=dlt_db_name,
            dataset_name=dataset_name,
            pipeline_name=pipeline_name,
            schema=filtered_schema,
            relational_config=relational_config,
            key_tables=key_tables,
        )
        return staged

    # The add pipeline processes items concurrently (two CSVs in one add() reach the
    # dlt_csv_loader in parallel), so staging is exclusive per pipeline and dataset.
    pipeline_name = pipeline_name_for_source(dlt_source, dataset_id)
    cursor_tables: dict[str, str] = getattr(dlt_source, CURSOR_TABLES_ATTR, None) or {}
    async with _staging(pipeline_name, dlt_db_name):
        # A delete of the dataset holds this lock from its first step to its last
        # (claim_dlt_staging), so a run that waited for it gets here with the dataset
        # gone. Staged now, its rows would outlive the dataset, and a dataset created
        # again under the same name and owner, which has the same id, would read them
        # back. Nothing is created before this: the staging database neither.
        await _require_dataset(dataset_id)
        if relational_config.db_provider == "postgres":
            await create_pg_database_if_not_exists(
                db_name=dlt_db_name,
                host=relational_config.db_host,
                port=relational_config.db_port,
                username=relational_config.db_username,
                password=relational_config.db_password,
            )
        pipeline = dlt.pipeline(
            pipeline_name=pipeline_name,
            destination=destination,
            dataset_name=dataset_name,
        )
        if reader is None:
            return await _load(pipeline, dlt_source), None
        while True:
            schema: dict = {}
            for part in _load_parts(dlt_source, primary_key):
                staged = await _load(pipeline, part, everything=reader.read_everything)
                schema.update(staged.schema)
                if not await reader.read(staged):
                    break
            else:
                staged = dataclasses.replace(
                    staged,
                    schema=schema,
                    key_tables={},
                    source_tables=whole_source_tables(dlt_source),
                )
                return staged, await reader.finish(staged)


def _load_parts(dlt_source, primary_key: str | None) -> list:
    """``dlt_source`` as the parts it is staged in, one after the other: a table at a
    time where its foreign keys allow, so staging never holds the whole source at once.

    A table is staged after the tables it points at, so the rows its foreign keys point
    at are known when it is read. Tables are staged together when a foreign key between
    them does not point at its target's key (the target row is then found by reading
    it, ``dlt_row_state``), and when they point at each other. A source whose tables
    cannot be told before it runs (a single resource, a resource that names its tables
    per item or declares no columns) is one part.
    """
    from dlt.common.schema.utils import normalize_table_identifiers
    from dlt.extract.source import DltSource

    from .dlt_row_state import foreign_key_groups

    if not isinstance(dlt_source, DltSource) or len(dlt_source.resources.selected) < 2:
        return [dlt_source]
    if any(resource.is_transformer for resource in dlt_source.resources.selected.values()):
        # A transformer is fed by another resource, which may feed several: run apart,
        # each load would draw on it again, and one that keeps state between runs (a
        # cursor, a one-shot iterator) would have nothing left for the second.
        return [dlt_source]
    cursor_tables: dict[str, str] = getattr(dlt_source, CURSOR_TABLES_ATTR, None) or {}
    resource_of: dict[str, str] = {}
    tables = []
    for resource in dlt_source.resources.selected.values():
        if resource.name in cursor_tables.values():
            # The keys of a table read by a cursor are staged with the table.
            continue
        if resource.has_dynamic_table_name:
            return [dlt_source]
        table = normalize_table_identifiers(
            resource.compute_table_schema(), dlt_source.schema.naming
        )
        if not table.get("columns"):
            return [dlt_source]
        resource_of[table["name"]] = resource.name
        tables.append(table)
    hints = _dlt_key_hints(tables)
    keys = {
        table["name"]: _choose_primary_key(
            primary_key, hints[table["name"]], list(table["columns"])
        )
        for table in tables
    }

    # Tables that are staged together, then the order of those groups.
    group = {name: name for name in keys}

    def find(name: str) -> str:
        while group[name] != name:
            name = group[name]
        return name

    points_at: dict[str, set[str]] = {name: set() for name in keys}
    for name in keys:
        for ref_table, _, target_key_columns in foreign_key_groups(
            hints[name]["foreign_keys"], keys
        ):
            if ref_table not in keys or ref_table == name:
                continue
            points_at[name].add(ref_table)
            if target_key_columns is None:
                group[find(name)] = find(ref_table)
    waiting = {root: set() for root in {find(name) for name in keys}}
    for name, targets in points_at.items():
        waiting[find(name)] |= {find(target) for target in targets} - {find(name)}
    ordered: list[list[str]] = []
    while waiting:
        ready = sorted(root for root, targets in waiting.items() if not targets & set(waiting))
        if not ready:
            # What is left points at each other: staged together, last.
            ordered.append(sorted(name for name in keys if find(name) in waiting))
            break
        for root in ready:
            ordered.append(sorted(name for name in keys if find(name) == root))
            del waiting[root]
    parts = []
    for names in ordered:
        resources = [resource_of[name] for name in names]
        resources += [cursor_tables[name] for name in resources if name in cursor_tables]
        parts.append(dlt_source.with_resources(*resources))
    return parts


def _purge_forgotten_table(pipeline, owner_name: str, destination, scope: str) -> None:
    """Empty a forgotten table everywhere dlt keeps its text, and reset its state.

    That is its rows and nested tables in the dataset and in ``<dataset>_staging`` (a merge
    load never truncates it), and the ``_dlt_pipeline_state`` rows of its pipeline. Cloud
    spells the table ``<dataset>.<table>``, which loads a pipeline of its own: the bare
    table's pipeline (``owner_name``, named by the raw ``scope``) then supplies the nested
    tables, restored from the destination when this process has no copy of it, and loses its
    cursor and state.
    """
    import dlt
    from dlt.common.schema.utils import get_nested_tables

    owner = pipeline
    if owner_name != pipeline.pipeline_name:
        owner = dlt.pipeline(
            pipeline_name=owner_name,
            destination=destination,
            dataset_name=pipeline.dataset_name,
        )

        # The owner never loaded the empty table, so give it the cleared state row itself:
        # a worker with its own copy of the owner's directory restores only a newer row.
        # ``run`` restores the owner from the destination first, which is also what supplies
        # its schema on a pod without a local copy.
        @dlt.resource(name=scope, write_disposition="replace")
        def cleared():
            dlt.current.resource_state().clear()
            yield []

        owner.run(cleared())
    table = pipeline.default_schema.naming.normalize_table_identifier(scope)
    nested = get_nested_tables(owner.default_schema.tables, table) if owner.schema_names else []
    tables = [t["name"] for t in nested] or [table]

    with pipeline.sql_client() as client:
        _empty_tables(client, tables)
        with client.with_staging_dataset():
            _empty_tables(client, tables)
        _keep_restorable_state_row(client, {pipeline.pipeline_name, owner_name})


def _empty_tables(client, tables: list[str]) -> None:
    present = [table for table in tables if _table_exists(client, table)]
    if present:
        client.truncate_tables(*present)


def _keep_restorable_state_row(client, pipeline_names: set[str]) -> None:
    """Delete the state rows of the pipelines that are older than the one dlt restores from;
    dlt has no API for it.

    dlt adds a state row per state-changing load and never deletes one, so the table grows
    with every run, and a source that keeps text in its state leaves it in every older row.
    dlt restores from the destination the row of the newest completed load
    (``get_stored_state`` joins ``_dlt_loads`` on status 0), and only one at least as new as a
    worker's local copy. Each pipeline keeps that row: a worker with its own pipeline directory
    must find it, or it keeps its old cursor. A newer row stays too: it is the row of a load
    still running, here or in another worker, which becomes the restored one when that load
    completes. One left by a load that never completes goes once a later load does. With no
    completed load nothing is deleted.
    """
    if not _table_exists(client, "_dlt_pipeline_state"):
        return
    state = client.make_qualified_table_name("_dlt_pipeline_state")
    loads = client.make_qualified_table_name("_dlt_loads")
    for name in sorted(pipeline_names):
        client.execute_sql(
            f"DELETE FROM {state} WHERE pipeline_name = %s AND _dlt_load_id < ("
            f"SELECT restored.load_id FROM (SELECT MAX(s._dlt_load_id) AS load_id "
            f"FROM {state} s JOIN {loads} l ON l.load_id = s._dlt_load_id "
            "WHERE s.pipeline_name = %s AND l.status = 0) restored)",
            name,
            name,
        )


def _prune_pipeline_state(pipeline) -> None:
    with pipeline.sql_client() as client:
        _keep_restorable_state_row(client, {pipeline.pipeline_name})


def _table_exists(client, table: str) -> bool:
    from dlt.destinations.exceptions import DatabaseUndefinedRelation

    try:
        client.execute_sql(f"SELECT 1 FROM {client.make_qualified_table_name(table)} LIMIT 1")
    except DatabaseUndefinedRelation:
        return False
    return True


async def _extract_dlt_schema(
    relational_config, dlt_db_name: str, dataset_name: str, allowed_tables: set
):
    """Extract and filter schema from the dlt-populated database.

    Only tables in ``allowed_tables`` (the tables loaded by the current dlt
    run) are kept — the staging DB is shared per dataset and may contain
    tables from other sources.
    """
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )

    # Build engine directly instead of mutating the cached migration config
    # singleton — concurrent calls would clobber each other's settings.
    if relational_config.db_provider == "sqlite":
        dlt_sqlite_db_name = f"{dlt_db_name}__{dataset_name}"
        db_path = relational_config.db_path
        db_name = dlt_sqlite_db_name
    else:
        db_path = None
        db_name = dlt_db_name

    engine = create_relational_engine(
        db_path=db_path,
        db_name=db_name,
        db_host=relational_config.db_host,
        db_port=relational_config.db_port,
        db_username=relational_config.db_username,
        db_password=relational_config.db_password,
        db_provider=relational_config.db_provider,
    )
    schema = await engine.extract_schema()

    # Drop DLT's internal tables and tables not loaded by the current source.
    # Postgres keys are schema-qualified ("dataset.table"), so the loaded-table
    # check compares the last path component.
    filtered_schema = {}
    internal_tables = []
    for qualified_name, table_info in schema.items():
        if _is_dlt_internal_table(qualified_name):
            internal_tables.append(qualified_name)
            continue
        if qualified_name.split(".")[-1] not in allowed_tables:
            continue
        filtered_schema[qualified_name] = table_info

    if internal_tables:
        logger.debug(
            "Excluded %d DLT-internal table(s) from schema: %s",
            len(internal_tables),
            sorted(internal_tables),
        )

    return schema, filtered_schema


def _loaded_schema(pipeline, dlt_source):
    """The dlt schema holding the tables this run loaded.

    Unscoped sources share one pipeline, and dlt keeps the first schema that
    pipeline ever saw as its default. A source carries its own schema (a SQL
    database's is ``sql_database``), so its tables live there, not in the
    default; a bare resource (a CSV) joins the default schema.
    """
    from dlt.extract.source import DltSource

    if isinstance(dlt_source, DltSource):
        return pipeline.schemas[dlt_source.schema.name]
    return pipeline.default_schema


def _source_tables(pipeline, dlt_source) -> list:
    """The table hints of the resources this run loaded, named as dlt staged them.

    Read from the resources, never from the pipeline's schema: unscoped sources
    share one pipeline, and dlt merges each run's tables into its schema without
    ever removing a reference, so that schema still holds the keys of every source
    an earlier run staged under the same table name.

    Resource hints carry the source's own spelling; the loaded schema's naming
    convention gives the names the staging tables and columns were created with.
    A resource whose table name depends on its items has no static hints, so its
    tables get no keys; that is said once per resource.
    """
    from dlt.common.schema.utils import normalize_table_identifiers
    from dlt.extract.source import DltSource

    if isinstance(dlt_source, DltSource):
        resources = list(dlt_source.resources.selected.values())
    else:
        resources = [dlt_source]
    naming = _loaded_schema(pipeline, dlt_source).naming

    tables = []
    for resource in resources:
        if resource.has_dynamic_table_name:
            logger.warning(
                "Resource %r names its tables per item, so dlt has no key hints for them: "
                "its rows get no foreign key edges.",
                resource.name,
            )
            continue
        tables.append(normalize_table_identifiers(resource.compute_table_schema(), naming))
    return tables


def _dlt_key_hints(tables) -> dict[str, dict]:
    """Each table's primary and foreign keys, as dlt's table hints record them.

    dlt creates its staging tables without key constraints, so reflecting them finds
    none; the source's keys survive only as hints. ``references`` holds one entry
    per referenced table, merging every foreign key to it into two aligned column
    lists, which are paired back into one entry per column, in order. A composite
    key's columns stay next to each other; ``_resolve_fk_references`` groups them.
    """
    return {
        table["name"]: {
            "primary_key": [
                name
                for name, column in table.get("columns", {}).items()
                if column.get("primary_key")
            ],
            "foreign_keys": [
                {"column": column, "ref_table": ref["referenced_table"], "ref_column": ref_column}
                for ref in table.get("references") or []
                if _aligned_reference(table["name"], ref)
                for column, ref_column in zip(ref["columns"], ref["referenced_columns"])
            ],
        }
        for table in tables
    }


def _aligned_reference(table_name: str, ref: dict) -> bool:
    """Whether a reference pairs each of its columns with one referenced column."""
    if len(ref["columns"]) == len(ref["referenced_columns"]):
        return True
    logger.warning(
        "Foreign key hint %s(%s) -> %s(%s) is skipped: its column lists differ in length.",
        table_name,
        ", ".join(ref["columns"]),
        ref["referenced_table"],
        ", ".join(ref["referenced_columns"]),
    )
    return False


def _apply_key_hints(schema: dict, key_hints: dict[str, dict]) -> None:
    """Set each reflected table's keys from dlt's hints.

    Postgres names tables "<dataset>.<table>", so a foreign key's target gets the
    same prefix to match the row lookup.

    Every foreign key is kept, so the table describes all its keys, including one
    to a table this run did not load (a single-table ``query``, or an empty table
    dlt wrote no job for). Which of them can find a row is decided per row by
    ``_resolve_fk_references``; a key whose target has no loaded rows creates no
    edge and is reported there.

    A table without a hint keeps its reflected keys: a missing hint must never fail
    the add.
    """
    for qualified_name, table_info in schema.items():
        table_name = qualified_name.split(".")[-1]
        prefix = qualified_name[: -len(table_name)]
        hints = key_hints.get(table_name)
        if hints is None:
            continue
        if hints["primary_key"]:
            table_info["primary_key"] = hints["primary_key"]
        table_info["foreign_keys"] = [
            {**fk, "ref_table": prefix + fk["ref_table"]} for fk in hints["foreign_keys"]
        ]


def _is_dlt_column(name: str) -> bool:
    """dlt's bookkeeping columns, ``_dlt_id`` and ``_dlt_load_id``."""
    return "_dlt_" in name


def _is_dlt_internal_table(qualified_name: str) -> bool:
    """Identify DLT's own artifacts in the staging database.

    DLT's bookkeeping tables are prefixed ``_dlt_`` (_dlt_loads, _dlt_version,
    _dlt_pipeline_state); on schema-qualified destinations its staging copies
    live in a schema named ``{dataset}_staging``. Exact prefix/suffix matching
    only — substring checks would silently drop user tables whose names merely
    contain "staging" or "_dlt_" (e.g. "staging_orders", "my_dlt_exports").
    """
    *schema_parts, table = qualified_name.split(".")
    if table.startswith("_dlt_"):
        return True
    return bool(schema_parts) and schema_parts[-1].endswith("_staging")


def _quote_identifier(name: str) -> str:
    """Safely quote a SQL identifier to prevent injection.

    Validates the name against a strict pattern and double-quotes it.
    Raises ValueError if the name contains unexpected characters.
    """
    if not _SAFE_IDENT_RE.match(name):
        raise ValueError(
            f"Unsafe SQL identifier rejected: {name!r}. "
            "Only alphanumerics, underscores, dots, and hyphens are allowed."
        )
    # Escape any embedded double-quotes (defensive — regex above disallows them)
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


# What an unset reserved column reads back as: NULL, or the empty forms a
# connector may emit for "no tags" (an empty list, or its text encodings).
_EMPTY_RESERVED_VALUES = (None, [], "", "[]", "null")


def _row_content_hash(row_dict: dict) -> str:
    """Hash a row's columns (``_dlt_*`` already stripped).

    The reserved node_set column is left out while it is unset, so a table
    that merely gained the column (NULL or empty on every row) hashes exactly
    as it did before and no existing document gets a new id. A row that sets
    it is re-hashed like any other column change. The structure column is never
    hashed: moving a row must not give it a new id and a new extraction.
    """
    hashable = {
        key: value
        for key, value in row_dict.items()
        if key != STRUCTURE_COLUMN
        and not (key == NODE_SET_COLUMN and value in _EMPTY_RESERVED_VALUES)
    }
    return hashlib.md5(json.dumps(hashable, sort_keys=True, default=str).encode()).hexdigest()


def _compute_schema_hash(schema_info) -> str:
    """Compute a stable hash of the schema structure for evolution detection."""
    if isinstance(schema_info, list):
        # SQLite format: [{"name": "col", "type": "TEXT"}, ...]
        normalized = [(c.get("name"), c.get("type")) for c in schema_info]
    elif isinstance(schema_info, dict):
        # Postgres format: {"col_name": {"type": "TEXT", ...}, ...}
        normalized = sorted((k, str(v)) for k, v in schema_info.items())
    else:
        normalized = str(schema_info)
    return hashlib.md5(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def _staging_url(relational_config, dlt_db_name: str, dataset_name: str):
    """The URL of the database a staging dataset's tables live in."""
    if relational_config.db_provider == "sqlite":
        # DLT creates a separate SQLite file: {db_name}__{dataset_name}
        dlt_sqlite_db_name = f"{dlt_db_name}__{dataset_name}"
        return f"sqlite+aiosqlite:///{os.path.join(relational_config.db_path, dlt_sqlite_db_name)}"
    return URL.create(
        "postgresql+asyncpg",
        username=relational_config.db_username,
        password=relational_config.db_password,
        host=relational_config.db_host,
        port=int(relational_config.db_port),
        database=dlt_db_name,
    )


def _qualified_table(relational_config, table_name: str) -> str:
    """A staged table's name for SQL: schema-qualified on PostgreSQL, bare on SQLite."""
    if relational_config.db_provider == "sqlite":
        return _quote_identifier(table_name)
    schema_name, table_name_only = table_name.split(".", 1)
    return f"{_quote_identifier(schema_name)}.{_quote_identifier(table_name_only)}"


@asynccontextmanager
async def _staging_connection(staged: StagedSource) -> AsyncIterator[Any]:
    engine = create_async_engine(
        _staging_url(staged.relational_config, staged.dlt_db_name, staged.dataset_name)
    )
    try:
        async with engine.begin() as conn:
            yield conn
    finally:
        await engine.dispose()


# A document's id in its source: ``external_id`` on its Data row, the key a document
# sync matches staged rows and stored documents by.
DOCUMENT_ID_COLUMN = "id"
# cognee's own table in a staging dataset: per pipeline and cognee dataset, the dlt loads
# whose rows cognee committed. It lives with the staging copy it describes, like dlt's
# _dlt_pipeline_state, and goes when that copy is dropped; dlt never reads it. Not on the
# Data rows, which would need a write for every re-sent unchanged row, and not on the
# add's operation row, which does not know the pipeline. A dataset-keyed state table
# (the one cognee/modules/improve/watermarks.py asks for) would be its lasting home.
# It is a cache: dropped, the next sync reads every staged row once. Change its shape by
# dropping it; there is no migration to write.
_DOCUMENT_LOADS_TABLE = "_cognee_document_loads"
# How cognee turns a staged row into a document: its Data id (``_dlt_row_identifier``), its
# text and metadata (``_build_document_data_item``) and its content hash
# (``_row_content_hash``). Rows of a committed load are not read again, so bump this with
# any change to that mapping: pairs recorded under another version count as not committed,
# and the next sync reads every staged row once and sweeps the documents it replaces.
DOCUMENT_MAPPING_VERSION = 1
# The columns a read through a table source's row state adds to each row (``dlt_row_state``).
_ROW_KEY_COLUMN = "_cognee_row_key"
_DETECTION_HASH_COLUMN = "_cognee_detection_hash"
_FK_TARGET_KEY_PREFIX = "_cognee_fk_"
_DLT_LOAD_ID_COLUMN = "_dlt_load_id"


async def staged_document_keys(staged: StagedSource) -> dict[str, dict[str, tuple] | None]:
    """Each staged row's id and ``_dlt_load_id``, by table, without the row's content.

    ``{table: {str(id): (id, load_id)}}``. ``None`` for a table whose rows can only be told
    apart by reading them: no id column, no load id (a nested table), an id a document
    stores no ``external_id`` for (NULL, 0, ""), or an id two rows share (a merge key other
    than the id). Read under the staging locks, so no load of the pipeline is half visible.
    """
    keys: dict[str, dict[str, tuple] | None] = {}
    columns_read = f"{_quote_identifier(DOCUMENT_ID_COLUMN)}, {_DLT_LOAD_ID_COLUMN}"
    async with (
        _staging(staged.pipeline_name, staged.dlt_db_name),
        _staging_connection(staged) as conn,
    ):
        for table_name, table_info in staged.schema.items():
            columns = table_info.get("columns", [])
            names = [c["name"] for c in columns] if isinstance(columns, list) else columns
            if DOCUMENT_ID_COLUMN not in names or _DLT_LOAD_ID_COLUMN not in names:
                keys[table_name] = None
                continue
            table = _qualified_table(staged.relational_config, table_name)
            rows = (await conn.execute(text(f"SELECT {columns_read} FROM {table}"))).all()
            table_keys = {str(row[0]): (row[0], row[1]) for row in rows}
            unkeyed = len(table_keys) != len(rows) or any(not row[0] for row in rows)
            keys[table_name] = None if unkeyed else table_keys
    return keys


@dataclass(frozen=True)
class DocumentRead:
    """The staged rows of one table to read: those of ``loads``, and those with ``ids``.

    By load, one scan of the table per batch of loads; by id, one per batch of ids, since
    dlt indexes neither column. The two must not overlap: ``ids`` only of committed loads.
    """

    loads: list[str]
    ids: list[Any]


async def read_staged_documents(
    staged: StagedSource, reads: dict[str, DocumentRead | None], primary_key: str
) -> DltRows:
    """The staged rows each table's ``DocumentRead`` names; ``None`` reads the whole table.

    A batch of values per query (``id_batches``). Each row's ``primary_key_value``
    comes from ``primary_key``, the caller's key its Data id derives from.
    """
    from cognee.modules.data.methods.get_existing_data_ids import id_batches

    rows: list[DltRowData] = []
    async with _staging_connection(staged) as conn:
        for table_name, read in reads.items():
            filters = (
                [None]
                if read is None
                else [
                    (column, batch)
                    for column, values in (
                        (_DLT_LOAD_ID_COLUMN, read.loads),
                        (DOCUMENT_ID_COLUMN, read.ids),
                    )
                    for batch in id_batches(values)
                ]
            )
            for column_in in filters:
                rows.extend(
                    await _read_single_table(
                        conn=conn,
                        table_name=table_name,
                        table_info=staged.schema[table_name],
                        primary_key=primary_key,
                        dataset_name=staged.dataset_name,
                        dlt_db_name=staged.dlt_db_name,
                        relational_config=staged.relational_config,
                        column_in=column_in,
                    )
                )
    return DltRows(rows, loaded_tables=staged.schema)


async def blank_staged_documents(staged: StagedSource, ids_by_table: dict[str, list]) -> None:
    """Replace the ``content`` of these staged document rows, by table and row id, with
    ``BLANKED_CONTENT`` (``BLANK_STAGED_CONTENT_ATTR``). Under the staging locks, so no
    load is writing the rows. The space is reused by later loads; nothing is vacuumed."""
    from cognee.modules.data.methods.get_existing_data_ids import id_batches

    if not any(ids_by_table.values()):
        return
    async with (
        _staging(staged.pipeline_name, staged.dlt_db_name),
        _staging_connection(staged) as conn,
    ):
        for table_name, ids in ids_by_table.items():
            table = _qualified_table(staged.relational_config, table_name)
            for batch in id_batches(list(ids)):
                await conn.execute(
                    text(
                        f"UPDATE {table} SET content = :blank "
                        f"WHERE {_quote_identifier(DOCUMENT_ID_COLUMN)} IN :ids "
                        "AND content <> :blank"
                    ).bindparams(bindparam("ids", value=batch, expanding=True)),
                    {"blank": BLANKED_CONTENT},
                )


def _document_loads_schema(staged: StagedSource) -> str | None:
    """The schema dlt staged the source's tables in (PostgreSQL); None on SQLite.

    Read from a staged table's name: dlt normalizes the dataset name its own way, which
    ``_to_safe_ident`` does not reproduce (``a__b`` becomes ``a_b``).
    """
    if staged.relational_config.db_provider == "sqlite":
        return None
    return next(iter(staged.schema)).split(".", 1)[0]


def _document_loads_table(staged: StagedSource) -> str:
    schema_name = _document_loads_schema(staged)
    table = _quote_identifier(_DOCUMENT_LOADS_TABLE)
    return table if schema_name is None else f"{_quote_identifier(schema_name)}.{table}"


async def committed_document_loads(staged: StagedSource, dataset_id: UUID) -> set[tuple[str, str]]:
    """The (table, dlt load) pairs of this pipeline whose rows cognee committed into the dataset
    under the current ``DOCUMENT_MAPPING_VERSION``."""
    schema_name = _document_loads_schema(staged)
    async with _staging_connection(staged) as conn:
        exists = await conn.run_sync(
            lambda sync_conn: inspect(sync_conn).has_table(
                _DOCUMENT_LOADS_TABLE, schema=schema_name
            )
        )
        if not exists:
            return set()
        result = await conn.execute(
            text(
                f"SELECT table_name, load_id FROM {_document_loads_table(staged)} "
                "WHERE pipeline_name = :name AND dataset_id = :dataset "
                "AND mapping_version = :version"
            ),
            {
                "name": staged.pipeline_name,
                "dataset": str(dataset_id),
                "version": DOCUMENT_MAPPING_VERSION,
            },
        )
        return {(row[0], row[1]) for row in result}


async def record_committed_document_loads(
    staged: StagedSource, dataset_id: UUID, loads: frozenset[tuple[str, str]]
) -> None:
    """Record the (table, dlt load) pairs the staged rows of this sync's tables carry.

    They replace the previous pairs of those tables only, whatever mapping version those
    were recorded under: one dlt load writes several tables, and a sync reads just the
    tables of its selected resources. Every pair was
    read and committed by this sync or an earlier one; a load that lands after this sync
    read the keys is not among them, so the next sync reads it, whatever its id's order.
    """
    table = _document_loads_table(staged)
    params = {"name": staged.pipeline_name, "dataset": str(dataset_id)}
    async with _staging_connection(staged) as conn:
        await conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {table} (pipeline_name VARCHAR NOT NULL, "
                "dataset_id VARCHAR NOT NULL, table_name VARCHAR NOT NULL, "
                "load_id VARCHAR NOT NULL, mapping_version INTEGER NOT NULL, "
                "PRIMARY KEY (pipeline_name, dataset_id, table_name, load_id, mapping_version))"
            )
        )
        await conn.execute(
            text(
                f"DELETE FROM {table} WHERE pipeline_name = :name AND dataset_id = :dataset "
                "AND table_name IN :tables"
            ).bindparams(bindparam("tables", value=list(staged.schema), expanding=True)),
            params,
        )
        if loads:
            await conn.execute(
                text(
                    f"INSERT INTO {table} "
                    "(pipeline_name, dataset_id, table_name, load_id, mapping_version) "
                    "VALUES (:name, :dataset, :table_name, :load_id, :version)"
                ),
                [
                    {
                        **params,
                        "table_name": table_name,
                        "load_id": load_id,
                        "version": DOCUMENT_MAPPING_VERSION,
                    }
                    for table_name, load_id in sorted(loads)
                ],
            )


async def _read_rows_from_tables(
    dlt_db_name: str,
    dataset_name: str,
    schema: dict,
    primary_key: str | None,
    relational_config,
    max_rows_per_table: int = 0,
) -> list[DltRowData]:
    """Read rows from the dlt database tables and return DltRowData objects."""
    async_engine = create_async_engine(_staging_url(relational_config, dlt_db_name, dataset_name))
    row_data_list = []

    try:
        async with async_engine.connect() as conn:
            for table_name, table_info in schema.items():
                try:
                    table_rows = await _read_single_table(
                        conn=conn,
                        table_name=table_name,
                        table_info=table_info,
                        primary_key=primary_key,
                        dataset_name=dataset_name,
                        dlt_db_name=dlt_db_name,
                        relational_config=relational_config,
                        max_rows=max_rows_per_table,
                    )
                    row_data_list.extend(table_rows)
                except Exception as e:
                    logger.error(
                        "Failed to read table '%s' from DLT database '%s': %s",
                        table_name,
                        dlt_db_name,
                        e,
                    )
                    raise
    finally:
        await async_engine.dispose()

    return row_data_list


async def _read_single_table(
    conn,
    table_name: str,
    table_info: dict,
    primary_key: str | None,
    dataset_name: str,
    dlt_db_name: str,
    relational_config,
    max_rows: int = 0,
    column_in: tuple[str, list] | None = None,
    select: Any | None = None,
) -> list[DltRowData]:
    """Read rows from a single table and return DltRowData objects.

    At most ``max_rows`` rows are read.  Pass 0 or a negative value to
    read all rows (no limit). With ``column_in`` (column, values), only the
    rows whose column holds one of the values. With ``select``, a statement of the
    caller's that returns rows of this table, the rows it returns; the key and
    detection hash it may add to them (``dlt_row_state``) are kept on each row.
    """
    foreign_keys = table_info.get("foreign_keys", [])

    raw_columns = _own_columns(table_info)
    if isinstance(raw_columns, list):
        column_names = [c["name"] for c in raw_columns]
    else:
        column_names = list(raw_columns.keys())

    # Auto-detect primary key with validation
    pk_columns = _resolve_primary_key(primary_key, table_info, column_names, table_name)

    # Compute schema hash for evolution detection
    schema_hash = _compute_schema_hash(raw_columns)

    # For PostgreSQL, dlt uses dataset_name as schema prefix;
    # for SQLite, dlt uses a separate database file and tables have no prefix.
    query = f"SELECT * FROM {_qualified_table(relational_config, table_name)}"
    if column_in is not None:
        query += f" WHERE {_quote_identifier(column_in[0])} IN :values"
    if max_rows > 0:
        query += f" LIMIT {int(max_rows)}"
    statement = text(query)
    if column_in is not None:
        statement = statement.bindparams(
            bindparam("values", value=list(column_in[1]), expanding=True)
        )
    if select is not None:
        statement = select

    result = await conn.execute(statement)
    rows = result.mappings().all()

    # Validate PK uniqueness
    if rows:
        pk_values = [_key_value(row, pk_columns) for row in rows]
        pk_counts = Counter(pk_values)
        duplicates = {v: c for v, c in pk_counts.items() if c > 1}
        if duplicates:
            dup_sample = dict(list(duplicates.items())[:5])
            logger.warning(
                "Table '%s': primary key '%s' has %d duplicate values "
                "(sample: %s). Rows with duplicate PKs will overwrite each other "
                "during upsert. Consider specifying a unique primary_key.",
                table_name,
                ", ".join(pk_columns),
                len(duplicates),
                dup_sample,
            )

    row_data_list = []
    for row in rows:
        row_dict = {k: v for k, v in row.items() if not _is_dlt_column(k)}
        row_key = row_dict.pop(_ROW_KEY_COLUMN, None)
        detection_hash = row_dict.pop(_DETECTION_HASH_COLUMN, None)
        fk_target_keys = {
            int(column.removeprefix(_FK_TARGET_KEY_PREFIX)): row_dict.pop(column)
            for column in list(row_dict)
            if column.startswith(_FK_TARGET_KEY_PREFIX)
        }
        pk_value = _key_value(row_dict, pk_columns)

        content_hash = _row_content_hash(row_dict)

        row_data_list.append(
            DltRowData(
                table_name=table_name,
                primary_key_columns=pk_columns,
                primary_key_value=pk_value,
                row_data=row_dict,
                content_hash=content_hash,
                schema_info=raw_columns,
                schema_hash=schema_hash,
                foreign_keys=foreign_keys,
                dlt_db_name=dlt_db_name,
                dataset_name=dataset_name,
                row_key=row_key,
                detection_hash=detection_hash,
                fk_target_keys=fk_target_keys or None,
            )
        )

    return row_data_list


def _own_columns(table_info: dict):
    """A staged table's columns as its schema lists them, without dlt's bookkeeping
    columns, which are left out of the row data too.

    extract_schema() returns columns as a list of dicts for SQLite
    (e.g. [{"name": "col", "type": "TEXT"}, ...]) or a dict for Postgres.
    """
    raw_columns = table_info.get("columns", [])
    if isinstance(raw_columns, list):
        return [c for c in raw_columns if not _is_dlt_column(c["name"])]
    return {k: v for k, v in raw_columns.items() if not _is_dlt_column(k)}


def _choose_primary_key(provided_pk: str | None, table_info: dict, column_names: list) -> list[str]:
    """The columns a table's rows are keyed on: the caller's column when the table has it,
    else the schema's key, else ``id``, else the first column.

    A composite key is every one of its columns; the fallbacks are one column.
    """
    if provided_pk and provided_pk in column_names:
        return [provided_pk]
    schema_pk = table_info.get("primary_key")
    if schema_pk:
        return list(schema_pk) if isinstance(schema_pk, list) else [schema_pk]
    if "id" in column_names or not column_names:
        return ["id"]
    return [column_names[0]]


def _resolve_primary_key(
    provided_pk: str | None,
    table_info: dict,
    column_names: list,
    table_name: str = "",
) -> list[str]:
    """``_choose_primary_key``, saying when the key is a guess."""
    chosen = _choose_primary_key(provided_pk, table_info, column_names)
    if provided_pk and provided_pk in column_names:
        return chosen

    if provided_pk:
        logger.warning(
            "Table '%s': provided primary_key '%s' not found in columns %s. "
            "Falling back to auto-detection.",
            table_name,
            provided_pk,
            column_names,
        )
    if table_info.get("primary_key"):
        return chosen
    if "id" in column_names:
        logger.info("Table '%s': no explicit primary key found, using 'id' column.", table_name)
    elif column_names:
        logger.warning(
            "Table '%s': no primary key detected, falling back to first column '%s'. "
            "This may cause incorrect upsert behavior if values are not unique. "
            "Specify primary_key explicitly for reliable deduplication.",
            table_name,
            column_names[0],
        )
    return chosen


def _key_value(row, key_columns: list[str]) -> str:
    """A row's primary key value: its key columns' values, joined with ":"."""
    return ":".join(str(row[column]) for column in key_columns)


# Identity map over the identifier alphabet. Rebuilding the sanitized name from
# these constant strings (dict values, not the input) makes the whitelist
# guarantee visible to static dataflow analysis (CodeQL py/path-injection):
# the result provably contains no path or SQL metacharacters.
_SAFE_IDENT_CHARS = {c: c for c in "abcdefghijklmnopqrstuvwxyz0123456789_"}


async def drop_dlt_dataset(dataset_id: UUID) -> None:
    """Delete everything dlt keeps of the dataset ``dataset_id``, for a dataset deleted for good.

    Called by ``delete_dataset``, so a deleted dataset leaves no staging copy: the staging
    database (``dlt_staging_db_name``, on SQLite with its attached ``__<dataset>`` and
    ``__<dataset>_staging`` files) and, under dlt's pipelines directory, the working
    directory of every pipeline that loaded into it (state, schemas and completed load
    packages, which hold the rendered text of every row). A later sync would read the
    staged rows back. Taken under the dataset's staging lock, so no dlt run is mid-write.
    A dataset no dlt source wrote into has none of these, and nothing is deleted: on
    Postgres no maintenance connection is opened for it.

    Runs under ``claim_dlt_staging``, which waits for a dlt run on this dataset to finish.
    A delete claims the staging before it removes anything (``datasets.empty_dataset``,
    ``datasets.delete_data``), so that wait comes while the dataset is whole, and this
    drop, inside that claim, does not wait again. Another dataset's load is never waited
    for.

    Staging is keyed by dataset id, so another dataset of the same name keeps its staging
    database, pipeline state and sync cursors. Staging written before it was keyed by id
    (``dlt_database_<dataset name>``) may hold several owners' tables; the migration
    ``drop_name_keyed_dlt_staging`` checks ownership before moving it. Deleting a
    dataset here never touches name-keyed staging.

    An earlier release staged every source with no pipeline scope (database and CSV
    sources) through one ``ingest_dlt_source`` directory shared across datasets. What is
    left of it is removed only when its last load was into this dataset; otherwise what it
    holds of this dataset stays. It also stays while its lock is held.
    """
    apply_dlt_runtime_defaults()

    db_name = dlt_staging_db_name(dataset_id)
    relational_config = get_relational_config()
    async with claim_dlt_staging(dataset_id):
        if relational_config.db_provider == "postgres":
            if await _pg_staging_exists(db_name):
                await drop_pg_database_if_exists(
                    db_name=db_name,
                    host=relational_config.db_host,
                    port=relational_config.db_port,
                    username=relational_config.db_username,
                    password=relational_config.db_password,
                )
            staging_dir = None
        else:
            staging_dir = relational_config.db_path
        await asyncio.to_thread(_delete_dlt_files, db_name, staging_dir)
        # The pipeline an earlier release shared across datasets: its lock is taken only
        # when free, so a delete never queues behind whatever holds it.
        unscoped_pipeline = _staging_lock(f"pipeline:{UNSCOPED_PIPELINE_NAME}")
        if unscoped_pipeline.try_acquire():
            try:
                await asyncio.to_thread(_delete_pipeline_dirs, db_name, unscoped=True)
            finally:
                unscoped_pipeline.release()


async def _pg_staging_exists(db_name: str) -> bool:
    """Whether the staging database exists, asked of the relational database cognee is
    already connected to. Dropping needs a connection to the server's ``postgres``
    database, which a role or pooler limited to cognee's own database cannot open."""
    from cognee.infrastructure.databases.relational import get_relational_engine

    async with get_relational_engine().engine.connect() as connection:
        return bool(
            await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": db_name}
            )
        )


def _delete_dlt_files(db_name: str, staging_dir: str | None) -> None:
    """Remove a dataset's SQLite staging files (``staging_dir``) and the directories of the
    pipelines that are its own."""
    from pathlib import Path

    if staging_dir is not None:
        # The database and every dataset dlt attached to it (``__<dataset>``,
        # ``__<dataset>_staging``). The name ends in the dataset id, so the prefix matches
        # no other dataset's files.
        Path(staging_dir, db_name).unlink(missing_ok=True)
        for attached in Path(staging_dir).glob(f"{db_name}__*"):
            attached.unlink()

    _delete_pipeline_dirs(db_name, unscoped=False)


def _delete_pipeline_dirs(db_name: str, *, unscoped: bool) -> None:
    """Remove the working directories of the pipelines that load into ``db_name``: the one
    every source without a scope shares (``unscoped``, under that pipeline's lock), or the
    ones of this dataset alone (under the dataset's)."""
    import shutil
    from pathlib import Path

    if dlt is None:
        return  # without the dlt extra no pipeline ran here, and its directory is unknown
    from dlt.common.pipeline import get_dlt_pipelines_dir

    # Only the directories pipeline_name_for_source names: dlt's pipelines directory is
    # shared with the host's own pipelines. A pipeline's state names the destination it
    # loads into, which get_dlt_destination names after the staging database.
    pipelines = Path(get_dlt_pipelines_dir())
    for pipeline_dir in pipelines.glob("ingest_dlt_*"):
        if (pipeline_dir.name == UNSCOPED_PIPELINE_NAME) != unscoped:
            continue
        state_path = pipeline_dir / "state.json"
        if state_path.is_file() and _pipeline_destination(state_path) == db_name:
            shutil.rmtree(pipeline_dir)


def _pipeline_destination(state_path) -> str | None:
    """The destination a dlt pipeline loads into, or ``None`` for a state dlt did not write.

    dlt writes its state atomically, so a file that cannot be read as a state object
    (truncated, not UTF-8, unreadable) is not a pipeline of ours and is skipped.
    """
    try:
        state = json.loads(state_path.read_text())
    except (ValueError, OSError):
        return None
    return state.get("destination_name") if isinstance(state, dict) else None


def _to_safe_ident(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", s).strip("_").lower()
    s = "".join(_SAFE_IDENT_CHARS.get(ch, "_") for ch in s)
    if not s:
        raise InvalidDLTArgumentError(message="Invalid dataset name given for dlt ingestion.")
    # dlt uses this name as its staging dataset, which on Postgres is a schema,
    # and Postgres reserves the ``pg_`` prefix for system schemas. A merge load
    # also writes to a ``<name>_staging`` schema, so the bare name ``pg`` is
    # reserved too. ``information_schema`` exists in every Postgres database and
    # belongs to the bootstrap superuser: dlt sees the schema and creates the
    # dataset's tables inside it, which a non-superuser role is denied. Such a
    # name is prefixed like one that starts with a digit, on every destination,
    # so a dataset stages under one name whatever the relational provider.
    if s[0].isdigit() or s == "pg" or s.startswith("pg_") or s == "information_schema":
        s = f"d_{s}"
    return s[:63]


async def migrate_dlt_database(data: list[Data]):
    """Legacy function for migrating dlt database schema to graph database."""
    from cognee.infrastructure.databases.graph.get_graph_engine import get_graph_engine
    from cognee.infrastructure.files.utils.open_data_file import open_data_file
    from cognee.tasks.ingestion.migrate_relational_database import migrate_relational_database

    graph_engine = await get_graph_engine()

    data_object = data[0]

    async def read_json_file(path: str):
        async with open_data_file(path, "r", encoding="utf-8") as f:
            return json.load(f)

    schema = await read_json_file(data_object.raw_data_location)

    await migrate_relational_database(graph_db=graph_engine, schema=schema)
