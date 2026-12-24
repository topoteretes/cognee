"""Shared utilities for DLT ingestion."""

import json
import os
import time
from collections.abc import Callable
from typing import TypeVar

_T = TypeVar("_T")

# A dlt source sets this attribute to opt into the "document" ingestion path:
# each row becomes a text document that flows through normal cognify (LLM entity
# extraction), instead of the default relational schema-context path. The value
# is the ``system_metadata["source"]`` tag used for that source's rows. This
# lets resolve_dlt_sources stay connector-agnostic — a connector declares its
# own nature rather than the shared engine hard-coding connector names.
DOCUMENT_SOURCE_ATTR = "cognee_document_source"

# Opt-in namespace for connectors whose incremental state must survive
# alternating destination datasets. Unrelated DLT sources keep their contract.
PIPELINE_SCOPE_ATTR = "cognee_pipeline_scope"

# Set by ``empty_resource`` to the name of the table it forgets: the load that follows also
# removes the table's merge staging copy and its pipeline's older state rows.
FORGET_TABLE_ATTR = "cognee_forget_table"

# The database a connection-string source reads (a SQLite file's name, a server
# database's name), so its table nodes can say which database they belong to.
SOURCE_LABEL_ATTR = "cognee_source_label"

# Opt-in for a document source (a connector): once cognee stores a document, the
# ``content`` of its staged row is replaced by ``BLANKED_CONTENT``. The row stays, with its
# key and its load, so a merge load still finds it and a sync still sees the record is
# there; only the text, which the stored document holds, is given up. A document that is
# forgotten in cognee afterwards is not built again from staging: the source has to send
# the record again. Not for a source whose staged rows are read back for their text.
BLANK_STAGED_CONTENT_ATTR = "cognee_blank_staged_content"
BLANKED_CONTENT = "[cognee: the document is stored; its staged text was removed]"
# On a stored document that waits for a staged revision: blank the row once it is built.
BLANK_STAGED_KEY = "blank_staged_content"


def blanks_staged_content(dlt_source) -> bool:
    """Whether ``dlt_source`` asks for its staged text to be blanked once it is stored."""
    return bool(getattr(dlt_source, BLANK_STAGED_CONTENT_ATTR, False))


# The tables of a source that are read by a cursor (``cursor_columns``), each with the
# resource that reads the keys of all its rows: {table resource name: keys resource name}.
# A cursor table is staged with the rows that are new since the last sync only, so the
# rows that left the source are found by their keys.
CURSOR_TABLES_ATTR = "cognee_cursor_tables"
# What the staging table of such a keys resource is named, before the table's own name.
KEYS_TABLE_PREFIX = "cognee_keys_of_"
# The name a table source's manifest is stored under, when it is not the dlt source's own:
# dlt names every connection-string source ``sql_database``, so each database carries a
# name of its own here (``create_dlt_source._database_source_name``).
SOURCE_NAME_ATTR = "cognee_source_name"
# The name every connection-string source was stored under before each database got one
# of its own: dlt's name for a ``sql_database`` source, which a caller's own such source
# still has.
LEGACY_DATABASE_SOURCE_NAME = "sql_database"
# Set on a source cognee built from every table of a database (a connection string
# without a ``query``): its resources are the tables the database has now. Of any other
# source the tables a load did not read are not known to be gone: it may be part of one
# (a ``query`` on one table, some of a dlt source's resources).
WHOLE_SOURCE_ATTR = "cognee_whole_source"


def whole_source_tables(dlt_source) -> frozenset[str] | None:
    """The tables a source built from a whole database has now, named as dlt stages them;
    None for a source that may be part of one (``WHOLE_SOURCE_ATTR``)."""
    if not getattr(dlt_source, WHOLE_SOURCE_ATTR, False):
        return None
    naming = dlt_source.schema.naming
    return frozenset(naming.normalize_table_identifier(name) for name in dlt_source.resources)


# Key in a table source's stored system_metadata: the tables an earlier manifest of the
# source had that the stored one no longer has, whose table nodes the graph may still
# hold. Cognify removes them (``purge_stale_dlt_source_artifacts``).
REMOVED_TABLES_KEY = "removed_tables"


def tables_not_among(table_names, tables) -> set[str]:
    """The ``table_names`` that are neither one of ``tables`` nor made of one. A name may
    carry the staging schema in front (PostgreSQL). A table dlt made of a nested value
    (``<table>__<field>``) goes with its table."""
    bare_tables = {name.split(".")[-1] for name in tables}

    def among(table_name: str) -> bool:
        bare = table_name.split(".")[-1]
        return bare in bare_tables or any(bare.startswith(f"{name}__") for name in bare_tables)

    return {table_name for table_name in table_names if not among(table_name)}


def tables_gone_from_source(stored_tables, source_tables: frozenset[str] | None) -> set[str]:
    """The tables stored for a source that it no longer has: dropped, or renamed.

    ``source_tables`` are the tables the source has now (``whole_source_tables``); with
    None nothing is known to be gone. A table dlt made of a nested value stays while its
    table does (``tables_not_among``).
    """
    if source_tables is None:
        return set()
    return tables_not_among(stored_tables, source_tables)


def table_source_name(source, dataset_name: str) -> str:
    """The name a table source's manifest is stored under in a dataset."""
    return getattr(source, SOURCE_NAME_ATTR, None) or getattr(source, "name", None) or dataset_name


# The pipeline every source without a scope (database and CSV sources) staged through
# before each got a pipeline of its own dataset: one working directory shared across
# datasets, whose lock a load held for its whole run, so one long load held up every other
# such load in the process, another dataset's included. Nothing loads through it any more;
# ``drop_dlt_dataset`` still removes what an earlier release left in it.
UNSCOPED_PIPELINE_NAME = "ingest_dlt_source"


def pipeline_name_for_source(source, dataset_id) -> str:
    """The dlt pipeline a source stages through: one per scope and dataset.

    A connector names its scope (``PIPELINE_SCOPE_ATTR``). Any other source (a database, a
    CSV file, a caller's own dlt source) is scoped by the name its manifest is stored under
    (``table_source_name``), so each database has a pipeline, and so a cursor, of its own.
    A load into one dataset never waits for a load into another. Two sources of one dataset
    still load one after the other: both hold that dataset's staging lock.

    A source the shared pipeline loaded before starts under its own with no dlt state. A
    ``replace`` load, the default, has none to lose. An incremental one reads its source
    from the start once: a ``merge`` load writes the same rows again, an ``append`` load
    adds them to the staged table a second time.
    """
    scope = getattr(source, PIPELINE_SCOPE_ATTR, None)
    if not isinstance(scope, str) or not scope:
        scope = f"source:{table_source_name(source, '')}"
    return pipeline_name_for_scope(scope, dataset_id)


def pipeline_name_for_scope(scope: str, dataset_id) -> str:
    """The dlt pipeline of one scope in one dataset. Keyed by the dataset id, not its name:
    same-named datasets of two owners would share one pipeline's state and sync cursor."""
    from hashlib import sha256

    digest = sha256(json.dumps([str(dataset_id), scope]).encode()).hexdigest()[:32]
    return f"ingest_dlt_{digest}"


# Community/cloud hosts can refuse unsafe older cores before ingestion starts.
# Version 1 scopes cleanup by staging table and handles a confirmed empty table.
# Version 2 reads the per-row node_set column (NODE_SET_COLUMN).
# Version 3 reads the per-row structure column (STRUCTURE_COLUMN).
# Version 4 keeps a document's id when its row changes.
DOCUMENT_SYNC_VERSION = 4

# A document-mode row may carry its own node sets in this column, as a JSON
# list of names (see resolve_dlt_sources._row_node_set). Every name is
# namespaced under the source tag, so a row can never name one of cognee's
# own node sets. The type hint is applied at load time so dlt stores the list
# on the row as json instead of normalizing it into a child table.
NODE_SET_COLUMN = "cognee_node_set"
NODE_SET_COLUMN_HINT = {NODE_SET_COLUMN: {"data_type": "json", "nullable": True}}

# A document-mode row may say where it sits in its source's tree in this column:
# ``{"ancestors": [{"kind", "id", "name"?, "document"?}, ...]}``, nearest parent
# first, empty for a row at the top. A ``"document": true`` entry is another row of
# this source and table (its ``id`` column) and ends the list; any other entry is a
# container with no row of its own (a database, a folder). Never hashed, so a move
# keeps the row's data_id. Loaded as json for the same reason as the node set column.
STRUCTURE_COLUMN = "cognee_structure"
STRUCTURE_COLUMN_HINT = {STRUCTURE_COLUMN: {"data_type": "json", "nullable": True}}
DOCUMENT_COLUMN_HINTS = {**NODE_SET_COLUMN_HINT, **STRUCTURE_COLUMN_HINT}


def guarded_rows(rows, check_active=None):
    """Check authorization before each extraction step and before publishing it.

    Hosts run extraction on a worker thread and supply a synchronous bridge to
    their credential store. Standalone SDK sources need no such callback.
    """
    iterator = iter(rows)
    while True:
        if check_active is not None:
            check_active()
        try:
            row = next(iterator)
        except StopIteration:
            if check_active is not None:
                check_active()
            return
        if check_active is not None:
            check_active()
        yield row


def with_retries(
    attempt: Callable[[], _T],
    *,
    retry_on: tuple[type[BaseException], ...],
    delay: Callable[[BaseException, int], float | None],
    attempts: int,
    check_active: Callable[[], None] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> _T:
    """Run one provider request, retried by the connector's own policy.

    ``attempt`` makes one request. An error of a ``retry_on`` class is retried after
    ``delay(error, number)`` seconds unless it was the last of ``attempts`` or ``delay`` answers
    ``None``; then it is raised as it is. ``check_active`` runs before every wait and every
    retry, never before a first attempt, and what it raises propagates as it is.
    """
    for number in range(attempts):
        if number and check_active is not None:
            check_active()
        try:
            return attempt()
        except retry_on as error:
            if number == attempts - 1:
                raise
            wait = delay(error, number)
            if wait is None:
                raise
        if check_active is not None:
            check_active()
        (sleep or time.sleep)(wait)
    raise ValueError("with_retries needs at least one attempt")


class BearerAuth:
    """``Authorization: Bearer`` as a requests auth object.

    A header passed in ``headers`` is replaced by a ``~/.netrc`` entry for the host, because
    requests consults netrc when no ``auth`` is given; an auth object turns that off and leaves
    the rest of the environment (proxies, CA bundle) as it is.
    """

    def __init__(self, token: str):
        self._token = token

    def __call__(self, request):
        request.headers["Authorization"] = f"Bearer {self._token}"
        return request

    def __repr__(self) -> str:
        return "BearerAuth(<redacted>)"


def bearer_token(value: object, label: str) -> str:
    """``value`` stripped, or ``ValueError`` naming ``label`` when requests would reject it as a
    header value. requests names the value of a header it rejects, so the message never
    echoes it."""
    token = value.strip() if isinstance(value, str) else ""
    if (
        not token
        or not token.isascii()
        or not token.isprintable()
        or any(c.isspace() for c in token)
    ):
        raise ValueError(f"The {label} is empty or has an invalid format")
    return token


# What became of the cleanup a dlt add owes: forgetting the documents and rows that left the
# source. Reported on the add's result as ``dlt_cleanup``; any value but the first means
# data removed upstream is still in the dataset, and names what to do about it.
DLT_CLEANUP_COMPLETED = "completed"
# The add ran in the background: sync the source again in the foreground.
DLT_CLEANUP_SKIPPED_BACKGROUND = "skipped_background"
# The add did not complete, so nothing proves its replacement rows are stored: fix the
# failure and sync again.
DLT_CLEANUP_SKIPPED_RUN_NOT_COMPLETED = "skipped_run_not_completed"
# The caller may write to the dataset but not delete from it: sync again as a user with
# delete permission.
DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION = "skipped_no_delete_permission"
# Some records could not be deleted (logged with their ids): the next sync retries them.
DLT_CLEANUP_INCOMPLETE = "incomplete"
# A table source loaded empty and its record is kept, since nothing tells a source that
# lost its rows from one read at the wrong moment or from the wrong place: sync again
# with ``forget_empty_source`` (``dlt_config``) to forget it.
DLT_CLEANUP_SKIPPED_EMPTY_SOURCE = "skipped_empty_source"
# The tables read are empty, but the source's record holds tables this load did not read,
# so the record is kept whole: sync the whole source.
DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ = "skipped_empty_partial_read"
# Worst last: an add with several sources reports the worst outcome of any of them.
_DLT_CLEANUP_SEVERITY = (
    DLT_CLEANUP_COMPLETED,
    DLT_CLEANUP_SKIPPED_EMPTY_PARTIAL_READ,
    DLT_CLEANUP_SKIPPED_EMPTY_SOURCE,
    DLT_CLEANUP_INCOMPLETE,
    DLT_CLEANUP_SKIPPED_NO_DELETE_PERMISSION,
)


def worst_dlt_cleanup(*outcomes: str) -> str:
    """The outcome to report for several cleanups of one add."""
    return max(outcomes, key=_DLT_CLEANUP_SEVERITY.index)


def document_source_tag(item) -> str | None:
    """Return the document-source tag a dlt source opted into, else ``None``."""
    tag = getattr(item, DOCUMENT_SOURCE_ATTR, None)
    return tag if isinstance(tag, str) and tag else None


def document_write_disposition(source) -> str | None:
    """The write disposition a document source runs under when the caller names none.

    ``None``, each resource's own, when every selected resource declares
    ``merge``; ``"replace"`` otherwise. dlt reports a resource that declares
    nothing as ``append``, the same as one that declares it, so only a declared
    ``merge`` can be told apart and kept; ``append`` needs the caller's argument.
    """
    selected = getattr(source, "selected_resources", None)
    resources = list(selected.values()) if selected is not None else [source]
    return None if resources and all(_declares_merge(r) for r in resources) else "replace"


def _declares_merge(resource) -> bool:
    disposition = getattr(resource, "write_disposition", None)
    if isinstance(disposition, dict):  # merge with a strategy: {"disposition": "merge", ...}
        disposition = disposition.get("disposition")
    return disposition == "merge"


def apply_dlt_runtime_defaults() -> None:
    """Set cognee's defaults for dlt's own settings in the environment.

    Called before cognee builds a dlt source or pipeline: dlt reads its telemetry
    setting once, when its runtime first starts (``sql_database()`` starts it), and
    ``dlt.config`` set afterwards does not reach it, so only the environment, set
    first, does. A value already in the environment is kept; one set only in dlt's
    ``config.toml`` is not seen (reading it would start the runtime) and is
    overridden. A process that used dlt before cognee's first dlt call has already
    started dlt's telemetry: set ``RUNTIME__DLTHUB_TELEMETRY=false`` yourself.

    - ``RUNTIME__DLTHUB_TELEMETRY=false`` when ``TELEMETRY_DISABLED`` is set, so
      cognee's switch also stops the events dlt posts to dltHub on every run.
    - ``LOAD__DELETE_COMPLETED_JOBS=true``: dlt keeps every completed load package,
      with the rendered text of every row, under its pipelines directory, outside
      cognee's data root, so a forgotten or deleted record stays on disk. A failed
      package is kept either way, for the retry.
    - ``LOAD__TRUNCATE_STAGING_DATASET=true``: a merge load writes its rows to
      ``<dataset>_staging`` first and dlt leaves them there, a second copy of the
      text of every row of the last load that nothing reads. dlt empties those tables
      once the load is done.
    """
    if os.getenv("TELEMETRY_DISABLED"):
        os.environ.setdefault("RUNTIME__DLTHUB_TELEMETRY", "false")
    os.environ.setdefault("LOAD__DELETE_COMPLETED_JOBS", "true")
    os.environ.setdefault("LOAD__TRUNCATE_STAGING_DATASET", "true")


def metadata_source(metadata) -> str | None:
    """Extract the ``source`` field from system metadata.

    Accepts a dict, a JSON string, or an object with a ``system_metadata``
    attribute (a Data record / DataItem). Returns None when the source cannot
    be determined. Deliberately never reads external_metadata: that field is
    user-writable, and routing/deletion decisions must not key on user bytes.

    Shared reader for every system_metadata["source"] check (DLT here, code
    files in cognee.tasks.code_graph.code_files) so the tag is parsed one way.
    """
    meta = getattr(metadata, "system_metadata", metadata)
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (json.JSONDecodeError, TypeError):
            return None
    if isinstance(meta, dict):
        return meta.get("source")
    return None


def is_dlt_sourced(metadata) -> bool:
    """Check whether system_metadata indicates a legacy per-row DLT item (source == "dlt")."""
    return metadata_source(metadata) == "dlt"


def is_dlt_source_manifest(metadata) -> bool:
    """Check whether system_metadata indicates a DLT source manifest (source == "dlt_source")."""
    return metadata_source(metadata) == "dlt_source"


async def load_dlt_manifest(raw_data_location: str) -> dict:
    """Load a DLT source manifest from storage.

    Single reader of the DLT source manifest format written by
    ``resolve_dlt_sources._build_source_manifest_item``.
    """
    from cognee.infrastructure.files.utils.open_data_file import open_data_file

    async with open_data_file(raw_data_location, mode="r", encoding="utf-8") as file:
        return json.loads(file.read())


def manifest_row_revision(row: dict, foreign_keys: list, node_set: list[str]) -> str:
    """Hash of what cognee emits for one manifest row, apart from the rows it points at.

    Its text, its value cells and its time cells, which the selections of ``add()``
    decide, its table's foreign-key definitions, and the node sets the source is added
    under (``node_set``), which every row of it belongs to. Not the ids of the rows its
    foreign keys resolve to: when such a row changes, only the edge to it is written again
    (``extract_dlt_source_edges``), not this row.
    """
    import hashlib

    emitted = {
        "text": row.get("text"),
        "column_values": row.get("column_values") or {},
        "timestamps": row.get("timestamps") or {},
        "foreign_keys": foreign_keys,
        "node_set": sorted(node_set),
    }
    return hashlib.sha256(json.dumps(emitted, sort_keys=True, default=str).encode()).hexdigest()


def column_selected(selection: dict | None, table_name: str, column: str) -> bool:
    """Whether ``selection`` ({table: [column, ...]}, "*" wildcards on either side)
    names this cell. A table named in the selection gets exactly its list — an
    empty list means none for that table — and only an unnamed table takes the
    wildcard. An empty or missing selection names nothing."""
    if not selection:
        return False
    columns = selection[table_name] if table_name in selection else selection.get("*", [])
    return "*" in columns or column in columns
