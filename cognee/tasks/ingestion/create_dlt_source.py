import csv
import hashlib
import ipaddress
import json
import os
import re
from functools import partial

from cognee.shared.logging_utils import get_logger

from .dlt_utils import (
    CURSOR_TABLES_ATTR,
    KEYS_TABLE_PREFIX,
    SOURCE_LABEL_ATTR,
    SOURCE_NAME_ATTR,
    WHOLE_SOURCE_ATTR,
    apply_dlt_runtime_defaults,
)
from .exceptions.exceptions import InvalidDLTArgumentError

logger = get_logger("create_dlt_source")

DB_CONNECTION_PATTERNS = [
    "postgresql://",
    "postgres://",
    "mysql://",
    "mysql+pymysql://",
    "sqlite:///",
    "mssql://",
    "oracle://",
]


def is_connection_string(data: str) -> bool:
    return any(data.startswith(p) for p in DB_CONNECTION_PATTERNS)


def is_csv_path(data: str) -> bool:
    return data.lower().endswith(".csv") and not data.startswith(("http://", "https://"))


def is_csv_upload(item) -> bool:
    """A file-like CSV input: an API upload (``.file`` + ``.filename``) or a
    binary handle (``.read`` + ``.name``) whose filename ends in .csv."""
    if isinstance(item, (str, bytes)):
        return False
    filename = getattr(item, "filename", None) or getattr(item, "name", None)
    if not isinstance(filename, str) or not filename.lower().endswith(".csv"):
        return False
    return hasattr(item, "file") or hasattr(item, "read")


def csv_source_name(filename: str) -> str:
    """Deterministic dlt resource name for a CSV file, derived from its
    basename stem. The manifest identity is seeded from this name, so it must
    be stable across runs and distinct across files."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_").lower()
    return safe or "csv_source"


def create_dlt_source_from_connection_string(
    connection_string: str,
    query: str | None = None,
    cursor_columns: dict[str, str] | None = None,
    primary_key: str | None = None,
):
    """Auto-generate a dlt source from a database connection string with optional SQL query filtering.

    ``resolve_foreign_keys`` makes dlt record the source's foreign keys in its schema;
    the staging tables dlt creates carry no key constraints to reflect them from.

    The connection is opened here: ``sql_database`` connects and reflects the schema
    when it is built. For a network caller it connects to the address
    :func:`_require_foreign_database_server` checked (see :func:`_pin_to_addresses`);
    a local caller's connection string reaches the driver as written. Driver errors are reported by class only — the driver message
    names the target and says whether it refused, timed out or rejected the
    credentials, which would make this call a scanner for every server it can reach.
    The full error is logged.
    """
    import sqlalchemy
    from dlt.sources.sql_database import sql_database

    from cognee.exceptions import CogneeValidationError
    from cognee.modules.operations import is_remote_caller

    _require_database_ingestion_allowed()
    apply_dlt_runtime_defaults()
    engine_kwargs: dict = {}
    if connection_string.startswith("sqlite:///"):
        connection_string = _allowed_sqlite_connection_string(connection_string)
        source_name = _database_source_name(connection_string)
    else:
        addresses = _require_foreign_database_server(connection_string)
        # Named once the string is known to be well formed, and before the host is pinned
        # to an address, which may differ per call.
        source_name = _database_source_name(connection_string)
        if is_remote_caller():
            connection_string, engine_kwargs = _pin_to_addresses(connection_string, addresses)

    try:
        source = _build_sql_source(
            sql_database,
            sqlalchemy,
            connection_string,
            query,
            engine_kwargs,
            cursor_columns,
            primary_key,
        )
        setattr(source, SOURCE_NAME_ATTR, source_name)
        return source
    except CogneeValidationError:
        raise
    except Exception as error:
        logger.warning(
            "Database source could not be opened (%s.%s): %s",
            type(error).__module__,
            type(error).__name__,
            error,
        )
        raise CogneeValidationError(
            message="The database could not be opened as a source "
            f"({type(error).__name__}); details are in the server log.",
            name="DatabaseSourceUnreachable",
        ) from error


def _build_sql_source(
    sql_database,
    sqlalchemy,
    connection_string: str,
    query: str | None,
    engine_kwargs: dict,
    cursor_columns: dict[str, str] | None = None,
    primary_key: str | None = None,
):
    # The pin travels in an engine built here: dlt takes an engine as credentials
    # across its whole supported range, and its ``engine_kwargs`` only in later
    # releases. NullPool, so no idle connection to the source outlives its use.
    credentials = (
        sqlalchemy.create_engine(connection_string, poolclass=sqlalchemy.NullPool, **engine_kwargs)
        if engine_kwargs
        else connection_string
    )
    if query:
        table_name, where_clause = _parse_sql_query(query)
        schema_name, bare_table_name = _split_schema_and_table(table_name)

        def query_adapter_callback(q, table):
            # sqlalchemy Table.name is never schema-qualified
            if table.name == bare_table_name:
                return q.where(sqlalchemy.text(where_clause))
            return q

        source_kwargs = {
            "credentials": credentials,
            "table_names": [bare_table_name],
            "query_adapter_callback": query_adapter_callback,
            "resolve_foreign_keys": True,
        }
        if schema_name:
            source_kwargs["schema"] = schema_name

        source = sql_database(**source_kwargs)
    else:
        source_kwargs = {"credentials": credentials}
        source = sql_database(credentials=credentials, resolve_foreign_keys=True)
        # Every table the database has: one that is stored and not among them is gone.
        setattr(source, WHOLE_SOURCE_ATTR, True)

    if cursor_columns:
        from dlt.sources.sql_database import sql_table

        def keys_of(table_name: str, keys: list[str]):
            """A resource that reads the key columns of every row of a table."""
            return sql_table(
                table=table_name,
                included_columns=keys,
                write_disposition="replace",
                **{name: value for name, value in source_kwargs.items() if name != "table_names"}
                | {"resolve_foreign_keys": False},
            )

        _read_by_cursor(source, cursor_columns, primary_key, keys_of)

    setattr(source, SOURCE_LABEL_ATTR, _database_label(connection_string))
    return source


def _require_cursor_value(table_name: str, column: str, row):
    """Refuse a row of a table read by a cursor that has no value in the cursor column."""
    if row.get(column) is None:
        raise InvalidDLTArgumentError(
            message=(
                f"Table '{table_name}' has a row with no value in '{column}', the column it "
                "is read by a cursor on (cursor_columns). Every row needs a value there: "
                "fill it in, or read the table without a cursor."
            )
        )
    return row


def _read_by_cursor(
    source, cursor_columns: dict[str, str], primary_key: str | None, keys_of
) -> None:
    """Make the named tables of a SQL source read only what is new since the last sync.

    ``cursor_columns`` is {table: column}; the column only grows when a row is added or
    changed. Such a table is appended to its staging table, which cognee empties once it
    has read it, so each sync stages only the rows past the last value seen (dlt keeps
    that value in the pipeline's state; a ``replace`` load would reset it on every run).
    A row that left the table is in no such load, so a second resource, built by
    ``keys_of(table, key columns)``, reads the keys of all its rows and nothing else on
    every sync (``CURSOR_TABLES_ATTR``).

    The rows at the last value seen are read again by every sync. dlt drops those whose
    key it has seen, so a row changed a second time under the same cursor value (a
    cursor that counts in seconds or days) would never be read: that is turned off
    (``primary_key=()``), and the comparison with the applied rows leaves out the ones
    that did not change. A row with no cursor value cannot be placed, and SQL leaves it
    out of every read past a value without a word: it is read (``include``) and refused
    by name. A row changed under an older value than the last one seen is never read:
    the column has to grow with every change.
    """
    import dlt

    from cognee.exceptions import CogneeValidationError

    from .ingest_dlt_source import _choose_primary_key

    cursor_tables: dict[str, str] = {}
    for table_name, column in cursor_columns.items():
        resource = source.resources.get(table_name)
        columns = resource.compute_table_schema().get("columns", {}) if resource else {}
        if column not in columns:
            raise CogneeValidationError(
                message=f"cursor_columns names '{table_name}.{column}', which the database "
                "source does not have.",
                name="UnknownCursorColumn",
            )
        keys = _choose_primary_key(
            primary_key,
            {"primary_key": [name for name, hint in columns.items() if hint.get("primary_key")]},
            list(columns),
        )
        resource.apply_hints(
            incremental=dlt.sources.incremental(
                column, primary_key=(), on_cursor_value_missing="include"
            ),
            write_disposition="append",
        )
        resource.add_map(partial(_require_cursor_value, table_name, column))
        keys_resource = keys_of(table_name, keys).with_name(f"{KEYS_TABLE_PREFIX}{table_name}")
        keys_resource.apply_hints(table_name=keys_resource.name)
        source.resources[keys_resource.name] = keys_resource
        cursor_tables[table_name] = keys_resource.name
    setattr(source, CURSOR_TABLES_ATTR, cursor_tables)


def _database_source_name(connection_string: str) -> str:
    """The name the manifest of a connection-string source is stored under: one per
    database, so two databases added to one dataset are two sources.

    Derived from the kind of database, its host, port and database (a SQLite file's
    absolute path), not from the user, password, driver or query options, so the same
    database keeps its name whoever reads it. A digest, since the name is stored on the
    record and shown with it, and the host is not for every reader of the dataset.
    """
    from sqlalchemy.engine import make_url

    url = make_url(connection_string)
    identity = [url.get_backend_name(), (url.host or "").lower(), url.port, url.database]
    return "sql_database_" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def _database_label(connection_string: str) -> str:
    """The database a connection string names, without host or credentials: a
    SQLite file's name, or the server database's name."""
    from sqlalchemy.engine import make_url

    url = make_url(connection_string)
    database = url.database or ""
    return os.path.basename(database) if url.get_backend_name() == "sqlite" else database


def _allowed_sqlite_connection_string(connection_string: str) -> str:
    """Return the SQLite connection string with its file path made absolute, or
    raise when the file is one cognee must not read as a source.

    A SQLite file has no credentials, so whoever names it reads it. Refused:
    files inside cognee's own storage (every tenant's users, ACLs and data), files
    outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS when that allowlist is set, and paths
    that are not an existing regular file: the driver creates a missing file when
    it connects, and ingestion must never write one.
    """
    from cognee.exceptions import CogneeValidationError
    from cognee.infrastructure.files.utils.local_path_safety import (
        get_cognee_internal_roots,
        is_within_roots,
        resolve_local_path,
    )

    # Parsed with the same parser the connection uses, so the path checked here
    # is the path that gets opened.
    url = _parse_connection_string(connection_string)
    # `uri=true` makes SQLite read the path as a `file:` URI, a second path
    # syntax; refuse it rather than parse it.
    if "uri" in url.query:
        raise CogneeValidationError(
            message="SQLite connection strings with the 'uri' option are not supported.",
            name="SqliteSourceRefused",
        )
    if not url.database:
        # In-memory database: there is no file to read.
        return connection_string

    # realpath, not abspath: a symlink is resolved to the file it points at.
    database_path = os.path.realpath(os.path.expanduser(url.database))
    if is_within_roots(database_path, get_cognee_internal_roots()):
        raise CogneeValidationError(
            message="This SQLite file is part of cognee's own storage and cannot be "
            "ingested as a source.",
            name="SqliteSourceRefused",
        )
    try:
        resolve_local_path(database_path)
    except ValueError as error:
        raise CogneeValidationError(
            message="This SQLite file is outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS.",
            name="SqliteSourceRefused",
        ) from error
    # Checked last, so a path cognee refuses anyway tells nothing about the disk.
    if not os.path.isfile(database_path):
        raise CogneeValidationError(
            message="The SQLite connection string must name an existing database file.",
            name="SqliteSourceRefused",
        )

    return url.set(database=database_path).render_as_string(hide_password=False)


ALLOW_DATABASE_INGESTION_ENV = "ALLOW_DATABASE_INGESTION"
ALLOW_PRIVATE_DATABASE_HOSTS_ENV = "ALLOW_PRIVATE_DATABASE_HOSTS"

# What ``ALLOW_PRIVATE_DATABASE_HOSTS`` admits for network callers: loopback, the
# private IPv4 ranges, carrier-grade NAT (Tailscale) and IPv6 unique-local.
# Link-local (the cloud metadata address), reserved, multicast and unspecified
# addresses stay refused whatever the setting: no database lives there.
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
        "::1/128",
        "fc00::/7",
    )
)

# Default ports of the network schemes ``DB_CONNECTION_PATTERNS`` accepts, for
# comparing a connection string that omits its port with cognee's own servers.
_DEFAULT_PORTS = {
    "postgresql": 5432,
    "postgres": 5432,
    "mysql": 3306,
    "mssql": 1433,
    "oracle": 1521,
}

# The only driver options a network connection string may carry. Every driver
# option is handed to the driver, and several move the connection elsewhere or
# make it read server files: libpq's host / hostaddr / port / service / passfile /
# sslkey, pymysql's unix_socket / read_default_file, pyodbc's driver. An
# allowlist keeps up with drivers; a blocklist would not.
_ALLOWED_OPTIONS = frozenset({"sslmode", "connect_timeout", "application_name", "charset"})


def _require_database_ingestion_allowed() -> None:
    """Refuse connection-string sources unless ``ALLOW_DATABASE_INGESTION`` allows them.

    The server connects with its own network position, so a caller who can name a
    database can read any one the server reaches. Unset (the default), the SDK, CLI
    and MCP server over stdio may ingest a database, and a network caller (an API
    request, MCP over sse / streamable http) may not: those callers are whoever
    can reach the server. ``true`` (or ``1``, ``yes``, ``on``) allows every
    caller; any other set value, a misspelling included, refuses all.
    """
    from cognee.exceptions import CogneeValidationError
    from cognee.modules.operations import is_remote_caller
    from cognee.tasks.web_scraper.ssrf_protection import opt_in_setting

    allowed = opt_in_setting(ALLOW_DATABASE_INGESTION_ENV)
    if allowed is None:
        if is_remote_caller():
            raise CogneeValidationError(
                message="Ingesting a database from a connection string is disabled by "
                f"default for network callers because {ALLOW_DATABASE_INGESTION_ENV} is "
                f"unset. Set {ALLOW_DATABASE_INGESTION_ENV}=true in the server's environment "
                "to allow it.",
                name="DatabaseIngestionDisabled",
            )
        return
    if not allowed:
        value = os.getenv(ALLOW_DATABASE_INGESTION_ENV, "").strip()
        raise CogneeValidationError(
            message="Ingesting a database from a connection string is disabled on this "
            f"server ({ALLOW_DATABASE_INGESTION_ENV}={value}; only true, 1, yes or on "
            f"enable it). Set {ALLOW_DATABASE_INGESTION_ENV}=true in the Cognee "
            "environment (on the server for API calls) to allow it.",
            name="DatabaseIngestionDisabled",
        )


def _private_database_hosts_allowed() -> bool:
    """Whether network callers may ingest databases on this server's own network.

    Off unless ``ALLOW_PRIVATE_DATABASE_HOSTS`` is a recognised true value. It
    only matters where ``ALLOW_DATABASE_INGESTION`` already admits network callers.
    """
    from cognee.tasks.web_scraper.ssrf_protection import opt_in_setting

    return opt_in_setting(ALLOW_PRIVATE_DATABASE_HOSTS_ENV) is True


def warn_if_private_database_hosts_allowed() -> None:
    """Say at startup that network callers can reach databases on private addresses."""
    from cognee.tasks.web_scraper.ssrf_protection import opt_in_setting

    if _private_database_hosts_allowed() and opt_in_setting(ALLOW_DATABASE_INGESTION_ENV):
        logger.warning(
            "%s is on: network callers can ingest databases on this server's own "
            "network (loopback, private and carrier-grade NAT addresses). Anyone who "
            "can call this server can connect to any database it reaches.",
            ALLOW_PRIVATE_DATABASE_HOSTS_ENV,
        )


def _parse_connection_string(connection_string: str):
    """``make_url`` with a 422 instead of a parser error for a malformed string."""
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ArgumentError

    from cognee.exceptions import CogneeValidationError

    try:
        return make_url(connection_string)
    except (ArgumentError, ValueError) as error:
        raise CogneeValidationError(
            message="The database connection string could not be parsed.",
            name="DatabaseSourceRefused",
        ) from error


def _require_foreign_database_server(connection_string: str) -> list[str]:
    """Raise when a network connection string targets a server it must not reach;
    return the checked addresses the connection is to be made to.

    Cognee's own servers are refused for every caller. Two checks, by server and
    not by database name: the per-dataset Postgres handlers keep one database per
    dataset on the same server, so any database there may belong to another user.

    1. Credentials. A string that carries one of cognee's own username/password
       pairs is refused whatever host it names. This needs no address, so it holds
       under any alias of the server (the host's LAN address behind compose's
       ``host.docker.internal``, a name whose record changes between this check
       and the driver's connect). It cannot cover a server that admits clients
       without a password, or another role with access to cognee's databases.
    2. Address. The host resolved to its addresses, each compared with cognee's
       servers' on the same port. Best-effort: it knows every loopback, unspecified
       and IPv4-mapped alias, and of this machine's own addresses what its
       hostname resolves to, but cannot list every address of this machine or of
       another host.

    A network caller (an API request, MCP over sse / streamable http) is further
    held to public servers: every address the host resolves to must be globally
    routable, so nothing on the server's own network is reachable through it. The
    SDK, CLI and MCP over stdio keep ``localhost`` and private addresses: their
    caller already owns the machine. The refusal names neither the address nor
    whether the host resolved, so it cannot be used to map internal DNS names.

    ``ALLOW_PRIVATE_DATABASE_HOSTS`` widens that for network callers to the
    addresses in ``_PRIVATE_NETWORKS``, for a deployment whose source databases
    sit on its own network. Cognee's own servers are refused before this rule is
    reached, so the setting does not open them.

    ``ALLOW_DATABASE_INGESTION`` and network egress rules are the controls; these
    checks are the layer underneath for the deployments they do cover.
    """
    from cognee.exceptions import CogneeValidationError
    from cognee.modules.operations import is_remote_caller
    from cognee.tasks.web_scraper.ssrf_protection import is_blocked_ip

    private_allowed = _private_database_hosts_allowed()

    def not_public() -> CogneeValidationError:
        # Built when raised: a cognee error logs itself on construction.
        admitted = "public or private-network servers" if private_allowed else "public servers"
        return CogneeValidationError(
            message=f"Network callers can ingest only databases on {admitted}; this "
            "connection string's host is not one. Ingest it with the SDK or CLI instead.",
            name="DatabaseSourceRefused",
        )

    def admitted_to_network_callers(address: str) -> bool:
        # A scoped address ("fe80::1%eth0") is parsed without its zone.
        ip = _canonical_address(ipaddress.ip_address(address.split("%", 1)[0]))
        return not is_blocked_ip(ip) or (
            private_allowed and any(ip in network for network in _PRIVATE_NETWORKS)
        )

    url = _parse_connection_string(connection_string)
    # A target the URL does not state (a socket, a host or service given as an
    # option) cannot be compared with cognee's servers; refuse rather than guess.
    if not url.host or set(url.query) - _ALLOWED_OPTIONS:
        raise CogneeValidationError(
            message="Database connection strings must name the server as the URL's "
            f"host; the only options accepted are {', '.join(sorted(_ALLOWED_OPTIONS))}.",
            name="DatabaseSourceRefused",
        )
    if (url.username or "", url.password or "") in get_cognee_database_credentials():
        raise CogneeValidationError(
            message="This connection string carries cognee's own database credentials and "
            "cannot be ingested as a source.",
            name="DatabaseSourceRefused",
        )
    addresses = _resolved_addresses(url.host)
    if not addresses:
        if is_remote_caller():
            raise not_public()
        raise CogneeValidationError(
            message=f"The database host '{url.host}' does not resolve.",
            name="DatabaseSourceRefused",
        )
    port = url.port or _DEFAULT_PORTS.get(url.get_backend_name())
    target = {(address, port) for address in addresses}
    if _shares_a_server(target, get_cognee_database_servers()):
        raise CogneeValidationError(
            message="This database server is part of cognee's own storage and cannot be "
            "ingested as a source.",
            name="DatabaseSourceRefused",
        )
    if is_remote_caller() and not all(map(admitted_to_network_callers, addresses)):
        raise not_public()
    return addresses


def _pin_to_addresses(connection_string: str, addresses: list[str]) -> tuple[str, dict]:
    """The connection string and engine options that connect only to ``addresses``.

    The driver would otherwise resolve the host again when it connects, and a name
    whose record changed since :func:`_require_foreign_database_server` checked it
    would lead somewhere unchecked (DNS rebinding). Postgres takes every address as
    libpq's ``hostaddr`` and tries them in order, as it would have after resolving
    the name itself; the host name is kept for TLS verification, repeated once per
    address because libpq pairs the two lists. The other drivers have no such
    option, so the first address replaces the host in the URL.
    """
    from sqlalchemy.engine import make_url

    url = make_url(connection_string)
    if url.get_backend_name() in ("postgresql", "postgres"):
        connect_args = {
            "host": ",".join([url.host] * len(addresses)),
            "hostaddr": ",".join(addresses),
        }
        return connection_string, {"connect_args": connect_args}
    return url.set(host=addresses[0]).render_as_string(hide_password=False), {}


def get_cognee_database_credentials() -> set[tuple[str, str]]:
    """Every ``(username, password)`` pair cognee's own database settings use.

    Read from the relational, vector and graph settings' username and password
    fields and from the vector, graph and session-cache URLs. A pair without a
    password is left out: there is nothing to match, and a server that admits
    clients without one is not covered by this check.
    """
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ArgumentError

    from cognee.infrastructure.databases.cache.config import get_cache_config
    from cognee.infrastructure.databases.graph.config import get_graph_config
    from cognee.infrastructure.databases.relational.config import get_relational_config
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    relational = get_relational_config()
    vector = get_vectordb_config()
    graph = get_graph_config()

    pairs: list[tuple[str | None, str | None]] = [
        (relational.db_username, relational.db_password),
        (vector.vector_db_username, vector.vector_db_password),
        (graph.graph_database_username, graph.graph_database_password),
    ]
    for value in (vector.vector_db_url, graph.graph_database_url, get_cache_config().cache_db_url):
        if not value or "://" not in value:
            continue
        try:
            url = make_url(value)
        except ArgumentError:
            continue
        pairs.append((url.username, url.password))

    return {(username or "", password) for username, password in pairs if password}


def get_cognee_database_servers() -> set[tuple[str, int | None]]:
    """Every ``(address, port)`` of a database server cognee's settings point at.

    Read from the relational, vector, graph and session-cache settings, whether set
    as a URL or as host and port. A port of ``None`` stands for every port on that
    address. Hosts that do not resolve are left out: cognee cannot reach them either.
    """
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ArgumentError

    from cognee.infrastructure.databases.cache.config import get_cache_config
    from cognee.infrastructure.databases.graph.config import get_graph_config
    from cognee.infrastructure.databases.relational.config import get_relational_config
    from cognee.infrastructure.databases.vector.config import get_vectordb_config

    relational = get_relational_config()
    vector = get_vectordb_config()
    graph = get_graph_config()

    endpoints: list[tuple[str | None, int | None]] = [
        (relational.db_host, _port(relational.db_port)),
        (vector.vector_db_host, _port(vector.vector_db_port)),
        (graph.graph_database_host, _port(graph.graph_database_port)),
    ]
    for value in (vector.vector_db_url, graph.graph_database_url, get_cache_config().cache_db_url):
        if not value or "://" not in value:
            continue
        try:
            url = make_url(value)
        except ArgumentError:
            continue
        endpoints.append((url.host, url.port or _DEFAULT_PORTS.get(url.get_backend_name())))

    servers: set[tuple[str, int | None]] = set()
    for host, port in endpoints:
        if host:
            servers |= _server_addresses(host, port)
    return servers


def _shares_a_server(
    target: set[tuple[str, int | None]], servers: set[tuple[str, int | None]]
) -> bool:
    """True when an address of ``target`` reaches one of ``servers`` on the same port.

    A ``None`` port on either side matches every port on that address. Addresses
    are compared as addresses (see :func:`_same_machine`), not as strings: with
    cognee's server on ``localhost``, ``127.0.0.2``, ``0.0.0.0``,
    ``::ffff:127.0.0.1`` and the addresses this machine's hostname resolves to
    all reach it. Other addresses of the same host are not known here; the
    credential check in :func:`_require_foreign_database_server` covers them.
    """
    local = _this_machine_addresses()
    return any(
        _same_machine(address, server_address, local)
        and (port is None or server_port is None or port == server_port)
        for address, port in target
        for server_address, server_port in servers
    )


def _same_machine(first: str, second: str, local: frozenset) -> bool:
    """True when two resolved addresses reach the same machine.

    An IPv4-mapped IPv6 address is its IPv4 address. Every loopback address
    (``127.0.0.0/8``, ``::1``), the unspecified address (``0.0.0.0`` and ``::``,
    which connect to the local machine) and the addresses in ``local`` are one
    machine, this one. An address that does not parse is compared as text.
    """
    try:
        a = _canonical_address(ipaddress.ip_address(first))
        b = _canonical_address(ipaddress.ip_address(second))
    except ValueError:
        return first == second
    if a == b:
        return True

    def is_this_machine(address) -> bool:
        return address.is_loopback or address.is_unspecified or address in local

    return is_this_machine(a) and is_this_machine(b)


def _canonical_address(address):
    """An IPv4-mapped IPv6 address as its IPv4 address; any other address as is."""
    if address.version == 6 and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _this_machine_addresses() -> frozenset:
    """This machine's own interface addresses, as far as resolving its hostname tells.

    The standard library cannot list interfaces, so this is what the hostname
    resolves to: every interface on macOS, usually the primary address alone on
    Linux, and no interface at all on Debian-family hosts, whose ``/etc/hosts``
    maps the hostname to the loopback alias ``127.0.1.1``.
    """
    import socket

    try:
        infos = socket.getaddrinfo(socket.gethostname(), None)
    except (socket.gaierror, UnicodeError):
        return frozenset()
    addresses = set()
    for info in infos:
        try:
            addresses.add(_canonical_address(ipaddress.ip_address(info[4][0])))
        except ValueError:
            continue
    return frozenset(addresses)


def _resolved_addresses(host: str) -> list[str]:
    """The addresses ``host`` resolves to, in the resolver's order; empty if unresolvable."""
    import socket

    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return []
    return list(dict.fromkeys(info[4][0] for info in infos))


def _server_addresses(host: str, port: int | None) -> set[tuple[str, int | None]]:
    """``host`` resolved to its addresses, each paired with ``port``; empty if unresolvable.

    Resolving makes ``localhost``, ``127.0.0.1`` and a service name for the same
    server compare equal; :func:`_shares_a_server` then compares them as addresses.
    """
    return {(address, port) for address in _resolved_addresses(host)}


def _port(value) -> int | None:
    try:
        return int(value) if value else None
    except (TypeError, ValueError):
        return None


CSV_DELIMITER_CANDIDATES = (",", ";", "\t", "|")


def detect_csv_delimiter(csv_path: str, sample_lines: int = 20) -> str:
    """Pick the delimiter that splits the first lines into a consistent number
    of columns. Candidates are tried in order, so a comma wins ties.

    ``csv.Sniffer`` is not used: it counts characters, so a comma-heavy text
    column (JSON lists, prose) makes it pick "," for a semicolon-delimited
    file. Parsing with ``csv.reader`` respects quoting, and a wrong delimiter
    shows up as a ragged column count. Falls back to "," when nothing fits.
    """
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as handle:
        lines = [line for _, line in zip(range(sample_lines), handle) if line.strip()]
    if not lines:
        return ","

    for delimiter in CSV_DELIMITER_CANDIDATES:
        try:
            counts = {len(row) for row in csv.reader(lines, delimiter=delimiter)}
        except csv.Error:
            continue
        if len(counts) == 1 and counts.pop() > 1:
            return delimiter
    return ","


def create_dlt_source_from_csv(csv_path: str, source_name: str | None = None):
    """Auto-generate a dlt resource from a CSV file path.

    ``source_name`` overrides the filename-derived resource name — callers
    reading from a localized copy (temp download, stored upload) pass the
    name derived from the ORIGINAL file so the manifest identity is stable
    across runs regardless of where the bytes were staged.

    The delimiter is detected from the file (see :func:`detect_csv_delimiter`)
    and forwarded to pandas through dlt's ``read_csv`` — semicolon, tab, and
    pipe files load as tables instead of failing on a ragged comma split.
    """
    from dlt.sources.filesystem import filesystem, read_csv

    parent_dir = os.path.dirname(os.path.abspath(csv_path))
    filename = os.path.basename(csv_path)

    source = filesystem(
        bucket_url=f"file://{parent_dir}",
        file_glob=filename,
    ) | read_csv(sep=detect_csv_delimiter(csv_path))
    # A piped read_csv resource is otherwise always named "_read_csv", and the
    # manifest identity is seeded from (dataset, source name) — every CSV in a
    # dataset would collapse into one identity. Name per file instead.
    return source.with_name(source_name or csv_source_name(filename))


def _split_schema_and_table(qualified_name: str) -> tuple:
    """Split a possibly schema-qualified table ref into (schema, table).

    ``public.users`` -> (``public``, ``users``). A bare name has no schema.
    """
    if "." not in qualified_name:
        return None, qualified_name
    schema, table = qualified_name.rsplit(".", 1)
    return schema, table


def _parse_sql_query(query: str) -> tuple:
    """Extract table name and WHERE clause from a SELECT query.
    Returns (table_name, where_clause) or raises ValueError.

    Table names may be schema-qualified (``public.users``). ``\\w+`` alone
    stops at the first dot, which used to drop both the schema and the WHERE
    clause.

    A table alias (``users u`` / ``users AS u``) is allowed as long as the
    WHERE clause qualifies columns with the table name, not the alias: dlt's
    select is built on the bare table, so an alias reference (``u.age``)
    cannot be replayed and raises instead of silently ingesting the whole
    table. JOIN queries raise for the same reason — their WHERE spans tables
    the single-table source cannot express.
    """
    # Words that can follow a table name without being an alias.
    _RESERVED_AFTER_TABLE = (
        "WHERE",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "CROSS",
        "ORDER",
        "GROUP",
        "LIMIT",
        "UNION",
        "OFFSET",
        "HAVING",
    )
    alias_pattern = "|".join(_RESERVED_AFTER_TABLE)
    match = re.match(
        r"SELECT\s+.+?\s+FROM\s+"
        r"(?P<table>\w+(?:\.\w+)*)"
        rf"(?:\s+(?:AS\s+)?(?!(?:{alias_pattern})\b)(?P<alias>\w+))?"
        rf"(?P<join>\s+(?:(?:INNER|LEFT|RIGHT|FULL|CROSS)\s+)?JOIN\b)?"
        r"(?:\s+WHERE\s+(?P<where>.+))?",
        query.strip(),
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        raise ValueError(f"Cannot parse SQL query: {query}")
    if match.group("join"):
        raise ValueError(
            "JOIN queries are not supported for filtered ingestion (the WHERE clause spans "
            f"tables this source cannot express): {query}. Ingest the table without a filter, "
            "or create a view and ingest that."
        )
    table_name = match.group("table")
    where_clause = match.group("where") or "1=1"
    alias = match.group("alias")
    if alias and re.search(rf"\b{re.escape(alias)}\.\w+", where_clause, re.IGNORECASE):
        raise ValueError(
            f"WHERE clause references the table alias '{alias}', but the filter is replayed against "
            f"the bare table '{table_name}'. Qualify columns with the table name instead: {query}"
        )
    return table_name, where_clause
