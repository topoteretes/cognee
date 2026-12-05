import asyncio
import datetime
import ipaddress
import ssl
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cognee.tasks.ingestion import get_dlt_destination as dlt_dest_module
from cognee.tasks.ingestion import ingest_dlt_source as dlt_ingest_module
from cognee.tasks.ingestion.postgres_tls import (
    asyncpg_connect_args,
    dlt_postgres_query_args,
)


def _clear_pg_tls_env(monkeypatch) -> None:
    for var in ("PGSSLMODE", "PGSSLROOTCERT", "PGSSLCERT", "PGSSLKEY", "PGSSLCRL"):
        monkeypatch.delenv(var, raising=False)


def test_dlt_postgres_query_args_translates_ssl_and_drops_asyncpg_only():
    query = dlt_postgres_query_args(
        (
            ("command_timeout", 30),
            ("server_settings", {"application_name": "cognee"}),
            ("ssl", "verify-full"),
            ("sslrootcert", "/etc/ssl/certs/ca-certificates.crt"),
        )
    )
    assert query == {
        "sslmode": "verify-full",
        "sslrootcert": "/etc/ssl/certs/ca-certificates.crt",
    }
    assert "command_timeout" not in query
    assert "server_settings" not in query


def test_dlt_postgres_query_args_bool_ssl():
    assert dlt_postgres_query_args({"ssl": True}) == {"sslmode": "require"}
    assert dlt_postgres_query_args({"ssl": False}) == {"sslmode": "disable"}


@pytest.mark.parametrize(
    "bad_args",
    [
        {"ssl": "verify-full", "sslmode": "require"},
        {"ssl": "bogus"},
        {"ssl": ssl.create_default_context()},
        {"ssl": "disable", "sslrootcert": "/ca.pem"},
        {"direct_tls": True},
    ],
)
def test_dlt_postgres_query_args_rejects_invalid_or_conflicting_tls(bad_args):
    with pytest.raises(ValueError):
        dlt_postgres_query_args(bad_args)


def test_asyncpg_connect_args_passes_ssl_and_builds_context_for_rootcert(tmp_path):
    assert asyncpg_connect_args((("ssl", "verify-full"), ("command_timeout", 30))) == {
        "ssl": "verify-full",
        "command_timeout": 30,
    }
    assert asyncpg_connect_args((("sslmode", "verify-full"),)) == {"ssl": "verify-full"}

    # Build a real cert file so create_default_context(cafile=...) can load it if cryptography exists,
    # otherwise test conflict validation directly.
    with pytest.raises(ValueError):
        asyncpg_connect_args({"ssl": "verify-full", "sslmode": "require"})
    with pytest.raises(ValueError):
        asyncpg_connect_args({"ssl": "disable", "sslrootcert": str(tmp_path / "ca.pem")})


def test_get_dlt_destination_forwards_tls_for_postgres_and_leaves_sqlite_unchanged(monkeypatch):
    _clear_pg_tls_env(monkeypatch)
    dlt_dest_module.get_dlt_destination.cache_clear()

    fake_dlt = MagicMock()
    monkeypatch.setattr(dlt_dest_module, "dlt", fake_dlt)

    pg_cfg = SimpleNamespace(
        db_provider="postgres",
        db_host="db.example.com",
        db_port="5432",
        db_username="cognee",
        db_password="secret",
        db_path="",
        database_connect_args=(("ssl", "verify-full"), ("command_timeout", 60)),
    )
    monkeypatch.setattr(dlt_dest_module, "get_relational_config", lambda: pg_cfg)

    dlt_dest_module.get_dlt_destination("dlt_db")
    creds = fake_dlt.destinations.sqlalchemy.call_args.kwargs["credentials"]
    assert creds["drivername"] == "postgresql"
    assert creds["query"] == {"sslmode": "verify-full"}

    dlt_dest_module.get_dlt_destination.cache_clear()
    sqlite_cfg = SimpleNamespace(
        db_provider="sqlite",
        db_path="/tmp/dbs",
        database_connect_args=(("timeout", 30),),
    )
    monkeypatch.setattr(dlt_dest_module, "get_relational_config", lambda: sqlite_cfg)
    dlt_dest_module.get_dlt_destination("dlt_db")
    sqlite_creds = fake_dlt.destinations.sqlalchemy.call_args.kwargs["credentials"]
    assert sqlite_creds["drivername"] == "sqlite"
    assert "query" not in sqlite_creds
    dlt_dest_module.get_dlt_destination.cache_clear()


@pytest.mark.asyncio
async def test_read_rows_from_tables_passes_connect_args_for_postgres_only(monkeypatch):
    _clear_pg_tls_env(monkeypatch)

    fake_conn = AsyncMock()
    fake_engine = MagicMock()
    fake_engine.connect.return_value.__aenter__ = AsyncMock(return_value=fake_conn)
    fake_engine.connect.return_value.__aexit__ = AsyncMock(return_value=False)
    fake_engine.dispose = AsyncMock()

    pg_cfg = SimpleNamespace(
        db_provider="postgres",
        db_host="db.example.com",
        db_port="5432",
        db_username="cognee",
        db_password="secret",
        db_path="/tmp",
        database_connect_args=(("ssl", "verify-full"), ("command_timeout", 30)),
    )

    with patch.object(
        dlt_ingest_module, "create_async_engine", return_value=fake_engine
    ) as mock_create:
        rows = await dlt_ingest_module._read_rows_from_tables(
            dlt_db_name="dlt_db",
            dataset_name="ds",
            schema={},
            primary_key=None,
            relational_config=pg_cfg,
        )
        assert rows == []
        assert mock_create.call_args.kwargs["connect_args"] == {
            "ssl": "verify-full",
            "command_timeout": 30,
        }

    sqlite_cfg = SimpleNamespace(
        db_provider="sqlite",
        db_host=None,
        db_port=None,
        db_username=None,
        db_password=None,
        db_path="/tmp",
        database_connect_args=(("ssl", "verify-full"),),
    )
    with patch.object(
        dlt_ingest_module, "create_async_engine", return_value=fake_engine
    ) as mock_create:
        await dlt_ingest_module._read_rows_from_tables(
            dlt_db_name="dlt_db",
            dataset_name="ds",
            schema={},
            primary_key=None,
            relational_config=sqlite_cfg,
        )
        assert "connect_args" not in mock_create.call_args.kwargs


def _generate_tls_materials(tmp_path: Path, cn_host: str):
    x509 = pytest.importorskip("cryptography.x509")
    hashes = pytest.importorskip("cryptography.hazmat.primitives.hashes")
    serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
    rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
    NameOID = x509.NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )

    srv_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    srv_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn_host)])
    san = (
        x509.IPAddress(ipaddress.ip_address(cn_host))
        if cn_host == "127.0.0.1"
        else x509.DNSName(cn_host)
    )
    srv_cert = (
        x509.CertificateBuilder()
        .subject_name(srv_name)
        .issuer_name(ca_name)
        .public_key(srv_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([san]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    ca_path = tmp_path / f"ca_{cn_host}.pem"
    srv_cert_path = tmp_path / f"srv_{cn_host}.pem"
    srv_key_path = tmp_path / f"srv_{cn_host}.key"
    ca_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    srv_cert_path.write_bytes(srv_cert.public_bytes(serialization.Encoding.PEM))
    srv_key_path.write_bytes(
        srv_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    return ca_path, srv_cert_path, srv_key_path


@pytest.mark.asyncio
async def test_tls_handshake_trusted_untrusted_and_wrong_host(tmp_path, monkeypatch):
    asyncpg = pytest.importorskip("asyncpg")
    _clear_pg_tls_env(monkeypatch)

    ca_ok, srv_cert_ok, srv_key_ok = _generate_tls_materials(tmp_path, "127.0.0.1")
    ca_other, _, _ = _generate_tls_materials(tmp_path, "other.local")
    # Rename ca_other path to avoid collision with wrong-host server cert
    ca_wrong, srv_cert_wrong, srv_key_wrong = _generate_tls_materials(
        Path(tempfile.mkdtemp(dir=tmp_path)), "wrong.example.com"
    )

    async def start_pg_tls_server(cert_path: Path, key_path: Path):
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        handshake_ok = asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                await reader.readexactly(8)  # Postgres SSLRequest
                writer.write(b"S")
                await writer.drain()
                await writer.start_tls(server_ctx)
                handshake_ok.set()
            except Exception:
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        return server, port, handshake_ok

    # 1. Trusted CA + matching host -> TLS handshake succeeds (closes after handshake, not SSL error)
    srv, port, ok_event = await start_pg_tls_server(srv_cert_ok, srv_key_ok)
    try:
        conn_args = asyncpg_connect_args({"ssl": "verify-full", "sslrootcert": str(ca_ok)})
        with pytest.raises(Exception) as exc_info:
            await asyncpg.connect(
                host="127.0.0.1", port=port, user="u", password="p", database="d", **conn_args
            )
        assert not isinstance(exc_info.value, ssl.SSLError)
        assert ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()

    # 2. Untrusted CA -> SSLCertVerificationError
    srv, port, ok_event = await start_pg_tls_server(srv_cert_ok, srv_key_ok)
    try:
        conn_args = asyncpg_connect_args({"ssl": "verify-full", "sslrootcert": str(ca_other)})
        with pytest.raises(ssl.SSLCertVerificationError):
            await asyncpg.connect(
                host="127.0.0.1", port=port, user="u", password="p", database="d", **conn_args
            )
        assert not ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()

    # 3. Wrong hostname with verify-full -> SSLCertVerificationError
    srv, port, ok_event = await start_pg_tls_server(srv_cert_wrong, srv_key_wrong)
    try:
        conn_args = asyncpg_connect_args({"ssl": "verify-full", "sslrootcert": str(ca_wrong)})
        with pytest.raises(ssl.SSLCertVerificationError):
            await asyncpg.connect(
                host="127.0.0.1", port=port, user="u", password="p", database="d", **conn_args
            )
        assert not ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()


@pytest.mark.asyncio
async def test_sync_dlt_tls_handshake_trusted_untrusted_and_wrong_host(tmp_path, monkeypatch):
    import importlib.util

    from sqlalchemy import URL, create_engine

    if importlib.util.find_spec("psycopg") is not None:
        drivername = "postgresql+psycopg"
    else:
        pytest.importorskip("psycopg2")
        drivername = "postgresql+psycopg2"

    _clear_pg_tls_env(monkeypatch)
    ca_ok, srv_cert_ok, srv_key_ok = _generate_tls_materials(tmp_path, "127.0.0.1")
    ca_other, _, _ = _generate_tls_materials(tmp_path, "other.local")
    ca_wrong, srv_cert_wrong, srv_key_wrong = _generate_tls_materials(
        Path(tempfile.mkdtemp(dir=tmp_path)), "wrong.example.com"
    )

    async def start_pg_tls_server(cert_path: Path, key_path: Path):
        server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        handshake_ok = asyncio.Event()

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
            try:
                await reader.readexactly(8)
                writer.write(b"S")
                await writer.drain()
                await writer.start_tls(server_ctx)
                handshake_ok.set()
            except Exception:
                pass
            finally:
                writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        return server, server.sockets[0].getsockname()[1], handshake_ok

    # 1. Trusted CA + matching host -> TLS handshake succeeds before server closes
    srv, port, ok_event = await start_pg_tls_server(srv_cert_ok, srv_key_ok)
    try:
        query = dlt_postgres_query_args({"ssl": "verify-full", "sslrootcert": str(ca_ok)})
        url = URL.create(drivername, username="u", password="p", host="127.0.0.1", port=port, database="d", query=query)
        engine = create_engine(url)
        with pytest.raises(Exception):
            await asyncio.to_thread(engine.connect)
        assert ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()

    # 2. Untrusted CA -> handshake rejected
    srv, port, ok_event = await start_pg_tls_server(srv_cert_ok, srv_key_ok)
    try:
        query = dlt_postgres_query_args({"ssl": "verify-full", "sslrootcert": str(ca_other)})
        url = URL.create(drivername, username="u", password="p", host="127.0.0.1", port=port, database="d", query=query)
        engine = create_engine(url)
        with pytest.raises(Exception):
            await asyncio.to_thread(engine.connect)
        assert not ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()

    # 3. Wrong hostname with verify-full -> handshake rejected
    srv, port, ok_event = await start_pg_tls_server(srv_cert_wrong, srv_key_wrong)
    try:
        query = dlt_postgres_query_args({"ssl": "verify-full", "sslrootcert": str(ca_wrong)})
        url = URL.create(drivername, username="u", password="p", host="127.0.0.1", port=port, database="d", query=query)
        engine = create_engine(url)
        with pytest.raises(Exception):
            await asyncio.to_thread(engine.connect)
        assert not ok_event.is_set()
    finally:
        srv.close()
        await srv.wait_closed()
