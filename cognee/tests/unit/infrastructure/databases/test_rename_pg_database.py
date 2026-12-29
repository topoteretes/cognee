"""``rename_pg_database`` ends the sessions it may and renames a database by quoted name."""

import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql

admin = importlib.import_module("cognee.infrastructure.databases.postgres.admin")


def test_both_names_are_quoted_in_the_statement():
    statement = admin.RenameDatabase("dlt_database_main", "dlt_database_0123abcd")

    assert str(statement.compile(dialect=postgresql.dialect())) == (
        "ALTER DATABASE dlt_database_main RENAME TO dlt_database_0123abcd"
    )
    # A name Postgres would fold or split is quoted, like the names CREATE and DROP take.
    quoted = admin.RenameDatabase("Legacy-Name", "0123abcd")
    assert str(quoted.compile(dialect=postgresql.dialect())) == (
        'ALTER DATABASE "Legacy-Name" RENAME TO "0123abcd"'
    )


@pytest.mark.parametrize("name", ['a"; DROP DATABASE x; --', "two words", "", "x" * 64])
def test_a_name_that_is_not_a_database_name_is_refused(name):
    with pytest.raises(ValueError, match="Invalid Postgres database name"):
        admin.RenameDatabase("dlt_database_main", name)
    with pytest.raises(ValueError, match="Invalid Postgres database name"):
        admin.RenameDatabase(name, "dlt_database_main")


@pytest.mark.asyncio
async def test_sessions_are_ended_before_the_rename_and_the_engine_is_disposed(monkeypatch):
    executed = []
    connection = MagicMock()
    connection.execution_options = AsyncMock(return_value=connection)
    connection.execute = AsyncMock(side_effect=lambda statement, *args: executed.append(statement))
    connection.close = AsyncMock()
    engine = MagicMock()
    engine.connect = AsyncMock(return_value=connection)
    engine.dispose = AsyncMock()
    created = MagicMock(return_value=engine)
    monkeypatch.setattr(admin, "create_async_engine", created)
    # Both names leave the cache of databases known to exist.
    admin._confirmed_databases.update({("db", 5432, "old_name"), ("db", 5432, "new_name")})

    await admin.rename_pg_database("old_name", "new_name", "db", 5432, "cognee", "secret")

    assert created.call_args.args[0].database == "postgres"
    connection.execution_options.assert_awaited_once_with(isolation_level="AUTOCOMMIT")
    assert "pg_terminate_backend" in str(executed[0])
    assert isinstance(executed[1], admin.RenameDatabase)
    assert (executed[1].db_name, executed[1].new_name) == ("old_name", "new_name")
    connection.close.assert_awaited_once()
    engine.dispose.assert_awaited_once()
    assert not {("db", 5432, "old_name"), ("db", 5432, "new_name")} & admin._confirmed_databases


@pytest.mark.asyncio
async def test_a_rename_postgres_refuses_is_raised_and_the_engine_is_disposed(monkeypatch):
    connection = MagicMock()
    connection.execution_options = AsyncMock(return_value=connection)
    connection.execute = AsyncMock(side_effect=[None, OSError("database is being accessed")])
    connection.close = AsyncMock()
    engine = MagicMock()
    engine.connect = AsyncMock(return_value=connection)
    engine.dispose = AsyncMock()
    monkeypatch.setattr(admin, "create_async_engine", MagicMock(return_value=engine))

    with pytest.raises(OSError, match="being accessed"):
        await admin.rename_pg_database("old_name", "new_name", "db", 5432, "cognee", "secret")

    connection.close.assert_awaited_once()
    engine.dispose.assert_awaited_once()
