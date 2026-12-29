"""Auth secrets must not reach the logs: whoever reads one can use it as its owner."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.exc import DBAPIError

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.users.api_key.create_api_key import create_api_key
from cognee.modules.users.api_key.exceptions import ApiKeyCreationError
from cognee.modules.users.get_user_manager import UserManager
from cognee.modules.users.models import User
from cognee.modules.users.models.UserApiKey import UserApiKey

TOKEN = "header.payload.signature"
API_KEY = "0123456789abcdef" * 4


@pytest.mark.asyncio
@pytest.mark.parametrize("hook", ["on_after_forgot_password", "on_after_request_verify"])
async def test_token_hooks_log_the_user_but_not_the_token(hook, caplog):
    caplog.set_level(logging.DEBUG)
    user = SimpleNamespace(id=uuid4())

    await getattr(UserManager(MagicMock()), hook)(user, TOKEN)

    assert str(user.id) in caplog.text
    assert not any(part in caplog.text for part in TOKEN.split("."))


@pytest_asyncio.fixture
async def database(tmp_path, monkeypatch):
    """A SQLite database for the API key code, which hands out ``API_KEY`` as every new key."""
    adapter = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    async with adapter.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    users = "cognee.modules.users"
    for module in ("api_key.create_api_key", "api_key.get_api_keys", "get_user_manager"):
        monkeypatch.setattr(f"{users}.{module}.get_relational_engine", lambda: adapter)
    monkeypatch.setattr(f"{users}.api_key.create_api_key.generate_api_key", lambda: API_KEY)
    yield adapter
    await adapter.engine.dispose()


@pytest.mark.asyncio
async def test_failed_key_insert_logs_every_value_but_the_key(database, caplog):
    with pytest.raises(ApiKeyCreationError):
        await create_api_key(SimpleNamespace(id=None), name="laptop")

    assert "INSERT INTO user_api_key" in caplog.text
    assert "laptop" in caplog.text
    assert API_KEY not in caplog.text


@pytest.mark.asyncio
async def test_failed_key_lookup_error_hides_the_key(database):
    async with database.engine.begin() as connection:
        await connection.run_sync(UserApiKey.__table__.drop)

    with pytest.raises(DBAPIError, match="FROM user_api_key") as error:
        await UserManager(MagicMock()).get_by_token(API_KEY)

    assert API_KEY not in str(error.value)


@pytest.mark.asyncio
async def test_created_key_is_returned_and_finds_its_user(database):
    user = User(id=uuid4(), email="person@example.com", hashed_password="x")
    async with database.get_async_session() as session:
        session.add(user)
        await session.commit()

    created = await create_api_key(user)

    assert created.api_key == API_KEY
    assert (await UserManager(MagicMock()).get_by_token(API_KEY)).id == user.id
