"""A signed-in request never holds two pooled connections at once.

The cookie and Bearer token check used to read the user through fastapi-users'
request-scoped ``get_user_db`` session, whose connection stays checked out until
the response is sent, and ``get_authenticated_user`` then read the user again
with ``get_user`` on a second connection. With every request holding one
connection while it waited for another, as many concurrent requests as the pool
has connections deadlocked the server until the pool timeout failed them all.

These tests run a real FastAPI app on a real SQLite pool of ONE connection: a
request that needs a second connection while holding the first cannot finish.
"""

import asyncio
import json
import uuid

import httpx
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI

from cognee.infrastructure.databases.relational.config import get_relational_config
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)

POOL_TIMEOUT_SECONDS = 3


def _clear_engine_caches():
    get_relational_config.cache_clear()
    create_relational_engine.cache_clear()


@pytest_asyncio.fixture
async def one_connection_engine(tmp_path, monkeypatch):
    """Every module's get_relational_engine() returns a SQLite engine with a one-connection pool."""
    monkeypatch.setenv("DB_PROVIDER", "sqlite")
    monkeypatch.setenv("DB_PATH", str(tmp_path))
    monkeypatch.setenv("DB_NAME", "auth.db")
    monkeypatch.setenv(
        "POOL_ARGS",
        json.dumps({"pool_size": 1, "max_overflow": 0, "pool_timeout": POOL_TIMEOUT_SECONDS}),
    )
    _clear_engine_caches()

    from cognee.infrastructure.databases.relational import get_relational_engine

    engine = get_relational_engine()
    assert engine.engine.pool.size() == 1
    await engine.create_database()
    try:
        yield engine
    finally:
        await engine.engine.dispose()
        monkeypatch.undo()
        _clear_engine_caches()


async def _signed_in_user(engine):
    from cognee.modules.users.models import User

    user = User(
        id=uuid.uuid4(),
        email="pool-test@example.com",
        hashed_password="stored-hash",
        is_active=True,
        is_verified=True,
        is_superuser=False,
    )
    async with engine.get_async_session() as session:
        session.add(user)
        await session.commit()
    return user


def _app():
    from cognee.modules.users.methods import get_authenticated_user
    from cognee.modules.users.models import User

    app = FastAPI()

    @app.get("/whoami")
    async def whoami(user: User = Depends(get_authenticated_user)):
        return {"id": str(user.id)}

    return app


async def _cookie(user):
    from cognee.modules.users.authentication.get_client_auth_backend import (
        get_client_auth_backend,
    )

    backend = get_client_auth_backend()
    token = await backend.get_strategy().write_token(user)
    return {backend.transport.cookie_name: token}


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_a_cookie_request_finishes_on_a_one_connection_pool(one_connection_engine):
    user = await _signed_in_user(one_connection_engine)
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", cookies=await _cookie(user)
    ) as client:
        response = await asyncio.wait_for(client.get("/whoami"), timeout=POOL_TIMEOUT_SECONDS * 4)

    assert response.status_code == 200, response.text
    assert response.json() == {"id": str(user.id)}


@pytest.mark.asyncio
@pytest.mark.timeout(60)
async def test_concurrent_cookie_requests_take_turns_on_the_connection(one_connection_engine):
    user = await _signed_in_user(one_connection_engine)
    transport = httpx.ASGITransport(app=_app())
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test", cookies=await _cookie(user)
    ) as client:
        responses = await asyncio.wait_for(
            asyncio.gather(*(client.get("/whoami") for _ in range(8))),
            timeout=POOL_TIMEOUT_SECONDS * 4,
        )

    assert [response.status_code for response in responses] == [200] * 8
