"""Regression tests for the API-key auth pool-deadlock fix (issue #4197).

`UserManager.get_by_token` used to look up the API key in one session and then
call `self.get()` — which borrows the request-scoped `get_user_db` session —
*while its own session was still open*. Every concurrent authenticated request
therefore pinned two pooled connections at once; once concurrency reached the
pool size this became a circular wait that deadlocked the pool and stranded
backends "idle in transaction", taking auth (and the whole API) down.

The fix resolves both the API key and the user inside a single short-lived
session and never calls `self.get()`, so auth holds exactly one connection and
releases it immediately. These tests lock in that invariant without needing a
real database.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from cognee.infrastructure.databases.relational import Base
from cognee.modules.users.api_key.hash_api_key import prepare_api_key
from cognee.modules.users.get_user_manager import UserManager
from cognee.modules.users.models import User
from cognee.modules.users.models.UserApiKey import UserApiKey

MODULE = "cognee.modules.users.get_user_manager"


class _FakeSession:
    """Async-context-manager session whose execute() returns queued results."""

    def __init__(self, results):
        self._results = list(results)
        self.execute = AsyncMock(side_effect=self._results)
        # commit() is the best-effort last_used_at write; stub it so the touch
        # path is exercised instead of silently raising AttributeError.
        self.commit = AsyncMock()
        # expunge() is synchronous on a real AsyncSession, so a MagicMock.
        self.expunge = MagicMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _result(scalar_value):
    res = MagicMock()
    res.scalar.return_value = scalar_value
    return res


def _engine_yielding(session):
    """Fake relational engine whose get_async_session() yields `session` once."""
    engine = MagicMock()
    engine.get_async_session = MagicMock(return_value=session)
    return engine


def _manager_with_get_spy():
    manager = UserManager(MagicMock())
    manager.get = AsyncMock(side_effect=AssertionError("self.get() must not be called"))
    return manager


@pytest.mark.asyncio
async def test_valid_key_resolves_user_in_one_session_without_self_get():
    user_id = uuid4()
    user = SimpleNamespace(id=user_id, is_active=True)
    session = _FakeSession([_result(SimpleNamespace(user_id=user_id)), _result(user)])
    engine = _engine_yielding(session)
    manager = _manager_with_get_spy()

    with patch(f"{MODULE}.get_relational_engine", return_value=engine):
        result = await manager.get_by_token("raw-key")

    assert result is user
    # Exactly one session opened (single connection), both queries run on it.
    engine.get_async_session.assert_called_once()
    assert session.execute.await_count == 2
    # The user is detached before the best-effort commit so a rollback can't
    # expire it; the key stays in the session for the touch.
    session.expunge.assert_called_once_with(user)
    # self.get() (the borrowed second connection) must never be used.
    manager.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_unknown_key_returns_none_without_user_lookup():
    session = _FakeSession([_result(None)])
    engine = _engine_yielding(session)
    manager = _manager_with_get_spy()

    with patch(f"{MODULE}.get_relational_engine", return_value=engine):
        result = await manager.get_by_token("bad-key")

    assert result is None
    engine.get_async_session.assert_called_once()
    # Only the API-key lookup runs; no user query, no self.get().
    assert session.execute.await_count == 1
    # No user was loaded, so there was nothing to detach.
    session.expunge.assert_not_called()
    manager.get.assert_not_awaited()


# --- Real-session regression tests (issue #7052) ---------------------------
#
# A failed last_used_at commit rolls back, and a rollback expires every instance
# still in the session regardless of expire_on_commit. If the user were still
# attached, it would be expired when the session closes and the caller's first
# attribute read (e.g. `user.is_active`) would raise DetachedInstanceError.

_USER_COLUMNS = ("id", "email", "is_active", "is_superuser", "is_verified", "tenant_id")


@pytest_asyncio.fixture
async def real_db():
    """In-memory SQLite with a seeded agent user, its parent and an API key."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    parent_id, user_id, tenant_id = uuid4(), uuid4(), uuid4()
    async with sessionmaker() as session:
        session.add(
            User(
                id=parent_id,
                email="parent@example.com",
                hashed_password="x",
                is_active=True,
                is_superuser=False,
                is_verified=True,
            )
        )
        await session.flush()
        session.add(
            User(
                id=user_id,
                email="agent@example.com",
                hashed_password="x",
                is_active=True,
                is_superuser=False,
                is_verified=True,
                tenant_id=tenant_id,
                parent_user_id=parent_id,
            )
        )
        session.add(UserApiKey(user_id=user_id, api_key=prepare_api_key("raw-key")))
        await session.commit()

    expected = {
        "id": user_id,
        "email": "agent@example.com",
        "is_active": True,
        "is_superuser": False,
        "is_verified": True,
        "tenant_id": tenant_id,
        "parent_user_id": parent_id,
    }
    yield sessionmaker, expected
    await engine.dispose()


def _real_engine(sessionmaker, fail_commit):
    """Fake relational engine yielding real AsyncSessions, optionally failing commit."""

    @asynccontextmanager
    async def get_async_session():
        async with sessionmaker() as session:
            if fail_commit:

                async def failing_commit():
                    await session.rollback()
                    raise RuntimeError("commit failed")

                session.commit = failing_commit
            yield session

    engine = MagicMock()
    engine.get_async_session = get_async_session
    return engine


async def _get_by_token(sessionmaker, fail_commit):
    manager = UserManager(MagicMock())
    with patch(
        f"{MODULE}.get_relational_engine",
        return_value=_real_engine(sessionmaker, fail_commit),
    ):
        return await manager.get_by_token("raw-key")


@pytest.mark.asyncio
async def test_commit_failure_rollback_leaves_user_readable(real_db):
    sessionmaker, expected = real_db

    user = await _get_by_token(sessionmaker, fail_commit=True)

    assert isinstance(user, User)
    # The session is closed here; every column must still be readable.
    for column in (*_USER_COLUMNS, "parent_user_id"):
        assert getattr(user, column) == expected[column]


@pytest.mark.asyncio
async def test_commit_failure_user_is_detached_and_not_expired(real_db):
    sessionmaker, _ = real_db

    user = await _get_by_token(sessionmaker, fail_commit=True)

    state = sa_inspect(user)
    assert state.detached
    assert not state.expired
    assert not state.expired_attributes


@pytest.mark.asyncio
async def test_commit_success_user_readable_and_last_used_at_persisted(real_db):
    sessionmaker, expected = real_db

    user = await _get_by_token(sessionmaker, fail_commit=False)

    assert sa_inspect(user).detached
    for column in (*_USER_COLUMNS, "parent_user_id"):
        assert getattr(user, column) == expected[column]
    async with sessionmaker() as session:
        key = (
            await session.execute(select(UserApiKey).filter_by(api_key=prepare_api_key("raw-key")))
        ).scalar()
        assert key.last_used_at is not None
