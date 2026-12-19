from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import update

from cognee.infrastructure.databases.relational import (
    create_db_and_tables,
    get_relational_engine,
)
from cognee.modules.users.api_key.hash_api_key import prepare_api_key
from cognee.modules.users.get_user_manager import (
    API_KEY_LAST_USED_WRITE_INTERVAL,
    UserManager,
)
from cognee.modules.users.methods import create_user
from cognee.modules.users.methods.get_authenticated_user import get_authenticated_user
from cognee.modules.users.models.UserApiKey import UserApiKey


@pytest_asyncio.fixture
async def sqlite_user_with_api_key(tmp_path, monkeypatch):
    """Create a real temporary SQLite DB with a User and an API key."""
    monkeypatch.setenv("DB_PROVIDER", "sqlite")
    monkeypatch.setenv("DB_PATH", str(tmp_path))
    monkeypatch.setenv("DB_NAME", "test_get_by_token.db")

    import cognee.infrastructure.databases.relational.get_relational_engine as engine_mod
    from cognee.infrastructure.databases.relational.config import get_relational_config

    get_relational_config.cache_clear()
    monkeypatch.setattr(engine_mod, "_relational_engine", None, raising=False)

    await create_db_and_tables()

    user = await create_user(
        email="token-user@example.com",
        password="StrongPassword123!",
        is_active=True,
        is_verified=True,
    )

    raw_token = "cognee-test-api-key-1234567890"
    engine = get_relational_engine()
    async with engine.get_async_session() as session:
        session.add(
            UserApiKey(
                user_id=user.id,
                api_key=prepare_api_key(raw_token),
                name="test-key",
                last_used_at=None,
            )
        )
        await session.commit()

    return user, raw_token


@pytest.mark.asyncio
async def test_get_by_token_user_survives_last_used_commit(sqlite_user_with_api_key):
    """User returned by get_by_token must remain readable after _touch_api_key_last_used commits."""
    created_user, raw_token = sqlite_user_with_api_key
    manager = UserManager(user_db=AsyncMock())

    resolved_user = await manager.get_by_token(raw_token)
    assert resolved_user is not None
    assert resolved_user.id == created_user.id
    assert resolved_user.email == "token-user@example.com"

    authenticated_user = await get_authenticated_user(user=resolved_user)
    assert authenticated_user.id == created_user.id
    assert authenticated_user.email == "token-user@example.com"


@pytest.mark.asyncio
async def test_get_by_token_user_survives_stale_last_used_refresh(sqlite_user_with_api_key):
    """A stale last_used_at older than API_KEY_LAST_USED_WRITE_INTERVAL also commits and must not detach-expire."""
    created_user, raw_token = sqlite_user_with_api_key
    engine = get_relational_engine()

    stale_time = (
        datetime.now(timezone.utc) - API_KEY_LAST_USED_WRITE_INTERVAL - timedelta(minutes=1)
    )
    async with engine.get_async_session() as session:
        await session.execute(
            update(UserApiKey)
            .where(UserApiKey.user_id == created_user.id)
            .values(last_used_at=stale_time)
        )
        await session.commit()

    manager = UserManager(user_db=AsyncMock())
    resolved_user = await manager.get_by_token(raw_token)
    assert resolved_user is not None
    assert resolved_user.id == created_user.id
    assert resolved_user.email == "token-user@example.com"

    @pytest.mark.asyncio
    async def test_jwt_strategy_read_token_loads_detached_user_attributes_and_relationships(
        sqlite_user_with_api_key,
    ):
        """PasswordBoundJWTStrategy.read_token must return a User readable outside the session."""
        from types import SimpleNamespace

        from cognee.modules.users.authentication.password_bound_jwt_strategy import (
            PasswordBoundJWTStrategy,
        )

        created_user, _ = sqlite_user_with_api_key
        strategy = PasswordBoundJWTStrategy(
            "test-secret-0123456789abcdef0123", lifetime_seconds=3600
        )
        token = await strategy.write_token(created_user)

        # Supply a manager with a truthy `user_db` so `read_token` exercises the real DB loader.
        manager = SimpleNamespace(
            user_db=object(),
            parse_id=lambda value: created_user.id if value == str(created_user.id) else value,
        )

        resolved_user = await strategy.read_token(token, manager)  # type: ignore[arg-type]
        assert resolved_user is not None
        assert resolved_user.id == created_user.id
        assert resolved_user.email == "token-user@example.com"
        assert resolved_user.roles == []
        assert resolved_user.tenants == []

        authenticated_user = await get_authenticated_user(user=resolved_user)
        assert authenticated_user.id == created_user.id
        assert authenticated_user.email == "token-user@example.com"
