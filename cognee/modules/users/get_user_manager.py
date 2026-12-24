import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request, Response
from fastapi.security import OAuth2PasswordRequestForm
from fastapi_users import BaseUserManager, UUIDIDMixin, exceptions
from fastapi_users.db import SQLAlchemyUserDatabase
from pwdlib.exceptions import UnknownHashError
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.users.api_key.hash_api_key import prepare_api_key
from cognee.modules.users.models.UserApiKey import UserApiKey

from .authentication.get_auth_secret import get_auth_secret
from .get_user_db import get_user_db
from .models import User

logger = logging.getLogger(__name__)

# How stale last_used_at may get before an auth refreshes it. Throttling the
# write keeps hot keys from paying a DB write per request while still giving
# a usable "last seen" signal per key.
API_KEY_LAST_USED_WRITE_INTERVAL = timedelta(minutes=5)


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = get_auth_secret("FASTAPI_USERS_RESET_PASSWORD_TOKEN_SECRET")
    verification_token_secret = get_auth_secret("FASTAPI_USERS_VERIFICATION_TOKEN_SECRET")

    async def on_before_delete(self, user: User, request: Request | None = None) -> None:
        # Imported here: the agents package imports the users package, which imports this module.
        from cognee.modules.agents.delete_agents_of_user import delete_agents_of_user
        from cognee.modules.agents.delete_sync_policies import delete_sync_policies

        await delete_sync_policies(self.user_db.session, [user.id])
        await delete_agents_of_user(self.user_db.session, user.id)

    async def on_after_delete(self, user: User, request: Request | None = None) -> None:
        from cognee.infrastructure.databases.cache import get_cache_engine
        from cognee.infrastructure.databases.cache.config import get_cache_config
        from cognee.infrastructure.databases.cache.sql.SqlCacheAdapter import SqlCacheAdapter

        # The account deletion has committed: no relational write lock spans
        # cleanup of a cache that may use the same SQLite file. A failed account
        # deletion must not remove receipts while that user can still retry.
        config = get_cache_config()
        if config.cache_backend in {"sqlite", "turso", "postgres"}:
            adapter = get_cache_engine()
            temporary = adapter is None
            if temporary:
                from cognee.infrastructure.databases.cache.get_cache_engine import (
                    _resolve_cache_db_url,
                )

                adapter = SqlCacheAdapter(
                    _resolve_cache_db_url(config.cache_backend, config.cache_db_url)
                )
            try:
                if isinstance(adapter, SqlCacheAdapter):
                    await adapter.delete_capture_receipts_for_user(user.id)
            finally:
                if temporary:
                    await adapter.close()

    async def update(
        self,
        user_update,
        user: User,
        safe: bool = False,
        request: Request | None = None,
    ) -> User:
        """Apply a user update, keeping an agent's email server-owned.

        An agent (a child user, ``parent_user_id`` set) carries its plugin
        identity in its email, which telemetry, the integrations status and
        plugin disconnect read as the one signal the agent cannot forge
        (:func:`cognee.modules.integrations.agent_identity.plugin_key_from_agent_email`).
        fastapi-users' ``PATCH /users/me`` would let the agent's own key
        rewrite it, so an email change on an agent row is refused here, on
        every update path. Humans keep changing their email as before.
        """
        if user.parent_user_id is not None and user_update.email not in (None, user.email):
            raise HTTPException(
                status_code=403,
                detail="An agent's email is assigned by the server and cannot be changed.",
            )
        return await super().update(user_update, user, safe=safe, request=request)

    async def on_after_login(
        self, user: User, request: Request | None = None, response: Response | None = None
    ):
        logger.info("User %s has logged in.", user.id)

    async def on_after_register(self, user: User, request: Request | None = None):
        logger.info("User %s has registered.", user.id)

    async def on_after_forgot_password(
        self, user: User, token: str, request: Request | None = None
    ):
        # Cognee does not deliver the token. To support password resets, send it
        # to the user here, for example by email. Never log it: whoever reads it
        # can take over the account.
        logger.info("Password reset requested for user %s.", user.id)

    async def on_after_request_verify(self, user: User, token: str, request: Request | None = None):
        # Cognee does not deliver the token. To support email verification, send
        # it to the user here. Never log it: whoever reads it can verify an
        # address they do not own.
        logger.info("Verification requested for user %s.", user.id)

    async def authenticate(self, credentials: OAuth2PasswordRequestForm) -> User | None:
        try:
            user = await self.get_by_email(credentials.username)
        except exceptions.UserNotExists:
            await asyncio.to_thread(self.password_helper.hash, credentials.password)
            return None

        try:
            verified, updated_password_hash = await asyncio.to_thread(
                self.password_helper.verify_and_update, credentials.password, user.hashed_password
            )
        except UnknownHashError:
            raise HTTPException(
                status_code=400,
                detail="This user does not have a password. Use API key authentication.",
            )

        if not verified:
            return None

        if updated_password_hash is not None:
            await self.user_db.update(user, {"hashed_password": updated_password_hash})

        return user

    async def get_by_token(self, token: str) -> User | None:
        relational_engine = get_relational_engine()
        prepared_api_key = prepare_api_key(token)

        # Resolve the API key AND the user in a single short-lived session, then
        # release the connection. The previous code called self.get() while this
        # session was open; self.get() borrows the request-scoped user_db session,
        # which then holds its own connection "idle in transaction" for the whole
        # request (across the slow completion call). Every concurrent authenticated
        # request therefore pinned two pooled connections at once, a circular wait
        # that deadlocks the pool once concurrency reaches its size and strands
        # backends "idle in transaction" (issue #4197). Using one session, released
        # immediately, keeps auth to a single connection held only for the lookup.
        async with relational_engine.get_async_session() as session:
            user_api_key = (
                await session.execute(select(UserApiKey).filter_by(api_key=prepared_api_key))
            ).scalar()

            if user_api_key is None:
                return None

            user = (
                await session.execute(
                    select(User)
                    .options(selectinload(User.roles), selectinload(User.tenants))
                    .filter_by(id=user_api_key.user_id)
                )
            ).scalar()

            if user is None:
                return None

            # Detach `user` before `_touch_api_key_last_used` calls `session.commit()`
            # so all loaded columns and relationships stay readable after close.
            if hasattr(session, "expunge"):
                session.expunge(user)

            # Best-effort "last seen" tracking on the key, throttled to one
            # write per API_KEY_LAST_USED_WRITE_INTERVAL. Reuses the already
            # open session (preserving the single-connection invariant above)
            # and must never break auth: any failure is logged and swallowed.
            try:
                await self._touch_api_key_last_used(session, user_api_key)
            except Exception as error:
                logger.warning("Failed to update API key last_used_at: %s", error, exc_info=True)

            return user

    @staticmethod
    async def _touch_api_key_last_used(session, user_api_key) -> None:
        now = datetime.now(timezone.utc)
        last_used_at = getattr(user_api_key, "last_used_at", None)
        if last_used_at is not None:
            if last_used_at.tzinfo is None:
                # SQLite hands back naive datetimes; stored values are UTC.
                last_used_at = last_used_at.replace(tzinfo=timezone.utc)
            if now - last_used_at < API_KEY_LAST_USED_WRITE_INTERVAL:
                return
        user_api_key.last_used_at = now
        await session.commit()


async def get_user_manager(user_db: SQLAlchemyUserDatabase = Depends(get_user_db)):
    yield UserManager(user_db)


get_user_manager_context = asynccontextmanager(get_user_manager)
