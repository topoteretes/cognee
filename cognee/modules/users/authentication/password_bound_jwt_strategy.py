import hashlib
import hmac
from typing import cast

import jwt
from fastapi_users import exceptions, models
from fastapi_users.authentication import JWTStrategy
from fastapi_users.jwt import decode_jwt, generate_jwt
from fastapi_users.manager import BaseUserManager
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.users.models import User
from cognee.shared.logging_utils import get_logger

logger = get_logger()

PASSWORD_FINGERPRINT_CLAIM = "pwd"


def password_fingerprint(secret: str, hashed_password: str | None) -> str:
    """HMAC of the stored password hash, keyed with the token secret.

    Shared by the access tokens here and the refresh tokens (``refresh_token.py``),
    so both stop working when the password changes and when the secret does.
    """
    message = (hashed_password or "").encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


async def _load_token_user(user_id) -> User | None:
    """Load the user and relationships in a short-lived session that closes at once."""
    async with get_relational_engine().get_async_session() as session:
        user = (
            await session.execute(
                select(User)
                .options(selectinload(User.roles), selectinload(User.tenants))
                .filter_by(id=user_id)
            )
        ).scalar()
        if user is not None:
            session.expunge(user)
        return user


class PasswordBoundJWTStrategy(JWTStrategy[models.UP, models.ID]):
    def _password_fingerprint(self, hashed_password: str | None) -> str:
        key = self.encode_key
        if isinstance(key, SecretStr):
            key = key.get_secret_value()
        return password_fingerprint(key, hashed_password)

    async def write_token(self, user: models.UP) -> str:
        data = {
            "sub": str(user.id),
            "aud": self.token_audience,
            PASSWORD_FINGERPRINT_CLAIM: self._password_fingerprint(user.hashed_password),
        }
        return generate_jwt(data, self.encode_key, self.lifetime_seconds, algorithm=self.algorithm)

    async def read_token(
        self, token: str | None, user_manager: BaseUserManager[models.UP, models.ID]
    ) -> models.UP | None:
        if token is None:
            return None

        try:
            data = decode_jwt(
                token, self.decode_key, self.token_audience, algorithms=[self.algorithm]
            )
        except jwt.PyJWTError:
            return None

        user_id = data.get("sub")
        if user_id is None:
            return None
        fingerprint = data.get(PASSWORD_FINGERPRINT_CLAIM)
        if not isinstance(fingerprint, str):
            logger.info(
                "Rejected a token for user %s: it has no password fingerprint "
                "(issued before session revocation was introduced).",
                user_id,
            )
            return None

        try:
            parsed_id = user_manager.parse_id(user_id)
        except exceptions.InvalidID:
            return None

        # Use user_manager.get when a unit test supplies a fake manager without a DB;
        # otherwise load in a short-lived session so subclass columns and relationships
        # are fully materialized before the session closes.
        if getattr(user_manager, "user_db", None) is None:
            try:
                user: models.UP | None = await user_manager.get(parsed_id)
            except (exceptions.UserNotExists, exceptions.InvalidID):
                return None
        else:
            user = cast(models.UP | None, await _load_token_user(parsed_id))
            if user is None:
                return None

        expected = self._password_fingerprint(user.hashed_password)
        if not hmac.compare_digest(fingerprint, expected):
            logger.info(
                "Rejected a token for user %s: the password changed after it was issued.",
                user.id,
            )
            return None
        return user
