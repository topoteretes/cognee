"""Password hashing must not block the API or a standalone MCP server's event loop."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.security import OAuth2PasswordRequestForm
from fastapi_users.exceptions import UserNotExists

from cognee.modules.users.get_user_manager import UserManager


@pytest.mark.asyncio
async def test_password_login_hashes_off_the_event_loop():
    loop_thread = threading.get_ident()
    user = SimpleNamespace(hashed_password="old")
    db = AsyncMock()
    helper = Mock()
    manager = UserManager(db, password_helper=helper)
    manager.get_by_email = AsyncMock(side_effect=[UserNotExists(), user])
    form = OAuth2PasswordRequestForm(username="user@example.com", password="password")

    def hash_password(password):
        assert threading.get_ident() != loop_thread
        return "hash"

    def verify_password(password, stored):
        assert threading.get_ident() != loop_thread
        return True, "updated"

    helper.hash.side_effect = hash_password
    helper.verify_and_update.side_effect = verify_password

    assert await manager.authenticate(form) is None
    helper.hash.assert_called_once_with(form.password)
    assert await manager.authenticate(form) is user
    helper.verify_and_update.assert_called_once_with(form.password, "old")
    db.update.assert_awaited_once_with(user, {"hashed_password": "updated"})
