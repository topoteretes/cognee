"""migrations/migrate_default_user_data.py: sign in to the default user's memory as yourself.

Before cognee-mcp 1.0.0 the sse and http transports ran every call as the
default user. The script gives that account an email and password the user
chooses; the account id, which everything is stored under, stays the same.
"""

import pytest
from fastapi_users.password import PasswordHelper
from migrations import migrate_default_user_data as migration
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from sqlalchemy import select

from cognee.base_config import get_base_config
from cognee.infrastructure.databases import relational
from cognee.modules.data.models import Dataset
from cognee.modules.users.methods.create_user import NO_PASSWORD_SENTINEL
from cognee.modules.users.models import User

DEFAULT_EMAIL = "default_user@example.com"


@pytest.fixture
async def default_user(user_store, monkeypatch):
    """The default user an earlier release left: no password, two datasets. Returns its id."""
    monkeypatch.setattr(get_base_config(), "default_user_email", None)
    user_id = await user_store(
        email=DEFAULT_EMAIL, password=NO_PASSWORD_SENTINEL, is_superuser=True
    )
    async with relational.get_relational_engine().get_async_session() as session:
        session.add_all(
            [
                Dataset(name="old_notes", owner_id=user_id),
                Dataset(name="mcp_memory", owner_id=user_id),
            ]
        )
        await session.commit()
    return user_id


async def _account(user_id) -> User:
    async with relational.get_relational_engine().get_async_session() as session:
        return await session.get(User, user_id)


async def _datasets_of(user_id) -> list[str]:
    async with relational.get_relational_engine().get_async_session() as session:
        names = await session.scalars(select(Dataset.name).where(Dataset.owner_id == user_id))
        return sorted(names)


async def _run_script(monkeypatch, email, password, confirmation):
    """Exercise the real password prompts with a simulated keyboard."""

    async def no_migrations():
        return None

    monkeypatch.setattr("builtins.input", lambda prompt: email)
    monkeypatch.setattr(migration, "run_migrations", no_migrations)
    with create_pipe_input() as keyboard, create_app_session(input=keyboard):
        keyboard.send_text(f"{password}\r{confirmation}\r")
        await migration.main()


@pytest.mark.asyncio
async def test_the_account_that_holds_the_memory_gets_the_new_sign_in(default_user):
    """Same account id, so every dataset is still its own; only how it signs in changes."""
    migrated = await migration.migrate_default_user_data("me@example.com", "chosen-by-me")

    account = await _account(default_user)
    assert migrated == default_user
    assert account.email == "me@example.com"
    assert PasswordHelper().verify_and_update("chosen-by-me", account.hashed_password)[0]
    assert account.is_superuser and account.is_active
    assert await _datasets_of(default_user) == ["mcp_memory", "old_notes"]


@pytest.mark.asyncio
async def test_the_public_default_password_is_replaced(user_store, monkeypatch):
    """A default user from before cognee 1.6.0 stops a server in Docker from
    starting. After the migration nobody signs in with the public password."""
    from src import oauth

    monkeypatch.setattr(get_base_config(), "default_user_email", None)
    user_id = await user_store(
        email=DEFAULT_EMAIL, password=PasswordHelper().hash("default_password"), is_superuser=True
    )
    assert await oauth.superusers_with_public_password() == [DEFAULT_EMAIL]

    await migration.migrate_default_user_data("me@example.com", "chosen-by-me")

    assert await oauth.superusers_with_public_password() == []
    account = await _account(user_id)
    assert not PasswordHelper().verify_and_update("default_password", account.hashed_password)[0]


@pytest.mark.asyncio
async def test_the_default_email_can_be_kept(default_user):
    await migration.migrate_default_user_data(DEFAULT_EMAIL, "chosen-by-me")

    account = await _account(default_user)
    assert account.email == DEFAULT_EMAIL
    assert PasswordHelper().verify_and_update("chosen-by-me", account.hashed_password)[0]


@pytest.mark.asyncio
async def test_an_email_of_another_account_is_refused(default_user, user_store):
    """Two accounts' memory cannot be merged, so neither account is touched."""
    other = await user_store(email="taken@example.com", password="hashed")

    with pytest.raises(migration.MigrationError, match="already belongs to another account"):
        await migration.migrate_default_user_data("taken@example.com", "chosen-by-me")

    account = await _account(default_user)
    assert account.email == DEFAULT_EMAIL
    assert account.hashed_password == NO_PASSWORD_SENTINEL
    assert (await _account(other)).hashed_password == "hashed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("email", "password", "reason"),
    [
        ("not-an-email", "chosen-by-me", "is not an email address"),
        ("me@example.com", "", "password is empty"),
        ("me@example.com", "default_password", "Choose one of your own"),
    ],
)
async def test_an_unusable_email_or_password_changes_nothing(default_user, email, password, reason):
    with pytest.raises(migration.MigrationError, match=reason):
        await migration.migrate_default_user_data(email, password)

    account = await _account(default_user)
    assert account.email == DEFAULT_EMAIL
    assert account.hashed_password == NO_PASSWORD_SENTINEL


@pytest.mark.asyncio
async def test_a_database_without_a_default_user_has_nothing_to_migrate(user_store, monkeypatch):
    """The script is then pointed at another database than the server's, and says so."""
    monkeypatch.setattr(get_base_config(), "default_user_email", None)
    await user_store(email="somebody@example.com", password="hashed")

    with pytest.raises(migration.MigrationError, match="same .env and data directories"):
        await migration.default_user_datasets()
    with pytest.raises(migration.MigrationError, match="no default user"):
        await migration.migrate_default_user_data("me@example.com", "chosen-by-me")


@pytest.mark.asyncio
@pytest.mark.parametrize("term", ["xterm", "dumb"])
async def test_the_script_shows_the_memory_asks_and_migrates(
    default_user, monkeypatch, capsys, term
):
    monkeypatch.setenv("TERM", term)
    password = "chosen-by-me"
    await _run_script(monkeypatch, " me@example.com ", password + "x\x7f", password)

    captured = capsys.readouterr()
    printed = captured.out
    assert f"The default user ({DEFAULT_EMAIL}) owns 2 dataset(s): mcp_memory, old_notes" in printed
    assert "now signs in as me@example.com" in printed
    # stdio, the SDK and the CLI would otherwise move to a new, empty default user.
    assert "DEFAULT_USER_EMAIL=me@example.com" in printed
    stars = "*" * len(password)
    assert f"Password: {stars}" in printed
    assert f"Password again: {stars}" in printed
    assert password not in printed + captured.err
    assert (await _account(default_user)).email == "me@example.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", ["chosen-by-mee", pytest.param("\x1b[A", id="up-arrow")])
async def test_unconfirmed_password_changes_nothing(default_user, monkeypatch, confirmation):
    # Up must not recall the first password into the confirmation prompt.
    with pytest.raises(migration.MigrationError, match="two passwords differ"):
        await _run_script(monkeypatch, "me@example.com", "chosen-by-me", confirmation)

    account = await _account(default_user)
    assert account.email == DEFAULT_EMAIL
    assert account.hashed_password == NO_PASSWORD_SENTINEL
