"""Sign in to the memory stored before cognee-mcp 1.0.0 with an email and password of your own.

Before 1.0.0 the sse and http transports ran every call as cognee's default user
(``default_user@example.com``, or ``DEFAULT_USER_EMAIL``), so the memory stored
through them belongs to that account. From 1.0.0 those transports need a
sign-in, and an account created on the sign-in page sees none of that memory.

This script asks for an email and a password and gives them to the default
account. Nothing is copied or moved: datasets, sessions and stored files are
keyed by the account's id, which does not change. The account that holds the
memory becomes the one you sign in with.

Run it once, with the MCP server stopped, in the environment the server runs in
(same ``.env``, same data directories):

    uv run python migrations/migrate_default_user_data.py

Direct mode only, and only the sse and http transports need it. stdio keeps
running as the default user. In API mode the memory lives in the cognee API,
whose accounts callers already sign in with.
"""

import asyncio
import sys
from uuid import UUID

from prompt_toolkit import PromptSession
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.output import create_output
from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import select

from cognee.base_config import get_base_config
from cognee.infrastructure.databases import relational
from cognee.modules.data.models import Dataset
from cognee.modules.users.get_user_db import get_user_db_context
from cognee.modules.users.get_user_manager import get_user_manager_context
from cognee.modules.users.methods.create_default_user import DEFAULT_USER_EMAIL
from cognee.run_migrations import run_migrations

# The password every default user had before cognee 1.6.0, and the one the old
# docker-compose.yml and `cognee-cli -ui` set. Anyone can sign in with it.
PUBLIC_DEFAULT_PASSWORD = "default_password"


class MigrationError(Exception):
    """The migration cannot run as asked. The message says what to change."""


def default_user_email() -> str:
    return get_base_config().default_user_email or DEFAULT_USER_EMAIL


def database_location() -> str:
    config = relational.get_relational_config()
    if config.db_host:
        return f"{config.db_provider} {config.db_host}:{config.db_port}/{config.db_name}"
    return f"{config.db_provider} {config.db_path}/{config.db_name}"


async def default_user_datasets() -> list[str]:
    """The names of the datasets the default user owns.

    Raises ``MigrationError`` when the database has no default user: the script
    is then running against another database than the MCP server's.
    """
    email = default_user_email()
    async with (
        relational.get_relational_engine().get_async_session() as session,
        get_user_db_context(session) as user_db,
    ):
        user = await user_db.get_by_email(email)
        if user is None:
            raise MigrationError(
                f"This database ({database_location()}) has no default user ({email}), so "
                "there is nothing to migrate. Run the script with the same .env and data "
                "directories as the MCP server. If the server ran with another "
                "DEFAULT_USER_EMAIL, set it here too."
            )
        names = await session.scalars(
            select(Dataset.name).where(Dataset.owner_id == user.id).order_by(Dataset.name)
        )
        return list(names)


async def migrate_default_user_data(email: str, password: str) -> UUID:
    """Give the default account ``email`` and ``password``. Returns the account's id.

    The id is what datasets, sessions and files are stored under, and it stays
    the same. An email that belongs to another account is refused: the memory
    of two accounts cannot be merged.
    """
    try:
        email = TypeAdapter(EmailStr).validate_python(email)
    except ValidationError as error:
        raise MigrationError(f"'{email}' is not an email address.") from error
    if not password:
        raise MigrationError("The password is empty.")
    if password == PUBLIC_DEFAULT_PASSWORD:
        raise MigrationError(
            f"'{PUBLIC_DEFAULT_PASSWORD}' is the password every old default user had. "
            "Choose one of your own."
        )

    async with (
        relational.get_relational_engine().get_async_session() as session,
        get_user_db_context(session) as user_db,
        get_user_manager_context(user_db) as user_manager,
    ):
        user = await user_db.get_by_email(default_user_email())
        if user is None:
            raise MigrationError(f"This database has no default user ({default_user_email()}).")
        holder = await user_db.get_by_email(email)
        if holder is not None and holder.id != user.id:
            raise MigrationError(
                f"{email} already belongs to another account, and the memory of two accounts "
                "cannot be merged. Choose an email no account uses yet."
            )
        await user_db.update(
            user, {"email": email, "hashed_password": user_manager.password_helper.hash(password)}
        )
        return user.id


async def main() -> None:
    """Show what the default user holds, ask for the email and password, migrate."""
    # The same migrations the server runs at start: a database written by an
    # older cognee has to match this one's tables before its users are read.
    await run_migrations()

    old_email = default_user_email()
    datasets = await default_user_datasets()
    print(f"\nDatabase: {database_location()}")
    print(f"The default user ({old_email}) owns {len(datasets)} dataset(s): {', '.join(datasets)}")
    print("Choose the email and password you will sign in to this memory with.\n")

    email = input("Email: ").strip()
    # Explicit output keeps the password mask active even with TERM=dumb.
    passwords: PromptSession[str] = PromptSession(
        is_password=True, history=DummyHistory(), output=create_output(always_prefer_tty=True)
    )
    password = await passwords.prompt_async("Password: ")
    if await passwords.prompt_async("Password again: ") != password:
        raise MigrationError("The two passwords differ. Nothing was changed.")
    await migrate_default_user_data(email, password)

    print(f"\nDone. The account that holds this memory now signs in as {email}.")
    print("Start the MCP server and sign in with that email and password.")
    if email != old_email:
        print(
            "\nstdio, the cognee SDK and the CLI run as the default user, which is now a new, "
            f"empty account.\nTo keep them on this memory, set DEFAULT_USER_EMAIL={email} in "
            "the .env they use."
        )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except MigrationError as error:
        sys.exit(f"Not migrated: {error}")
