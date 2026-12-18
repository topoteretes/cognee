"""Flags MCP tools that no test ever exercises.

A tool is registered by decorator, so adding one is easy and forgetting to test
it is easier. At the end of the run this reports every name in
``server.registry`` that was never invoked.

What it measures is invocation, not assertion quality: a tool called incidentally
by an unrelated test counts as covered. That is enough to catch the case this
exists for — a new tool with no test at all — and not enough to catch a test that
calls a tool and asserts nothing.

Warn-only by default. Set ``COGNEE_MCP_STRICT_TOOL_COVERAGE=1`` to fail the run
instead, which is the useful setting for CI. Strict mode only makes sense on a
full ``pytest tests/`` run: a filtered run (``-k``, or a single file) exercises
fewer tools and will report the rest as uncovered.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

MCP_ROOT = Path(__file__).resolve().parents[1]  # cognee-mcp/
if str(MCP_ROOT) not in sys.path:
    sys.path.insert(0, str(MCP_ROOT))

_STRICT_ENV = "COGNEE_MCP_STRICT_TOOL_COVERAGE"

_called: set[str] = set()
_uninstrumented: set[str] = set()


def _instrument(tool, module, name: str) -> None:
    """Route every call to ``name`` through a recorder.

    Both bindings need patching. ``registry.tool`` hands FastMCP the same
    function object it binds at module level, so rebinding one leaves the other
    pointing at the original: ``Tool.fn`` is what a client call reaches (directly
    or via the call_tool proxy) and the module attribute is what a test calling
    ``await server.forget()`` reaches.
    """
    original = tool.fn

    @functools.wraps(original)
    async def recording(*args, **kwargs):
        _called.add(name)
        return await original(*args, **kwargs)

    tool.fn = recording
    setattr(module, name, recording)


def pytest_sessionstart(session):
    from src import server

    # No transform is installed at import time, so this is the full catalog.
    tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}

    for name in server.registry.tags:
        tool = tools.get(name)
        if tool is None or not hasattr(tool, "fn"):
            _uninstrumented.add(name)
            continue
        _instrument(tool, server, name)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    from src import server

    registered = set(server.registry.tags)
    uncovered = sorted(registered - _called - _uninstrumented)

    if not uncovered and not _uninstrumented:
        terminalreporter.write_line(
            f"MCP tool coverage: all {len(registered)} registered tools exercised.",
            green=True,
        )
        return

    terminalreporter.section("MCP tool coverage", sep="-", yellow=True)
    for name in uncovered:
        terminalreporter.write_line(f"  {name} has no test coverage", yellow=True)
    for name in sorted(_uninstrumented):
        terminalreporter.write_line(
            f"  {name} could not be instrumented (coverage unknown)", yellow=True
        )
    if uncovered and not os.getenv(_STRICT_ENV):
        terminalreporter.write_line(f"  (set {_STRICT_ENV}=1 to fail on this)")


def pytest_sessionfinish(session, exitstatus):
    """Turn the report into a failure when strict mode is on."""
    if not os.getenv(_STRICT_ENV):
        return

    from src import server

    uncovered = set(server.registry.tags) - _called - _uninstrumented
    if uncovered:
        session.exitstatus = 1


@pytest.fixture
async def user_store(monkeypatch):
    """cognee's user tables in an in-memory database; returns a function that adds a user."""
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import StaticPool

    from cognee.infrastructure.databases import relational
    from cognee.infrastructure.databases.relational.ModelBase import Base
    from cognee.modules.users.models import User
    from cognee.modules.users.models.UserApiKey import UserApiKey

    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(
        relational, "get_relational_engine", lambda: SimpleNamespace(get_async_session=sessions)
    )

    async def add_user(*, password, is_active=True, api_key=False, email=None, is_superuser=False):
        """Add a user, with an API key when ``api_key`` is True or the key itself."""
        from cognee.modules.users.api_key.hash_api_key import prepare_api_key

        async with sessions() as session:
            user = User(
                email=email or f"{uuid4()}@example.com",
                hashed_password=password,
                is_active=is_active,
                is_superuser=is_superuser,
            )
            session.add(user)
            await session.flush()
            if api_key:
                stored_key = prepare_api_key(api_key) if isinstance(api_key, str) else "hashed-key"
                session.add(UserApiKey(user_id=user.id, api_key=stored_key))
            await session.commit()
            return user.id

    yield add_user
    await engine.dispose()
