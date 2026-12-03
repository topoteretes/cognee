import os
from uuid import uuid4

import pytest
import pytest_asyncio


async def _run_admin(url: str, statement: str) -> None:
    import asyncpg

    admin = await asyncpg.connect(url)
    try:
        await admin.execute(statement)
    finally:
        await admin.close()


@pytest_asyncio.fixture(params=["ladybug", "postgres"])
async def conflict_graph(request, tmp_path):
    """The graph adapter the conflict tests write to: Ladybug, or the Postgres graph
    adapter on a database of its own, which needs ``COGNEE_PG_TEST_URL``."""
    if request.param == "ladybug":
        from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

        graph = LadybugAdapter(str(tmp_path / "graph"), kuzu_buffer_pool_size=128 * 1024 * 1024)
        try:
            yield graph
        finally:
            await graph.close()
        return

    url = os.getenv("COGNEE_PG_TEST_URL")
    if not url:
        pytest.skip("set COGNEE_PG_TEST_URL to a disposable Postgres to run the Postgres graph")
    from sqlalchemy.engine import make_url

    from cognee.infrastructure.databases.graph.postgres_demo.adapter import PostgresDemoAdapter

    database = f"conflicts_{uuid4().hex}"
    await _run_admin(url, f'CREATE DATABASE "{database}"')
    graph = PostgresDemoAdapter(
        connection_string=make_url(url)
        .set(drivername="postgresql+asyncpg", database=database)
        .render_as_string(hide_password=False)
    )
    try:
        await graph.initialize()
        yield graph
    finally:
        await graph.close()
        await _run_admin(url, f'DROP DATABASE "{database}" WITH (FORCE)')
