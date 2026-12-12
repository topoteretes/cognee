"""SDK-1141: live positions, feedback retries and payload-free count queries."""

import os
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import event, update

from cognee.infrastructure.databases.cache.sql.SqlCacheAdapter import SqlCacheAdapter
from cognee.infrastructure.databases.cache.sql.tables import cache_qa_entries
from cognee.infrastructure.databases.cache.tapes.TapesCacheAdapter import TapesCacheAdapter
from cognee.infrastructure.session.session_manager import SessionManager
from cognee.tests.unit.infrastructure.databases.cache.test_redis_adapter_crud import (
    _InMemoryRedisList,
)

APPLIED = "feedback_weights_applied"


@pytest_asyncio.fixture(params=["sqlite", "turso", "postgres", "tapes", "redis"])
async def adapter(request, tmp_path):
    if request.param == "redis":
        from cognee.infrastructure.databases.cache.redis.RedisAdapter import RedisAdapter

        module = "cognee.infrastructure.databases.cache.redis.RedisAdapter"
        with (
            patch(f"{module}.redis.Redis", return_value=MagicMock()),
            patch(f"{module}.aioredis.Redis", return_value=_InMemoryRedisList()),
        ):
            yield RedisAdapter(host="localhost", port=6379)
        return
    url = f"sqlite+aiosqlite:///{tmp_path}/cache.db"
    if request.param == "turso":
        pytest.importorskip("turso")
        from cognee.infrastructure.databases.turso import turso_url

        url = turso_url(str(tmp_path / "turso.db"))
    if request.param == "postgres":
        url = os.getenv("COGNEE_PG_TEST_URL")
        if not url:
            pytest.skip("COGNEE_PG_TEST_URL not set")
        url = url.replace("postgres://", "postgresql+asyncpg://").replace(
            "postgresql://", "postgresql+asyncpg://"
        )
    cls = TapesCacheAdapter if request.param == "tapes" else SqlCacheAdapter
    backend = cls(url, session_ttl_seconds=None)
    # Tapes mirrors writes; these tests exercise its inherited source of truth.
    if request.param == "tapes":
        backend._mirror_to_tapes = AsyncMock()
    try:
        yield backend
    finally:
        await backend.close()


async def seed(adapter, user, session, qa_id, **kwargs):
    # Write through SQL for tapes so this contract test needs no ingest server.
    writer = (
        SqlCacheAdapter.create_qa_entry
        if isinstance(adapter, SqlCacheAdapter)
        else type(adapter).create_qa_entry
    )
    await writer(adapter, user, session, qa_id, "context", "answer", qa_id=qa_id, **kwargs)


@pytest.mark.asyncio
async def test_live_count_and_ranges_across_gaps(adapter):
    user = str(uuid4())
    manager = SessionManager(cache_engine=adapter)
    assert await manager.get_qa_count(user_id=user, session_id="s") == 0
    for n in range(6):
        await seed(adapter, user, "s", str(n))
    await seed(adapter, user, "other", "other")
    await seed(adapter, f"other-{user}", "s", "other-user")
    await adapter.delete_qa_entry(user, "s", "1")
    assert await manager.get_qa_count(user_id=user, session_id="s") == 5
    entries = await manager.get_qa_entries_range(user_id=user, session_id="s", start=2, end=4)
    assert [entry.qa_id for entry in entries] == ["3", "4"]
    assert await manager.get_qa_entries_range(user_id=user, session_id="s", start=0, end=0) == []
    assert await manager.get_qa_entries_range(user_id=user, session_id="s", start=10, end=11) == []
    with pytest.raises(Exception, match="start"):
        await manager.get_qa_entries_range(user_id=user, session_id="s", start=-1, end=1)


@pytest.mark.asyncio
async def test_feedback_filter_preserves_late_ratings_and_partial_retries(adapter):
    user = str(uuid4())
    await seed(adapter, user, "s", "unrated")
    await seed(adapter, user, "s", "implicit")
    await seed(adapter, user, "s", "done", feedback_score=4, memify_metadata={APPLIED: True})
    await seed(
        adapter,
        user,
        "s",
        "partial",
        feedback_score=1,
        memify_metadata={APPLIED: False, "feedback_weights_applied_ids": ["node-1"]},
    )
    # Only boolean true is fully applied, matching the extractor's `is True`.
    for value in ("true", "garbage", 1):
        await seed(
            adapter, user, "s", str(value), feedback_score=3, memify_metadata={APPLIED: value}
        )
    await seed(adapter, user, "other", "foreign", feedback_score=2)
    if isinstance(adapter, SqlCacheAdapter):
        adapter.get_all_qa_entries = AsyncMock(side_effect=AssertionError("full session read"))
    entries = await adapter.get_unapplied_feedback_entries(
        user, "s", APPLIED, ["implicit", "foreign"]
    )
    assert [entry.qa_id for entry in entries] == ["implicit", "partial", "true", "garbage", "1"]
    assert entries[1].memify_metadata["feedback_weights_applied_ids"] == ["node-1"]
    await adapter.update_qa_entry(user, "s", "unrated", feedback_score=5)
    entries = await adapter.get_unapplied_feedback_entries(user, "s", APPLIED, [])
    assert entries[0].qa_id == "unrated"  # rating an old QA must not be missed by a count watermark


@pytest.mark.asyncio
async def test_sql_count_never_selects_payload_and_reads_do_not_refresh_ttl(adapter):
    if not isinstance(adapter, SqlCacheAdapter):
        pytest.skip("SQL query contract")
    user = str(uuid4())
    await seed(adapter, user, "s", "expired", feedback_score=4)
    await seed(adapter, user, "s", "live", feedback_score=4)
    async with adapter.sessionmaker() as session, session.begin():
        await session.execute(
            update(cache_qa_entries)
            .where(
                cache_qa_entries.c.user_id == user,
                cache_qa_entries.c.qa_id == "expired",
            )
            .values(expires_at=datetime.now(timezone.utc) - timedelta(days=1))
        )
    queries = []

    def capture(conn, cursor, statement, params, context, many):
        queries.append(statement)

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", capture)
    try:
        assert await adapter.get_qa_count(user, "s") == 1
        assert all("payload" not in query for query in queries)
        assert [e.qa_id for e in await adapter.get_qa_entries_range(user, "s", 0, 1)] == ["live"]
        assert [
            e.qa_id for e in await adapter.get_unapplied_feedback_entries(user, "s", APPLIED, [])
        ] == ["live"]
        assert all(not query.lstrip().upper().startswith("UPDATE") for query in queries)
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", capture)


@pytest.mark.asyncio
async def test_sql_feedback_batches_all_implicit_ids_without_duplicates(adapter):
    if not isinstance(adapter, SqlCacheAdapter):
        pytest.skip("SQL query contract")
    user = str(uuid4())
    await seed(adapter, user, "s", "explicit", feedback_score=4)
    await seed(adapter, user, "s", "implicit-first")
    await seed(adapter, user, "s", "implicit-last")
    ids = [
        "implicit-first",
        *(f"missing-{n}" for n in range(1200)),
        "implicit-last",
        "explicit",
        "implicit-first",
    ]
    bind_counts = []

    def capture(conn, cursor, statement, params, context, many):
        bind_counts.append(len(params))

    event.listen(adapter.engine.sync_engine, "before_cursor_execute", capture)
    try:
        entries = await adapter.get_unapplied_feedback_entries(user, "s", APPLIED, ids)
    finally:
        event.remove(adapter.engine.sync_engine, "before_cursor_execute", capture)
    assert [entry.qa_id for entry in entries] == ["explicit", "implicit-first", "implicit-last"]
    assert max(bind_counts) < 510  # existing 500-ID batch + scope/JSON predicate binds
