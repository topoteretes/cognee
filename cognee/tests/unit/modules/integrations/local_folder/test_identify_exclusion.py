"""E14: unpinned hash dedup never resolves into a folder-source member row."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.modules.data.models import Data
from cognee.modules.ingestion.identify_many import identify_many
from cognee.modules.integrations.local_folder.models import LocalFolderSourceMember


@pytest_asyncio.fixture
async def session_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'id.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: (
                Data.__table__.create(sync_conn, checkfirst=True),
                LocalFolderSourceMember.__table__.create(sync_conn, checkfirst=True),
            )
        )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    yield sessions
    await engine.dispose()


@pytest.mark.asyncio
async def test_member_row_is_excluded_from_dedup(session_factory):
    user = SimpleNamespace(id=uuid4(), tenant_id=None)
    dataset_id = uuid4()
    member_id, upload_id = uuid4(), uuid4()
    async with session_factory() as session:
        session.add_all(
            [
                Data(
                    id=member_id,
                    dataset_id=dataset_id,
                    owner_id=user.id,
                    content_hash="h1",
                    name="member.md",
                ),
                Data(
                    id=upload_id,
                    dataset_id=dataset_id,
                    owner_id=user.id,
                    content_hash="h1",
                    name="upload.md",
                ),
                Data(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    owner_id=user.id,
                    content_hash="h2",
                    name="only-member.md",
                ),
            ]
        )
        await session.flush()
        only_member_id = (
            await session.execute(
                __import__("sqlalchemy").select(Data.id).where(Data.content_hash == "h2")
            )
        ).scalar_one()
        session.add(
            LocalFolderSourceMember(
                source_id=uuid4(),
                data_id=member_id,
                dataset_id=dataset_id,
                relative_path="member.md",
                content_hash="h1",
            )
        )
        session.add(
            LocalFolderSourceMember(
                source_id=uuid4(),
                data_id=only_member_id,
                dataset_id=dataset_id,
                relative_path="only-member.md",
                content_hash="h2",
            )
        )
        await session.commit()

        async with session_factory() as lookup:
            result = await identify_many(["h1", "h2"], user, dataset_id, session=lookup)
    # h1 resolves to the upload (its own row); h2 has no non-member row.
    assert result == {"h1": upload_id}
