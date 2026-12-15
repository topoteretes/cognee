"""Detected mappings (FR-0032 P4): folder pairings inferred from ingested rows."""

from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from cognee.modules.data.models import Data
from cognee.modules.integrations import credentials as credentials_store
from cognee.modules.integrations.local_folder import service
from cognee.modules.integrations.local_folder.models import LocalFolderSourceMember
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential


@pytest.fixture(autouse=True)
def _allowed_roots(monkeypatch):
    # Detection only proposes folders under the configured roots; the repo
    # .env on this host pins real user directories, so open the gate here.
    monkeypatch.setenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", "/")


def test_detection_collapses_recursive_tree_to_top_level_folder():
    from cognee.modules.integrations.local_folder.service import detect_candidate_roots

    ds = uuid4()
    rows = [(ds, f"/repo/a/f{i}.md") for i in range(5)] + [
        (ds, f"/repo/b/g{i}.md") for i in range(5)
    ]
    assert detect_candidate_roots(rows) == {(ds, Path("/repo")): 10}


def test_detection_merges_sibling_folders_at_branching_parent():
    # Paths alone cannot distinguish "ingested /s/1 recursively" from
    # "ingested a/ and b/ separately"; detection chooses the top-level
    # branching folder (the folder a recursive ingest would have selected).
    # Separate bindings remain available via the wizard.
    from cognee.modules.integrations.local_folder.service import detect_candidate_roots

    ds = uuid4()
    rows = [(ds, f"/s/1/a/f{i}.md") for i in range(10)] + [
        (ds, f"/s/1/b/f{i}.md") for i in range(10)
    ]
    assert detect_candidate_roots(rows) == {(ds, Path("/s/1")): 20}


def test_detection_descends_single_child_chains_to_ingested_folder():
    from cognee.modules.integrations.local_folder.service import detect_candidate_roots

    ds = uuid4()
    rows = [(ds, f"/s/2/serviceNow-Demo/docs/sub/f{i}.md") for i in range(3)]
    assert detect_candidate_roots(rows) == {(ds, Path("/s/2/serviceNow-Demo/docs/sub")): 3}


@pytest_asyncio.fixture
async def db(monkeypatch, tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'det.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: (
                IntegrationCredential.__table__.create(sync_conn, checkfirst=True),
                LocalFolderSourceMember.__table__.create(sync_conn, checkfirst=True),
                Data.__table__.create(sync_conn, checkfirst=True),
            )
        )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    fake_engine = SimpleNamespace(get_async_session=sessions)
    monkeypatch.setattr(service, "get_relational_engine", lambda: fake_engine)
    monkeypatch.setattr(credentials_store, "get_relational_engine", lambda: fake_engine)
    yield sessions
    await engine.dispose()


@pytest.mark.asyncio
async def test_detect_mappings_groups_by_folder_and_excludes_members(db, tmp_path, monkeypatch):
    user = SimpleNamespace(id=uuid4())
    dataset_id = uuid4()
    root = tmp_path / "docs"
    root.mkdir()
    member_id = uuid4()

    async def fake_datasets(datasets, permission, user_):
        return [SimpleNamespace(id=dataset_id, name="docs-and-guides")]

    monkeypatch.setattr(
        "cognee.modules.data.methods.get_authorized_existing_datasets", fake_datasets
    )

    async with db() as session:
        for index in range(6):
            session.add(
                Data(
                    id=uuid4(),
                    dataset_id=dataset_id,
                    owner_id=user.id,
                    name=f"doc{index}.md",
                    content_hash=f"h{index}",
                    original_data_location=(root / f"doc{index}.md").resolve().as_uri(),
                )
            )
        session.add(
            Data(
                id=member_id,
                dataset_id=dataset_id,
                owner_id=user.id,
                name="bound.md",
                content_hash="hb",
                original_data_location=(root / "bound.md").resolve().as_uri(),
            )
        )
        session.add(
            Data(
                id=uuid4(),
                dataset_id=dataset_id,
                owner_id=uuid4(),  # someone else's row: never suggested
                name="theirs.md",
                content_hash="ht",
                original_data_location=(root / "theirs.md").resolve().as_uri(),
            )
        )
        await session.flush()
        bound_source_id = uuid4()
        session.add(
            IntegrationCredential(
                provider="local_folder",
                provider_account_id=str(bound_source_id),
                user_id=user.id,
                auth_type="none",
                ciphertext=b"c",
                nonce=b"n",
                status="active",
            )
        )
        session.add(
            LocalFolderSourceMember(
                source_id=bound_source_id,
                data_id=member_id,
                dataset_id=dataset_id,
                relative_path="bound.md",
                content_hash="hb",
            )
        )
        await session.commit()

    mappings = await service.detect_mappings(user)
    assert len(mappings) == 1
    assert mappings[0].dataset_name == "docs-and-guides"
    assert mappings[0].folder_path == str(root)
    assert mappings[0].document_count == 6
