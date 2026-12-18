"""A temporary SQLite database with every table, behind the revision store.

``store`` adds the surroundings of an import on top of it: stand-ins for
``add``, ``datasets.delete_data``, ``cognify``, the graph import pipeline and
the dataset and permission lookups, which keep the contract of the real ones.
"""

import hashlib
import importlib
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from cognee.infrastructure.databases.relational import Base
from cognee.infrastructure.databases.relational.create_relational_engine import (
    create_relational_engine,
)
from cognee.infrastructure.files.storage.LocalFileStorage import LocalFileStorage
from cognee.modules.data.models import Data
from cognee.modules.memory_revisions.models import MemoryRevision
from cognee.modules.migration.import_source import import_memory_source
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.users.exceptions import PermissionDeniedError

add_module = importlib.import_module("cognee.api.v1.add")
cognify_module = importlib.import_module("cognee.api.v1.cognify")
improve_module = importlib.import_module("cognee.api.v1.improve")
datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
migrations_startup_module = importlib.import_module("cognee.modules.migrations.startup")
permission_methods = importlib.import_module("cognee.modules.users.permissions.methods")
pipeline_module = importlib.import_module("cognee.modules.run_custom_pipeline")
storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
resolve_dataset_module = importlib.import_module(
    "cognee.modules.pipelines.layers.resolve_authorized_user_dataset"
)

# The dataset the ``store`` fixture resolves to the ``dataset_id`` fixture.
IMPORT_DATASET = "imported"

STORE_MODULES = (
    "get_store_origin",
    "queries",
    "erasure",
    "sync_local_revisions",
    "receive_revision",
    "receive_tombstone",
    "record_forget",
    "resolve_conflict",
    "withdrawals",
)


@pytest_asyncio.fixture
async def engine(tmp_path, monkeypatch):
    engine = create_relational_engine(
        db_path=str(tmp_path),
        db_name="memory_revisions_test.db",
        db_host="",
        db_port="",
        db_username="",
        db_password="",
        db_provider="sqlite",
    )
    async with engine.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    for name in STORE_MODULES:
        module = importlib.import_module(f"cognee.modules.memory_revisions.{name}")
        monkeypatch.setattr(module, "get_relational_engine", lambda: engine)
    yield engine
    await engine.engine.dispose()


@pytest.fixture
def dataset_id() -> UUID:
    return uuid4()


@pytest.fixture
def data_rows(engine, dataset_id):
    """Add, change and delete the dataset's Data rows as local work would."""

    class DataRows:
        async def add(self, data_id: UUID | None = None, **values) -> UUID:
            data_id = data_id or uuid4()
            row = {
                "name": "note",
                "mime_type": "text/plain",
                "raw_content_hash": "hash-1",
                "owner_id": uuid4(),
                **values,
            }
            async with engine.get_async_session() as session:
                session.add(Data(id=data_id, dataset_id=dataset_id, **row))
                await session.commit()
            return data_id

        async def change(self, data_id: UUID, **values) -> None:
            async with engine.get_async_session() as session:
                row = await session.get(Data, data_id)
                for key, value in values.items():
                    setattr(row, key, value)
                await session.commit()

        async def remove(self, *data_ids: UUID) -> None:
            async with engine.get_async_session() as session:
                await session.execute(delete(Data).where(Data.id.in_(data_ids)))
                await session.commit()

    return DataRows()


@pytest.fixture
def store(engine, dataset_id, tmp_path, monkeypatch):
    """The import's surroundings: datasets, permissions, add, delete and cognify."""
    state = SimpleNamespace(
        user=SimpleNamespace(id=uuid4(), tenant_id=None),
        permissions={"write", "share", "delete"},
        datasets={IMPORT_DATASET: dataset_id},
        add_calls=[],
        deleted=[],
        cognify_calls=[],
        improve_calls=[],
        pipeline_calls=[],
        graph_flushes=[],
        crash_in_add=False,
        add_stores_nothing=False,
    )
    storage = LocalFileStorage(str(tmp_path / "data"))

    async def run_migrations_and_block(*args, **kwargs):
        return None

    async def resolve_authorized_user_dataset(dataset_name, dataset_id=None, user=None):
        resolved = state.datasets.setdefault(dataset_name, uuid4())
        return user or state.user, SimpleNamespace(id=resolved, name=dataset_name)

    async def check_permission_on_dataset(user, permission_type, dataset_id):
        if permission_type not in state.permissions:
            raise PermissionDeniedError(f"No {permission_type} permission.")

    async def get_all_user_permission_datasets(user, permission_type):
        if permission_type not in state.permissions:
            return []
        return [SimpleNamespace(id=held) for held in state.datasets.values()]

    async def add(items, dataset_name=None, dataset_id=None, user=None, node_set=None):
        if state.crash_in_add:
            state.crash_in_add = False
            raise RuntimeError("the process died before add() stored anything")
        state.add_calls.append(
            SimpleNamespace(items=list(items), dataset_id=dataset_id, node_set=node_set)
        )
        if state.add_stores_nothing:
            # add() with RAISE_INCREMENTAL_LOADING_ERRORS=false: an errored run, no rows.
            return
        async with engine.get_async_session() as session:
            for item in items:
                digest = hashlib.md5(item.data.encode("utf-8")).hexdigest()
                location = await storage.store(f"text_{digest}.txt", item.data, overwrite=True)
                tags = [*(node_set or []), *(item.node_set or [])]
                row = await session.get(Data, item.data_id)
                if row is None:
                    row = Data(id=item.data_id, dataset_id=dataset_id)
                    session.add(row)
                row.name = f"text_{digest}"
                row.mime_type = "text/plain"
                row.raw_content_hash = digest
                row.owner_id = user.id
                row.label = item.label
                row.node_set = json.dumps(tags) if tags else None
                row.external_metadata = item.external_metadata
                row.original_data_location = location
                row.raw_data_location = location
            await session.commit()

    async def delete_data(dataset_id, data_id, user=None, delete_dataset_if_empty=False):
        if "delete" not in state.permissions:
            raise AssertionError("delete_data called by an importer without delete")
        state.deleted.append(data_id)
        async with engine.get_async_session() as session:
            await session.execute(
                delete(Data).where(Data.dataset_id == dataset_id, Data.id == data_id)
            )
            await session.commit()
        return {"status": "success"}

    async def cognify(**kwargs):
        state.cognify_calls.append(kwargs)
        return {kwargs["datasets"][0]: SimpleNamespace(pipeline_run_id=uuid4())}

    async def improve(**kwargs):
        state.improve_calls.append(kwargs)

    async def run_custom_pipeline(tasks, data, dataset, user=None, **options):
        """Run the graph import task once over the import's single data item."""
        state.pipeline_calls.append(SimpleNamespace(data=data, dataset=dataset, **options))
        ctx = PipelineContext(
            user=user, dataset=SimpleNamespace(id=state.datasets[dataset]), data_item=data[0]
        )
        for task in tasks:
            await task.executable(data, ctx=ctx)
        return {dataset: SimpleNamespace(pipeline_run_id=uuid4())}

    async def add_data_points(
        data_points, custom_edges=None, ctx=None, graph_only=False, owner_map=None
    ):
        state.graph_flushes.append(
            SimpleNamespace(
                nodes=list(data_points),
                edges=list(custom_edges or []),
                owner_map=owner_map,
                graph_only=graph_only,
                import_item_id=ctx.data_item.id,
            )
        )
        return data_points

    async def give_permission_on_dataset(*args, **kwargs):
        raise AssertionError("an import must never create a grant from a payload")

    monkeypatch.setattr(
        migrations_startup_module, "run_migrations_and_block", run_migrations_and_block
    )
    monkeypatch.setattr(
        resolve_dataset_module, "resolve_authorized_user_dataset", resolve_authorized_user_dataset
    )
    monkeypatch.setattr(
        permission_methods, "check_permission_on_dataset", check_permission_on_dataset
    )
    monkeypatch.setattr(
        permission_methods, "get_all_user_permission_datasets", get_all_user_permission_datasets
    )
    monkeypatch.setattr(
        permission_methods, "give_permission_on_dataset", give_permission_on_dataset
    )
    monkeypatch.setattr(add_module, "add", add)
    monkeypatch.setattr(datasets_module.datasets, "delete_data", staticmethod(delete_data))
    monkeypatch.setattr(cognify_module, "cognify", cognify)
    monkeypatch.setattr(improve_module, "improve", improve)
    monkeypatch.setattr(pipeline_module, "run_custom_pipeline", run_custom_pipeline)
    monkeypatch.setattr(storage_module, "add_data_points", add_data_points)

    async def run(source, dataset_name=IMPORT_DATASET, **options):
        return await import_memory_source(
            source, dataset_name=dataset_name, user=state.user, **options
        )

    async def data_rows(of_dataset=dataset_id) -> dict:
        async with engine.get_async_session() as session:
            rows = await session.scalars(select(Data).where(Data.dataset_id == of_dataset))
            return {row.id: row for row in rows}

    async def revisions(of_dataset=dataset_id) -> dict[str, MemoryRevision]:
        async with engine.get_async_session() as session:
            rows = await session.scalars(
                select(MemoryRevision).where(MemoryRevision.dataset_id == of_dataset)
            )
            return {f"{row.identifier}:{row.rev}": row for row in rows}

    state.run, state.data_rows, state.revisions = run, data_rows, revisions
    return state
