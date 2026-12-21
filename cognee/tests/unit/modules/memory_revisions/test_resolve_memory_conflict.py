"""``cognee.resolve_memory_conflict``: close a branched memory with a resolution revision.

The revision store, the file storage and the import are the real ones, on a
temporary SQLite database; the dataset authorization is a stand-in.
"""

import importlib
import json
from types import SimpleNamespace

import pytest

import cognee
from cognee.modules.data.exceptions.exceptions import DatasetNotFoundError
from cognee.modules.migration.sources.omp import OMPSource

data_methods = importlib.import_module("cognee.modules.data.methods")
relational_module = importlib.import_module("cognee.infrastructure.databases.relational")

pytestmark = pytest.mark.asyncio

FOREIGN = "store:11111111-1111-4111-8111-111111111111"
FIRST = "9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31"
LOCAL = "imported"


@pytest.fixture
def resolver(store, engine, monkeypatch):
    store.user.parent_user_id = None

    async def get_authorized_existing_datasets(datasets, permission, user):
        assert permission == "delete"
        if permission not in store.permissions:
            return []
        return [SimpleNamespace(id=store.datasets[name]) for name in datasets]

    monkeypatch.setattr(
        data_methods, "get_authorized_existing_datasets", get_authorized_existing_datasets
    )
    monkeypatch.setattr(relational_module, "get_relational_engine", lambda: engine)

    async def resolve(keep_rev: str):
        return await cognee.resolve_memory_conflict(
            FIRST, keep_rev, FOREIGN, dataset=LOCAL, user=store.user
        )

    return resolve


async def branched(store, tmp_path) -> None:
    """Two revisions of one memory that do not supersede each other."""
    for rev, body in (("r1a", "Status updates move to Friday"), ("r1b", "They move to Monday")):
        path = tmp_path / f"{rev}.json"
        path.write_text(
            json.dumps(
                {
                    "protocol_version": "0.6",
                    "origin": FOREIGN,
                    "exported_at": "2026-11-02T09:00:00Z",
                    "intent": "copy",
                    "memories": [
                        {
                            "identifier": FIRST,
                            "rev": rev,
                            "created_at": "2026-11-01T10:00:00Z",
                            "body": body,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        await store.run(OMPSource(path), dataset_name=LOCAL)


async def test_the_kept_head_supersedes_the_others_and_their_content_is_erased(
    store, resolver, tmp_path
):
    await branched(store, tmp_path)
    heads = {row.rev: row for row in (await store.revisions()).values() if row.is_head}
    assert set(heads) == {"r1a", "r1b"} and heads["r1a"].conflict_id

    resolved = await resolver("r1b")

    assert resolved["origin"] == FOREIGN and resolved["identifier"] == FIRST
    revisions = (await store.revisions()).values()
    (head,) = [row for row in revisions if row.is_head]
    assert head.rev == resolved["rev"] and head.conflict_id is None
    assert head.parents == ["r1b", "r1a"]
    assert head.envelope["provenance"][-1]["id"] == f"user:{store.user.id}"
    assert head.envelope["provenance"][-1]["contribution"] == "resolved"
    # Only the kept content is left, and no row waits to be erased.
    assert store.deleted == [heads["r1a"].data_id]
    assert set(await store.data_rows()) == {heads["r1b"].data_id}
    assert [row.data_id for row in revisions if row.data_id is not None] == [head.data_id]
    with pytest.raises(ValueError, match="no conflict"):
        await resolver("r1b")


async def test_resolving_needs_delete_on_the_dataset(store, resolver, tmp_path):
    await branched(store, tmp_path)
    store.permissions.discard("delete")

    with pytest.raises(DatasetNotFoundError):
        await resolver("r1b")

    assert len([row for row in (await store.revisions()).values() if row.is_head]) == 2
    assert store.deleted == []
