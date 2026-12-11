"""``forget(data_id=...)`` of an OMP memory: tombstone first, then every head (plan unit 5)."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

forget_module = importlib.import_module("cognee.api.v1.forget.forget")
datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
erasure_module = importlib.import_module("cognee.modules.memory_revisions.erasure")
record_forget_module = importlib.import_module("cognee.modules.memory_revisions.record_forget")
data_methods = importlib.import_module("cognee.modules.data.methods")

pytestmark = pytest.mark.asyncio


def _receipt(dataset_id, data_id, status="success"):
    return {"status": status, "dataset_id": str(dataset_id), "data_id": str(data_id)}


async def test_tombstone_is_written_before_the_delete_and_every_head_goes():
    dataset_id, data_id, other_head = uuid4(), uuid4(), uuid4()
    user = SimpleNamespace(id=uuid4())
    steps = []

    async def tombstone_memory(*args):
        steps.append(("tombstone", *args))
        return [data_id, other_head]

    async def delete_data(*, dataset_id, data_id, user, delete_dataset_if_empty):
        steps.append(("delete", data_id, delete_dataset_if_empty))
        return _receipt(dataset_id, data_id)

    async def confirm_erased(confirmed_dataset_id, data_ids):
        steps.append(("confirm", confirmed_dataset_id, list(data_ids)))

    with (
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=dataset_id)),
        patch.object(forget_module, "_tombstone_memory", tombstone_memory),
        patch.object(datasets_module.datasets, "delete_data", delete_data),
        patch.object(erasure_module, "confirm_erased", confirm_erased),
    ):
        result = await forget_module._forget_data_item(data_id, dataset_id, user, "legal")

    assert steps == [
        ("tombstone", dataset_id, data_id, user, "legal"),
        ("delete", data_id, False),
        ("delete", other_head, False),
        ("confirm", dataset_id, [data_id, other_head]),
    ]
    assert result == {
        **_receipt(dataset_id, data_id),
        "search_history_removed": False,
        "tombstoned": True,
    }


async def test_failed_tombstone_leaves_the_content():
    dataset_id, data_id = uuid4(), uuid4()

    with (
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=dataset_id)),
        patch.object(
            forget_module, "_tombstone_memory", AsyncMock(side_effect=ConnectionError("down"))
        ),
        patch.object(datasets_module.datasets, "delete_data", AsyncMock()) as delete_data,
        pytest.raises(ConnectionError),
    ):
        await forget_module._forget_data_item(data_id, dataset_id, SimpleNamespace(id=uuid4()))

    delete_data.assert_not_awaited()


async def test_item_without_a_revision_is_deleted_without_a_tombstone():
    dataset_id, data_id = uuid4(), uuid4()

    with (
        patch.object(forget_module, "_resolve_dataset_id", AsyncMock(return_value=dataset_id)),
        patch.object(forget_module, "_tombstone_memory", AsyncMock(return_value=None)),
        patch.object(
            datasets_module.datasets,
            "delete_data",
            AsyncMock(return_value=_receipt(dataset_id, data_id)),
        ) as delete_data,
        patch.object(erasure_module, "confirm_erased", AsyncMock()) as confirm_erased,
    ):
        result = await forget_module._forget_data_item(
            data_id, dataset_id, SimpleNamespace(id=uuid4())
        )

    delete_data.assert_awaited_once()
    confirm_erased.assert_not_awaited()
    assert result["tombstoned"] is False


@pytest.mark.parametrize("found", [True, False])
async def test_tombstone_names_the_resolved_data_id(found):
    """A legacy id resolves to the row's id; a row already gone keeps the id given."""
    dataset_id, given_id, resolved_id = uuid4(), uuid4(), uuid4()
    user = SimpleNamespace(id=uuid4())
    expected_id = resolved_id if found else given_id
    forgotten = SimpleNamespace(data_ids=[expected_id])

    with (
        patch.object(
            data_methods,
            "get_data",
            AsyncMock(return_value=SimpleNamespace(id=resolved_id) if found else None),
        ) as get_data,
        patch.object(
            record_forget_module, "record_forget", AsyncMock(return_value=forgotten)
        ) as record_forget,
    ):
        data_ids = await forget_module._tombstone_memory(dataset_id, given_id, user, "error")

    get_data.assert_awaited_once_with(user.id, given_id, dataset_id, verify_owner=False)
    record_forget.assert_awaited_once_with(
        dataset_id, expected_id, forgotten_by=user, reason="error"
    )
    assert data_ids == [expected_id]


@pytest.mark.parametrize(
    "arguments",
    [
        {"data_id": uuid4(), "dataset": "notes", "reason": "spring clean"},
        {"dataset": "notes", "reason": "legal"},
        {"everything": True, "reason": "legal"},
        {"data_id": uuid4(), "dataset": "notes", "memory_only": True, "reason": "legal"},
    ],
)
async def test_reason_is_checked_before_anything_runs(arguments):
    with (
        patch.object(forget_module, "record_operation") as record_operation,
        pytest.raises(ValueError, match="reason"),
    ):
        await forget_module.forget(**arguments)

    record_operation.assert_not_called()
