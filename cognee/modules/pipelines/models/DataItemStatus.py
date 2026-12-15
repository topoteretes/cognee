import enum
from typing import Any


class DataItemStatus(str, enum.Enum):
    DATA_ITEM_PROCESSING_COMPLETED = "DATA_ITEM_PROCESSING_COMPLETED"


# The ``PipelineContext.extras`` key under which a task names fields to record on its
# item's completion stamp (see ``completed_stamp``).
ITEM_STAMP_FIELDS = "item_stamp_fields"


def completed_stamp(fields: dict[str, Any] | None = None) -> Any:
    """The value a completed item's ``pipeline_status`` slot takes.

    The bare status, or with ``fields`` a dict that carries the status under
    ``"status"`` beside them: what a task recorded about how it processed the
    item, for a later run to compare with.
    """
    status = DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED
    return {"status": status.value, **fields} if fields else status


def is_data_item_completed(status_value: Any) -> bool:
    """Whether a per-item ``pipeline_status`` slot records a completed run.

    The slot (``Data.pipeline_status[pipeline_name][str(dataset_id)]``) has two
    accepted representations: the legacy bare string/enum value, and a dict
    carrying the status under its ``"status"`` key (the shape planned for the
    hash-aware rollout, so it can grow fields like ``content_hash`` without
    breaking readers). Anything else — a missing slot, ``None``, an unrelated
    string, or a dict without a completed status — is not completed.
    """
    if isinstance(status_value, dict):
        status_value = status_value.get("status")
    return status_value == DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED


def is_item_stamped(item: Any, pipeline_name: str, dataset_id: Any) -> bool:
    """Whether ``item`` (a ``Data`` row) records ``pipeline_name`` completed in ``dataset_id``."""
    slots = (getattr(item, "pipeline_status", None) or {}).get(pipeline_name) or {}
    return is_data_item_completed(slots.get(str(dataset_id)))


def stamp_field(item: Any, pipeline_name: str, dataset_id: Any, field: str) -> Any:
    """What ``item``'s completion stamp for ``pipeline_name`` in ``dataset_id`` records
    under ``field``; None when the item is not completed or the stamp has no such field."""
    slots = (getattr(item, "pipeline_status", None) or {}).get(pipeline_name) or {}
    slot = slots.get(str(dataset_id))
    if isinstance(slot, dict) and is_data_item_completed(slot):
        return slot.get(field)
    return None
