"""Public distillation choices shared by trace capture and session improvement."""

from typing import Literal, get_args

DistillationMode = Literal["default", "coding"]


def validate_distillation_mode(mode: DistillationMode | None) -> None:
    """Reject typos before an SDK call writes a trace or starts an improve run."""
    if mode is not None and mode not in get_args(DistillationMode):
        raise ValueError("distillation_mode must be 'default' or 'coding'")
