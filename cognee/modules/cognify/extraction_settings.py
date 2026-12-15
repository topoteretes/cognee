"""The graph model and prompt a dataset's documents are extracted with.

Two things live here. The precedence rule: an argument the caller passes wins,
then the setting saved for the dataset (``PUT /datasets/{dataset_id}/schema``),
then the default. And the fingerprint of the resolved pair, which a cognify run
records on the completion stamp of every item it completes, so a later run can
tell whether a document was built with the settings in force now:

- ``cognify()`` extracts a completed document again when its recorded
  fingerprint differs (``invalidate_changed_extraction``).
- ``update()`` replaces only the edited chunks when it matches, and rebuilds the
  document when it differs.

A document stamped before fingerprints existed records none, so what built it
is unknown: callers could already pass their own model and prompt. ``cognify()``
leaves such a document as it is, and ``update()`` rebuilds it on its first edit,
which records a fingerprint. Only documents on the standard route are extracted
with these settings; a code file or a DLT source is never extracted again
because they changed.
"""

import hashlib
import json
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ValidationError

from cognee.modules.cognify.config import GLINER_DEMO_EXTRACTOR
from cognee.modules.data.methods.get_dataset_configurations import get_dataset_configurations
from cognee.modules.graph_models import format_validation_error, graph_spec_to_json_schema
from cognee.modules.pipelines.models.DataItemStatus import stamp_field
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.exceptions import InvalidGraphSchemaError
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

logger = get_logger("cognify")

# The completion stamp field that holds a document's extraction fingerprint.
EXTRACTION_FINGERPRINT = "extraction_fingerprint"


def extraction_fingerprint(graph_model: type[BaseModel], custom_prompt: str | None) -> str:
    """A stable hash of the graph model and prompt an extraction runs with.

    The default ``KnowledgeGraph`` counts as "no model" and is not hashed by its
    schema, so a release that changes that class does not mark every document
    as changed. A custom model is hashed by its JSON schema, the form it is
    saved in and sent to other processes in.
    """
    schema = None
    if graph_model is not KnowledgeGraph:
        # Imported here: graph_model_utils imports cognee.tasks.graph at module load.
        from cognee.shared.graph_model_utils import graph_model_to_graph_schema

        schema = graph_model_to_graph_schema(graph_model)
    settings = {"graph_model": schema, "custom_prompt": custom_prompt or None}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def prompt_the_extractor_reads(extractor: str, custom_prompt: str | None) -> str | None:
    """The prompt to record and compare for ``extractor``: GLiNER reads none, so a
    prompt passed or saved changes nothing it extracts."""
    return None if extractor == GLINER_DEMO_EXTRACTOR else custom_prompt


def recorded_extraction_fingerprint(data_item: Any, dataset_id: UUID) -> str | None:
    """The fingerprint ``data_item``'s completion stamp records for the dataset, or
    None when it records none (see the module docstring)."""
    return stamp_field(data_item, COGNIFY_PIPELINE_NAME, dataset_id, EXTRACTION_FINGERPRINT)


def saved_graph_model_schema(graph_schema: dict[str, Any]) -> dict[str, Any]:
    """The JSON schema of a dataset's saved graph schema, the form a run takes a model in.

    What is saved is a graph-model spec (``GraphSchemaSpec``: ``entities``,
    ``options``, ``root``), as ``PUT`` and ``PATCH /datasets/{dataset_id}/schema``
    store it. One that is no valid spec raises ``InvalidGraphSchemaError``.
    """
    try:
        return graph_spec_to_json_schema(graph_schema)
    except ValidationError as error:
        raise InvalidGraphSchemaError(
            "The graph schema saved for the dataset is not a valid graph-model spec; "
            "replace it with PUT /datasets/{dataset_id}/schema. "
            f"{format_validation_error(error)}"
        ) from error


def apply_saved_extraction_settings(
    graph_model: type[BaseModel] | dict[str, Any] | None,
    custom_prompt: str | None,
    saved: Any,
) -> tuple[type[BaseModel] | dict[str, Any] | None, str | None]:
    """``(graph_model, custom_prompt)`` with what the caller left out taken from ``saved``.

    ``None`` means the caller did not pass the argument. ``saved`` is the
    dataset's configuration row or ``None``; an empty schema or prompt in it
    counts as not saved. A saved schema comes back as its JSON schema
    (``saved_graph_model_schema``). What neither names stays ``None``, the default.
    """
    if saved is not None:
        if graph_model is None and saved.graph_schema:
            graph_model = saved_graph_model_schema(saved.graph_schema)
        if custom_prompt is None:
            custom_prompt = saved.custom_prompt or None
    return graph_model, custom_prompt


async def resolve_extraction_settings(
    dataset_id: UUID,
    graph_model: type[BaseModel] | dict[str, Any] | None,
    custom_prompt: str | None,
) -> tuple[type[BaseModel], str | None]:
    """The model class and prompt one dataset is extracted with (see the module docstring)."""
    from cognee.shared.graph_model_utils import resolve_graph_model

    saved = (await get_dataset_configurations([dataset_id])).get(dataset_id)
    graph_model, custom_prompt = apply_saved_extraction_settings(graph_model, custom_prompt, saved)
    return resolve_graph_model(graph_model), custom_prompt
