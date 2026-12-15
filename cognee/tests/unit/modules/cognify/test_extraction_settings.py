"""Extraction settings: precedence, the fingerprint, and what is recorded (SDK-1952)."""

import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from pydantic import BaseModel

from cognee.infrastructure.engine import DataPoint
from cognee.modules.cognify.extraction_settings import (
    EXTRACTION_FINGERPRINT,
    apply_saved_extraction_settings,
    extraction_fingerprint,
    recorded_extraction_fingerprint,
    saved_graph_model_schema,
)
from cognee.modules.graph_models import graph_spec_to_json_schema
from cognee.modules.pipelines.models.DataItemStatus import (
    DataItemStatus,
    completed_stamp,
    is_data_item_completed,
    stamp_field,
)
from cognee.shared.data_models import KnowledgeGraph
from cognee.shared.exceptions import InvalidGraphSchemaError
from cognee.shared.graph_model_utils import (
    graph_model_to_graph_schema,
    graph_schema_to_graph_model,
    resolve_graph_model,
)
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
incremental = importlib.import_module("cognee.api.v1.update.incremental")

COMPLETED = DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED


class Author(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


class Paper(DataPoint):
    title: str
    authors: list[Author] = []
    metadata: dict = {"index_fields": ["title"]}


class OtherPaper(DataPoint):
    title: str
    year: int = 0
    metadata: dict = {"index_fields": ["title"]}


# --- The fingerprint --------------------------------------------------------- #


def test_the_fingerprint_tells_models_and_prompts_apart():
    default = extraction_fingerprint(KnowledgeGraph, None)
    assert default == extraction_fingerprint(KnowledgeGraph, None)
    assert default == extraction_fingerprint(KnowledgeGraph, ""), "an empty prompt is no prompt"
    assert default != extraction_fingerprint(KnowledgeGraph, "Extract facts only.")
    assert default != extraction_fingerprint(Paper, None)
    assert extraction_fingerprint(Paper, None) != extraction_fingerprint(OtherPaper, None)
    assert extraction_fingerprint(Paper, "a") != extraction_fingerprint(Paper, "b")


def test_a_model_keeps_its_fingerprint_across_the_forms_it_travels_in():
    """A run compares the fingerprint it computes with the one a document
    records, which another process may have computed from the model's schema
    (a saved schema, a worker's rebuilt task list). If a schema did not come
    back with the fingerprint it left with, every run would see every document
    as changed and extract it again."""
    saved_schema = graph_model_to_graph_schema(Paper)
    from_saved = resolve_graph_model(saved_schema)

    travels, worker_schema = cognify_module.graph_model_schema_for_workers(from_saved)
    assert travels
    in_worker = graph_schema_to_graph_model(worker_schema)

    assert extraction_fingerprint(from_saved, "p") == extraction_fingerprint(in_worker, "p")
    again = resolve_graph_model(saved_schema)
    assert extraction_fingerprint(from_saved, "p") == extraction_fingerprint(again, "p")


# --- Precedence -------------------------------------------------------------- #

# A dataset's saved graph schema is a graph-model spec, as PUT and PATCH /schema store it.
SPEC = {"entities": [{"name": "Person", "fields": [{"kind": "primitive", "name": "age"}]}]}
OTHER_SPEC = {"entities": [{"name": "Place", "fields": []}]}
SPEC_SCHEMA = graph_spec_to_json_schema(SPEC)


def test_a_saved_spec_builds_the_model_a_run_extracts_with():
    model = resolve_graph_model(saved_graph_model_schema(SPEC))
    assert issubclass(model, DataPoint) and model.__name__ == "Person"
    again = resolve_graph_model(saved_graph_model_schema(SPEC))
    assert extraction_fingerprint(model, None) == extraction_fingerprint(again, None)


def test_a_saved_schema_that_is_no_spec_is_refused_by_name():
    with pytest.raises(InvalidGraphSchemaError, match="not a valid graph-model spec"):
        saved_graph_model_schema({"nodes": []})


@pytest.mark.parametrize(
    "passed, saved, expected",
    [
        ((None, None), None, (None, None)),
        # A saved graph-model spec comes back as the JSON schema a run takes.
        ((None, None), (SPEC, "saved"), (SPEC_SCHEMA, "saved")),
        ((Paper, None), (SPEC, "saved"), (Paper, "saved")),
        ((None, "passed"), (SPEC, "saved"), (SPEC_SCHEMA, "passed")),
        # Passing the default model asks for it, whatever is saved.
        ((KnowledgeGraph, None), (SPEC, None), (KnowledgeGraph, None)),
        # An empty saved value is not a saved value.
        ((None, None), ({}, ""), (None, None)),
        ((None, None), (None, "saved"), (None, "saved")),
        # An empty prompt asks for the default prompts, whatever is saved.
        ((None, ""), (None, "saved"), (None, "")),
    ],
)
def test_what_the_call_passes_wins_over_what_is_saved(passed, saved, expected):
    configuration = (
        None if saved is None else SimpleNamespace(graph_schema=saved[0], custom_prompt=saved[1])
    )
    assert apply_saved_extraction_settings(*passed, configuration) == expected


# --- What a document records ------------------------------------------------- #


def test_the_completion_stamp_carries_what_the_tasks_recorded():
    assert completed_stamp() == COMPLETED
    assert completed_stamp({}) == COMPLETED
    stamp = completed_stamp({EXTRACTION_FINGERPRINT: "abc"})
    assert stamp == {"status": COMPLETED.value, EXTRACTION_FINGERPRINT: "abc"}
    assert is_data_item_completed(stamp)


def _row(dataset_id, slot):
    return SimpleNamespace(pipeline_status={COGNIFY_PIPELINE_NAME: {str(dataset_id): slot}})


def test_a_stamp_without_a_fingerprint_records_none():
    dataset_id = uuid4()
    recorded = _row(dataset_id, completed_stamp({EXTRACTION_FINGERPRINT: "abc"}))
    assert recorded_extraction_fingerprint(recorded, dataset_id) == "abc"
    # The bare status older runs wrote, also after a JSON round trip.
    assert recorded_extraction_fingerprint(_row(dataset_id, COMPLETED), dataset_id) is None
    assert recorded_extraction_fingerprint(_row(dataset_id, COMPLETED.value), dataset_id) is None
    unfinished = _row(dataset_id, {"status": "other", EXTRACTION_FINGERPRINT: "abc"})
    assert (
        stamp_field(unfinished, COGNIFY_PIPELINE_NAME, dataset_id, EXTRACTION_FINGERPRINT) is None
    )


# --- update(): the chunk-level engine ---------------------------------------- #


@pytest.mark.parametrize(
    "recorded, graph_model, custom_prompt",
    [
        ((KnowledgeGraph, None), KnowledgeGraph, None),
        ((Paper, None), Paper, None),
        ((Paper, "p"), Paper, "p"),
        ((KnowledgeGraph, "p"), KnowledgeGraph, "p"),
    ],
)
def test_the_settings_the_document_was_extracted_with_keep_the_chunk_level_path(
    recorded, graph_model, custom_prompt
):
    dataset_id = uuid4()
    slot = (
        COMPLETED
        if recorded is None
        else completed_stamp({EXTRACTION_FINGERPRINT: extraction_fingerprint(*recorded)})
    )
    incremental._require_same_extraction_settings(
        _row(dataset_id, slot), dataset_id, graph_model, custom_prompt
    )


@pytest.mark.parametrize(
    "recorded, graph_model, custom_prompt",
    [
        ((KnowledgeGraph, None), Paper, None),
        ((KnowledgeGraph, None), KnowledgeGraph, "p"),
        ((Paper, "p"), Paper, "other"),
        ((Paper, "p"), OtherPaper, "p"),
        ((Paper, "p"), KnowledgeGraph, None),
        # Stamped before fingerprints were recorded: what built it is unknown.
        (None, KnowledgeGraph, None),
        (None, Paper, None),
        (None, KnowledgeGraph, "p"),
    ],
)
def test_other_settings_are_refused_as_custom_extraction_config(
    recorded, graph_model, custom_prompt
):
    dataset_id = uuid4()
    slot = (
        COMPLETED
        if recorded is None
        else completed_stamp({EXTRACTION_FINGERPRINT: extraction_fingerprint(*recorded)})
    )
    with pytest.raises(incremental.IncrementalUpdateNotPossible) as raised:
        incremental._require_same_extraction_settings(
            _row(dataset_id, slot), dataset_id, graph_model, custom_prompt
        )
    assert raised.value.reason is incremental.RefusalReason.CUSTOM_EXTRACTION_CONFIG


# --- cognify(): datasets with different saved settings ----------------------- #


def _datasets_and_settings(saved_by_name):
    datasets = [SimpleNamespace(id=uuid4(), name=name) for name in saved_by_name]
    saved = {
        dataset.id: SimpleNamespace(graph_schema=settings[0], custom_prompt=settings[1])
        for dataset in datasets
        if (settings := saved_by_name[dataset.name]) is not None
    }
    return datasets, saved


async def _groups(datasets_argument, existing, saved, graph_model=None, custom_prompt=None):
    with (
        patch(
            "cognee.modules.data.methods.get_authorized_existing_datasets",
            AsyncMock(return_value=existing),
        ),
        patch(
            "cognee.modules.data.methods.get_dataset_configurations.get_dataset_configurations",
            AsyncMock(return_value=saved),
        ),
    ):
        return await cognify_module._extraction_settings_groups(
            datasets_argument, SimpleNamespace(id=uuid4()), graph_model, custom_prompt
        )


@pytest.mark.asyncio
async def test_datasets_with_nothing_saved_are_one_group_as_given():
    existing, saved = _datasets_and_settings({"a": None, "b": None})
    assert await _groups(["a", "b"], existing, saved) == [(["a", "b"], None, None)]
    assert await _groups(None, existing, saved) == [(None, None, None)]


@pytest.mark.asyncio
async def test_a_call_that_passes_both_settings_reads_nothing_saved():
    lookup = AsyncMock(side_effect=AssertionError("looked up saved settings"))
    with patch("cognee.modules.data.methods.get_authorized_existing_datasets", lookup):
        groups = await cognify_module._extraction_settings_groups(["a"], None, Paper, "passed")
    assert groups == [(["a"], Paper, "passed")]


@pytest.mark.asyncio
async def test_one_saved_setting_applies_to_the_call_as_given():
    existing, saved = _datasets_and_settings({"a": (SPEC, "saved")})
    assert await _groups("a", existing, saved) == [("a", SPEC_SCHEMA, "saved")]
    # A model of the caller's wins; the saved prompt still fills the gap.
    assert await _groups("a", existing, saved, graph_model=Paper) == [("a", Paper, "saved")]


@pytest.mark.asyncio
async def test_datasets_whose_saved_settings_differ_are_grouped_by_setting():
    existing, saved = _datasets_and_settings(
        {"a": (SPEC, None), "b": (SPEC, None), "c": (None, "saved"), "d": None}
    )
    by_name = {dataset.name: dataset.id for dataset in existing}

    groups = await _groups(["a", "b", "c", "d", "not-yet-a-dataset"], existing, saved)

    assert groups == [
        ([by_name["a"], by_name["b"]], SPEC_SCHEMA, None),
        ([by_name["c"]], None, "saved"),
        # A name that is no dataset yet has nothing saved and stays a name.
        ([by_name["d"], "not-yet-a-dataset"], None, None),
    ]


@pytest.mark.asyncio
async def test_a_passed_model_leaves_only_saved_prompts_to_tell_datasets_apart():
    existing, saved = _datasets_and_settings(
        {"a": (SPEC, None), "b": (OTHER_SPEC, None), "c": (None, "saved")}
    )
    by_name = {dataset.name: dataset.id for dataset in existing}

    groups = await _groups(None, existing, saved, graph_model=Paper)

    assert groups == [
        ([by_name["a"], by_name["b"]], Paper, None),
        ([by_name["c"]], Paper, "saved"),
    ]
