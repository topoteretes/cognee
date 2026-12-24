"""``VECTOR_COLLECTION_DIMENSIONS``: the setting, the cut, and who may apply it."""

import json
import math

import pytest

from cognee.infrastructure.databases.vector.collection_vector_length import (
    collection_vector_length,
    model_length_widths,
    query_for_collection,
    require_collection_lengths_apply,
    shorten_vector,
)
from cognee.infrastructure.databases.vector.config import get_vectordb_config
from cognee.infrastructure.databases.vector.create_vector_engine import create_vector_engine
from cognee.infrastructure.databases.vector.exceptions import (
    CollectionVectorLengthMismatchError,
    CollectionVectorLengthSettingError,
)
from cognee.infrastructure.databases.vector.vector_db_interface import validate_raw_vector_points


@pytest.fixture
def lengths(monkeypatch):
    """Set ``VECTOR_COLLECTION_DIMENSIONS`` (raw JSON) for the test; empty again afterwards."""

    def set_lengths(value) -> None:
        raw = value if isinstance(value, str) else json.dumps(value)
        monkeypatch.setenv("VECTOR_COLLECTION_DIMENSIONS", raw)
        get_vectordb_config.cache_clear()

    yield set_lengths
    monkeypatch.delenv("VECTOR_COLLECTION_DIMENSIONS", raising=False)
    get_vectordb_config.cache_clear()


def test_the_setting_is_empty_by_default(monkeypatch):
    monkeypatch.delenv("VECTOR_COLLECTION_DIMENSIONS", raising=False)
    get_vectordb_config.cache_clear()
    assert get_vectordb_config().vector_collection_dimensions == {}
    assert collection_vector_length("Entity_name", 1024) == 1024


def test_the_setting_is_read_from_json(lengths):
    lengths('{"Entity_name": 512, "EntityType_name": 256}')
    assert get_vectordb_config().vector_collection_dimensions == {
        "Entity_name": 512,
        "EntityType_name": 256,
    }
    assert collection_vector_length("Entity_name", 1024) == 512
    assert collection_vector_length("DocumentChunk_text", 1024) == 1024


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"Entity": 512}, "not a collection name"),
        ({"Entity name": 512}, "not a collection name"),
        ({"_name": 512}, "not a collection name"),
        ({"Entity_name": 0}, "at least 1"),
        ({"Entity_name": -4}, "at least 1"),
    ],
)
def test_a_name_or_length_that_cannot_be_right_is_refused_at_start(lengths, value, message):
    lengths(value)
    with pytest.raises(CollectionVectorLengthSettingError, match=message):
        get_vectordb_config()


def test_an_empty_setting_asks_nothing_of_the_engine(lengths):
    lengths({})

    def model_length():
        raise AssertionError("the model's length is not needed without the setting")

    require_collection_lengths_apply("turso", in_tree=True, model_length=model_length)


@pytest.mark.parametrize(
    ("provider", "in_tree"),
    [("turso", True), ("qdrant", False), ("pgvector", False)],
)
def test_a_vector_store_that_cannot_apply_it_refuses_the_setting(lengths, provider, in_tree):
    lengths({"Entity_name": 8})
    with pytest.raises(CollectionVectorLengthSettingError, match="does not support"):
        require_collection_lengths_apply(provider, in_tree=in_tree, model_length=lambda: 16)


@pytest.mark.parametrize("provider", ["lancedb", "pgvector", "PGVector"])
def test_lancedb_and_pgvector_take_the_setting(lengths, provider):
    lengths({"Entity_name": 8, "EntityType_name": 16})
    require_collection_lengths_apply(provider, in_tree=True, model_length=lambda: 16)


def test_a_length_above_the_model_s_is_refused(lengths):
    lengths({"Entity_name": 17})
    with pytest.raises(CollectionVectorLengthSettingError, match="longer than the embedding"):
        require_collection_lengths_apply("lancedb", in_tree=True, model_length=lambda: 16)


@pytest.mark.parametrize(
    "value",
    [
        {"DatasetRoute_text": 8},
        {"GlobalContextSummary_text": 8},
        {"DatasetRoute_text": 8, "GlobalContextSummary_text": 4},
    ],
)
def test_routing_rows_and_the_summaries_they_copy_have_one_length(lengths, value):
    lengths(value)
    with pytest.raises(CollectionVectorLengthSettingError, match="the same length"):
        require_collection_lengths_apply("lancedb", in_tree=True, model_length=lambda: 16)


def test_the_vector_factory_refuses_a_store_that_cannot_apply_it(lengths):
    """Checked before the store is reached, so nothing is connected to."""
    lengths({"Entity_name": 8})
    with pytest.raises(CollectionVectorLengthSettingError, match="turso"):
        create_vector_engine(vector_db_provider="turso", vector_db_url="", vector_db_name="")


def test_a_cut_vector_is_its_first_numbers_made_unit_length():
    cut = shorten_vector([3.0, 4.0, 12.0, 1.0], 2)
    assert cut == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(value * value for value in cut)) == pytest.approx(1.0)


def test_a_vector_of_the_wanted_length_is_left_as_it_is():
    vector = [3.0, 4.0]
    assert shorten_vector(vector, 2) is vector


def test_a_vector_is_never_made_longer_or_from_zeros():
    with pytest.raises(ValueError, match="cannot be cut"):
        shorten_vector([1.0, 2.0], 3)
    with pytest.raises(ValueError, match="unit length"):
        shorten_vector([0.0, 0.0, 1.0], 2)


def test_a_query_is_cut_for_a_collection_that_agrees_with_the_setting(lengths):
    lengths({"Entity_name": 2})
    assert query_for_collection("Entity_name", [3.0, 4.0, 12.0], 2) == pytest.approx([0.6, 0.8])


@pytest.mark.parametrize(
    ("value", "stored", "expected"),
    [({"Entity_name": 2}, 3, 2), ({}, 2, 3), ({"Entity_name": 1}, 2, 1)],
)
def test_a_collection_of_another_length_than_set_is_refused(lengths, value, stored, expected):
    lengths(value)
    with pytest.raises(CollectionVectorLengthMismatchError) as refused:
        query_for_collection("Entity_name", [3.0, 4.0, 12.0], stored)
    assert refused.value.collection_name == "Entity_name"
    assert refused.value.stored_dimensions == stored
    assert refused.value.configured_dimensions == expected
    assert "reembed_dataset" in refused.value.remediation


def test_a_store_s_model_length_is_read_from_the_collections_that_keep_it(lengths):
    lengths({"Entity_name": 8})
    widths = [("Entity_name", 8), ("DocumentChunk_text", 16), ("TextSummary_text", 16)]
    assert model_length_widths(widths) == [16, 16]


def test_a_raw_vector_may_have_the_model_s_or_the_collection_s_length():
    point = {"id": "a", "payload": {}}
    validate_raw_vector_points([{**point, "vector": [0.1] * 16}], 16, 8)
    validate_raw_vector_points([{**point, "vector": [0.1] * 8}], 16, 8)
    with pytest.raises(ValueError, match="expected size 16 or 8"):
        validate_raw_vector_points([{**point, "vector": [0.1] * 12}], 16, 8)
    with pytest.raises(ValueError, match="expected size 16$"):
        validate_raw_vector_points([{**point, "vector": [0.1] * 8}], 16)
