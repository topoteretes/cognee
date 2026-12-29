from itertools import permutations
from uuid import UUID

import pytest

from cognee.modules.agent_memory.sanitization import (
    MAX_SERIALIZED_VALUE_LENGTH,
    MAX_TRACE_CONTAINER_ITEMS,
    sanitize_value,
    truncate_text,
)


@pytest.mark.parametrize("entries", permutations([(1, "integer"), ("1", "string")]))
def test_string_key_keeps_its_name_in_either_order(entries):
    assert sanitize_value(dict(entries)) == {"1": "string", "1_2": "integer"}


@pytest.mark.parametrize(
    "entries", permutations([(1, "integer"), ("1", "string"), ("1_2", "reserved")])
)
def test_collision_suffix_does_not_take_an_existing_key(entries):
    assert sanitize_value(dict(entries)) == {
        "1": "string",
        "1_2": "reserved",
        "1_3": "integer",
    }


@pytest.mark.parametrize("order", ["uuid-first", "string-first"])
def test_uuid_and_string_collisions_are_preserved_inside_nested_containers(order):
    identifier = UUID("00000000-0000-0000-0000-000000000001")
    entries = [(identifier, "uuid"), (str(identifier), "string")]
    if order == "string-first":
        entries.reverse()

    result = sanitize_value({"nested": [dict(entries)]})

    assert result == {"nested": [{str(identifier): "string", f"{identifier}_2": "uuid"}]}


def test_collision_handling_preserves_the_container_limit():
    # The 20-item cap applies before collisions are resolved, so the two
    # colliding keys count towards it and the last two "key_N" entries are cut.
    entries = [(1, "integer"), ("1", "string")]
    entries.extend((f"key_{index}", index) for index in range(MAX_TRACE_CONTAINER_ITEMS))

    result = sanitize_value(dict(entries))

    assert len(result) == MAX_TRACE_CONTAINER_ITEMS
    assert result["1"] == "string"
    assert result["1_2"] == "integer"
    assert f"key_{MAX_TRACE_CONTAINER_ITEMS - 2}" not in result


def test_noncolliding_keys_keep_the_existing_representation():
    assert sanitize_value({"name": "value", 2: (True, None)}) == {
        "name": "value",
        "2": [True, None],
    }


def test_long_keys_are_truncated_like_values():
    key = "x" * (MAX_SERIALIZED_VALUE_LENGTH * 5)

    (result_key,) = sanitize_value({key: 1})

    assert len(result_key) == MAX_SERIALIZED_VALUE_LENGTH
    assert result_key.endswith("...")


def test_long_keys_that_collide_after_truncation_stay_within_the_cap():
    """Two keys that differ only past the cap collide once cut; the suffix must fit too."""
    prefix = "x" * (MAX_SERIALIZED_VALUE_LENGTH * 2)
    first, second = prefix + "a", prefix + "b"

    result = sanitize_value({first: 1, second: 2})

    assert sorted(result.values()) == [1, 2]
    assert all(len(key) <= MAX_SERIALIZED_VALUE_LENGTH for key in result)
    kept, suffixed = result
    assert kept == "x" * (MAX_SERIALIZED_VALUE_LENGTH - 3) + "..."
    assert suffixed == "x" * (MAX_SERIALIZED_VALUE_LENGTH - 5) + "..._2"


def test_object_keys_are_deterministic():
    class Opaque:
        pass

    class WithId:
        id = "abc"

    assert sanitize_value({Opaque(): 1}) == {"<Opaque>": 1}
    assert sanitize_value({WithId(): 1}) == {"WithId:abc": 1}


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (-1, ""),
        (0, ""),
        (1, "h"),
        (2, "he"),
        (3, "..."),
        (4, "h..."),
        (11, "hello world"),
        (20, "hello world"),
    ],
)
def test_truncate_text_respects_small_limits(limit, expected):
    assert truncate_text("hello world", limit) == expected


def test_truncate_text_never_exceeds_the_limit():
    for limit in range(-2, 20):
        assert len(truncate_text("hello world", limit)) <= max(limit, 0)


def test_truncate_text_keeps_short_values_unchanged():
    assert truncate_text("hi", 2) == "hi"
    assert truncate_text("", 0) == ""
