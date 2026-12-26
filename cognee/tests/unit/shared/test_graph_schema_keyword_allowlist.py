"""A graph model schema may only describe data shapes (SDK-1858).

``graph_schema_to_graph_model`` executes the source ``datamodel-code-generator`` writes
from the schema, and the generator reads keys of its own that name Python modules and
classes. Only allowlisted JSON Schema keywords reach it.
"""

import copy
import sys
from unittest.mock import patch

import pytest

from cognee.infrastructure.engine import DataPoint
from cognee.shared.exceptions import InvalidGraphSchemaError
from cognee.shared.graph_model_utils import (
    drop_unsupported_schema_keywords,
    graph_schema_to_graph_model,
)

CANARY_MODULE = "sdk_1858_canary"
EXTRAS_ALIAS = "#-datamodel-code-generator-#-extras-#-special-#"

# The keys the generator turns into ``import`` statements, base classes or field types.
IMPORT_KEYS = {
    "customTypePath": f"{CANARY_MODULE}.Thing",
    "customBasePath": f"{CANARY_MODULE}.Thing",
    "x-python-type": f"{CANARY_MODULE}.Thing",
    "x-python-import": {"module": CANARY_MODULE, "name": "Thing"},
    EXTRAS_ALIAS: {"x-python-type": f"{CANARY_MODULE}.Thing"},
}

# Other keys the generator reads that a data-shape schema has no use for.
OTHER_REFUSED_KEYS = {
    "$dynamicRef": "/etc/passwd",
    "$recursiveRef": "/etc/passwd",
    "$id": "http://169.254.169.254/schema.json",
    "default_factory": "list",
    "x-enum-varnames": ["A"],
    "x-anything": True,
}


def _schema() -> dict:
    return {
        "title": "Graph",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "owner": {"anyOf": [{"$ref": "#/$defs/Person"}, {"type": "null"}]},
        },
        "$defs": {
            "Person": {
                "title": "Person",
                "type": "object",
                "properties": {"name": {"type": "string"}},
            }
        },
    }


# Where in the schema a key is planted: every position holds a schema.
POSITIONS = {
    "root": lambda schema: schema,
    "property": lambda schema: schema["properties"]["name"],
    "defs_entry": lambda schema: schema["$defs"]["Person"],
    "defs_property": lambda schema: schema["$defs"]["Person"]["properties"]["name"],
    "items": lambda schema: schema["properties"]["tags"]["items"],
    "any_of_member": lambda schema: schema["properties"]["owner"]["anyOf"][0],
}


def _schema_with(position: str, key: str, value) -> dict:
    schema = _schema()
    POSITIONS[position](schema)[key] = copy.deepcopy(value)
    return schema


@pytest.fixture
def canary(tmp_path, monkeypatch):
    """An importable module whose import is the thing that must never happen."""
    (tmp_path / f"{CANARY_MODULE}.py").write_text("class Thing:\n    pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield
    sys.modules.pop(CANARY_MODULE, None)


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("key", IMPORT_KEYS)
def test_a_key_that_names_python_code_is_refused_and_nothing_is_imported(canary, key, position):
    schema = _schema_with(position, key, IMPORT_KEYS[key])

    with pytest.raises(InvalidGraphSchemaError) as raised:
        graph_schema_to_graph_model(schema)

    assert raised.value.status_code == 400
    assert repr(key) in raised.value.message
    assert CANARY_MODULE not in sys.modules


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("key", [*IMPORT_KEYS, *OTHER_REFUSED_KEYS])
def test_an_unsupported_key_is_refused_before_the_generator_runs(key, position):
    value = {**IMPORT_KEYS, **OTHER_REFUSED_KEYS}[key]

    with (
        patch("cognee.shared.graph_model_utils.generate") as generate,
        pytest.raises(InvalidGraphSchemaError, match="unsupported key"),
    ):
        graph_schema_to_graph_model(_schema_with(position, key, value))

    generate.assert_not_called()


def test_the_error_says_where_the_key_is():
    schema = _schema_with("defs_property", "customTypePath", "os.system")

    with pytest.raises(InvalidGraphSchemaError) as raised:
        graph_schema_to_graph_model(schema)

    assert "#/$defs/Person/properties/name/customTypePath" in raised.value.message


@pytest.mark.parametrize("key", ["properties", "$defs", "patternProperties"])
def test_a_schema_map_that_is_not_an_object_is_refused(key):
    schema = _schema()
    schema[key] = [{"customTypePath": "os.system"}]

    with pytest.raises(InvalidGraphSchemaError, match="must be an object"):
        graph_schema_to_graph_model(schema)


@pytest.mark.parametrize("value", ["os.system", 1, [[{"customTypePath": "os.system"}]]])
def test_a_schema_position_holding_something_else_is_refused(value):
    schema = _schema()
    schema["properties"]["name"] = value

    with pytest.raises(InvalidGraphSchemaError, match="must be an object or a boolean"):
        graph_schema_to_graph_model(schema)


def test_a_property_may_be_named_like_a_refused_key():
    """Property and ``$defs`` names are the caller's own, not schema keywords."""
    schema = _schema()
    schema["properties"]["customTypePath"] = {"type": "string"}
    schema["$defs"]["Person"]["properties"]["default_factory"] = {"type": "string"}

    model = graph_schema_to_graph_model(schema)

    assert "customTypePath" in model.model_fields


def test_data_may_hold_a_refused_key():
    """``default``, ``enum``, ``const`` and ``examples`` hold data, which is not a schema."""
    schema = _schema()
    payload = {"customTypePath": "os.system", "x-python-type": "os.system"}
    schema["properties"]["settings"] = {
        "type": "object",
        "default": payload,
        "examples": [payload],
    }

    model = graph_schema_to_graph_model(schema)

    assert model.model_fields["settings"].default == payload


def test_standard_keywords_build_a_model():
    schema = _schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["description"] = "A graph."
    schema["required"] = ["name"]
    schema["additionalProperties"] = False
    schema["properties"].update(
        {
            "name": {"type": "string", "minLength": 1, "maxLength": 80, "pattern": "^[A-Z]"},
            "kind": {"enum": ["a", "b"], "default": "a", "description": "Kind."},
            "version": {"const": 1},
            "score": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
            "born": {"type": "string", "format": "date", "examples": ["1879-03-14"]},
            "tags": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
            "labels": {"type": "object", "additionalProperties": {"type": "string"}},
            "legacy": {"type": "string", "deprecated": True, "readOnly": True},
        }
    )

    model = graph_schema_to_graph_model(schema)

    assert issubclass(model, DataPoint)
    assert set(schema["properties"]) <= set(model.model_fields)


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("key", [*IMPORT_KEYS, *OTHER_REFUSED_KEYS])
def test_dropping_unsupported_keys_gives_a_schema_that_is_accepted(key, position):
    value = {**IMPORT_KEYS, **OTHER_REFUSED_KEYS}[key]
    schema = _schema_with(position, key, value)

    cleaned = drop_unsupported_schema_keywords(schema)

    assert cleaned == _schema()
    assert schema != _schema(), "the schema given is left as it was"
    graph_schema_to_graph_model(cleaned)


def test_dropping_unsupported_keys_keeps_names_data_and_cognee_keys():
    schema = _schema()
    schema["properties"]["customTypePath"] = {"type": "string", "default": {"x-anything": 1}}
    schema["properties"]["owner"]["x-cognee-from-identity"] = "Person"
    schema["required"] = ["name"]

    assert drop_unsupported_schema_keywords(schema) == schema


# A key the allowlist refuses, hidden in data and reached by a ``$ref``.
HIDDEN = {
    "title": "Hidden",
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "customBasePath": f"{CANARY_MODULE}.Thing",
}


def _ref_into_property_data(keyword, value, pointer):
    schema = _schema()
    schema["properties"]["settings"] = {keyword: value}
    schema["properties"]["target"] = {"$ref": f"#/properties/settings/{pointer}"}
    return schema


def _ref_into_root_default():
    schema = _schema()
    schema["default"] = HIDDEN
    schema["properties"]["target"] = {"$ref": "#/default"}
    return schema


def _ref_into_defs_entry_data():
    schema = _schema()
    schema["$defs"]["Person"]["properties"]["settings"] = {"default": HIDDEN}
    schema["properties"]["target"] = {"$ref": "#/$defs/Person/properties/settings/default"}
    return schema


REFS_INTO_DATA = {
    "default": lambda: _ref_into_property_data("default", HIDDEN, "default"),
    "examples": lambda: _ref_into_property_data("examples", [HIDDEN], "examples/0"),
    "const": lambda: _ref_into_property_data("const", HIDDEN, "const"),
    "enum": lambda: _ref_into_property_data("enum", [HIDDEN], "enum/0"),
    "cognee_key": lambda: _ref_into_property_data(
        "x-cognee-from-identity", HIDDEN, "x-cognee-from-identity"
    ),
    "root_default": _ref_into_root_default,
    "defs_entry_data": _ref_into_defs_entry_data,
}


@pytest.mark.parametrize("case", REFS_INTO_DATA)
def test_a_ref_into_data_is_refused_and_nothing_is_imported(canary, case):
    """The generator reads what a ``$ref`` points at as a schema, data included."""
    with pytest.raises(InvalidGraphSchemaError, match=r"\$ref") as raised:
        graph_schema_to_graph_model(REFS_INTO_DATA[case]())

    assert raised.value.status_code == 400
    assert CANARY_MODULE not in sys.modules


@pytest.mark.parametrize(
    "ref",
    [
        "#/properties/name",
        "#/$defs/Person/properties/name",
        "#/$defs/Person%2Fproperties%2Fname",
        "#/$defs/Person~1properties~1name",
        "#/$defs/",
        "#/",
        "#anchor",
    ],
)
def test_a_ref_that_is_not_a_defs_entry_is_refused_before_the_generator_runs(ref):
    schema = _schema()
    schema["properties"]["target"] = {"$ref": ref}

    with (
        patch("cognee.shared.graph_model_utils.generate") as generate,
        pytest.raises(InvalidGraphSchemaError, match=r"\$ref"),
    ):
        graph_schema_to_graph_model(schema)

    generate.assert_not_called()


def test_a_ref_to_a_defs_entry_or_to_the_schema_itself_is_accepted():
    schema = _schema()
    schema["definitions"] = {"Tag": {"title": "Tag", "type": "object"}}
    schema["properties"]["tag"] = {"$ref": "#/definitions/Tag"}
    schema["properties"]["parent"] = {"anyOf": [{"$ref": "#"}, {"type": "null"}]}

    model = graph_schema_to_graph_model(schema)

    assert {"owner", "tag", "parent"} <= set(model.model_fields)
