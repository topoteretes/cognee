"""The JSON Schema feature matrix of the graph-model conversion.

A graph model crosses the HTTP boundary as a JSON Schema, so the pair
graph_schema_to_graph_model / graph_model_to_graph_schema has to carry a
schema faithfully: the model the LLM is asked to fill in, and the schema the
receiving side rebuilds it from, must describe the same thing.

This module is the matrix of what the conversion does with each JSON Schema
feature, the round-trip stability that follows from it, and the errors a
schema that cannot be converted raises. It needs no LLM, no database and no
network: the conversion is pure.
"""

import datetime
import uuid
from typing import Any

import pytest
from pydantic import AwareDatetime

from cognee.shared.exceptions import InvalidGraphSchemaError
from cognee.shared.graph_model_utils import (
    graph_model_to_graph_schema,
    graph_schema_to_graph_model,
    resolve_graph_model,
)

# The fields DataPoint brings with it; they are not part of the schema.
DATA_POINT_FIELDS = {
    "id",
    "created_at",
    "updated_at",
    "ontology_valid",
    "ontology_uri",
    "version",
    "topological_rank",
    "metadata",
    "type",
    "belongs_to_set",
    "source_pipeline",
    "source_task",
    "source_node_set",
    "source_user",
    "source_content_hash",
    "feedback_weight",
    "importance_weight",
}

TAG_DEFINITION = {
    "type": "object",
    "properties": {"label": {"type": "string"}},
    "required": ["label"],
}


def schema_for(property_schema: dict, *, required: bool = True, defs: dict | None = None) -> dict:
    """A one-property schema, with the property's shape under test."""
    schema = {
        "title": "Holder",
        "type": "object",
        "properties": {"value": property_schema},
    }
    if required:
        schema["required"] = ["value"]
    if defs:
        schema["$defs"] = defs
    return schema


def declared_fields(model) -> dict:
    """The fields the schema declared, without the ones DataPoint adds."""
    return {
        name: field for name, field in model.model_fields.items() if name not in DATA_POINT_FIELDS
    }


# The primitives, and what each becomes.
PRIMITIVES = [
    ({"type": "string"}, str),
    ({"type": "integer"}, int),
    ({"type": "number"}, float),
    ({"type": "boolean"}, bool),
]


@pytest.mark.parametrize(("property_schema", "expected"), PRIMITIVES)
def test_a_primitive_becomes_its_python_type(property_schema, expected):
    """Each primitive type maps to the Python type the graph stores."""
    model = graph_schema_to_graph_model(schema_for(property_schema))

    assert declared_fields(model)["value"].annotation is expected


@pytest.mark.parametrize(
    ("property_schema", "expected"),
    [
        ({"type": "array", "items": {"type": "string"}}, list[str]),
        ({"type": "array", "items": {"type": "integer"}}, list[int]),
        (
            {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
            list[list[int]],
        ),
    ],
)
def test_an_array_becomes_a_list(property_schema, expected):
    """An array becomes a list of the type its items declare."""
    model = graph_schema_to_graph_model(schema_for(property_schema))

    assert declared_fields(model)["value"].annotation == expected


def test_a_nested_object_becomes_its_own_class():
    """An inline object becomes a class of its own, reachable from the parent."""
    model = graph_schema_to_graph_model(
        schema_for(
            {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        )
    )

    nested = declared_fields(model)["value"].annotation
    assert isinstance(nested, type)
    assert nested.__name__ == "Value"
    assert nested.model_fields["city"].annotation is str


def test_a_reference_resolves_to_the_class_it_names():
    """A $ref to a $defs entry becomes that entry's class, not a bare name."""
    model = graph_schema_to_graph_model(
        schema_for(
            {"$ref": "#/$defs/Tag"},
            defs={"Tag": TAG_DEFINITION},
        )
    )

    referenced = declared_fields(model)["value"].annotation
    assert isinstance(referenced, type)
    assert referenced.__name__ == "Tag"
    assert referenced.model_fields["label"].annotation is str


def test_an_array_of_references_becomes_a_list_of_that_class():
    """An array of $refs becomes a list of the referenced class."""
    model = graph_schema_to_graph_model(
        schema_for(
            {"type": "array", "items": {"$ref": "#/$defs/Tag"}},
            defs={"Tag": TAG_DEFINITION},
        )
    )

    referenced = declared_fields(model)["value"].annotation
    assert referenced.__origin__ is list
    assert referenced.__args__[0].__name__ == "Tag"


def test_an_enum_becomes_an_enum_class():
    """An enum becomes a class whose members are the enum values."""
    model = graph_schema_to_graph_model(schema_for({"enum": ["red", "green"]}))

    enum_class = declared_fields(model)["value"].annotation
    assert [member.value for member in enum_class] == ["red", "green"]


def test_a_nullable_property_becomes_optional():
    """A property that also allows null becomes Optional."""
    model = graph_schema_to_graph_model(
        schema_for({"anyOf": [{"type": "string"}, {"type": "null"}]})
    )

    annotation = declared_fields(model)["value"].annotation
    assert annotation == (str | None)


def test_a_union_becomes_a_python_union():
    """anyOf over two concrete types becomes a union of them."""
    model = graph_schema_to_graph_model(
        schema_for({"anyOf": [{"type": "string"}, {"type": "integer"}]})
    )

    assert declared_fields(model)["value"].annotation == (str | int)


@pytest.mark.parametrize(
    ("format_name", "expected"),
    [
        ("date-time", AwareDatetime),
        ("date", datetime.date),
        ("uuid", uuid.UUID),
    ],
)
def test_a_formatted_string_becomes_its_python_type(format_name, expected):
    """A format the schema names gives the field its Python type."""
    model = graph_schema_to_graph_model(schema_for({"type": "string", "format": format_name}))

    assert declared_fields(model)["value"].annotation is expected


def test_a_free_form_object_becomes_a_dict():
    """An object without declared properties becomes a dict."""
    model = graph_schema_to_graph_model(
        schema_for({"type": "object", "additionalProperties": True})
    )

    assert declared_fields(model)["value"].annotation == dict[str, Any]


def test_a_required_property_stays_required():
    """A property the schema requires is required on the model."""
    model = graph_schema_to_graph_model(schema_for({"type": "string"}))

    assert declared_fields(model)["value"].is_required()


def test_an_optional_property_is_not_required():
    """A property the schema does not require is optional on the model."""
    model = graph_schema_to_graph_model(schema_for({"type": "string"}, required=False))

    assert not declared_fields(model)["value"].is_required()


def test_a_default_makes_the_property_optional_and_is_kept():
    """A property with a default is optional, and keeps the default."""
    model = graph_schema_to_graph_model(
        schema_for({"type": "string", "default": "anon"}, required=False)
    )

    field = declared_fields(model)["value"]
    assert not field.is_required()
    assert field.default == "anon"


def test_a_description_is_kept():
    """The description a schema gives a property stays on the field."""
    model = graph_schema_to_graph_model(
        schema_for({"type": "string", "description": "the display name"})
    )

    assert declared_fields(model)["value"].description == "the display name"


def test_the_declared_properties_are_the_only_ones_on_the_model():
    """The model carries the schema's properties, not DataPoint's own fields."""
    model = graph_schema_to_graph_model(schema_for({"type": "string"}))

    assert set(declared_fields(model)) == {"value"}


def test_the_schema_survives_a_round_trip():
    """Schema -> model -> schema keeps the properties the schema declared."""
    schema = {
        "title": "Person",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "kind": {"enum": ["a", "b"]},
        },
        "required": ["name", "age"],
    }

    rebuilt = graph_model_to_graph_schema(graph_schema_to_graph_model(schema))

    assert rebuilt["title"] == "Person"
    assert rebuilt["type"] == "object"
    # The schema carries the properties it declared, plus the metadata default
    # every class carries.
    assert set(rebuilt["properties"]) == {"name", "age", "tags", "kind", "metadata"}
    assert set(rebuilt["required"]) == {"name", "age"}
    assert rebuilt["properties"]["name"]["type"] == "string"
    assert rebuilt["properties"]["age"]["type"] == "integer"


def test_the_round_trip_is_stable():
    """A second round trip changes nothing: the conversion is idempotent."""
    schema = {
        "title": "Person",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
        "required": ["name"],
    }

    first = graph_model_to_graph_schema(graph_schema_to_graph_model(schema))
    second = graph_model_to_graph_schema(graph_schema_to_graph_model(first))

    assert first == second


def test_a_round_trip_keeps_the_field_types():
    """The model rebuilt from a round-tripped schema has the same field types."""
    schema = {
        "title": "Person",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "age"],
    }

    first = graph_schema_to_graph_model(schema)
    second = graph_schema_to_graph_model(graph_model_to_graph_schema(first))

    assert declared_fields(first)["name"].annotation == declared_fields(second)["name"].annotation
    assert declared_fields(first)["age"].annotation == declared_fields(second)["age"].annotation
    assert declared_fields(first)["tags"].annotation == declared_fields(second)["tags"].annotation


def test_a_nested_class_survives_the_round_trip():
    """A nested object is still a class of its own after a round trip."""
    schema = {
        "title": "Person",
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        },
        "required": ["address"],
    }

    rebuilt = graph_model_to_graph_schema(graph_schema_to_graph_model(schema))

    assert "Address" in rebuilt["$defs"]
    assert rebuilt["$defs"]["Address"]["properties"]["city"]["type"] == "string"


def test_a_schema_whose_root_is_not_an_object_is_rejected():
    """A root that cannot hold a graph is refused, with a message that says so."""
    with pytest.raises(InvalidGraphSchemaError, match="root must be an object"):
        resolve_graph_model({"title": "Person", "type": "string"})


def test_a_title_that_is_not_a_class_name_is_rejected():
    """A schema whose title cannot name a class is refused."""
    with pytest.raises(InvalidGraphSchemaError, match="PascalCase"):
        resolve_graph_model({"title": "my model", "type": "object"})


def test_a_missing_title_is_rejected():
    """A schema without a title cannot name its root class."""
    with pytest.raises(InvalidGraphSchemaError, match="PascalCase"):
        resolve_graph_model({"type": "object"})


def test_defs_that_are_not_an_object_are_rejected():
    """A $defs that is not an object is refused."""
    with pytest.raises(InvalidGraphSchemaError, match="\\$defs"):
        resolve_graph_model({"title": "Person", "type": "object", "$defs": []})


def test_a_graph_model_that_is_not_a_model_class_is_rejected():
    """A class that is not a Pydantic model is refused."""
    with pytest.raises(InvalidGraphSchemaError, match="not a Pydantic model"):
        resolve_graph_model(dict)


def test_a_graph_model_that_is_not_an_object_is_rejected():
    """A graph model that is neither a class nor a schema is refused."""
    with pytest.raises(InvalidGraphSchemaError, match="must be a model class"):
        resolve_graph_model("Person")
