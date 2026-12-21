"""What a graph adapter keeps of a node or an edge, and how the rest is rebuilt on read.

Pure functions, no database. Of a node, an adapter keeps its class, the value of its
first index field, its other properties that differ from the class's constant
defaults, its two write times and its five source stamps. Of an edge, it keeps its
two ends, its relationship name and the properties that cannot be computed from
those: the edge id, the copies of the ends and of the relationship name, the default
feedback weight and an edge text built from the template are rebuilt on read, and so
is the "Document chunk mentions <name>: " prefix of a chunk's ``contains`` text.

Reads return exactly the dictionaries the graph interface describes: a node is
``{"id", "name", "type", **properties}``, an edge's properties are those
``ensure_default_edge_properties`` produces.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, ForwardRef, Literal, get_args, get_origin

from pydantic import BaseModel

from cognee.modules.engine.utils import generate_edge_object_id
from cognee.modules.graph.methods.sanitize_relational_payload import sanitize_relational_payload
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties
from cognee.modules.storage.utils import JSONEncoder

# The fields every DataPoint carries that say when and by which run a node was
# written. They are kept apart from the other properties: the times as two values,
# the stamps as one tuple that every node of the same run and task shares.
WRITE_TIMES = ("created_at", "updated_at")
SOURCE_STAMPS = (
    "source_pipeline",
    "source_task",
    "source_node_set",
    "source_user",
    "source_content_hash",
)

# Written by ``expand_with_nodes_and_edges`` on the ``contains`` edge from a chunk
# to an entity it mentions; must stay equal to that text.
CONTAINS_PREFIX = "Document chunk mentions {name}: "
_CHUNK_TYPE = "DocumentChunk"
ENTITY_TYPE = "Entity"
_CONTAINS = "contains"

# The format ``get_graph_from_model`` writes an edge's ``updated_at`` in, in UTC.
EDGE_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_DEFAULT_FEEDBACK_WEIGHT = 0.5


def to_json(value: Any) -> Any:
    """``value`` as the JSON an adapter keeps: NUL bytes removed, ids and times as text."""
    return json.loads(json.dumps(sanitize_relational_payload(value), cls=JSONEncoder))


def copy_json(value: Any) -> Any:
    """A copy of a JSON value: its dicts and lists are new, its scalars are shared.

    What an adapter reads back is JSON (decoded values, class defaults in kept form),
    so this is what ``copy.deepcopy`` would give, without its bookkeeping per object:
    a neighbourhood read rebuilds every node and edge in it.
    """
    if isinstance(value, dict):
        return {key: copy_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_json(item) for item in value]
    return value


def same_json(first: Any, second: Any) -> bool:
    """Whether two JSON values are equal, independent of key order."""
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def _may_hold_node(annotation: Any) -> bool:
    """Whether a field can hold another DataPoint, which the graph walk turns into an edge.

    Such a field is missing from a node's properties when it held one, so a missing
    key and a default value cannot be told apart: it gets no class default.
    """
    # A bare tuple is the ``(Edge, DataPoint)`` form of an edge.
    if annotation is Any or annotation is object or annotation is tuple:
        return True
    origin = get_origin(annotation)
    if origin is Literal:
        return False
    if origin is not None:
        return any(_may_hold_node(argument) for argument in get_args(annotation))
    if isinstance(annotation, (str, ForwardRef)):
        return True
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def class_defaults(node: Any) -> dict:
    """The constant field defaults of a node's class, in kept JSON form.

    Fields with a default factory, required fields, ``id`` and ``type``, and fields that
    can hold a DataPoint have none. A node that is not a pydantic model (an
    ``(id, properties)`` pair) has no class to read them from. The stamps' default
    (None) is what a node kept without stamps reads back.
    """
    if not isinstance(node, BaseModel):
        return {}
    defaults = {}
    for name, field in type(node).model_fields.items():
        if name in ("id", "type"):
            continue
        if field.is_required() or field.default_factory is not None:
            continue
        # ``belongs_to_set`` may hold NodeSets, but the walk always writes it as a
        # list of names (or None), so its default can be relied on.
        if name != "belongs_to_set" and _may_hold_node(field.annotation):
            continue
        defaults[name] = field.default
    return to_json(defaults)


def node_properties(node: Any) -> dict:
    """Every property of a node as JSON: a DataPoint's dump, or an ``(id, properties)`` pair."""
    if isinstance(node, tuple):
        properties = {**(node[1] or {}), "id": node[0]}
    elif hasattr(node, "model_dump"):
        properties = dict(node.model_dump())
    else:
        properties = dict(vars(node))
    return to_json(properties)


def text_field_of(properties: dict) -> str | None:
    """The first index field named by a node's ``metadata``, or None."""
    metadata = properties.get("metadata")
    index_fields = metadata.get("index_fields") if isinstance(metadata, dict) else None
    if not index_fields or not isinstance(index_fields[0], str):
        return None
    return index_fields[0]


def index_fields_of(properties: dict) -> list[str]:
    """Every index field named by a node's ``metadata``."""
    metadata = properties.get("metadata")
    index_fields = metadata.get("index_fields") if isinstance(metadata, dict) else None
    return [field for field in index_fields or [] if isinstance(field, str)]


def node_key(value: Any) -> str:
    """A node id as an adapter keeps it: its text, without NUL bytes, as the graph
    adapters have always keyed nodes. A UUID is its canonical text."""
    return sanitize_relational_payload(str(value))


@dataclass(frozen=True)
class StoredNode:
    """What is kept of one node: its class by name, its text, the properties that are
    not rebuilt, its write times and its source stamps."""

    uid: str
    type_name: str
    text: str | None
    props: dict | None
    created_at: int | None
    updated_at: int | None
    stamps: tuple[str | None, ...] | None


def split_node(properties: dict, text_field: str | None, defaults: dict) -> StoredNode:
    """What is kept of a node, given its class's text field and defaults.

    ``properties`` is ``node_properties(node)``. A write time that is not an integer
    and a stamp that is not a string stay with the other properties.
    """
    props = dict(properties)
    uid = node_key(props.pop("id", ""))
    type_name = str(props.pop("type", ""))

    times = []
    for field in WRITE_TIMES:
        value = props.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            del props[field]
            times.append(value)
        else:
            times.append(None)

    stamps = []
    for field in SOURCE_STAMPS:
        value = props.get(field)
        if value is None or isinstance(value, str):
            props.pop(field, None)
            stamps.append(value)
        else:
            stamps.append(None)

    text = None
    if text_field and isinstance(props.get(text_field), str):
        text = props.pop(text_field)
    for key, default in defaults.items():
        if key in props and same_json(props[key], default):
            del props[key]

    return StoredNode(
        uid=uid,
        type_name=type_name,
        text=text,
        props=props or None,
        created_at=times[0],
        updated_at=times[1],
        stamps=tuple(stamps) if any(stamp is not None for stamp in stamps) else None,
    )


def stored_properties(
    uid: Any,
    type_name: str,
    text_field: str | None,
    defaults: dict,
    text: str | None,
    props: dict | None,
    created_at: int | None = None,
    updated_at: int | None = None,
    stamps: tuple[str | None, ...] | None = None,
) -> dict:
    """The properties a node was written with, rebuilt from what was kept: the inverse of
    ``split_node``, with ``id`` and ``type``."""
    data = copy_json(defaults)
    data.update(copy_json(props or {}))
    if text_field and text is not None:
        data[text_field] = text
    if created_at is not None:
        data["created_at"] = created_at
    if updated_at is not None:
        data["updated_at"] = updated_at
    if stamps is not None:
        data.update(zip(SOURCE_STAMPS, stamps))
    data["id"] = str(uid)
    data["type"] = type_name
    return data


def interface_node(properties: dict) -> dict:
    """A node's properties as the graph interface returns them: ``{"id", "name", "type", ...}``.

    ``name`` is ``""`` for a node without one, as every graph adapter returns it.
    """
    data = dict(properties)
    node_id, type_name = data.pop("id"), data.pop("type")
    name = str(data.pop("name")) if "name" in data else ""
    return {"id": node_id, "name": name, "type": type_name, **data}


def node_content(stored: StoredNode) -> tuple:
    """What decides whether a stored node differs from an incoming one.

    The write times and the stamps say when and by which run a node was written, so
    they are not part of it. An ``Entity`` is described again by every document that
    mentions it, each in its own words and with its own relations, so for that type
    ``description`` and ``relations`` are left out too.
    """
    props = dict(stored.props or {})
    if stored.type_name == ENTITY_TYPE:
        props.pop("description", None)
        props.pop("relations", None)
    return stored.type_name, stored.text, json.dumps(props, sort_keys=True)


def is_chunk_contains(source_type: str, relationship_name: str) -> bool:
    """Whether an edge is a chunk's ``contains`` edge, whose text has a fixed prefix."""
    return source_type == _CHUNK_TYPE and relationship_name == _CONTAINS


# Bits of ``StoredEdge.rebuilt``: the properties an edge was written with that equal
# what its ends and its relationship name give, so they are not kept and are rebuilt on
# read. An edge written without one of them is read back without it.
_REBUILT_KEYS = {
    "source_node_id": 1,
    "target_node_id": 2,
    "relationship_name": 4,
    "edge_object_id": 8,
    "feedback_weight": 16,
}
TEMPLATE_TEXT = 32
CONTAINS_PREFIX_REMOVED = 64


def _rebuilt_values(source: dict, target: dict, relationship_name: str) -> dict:
    return {
        "source_node_id": source["id"],
        "target_node_id": target["id"],
        "relationship_name": relationship_name,
        "edge_object_id": generate_edge_object_id(source["id"], target["id"], relationship_name),
        "feedback_weight": _DEFAULT_FEEDBACK_WEIGHT,
    }


def _template_text(source: dict, target: dict, relationship_name: str) -> str:
    """The edge text ``ensure_default_edge_properties`` builds when an edge has none."""
    edge = (source["id"], target["id"], relationship_name, {})
    return ensure_default_edge_properties([edge], nodes=[source, target])[0][3]["edge_text"]


def _parse_edge_time(value: Any) -> datetime | None:
    """``value`` as a time when it is in ``EDGE_TIME_FORMAT`` and formats back to itself."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.strptime(value, EDGE_TIME_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return parsed if parsed.strftime(EDGE_TIME_FORMAT) == value else None


@dataclass(frozen=True)
class StoredEdge:
    """What is kept of one edge besides its ends and relationship name."""

    props: dict | None
    updated_at: datetime | None
    rebuilt: int


def split_edge(
    source: dict, target: dict, relationship_name: str, properties: dict | None
) -> StoredEdge:
    """What is kept of an edge's properties.

    ``source`` and ``target`` are the kept ends as ``interface_node`` returns them, so
    what is rebuilt is computed from what a read computes it from: the copies of the
    ends and of the relationship name, the edge id, the default weight, a template edge
    text, and the prefix of a chunk's ``contains`` text.
    """
    kept = to_json(properties or {})
    rebuilt = 0
    for key, value in _rebuilt_values(source, target, relationship_name).items():
        if key in kept and kept[key] == value:
            del kept[key]
            rebuilt |= _REBUILT_KEYS[key]

    updated_at = _parse_edge_time(kept.get("updated_at"))
    if updated_at is not None:
        del kept["updated_at"]

    edge_text = kept.get("edge_text")
    if isinstance(edge_text, str):
        prefix = CONTAINS_PREFIX.format(name=target["name"])
        if edge_text == _template_text(source, target, relationship_name):
            del kept["edge_text"]
            rebuilt |= TEMPLATE_TEXT
        elif is_chunk_contains(source["type"], relationship_name) and edge_text.startswith(prefix):
            kept["edge_text"] = edge_text[len(prefix) :]
            rebuilt |= CONTAINS_PREFIX_REMOVED
    return StoredEdge(kept or None, updated_at, rebuilt)


def build_edge(
    source: dict,
    target: dict,
    relationship_name: str,
    props: dict | None,
    updated_at: datetime | None,
    rebuilt: int,
) -> dict:
    """The inverse of ``split_edge``: the properties the edge was written with."""
    data = copy_json(props or {})
    for key, value in _rebuilt_values(source, target, relationship_name).items():
        if rebuilt & _REBUILT_KEYS[key]:
            data[key] = value
    if rebuilt & TEMPLATE_TEXT:
        data["edge_text"] = _template_text(source, target, relationship_name)
    elif rebuilt & CONTAINS_PREFIX_REMOVED:
        data["edge_text"] = CONTAINS_PREFIX.format(name=target["name"]) + data["edge_text"]
    if updated_at is not None:
        data["updated_at"] = updated_at.astimezone(timezone.utc).strftime(EDGE_TIME_FORMAT)
    return data
