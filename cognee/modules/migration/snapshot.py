"""Pydantic-native graph export: get your memory back as typed objects.

``cognee.export(..., format="pydantic")`` returns a :class:`GraphSnapshot` — a
Pydantic model whose ``nodes`` are rehydrated into the same DataPoint
subclasses that produced them (``Entity``, ``DocumentChunk``, your custom
models, ...). Because DataPoint *is* a Pydantic model, the full round trip is
native:

    snapshot = await cognee.export("main_dataset", format="pydantic")
    alice = snapshot.find(name="Alice")[0]       # a real Entity instance
    blob = snapshot.model_dump_json()            # lossless serialization
    again = GraphSnapshot.model_validate_json(blob)  # typed objects restored

``pydantic`` is the default export format. The export checks that the user can
read the dataset, then reads the graph data with that dataset's database
context set and passes the nodes and edges to :func:`build_snapshot`. The snapshot is an
in-memory copy: changing it does not change stored memory.

Rehydration resolves a node's stored ``type`` against all loaded DataPoint
subclasses (discovered via ``__subclasses__``, so importing your custom model
module is enough to get your own classes back). Unknown types degrade
gracefully to dynamically created DataPoint subclasses with ``extra="allow"``
so no property is lost. Only when even that model rejects the record does
rehydration keep just the base DataPoint fields (see :func:`rehydrate_node`).

The same building blocks serve other parts of Cognee: the archive importer
rehydrates raw nodes with :func:`rehydrate_node` before it stores them, and
the HTTP search and recall endpoints resolve a ``node_type`` name with
:func:`datapoint_registry`.
"""

import json
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny, create_model, field_validator

from cognee.infrastructure.engine import DataPoint
from cognee.shared.logging_utils import get_logger

logger = get_logger()

# Edge properties that are internal bookkeeping rather than knowledge content.
_SKIP_EDGE_KEYS = ("source_node_id", "target_node_id", "relationship_name")

# Base DataPoint fields are never relation targets for link_relations().
_BASE_FIELDS = frozenset(DataPoint.model_fields.keys())


def datapoint_registry() -> dict[str, type[DataPoint]]:
    """All currently loaded DataPoint subclasses, keyed by class name.

    Also keyed by ``module.ClassName`` so identically named classes from
    different modules stay individually addressable. The bare name maps to the
    first class found with that name.

    The registry is rebuilt on every call, so a class becomes resolvable as soon
    as its module is imported; no registration step is needed. Dynamic stand-in
    models created by :func:`rehydrate_node` are excluded, so a stand-in never
    takes the place of a real class.
    """
    registry: dict[str, type[DataPoint]] = {}

    def _walk(cls: type[DataPoint]) -> None:
        for subclass in cls.__subclasses__():
            # Dynamic fallback models are never authoritative for a type name.
            if issubclass(subclass, _DynamicDataPoint) or subclass is _DynamicDataPoint:
                continue
            registry.setdefault(subclass.__name__, subclass)
            registry[f"{subclass.__module__}.{subclass.__name__}"] = subclass
            _walk(subclass)

    _walk(DataPoint)
    return registry


class _DynamicDataPoint(DataPoint):
    """Base for on-the-fly models of unknown node types: keep every property."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")


_dynamic_models: dict[tuple[str, tuple[str, ...], tuple[str, ...]], type[DataPoint]] = {}


def _dynamic_model(
    type_name: str,
    property_names: Iterable[str] | None = None,
    index_fields: list[str] | None = None,
) -> type[DataPoint]:
    """A DataPoint subclass named ``type_name`` that DECLARES the record's
    properties as fields and bakes ``index_fields`` into the CLASS-level
    metadata default.

    Instance-level state is not enough on either count: downstream model
    machinery only sees declared fields. ``get_graph_from_model`` iterates
    declared fields when collecting node properties (``extra="allow"`` values
    are silently dropped — imported DocumentChunk text never reached storage),
    and rebuilds nodes through ``copy_model``, which re-applies class field
    defaults (a plain DataPoint metadata default of ``index_fields: []``
    dropped the embeddable-field markers, so nothing was vector-indexed).
    """
    extra_fields = tuple(
        sorted(
            name
            for name in (property_names or ())
            if name != "metadata" and name not in DataPoint.model_fields
        )
    )
    key = (type_name, extra_fields, tuple(index_fields or ()))
    if key not in _dynamic_models:
        field_definitions: dict[str, Any] = {name: (Any, None) for name in extra_fields}
        field_definitions["metadata"] = (dict, {"index_fields": list(index_fields or [])})
        _dynamic_models[key] = create_model(
            type_name, __base__=_DynamicDataPoint, **field_definitions
        )
    return _dynamic_models[key]


def _clean_properties(properties: dict[str, Any]) -> dict[str, Any]:
    props = dict(properties)
    # Graph stores may serialize dict-valued fields as JSON strings.
    for key in ("metadata", "belongs_to_set"):
        value = props.get(key)
        if isinstance(value, str):
            try:
                props[key] = json.loads(value)
            except (ValueError, TypeError):
                props.pop(key)
    return props


def rehydrate_node(
    properties: dict[str, Any], registry: dict[str, type[DataPoint]] | None = None
) -> DataPoint:
    """Turn stored node properties back into a typed DataPoint instance.

    Resolution order: the registered class for the node's ``type`` -> a
    dynamically created DataPoint subclass with the same name (``extra="allow"``)
    -> the dynamic class fed only DataPoint-safe base fields.

    The dynamic class is also used when the registered class rejects the record,
    for example when flat stored properties lack the relation fields the class
    requires. It declares the record's properties as fields and keeps
    ``metadata["index_fields"]`` as its class default. As a result, a
    rehydrated node can go back through ``add_data_points``: its properties are
    stored and, unless ``graph_only=True``, the fields named in ``index_fields``
    are vector-indexed. The archive importer relies on this when it restores
    raw nodes.

    ``metadata`` and ``belongs_to_set`` stored as JSON strings are parsed; a
    value that is not valid JSON is dropped. ``registry`` defaults to
    :func:`datapoint_registry`; pass one to reuse it across many nodes.
    """
    props = _clean_properties(properties)
    type_name = str(props.get("type") or "DataPoint")
    registry = registry if registry is not None else datapoint_registry()

    known = registry.get(type_name)
    if known is not None:
        try:
            return known(**props)
        except Exception:  # — fall back to a dynamic model
            logger.debug("Ignoring exception in rehydrate_node", exc_info=True)

    # Carry the record's properties and embeddable fields onto the dynamic
    # CLASS so they survive downstream field iteration and copy_model
    # rebuilds (see _dynamic_model).
    metadata = props.get("metadata")
    index_fields = metadata.get("index_fields") if isinstance(metadata, dict) else None

    try:
        # Created lazily: only when the registered class is absent or fails.
        return _dynamic_model(type_name, props, index_fields)(**props)
    except Exception:  # — final fallback below
        logger.debug("Ignoring exception in rehydrate_node", exc_info=True)

    base_safe = {key: value for key, value in props.items() if key in _BASE_FIELDS}
    return _dynamic_model(type_name, base_safe, index_fields)(**base_safe)


class GraphEdge(BaseModel):
    """A typed graph relationship between two node ids."""

    source_id: str
    target_id: str
    relationship: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphSnapshot(BaseModel):
    """A dataset's knowledge graph as typed Pydantic objects.

    ``nodes`` hold real DataPoint subclass instances (``SerializeAsAny`` keeps
    every subclass field through ``model_dump_json``; the before-validator
    rehydrates them on ``model_validate_json``), so the snapshot is both an
    in-memory object graph and a lossless file format.

    Use :meth:`find` and :meth:`nodes_of_type` to query nodes, :meth:`save`
    and :meth:`load` to keep a snapshot as a JSON file, and
    :meth:`link_relations` to follow relations as object attributes. Loading
    restores the original classes only for classes whose modules are imported
    at load time; other nodes become dynamic stand-ins that keep their
    properties, except in the base-fields-only case of :func:`rehydrate_node`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    dataset_name: str = ""
    dataset_id: str = ""
    nodes: list[SerializeAsAny[DataPoint]] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)

    @field_validator("nodes", mode="before")
    @classmethod
    def _rehydrate_nodes(cls, value):
        if not isinstance(value, list):
            return value
        registry = datapoint_registry()
        return [
            rehydrate_node(item, registry) if isinstance(item, dict) else item for item in value
        ]

    def nodes_of_type(self, node_type: str | type[DataPoint]) -> list[DataPoint]:
        if isinstance(node_type, type):
            return [node for node in self.nodes if isinstance(node, node_type)]
        return [node for node in self.nodes if node.type == node_type]

    def find(
        self, node_type: str | type[DataPoint] | None = None, **field_filters: Any
    ) -> list[DataPoint]:
        """Find nodes by type and/or exact field values: ``find(Entity, name="Alice")``."""
        nodes = self.nodes_of_type(node_type) if node_type is not None else list(self.nodes)
        for field_name, expected in field_filters.items():
            nodes = [node for node in nodes if getattr(node, field_name, None) == expected]
        return nodes

    def link_relations(self) -> "GraphSnapshot":
        """Re-attach edges as object references on declared relation fields.

        Nested DataPoints are flattened into edges at write time; this walks
        the edges back and, where the relationship name matches a field the
        source node's class declares (e.g. ``Entity.is_a``), sets the target
        instance on it — turning the two lists into a traversable object graph.

        Edges whose relationship is not a declared field, or that name a base
        DataPoint field, stay only in ``edges``. A field that already holds a
        single value is left unchanged; a list field gains each new target
        once. Mutates the nodes in place and returns ``self``.
        """
        by_id: dict[str, DataPoint] = {str(node.id): node for node in self.nodes}
        for edge in self.edges:
            source = by_id.get(edge.source_id)
            target = by_id.get(edge.target_id)
            if source is None or target is None:
                continue
            field_name = edge.relationship
            if field_name in _BASE_FIELDS or field_name not in type(source).model_fields:
                continue
            current = getattr(source, field_name, None)
            if current is None:
                object.__setattr__(source, field_name, target)
            elif isinstance(current, list) and target not in current:
                current.append(target)
        return self

    def save(self, path) -> None:
        from pathlib import Path

        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "GraphSnapshot":
        from pathlib import Path

        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def __repr__(self):
        return (
            f"GraphSnapshot(dataset={self.dataset_name!r}, "
            f"nodes={len(self.nodes)}, edges={len(self.edges)})"
        )


def build_snapshot(
    nodes,
    edges,
    dataset_name: str = "",
    dataset_id: str = "",
    link_relations: bool = False,
) -> GraphSnapshot:
    """Build a GraphSnapshot from ``get_graph_data()`` shapes.

    Nodes are ``(node_id, properties)`` tuples; edges are ``(source_id,
    target_id, relationship_name, properties)`` tuples. Node ids are written
    into each node's properties as strings before rehydration. Edge properties
    drop the endpoint and relationship keys that the edge already carries, and
    drop ``None`` values. ``link_relations=True`` calls
    :meth:`GraphSnapshot.link_relations` on the result.
    """
    snapshot = GraphSnapshot(
        dataset_name=dataset_name,
        dataset_id=dataset_id,
        nodes=[{**(properties or {}), "id": str(node_id)} for node_id, properties in nodes],
        edges=[
            GraphEdge(
                source_id=str(source),
                target_id=str(target),
                relationship=str(relationship),
                properties={
                    key: value
                    for key, value in (properties or {}).items()
                    if key not in _SKIP_EDGE_KEYS and value is not None
                },
            )
            for source, target, relationship, properties in edges
        ],
    )
    if link_relations:
        snapshot.link_relations()
    return snapshot
