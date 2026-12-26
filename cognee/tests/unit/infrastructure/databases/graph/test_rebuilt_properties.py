"""What a graph adapter keeps of a node or an edge, and that a read rebuilds it.

No database: ``rebuilt_properties`` is pure. A node keeps its text field apart, only the
properties that differ from its class's constant defaults, its write times as two values
and its source stamps as one tuple. An edge keeps only the properties that its ends and
its relationship name do not give, with a bit for each one it was written with, so it is
read back with exactly the keys it had.
"""

from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph import rebuilt_properties
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.models import Entity, EntityType
from cognee.modules.graph.utils import get_graph_from_model
from cognee.modules.graph.utils.prepare_edges_for_storage import ensure_default_edge_properties


def _stored_and_rebuilt(node):
    """Split a node as a first write would (its class's defaults) and rebuild it."""
    properties = rebuilt_properties.node_properties(node)
    text_field = rebuilt_properties.text_field_of(properties)
    defaults = rebuilt_properties.class_defaults(node)
    row = rebuilt_properties.split_node(properties, text_field, defaults)
    rebuilt = rebuilt_properties.stored_properties(
        row.uid,
        row.type_name,
        text_field,
        defaults,
        row.text,
        row.props,
        row.created_at,
        row.updated_at,
        row.stamps,
    )
    return properties, row, rebuilt


def _stamped(node):
    node.source_pipeline = "cognify_pipeline"
    node.source_task = "extract_graph"
    node.source_user = str(uuid4())
    node.source_content_hash = "hash"
    return node


def test_an_entity_keeps_its_name_as_text_and_only_non_default_properties():
    entity = _stamped(Entity(name="Ada", description="mathematician"))
    properties, row, rebuilt = _stored_and_rebuilt(entity)

    assert row.text == "Ada"
    # ``is_a`` and ``relations`` can hold nodes, so they have no class default and are kept.
    assert row.props == {"description": "mathematician", "is_a": None, "relations": []}
    assert row.created_at == entity.created_at and row.updated_at == entity.updated_at
    assert row.stamps == ("cognify_pipeline", "extract_graph", None, entity.source_user, "hash")
    assert rebuilt == properties


def test_a_chunk_keeps_its_text_and_reads_back_whole():
    document = TextDocument(
        name="doc", raw_data_location="x", external_metadata=None, mime_type="t"
    )
    chunk = DocumentChunk(
        text="Ada wrote programs.", chunk_size=3, chunk_index=4, cut_type="x", is_part_of=document
    )
    properties, row, rebuilt = _stored_and_rebuilt(chunk)

    assert row.text == "Ada wrote programs."
    assert "text" not in (row.props or {})
    assert rebuilt == properties


def test_a_field_that_can_hold_an_edge_gets_no_default():
    # ``relations`` holds (Edge, Entity) tuples, which the graph walk turns into edges
    # and leaves out of the node; a read must not add it back as a default.
    assert "relations" not in rebuilt_properties.class_defaults(Entity(name="Ada", description="d"))
    assert "is_a" not in rebuilt_properties.class_defaults(Entity(name="Ada", description="d"))


def test_string_node_set_tags_survive_a_write_and_a_read():
    entity = Entity(name="Ada", description="d", belongs_to_set=["people", "notes"])
    _, row, rebuilt = _stored_and_rebuilt(entity)

    assert row.props["belongs_to_set"] == ["people", "notes"]
    assert rebuilt["belongs_to_set"] == ["people", "notes"]


def test_an_unstamped_node_keeps_no_stamp_row():
    _, row, rebuilt = _stored_and_rebuilt(Entity(name="Ada", description="d"))

    assert row.stamps is None
    assert rebuilt["source_task"] is None  # the class default


def test_a_pair_node_has_no_class_defaults_and_keeps_every_property():
    node_id = str(uuid4())
    properties = rebuilt_properties.node_properties(
        (node_id, {"type": "Custom", "name": "x", "flag": False})
    )
    row = rebuilt_properties.split_node(properties, None, {})

    assert row.props == {"name": "x", "flag": False}
    assert rebuilt_properties.interface_node(
        rebuilt_properties.stored_properties(row.uid, "Custom", None, {}, None, row.props)
    ) == {
        "id": node_id,
        "name": "x",
        "type": "Custom",
        "flag": False,
    }


def test_a_rebuilt_node_or_edge_shares_no_dict_or_list_with_what_it_was_rebuilt_from():
    """Every node of a class is rebuilt from the same defaults: changing one read node
    must not change the defaults, the stored columns or another node."""
    defaults = {"metadata": {"index_fields": ["name"]}, "belongs_to_set": None}
    props = {"description": "d", "relations": [{"note": "x"}]}
    first = rebuilt_properties.stored_properties("1", "Entity", "name", defaults, "Ada", props)
    second = rebuilt_properties.stored_properties("2", "Entity", "name", defaults, "Bob", props)
    first["metadata"]["index_fields"].append("changed")
    first["relations"][0]["note"] = "changed"

    assert defaults == {"metadata": {"index_fields": ["name"]}, "belongs_to_set": None}
    assert props == {"description": "d", "relations": [{"note": "x"}]}
    assert second["metadata"] == {"index_fields": ["name"]}
    assert second["relations"] == [{"note": "x"}]

    edge_props = {"edge_text": "a", "conflict_marks": [{"status": "current"}]}
    edge = rebuilt_properties.build_edge({"id": "1"}, {"id": "2"}, "r", edge_props, None, 0)
    edge["conflict_marks"][0]["status"] = "changed"
    assert edge_props == {"edge_text": "a", "conflict_marks": [{"status": "current"}]}


def test_the_interface_form_always_has_a_name():
    node = rebuilt_properties.interface_node({"id": "1", "type": "Timestamp", "time_at": 5})
    assert node == {"id": "1", "name": "", "type": "Timestamp", "time_at": 5}


def test_any_text_is_a_node_id():
    assert rebuilt_properties.node_key("n1") == "n1"
    assert rebuilt_properties.node_key("a\x00b") == "ab"
    node_id = uuid4()
    assert rebuilt_properties.node_key(node_id) == str(node_id)


def _row(entity):
    properties = rebuilt_properties.node_properties(entity)
    return rebuilt_properties.split_node(
        properties, "name", rebuilt_properties.class_defaults(entity)
    )


def test_an_entity_seen_with_and_without_relations_is_the_same_node():
    entity = Entity(id=Entity.id_for("ada"), name="Ada", description="d", relations=[])
    with_empty = _row(entity)
    properties = rebuilt_properties.node_properties(entity)
    del properties["relations"]
    without_key = rebuilt_properties.split_node(
        properties, "name", rebuilt_properties.class_defaults(entity)
    )

    assert rebuilt_properties.node_content(with_empty) == rebuilt_properties.node_content(
        without_key
    )


def test_an_entity_described_in_other_words_is_the_same_node():
    first = _row(Entity(id=Entity.id_for("ada"), name="Ada", description="first"))
    second = _row(Entity(id=Entity.id_for("ada"), name="Ada", description="second"))
    assert rebuilt_properties.node_content(first) == rebuilt_properties.node_content(second)


def test_another_type_s_description_is_content():
    first = _row(EntityType(id=EntityType.id_for("person"), name="person", description="a"))
    second = _row(EntityType(id=EntityType.id_for("person"), name="person", description="b"))
    assert rebuilt_properties.node_content(first) != rebuilt_properties.node_content(second)


def test_write_times_and_stamps_are_not_content():
    first = _row(Entity(id=Entity.id_for("ada"), name="Ada", description="d"))
    second = _row(_stamped(Entity(id=Entity.id_for("ada"), name="Ada", description="d")))
    assert rebuilt_properties.node_content(first) == rebuilt_properties.node_content(second)


async def _cognify_like_graph():
    document = TextDocument(
        name="doc.txt", raw_data_location="x", external_metadata=None, mime_type="t"
    )
    person = EntityType(name="person", description="a person")
    ada = Entity(name="Ada", description="mathematician", is_a=person)
    chunk = DocumentChunk(
        text="Ada wrote programs.",
        chunk_size=3,
        chunk_index=0,
        cut_type="x",
        is_part_of=document,
        contains=[ada],
    )
    nodes, edges = await get_graph_from_model(
        chunk, added_nodes={}, added_edges={}, visited_properties={}
    )
    return nodes, ensure_default_edge_properties(edges, nodes=nodes)


def _interface_nodes(nodes):
    found = {}
    for node in nodes:
        properties = rebuilt_properties.node_properties(node)
        found[properties["id"]] = rebuilt_properties.interface_node(properties)
    return found


@pytest.mark.asyncio
async def test_an_edge_of_a_cognify_write_keeps_nothing_it_can_rebuild():
    nodes, edges = await _cognify_like_graph()
    ends = _interface_nodes(nodes)

    for source_id, target_id, relationship_name, properties in edges:
        source, target = ends[str(source_id)], ends[str(target_id)]
        stored = rebuilt_properties.split_edge(source, target, relationship_name, properties)

        assert stored.props in (None, {"relationship_type": relationship_name})
        rebuilt = rebuilt_properties.build_edge(
            source, target, relationship_name, stored.props, stored.updated_at, stored.rebuilt
        )
        assert rebuilt == rebuilt_properties.to_json(properties)


@pytest.mark.asyncio
async def test_a_chunk_s_contains_text_keeps_only_what_follows_its_prefix():
    nodes, _ = await _cognify_like_graph()
    ends = _interface_nodes(nodes)
    chunk = next(node for node in ends.values() if node["type"] == "DocumentChunk")
    ada = next(node for node in ends.values() if node["type"] == "Entity")
    written = {"edge_text": "Document chunk mentions Ada: mathematician"}

    stored = rebuilt_properties.split_edge(chunk, ada, "contains", written)
    assert stored.props == {"edge_text": "mathematician"}
    assert (
        rebuilt_properties.build_edge(chunk, ada, "contains", stored.props, None, stored.rebuilt)
        == written
    )

    unprefixed = {"edge_text": "a text of its own"}
    stored = rebuilt_properties.split_edge(chunk, ada, "contains", unprefixed)
    assert stored.props == unprefixed
    assert (
        rebuilt_properties.build_edge(chunk, ada, "contains", stored.props, None, stored.rebuilt)
        == unprefixed
    )


@pytest.mark.asyncio
async def test_an_edge_written_without_the_derived_keys_is_read_back_without_them():
    nodes, _ = await _cognify_like_graph()
    ada, person = (
        node
        for node in _interface_nodes(nodes).values()
        if node["type"] in ("Entity", "EntityType")
    )
    for written in ({}, {"weight": 0.9}, {"edge_text": "   "}, {"updated_at": "not a time"}):
        stored = rebuilt_properties.split_edge(ada, person, "is_a", written)
        assert (
            rebuilt_properties.build_edge(ada, person, "is_a", stored.props, None, stored.rebuilt)
            == written
        )


def test_copies_that_differ_from_the_columns_are_kept():
    source = {"id": str(uuid4()), "name": "a", "type": "T"}
    target = {"id": str(uuid4()), "name": "b", "type": "T"}
    written = {"source_node_id": "other", "relationship_name": "renamed", "feedback_weight": 0.7}

    stored = rebuilt_properties.split_edge(source, target, "rel", written)
    assert stored.props == written and stored.rebuilt == 0
