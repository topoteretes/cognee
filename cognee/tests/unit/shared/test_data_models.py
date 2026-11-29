from pathlib import Path

from cognee.shared.data_models import NODE_STATE_DESCRIPTION, Node
from cognee.shared.data_models import Edge as KGEdge


def test_kg_edge_accepts_missing_description():
    edge = KGEdge(source_node_id="Alice", target_node_id="Acme", relationship_name="works_at")

    assert edge.description is None
    assert "description" in edge.model_dump()


def test_kg_edge_preserves_description():
    edge = KGEdge(
        source_node_id="Alice",
        target_node_id="Acme",
        relationship_name="works_at",
        description="Alice works at Acme.",
    )

    assert edge.description == "Alice works at Acme."
    assert edge.model_dump()["description"] == "Alice works at Acme."


def test_generate_graph_prompt_requests_concrete_edge_descriptions():
    prompt_path = Path(__file__).parents[3] / "infrastructure/llm/prompts/generate_graph_prompt.txt"
    prompt = prompt_path.read_text()

    assert "Every edge should include a description" in prompt
    assert "stay dry and efficient" in prompt
    assert "Alice works at Acme as a platform engineer on the search team." in prompt
    assert "Do not add outside knowledge." in prompt
    assert "This edge describes an employment relationship." in prompt


def test_generate_graph_prompt_does_not_request_properties():
    """The prompt must not ask for a field the extraction schema cannot carry.

    ``Node`` and ``Edge`` expose id/name/type/description, and the graph expansion reads no
    ``properties`` attribute, so a key-value instruction has nowhere to land.
    """
    prompt_path = Path(__file__).parents[3] / "infrastructure/llm/prompts/generate_graph_prompt.txt"
    prompt = prompt_path.read_text().lower()

    assert "property" not in prompt
    assert "properties" not in prompt


def test_kg_node_state_is_optional_and_described_in_the_schema():
    node = Node(id="cooldown", type="Setting", description="Cooldown for throttling.")
    assert node.state is None

    # The field's description travels with the schema, so a custom prompt gets it too.
    state_schema = Node.model_json_schema()["properties"]["state"]
    assert state_schema["description"] == NODE_STATE_DESCRIPTION
    assert "state" not in Node.model_json_schema()["required"]


def test_generate_graph_prompt_asks_for_the_state_the_schema_carries():
    """The prompt names the ``state`` field, so the extraction schema has to carry it."""
    prompt_path = Path(__file__).parents[3] / "infrastructure/llm/prompts/generate_graph_prompt.txt"

    assert "put it in the node's\n    `state`" in prompt_path.read_text()
    assert "state" in Node.model_fields
