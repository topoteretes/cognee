from collections import Counter
from unittest.mock import patch

import pytest

from cognee.infrastructure.engine import DataPoint, Edge
from cognee.modules.graph.utils.get_graph_from_model import (
    collect_stored_data_points,
    get_graph_from_model,
)


class Named(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"], "identity_fields": ["name"]}


class Company(Named):
    pass


class University(Named):
    pass


class Person(Named):
    role: str
    company: Company | None = None
    school: University | None = None
    peer: "Person | None" = None
    link: Edge | None = None


Person.model_rebuild()


class Group(DataPoint):
    people: list[Person]


@pytest.fixture
def alices():
    employee = Person(name="Alice", role="employee", company=Company(name="Acme"))
    student = Person(name="Alice", role="student", school=University(name="MIT"))
    assert employee.id == student.id
    return employee, student


def _relationships(employee, student):
    return [
        (employee.id, employee.company.id, "company"),
        (student.id, student.school.id, "school"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("school_first", [False, True])
async def test_shared_accumulators_preserve_both_relationships(alices, school_first):
    employee, student = alices
    first, second = (student, employee) if school_first else alices
    added_nodes, added_edges, visited = {}, {}, {}

    nodes, edges = await get_graph_from_model(
        first, added_nodes, added_edges, visited_objects=visited
    )
    more_nodes, more_edges = await get_graph_from_model(
        second, added_nodes, added_edges, visited_objects=visited
    )

    assert nodes[0].role == first.role

    assert Counter(node.id for node in nodes + more_nodes) == Counter(
        [employee.id, employee.company.id, student.school.id]
    )
    assert Counter(edge[:3] for edge in edges + more_edges) == Counter(
        _relationships(employee, student)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transparent", [False, True])
async def test_duplicate_and_repeated_children_are_indexed_once(alices, transparent):
    employee, student = alices
    group = Group(
        people=[employee, employee, student],
        metadata={"index_fields": [], "transparent": transparent},
    )

    nodes, edges = await get_graph_from_model(group)
    stored = await collect_stored_data_points(group)

    expected = [employee, employee.company, student.school]
    relationships = _relationships(employee, student)
    if not transparent:
        expected.append(group)
        relationships.append((group.id, employee.id, "people"))
    assert Counter(node.id for node in nodes) == Counter(node.id for node in expected)
    assert Counter(map(id, stored)) == Counter(map(id, expected))
    assert Counter(edge[:3] for edge in edges) == Counter(relationships)


@pytest.mark.asyncio
async def test_cycle_between_distinct_instances_of_one_node(alices):
    employee, student = alices
    employee.peer = student
    student.peer = employee

    nodes, edges = await get_graph_from_model(employee)

    assert Counter(node.name for node in nodes) == Counter(["Alice", "Acme", "MIT"])
    assert Counter(edge[:3] for edge in edges) == Counter(
        _relationships(employee, student) + [(employee.id, student.id, "peer")]
    )


@pytest.mark.asyncio
async def test_duplicate_explicit_source_is_walked_even_for_an_existing_edge(alices):
    employee, student = alices
    employee.link = Edge(source=student, target=employee.company, relationship_type="company")

    nodes, edges = await get_graph_from_model(employee)

    assert Counter(node.name for node in nodes) == Counter(["Alice", "Acme", "MIT"])
    assert Counter(edge[:3] for edge in edges) == Counter(_relationships(employee, student))


@pytest.mark.asyncio
async def test_shared_walk_skips_already_reached_roots(alices):
    employee, student = alices
    group = Group(people=[employee, student])
    added_nodes, added_edges, visited = {}, {}, {}
    await get_graph_from_model(group, added_nodes, added_edges, visited_objects=visited)

    assert visited[id(employee)] is employee
    assert visited[id(student)] is student
    with patch("cognee.modules.graph.utils.get_graph_from_model.split_field_edges") as split:
        for root in (employee, student, group):
            assert await get_graph_from_model(
                root, added_nodes, added_edges, visited_objects=visited
            ) == ([], [])
        split.assert_not_called()


@pytest.mark.asyncio
async def test_mid_graph_transparent_diamond_with_cycle(alices):
    class Container(DataPoint):
        children: list[DataPoint]
        metadata: dict = {"index_fields": [], "transparent": True}

    class Root(DataPoint):
        members: Container

    employee, student = alices
    shared = Container(children=[employee, student])
    outer = Container(children=[shared, shared])
    shared.children.append(outer)
    root = Root(members=outer)

    nodes, edges = await get_graph_from_model(root)

    assert Counter(node.id for node in nodes) == Counter(
        [root.id, employee.id, employee.company.id, student.school.id]
    )
    assert Counter(edge[:3] for edge in edges) == Counter(
        [(root.id, employee.id, "members")] + _relationships(employee, student)
    )
