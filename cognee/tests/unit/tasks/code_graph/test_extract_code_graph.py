import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

import cognee
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.pipelines.operations.run_tasks_base import run_tasks_base
from cognee.tasks.code_graph.enola import parse_enola_snapshot
from cognee.tasks.code_graph.extract_code_graph import (
    AMBIGUOUS_RELATION_PREFIX,
    _CodeGraphLoad,
    add_code_graph_data_points,
    build_code_graph_edges,
    fact_node_id,
    get_code_graph_tasks,
    map_facts_to_data_points,
    resolve_code_graph_edges,
)
from cognee.tasks.code_graph.models import (
    ApiEndpoint,
    CodeFileReference,
    CodeModule,
    CodeRepository,
    CodeService,
    CodeSymbol,
    CodeTestReference,
    ExternalDependency,
    StorageResource,
)
from cognee.tests.utils.code_graph_load import (
    extracted_points,
    fact_node_id_of,
    load_with_node_writes_mocked,
)
from cognee.tests.utils.graph_lookups import lookups_through_get_graph_data

# importlib.import_module returns the real submodule even though the package
# __init__ re-exports same-named functions that shadow the submodule attribute.
extract_module = importlib.import_module("cognee.tasks.code_graph.extract_code_graph")

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _fixture_facts():
    facts, _receipt = parse_enola_snapshot(FIXTURES_DIR)
    return facts


def test_every_kind_maps_to_the_right_data_point_class():
    data_points = map_facts_to_data_points(_fixture_facts(), repo_path="/tmp/shop")

    by_name = {data_point.name: data_point for data_point in data_points}

    assert isinstance(by_name["acme/shop"], CodeRepository)
    assert isinstance(by_name["app"], CodeModule)
    assert isinstance(by_name["main"], CodeSymbol)
    assert isinstance(by_name["GET /orders"], ApiEndpoint)
    assert isinstance(by_name["orders_table"], StorageResource)
    assert isinstance(by_name["github.com/lib/pq"], ExternalDependency)
    assert isinstance(by_name["shop-api"], CodeService)

    # 16 facts + the CodeRepository node.
    assert len(data_points) == 17


def test_code_graph_tasks_default_to_graph_only_with_vector_opt_in():
    default_tasks = get_code_graph_tasks("/tmp/shop", snapshot_dir=FIXTURES_DIR)
    vector_tasks = get_code_graph_tasks("/tmp/shop", snapshot_dir=FIXTURES_DIR, index_vectors=True)

    assert default_tasks[0].default_params["kwargs"]["graph_only"] is True
    assert vector_tasks[0].default_params["kwargs"]["graph_only"] is False


def test_symbol_kind_and_common_fields_are_mapped():
    data_points = map_facts_to_data_points(_fixture_facts(), repo_path="/tmp/shop")
    by_name = {data_point.name: data_point for data_point in data_points}

    main = by_name["main"]
    assert main.symbol_kind == "function"
    assert main.file_path == "app/main.go"
    assert main.line == 12
    assert main.repo == "acme/shop"
    assert main.kind == "symbol"
    assert main.fact_properties == {"symbol_kind": "function"}
    assert main.part_of is by_name["acme/shop"]

    route = by_name["GET /orders"]
    assert route.kind == "route"
    assert route.fact_properties == {"method": "GET", "path": "/orders"}

    symbol_kinds = {
        data_point.symbol_kind for data_point in data_points if isinstance(data_point, CodeSymbol)
    }
    assert symbol_kinds == {
        "function",
        "method",
        "struct",
        "interface",
        "class",
        "constant",
        "variable",
        "enum",
        "type",
    }


@pytest.mark.asyncio
async def test_extract_code_graph_ids_are_deterministic_across_runs():
    first_run = await extracted_points(snapshot_dir=FIXTURES_DIR, repo_path="/tmp/shop")
    second_run = await extracted_points(snapshot_dir=FIXTURES_DIR, repo_path="/tmp/shop")

    first_ids = sorted(str(data_point.id) for data_point in first_run)
    second_ids = sorted(str(data_point.id) for data_point in second_run)

    assert first_ids == second_ids
    assert len(set(first_ids)) == len(first_run)


def test_build_code_graph_edges_resolves_and_skips():
    edges, skipped = build_code_graph_edges(_fixture_facts())

    # One relation targets nonexistent "ghost_function", one has
    # un-normalizable keys ({"foo": "bar"}).
    assert skipped == 2

    relationship_names = {edge[2] for edge in edges}
    assert relationship_names == {
        "declares",
        "imports",
        "calls",
        "instantiates",
        "has_method",
        "implements",
        "handled_by",
        "depends_on",
        "injects",
    }
    assert len(edges) == 9
    assert not any("ghost_function" in str(edge[1]) for edge in edges)


def test_relations_tied_to_no_fact_are_counted_by_repository_cause_and_kind():
    def symbol(name, file, repo="shop", relations=()):
        return {
            "kind": "symbol",
            "name": name,
            "file": file,
            "repo": repo,
            "relations": [{"kind": kind, "target": target} for kind, target in relations],
        }

    facts = [
        # Two functions of one name in one repository: a call to it is kept for each.
        symbol("web.format", "web/a.ts"),
        symbol("web.format", "web/b.ts"),
        # A bare name that only ends the names of two facts is no reference to either.
        symbol("a.Store", "a.py"),
        symbol("b.Store", "b.py"),
        symbol(
            "app.run",
            "app.py",
            relations=[
                ("calls", "web.format"),
                ("calls", "Store"),
                ("calls", "requests.get"),
                ("imports", "requests"),
                ("imports", "os"),
            ],
        ),
        {
            "kind": "symbol",
            "name": "other.run",
            "file": "o.py",
            "repo": "other",
            "relations": [{"foo": "bar"}, {"kind": "calls", "target": "nowhere"}],
        },
    ]

    edges, skipped, gaps = resolve_code_graph_edges(facts)

    assert gaps == {
        "shop": {
            "unresolved": {"calls": 1, "imports": 2},
            "ambiguous": {"calls": 1},
            "ambiguous_kept": {"calls": 1},
            "malformed": 0,
        },
        "other": {
            "unresolved": {"calls": 1},
            "ambiguous": {},
            "ambiguous_kept": {},
            "malformed": 1,
        },
    }
    # Every skipped relation is counted once; a kept one is no skip.
    assert skipped == 6
    assert sum(1 for edge in edges if edge[2] == "ambiguous_calls") == 2


def test_edge_tuples_have_correct_source_relationship_target():
    facts = _fixture_facts()
    edges, _skipped = build_code_graph_edges(facts)

    expected_source = fact_node_id_of(facts, "acme/shop", "symbol", "main")
    expected_target = fact_node_id_of(facts, "acme/shop", "symbol", "helper")

    calls_edges = [edge for edge in edges if edge[2] == "calls"]
    assert len(calls_edges) == 1

    source_id, target_id, relationship_name, properties = calls_edges[0]
    assert source_id == expected_source
    assert target_id == expected_target
    assert relationship_name == "calls"
    assert properties["source_node_id"] == expected_source
    assert properties["target_node_id"] == expected_target
    assert properties["relationship_name"] == "calls"


def test_symbol_span_and_body_hash_are_kept_when_the_fact_has_them():
    def symbol(name, **extra):
        fact = {"kind": "symbol", "name": name, "repo": "shop", "file": "store.py", "line": 8}
        props = {"symbol_kind": "function", **extra.pop("props", {})}
        return {**fact, **extra, "props": props}

    facts = [
        symbol("store.total", end_line=12, props={"body_hash": "db8386bb", "inner_hash": "aa"}),
        symbol("store.bare"),
        symbol("store.odd", end_line="12", props={"body_hash": 7}),
        {"kind": "module", "name": "store", "repo": "shop", "props": {"body_hash": "ffff"}},
    ]
    by_name = {point.name: point for point in map_facts_to_data_points(facts)}

    total = by_name["store.total"]
    assert (total.line, total.end_line, total.body_hash) == (8, 12, "db8386bb")
    assert total.fact_properties["body_hash"] == "db8386bb"
    for name in ("store.bare", "store.odd"):
        assert by_name[name].end_line is None and by_name[name].body_hash is None
    # Only a symbol with a hash gains the field, so the others hash as before.
    assert "body_hash" not in by_name["store.bare"].model_fields_set
    assert not hasattr(by_name["store"], "body_hash")


def test_unknown_kind_and_missing_name_facts_are_skipped():
    facts = [
        {"kind": "unknown_kind", "name": "x"},
        {"kind": "symbol"},
        {"kind": "symbol", "name": ""},
        {"kind": "module", "name": "app", "repo": "acme/shop"},
    ]

    data_points = map_facts_to_data_points(facts, repo_path="/tmp/shop")

    names = {data_point.name for data_point in data_points}
    # Only the repository node and the valid module survive.
    assert names == {"acme/shop", "app"}


def test_test_and_file_reference_facts_are_preserved_for_impact_analysis():
    facts = [
        {
            "kind": "test_ref",
            "name": "TestCheckout",
            "file": "checkout_test.go",
            "repo": "r",
            "relations": [{"type": "calls", "target": "Checkout"}],
        },
        {
            "kind": "file_ref",
            "name": "cmd/main.go",
            "file": "cmd/main.go",
            "repo": "r",
            "relations": [{"type": "calls", "target": "Checkout"}],
        },
        {
            "kind": "symbol",
            "name": "Checkout",
            "repo": "r",
            "props": {"symbol_kind": "function"},
        },
    ]

    data_points = map_facts_to_data_points(facts)
    by_name = {data_point.name: data_point for data_point in data_points}
    edges, skipped = build_code_graph_edges(facts)

    assert isinstance(by_name["TestCheckout"], CodeTestReference)
    assert isinstance(by_name["cmd/main.go"], CodeFileReference)
    assert skipped == 0
    assert len([edge for edge in edges if edge[2] == "calls"]) == 2


def test_malformed_field_types_are_skipped_not_fatal():
    facts = [
        {"kind": ["module"], "name": "x"},
        {"kind": "module", "name": 42},
        {"kind": "module", "name": "m", "line": "abc", "repo": "acme/shop"},
        {"kind": "module", "name": "app", "file": 7, "props": ["not", "a", "dict"]},
        {"kind": "module", "name": "ok", "line": 3, "repo": "acme/shop"},
    ]

    data_points = map_facts_to_data_points(facts, repo_path="/tmp/shop")
    by_name = {data_point.name: data_point for data_point in data_points}

    assert "ok" in by_name
    assert by_name["ok"].line == 3
    # Wrong-typed line and file are dropped, not fatal.
    assert by_name["m"].line is None
    assert by_name["app"].file_path is None
    assert "x" not in by_name
    assert 42 not in by_name

    # build_code_graph_edges tolerates the same malformed facts.
    edges, _skipped = build_code_graph_edges(facts, repo_path="/tmp/shop")
    assert edges == []


def test_node_and_edge_ids_agree_when_facts_have_no_repo_field():
    facts = [
        {"kind": "symbol", "name": "main", "relations": [{"type": "calls", "target": "helper"}]},
        {"kind": "symbol", "name": "helper"},
    ]

    data_points = map_facts_to_data_points(facts, repo_path="/path/to/myrepo")
    edges, skipped = build_code_graph_edges(facts, repo_path="/path/to/myrepo")

    node_ids = {data_point.id for data_point in data_points}
    assert skipped == 0
    assert len(edges) == 1
    source_id, target_id, _relationship_name, _properties = edges[0]
    assert source_id in node_ids
    assert target_id in node_ids
    assert source_id == fact_node_id_of(facts, "myrepo", "symbol", "main")


def _over(file_path, enola_id, line=1, **props):
    """A ``pkg.over`` function fact, as enola 0.5.4 writes two same-named ones."""
    return {
        "kind": "symbol",
        "name": "pkg.over",
        "file": file_path,
        "line": line,
        "end_line": line + 2,
        "repo": "r",
        "id": enola_id,
        "props": {"symbol_kind": "function", **props},
    }


OVER_A = "796b87a7a86e279b2061cf1e74e8197e"
OVER_B = "ebeb7146c5c5bb0391834d6ae813d673"


def test_same_named_symbols_in_different_files_are_two_nodes():
    facts = [_over("pkg/over.ts", OVER_A), _over("pkg/other.ts", OVER_B)]

    symbols = [point for point in map_facts_to_data_points(facts) if isinstance(point, CodeSymbol)]

    assert [(symbol.file_path, symbol.enola_id) for symbol in symbols] == [
        ("pkg/over.ts", OVER_A),
        ("pkg/other.ts", OVER_B),
    ]
    assert symbols[0].id == fact_node_id("r", "symbol", "pkg.over", "pkg/over.ts")
    assert symbols[1].id == fact_node_id("r", "symbol", "pkg.over", "pkg/other.ts")
    assert symbols[0].id != symbols[1].id


def test_a_relation_to_same_named_symbols_binds_by_target_id_and_is_ambiguous_by_name():
    """enola withholds target_id when a name has two declarations: no edge is guessed.
    The reference is stored for each of them, as an ambiguous one."""
    facts = [
        _over("pkg/over.ts", OVER_A),
        _over("pkg/other.ts", OVER_B),
        {
            "kind": "symbol",
            "name": "pkg.exact",
            "file": "pkg/other.ts",
            "repo": "r",
            "relations": [{"kind": "calls", "target": "pkg.over", "target_id": OVER_B}],
        },
        {
            "kind": "symbol",
            "name": "pkg.uses",
            "file": "pkg/other.ts",
            "repo": "r",
            "relations": [{"kind": "calls", "target": "pkg.over"}],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)

    uses = fact_node_id("r", "symbol", "pkg.uses", "pkg/other.ts")
    assert skipped == 0
    assert sorted((str(edge[0]), str(edge[1]), edge[2]) for edge in edges) == sorted(
        (str(source), str(target), relation)
        for source, target, relation in [
            (
                fact_node_id("r", "symbol", "pkg.exact", "pkg/other.ts"),
                fact_node_id("r", "symbol", "pkg.over", "pkg/other.ts"),
                "calls",
            ),
            (uses, fact_node_id("r", "symbol", "pkg.over", "pkg/over.ts"), "ambiguous_calls"),
            (uses, fact_node_id("r", "symbol", "pkg.over", "pkg/other.ts"), "ambiguous_calls"),
        ]
    )
    assert AMBIGUOUS_RELATION_PREFIX == "ambiguous_"


def test_a_name_only_other_repositories_or_longer_names_carry_is_skipped_not_ambiguous():
    """An ambiguous reference means one of the same-named facts of its own repository.
    The same name in two other repositories, or at the end of several names, is a
    coincidence of names: no edge, counted as skipped."""
    facts = [
        {"kind": "symbol", "name": "pkg.over", "file": "a.ts", "repo": "one"},
        {"kind": "symbol", "name": "pkg.over", "file": "a.ts", "repo": "two"},
        {"kind": "symbol", "name": "x.Database", "file": "x.py", "repo": "three"},
        {"kind": "symbol", "name": "y.Database", "file": "y.py", "repo": "three"},
        {
            "kind": "symbol",
            "name": "app.main",
            "file": "main.py",
            "repo": "three",
            "relations": [
                {"kind": "calls", "target": "pkg.over"},
                {"kind": "instantiates", "target": "Database"},
            ],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)

    assert (edges, skipped) == ([], 2)


def test_a_cluster_snapshots_repo_prefix_is_not_part_of_the_node_id():
    alone = _over("pkg/over.ts", OVER_A)
    in_cluster = {**alone, "file": "r/pkg/over.ts", "repo_prefixed": True}

    (alone_point,) = map_facts_to_data_points([alone])[1:]
    (cluster_point,) = map_facts_to_data_points([in_cluster])[1:]

    assert alone_point.id == cluster_point.id
    # The stored path stays the one the snapshot names.
    assert cluster_point.file_path == "r/pkg/over.ts"
    # A directory of the repository's own name is not a prefix unless enola says so.
    (unprefixed,) = map_facts_to_data_points([{**alone, "file": "r/pkg/over.ts"}])[1:]
    assert unprefixed.id == fact_node_id("r", "symbol", "pkg.over", "r/pkg/over.ts")


def test_declarations_sharing_an_id_are_one_node_that_lists_each():
    """Overloads in one file share enola's id (0.5.4: both carry a decl_hash)."""
    shared = "44e844db0000000000000000000000aa"
    first = _over("pkg/Over.java", shared, 4, body_hash="b1", inner_hash="i1", decl_hash="d1")
    second = _over("pkg/Over.java", shared, 8, body_hash="b2", inner_hash="i2", decl_hash="d2")
    second["props"]["symbol_kind"] = "method"
    alone = _over("pkg/alone.ts", OVER_A, body_hash="b3", inner_hash="i3")

    overloaded, single = map_facts_to_data_points([first, second, alone])[1:]

    assert (overloaded.line, overloaded.body_hash, overloaded.inner_hash, overloaded.decl_hash) == (
        4,
        "b1",
        "i1",
        "d1",
    )
    assert overloaded.declarations == {
        "4": {
            "line": 4,
            "end_line": 6,
            "symbol_kind": "function",
            "body_hash": "b1",
            "inner_hash": "i1",
            "decl_hash": "d1",
        },
        "8": {
            "line": 8,
            "end_line": 10,
            "symbol_kind": "method",
            "body_hash": "b2",
            "inner_hash": "i2",
            "decl_hash": "d2",
        },
    }
    assert (single.body_hash, single.inner_hash, single.decl_hash) == ("b3", "i3", None)
    assert single.declarations is None
    # A second declaration changes the node's content hash, so a delta write stores it.
    assert overloaded.fact_hash != map_facts_to_data_points([first])[1].fact_hash


def test_has_method_finds_the_owner_in_another_file_unless_several_declare_it():
    def symbol(name, file_path, symbol_kind):
        return {
            "kind": "symbol",
            "name": name,
            "file": file_path,
            "repo": "r",
            "props": {"symbol_kind": symbol_kind},
        }

    method = symbol("pkg.T.Do", "pkg/do.go", "method")
    owner = symbol("pkg.T", "pkg/t.go", "struct")

    edges, _skipped = build_code_graph_edges([owner, method])
    assert [(edge[0], edge[1], edge[2]) for edge in edges] == [
        (
            fact_node_id("r", "symbol", "pkg.T", "pkg/t.go"),
            fact_node_id("r", "symbol", "pkg.T.Do", "pkg/do.go"),
            "has_method",
        )
    ]

    # Two types of that name, neither in the method's file: none is picked.
    edges, _skipped = build_code_graph_edges([owner, symbol("pkg.T", "pkg/u.go", "struct"), method])
    assert edges == []

    # The one in the method's own file is its owner.
    edges, _skipped = build_code_graph_edges(
        [owner, symbol("pkg.T", "pkg/do.go", "struct"), method]
    )
    assert [edge[0] for edge in edges] == [fact_node_id("r", "symbol", "pkg.T", "pkg/do.go")]


def test_ambiguous_target_prefers_same_repo_else_skips():
    facts = [
        {"kind": "symbol", "name": "helper", "repo": "a"},
        {"kind": "symbol", "name": "helper", "repo": "b"},
        {
            "kind": "symbol",
            "name": "main",
            "repo": "a",
            "relations": [{"type": "calls", "target": "helper"}],
        },
        {
            "kind": "symbol",
            "name": "other",
            "repo": "c",
            "relations": [{"type": "calls", "target": "helper"}],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)

    # The repo-a relation resolves to repo-a's helper; the repo-c one stays ambiguous.
    assert skipped == 1
    assert len(edges) == 1
    assert edges[0][0] == fact_node_id_of(facts, "a", "symbol", "main")
    assert edges[0][1] == fact_node_id_of(facts, "a", "symbol", "helper")


def test_duplicated_relation_emits_a_single_edge():
    facts = [
        {
            "kind": "symbol",
            "name": "main",
            "repo": "r",
            "relations": [
                {"type": "calls", "target": "helper"},
                {"type": "calls", "target": "helper"},
            ],
        },
        {"kind": "symbol", "name": "helper", "repo": "r"},
    ]

    edges, skipped = build_code_graph_edges(facts)

    assert skipped == 0
    assert len(edges) == 1


def test_build_code_graph_edges_synthesizes_type_membership_without_duplicates():
    facts = [
        {
            "kind": "symbol",
            "name": "auth.AuthHandler",
            "repo": "r",
            "props": {"symbol_kind": "struct"},
            "relations": [{"type": "has_method", "target": "auth.AuthHandler.Login"}],
        },
        {
            "kind": "symbol",
            "name": "auth.AuthHandler.Login",
            "repo": "r",
            "props": {"symbol_kind": "method"},
        },
        {
            "kind": "symbol",
            "name": "auth.AuthHandler.helper",
            "repo": "r",
            "props": {"symbol_kind": "function"},
        },
        {
            "kind": "symbol",
            "name": "auth.Sign",
            "repo": "r",
            "props": {"symbol_kind": "function"},
        },
    ]

    edges, skipped = build_code_graph_edges(facts)
    owner_id = fact_node_id_of(facts, "r", "symbol", "auth.AuthHandler")
    membership = [edge for edge in edges if edge[2] == "has_method"]

    assert skipped == 0
    assert {(edge[0], edge[1]) for edge in membership} == {
        (owner_id, fact_node_id_of(facts, "r", "symbol", "auth.AuthHandler.Login")),
        (owner_id, fact_node_id_of(facts, "r", "symbol", "auth.AuthHandler.helper")),
    }


def test_build_code_graph_edges_synthesizes_module_import_bridge():
    facts = [
        {"kind": "module", "name": "internal/server", "repo": "r"},
        {"kind": "module", "name": "internal/config", "repo": "r"},
        {
            "kind": "dependency",
            "name": "config-import",
            "file": "r/internal/server/server.go",
            "repo": "r",
            "relations": [{"type": "imports", "target": "internal/config/value"}],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)
    imports = {(edge[0], edge[1]) for edge in edges if edge[2] == "imports"}

    # The literal target is unresolved, but the nearest module ancestor still
    # produces the architectural module-to-module import edge.
    assert skipped == 1
    assert imports == {
        (
            fact_node_id_of(facts, "r", "module", "internal/server"),
            fact_node_id_of(facts, "r", "module", "internal/config"),
        )
    }


def test_build_code_graph_edges_normalizes_cross_repo_go_call_targets():
    facts = [
        {
            "kind": "module",
            "name": ".",
            "repo": "go-auth",
            "props": {"modulePath": "github.com/dejo1307/go-auth"},
        },
        {
            "kind": "symbol",
            "name": "adapters.AuthHandler.Login",
            "repo": "go-auth",
            "props": {"symbol_kind": "method"},
        },
        {
            "kind": "symbol",
            "name": "handlers.Login",
            "repo": "golf",
            "props": {"symbol_kind": "function"},
            "relations": [
                {
                    "type": "calls",
                    "target": "github.com/dejo1307/go-auth/adapters.AuthHandler.Login",
                }
            ],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)
    calls = [edge for edge in edges if edge[2] == "calls"]

    assert skipped == 0
    assert len(calls) == 1
    assert calls[0][0] == fact_node_id_of(facts, "golf", "symbol", "handlers.Login")
    assert calls[0][1] == fact_node_id_of(facts, "go-auth", "symbol", "adapters.AuthHandler.Login")


def _client_route(repo, name, **props):
    return {"kind": "route", "name": name, "repo": repo, "props": {"role": "client", **props}}


def test_build_code_graph_edges_links_a_call_to_its_caller_and_the_route_it_reaches():
    caller_id = "a" * 32
    server_id = "b" * 32
    facts = [
        {"kind": "symbol", "name": "api.fetchRounds", "repo": "ui", "id": caller_id},
        {"kind": "route", "name": "/api/rounds", "repo": "golf", "id": server_id},
        _client_route(
            "ui",
            "/api/rounds",
            caller="api.fetchRounds",
            caller_id=caller_id,
            matched_routes=[
                {
                    "repo": "golf",
                    "name": "/api/rounds",
                    "file": "golf/handlers/rounds.go",
                    "method": "GET",
                    "confidence": "verified",
                    "id": server_id,
                }
            ],
        ),
    ]

    edges, skipped = build_code_graph_edges(facts)
    by_type = {edge[2]: edge for edge in edges}
    client = fact_node_id_of(facts, "ui", "route", "/api/rounds")

    assert skipped == 0
    assert (by_type["makes_request"][0], by_type["makes_request"][1]) == (
        fact_node_id_of(facts, "ui", "symbol", "api.fetchRounds"),
        client,
    )
    reaches = by_type["reaches_route"]
    assert (reaches[0], reaches[1]) == (
        client,
        fact_node_id_of(facts, "golf", "route", "/api/rounds"),
    )
    assert reaches[3]["confidence"] == "verified"


def test_build_code_graph_edges_resolves_caller_and_match_by_name_without_ids():
    facts = [
        {"kind": "symbol", "name": "fetchRounds", "repo": "ui"},
        {"kind": "symbol", "name": "fetchRounds", "repo": "other"},
        {"kind": "route", "name": "/api/rounds/:id", "repo": "golf"},
        _client_route(
            "ui",
            "/api/rounds/7",
            caller="fetchRounds",
            matched_routes=[{"repo": "golf", "name": "/api/rounds/:id", "confidence": "probable"}],
        ),
    ]

    edges, skipped = build_code_graph_edges(facts)
    pairs = {(edge[0], edge[1], edge[2]) for edge in edges}
    client = fact_node_id_of(facts, "ui", "route", "/api/rounds/7")

    assert skipped == 0
    assert (fact_node_id_of(facts, "ui", "symbol", "fetchRounds"), client, "makes_request") in pairs
    assert (
        client,
        fact_node_id_of(facts, "golf", "route", "/api/rounds/:id"),
        "reaches_route",
    ) in pairs


def test_build_code_graph_edges_skips_self_served_match_and_counts_unresolved_refs():
    facts = [
        # A call its own repo serves: client and server route share one node.
        {"kind": "route", "name": "/health", "repo": "golf"},
        _client_route(
            "golf",
            "/health",
            matched_routes=[{"repo": "golf", "name": "/health", "confidence": "verified"}],
        ),
        # Neither the caller nor the matched route is in the snapshot.
        _client_route(
            "ui",
            "/api/gone",
            caller="missing",
            matched_routes=[{"repo": "golf", "name": "/api/gone"}, "not-a-match"],
        ),
    ]

    edges, skipped, gaps = resolve_code_graph_edges(facts)

    assert edges == []
    assert skipped == 3
    assert gaps == {
        "ui": {
            "unresolved": {"makes_request": 1, "reaches_route": 1},
            "ambiguous": {},
            "ambiguous_kept": {},
            "malformed": 1,
        }
    }


def test_build_code_graph_edges_keeps_handled_by_from_route_to_handler():
    handler_id = "c" * 32
    facts = [
        {"kind": "symbol", "name": "handlers.ListRounds", "repo": "golf", "id": handler_id},
        {
            "kind": "route",
            "name": "/api/rounds",
            "repo": "golf",
            "relations": [
                {"kind": "handled_by", "target": "handlers.ListRounds", "target_id": handler_id}
            ],
        },
    ]

    edges, skipped = build_code_graph_edges(facts)

    assert skipped == 0
    assert [(edge[0], edge[1], edge[2]) for edge in edges] == [
        (
            fact_node_id_of(facts, "golf", "route", "/api/rounds"),
            fact_node_id_of(facts, "golf", "symbol", "handlers.ListRounds"),
            "handled_by",
        )
    ]


def test_multi_repo_snapshot_creates_one_repository_per_repo():
    facts = [
        {"kind": "module", "name": "checkout", "repo": "acme/shop"},
        {"kind": "module", "name": "invoices", "repo": "acme/billing"},
    ]

    data_points = map_facts_to_data_points(facts, repo_path="/tmp/shop")
    by_name = {data_point.name: data_point for data_point in data_points}

    assert isinstance(by_name["acme/shop"], CodeRepository)
    assert isinstance(by_name["acme/billing"], CodeRepository)
    assert by_name["checkout"].part_of is by_name["acme/shop"]
    assert by_name["invoices"].part_of is by_name["acme/billing"]
    assert by_name["acme/billing"].id == fact_node_id_of(
        facts, "acme/billing", "repository", "acme/billing"
    )


@pytest.mark.asyncio
async def test_extract_code_graph_accepts_repo_path_as_positional_payload(monkeypatch):
    received = {}

    async def fake_run_enola_generate(repo_path, timeout=600.0):
        received["repo_path"] = repo_path
        return FIXTURES_DIR

    monkeypatch.setattr(extract_module, "run_enola_generate", fake_run_enola_generate)

    data_points = await extracted_points("/tmp/shop")

    assert received["repo_path"] == "/tmp/shop"
    assert len(data_points) == 17


@pytest.mark.asyncio
async def test_extract_code_graph_without_repo_path_or_snapshot_dir_raises():
    with pytest.raises(ValueError):
        await extracted_points()


@pytest.mark.asyncio
async def test_add_code_graph_data_points_invalidates_cached_indexes(monkeypatch):
    add_data_points_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    code_retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")
    add_data_points_mock = AsyncMock(return_value=["stored"])
    invalidate_mock = MagicMock()
    monkeypatch.setattr(add_data_points_module, "add_data_points", add_data_points_mock)
    monkeypatch.setattr(
        code_retriever_module, "invalidate_code_graph_snapshot_cache", invalidate_mock
    )
    graph_engine_module = importlib.import_module(
        "cognee.infrastructure.databases.graph.get_graph_engine"
    )
    engine = AsyncMock()
    engine.get_nodes.return_value = []
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))
    load = _CodeGraphLoad()

    result = await add_code_graph_data_points(["node"], load)

    # The batch is stored; its delta adds up on the load for the edge step.
    assert result is None
    assert load.nodes_added == 1
    add_data_points_mock.assert_awaited_once_with(["node"], ctx=None, graph_only=True)
    invalidate_mock.assert_called_once_with()


@pytest.mark.asyncio
async def test_add_code_graph_edges_writes_edges_and_passes_data_points_through(monkeypatch):
    graph_engine_module = importlib.import_module(
        "cognee.infrastructure.databases.graph.get_graph_engine"
    )
    code_retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")

    graph_engine = AsyncMock()
    graph_engine.get_graph_data.return_value = ([], [])
    lookups_through_get_graph_data(graph_engine)
    invalidate_mock = MagicMock()
    monkeypatch.setattr(
        graph_engine_module, "get_graph_engine", AsyncMock(return_value=graph_engine)
    )
    monkeypatch.setattr(
        code_retriever_module, "invalidate_code_graph_snapshot_cache", invalidate_mock
    )

    await load_with_node_writes_mocked(monkeypatch, snapshot_dir=FIXTURES_DIR)

    graph_engine.add_edges.assert_awaited_once()
    (edges,) = graph_engine.add_edges.await_args.args
    expected_edges, _skipped = build_code_graph_edges(_fixture_facts())
    assert len(edges) == 9
    assert [edge[:3] for edge in edges] == [edge[:3] for edge in expected_edges]
    # Once after the node batch, once after the edge step.
    assert invalidate_mock.call_count == 2


@pytest.mark.asyncio
async def test_add_code_graph_edges_registers_edges_in_rollback_ledger(monkeypatch):
    graph_engine_module = importlib.import_module(
        "cognee.infrastructure.databases.graph.get_graph_engine"
    )
    graph_methods_module = importlib.import_module("cognee.modules.graph.methods")

    graph_engine = AsyncMock()
    graph_engine.get_graph_data.return_value = ([], [])
    lookups_through_get_graph_data(graph_engine)
    monkeypatch.setattr(
        graph_engine_module, "get_graph_engine", AsyncMock(return_value=graph_engine)
    )
    upsert_edges_mock = AsyncMock()
    monkeypatch.setattr(graph_methods_module, "upsert_edges", upsert_edges_mock)

    ctx = SimpleNamespace(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        dataset=SimpleNamespace(id=uuid4()),
        data_item=SimpleNamespace(id=uuid4()),
        pipeline_run_id=uuid4(),
    )

    await load_with_node_writes_mocked(monkeypatch, snapshot_dir=FIXTURES_DIR, ctx=ctx)

    upsert_edges_mock.assert_awaited_once()
    call = upsert_edges_mock.await_args
    assert len(call.args[0]) == 9
    assert all(isinstance(edge[0], UUID) for edge in call.args[0])
    assert all(isinstance(edge[1], UUID) for edge in call.args[0])
    assert call.kwargs["tenant_id"] == ctx.user.tenant_id
    assert call.kwargs["user_id"] == ctx.user.id
    assert call.kwargs["dataset_id"] == ctx.dataset.id
    assert call.kwargs["data_id"] == ctx.data_item.id
    assert call.kwargs["pipeline_run_id"] == ctx.pipeline_run_id


@pytest.mark.asyncio
async def test_public_code_graph_pipeline_accepts_repo_path_payload_with_access_control(
    monkeypatch,
):
    custom_pipeline_module = importlib.import_module(
        "cognee.modules.run_custom_pipeline.run_custom_pipeline"
    )
    add_data_points_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    graph_engine_module = importlib.import_module(
        "cognee.infrastructure.databases.graph.get_graph_engine"
    )
    graph_methods_module = importlib.import_module("cognee.modules.graph.methods")

    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "true")

    graph_engine = AsyncMock()
    graph_engine.get_graph_data.return_value = ([], [])
    lookups_through_get_graph_data(graph_engine)
    vector_engine = MagicMock()
    unified_engine = SimpleNamespace(
        graph=graph_engine,
        vector=vector_engine,
        has_capability=MagicMock(return_value=False),
    )

    async def fake_get_graph_from_model(data_point, **_kwargs):
        return [data_point], []

    monkeypatch.setattr(
        add_data_points_module,
        "get_graph_from_model",
        AsyncMock(side_effect=fake_get_graph_from_model),
    )
    monkeypatch.setattr(
        add_data_points_module,
        "deduplicate_nodes_and_edges",
        lambda nodes, edges: (nodes, edges),
    )
    monkeypatch.setattr(
        add_data_points_module,
        "get_unified_engine",
        AsyncMock(return_value=unified_engine),
    )
    monkeypatch.setattr(add_data_points_module, "index_data_points", AsyncMock())
    monkeypatch.setattr(add_data_points_module, "index_graph_edges", AsyncMock())

    storage_upsert_nodes = AsyncMock()
    storage_upsert_edges = AsyncMock()
    monkeypatch.setattr(add_data_points_module, "upsert_nodes", storage_upsert_nodes)
    monkeypatch.setattr(add_data_points_module, "upsert_edges", storage_upsert_edges)
    monkeypatch.setattr(
        graph_engine_module, "get_graph_engine", AsyncMock(return_value=graph_engine)
    )
    code_graph_upsert_edges = AsyncMock()
    monkeypatch.setattr(graph_methods_module, "upsert_edges", code_graph_upsert_edges)

    async def execute_in_process(**kwargs):
        user = SimpleNamespace(id=uuid4(), tenant_id=uuid4(), email="test@example.com")
        ctx = PipelineContext(
            user=user,
            dataset=SimpleNamespace(id=uuid4(), name=kwargs["datasets"]),
            data_item=kwargs["data"],
            pipeline_run_id=uuid4(),
            pipeline_name=kwargs["pipeline_name"],
        )
        results = []
        async for result in run_tasks_base(kwargs["tasks"], [kwargs["data"]], user, ctx):
            results.append(result)
        return results

    monkeypatch.setattr(
        custom_pipeline_module,
        "get_pipeline_executor",
        lambda run_in_background: execute_in_process,
    )

    repo_path = "/tmp/shop"
    result = await cognee.run_custom_pipeline(
        tasks=get_code_graph_tasks(repo_path, snapshot_dir=FIXTURES_DIR),
        data=repo_path,
        dataset="code_graph_demo",
        pipeline_name="code_graph_pipeline",
    )

    # One task, load_code_graph, which passes the pipeline payload through.
    assert result == [[repo_path]]
    # One bulk node load, the baseline revision record, then the incremental-skip
    # stamp on the repository node.
    assert graph_engine.add_nodes.await_count == 3
    stamped = graph_engine.add_nodes.await_args_list[-1].args[0]
    assert [type(node).__name__ for node in stamped] == ["CodeRepository"]
    assert stamped[0].last_snapshot_id is not None
    # The bulk edge load and the revision record's edge to its repository: the
    # stamp pass has no edges and empty edge batches are no longer written.
    assert graph_engine.add_edges.await_count == 2
    add_data_points_module.get_unified_engine.assert_not_awaited()
    add_data_points_module.index_data_points.assert_not_awaited()
    add_data_points_module.index_graph_edges.assert_not_awaited()
    storage_upsert_nodes.assert_not_awaited()
    storage_upsert_edges.assert_not_awaited()
    code_graph_upsert_edges.assert_not_awaited()
