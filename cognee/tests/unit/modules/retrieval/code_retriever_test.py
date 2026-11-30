import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest

from cognee.context_global_variables import current_dataset_id
from cognee.modules.retrieval.code_retriever import (
    CODE_NODE_TYPES,
    CodeGraphUnavailableError,
    CodeRetriever,
    CodeSearchValidationError,
    _code_graph_snapshot_cache_key,
    _CodeGraphSnapshot,
    _CodeGraphSnapshotCache,
    invalidate_code_graph_snapshot_cache,
)

WIDGET_ID = UUID("00000000-0000-0000-0000-000000000001")


@pytest.fixture(autouse=True)
def clear_code_graph_snapshot_cache():
    invalidate_code_graph_snapshot_cache(all_entries=True)
    yield
    invalidate_code_graph_snapshot_cache(all_entries=True)


def _code_graph():
    nodes = [
        (
            "repo-a",
            {"name": "repo-a", "type": "CodeRepository", "path": "/src/repo-a"},
        ),
        (
            WIDGET_ID,
            {
                "name": "pkg.Widget",
                "type": "CodeSymbol",
                "properties": json.dumps(
                    {
                        "file_path": "pkg/widget.py",
                        "line": 10,
                        "repo": "repo-a",
                        "symbol_kind": "class",
                        "fact_properties": {"exported": True, "language": "python"},
                    }
                ),
            },
        ),
        (
            "method",
            {
                "name": "pkg.Widget.run",
                "type": "CodeSymbol",
                "file_path": "pkg/widget.py",
                "line": 20,
                "repo": "repo-a",
                "symbol_kind": "method",
                "fact_properties": {"exported": False},
            },
        ),
        (
            "constructor",
            {
                "name": "pkg.NewWidget",
                "type": "CodeSymbol",
                "file_path": "pkg/widget.py",
                "line": 5,
                "repo": "repo-a",
                "symbol_kind": "function",
            },
        ),
        (
            "entry",
            {
                "name": "pkg.entry",
                "type": "CodeSymbol",
                "file_path": "pkg/main.py",
                "line": 7,
                "repo": "repo-a",
                "symbol_kind": "function",
            },
        ),
        (
            "handler",
            {
                "name": "api.handler",
                "type": "CodeSymbol",
                "file_path": "api/handler.py",
                "line": 9,
                "repo": "repo-b",
                "symbol_kind": "function",
            },
        ),
        (
            "route",
            {
                "name": "GET /widgets",
                "type": "ApiEndpoint",
                "file_path": "api/routes.py",
                "line": 3,
                "repo": "repo-b",
                "fact_properties": {"method": "GET"},
            },
        ),
        (
            "database",
            {
                "name": "widget_db",
                "type": "StorageResource",
                "file_path": "pkg/storage.py",
                "repo": "repo-a",
            },
        ),
        (
            "helper-a",
            {
                "name": "shared.Helper",
                "type": "CodeSymbol",
                "file_path": "a/helper.py",
                "repo": "repo-a",
                "symbol_kind": "class",
            },
        ),
        (
            "helper-b",
            {
                "name": "shared.Helper",
                "type": "CodeSymbol",
                "file_path": "b/helper.py",
                "repo": "repo-b",
                "symbol_kind": "class",
            },
        ),
        (
            "noise",
            {"name": "ordinary text", "type": "DocumentChunk", "text": "not code"},
        ),
    ]
    edges = [
        (WIDGET_ID, "method", "has_method", {}),
        ("entry", "method", "calls", {"weight": 1}),
        ("handler", "entry", "calls", {}),
        ("route", "handler", "handled_by", {}),
        ("method", "database", "depends_on", {}),
        ("noise", "entry", "mentions", {}),
    ]
    return nodes, edges


def _graph_patch(*, reverse=False):
    nodes, edges = _code_graph()
    if reverse:
        nodes = list(reversed(nodes))
        edges = list(reversed(edges))
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    return engine, patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    )


@pytest.mark.asyncio
async def test_query_facts_uses_exact_graph_filters_and_raw_fact_properties():
    engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "query_facts",
            "kind": "symbol",
            "file_prefix": "pkg/",
            "relation": "has_method",
            "prop": "exported",
            "prop_value": "true",
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert result["total"] == 1
    assert result["facts"] == [
        {
            "id": str(WIDGET_ID),
            "kind": "symbol",
            "type": "CodeSymbol",
            "name": "pkg.Widget",
            "file": "pkg/widget.py",
            "line": 10,
            "repo": "repo-a",
            "symbol_kind": "class",
            "properties": {"exported": True, "language": "python"},
            "relations": [
                {"type": "has_method", "target_id": "method", "target": "pkg.Widget.run"}
            ],
        }
    ]
    engine.get_filtered_graph_data.assert_awaited_once_with(
        [
            {
                "type": [
                    *CODE_NODE_TYPES,
                    "CodeRepository",
                    "CodeReview",
                    "CodeRuleProposals",
                    "CodeRulePlan",
                ]
            }
        ]
    )
    # Repository nodes are fetched for the delta operation, review nodes for the
    # review operation, but both stay out of the fact indexes and every
    # fact-facing operation.
    assert "CodeRepository" not in CODE_NODE_TYPES
    assert "CodeReview" not in CODE_NODE_TYPES


def test_query_facts_builds_an_exact_property_index():
    nodes, edges = _code_graph()
    graph = _CodeGraphSnapshot(nodes, edges)

    assert graph.by_property["exported"]["true"] == {str(WIDGET_ID)}
    assert graph.by_property["language"]["python"] == {str(WIDGET_ID)}


@pytest.mark.asyncio
async def test_query_facts_is_stably_sorted_and_paginated():
    _engine, graph_patch = _graph_patch(reverse=True)
    retriever = CodeRetriever(
        config={"operation": "query_facts", "kind": "symbol", "offset": 1, "limit": 2}
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert result["total"] == 7
    assert result["has_more"] is True
    assert [fact["name"] for fact in result["facts"]] == ["pkg.NewWidget", "pkg.Widget"]


@pytest.mark.asyncio
async def test_query_facts_structured_filters_ignore_generic_nonempty_query_text():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(config={"operation": "query_facts", "kind": "symbol"})

    with graph_patch:
        result = await retriever.get_retrieved_objects("What is in the document?")

    assert result["total"] == 7

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        page = await CodeRetriever(
            config={"operation": "query_facts", "limit": 2}
        ).get_retrieved_objects("What is in the document?")

    assert page["total"] == 9
    assert len(page["facts"]) == 2


@pytest.mark.asyncio
async def test_explore_rejects_ambiguous_name_and_repo_disambiguates():
    _engine, graph_patch = _graph_patch()
    with graph_patch, pytest.raises(CodeSearchValidationError, match="ambiguous") as error:
        await CodeRetriever(config={"operation": "explore"}).get_retrieved_objects("shared.Helper")
    assert error.value.status_code == 422

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        result = await CodeRetriever(
            config={"operation": "explore", "repo": "repo-b"}
        ).get_retrieved_objects("shared.Helper")

    assert result["focus"]["id"] == "helper-b"


@pytest.mark.asyncio
async def test_explore_is_bidirectional_and_clamps_depth_to_two():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={"operation": "explore", "name": "pkg.Widget.run", "max_depth": 99}
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("ignored")

    depths = {node["name"]: node["depth"] for node in result["nodes"]}
    assert depths["pkg.Widget"] == 1
    assert depths["pkg.entry"] == 1
    assert depths["widget_db"] == 1
    assert depths["api.handler"] == 2
    assert result["stats"]["max_depth_reached"] == 2


@pytest.mark.asyncio
async def test_traverse_supports_reverse_bfs_and_relation_filter():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "traverse",
            "direction": "reverse",
            "relation_kinds": ["calls"],
            "max_depth": 2,
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("pkg.Widget.run")

    assert [(node["name"], node["depth"]) for node in result["nodes"]] == [
        ("pkg.Widget.run", 0),
        ("pkg.entry", 1),
        ("api.handler", 2),
    ]
    assert all("relations" not in node for node in result["nodes"])
    assert [edge["type"] for edge in result["edges"]] == ["calls", "calls"]


@pytest.mark.asyncio
async def test_reverse_traverse_rolls_up_type_members_and_constructor():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "traverse",
            "direction": "reverse",
            "relation_types": ["calls"],
            "max_depth": 2,
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("pkg.Widget")

    depths = {node["name"]: node["depth"] for node in result["nodes"]}
    assert depths["pkg.Widget"] == 0
    assert depths["pkg.Widget.run"] == 0
    assert depths["pkg.NewWidget"] == 0
    assert depths["pkg.entry"] == 1
    assert depths["api.handler"] == 2


@pytest.mark.asyncio
async def test_find_path_returns_stable_shortest_forward_path():
    _engine, graph_patch = _graph_patch(reverse=True)
    retriever = CodeRetriever(
        config={
            "operation": "find_path",
            "target": "pkg.Widget.run",
            "relation_types": ["calls"],
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("api.handler")

    assert result["found"] is True
    assert [node["name"] for node in result["path"]] == [
        "api.handler",
        "pkg.entry",
        "pkg.Widget.run",
    ]
    assert [node["depth"] for node in result["path"]] == [0, 1, 2]


@pytest.mark.asyncio
async def test_find_path_rolls_up_type_target_to_its_methods():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "find_path",
            "target": "pkg.Widget",
            "relation_types": ["calls"],
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("api.handler")

    assert result["found"] is True
    assert result["to"]["name"] == "pkg.Widget"
    assert result["matched_to"]["name"] == "pkg.Widget.run"
    assert [node["name"] for node in result["path"]] == [
        "api.handler",
        "pkg.entry",
        "pkg.Widget.run",
    ]


@pytest.mark.asyncio
async def test_enola_operation_seed_aliases_are_supported():
    _engine, graph_patch = _graph_patch()
    with graph_patch:
        explored = await CodeRetriever(
            config={"operation": "explore", "focus": "pkg.Widget.run"}
        ).get_retrieved_objects("")
    assert explored["focus"]["name"] == "pkg.Widget.run"

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        traversed = await CodeRetriever(
            config={"operation": "traverse", "start": "api.handler", "max_depth": 1}
        ).get_retrieved_objects("")
    assert traversed["nodes"][0]["name"] == "api.handler"

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        path = await CodeRetriever(
            config={
                "operation": "find_path",
                "from": "api.handler",
                "to": "pkg.Widget.run",
            }
        ).get_retrieved_objects("")
    assert path["found"] is True

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        impact = await CodeRetriever(
            config={"operation": "impact_analysis", "target": "pkg.Widget"}
        ).get_retrieved_objects("")
    assert impact["targets"][0]["name"] == "pkg.Widget"


@pytest.mark.asyncio
async def test_impact_rolls_up_type_members_and_counts_beyond_display_cap():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "impact_analysis",
            "max_depth": 2,
            # Three depth-zero rollup seeds + one displayed dependent.
            "max_nodes": 4,
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("pkg.Widget")

    assert {seed["name"] for seed in result["impact_seeds"]} == {
        "pkg.Widget",
        "pkg.Widget.run",
        "pkg.NewWidget",
    }
    assert result["total_dependents"] == 2
    assert result["stats"]["truncated"] is True
    assert [node["name"] for node in result["by_depth"]["1"]] == ["pkg.entry"]
    assert "2 total dependents (showing 1)" in result["summary"]


@pytest.mark.asyncio
async def test_impact_reports_cross_repo_and_optional_forward_dependencies():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(
        config={
            "operation": "impact_analysis",
            "max_depth": 3,
            "include_forward": True,
        }
    )

    with graph_patch:
        result = await retriever.get_retrieved_objects("pkg.Widget")

    assert result["cross_repo_impact"] == ["repo-b"]
    assert "forward_dependencies" in result
    assert result["forward_dependencies"]["nodes"][0]["name"] == "pkg.Widget"


@pytest.mark.asyncio
async def test_impact_rollup_finds_bare_type_constructor_in_same_package():
    nodes = [
        (
            "bare-type",
            {
                "name": "Widget",
                "type": "CodeSymbol",
                "file_path": "pkg/widget.py",
                "repo": "repo-a",
                "symbol_kind": "class",
            },
        ),
        (
            "bare-constructor",
            {
                "name": "NewWidget",
                "type": "CodeSymbol",
                "file_path": "pkg/factory.py",
                "repo": "repo-a",
                "symbol_kind": "function",
            },
        ),
        (
            "wrong-package",
            {
                "name": "NewWidget",
                "type": "CodeSymbol",
                "file_path": "other/factory.py",
                "repo": "repo-a",
                "symbol_kind": "function",
            },
        ),
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, []))
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(config={"operation": "impact_analysis"}).get_retrieved_objects(
            "Widget"
        )

    assert {seed["id"] for seed in result["impact_seeds"]} == {
        "bare-type",
        "bare-constructor",
    }


@pytest.mark.asyncio
async def test_code_retriever_never_calls_llm_embeddings_or_session_analysis():
    engine, graph_patch = _graph_patch(reverse=True)
    llm_call = AsyncMock(side_effect=AssertionError("LLM must not be called"))
    vector_call = MagicMock(side_effect=AssertionError("vector engine must not be called"))
    retriever = CodeRetriever(config={"operation": "explore", "repo": "repo-a"})

    with (
        graph_patch,
        patch("cognee.modules.retrieval.utils.completion.generate_completion", llm_call),
        patch("cognee.infrastructure.databases.vector.get_vector_engine", vector_call),
    ):
        preparation = await retriever.prepare_session_turn_for_retrieval("pkg.Widget")
        result = await retriever.get_retrieved_objects("pkg.Widget")
        context = await retriever.get_context_from_objects(
            query="pkg.Widget", retrieved_objects=result
        )
        completion = await retriever.get_completion_from_context(
            query="pkg.Widget", retrieved_objects=result, context=context
        )

    assert retriever.supports_session_turn_preparation is False
    assert preparation.effective_query == "pkg.Widget"
    assert json.loads(context) == result
    assert context == json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert completion is result
    llm_call.assert_not_awaited()
    vector_call.assert_not_called()
    engine.get_filtered_graph_data.assert_awaited_once()


def test_invalid_operation_and_arguments_raise_clear_errors():
    with pytest.raises(CodeSearchValidationError, match="Unsupported CODE operation") as error:
        CodeRetriever(config={"operation": "guess"})
    assert error.value.status_code == 422

    with pytest.raises(CodeSearchValidationError, match="direction"):
        CodeRetriever(config={"operation": "traverse", "direction": "sideways"})._traverse(
            MagicMock(), "seed"
        )


@pytest.mark.asyncio
async def test_graph_snapshot_indexes_are_reused_across_queries():
    engine, graph_patch = _graph_patch()

    with graph_patch:
        facts = await CodeRetriever(
            config={"operation": "query_facts", "kind": "symbol"}
        ).get_retrieved_objects("")
        explored = await CodeRetriever(
            config={"operation": "explore", "repo": "repo-a"}
        ).get_retrieved_objects("pkg.Widget")

    assert facts["total"] == 7
    assert explored["focus"]["name"] == "pkg.Widget"
    engine.get_filtered_graph_data.assert_awaited_once()


@pytest.mark.asyncio
async def test_cached_snapshot_results_cannot_mutate_later_queries():
    engine, graph_patch = _graph_patch()

    with graph_patch:
        first = await CodeRetriever(
            config={"operation": "query_facts", "name": "pkg.Widget"}
        ).get_retrieved_objects("")
        first["facts"][0]["properties"]["language"] = "mutated"
        second = await CodeRetriever(
            config={"operation": "query_facts", "name": "pkg.Widget"}
        ).get_retrieved_objects("")

    assert second["facts"][0]["properties"]["language"] == "python"
    engine.get_filtered_graph_data.assert_awaited_once()


@pytest.mark.asyncio
async def test_graph_snapshot_cache_isolated_by_dataset_and_database():
    engine, graph_patch = _graph_patch()
    graph_config = {
        "graph_database_provider": "ladybug",
        "graph_file_path": "/tmp/graph-a",
        "graph_database_name": "graph-a",
    }
    dataset_token = current_dataset_id.set("dataset-a")

    try:
        with (
            graph_patch,
            patch(
                "cognee.modules.retrieval.code_retriever.get_graph_context_config",
                return_value=graph_config,
            ) as config_mock,
        ):
            await CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")

            current_dataset_id.set("dataset-b")
            await CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")

            current_dataset_id.set("dataset-a")
            config_mock.return_value = {**graph_config, "graph_file_path": "/tmp/graph-b"}
            await CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")

            config_mock.return_value = graph_config
            await CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")
    finally:
        current_dataset_id.reset(dataset_token)

    assert engine.get_filtered_graph_data.await_count == 3


@pytest.mark.asyncio
async def test_graph_snapshot_cache_invalidation_reloads_indexes():
    nodes, edges = _code_graph()
    changed_nodes = [
        *nodes,
        (
            "new-symbol",
            {
                "name": "pkg.new_symbol",
                "type": "CodeSymbol",
                "file_path": "pkg/new.py",
                "repo": "repo-a",
            },
        ),
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(side_effect=[(nodes, edges), (changed_nodes, edges)])

    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        initial = await CodeRetriever(
            config={"operation": "query_facts", "kind": "symbol"}
        ).get_retrieved_objects("")
        cached = await CodeRetriever(
            config={"operation": "query_facts", "kind": "symbol"}
        ).get_retrieved_objects("")
        invalidate_code_graph_snapshot_cache()
        refreshed = await CodeRetriever(
            config={"operation": "query_facts", "kind": "symbol"}
        ).get_retrieved_objects("")

    assert initial["total"] == cached["total"] == 7
    assert refreshed["total"] == 8
    assert engine.get_filtered_graph_data.await_count == 2


@pytest.mark.asyncio
async def test_graph_snapshot_cache_is_bounded_lru_and_expires():
    now = [0.0]
    cache = _CodeGraphSnapshotCache(max_entries=2, ttl_seconds=5.0, clock=lambda: now[0])
    config = {"graph_database_provider": "ladybug"}
    keys = [
        _code_graph_snapshot_cache_key(dataset_id=f"dataset-{index}", graph_config=config)
        for index in range(3)
    ]
    loads = 0

    async def load():
        nonlocal loads
        loads += 1
        return _CodeGraphSnapshot([], [])

    first = await cache.get_or_load(keys[0], load)
    await cache.get_or_load(keys[1], load)
    assert await cache.get_or_load(keys[0], load) is first

    await cache.get_or_load(keys[2], load)
    assert len(cache) == 2
    assert cache.contains(keys[0])
    assert not cache.contains(keys[1])

    now[0] = 6.0
    assert await cache.get_or_load(keys[0], load) is not first
    assert loads == 4


@pytest.mark.asyncio
async def test_graph_snapshot_load_is_single_flight_for_concurrent_queries():
    nodes, edges = _code_graph()
    load_started = asyncio.Event()
    release_load = asyncio.Event()
    calls = 0

    async def load_graph(_filters):
        nonlocal calls
        calls += 1
        load_started.set()
        await release_load.wait()
        return nodes, edges

    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(side_effect=load_graph)

    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        first = asyncio.create_task(
            CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")
        )
        await load_started.wait()
        second = asyncio.create_task(
            CodeRetriever(config={"operation": "query_facts"}).get_retrieved_objects("")
        )
        await asyncio.sleep(0)
        release_load.set()
        first_result, second_result = await asyncio.gather(first, second)

    assert first_result == second_result
    assert calls == 1


@pytest.mark.asyncio
async def test_invalidation_during_load_discards_stale_snapshot():
    old_nodes, edges = _code_graph()
    new_nodes = [
        *old_nodes,
        (
            "new-symbol",
            {"name": "new_symbol", "type": "CodeSymbol", "repo": "repo-a"},
        ),
    ]
    first_load_started = asyncio.Event()
    release_first_load = asyncio.Event()
    calls = 0

    async def load_graph(_filters):
        nonlocal calls
        calls += 1
        if calls == 1:
            first_load_started.set()
            await release_first_load.wait()
            return old_nodes, edges
        return new_nodes, edges

    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(side_effect=load_graph)

    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        first = asyncio.create_task(
            CodeRetriever(
                config={"operation": "query_facts", "kind": "symbol"}
            ).get_retrieved_objects("")
        )
        await first_load_started.wait()
        invalidate_code_graph_snapshot_cache()
        second = asyncio.create_task(
            CodeRetriever(
                config={"operation": "query_facts", "kind": "symbol"}
            ).get_retrieved_objects("")
        )
        second_result = await second
        release_first_load.set()
        first_result = await first

    assert first_result["total"] == second_result["total"] == 8
    assert calls == 2


@pytest.mark.asyncio
async def test_delta_operation_reports_repository_last_delta():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(config={"operation": "delta"})

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert result["operation"] == "delta"
    assert [repo["repo"] for repo in result["repositories"]] == ["repo-a"]
    repository = result["repositories"][0]
    # The fixture repository node predates delta stamping.
    assert repository["delta"] is None
    assert repository["last_snapshot_id"] is None


@pytest.mark.asyncio
async def test_delta_operation_repo_filter_and_stamped_payload():
    nodes, edges = _code_graph()
    delta = {"nodes_added": 2, "nodes_removed": 1, "edges_added": 3, "edges_removed": 0}
    nodes = list(nodes) + [
        (
            "repo-b",
            {
                "name": "repo-b",
                "type": "CodeRepository",
                "path": "/src/repo-b",
                "last_snapshot_id": "sha256:abc",
                "last_delta": delta,
            },
        )
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    graph_patch = patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    )
    retriever = CodeRetriever(config={"operation": "delta", "repo": "repo-b"})

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert [repo["repo"] for repo in result["repositories"]] == ["repo-b"]
    assert result["repositories"][0]["last_snapshot_id"] == "sha256:abc"
    assert result["repositories"][0]["delta"] == delta


@pytest.mark.asyncio
async def test_repository_nodes_stay_out_of_fact_operations():
    _engine, graph_patch = _graph_patch()
    retriever = CodeRetriever(config={"operation": "query_facts", "limit": 100})

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert all(fact["type"] != "CodeRepository" for fact in result["facts"])


# --- review: the stored `enola check` verdict ----------------------------------

VERDICT = {
    "status": "clean",
    "edges_added": 1,
    "diff": {
        "comparability": {"comparable": True},
        "edges_added": [{"source": "pkg -> other", "kind": "imports", "target": "other"}],
    },
}


def _review_node(repo, *, verdict=VERDICT, rule_files_changed=(), graph_snapshot_id="sha256:old"):
    return (
        f"review-{repo}",
        {
            "name": repo,
            "type": "CodeReview",
            "repo": repo,
            "base": "main",
            "base_commit": "c2fcac5ec926891bca35440a2bbe72c2e98e1d07",
            "reviewed_at": "2026-11-26T16:19:34+00:00",
            "enola_version": "0.5.4",
            "exit_code": 0,
            "graph_snapshot_id": graph_snapshot_id,
            "rule_files_changed": list(rule_files_changed),
            # Adapters hand a dict property back as JSON text.
            "verdict": json.dumps(verdict),
        },
    )


def _review_graph_patch(extra_nodes):
    nodes, edges = _code_graph()
    nodes = list(nodes) + list(extra_nodes)
    edges = list(edges) + [
        (node_id, "repo-a", "reviews", {}) for node_id, _properties in extra_nodes
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    return engine, patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    )


@pytest.mark.asyncio
async def test_review_operation_returns_the_stored_verdict():
    repository_b = (
        "repo-b",
        {"name": "repo-b", "type": "CodeRepository", "last_snapshot_id": "sha256:new"},
    )
    _engine, graph_patch = _review_graph_patch(
        [
            repository_b,
            _review_node("repo-b", rule_files_changed=["enola-intent.yaml"]),
            _review_node("repo-a"),
        ]
    )
    retriever = CodeRetriever(config={"operation": "review"})

    with graph_patch:
        result = await retriever.get_retrieved_objects("")

    assert result["operation"] == "review"
    assert [review["repo"] for review in result["reviews"]] == ["repo-a", "repo-b"]
    review = result["reviews"][1]
    assert review == {
        "id": "review-repo-b",
        "repo": "repo-b",
        "base": "main",
        "base_commit": "c2fcac5ec926891bca35440a2bbe72c2e98e1d07",
        "reviewed_at": "2026-11-26T16:19:34+00:00",
        "enola_version": "0.5.4",
        "exit_code": 0,
        "graph_snapshot_id": "sha256:old",
        # The graph was reloaded since the review.
        "current_graph_snapshot_id": "sha256:new",
        "rule_files_changed": ["enola-intent.yaml"],
        "verdict": VERDICT,
    }
    # repo-a's node predates snapshot stamping in this fixture.
    assert result["reviews"][0]["current_graph_snapshot_id"] is None
    assert result["reviews"][0]["rule_files_changed"] == []


@pytest.mark.asyncio
async def test_review_operation_filters_by_repo_and_reports_none_for_an_unreviewed_dataset():
    _engine, graph_patch = _review_graph_patch([_review_node("repo-a")])

    with graph_patch:
        by_repo = await CodeRetriever(
            config={"operation": "review", "repo": "REPO-A"}
        ).get_retrieved_objects("")
        other = await CodeRetriever(
            config={"operation": "review", "repo": "repo-z"}
        ).get_retrieved_objects("")
    assert [review["repo"] for review in by_repo["reviews"]] == ["repo-a"]
    assert other == {"operation": "review", "reviews": []}

    invalidate_code_graph_snapshot_cache(all_entries=True)
    _engine, graph_patch = _graph_patch()
    with graph_patch:
        unreviewed = await CodeRetriever(config={"operation": "review"}).get_retrieved_objects("")
    assert unreviewed == {"operation": "review", "reviews": []}


@pytest.mark.asyncio
async def test_review_operation_reads_the_graph_and_never_runs_enola(monkeypatch):
    import cognee.tasks.code_graph.enola as enola_module

    async def no_subprocess(*args, **kwargs):
        raise AssertionError("the CODE review operation must not start a process")

    monkeypatch.setattr(enola_module.asyncio, "create_subprocess_exec", no_subprocess)
    engine, graph_patch = _review_graph_patch([_review_node("repo-a")])

    with graph_patch:
        result = await CodeRetriever(config={"operation": "review"}).get_retrieved_objects("")

    assert len(result["reviews"]) == 1
    engine.get_filtered_graph_data.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_nodes_stay_out_of_fact_operations_and_counts():
    _engine, graph_patch = _review_graph_patch([_review_node("repo-a")])

    with graph_patch:
        facts = await CodeRetriever(
            config={"operation": "query_facts", "limit": 100}
        ).get_retrieved_objects("")
        plain = _CodeGraphSnapshot(*_code_graph())
        capabilities = await CodeRetriever(
            config={"operation": "capabilities"}
        ).get_retrieved_objects("")

    assert all(fact["type"] != "CodeReview" for fact in facts["facts"])
    assert capabilities["counts"]["nodes"] == len(plain.nodes)
    assert capabilities["counts"]["edges"] == len(plain.edges)
    assert "review" in capabilities["operations"]


def test_review_operation_rejects_a_view_without_a_diagram():
    with pytest.raises(CodeSearchValidationError) as exc_info:
        CodeRetriever(config={"operation": "review", "view": "rules"})

    assert exc_info.value.error_code == "invalid_argument"
    assert exc_info.value.error_param == "view"


# --- enola 0.4.x: insights, writer ids, receipt, new kinds ---------------------

ENOLA_ID_DB = "a" * 32
ENOLA_ID_API = "b" * 32


def _insight_graph():
    nodes = [
        (
            "repo-a",
            {
                "name": "repo-a",
                "type": "CodeRepository",
                "path": "/src/repo-a",
                "last_snapshot_id": "sha256:abc",
                "last_receipt": {
                    "format_version": 1,
                    "enola_version": "0.4.12",
                    "quality": {"files_seen": 6, "files_parsed": 5, "parse_errors": 0},
                },
            },
        ),
        (
            "db",
            {
                "name": "app/db.Database",
                "type": "CodeSymbol",
                "file_path": "app/db.py",
                "line": 4,
                "end_line": 40,
                "repo": "repo-a",
                "symbol_kind": "class",
                "enola_id": ENOLA_ID_DB,
            },
        ),
        (
            "api",
            {
                "name": "app/api.handler",
                "type": "CodeSymbol",
                "file_path": "app/api.py",
                "repo": "repo-a",
                "symbol_kind": "function",
                "enola_id": ENOLA_ID_API,
            },
        ),
        (
            "hot",
            {
                "name": "Call-graph hotspot: app/db.Database",
                "type": "CodeInsight",
                "repo": "repo-a",
                "description": "A pinch point.",
                "fact_properties": {
                    "source": "hotspots",
                    "confidence": 0.7,
                    "metrics": {"fan_in": 9},
                },
            },
        ),
        (
            "cyc",
            {
                "name": "Dependency cycle: app/api -> app/db -> app/api",
                "type": "CodeInsight",
                "repo": "repo-a",
                "fact_properties": {"source": "cycles", "confidence": 1.0},
            },
        ),
        (
            "info",
            {
                "name": "Domain findings do not apply to this repository",
                "type": "CodeInsight",
                "repo": "repo-a",
                "fact_properties": {"source": "domain", "confidence": 1.0, "informational": True},
            },
        ),
        (
            "extraction",
            {
                "name": "python:calls",
                "type": "CodeExtractionAccount",
                "repo": "repo-a",
                "fact_properties": {"extractor": "python", "language": "python"},
            },
        ),
    ]
    edges = [
        ("hot", "db", "evidences", {}),
        ("cyc", "api", "evidences", {}),
        ("cyc", "db", "evidences", {}),
        ("api", "db", "calls", {}),
    ]
    return nodes, edges


def _insight_graph_patch():
    nodes, edges = _insight_graph()
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    return patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    )


@pytest.mark.asyncio
async def test_insights_operation_filters_by_confidence_and_resolves_evidence():
    retriever = CodeRetriever(
        config={"operation": "insights", "min_confidence": 0.9, "informational": False}
    )

    with _insight_graph_patch():
        result = await retriever.get_retrieved_objects("")

    assert result["operation"] == "insights"
    assert result["total"] == 1
    assert result["by_source"] == {"cycles": 1}
    (cycle,) = result["insights"]
    assert cycle["kind"] == "insight"
    assert cycle["name"].startswith("Dependency cycle")
    assert cycle["properties"] == {"source": "cycles", "confidence": 1.0}
    assert [fact["name"] for fact in cycle["evidence"]] == ["app/api.handler", "app/db.Database"]
    assert cycle["evidence"][1]["enola_id"] == ENOLA_ID_DB
    assert cycle["evidence"][1]["end_line"] == 40
    assert "relations" not in cycle


@pytest.mark.asyncio
async def test_insights_operation_orders_by_confidence_then_name_and_filters_source():
    with _insight_graph_patch():
        everything = await CodeRetriever(config={"operation": "insights"}).get_retrieved_objects("")

    assert everything["total"] == 3
    assert [insight["id"] for insight in everything["insights"]] == ["cyc", "info", "hot"]
    assert everything["by_source"] == {"cycles": 1, "domain": 1, "hotspots": 1}

    with _insight_graph_patch():
        hotspots = await CodeRetriever(
            config={"operation": "insights", "source": "hotspots"}
        ).get_retrieved_objects("")

    assert [insight["id"] for insight in hotspots["insights"]] == ["hot"]
    assert hotspots["insights"][0]["properties"]["metrics"] == {"fan_in": 9}
    assert hotspots["insights"][0]["description"] == "A pinch point."

    # Like query_facts: the query text is a title substring only for an
    # otherwise unconfigured call, and never narrows a structured one.
    with _insight_graph_patch():
        by_title = await CodeRetriever(config={"operation": "insights"}).get_retrieved_objects(
            "cycle"
        )
    assert [insight["id"] for insight in by_title["insights"]] == ["cyc"]

    with _insight_graph_patch():
        structured = await CodeRetriever(
            config={"operation": "insights", "limit": 10}
        ).get_retrieved_objects("What did the explainers find?")
    assert structured["total"] == 3


@pytest.mark.asyncio
async def test_insights_operation_paginates_and_validates_arguments():
    with _insight_graph_patch():
        page = await CodeRetriever(
            config={"operation": "insights", "offset": 1, "limit": 1}
        ).get_retrieved_objects("")

    assert page["total"] == 3
    assert page["has_more"] is True
    assert [insight["id"] for insight in page["insights"]] == ["info"]

    for bad in ({"min_confidence": 2}, {"min_confidence": "high"}, {"informational": "maybe"}):
        with pytest.raises(CodeSearchValidationError), _insight_graph_patch():
            await CodeRetriever(config={"operation": "insights", **bad}).get_retrieved_objects("")


async def _file_insights(nodes, edges, **config):
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        return await CodeRetriever(
            config={"operation": "insights", **config}
        ).get_retrieved_objects("What did the explainers find?")


@pytest.mark.asyncio
async def test_insights_operation_keeps_the_findings_about_one_file():
    nodes, edges = _insight_graph()

    about_db = await _file_insights(nodes, edges, file="app/db.py")
    assert about_db["file"] == "app/db.py"
    assert [insight["id"] for insight in about_db["insights"]] == ["cyc", "hot"]
    assert about_db["total"] == 2
    assert about_db["by_source"] == {"cycles": 1, "hotspots": 1}
    # The whole evidence of a kept finding, not only the part in the file.
    assert [fact["name"] for fact in about_db["insights"][0]["evidence"]] == [
        "app/api.handler",
        "app/db.Database",
    ]

    about_api = await _file_insights(nodes, edges, file="app/api.py", source="hotspots")
    assert about_api["insights"] == [] and about_api["total"] == 0
    assert about_api["file"] == "app/api.py"

    unknown = await _file_insights(nodes, edges, file="app/nowhere.py")
    assert unknown["insights"] == [] and unknown["file"] == "app/nowhere.py"

    # Without the filter the result has no ``file``: how a client tells a
    # server that applied it from one that does not know it.
    assert "file" not in await _file_insights(nodes, edges)

    for bad in (["app/db.py"], 7):
        with pytest.raises(CodeSearchValidationError) as error:
            await _file_insights(nodes, edges, file=bad)
        assert (error.value.error_code, error.value.error_param) == ("invalid_argument", "file")


@pytest.mark.asyncio
async def test_insights_for_a_file_include_its_module_and_match_the_repo_exact_first():
    nodes, edges = _insight_graph()
    nodes += [
        (
            "db-module",
            {"name": "app/db", "type": "CodeModule", "file_path": "app", "repo": "repo-a"},
        ),
        (
            "other-db",
            {
                "name": "app/db.Database",
                "type": "CodeSymbol",
                "file_path": "app/db.py",
                "repo": "repo-a-origin",
            },
        ),
        (
            "module-cycle",
            {
                "name": "Cyclic dependency detected (2 modules)",
                "type": "CodeInsight",
                "repo": "repo-a",
                "fact_properties": {"source": "cycles", "confidence": 1.0},
            },
        ),
        (
            "origin-dead",
            {
                "name": "Dead code candidate: class app/db.Database",
                "type": "CodeInsight",
                # A cluster keeps its findings under one member's repository.
                "repo": "repo-a",
                "fact_properties": {"source": "dead-code", "confidence": 0.6},
            },
        ),
    ]
    edges += [
        ("db", "db-module", "declares", {}),
        ("module-cycle", "db-module", "evidences", {}),
        ("origin-dead", "other-db", "evidences", {}),
    ]

    def ids(result):
        return sorted(insight["id"] for insight in result["insights"])

    assert ids(await _file_insights(nodes, edges, file="app/db.py")) == [
        "cyc",
        "hot",
        "module-cycle",
        "origin-dead",
    ]
    # The module is the one that declares the file's facts, not a path prefix.
    assert ids(await _file_insights(nodes, edges, file="app/api.py")) == ["cyc"]
    # ``repo`` names the file's repository: exactly that name when one has it...
    assert ids(await _file_insights(nodes, edges, file="app/db.py", repo="repo-a")) == [
        "cyc",
        "hot",
        "module-cycle",
    ]
    assert ids(await _file_insights(nodes, edges, file="app/db.py", repo="repo-a-origin")) == [
        "origin-dead"
    ]
    # ...and only when none has it, the names containing it.
    assert ids(await _file_insights(nodes, edges, file="app/db.py", repo="origin")) == [
        "origin-dead"
    ]
    assert ids(await _file_insights(nodes, edges, file="app/db.py", repo="elsewhere")) == []


@pytest.mark.asyncio
async def test_operations_accept_enola_fact_ids_as_seeds():
    with _insight_graph_patch():
        explored = await CodeRetriever(
            config={"operation": "explore", "id": ENOLA_ID_DB}
        ).get_retrieved_objects("")

    assert explored["focus"]["id"] == "db"
    assert explored["focus"]["enola_id"] == ENOLA_ID_DB
    assert explored["focus"]["name"] == "app/db.Database"

    with _insight_graph_patch():
        path = await CodeRetriever(
            config={"operation": "find_path", "source_id": ENOLA_ID_API, "target_id": ENOLA_ID_DB}
        ).get_retrieved_objects("")

    assert path["found"] is True
    assert [node["id"] for node in path["path"]] == ["api", "db"]

    with (
        pytest.raises(CodeSearchValidationError, match="could not resolve"),
        _insight_graph_patch(),
    ):
        await CodeRetriever(config={"operation": "explore", "id": "f" * 32}).get_retrieved_objects(
            ""
        )


@pytest.mark.asyncio
async def test_delta_operation_reports_the_stamped_receipt():
    with _insight_graph_patch():
        result = await CodeRetriever(config={"operation": "delta"}).get_retrieved_objects("")

    (repository,) = result["repositories"]
    assert repository["last_snapshot_id"] == "sha256:abc"
    assert repository["receipt"]["format_version"] == 1
    assert repository["receipt"]["enola_version"] == "0.4.12"
    assert repository["receipt"]["quality"]["files_parsed"] == 5


@pytest.mark.asyncio
async def test_new_fact_kinds_are_queryable():
    with _insight_graph_patch():
        result = await CodeRetriever(
            config={"operation": "query_facts", "kind": "extraction"}
        ).get_retrieved_objects("")

    assert result["total"] == 1
    assert result["facts"][0]["kind"] == "extraction"
    assert result["facts"][0]["type"] == "CodeExtractionAccount"
    assert result["facts"][0]["properties"]["extractor"] == "python"


# --- diagrams and the architecture overview ------------------------------------


@pytest.mark.asyncio
async def test_diagram_option_attaches_mermaid_source_to_any_operation():
    _engine, graph_patch = _graph_patch()
    with graph_patch:
        result = await CodeRetriever(
            config={"operation": "explore", "name": "pkg.Widget.run", "diagram": True}
        ).get_retrieved_objects("")

    diagram = result["diagram"]
    assert diagram["format"] == "mermaid"
    assert diagram["nodes"] == len(result["nodes"])
    assert diagram["edges"] == len(result["edges"])
    source = diagram["source"]
    assert source.startswith('---\ntitle: "explore: pkg.Widget.run"\n---\nflowchart LR\n')
    # Every node is declared with a kind-specific shape and a quoted label...
    assert '(["pkg.Widget.run"])' in source
    assert '[("widget_db")]' in source
    # ...edges carry the relation name, and the focus is highlighted.
    assert '-- "has_method" -->' in source
    assert "classDef highlight" in source
    assert "\n    class n" in source
    # Deterministic: rendering the same result twice is byte-identical.
    _engine, graph_patch = _graph_patch(reverse=True)
    with graph_patch:
        again = await CodeRetriever(
            config={"operation": "explore", "name": "pkg.Widget.run", "diagram": "mermaid"}
        ).get_retrieved_objects("")
    assert again["diagram"]["source"] == source


@pytest.mark.asyncio
async def test_diagram_groups_repositories_and_renders_dot():
    _engine, graph_patch = _graph_patch()
    with graph_patch:
        result = await CodeRetriever(
            config={
                "operation": "impact_analysis",
                "name": "pkg.Widget.run",
                "max_depth": 5,
                "diagram": "dot",
            }
        ).get_retrieved_objects("")

    source = result["diagram"]["source"]
    assert result["diagram"]["format"] == "dot"
    assert source.startswith("digraph code_graph {")
    # repo-a and repo-b both appear -> one cluster per repository.
    assert 'label="repo-a";' in source and 'label="repo-b";' in source
    assert "subgraph cluster_0 {" in source and "subgraph cluster_1 {" in source
    assert '[label="calls"];' in source
    # The impact target is highlighted.
    assert "penwidth=3" in source

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        path = await CodeRetriever(
            config={
                "operation": "find_path",
                "source": "api.handler",
                "target": "widget_db",
                "diagram": "mermaid",
            }
        ).get_retrieved_objects("")
    assert path["found"] is True
    assert path["diagram"]["nodes"] == len(path["path"])
    assert path["diagram"]["source"].count("-->") == len(path["edges"])


@pytest.mark.asyncio
async def test_diagram_option_is_validated_and_off_by_default():
    _engine, graph_patch = _graph_patch()
    with graph_patch:
        plain = await CodeRetriever(config={"operation": "explore"}).get_retrieved_objects(
            "pkg.Widget.run"
        )
    assert "diagram" not in plain

    with pytest.raises(CodeSearchValidationError, match="diagram"):
        CodeRetriever(config={"operation": "explore", "diagram": "png"})

    _engine, graph_patch = _graph_patch()
    with graph_patch:
        delta = await CodeRetriever(
            config={"operation": "delta", "diagram": True}
        ).get_retrieved_objects("")
    assert delta["diagram"]["source"] is None
    assert delta["diagram"]["nodes"] == 0
    assert "note" in delta["diagram"]


def test_diagram_labels_are_escaped_for_both_formats():
    from cognee.modules.retrieval.code_graph_diagram import render_dot, render_mermaid

    nodes = [
        {"id": "a", "kind": "route", "name": 'GET /items?q="x"<y>#1&2', "repo": "r"},
        {"id": "b", "kind": "module", "name": ".", "repo": "r"},
    ]
    edges = [{"source_id": "a", "target_id": "b", "type": "declares", "count": 3}]

    mermaid = render_mermaid(nodes, edges, title='a "quoted" # title: Vec<T>')
    # The front-matter title is YAML (quoted; angle brackets swapped for
    # guillemets, which Mermaid draws verbatim), the labels use entity codes.
    assert mermaid.startswith('---\ntitle: "a \\"quoted\\" # title: Vec\u2039T\u203a"\n---\n')
    assert 'n0>"GET /items?q=#quot;x#quot;#lt;y#gt;#35;1#38;2"]' in mermaid
    assert 'n1[["(root)"]]' in mermaid
    assert 'n0 -- "declares x3" --> n1' in mermaid
    assert "classDef" not in mermaid

    dot = render_dot(nodes, edges, highlight_ids=["b"])
    assert 'n0 [label="GET /items?q=\\"x\\"<y>#1&2" shape=cds];' in dot
    assert 'n1 [label="(root)" shape=component color="#d64545" penwidth=3];' in dot
    assert 'n0 -> n1 [label="declares x3"];' in dot


def _architecture_graph():
    nodes = [
        ("repo", {"name": "shop", "type": "CodeRepository", "path": "/src/shop"}),
        ("m_root", {"name": ".", "type": "CodeModule", "file_path": ".", "repo": "shop"}),
        (
            "m_inv",
            {"name": "inventory", "type": "CodeModule", "file_path": "inventory", "repo": "shop"},
        ),
        ("m_api", {"name": "api", "type": "CodeModule", "file_path": "api", "repo": "shop"}),
        (
            "s_main",
            {
                "name": "main.main",
                "type": "CodeSymbol",
                "file_path": "main.py",
                "repo": "shop",
                "symbol_kind": "function",
            },
        ),
        (
            "s_total",
            {
                "name": "inventory/pricing.total",
                "type": "CodeSymbol",
                "file_path": "inventory/pricing.py",
                "repo": "shop",
                "symbol_kind": "function",
            },
        ),
        (
            "s_line",
            {
                "name": "inventory/pricing.line",
                "type": "CodeSymbol",
                "file_path": "inventory/pricing.py",
                "repo": "shop",
                "symbol_kind": "function",
            },
        ),
        (
            "s_handler",
            {
                "name": "api/routes.orders",
                "type": "CodeSymbol",
                "file_path": "api/routes.py",
                "repo": "shop",
                "symbol_kind": "function",
            },
        ),
        (
            "route",
            {
                "name": "GET /orders",
                "type": "ApiEndpoint",
                "file_path": "api/routes.py",
                "repo": "shop",
            },
        ),
        (
            "db",
            {
                "name": "orders_table",
                "type": "StorageResource",
                "file_path": "inventory/store.py",
                "repo": "shop",
            },
        ),
        (
            "dep",
            {
                "name": "main -> requests",
                "type": "ExternalDependency",
                "file_path": "main.py",
                "repo": "shop",
            },
        ),
    ]
    edges = [
        ("s_main", "m_root", "declares", {}),
        ("s_total", "m_inv", "declares", {}),
        ("s_line", "m_inv", "declares", {}),
        ("s_handler", "m_api", "declares", {}),
        ("route", "m_api", "declares", {}),
        ("db", "m_inv", "declares", {}),
        # cross-module calls roll up to module edges with counts
        ("s_main", "s_total", "calls", {}),
        ("s_main", "s_line", "calls", {}),
        ("s_handler", "s_total", "calls", {}),
        # intra-module call: dropped
        ("s_total", "s_line", "calls", {}),
        ("route", "s_handler", "handled_by", {}),
        ("s_total", "db", "uses", {}),
        ("dep", "m_root", "declares", {}),
        # containment edges are never drawn
        ("s_main", "repo", "part_of", {}),
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, edges))
    return patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    )


@pytest.mark.asyncio
async def test_architecture_rolls_symbol_edges_up_to_modules_and_draws_by_default():
    with _architecture_graph():
        result = await CodeRetriever(config={"operation": "architecture"}).get_retrieved_objects("")

    assert result["operation"] == "architecture"
    assert result["repos"] == ["shop"]
    assert [node["name"] for node in result["nodes"]] == [
        "GET /orders",
        ".",
        "api",
        "inventory",
        "orders_table",
    ]
    assert [(e["source"], e["target"], e["type"], e["count"]) for e in result["edges"]] == [
        (".", "inventory", "calls", 2),
        ("api", "inventory", "calls", 1),
        ("api", "GET /orders", "declares", 1),
        ("inventory", "orders_table", "declares", 1),
        ("GET /orders", "api", "handled_by", 1),
        ("inventory", "orders_table", "uses", 1),
    ]
    assert result["stats"] == {
        "nodes_total": 5,
        "nodes_shown": 5,
        "edges_shown": 6,
        "truncated": False,
    }
    diagram = result["diagram"]
    assert diagram["format"] == "mermaid"
    assert 'title: "architecture: shop"' in diagram["source"]
    assert '[["(root)"]]' in diagram["source"]
    assert '-- "calls x2" -->' in diagram["source"]
    assert '>"GET /orders"]' in diagram["source"]


@pytest.mark.asyncio
async def test_architecture_respects_filters_bounds_and_opt_out():
    with _architecture_graph():
        modules_only = await CodeRetriever(
            config={
                "operation": "architecture",
                "node_types": ["module"],
                "relation_types": ["calls"],
                "max_nodes": 2,
                "diagram": False,
            }
        ).get_retrieved_objects("")

    assert "diagram" not in modules_only
    # Best-connected modules survive the cap: "." and "inventory" (api is dropped).
    assert [node["name"] for node in modules_only["nodes"]] == [".", "inventory"]
    assert [(e["source"], e["target"], e["count"]) for e in modules_only["edges"]] == [
        (".", "inventory", 2)
    ]
    assert modules_only["stats"]["truncated"] is True

    with _architecture_graph():
        other_repo = await CodeRetriever(
            config={"operation": "architecture", "repo": "elsewhere", "diagram": "dot"}
        ).get_retrieved_objects("")
    assert other_repo["nodes"] == [] and other_repo["edges"] == []
    assert other_repo["diagram"]["source"].startswith("digraph code_graph {")


# --- locate: the symbols at source lines, and the symbols stamps still name -----


def _span_symbol(name, kind, line, end_line, *, file="inventory/store.py", repo="shop", **extra):
    properties = {
        "name": name,
        "type": "CodeSymbol",
        "file_path": file,
        "repo": repo,
        "symbol_kind": kind,
        "line": line,
        "end_line": end_line,
        "body_hash": f"hash-{name}",
        **extra,
    }
    return (f"{repo}:{name}", {key: value for key, value in properties.items() if value})


LOCATE_NODES = [
    ("shop", {"name": "shop", "type": "CodeRepository"}),
    _span_symbol("store.InventoryStore", "class", 8, 22),
    _span_symbol("store.InventoryStore.add_line", "method", 12, 13),
    _span_symbol("store.InventoryStore.total", "method", 15, 16, body_hash=None),
    _span_symbol("pricing.line_total", "function", 12, 13, file="inventory/pricing.py"),
    _span_symbol("pricing.compute_total", "function", 16, 18, file="inventory/pricing.py"),
    # No span: a markdown page, and a symbol an older load stored without end_line.
    _span_symbol("README.md", "document", 1, None, file="README.md"),
    _span_symbol("main.main", "function", 6, None, file="main.py"),
    # The same relative path in another repository.
    _span_symbol("store.other", "function", 10, 40, repo="shop-admin"),
]


def _located(name, kind, line, end_line, *, file="inventory/store.py", repo="shop", **extra):
    return {
        "id": None,
        "repo": repo,
        "file": file,
        "name": name,
        "kind": kind,
        "symbol_kind": kind,
        "line": line,
        "end_line": end_line,
        "body_hash": f"hash-{name}",
        "inner_hash": None,
        "decl_hash": None,
        **extra,
    }


async def _locate(**arguments):
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(LOCATE_NODES, []))
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        return await CodeRetriever(
            config={"operation": "locate", **arguments}
        ).get_retrieved_objects("")


@pytest.mark.asyncio
async def test_locate_returns_the_innermost_symbol_of_a_line():
    result = await _locate(repo="shop", locations=[{"file": "inventory/store.py", "start": 12}])
    # Line 12 is inside the class and inside add_line: the method wins, in both repos
    # the substring "shop" names.
    assert result == {
        "operation": "locate",
        "symbols": [
            _located("store.InventoryStore.add_line", "method", 12, 13),
            _located("store.other", "function", 10, 40, repo="shop-admin"),
        ],
        "unmatched": [],
        "stamps": [],
        "missing": [],
        "source": {"locations": "cognee_graph", "snapshot_ids": {"shop": None}},
    }
    # A class line outside every method is the class itself.
    in_class = await _locate(locations=[{"file": "inventory/store.py", "start": 9, "end": None}])
    assert [symbol["name"] for symbol in in_class["symbols"]] == ["store.InventoryStore"]


@pytest.mark.asyncio
async def test_locate_returns_every_symbol_a_range_spans_once_in_a_stable_order():
    result = await _locate(
        repo="SHOP",
        locations=[
            {"file": "inventory/pricing.py", "start": 13, "end": 16},
            {"file": "inventory/store.py", "start": 13, "end": 15},
            {"file": "inventory/pricing.py", "start": 17},
            {"file": "inventory/pricing.py", "start": 17, "end": 17},
        ],
    )
    names = [symbol["name"] for symbol in result["symbols"]]
    assert names == [
        "pricing.line_total",
        "pricing.compute_total",
        "store.InventoryStore.add_line",
        "store.InventoryStore.total",
        "store.other",
    ]
    assert result["symbols"][3]["body_hash"] is None
    assert result["unmatched"] == []


@pytest.mark.asyncio
async def test_locate_accepts_an_absolute_path_ending_with_a_stored_one():
    absolute = await _locate(
        repo="shop",
        locations=[{"file": "/work/shop/inventory/pricing.py", "start": 17}],
    )
    assert [symbol["name"] for symbol in absolute["symbols"]] == ["pricing.compute_total"]
    windows = await _locate(locations=[{"file": "C:\\work\\inventory\\pricing.py", "start": 12}])
    assert [symbol["name"] for symbol in windows["symbols"]] == ["pricing.line_total"]
    # A relative path is the stored path or nothing; so is a path ending mid-name.
    for file in ("shop/inventory/pricing.py", "/work/my-inventory/pricing.py", "pricing.py"):
        missed = await _locate(locations=[{"file": file, "start": 17}])
        assert missed["symbols"] == [] and missed["unmatched"] == [
            {"file": file, "start": 17, "end": 17}
        ]


@pytest.mark.asyncio
async def test_locate_reports_a_location_no_span_overlaps_as_unmatched():
    result = await _locate(
        repo="shop",
        locations=[
            {"file": "inventory/pricing.py", "start": 14, "end": 15},
            {"file": "inventory/pricing.py", "start": 40},
            # Symbols without an end line have no span, whatever their line.
            {"file": "README.md", "start": 1},
            {"file": "main.py", "start": 6, "end": 9},
            {"file": "inventory/unknown.py", "start": 1},
        ],
    )
    assert result["symbols"] == []
    assert result["unmatched"] == [
        {"file": "inventory/pricing.py", "start": 14, "end": 15},
        {"file": "inventory/pricing.py", "start": 40, "end": 40},
        {"file": "README.md", "start": 1, "end": 1},
        {"file": "main.py", "start": 6, "end": 9},
        {"file": "inventory/unknown.py", "start": 1, "end": 1},
    ]
    # The repo filter leaves the other repository's file out.
    narrowed = await _locate(
        repo="admin", locations=[{"file": "inventory/pricing.py", "start": 17}]
    )
    assert narrowed["symbols"] == [] and len(narrowed["unmatched"]) == 1


def _stamped(name, enola_id, line, *, file="pkg/a.go", kind="function", **hashes):
    """A CodeSymbol node as mapping version 3 stores one, and the stamp locate returns for it."""
    stamp = {
        "id": enola_id,
        "repo": "r",
        "file": file,
        "name": name,
        "kind": kind,
        "symbol_kind": kind,
        "line": line,
        "end_line": line + 2,
        "body_hash": None,
        "inner_hash": None,
        "decl_hash": None,
        **hashes,
    }
    node = {
        "type": "CodeSymbol",
        "enola_id": enola_id,
        "file_path": file,
        **{key: value for key, value in stamp.items() if key not in ("id", "file", "kind")},
    }
    return (f"{enola_id}:{line}", {key: value for key, value in node.items() if value}), stamp


ID_A, ID_B, ID_C, ID_D, ID_E, ID_GONE = (character * 32 for character in "abcdef")
KEPT_NODE, KEPT = _stamped("pkg.Kept", ID_A, 1, body_hash="k1", inner_hash="ki")
MOVED_NODE, MOVED = _stamped("pkg/new.T.Do", ID_B, 5, file="pkg/new/do.go", body_hash="m1")
COPY_ONE_NODE, COPY_ONE = _stamped("pkg/c.Free", ID_C, 3, file="pkg/c/free.go", body_hash="f1")
COPY_TWO_NODE, COPY_TWO = _stamped("pkg/d.Free", ID_D, 3, file="pkg/d/free.go", body_hash="f1")
GETTER = {
    "line": 3,
    "end_line": 5,
    "symbol_kind": "getter",
    "body_hash": "g1",
    "inner_hash": "gi",
    "decl_hash": "gd",
}
SETTER = {**GETTER, "line": 6, "end_line": 8, "symbol_kind": "method", "body_hash": "s1"}
SETTER.update(inner_hash="si", decl_hash="sd")
SHARED_NODE = (
    "shared",
    {
        "type": "CodeSymbol",
        "name": "pkg.Box.value",
        "repo": "r",
        "file_path": "pkg/box.ts",
        "enola_id": ID_E,
        **GETTER,
        # Ladybug hands a dict property back as JSON text.
        "declarations": json.dumps({"3": GETTER, "6": SETTER}),
    },
)
SHARED = {"id": ID_E, "repo": "r", "file": "pkg/box.ts", "name": "pkg.Box.value"}
SHARED_GETTER = {**SHARED, **GETTER, "kind": "getter"}
SHARED_SETTER = {**SHARED, **SETTER, "kind": "method"}
STAMPED_NODES = [KEPT_NODE, MOVED_NODE, COPY_ONE_NODE, COPY_TWO_NODE, SHARED_NODE]


@pytest.mark.asyncio
async def test_locate_returns_enolas_stamp_for_a_symbol_and_for_each_declaration_under_one_id():
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(STAMPED_NODES, []))
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(
            config={
                "operation": "locate",
                "locations": [
                    {"file": "pkg/a.go", "start": 2},
                    {"file": "/work/r/pkg/box.ts", "start": 7},
                ],
            }
        ).get_retrieved_objects("")
    # Line 7 is in the setter, the second declaration under the shared id.
    assert result["symbols"] == [KEPT, _sorted_keys(SHARED_SETTER)]
    assert list(KEPT) == [
        "id",
        "repo",
        "file",
        "name",
        "kind",
        "symbol_kind",
        "line",
        "end_line",
        "body_hash",
        "inner_hash",
        "decl_hash",
    ]


def _sorted_keys(stamp):
    return {**stamp, "symbol_kind": stamp["kind"]}


def _enola_symbol(stamp):
    """A stamp as enola's ``locate`` prints the symbol: its own fields, none of them null."""
    symbol = {key: value for key, value in stamp.items() if key != "kind" and value is not None}
    return symbol


def _repository(name, snapshot_id, snapshot_facts=None):
    properties = {"name": name, "type": "CodeRepository", "last_snapshot_id": snapshot_id}
    if snapshot_facts:
        properties["snapshot_facts"] = snapshot_facts
    return (f"repository:{name}", properties)


class _Enola:
    """Stands in for the enola binary: records each stamp run and answers as told."""

    def __init__(self, answer):
        self.answer = answer
        self.runs = []

    async def check_stamps(self, facts_path, stamps):
        asked = [stamp.model_dump(exclude_none=True) for stamp in stamps]
        self.runs.append((str(facts_path), asked))
        return [{"stamp": stamp, **self.answer(stamp)} for stamp in asked]


async def _check(nodes, enola, *stamps, **arguments):
    """``locate`` over ``nodes`` with ``enola`` answering; a kept snapshot's facts file is
    named after the place the repository node gives for it."""
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, []))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with (
        patch(
            "cognee.modules.retrieval.code_retriever.get_graph_engine",
            AsyncMock(return_value=engine),
        ),
        patch("cognee.tasks.code_graph.analysis.check_stamps", enola.check_stamps),
        patch("cognee.tasks.code_graph.enola.enola_version", AsyncMock(return_value="9.9.9")),
        patch(
            "cognee.tasks.code_graph.kept_snapshot.kept_snapshot_facts",
            lambda location, snapshot_id: (
                f"{location}@{snapshot_id}" if location and snapshot_id else None
            ),
        ),
    ):
        return await CodeRetriever(
            config={"operation": "locate", "symbols": list(stamps), **arguments}
        ).get_retrieved_objects("")


@pytest.mark.asyncio
async def test_locate_has_enola_check_every_stamp_in_one_run_and_returns_its_answer():
    answers = {
        ID_A: {"status": "rewritten", "symbol": _enola_symbol(KEPT), "change": "signature"},
        ID_B: {"status": "current", "symbol": _enola_symbol(MOVED), "cited": "intact"},
        ID_GONE: {
            "status": "gone",
            "candidates": [_enola_symbol(COPY_TWO), _enola_symbol(COPY_ONE)],
        },
        ID_C: {"status": "moved", "symbol": _enola_symbol(COPY_ONE)},
        ID_E: {"status": "ambiguous", "candidates": [_enola_symbol(_sorted_keys(SHARED_SETTER))]},
    }
    enola = _Enola(lambda stamp: answers[stamp["id"]])
    nodes = [_repository("r", "sha256:one", "kept/r"), *STAMPED_NODES]
    rewritten = {**KEPT, "body_hash": "k0"}
    cited = {**MOVED, "cited_hash": "c1", "cited_lines": 2}
    gone = {"id": ID_GONE, "name": "pkg/a.Free", "kind": "function", "body_hash": ""}
    moved = {"id": ID_C, "name": "pkg/old.Free"}
    ambiguous = {"id": ID_E}

    result = await _check(
        nodes,
        enola,
        rewritten,
        cited,
        gone,
        moved,
        ambiguous,
        locations=[{"file": "pkg/a.go", "start": 2}],
    )

    # One run, on the snapshot the repository node names. enola is given its own
    # fields: no file, line or null hash, and ``kind`` where there is no symbol_kind.
    assert enola.runs == [
        (
            "kept/r@sha256:one",
            [
                {
                    "id": ID_A,
                    "body_hash": "k0",
                    "inner_hash": "ki",
                    "name": "pkg.Kept",
                    "symbol_kind": "function",
                    "repo": "r",
                },
                {
                    "id": ID_B,
                    "body_hash": "m1",
                    "name": "pkg/new.T.Do",
                    "symbol_kind": "function",
                    "repo": "r",
                    "cited_hash": "c1",
                    "cited_lines": 2,
                },
                {"id": ID_GONE, "name": "pkg/a.Free", "symbol_kind": "function"},
                {"id": ID_C, "name": "pkg/old.Free"},
                {"id": ID_E},
            ],
        )
    ]
    # The caller's stamp, enola's status and extras, and its symbols as cognee's stamps.
    setter = _sorted_keys(SHARED_SETTER)
    assert result["stamps"] == [
        {"stamp": rewritten, "status": "rewritten", "symbol": KEPT, "change": "signature"},
        {"stamp": cited, "status": "current", "symbol": MOVED, "cited": "intact"},
        {"stamp": gone, "status": "gone", "candidates": [COPY_TWO, COPY_ONE]},
        {"stamp": moved, "status": "moved", "symbol": COPY_ONE},
        {"stamp": ambiguous, "status": "ambiguous", "candidates": [setter]},
    ]
    assert list(result["stamps"][0]["symbol"]) == list(KEPT)
    # The symbols of the location and of the stamps, once each, in the stable order.
    assert result["symbols"] == [KEPT, COPY_ONE, MOVED]
    assert result["missing"] == [gone, moved, ambiguous]
    assert result["source"] == {
        "locations": "cognee_graph",
        "stamps": "enola",
        "enola_version": "9.9.9",
        "snapshot_ids": {"r": "sha256:one"},
    }


@pytest.mark.asyncio
async def test_locate_gives_a_stamp_without_an_id_the_one_the_graph_holds_for_its_names():
    """A stamp of an earlier cognee names its symbol by repo, file, name and kind; enola
    needs an id, which is the graph's for that repo, file and name."""
    enola = _Enola(lambda stamp: {"status": "present"})
    nodes = [_repository("r", "sha256:one", "kept/r"), *STAMPED_NODES]
    earlier = {"repo": "r", "file": "pkg/a.go", "name": "pkg.Kept", "kind": "function"}
    null_id = {**KEPT, "id": None}
    elsewhere = {**earlier, "file": "pkg/b.go", "body_hash": "k1"}
    unknown = {**earlier, "name": "pkg.Never"}

    result = await _check(nodes, enola, earlier, null_id, elsewhere, unknown)

    (_facts_path, asked) = enola.runs[0]
    # No symbol at those names: an id no fact has, so enola looks by name and body.
    assert [stamp["id"] for stamp in asked] == [ID_A, ID_A, "0" * 32, "0" * 32]
    assert asked[0] == {"id": ID_A, "name": "pkg.Kept", "symbol_kind": "function", "repo": "r"}
    assert [check["stamp"] for check in result["stamps"]] == [earlier, null_id, elsewhere, unknown]


@pytest.mark.asyncio
async def test_locate_checks_each_stamp_against_the_snapshot_of_its_repository():
    enola = _Enola(lambda stamp: {"status": "gone"})
    other_node, other = _stamped("lib.Other", ID_GONE, 1)
    other_node[1]["repo"] = other["repo"] = "lib"
    nodes = [
        _repository("r", "sha256:one", "kept/r"),
        _repository("lib", "sha256:two", "kept/lib"),
        *STAMPED_NODES,
        other_node,
    ]

    result = await _check(nodes, enola, KEPT, other, MOVED)

    # One run per snapshot, each with its repository's stamps; the answers in the given order.
    assert [(path, [stamp["id"] for stamp in asked]) for path, asked in enola.runs] == [
        ("kept/r@sha256:one", [ID_A, ID_B]),
        ("kept/lib@sha256:two", [ID_GONE]),
    ]
    assert [check["stamp"] for check in result["stamps"]] == [KEPT, other, MOVED]
    assert result["source"]["snapshot_ids"] == {"lib": "sha256:two", "r": "sha256:one"}

    # Which snapshot a stamp without a repository of the graph belongs to is not guessed.
    with pytest.raises(CodeSearchValidationError) as raised:
        await _check(nodes, enola, {"id": ID_A})
    assert raised.value.error_code == "invalid_argument"
    assert raised.value.error_param == "symbols"
    assert "lib, r" in raised.value.message

    # Repositories that share a snapshot (a cluster) need no repo: one run, any stamp.
    cluster = [
        _repository("r", "sha256:one", "kept/r"),
        _repository("lib", "sha256:one"),
        *STAMPED_NODES,
    ]
    enola = _Enola(lambda stamp: {"status": "gone"})
    await _check(cluster, enola, {"id": ID_A}, {"id": ID_B, "repo": "elsewhere"}, other)
    assert [path for path, _asked in enola.runs] == ["kept/r@sha256:one"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "repository",
    [
        # Loaded before cognee kept snapshots, or outside a dataset.
        _repository("r", "sha256:one"),
        # A load that has not completed.
        _repository("r", None, "kept/r"),
    ],
)
async def test_locate_fails_without_the_facts_of_the_graphs_snapshot(repository):
    enola = _Enola(lambda stamp: {"status": "current"})
    with pytest.raises(CodeGraphUnavailableError) as raised:
        await _check([repository, *STAMPED_NODES], enola, KEPT)
    assert raised.value.error_code == "snapshot_unavailable"
    assert raised.value.error_param == "symbols"
    assert "Index the repository again" in raised.value.message
    assert enola.runs == []


@pytest.mark.asyncio
async def test_locate_on_a_dataset_without_a_code_graph_matches_no_location_and_checks_no_stamp():
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=([], []))
    stamp = {"repo": "shop", "file": "a.py", "name": "a.f", "kind": "function"}
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(
            config={"operation": "locate", "locations": [{"file": "a.py", "start": 1}]},
        ).get_retrieved_objects("")
        with pytest.raises(CodeGraphUnavailableError) as raised:
            await CodeRetriever(
                config={"operation": "locate", "symbols": [stamp]}
            ).get_retrieved_objects("")
    assert result == {
        "operation": "locate",
        "symbols": [],
        "unmatched": [{"file": "a.py", "start": 1, "end": 1}],
        "stamps": [],
        "missing": [],
        "source": {"locations": "cognee_graph", "snapshot_ids": {}},
    }
    assert raised.value.error_code == "no_code_graph"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, param",
    [
        ({}, "locations"),
        ({"locations": [], "symbols": []}, "locations"),
        ({"locations": "inventory/store.py"}, "locations"),
        ({"locations": ["inventory/store.py:12"]}, "locations"),
        ({"locations": [{"file": "", "start": 1}]}, "locations"),
        ({"locations": [{"start": 1}]}, "locations"),
        ({"locations": [{"file": "a.py"}]}, "locations"),
        ({"locations": [{"file": "a.py", "start": "12"}]}, "locations"),
        ({"locations": [{"file": "a.py", "start": True}]}, "locations"),
        ({"locations": [{"file": "a.py", "start": 0}]}, "locations"),
        ({"locations": [{"file": "a.py", "start": 5, "end": 4}]}, "locations"),
        ({"symbols": {"repo": "shop"}}, "symbols"),
        ({"symbols": ["store.InventoryStore"]}, "symbols"),
        ({"symbols": [{"repo": "shop", "file": "a.py", "name": "a.f"}]}, "symbols"),
        (
            {"symbols": [{"repo": "shop", "file": "a.py", "name": "", "kind": "function"}]},
            "symbols",
        ),
        ({"symbols": [{"repo": 1, "file": "a.py", "name": "a.f", "kind": "function"}]}, "symbols"),
        ({"symbols": [{"id": "not-an-enola-id", "name": "a.f"}]}, "symbols"),
        ({"symbols": [{"id": 7}]}, "symbols"),
        ({"symbols": [{"id": "a" * 32, "body_hash": 7}]}, "symbols"),
        # What enola would read as a flag never reaches it.
        ({"symbols": [{"id": "a" * 32, "name": "-facts"}]}, "symbols"),
        ({"locations": [{"file": "a.py", "start": 1}], "repo": ["shop"]}, "repo"),
    ],
)
async def test_locate_rejects_malformed_arguments(arguments, param):
    with pytest.raises(CodeSearchValidationError) as raised:
        await _locate(**arguments)
    assert raised.value.error_code == "invalid_argument"
    assert raised.value.error_param == param


def test_locate_draws_no_diagram():
    with pytest.raises(CodeSearchValidationError) as raised:
        CodeRetriever(config={"operation": "locate", "diagram": "mermaid"})
    assert raised.value.error_param == "diagram"
