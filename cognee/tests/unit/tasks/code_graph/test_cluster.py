"""A dataset's code repositories are extracted as one enola cluster."""

import importlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from cognee.modules.engine.models.node_set import NodeSet
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.pipelines.models.DataItemStatus import DataItemStatus
from cognee.tasks.code_graph.cluster import (
    ClusterMember,
    DatasetCodeSnapshot,
    cluster_output_dir,
    cluster_snapshot_dir,
    code_repo_path,
    load_dataset_cluster,
    mark_dataset_code_repos_for_rebuild,
    mark_deferred_code_repos,
    refresh_dataset_code_graph,
    resolve_member_labels,
    snapshot_dataset_code_repos,
)
from cognee.tasks.code_graph.extract_code_graph import (
    CODE_GRAPH_MAPPING_VERSION,
    fact_node_id,
    load_code_graph,
    map_facts_to_data_points,
)
from cognee.tasks.code_graph.models import CodeRepository
from cognee.tests.utils.code_graph_load import extracted_points, load_with_node_writes_mocked
from cognee.tests.utils.graph_lookups import lookups_through_get_graph_data

cluster_module = importlib.import_module("cognee.tasks.code_graph.cluster")
resolve_repo_module = importlib.import_module("cognee.tasks.code_graph.resolve_repo")
extract_module = importlib.import_module("cognee.tasks.code_graph.extract_code_graph")
graph_engine_module = importlib.import_module(
    "cognee.infrastructure.databases.graph.get_graph_engine"
)
data_methods_module = importlib.import_module("cognee.modules.data.methods")
pipeline_module = importlib.import_module("cognee.modules.run_custom_pipeline")
code_retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")

SNAPSHOT_ID = "sha256:c1u5te4"
DATASET_ID = UUID("7d4e1c2a-0000-4000-8000-000000000000")
OUTPUT_DIR = cluster_output_dir(DATASET_ID)

# A frontend function calls a backend route; the backend route has a handler.
CLUSTER_FACTS = [
    {"kind": "symbol", "name": "api.fetchRounds", "repo": "ui", "id": "a" * 32},
    {
        "kind": "route",
        "name": "/api/rounds",
        "repo": "ui",
        "props": {
            "role": "client",
            "caller": "api.fetchRounds",
            "caller_id": "a" * 32,
            "matched_routes": [
                {"repo": "golf", "name": "/api/rounds", "confidence": "verified", "id": "b" * 32}
            ],
        },
    },
    {
        "kind": "route",
        "name": "/api/rounds",
        "repo": "golf",
        "id": "b" * 32,
        "relations": [{"kind": "handled_by", "target": "handlers.ListRounds"}],
    },
    {"kind": "symbol", "name": "handlers.ListRounds", "repo": "golf"},
]

UI_ROUTE = str(fact_node_id("ui", "route", "/api/rounds"))
GOLF_ROUTE = str(fact_node_id("golf", "route", "/api/rounds"))
REACHES = (UI_ROUTE, GOLF_ROUTE, "reaches_route")


def _write_snapshot(directory, facts=CLUSTER_FACTS, snapshot_id=SNAPSHOT_ID, members=()):
    """A cluster snapshot directory as an enola run leaves it.

    ``members`` are the (label, repository path) pairs the receipt lists.
    """
    snapshot_dir = directory / "cluster-snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    (snapshot_dir / "facts.jsonl").write_text("\n".join(json.dumps(fact) for fact in facts) + "\n")
    (snapshot_dir / "receipt.json").write_text(
        json.dumps({"snapshot_id": snapshot_id, "members": _receipt_members(members)})
    )
    return snapshot_dir


def _receipt_members(members):
    return [{"repo": label, "repo_path": str(path)} for label, path in members]


def _mock_engine(monkeypatch, nodes=(), edges=()):
    engine = AsyncMock()
    engine.get_graph_data.return_value = (list(nodes), list(edges))
    lookups_through_get_graph_data(engine)
    engine.get_node.return_value = None
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))
    monkeypatch.setattr(extract_module, "_invalidate_code_graph_snapshot", lambda ctx=None: None)
    return engine


def _row(repo_path):
    return SimpleNamespace(
        id=uuid4(), system_metadata={"source": "code_repo", "repo_path": str(repo_path)}
    )


def _repos(tmp_path, *names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.mkdir()
        paths.append(path)
    return paths


# --- the cluster's members ----------------------------------------------------


def test_code_repo_path_reads_metadata_as_dict_or_json_string(tmp_path):
    metadata = {"source": "code_repo", "repo_path": str(tmp_path)}

    assert code_repo_path(SimpleNamespace(system_metadata=metadata)) == tmp_path
    assert code_repo_path(SimpleNamespace(system_metadata=json.dumps(metadata))) == tmp_path
    assert code_repo_path(SimpleNamespace(system_metadata=None)) is None


def test_each_dataset_has_its_own_cluster_directories(monkeypatch, tmp_path):
    """A clone is shared by datasets: their cluster runs must not overwrite each other."""
    monkeypatch.setattr(resolve_repo_module, "default_clones_dir", lambda: tmp_path)
    other = UUID("7d4e1c2a-0000-4000-8000-000000000001")

    assert OUTPUT_DIR != cluster_output_dir(other)
    assert ".enola" not in {OUTPUT_DIR, cluster_output_dir(other)}
    assert cluster_snapshot_dir(DATASET_ID) != cluster_snapshot_dir(other)
    # Next to the clones, under a name no clone can have.
    assert cluster_snapshot_dir(DATASET_ID) == tmp_path / ".enola-clusters" / str(DATASET_ID)


def test_member_label_is_the_one_the_receipt_lists_for_its_path(tmp_path):
    first, second = _repos(tmp_path, "one", "two")
    receipt = {"members": _receipt_members([("ui", second), ("golf-api", first)])}

    assert resolve_member_labels([first, second], receipt) == ["golf-api", "ui"]


def test_members_under_one_label_are_not_a_cluster(tmp_path):
    """Two checkouts of the same name: enola gives both the same label."""
    first = tmp_path / "one" / "web"
    second = tmp_path / "two" / "web"
    receipt = {"members": _receipt_members([("web", first), ("web", second)])}

    assert resolve_member_labels([first, second], receipt) is None


def test_a_member_the_receipt_does_not_list_means_no_cluster(tmp_path):
    first, second = _repos(tmp_path, "one", "two")

    assert resolve_member_labels([first, second], None) is None
    assert resolve_member_labels([first, second], {"snapshot_id": SNAPSHOT_ID}) is None
    listed = {"members": _receipt_members([("one", first)])}
    assert resolve_member_labels([first, second], listed) is None


@pytest.mark.asyncio
async def test_a_single_repository_is_not_snapshotted_as_a_cluster(monkeypatch, tmp_path):
    (golf,) = _repos(tmp_path, "golf")
    run_cluster = AsyncMock()
    monkeypatch.setattr(cluster_module, "run_enola_cluster", run_cluster)
    repos = [(_row(golf), golf), (_row(tmp_path / "gone"), tmp_path / "gone")]

    assert await snapshot_dataset_code_repos(uuid4(), repos) is None
    run_cluster.assert_not_awaited()


@pytest.mark.asyncio
async def test_cluster_snapshot_runs_enola_once_and_labels_each_member(monkeypatch, tmp_path):
    golf, ui = _repos(tmp_path, "checkout", "ui")
    snapshot_dir = _write_snapshot(tmp_path, members=[("golf", golf), ("ui", ui)])
    run_cluster = AsyncMock(return_value=snapshot_dir)
    monkeypatch.setattr(cluster_module, "run_enola_cluster", run_cluster)
    golf_row, ui_row = _row(golf), _row(ui)

    snapshot = await snapshot_dataset_code_repos(
        DATASET_ID, [(golf_row, golf), (ui_row, ui)], timeout=10.0
    )

    # One enola run over both directories, no config written anywhere: the
    # timeout covers the whole cluster, per repository, and the snapshot goes
    # to the dataset's own directory, outside the repositories.
    run_cluster.assert_awaited_once_with(
        [golf, ui], OUTPUT_DIR, cluster_snapshot_dir(DATASET_ID), timeout=20.0
    )
    assert not list(tmp_path.rglob("cluster.yaml"))
    assert snapshot.snapshot_dir == snapshot_dir
    assert [(member.data, member.label) for member in snapshot.members] == [
        (golf_row, "golf"),
        (ui_row, "ui"),
    ]
    # Parsed once, with the edges resolved once, for every member's load.
    assert snapshot.parsed is not None
    assert snapshot.parsed.snapshot_dir == snapshot_dir
    assert [fact["name"] for fact in snapshot.parsed.facts] == [
        fact["name"] for fact in CLUSTER_FACTS
    ]
    assert snapshot.parsed.edges is not None


@pytest.mark.asyncio
async def test_cluster_timeout_scales_with_the_members_up_to_the_cap(monkeypatch, tmp_path):
    golf, ui = _repos(tmp_path, "golf", "ui")
    snapshot_dir = _write_snapshot(tmp_path, members=[("golf", golf), ("ui", ui)])
    run_cluster = AsyncMock(return_value=snapshot_dir)
    monkeypatch.setattr(cluster_module, "run_enola_cluster", run_cluster)
    repos = [(_row(golf), golf), (_row(ui), ui)]

    await snapshot_dataset_code_repos(uuid4(), repos, timeout=3000.0)
    # 2 x 3000 s would exceed the cap: the cluster gets the cap.
    assert (
        run_cluster.await_args.kwargs["timeout"] == cluster_module.CLUSTER_ENOLA_TIMEOUT_CAP_SECONDS
    )

    await snapshot_dataset_code_repos(uuid4(), repos, timeout=7200.0)
    # ... but never less than one repository's own budget.
    assert run_cluster.await_args.kwargs["timeout"] == 7200.0


# --- loading one member of a cluster snapshot ---------------------------------


def test_scoped_mapping_keeps_one_repository_with_its_real_path(tmp_path):
    data_points = map_facts_to_data_points(CLUSTER_FACTS, repo_path=tmp_path, repo_scope="ui")

    repositories = [point for point in data_points if isinstance(point, CodeRepository)]
    assert [(repo.name, repo.path) for repo in repositories] == [("ui", str(tmp_path))]
    assert {point.repo for point in data_points if not isinstance(point, CodeRepository)} == {"ui"}


@pytest.mark.asyncio
async def test_member_skip_check_reads_its_own_repository_node(monkeypatch, tmp_path):
    snapshot_dir = _write_snapshot(tmp_path)
    engine = _mock_engine(monkeypatch)
    engine.get_node.return_value = {
        "last_snapshot_id": SNAPSHOT_ID,
        "last_mapping_version": CODE_GRAPH_MAPPING_VERSION,
    }

    assert await extracted_points(snapshot_dir=snapshot_dir, repo_scope="ui") == []
    engine.get_node.assert_awaited_once_with(str(fact_node_id("ui", "repository", "ui")))


async def _load_member(snapshot_dir, repo_scope, tmp_path):
    await load_code_graph(repo_path=tmp_path, snapshot_dir=snapshot_dir, repo_scope=repo_scope)


def _written_edges(engine):
    return {
        (str(source), str(target), relationship)
        for call in engine.add_edges.await_args_list
        for source, target, relationship, _properties in call.args[0]
    }


@pytest.mark.asyncio
async def test_edge_into_a_member_not_loaded_yet_waits_for_that_member(monkeypatch, tmp_path):
    snapshot_dir = _write_snapshot(tmp_path)
    monkeypatch.setattr(extract_module, "add_data_points", AsyncMock(), raising=False)
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", AsyncMock())

    # The frontend loads first: the backend route it reaches is not in the graph.
    engine = _mock_engine(monkeypatch)
    await _load_member(snapshot_dir, "ui", tmp_path)

    written = _written_edges(engine)
    assert REACHES not in written
    assert {relationship for _source, _target, relationship in written} == {"makes_request"}
    # Only the member that loaded is stamped; a stamp on the other would skip its load.
    stamped = [repo.name for call in engine.add_nodes.await_args_list for repo in call.args[0]]
    assert stamped == ["ui"]

    # The backend loads next, with the frontend's nodes in the graph: it writes
    # the edge between them along with its own.
    ui_nodes = [
        (str(fact_node_id("ui", kind, name)), {"type": "CodeSymbol", "repo": "ui"})
        for kind, name in (("symbol", "api.fetchRounds"), ("route", "/api/rounds"))
    ]
    engine = _mock_engine(monkeypatch, nodes=ui_nodes)
    await _load_member(snapshot_dir, "golf", tmp_path)

    written = _written_edges(engine)
    assert REACHES in written
    assert {relationship for _source, _target, relationship in written} == {
        "reaches_route",
        "handled_by",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("page_size", [1, 2000])
async def test_member_known_ids_do_not_depend_on_the_read_page_size(
    monkeypatch, tmp_path, page_size
):
    """The other member's nodes count as loaded whatever the stream's page size."""
    snapshot_dir = _write_snapshot(tmp_path)
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", AsyncMock())
    ui_nodes = [
        (str(fact_node_id("ui", kind, name)), {"type": "CodeSymbol", "repo": "ui"})
        for kind, name in (("symbol", "api.fetchRounds"), ("route", "/api/rounds"))
    ]
    chunk = ("chunk-1", {"type": "DocumentChunk", "text": "x" * 10_000})
    engine = _mock_engine(monkeypatch, nodes=[chunk, *ui_nodes])

    monkeypatch.setattr(extract_module, "DEFAULT_CODE_GRAPH_BATCH_SIZE", page_size)
    await _load_member(snapshot_dir, "golf", tmp_path)

    written = _written_edges(engine)
    assert REACHES in written
    assert {relationship for _source, _target, relationship in written} == {
        "reaches_route",
        "handled_by",
    }


@pytest.mark.asyncio
async def test_member_load_does_not_sweep_the_other_members_edges(monkeypatch, tmp_path):
    snapshot_dir = _write_snapshot(tmp_path)
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", AsyncMock())
    golf_nodes = [
        (str(fact_node_id("golf", kind, name)), {"type": "CodeSymbol", "repo": "golf"})
        for kind, name in (("route", "/api/rounds"), ("symbol", "handlers.ListRounds"))
    ]
    handled_by = (
        GOLF_ROUTE,
        str(fact_node_id("golf", "symbol", "handlers.ListRounds")),
        "handled_by",
        {},
    )
    engine = _mock_engine(monkeypatch, nodes=golf_nodes, edges=[handled_by])

    await _load_member(snapshot_dir, "ui", tmp_path)

    engine.delete_edge_triples.assert_not_awaited()
    engine.delete_nodes.assert_not_awaited()
    assert REACHES in _written_edges(engine)


@pytest.mark.asyncio
async def test_member_load_keeps_the_other_members_node_set_tags(monkeypatch, tmp_path):
    """Each row carries its own node_set: loading one member must not treat the
    other members' tags as stale (only its own stale tag goes)."""
    snapshot_dir = _write_snapshot(tmp_path)
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", AsyncMock())
    ui_symbol = str(fact_node_id("ui", "symbol", "api.fetchRounds"))
    golf_symbol = str(fact_node_id("golf", "symbol", "handlers.ListRounds"))
    team_ui, old_golf = str(NodeSet.id_for("team-ui")), str(NodeSet.id_for("old-golf"))
    nodes = [
        (ui_symbol, {"type": "CodeSymbol", "repo": "ui", "belongs_to_set": ["team-ui"]}),
        (golf_symbol, {"type": "CodeSymbol", "repo": "golf", "belongs_to_set": ["old-golf"]}),
        (team_ui, {"type": "NodeSet", "name": "team-ui"}),
        (old_golf, {"type": "NodeSet", "name": "old-golf"}),
    ]
    edges = [
        (ui_symbol, team_ui, "belongs_to_set", {}),
        (golf_symbol, old_golf, "belongs_to_set", {}),
    ]
    engine = _mock_engine(monkeypatch, nodes=nodes, edges=edges)

    await load_code_graph(
        repo_path=tmp_path, snapshot_dir=snapshot_dir, repo_scope="golf", node_set=["team-golf"]
    )

    detagged = {
        (edge.source_id, edge.target_id)
        for call in engine.delete_edge_triples.await_args_list
        for edge in call.args[0]
        if edge.relationship_name == "belongs_to_set"
    }
    assert detagged == {(golf_symbol, old_golf)}
    retagged_nodes = {
        node_id
        for call in engine.remove_belongs_to_set_tags.await_args_list
        for node_id in call.kwargs["node_ids"]
    }
    assert retagged_nodes == {golf_symbol}


# --- rebuilding a dataset -----------------------------------------------------


@pytest.fixture
def refresh_env(monkeypatch, tmp_path):
    golf, ui = _repos(tmp_path, "golf", "ui")
    golf_row, ui_row = _row(golf), _row(ui)
    snapshot = DatasetCodeSnapshot(
        snapshot_dir=golf / ".enola",
        members=[
            ClusterMember(data=golf_row, repo_path=golf, label="golf"),
            ClusterMember(data=ui_row, repo_path=ui, label="ui"),
        ],
    )
    snapshot_mock = AsyncMock(return_value=snapshot)
    monkeypatch.setattr(cluster_module, "snapshot_dataset_code_repos", snapshot_mock)
    rows_mock = AsyncMock(return_value=[golf_row, ui_row])
    monkeypatch.setattr(cluster_module, "dataset_code_repo_rows", rows_mock)
    pipeline_mock = AsyncMock(return_value=None)
    monkeypatch.setattr(pipeline_module, "run_custom_pipeline", pipeline_mock)
    mark_mock = AsyncMock()
    monkeypatch.setattr(data_methods_module, "mark_data_processed", mark_mock)
    return SimpleNamespace(
        dataset=SimpleNamespace(id=uuid4()),
        user=SimpleNamespace(id=uuid4()),
        golf=golf,
        ui=ui,
        golf_row=golf_row,
        ui_row=ui_row,
        snapshot=snapshot,
        snapshot_mock=snapshot_mock,
        pipeline=pipeline_mock,
        mark=mark_mock,
    )


def _task_kwargs(call, index=0):
    return call.kwargs["tasks"][index].default_params["kwargs"]


@pytest.mark.asyncio
async def test_refresh_runs_each_member_over_its_own_row_from_one_snapshot(refresh_env):
    env = refresh_env

    runs = await refresh_dataset_code_graph(
        env.dataset, env.user, known_repos=[(env.ui_row, env.ui)]
    )

    # The repository the caller just stored comes first (planned by directory,
    # before its row exists); the dataset's other row joins it.
    env.snapshot_mock.assert_awaited_once()
    assert env.snapshot_mock.await_args.args[1] == [(None, env.ui), (env.golf_row, env.golf)]
    assert [(run.label, run.error) for run in runs] == [("golf", None), ("ui", None)]
    calls = env.pipeline.await_args_list
    assert [call.kwargs["data"] for call in calls] == [[env.golf_row], [env.ui_row]]
    assert [_task_kwargs(call)["repo_scope"] for call in calls] == ["golf", "ui"]
    assert {str(_task_kwargs(call)["snapshot_dir"]) for call in calls} == {
        str(env.snapshot.snapshot_dir)
    }
    assert [_task_kwargs(call)["repo_scope"] for call in calls] == ["golf", "ui"]
    assert [call.args[0] for call in env.mark.await_args_list] == [env.golf_row.id, env.ui_row.id]


@pytest.mark.asyncio
async def test_refresh_keeps_going_when_one_member_fails(refresh_env):
    env = refresh_env
    env.pipeline.side_effect = [RuntimeError("enola crashed"), None]

    runs = await refresh_dataset_code_graph(env.dataset, env.user)

    assert [str(run.error) if run.error else None for run in runs] == ["enola crashed", None]
    env.mark.assert_awaited_once()
    assert env.mark.await_args.args[0] == env.ui_row.id


@pytest.mark.asyncio
async def test_refresh_without_a_cluster_runs_each_repository_unscoped(refresh_env):
    env = refresh_env
    env.snapshot_mock.return_value = None

    runs = await refresh_dataset_code_graph(env.dataset, env.user)

    assert [run.label for run in runs] == [None, None]
    for call in env.pipeline.await_args_list:
        assert _task_kwargs(call)["repo_scope"] is None
        assert _task_kwargs(call)["snapshot_dir"] is None


@pytest.mark.asyncio
async def test_refresh_applies_index_vectors_only_to_the_rows_this_call_stored(refresh_env):
    """index_vectors is this call's setting: the dataset's other repositories
    are rebuilt graph-only, never embedded (or key-checked) on another call's behalf."""
    env = refresh_env

    runs = await refresh_dataset_code_graph(
        env.dataset, env.user, known_repos=[(env.ui_row, env.ui)], index_vectors=True
    )

    assert [(run.label, run.index_vectors) for run in runs] == [("golf", False), ("ui", True)]
    golf_call, ui_call = env.pipeline.await_args_list
    assert _task_kwargs(golf_call)["graph_only"] is True
    assert golf_call.kwargs["skip_connection_test"] is True
    assert _task_kwargs(ui_call)["graph_only"] is False
    assert ui_call.kwargs["skip_connection_test"] is False


@pytest.mark.asyncio
async def test_refresh_of_a_large_dataset_builds_only_the_new_rows_inline(refresh_env, monkeypatch):
    """Past CLUSTER_INLINE_REBUILD_LIMIT existing repositories, remember() builds
    the new rows now and marks the rest for the next cognify(), as delete does."""
    env = refresh_env
    existing = [_row(env.golf.parent / f"svc{i}") for i in range(6)]
    monkeypatch.setattr(
        cluster_module, "dataset_code_repo_rows", AsyncMock(return_value=existing + [env.ui_row])
    )
    reset = AsyncMock()
    publish_module = importlib.import_module("cognee.modules.data.methods.publish_updated_data")
    monkeypatch.setattr(publish_module, "reset_data_pipeline_status", reset)
    env.snapshot_mock.return_value = None  # one new repository: no cluster to snapshot

    runs = await refresh_dataset_code_graph(
        env.dataset, env.user, known_repos=[(env.ui_row, env.ui)]
    )

    assert env.snapshot_mock.await_args.args[1] == [(None, env.ui)]
    assert [run.data for run in runs] == [env.ui_row]
    assert [call.kwargs["data"] for call in env.pipeline.await_args_list] == [[env.ui_row]]
    assert sorted(call.args[0] for call in reset.await_args_list) == sorted(r.id for r in existing)
    assert all(call.args[1] == env.dataset.id for call in reset.await_args_list)


@pytest.mark.asyncio
async def test_refresh_within_the_limit_rebuilds_every_repository(refresh_env, monkeypatch):
    env = refresh_env
    reset = AsyncMock()
    publish_module = importlib.import_module("cognee.modules.data.methods.publish_updated_data")
    monkeypatch.setattr(publish_module, "reset_data_pipeline_status", reset)

    await refresh_dataset_code_graph(env.dataset, env.user, known_repos=[(env.ui_row, env.ui)])

    assert env.snapshot_mock.await_args.args[1] == [(None, env.ui), (env.golf_row, env.golf)]
    reset.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_leaves_out_a_repository_whose_directory_is_gone(refresh_env, monkeypatch):
    """A stale row (its clone directory removed) is skipped with a warning, not
    run: one such row must not fail every later remember() into the dataset."""
    env = refresh_env
    gone_row = _row(env.golf.parent / "gone")
    monkeypatch.setattr(
        cluster_module, "dataset_code_repo_rows", AsyncMock(return_value=[gone_row, env.ui_row])
    )
    env.snapshot_mock.return_value = None  # one directory left: not a cluster

    runs = await refresh_dataset_code_graph(
        env.dataset, env.user, known_repos=[(env.ui_row, env.ui)]
    )

    assert [(run.data, run.error) for run in runs] == [(env.ui_row, None)]
    assert [call.kwargs["data"] for call in env.pipeline.await_args_list] == [[env.ui_row]]


@pytest.mark.asyncio
async def test_refresh_binds_planned_members_to_the_rows_stored_for_them(refresh_env):
    """plan_dataset_refresh runs before the rows exist: a member planned by
    directory is loaded under the row the caller stored for that directory."""
    env = refresh_env
    planned = DatasetCodeSnapshot(
        snapshot_dir=env.snapshot.snapshot_dir,
        members=[
            ClusterMember(data=env.golf_row, repo_path=env.golf, label="golf"),
            ClusterMember(data=None, repo_path=env.ui, label="ui"),
        ],
    )
    plan = cluster_module.RefreshPlan(snapshot=planned, existing=[(env.golf_row, env.golf)])

    runs = await refresh_dataset_code_graph(
        env.dataset, env.user, known_repos=[(env.ui_row, env.ui)], plan=plan
    )

    env.snapshot_mock.assert_not_awaited()  # the plan's snapshot is used, none is taken
    assert [(run.label, run.data) for run in runs] == [("golf", env.golf_row), ("ui", env.ui_row)]


@pytest.fixture
def delete_env(monkeypatch, refresh_env):
    env = refresh_env
    env.invalidated = []
    monkeypatch.setattr(
        code_retriever_module,
        "invalidate_code_graph_snapshot_cache",
        lambda dataset_id=None: env.invalidated.append(dataset_id),
    )
    env.reset = AsyncMock()
    publish_module = importlib.import_module("cognee.modules.data.methods.publish_updated_data")
    monkeypatch.setattr(publish_module, "reset_data_pipeline_status", env.reset)
    return env


@pytest.mark.asyncio
async def test_delete_marks_the_remaining_repositories_for_the_next_cognify(delete_env):
    """A delete never runs enola: the survivors lose their stamps instead."""
    env = delete_env

    await mark_dataset_code_repos_for_rebuild(env.dataset)

    env.snapshot_mock.assert_not_awaited()
    env.pipeline.assert_not_awaited()
    assert env.invalidated == [env.dataset.id]
    assert [call.args[:2] for call in env.reset.await_args_list] == [
        (env.golf_row.id, env.dataset.id),
        (env.ui_row.id, env.dataset.id),
    ]
    assert {call.kwargs["pipeline_names"] for call in env.reset.await_args_list} == {
        ("cognify_pipeline", "code_graph_pipeline")
    }


@pytest.mark.asyncio
async def test_delete_marking_never_raises(delete_env):
    env = delete_env
    env.reset.side_effect = RuntimeError("relational db away")

    await mark_dataset_code_repos_for_rebuild(env.dataset)

    assert env.invalidated == [env.dataset.id]


# --- the cognify CODE_REPO route ----------------------------------------------


@pytest.fixture
def route_env(monkeypatch, refresh_env):
    env = refresh_env
    cluster_module._cluster_runs.clear()
    # One driver loads a member: its extract, node and edge steps are one call.
    env.load = env.extract = env.edges = AsyncMock()
    monkeypatch.setattr(extract_module, "load_code_graph", env.load)
    return env


@pytest.mark.asyncio
async def test_route_loads_every_member_under_its_own_row_once_per_run(route_env):
    env = route_env
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    assert await load_dataset_cluster(ctx) is True
    # The dataset's second row reaches the route in the same pipeline run:
    # the cluster is already loaded, so it neither snapshots nor loads again.
    assert await load_dataset_cluster(ctx) is True

    env.snapshot_mock.assert_awaited_once()
    assert [call.kwargs["repo_scope"] for call in env.extract.await_args_list] == ["golf", "ui"]
    assert [call.kwargs["ctx"].data_item for call in env.load.await_args_list] == [
        env.golf_row,
        env.ui_row,
    ]
    assert [call.kwargs["ctx"].data_item for call in env.edges.await_args_list] == [
        env.golf_row,
        env.ui_row,
    ]
    # Once loaded, the run keeps its verdict (and never the snapshot).
    run = cluster_module._cluster_runs[str(env.dataset.id)]
    assert (run.done, run.is_cluster) == (True, True)


@pytest.mark.asyncio
async def test_route_snapshots_again_for_a_new_pipeline_run(route_env):
    env = route_env
    first = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )
    second = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    assert await load_dataset_cluster(first) is True
    assert await load_dataset_cluster(second) is True

    assert env.snapshot_mock.await_count == 2
    # One entry per dataset, whatever the number of runs.
    assert list(cluster_module._cluster_runs) == [str(env.dataset.id)]


@pytest.mark.asyncio
async def test_route_does_not_load_again_once_a_member_load_failed_in_the_run(route_env):
    """A failed member load is the run's verdict, like an enola failure: the
    dataset's other rows in the run get the same error instead of reloading."""
    env = route_env
    env.edges.side_effect = RuntimeError("graph write failed")
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    with pytest.raises(RuntimeError, match="graph write failed"):
        await load_dataset_cluster(ctx)
    with pytest.raises(RuntimeError, match="graph write failed"):
        await load_dataset_cluster(ctx)

    env.snapshot_mock.assert_awaited_once()
    assert [call.kwargs["repo_scope"] for call in env.extract.await_args_list] == ["golf"]


@pytest.mark.asyncio
async def test_route_does_not_run_enola_again_once_it_failed_in_the_run(route_env):
    """An enola failure on the cluster is the run's verdict: the dataset's other
    rows in the same run get the same error instead of another enola run each."""
    env = route_env
    env.snapshot_mock.side_effect = RuntimeError("enola exited with code 1")
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    with pytest.raises(RuntimeError, match="exited with code 1"):
        await load_dataset_cluster(ctx)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        await load_dataset_cluster(ctx)

    env.snapshot_mock.assert_awaited_once()
    env.extract.assert_not_awaited()
    # A new pipeline run of the dataset tries again.
    env.snapshot_mock.side_effect = None
    later = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )
    assert await load_dataset_cluster(later) is True
    assert env.snapshot_mock.await_count == 2


@pytest.mark.asyncio
async def test_cluster_load_parses_the_snapshot_once_for_all_members(monkeypatch, tmp_path):
    """One parse of facts.jsonl per cluster load, shared by every member's
    extract and edge tasks, instead of one per task per member."""
    cluster_module._cluster_runs.clear()
    golf, ui = _repos(tmp_path, "golf", "ui")
    snapshot_dir = _write_snapshot(tmp_path, members=[("golf", golf), ("ui", ui)])
    golf_row, ui_row = _row(golf), _row(ui)
    monkeypatch.setattr(cluster_module, "run_enola_cluster", AsyncMock(return_value=snapshot_dir))
    monkeypatch.setattr(
        cluster_module, "dataset_code_repo_rows", AsyncMock(return_value=[golf_row, ui_row])
    )
    storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
    monkeypatch.setattr(storage_module, "add_data_points", AsyncMock())
    graph_methods = importlib.import_module("cognee.modules.graph.methods")
    monkeypatch.setattr(graph_methods, "upsert_edges", AsyncMock())
    engine = _mock_engine(monkeypatch)
    enola_module = importlib.import_module("cognee.tasks.code_graph.enola")
    real_parse, parses = enola_module.parse_enola_snapshot, []

    def counting_parse(directory):
        parses.append(str(directory))
        return real_parse(directory)

    monkeypatch.setattr(cluster_module, "parse_enola_snapshot", counting_parse)
    monkeypatch.setattr(extract_module, "parse_enola_snapshot", counting_parse)
    ctx = PipelineContext(
        user=SimpleNamespace(id=uuid4(), tenant_id=uuid4()),
        data_item=ui_row,
        dataset=SimpleNamespace(id=uuid4()),
        pipeline_run_id=uuid4(),
    )

    assert await load_dataset_cluster(ctx) is True

    assert parses == [str(snapshot_dir)]
    # Both members were loaded from that one parse: each repository node was stamped.
    stamped = {
        node.name
        for call in engine.add_nodes.await_args_list
        for node in call.args[0]
        if isinstance(node, CodeRepository)
    }
    assert stamped == {"golf", "ui"}


@pytest.mark.asyncio
async def test_route_leaves_a_single_repository_to_the_caller(route_env):
    env = route_env
    env.snapshot_mock.return_value = None
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    assert await load_dataset_cluster(ctx) is False
    # The verdict is remembered for the run, so the next row does not snapshot again.
    assert await load_dataset_cluster(ctx) is False
    env.snapshot_mock.assert_awaited_once()
    assert await load_dataset_cluster(None) is False


@pytest.mark.asyncio
@pytest.mark.parametrize("index_vectors", [False, True])
async def test_route_embeds_every_member_only_with_index_vectors(route_env, index_vectors):
    env = route_env
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    assert await load_dataset_cluster(ctx, index_vectors=index_vectors) is True

    assert [call.kwargs["graph_only"] for call in env.load.await_args_list] == [
        not index_vectors,
        not index_vectors,
    ]


def _stamped_row(repo_path, dataset_id):
    row = _row(repo_path)
    row.pipeline_status = {
        "cognify_pipeline": {str(dataset_id): DataItemStatus.DATA_ITEM_PROCESSING_COMPLETED}
    }
    return row


@pytest.fixture
def large_dataset(route_env, monkeypatch):
    """A dataset of more other repositories than a scoped run rebuilds inline."""
    env = route_env
    env.others = [
        _stamped_row(env.golf.parent / f"svc{i}", env.dataset.id)
        for i in range(cluster_module.CLUSTER_INLINE_REBUILD_LIMIT + 1)
    ]
    monkeypatch.setattr(
        cluster_module, "dataset_code_repo_rows", AsyncMock(return_value=env.others + [env.ui_row])
    )
    env.reset = AsyncMock()
    publish_module = importlib.import_module("cognee.modules.data.methods.publish_updated_data")
    monkeypatch.setattr(publish_module, "reset_data_pipeline_status", env.reset)
    return env


def _scoped_ctx(env, rows):
    return PipelineContext(
        user=env.user,
        data_item=rows[0],
        dataset=env.dataset,
        pipeline_run_id=uuid4(),
        extras={cluster_module.SCOPED_DATA_IDS: [str(row.id) for row in rows]},
    )


@pytest.mark.asyncio
async def test_a_scoped_run_in_a_large_dataset_extracts_only_its_own_rows(large_dataset):
    """Past CLUSTER_INLINE_REBUILD_LIMIT other repositories, cognify(data_ids=...)
    builds its rows now and leaves the rest to the next cognify() of the dataset."""
    env = large_dataset
    env.snapshot_mock.return_value = None  # one selected repository: no cluster to snapshot
    ctx = _scoped_ctx(env, [env.ui_row])

    assert await load_dataset_cluster(ctx) is False

    assert env.snapshot_mock.await_args.args[1] == [(env.ui_row, env.ui)]
    env.load.assert_not_awaited()
    # Nothing is marked yet: the caller still has to build the repository.
    env.reset.assert_not_awaited()

    await mark_deferred_code_repos(ctx)

    assert sorted(call.args[0] for call in env.reset.await_args_list) == sorted(
        row.id for row in env.others
    )
    assert all(call.args[1] == env.dataset.id for call in env.reset.await_args_list)
    # Once per run: the run's later rows mark nothing again.
    await mark_deferred_code_repos(ctx)
    assert env.reset.await_count == len(env.others)


@pytest.mark.asyncio
async def test_a_scoped_cluster_marks_the_rest_once_its_members_are_loaded(large_dataset):
    env = large_dataset  # the snapshot holds two selected repositories: a cluster

    assert await load_dataset_cluster(_scoped_ctx(env, [env.golf_row, env.ui_row])) is True

    assert env.load.await_count == 2
    assert env.reset.await_count == len(env.others)


@pytest.mark.asyncio
async def test_a_scoped_run_that_fails_leaves_the_other_repositories_stamped(large_dataset):
    """A run that built nothing gives the others nothing to catch up with, and its
    rollback would not restore their stamps."""
    env = large_dataset
    env.snapshot_mock.side_effect = RuntimeError("enola failed")
    ctx = _scoped_ctx(env, [env.golf_row, env.ui_row])

    with pytest.raises(RuntimeError, match="enola failed"):
        await load_dataset_cluster(ctx)

    env.reset.assert_not_awaited()

    # A member whose load fails after the snapshot leaves them stamped too.
    env.snapshot_mock.side_effect = None
    env.load.side_effect = RuntimeError("graph write failed")
    with pytest.raises(RuntimeError, match="graph write failed"):
        await load_dataset_cluster(_scoped_ctx(env, [env.golf_row, env.ui_row]))

    env.reset.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("build_fails", [False, True])
async def test_the_route_marks_the_rest_only_after_its_repository_is_built(
    large_dataset, monkeypatch, build_fails
):
    """The usual scoped run builds one repository on its own, after the cluster
    check: the others are marked when that build succeeded, and left alone when
    it failed."""
    from contextlib import asynccontextmanager
    from io import StringIO

    code_repo_module = importlib.import_module("cognee.tasks.code_graph.code_repo")
    open_data_file_module = importlib.import_module(
        "cognee.infrastructure.files.utils.open_data_file"
    )
    env = large_dataset
    env.snapshot_mock.return_value = None
    env.ui_row.raw_data_location = "manifest.json"

    @asynccontextmanager
    async def open_manifest(*_args, **_kwargs):
        yield StringIO(json.dumps({"repo_path": str(env.ui)}))

    monkeypatch.setattr(open_data_file_module, "open_data_file", open_manifest)
    if build_fails:
        env.load.side_effect = RuntimeError("enola failed")
    ctx = _scoped_ctx(env, [env.ui_row])

    if build_fails:
        with pytest.raises(RuntimeError, match="enola failed"):
            await code_repo_module.extract_code_repo_graph([env.ui_row], ctx=ctx)
        env.reset.assert_not_awaited()
    else:
        await code_repo_module.extract_code_repo_graph([env.ui_row], ctx=ctx)
        assert env.reset.await_count == len(env.others)
    env.load.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_scoped_run_does_not_mark_rows_that_are_marked_already(large_dataset):
    env = large_dataset
    env.snapshot_mock.return_value = None
    for row in env.others[1:]:
        row.pipeline_status = {}
    ctx = _scoped_ctx(env, [env.ui_row])

    await load_dataset_cluster(ctx)
    await mark_deferred_code_repos(ctx)

    assert [call.args[0] for call in env.reset.await_args_list] == [env.others[0].id]


@pytest.mark.asyncio
async def test_a_scoped_run_within_the_limit_rebuilds_every_repository(route_env):
    env = route_env

    assert await load_dataset_cluster(_scoped_ctx(env, [env.ui_row])) is True

    assert {row.id for row, _path in env.snapshot_mock.await_args.args[1]} == {
        env.golf_row.id,
        env.ui_row.id,
    }


@pytest.mark.asyncio
async def test_a_cognify_of_the_whole_dataset_rebuilds_every_repository(large_dataset):
    env = large_dataset
    env.snapshot_mock.return_value = None
    ctx = PipelineContext(
        user=env.user, data_item=env.ui_row, dataset=env.dataset, pipeline_run_id=uuid4()
    )

    await load_dataset_cluster(ctx)

    assert len(env.snapshot_mock.await_args.args[1]) == len(env.others) + 1
    env.reset.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_adapter_without_the_lookups_fails_before_the_cluster_enola_run(
    monkeypatch, tmp_path
):
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

    class NoLookups(GraphDBInterface):
        pass

    NoLookups.__abstractmethods__ = frozenset()
    engine = NoLookups()
    monkeypatch.setattr(graph_engine_module, "create_graph_engine", lambda **config: engine)
    handle = graph_engine_module._GraphEngineHandle({})
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=handle))
    run_cluster = AsyncMock()
    monkeypatch.setattr(cluster_module, "run_enola_cluster", run_cluster)
    golf, ui = _repos(tmp_path, "golf", "ui")

    with pytest.raises(NotImplementedError, match="get_node_ids_by_property"):
        await snapshot_dataset_code_repos(DATASET_ID, [(_row(golf), golf), (_row(ui), ui)])
    run_cluster.assert_not_awaited()
