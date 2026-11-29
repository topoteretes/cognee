"""Revision records: what a code graph load stores about the change it made.

The record building (``history.py``) on its own, then a load over a hand-built
graph: which loads record a revision, and that a fact's identity across them
is its enola id, never cognee's node id.
"""

import importlib
import json
from unittest.mock import AsyncMock

import pytest

from cognee.tasks.code_graph.extract_code_graph import (
    CODE_GRAPH_MAPPING_VERSION,
    fact_node_id,
    load_code_graph,
)
from cognee.tasks.code_graph.history import (
    REVISION_EDGE,
    LoadChanges,
    RemovedFact,
    assemble_changes,
    build_revision,
    changed_aspects,
    fact_signature,
    receipt_git,
)
from cognee.tasks.code_graph.models import CodeRevision
from cognee.tests.utils.graph_lookups import lookups_through_get_graph_data

graph_engine_module = importlib.import_module(
    "cognee.infrastructure.databases.graph.get_graph_engine"
)
code_retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")
storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")

REPO = "shop"
A, B, C, D = ("a" * 32, "b" * 32, "c" * 32, "d" * 32)


def _ref(name, file="app/x.py", kind="symbol", repo=REPO):
    return (repo, kind, name, file)


def _removed(node_id, enola_id, name, props=None, **ref):
    return RemovedFact(node_id, enola_id, _ref(name, **ref), fact_signature(props or {}))


# --- the record, built from what a load did ----------------------------------------


def test_a_moved_line_is_no_change_and_a_new_body_is():
    before = {"body_hash": "one", "cyclomatic": 1}

    assert fact_signature(before) == fact_signature(dict(before))
    assert changed_aspects(fact_signature(before), fact_signature(before)) == []
    assert changed_aspects(
        fact_signature(before), fact_signature({**before, "body_hash": "two"})
    ) == ["body"]
    assert changed_aspects(fact_signature(before), fact_signature({**before, "cyclomatic": 2})) == [
        "props"
    ]
    # inner_hash and decl_hash follow the body: they are no property of their own.
    assert (
        changed_aspects(
            fact_signature(before), fact_signature({**before, "inner_hash": "x", "decl_hash": "y"})
        )
        == []
    )


def _assemble(load, removed=(), edges_added=(), edges_removed=(), scope=None, tracked=(REPO,)):
    current_ids = {"n-a": A, "n-b": B, "n-c": C}
    current_refs = {A: _ref("app.a"), B: _ref("app.b"), C: _ref("app.c")}
    return assemble_changes(
        tracked, scope, load, current_ids, current_refs, removed, edges_added, edges_removed
    )


def test_a_fact_under_a_new_node_id_with_its_enola_id_is_not_removed_and_added():
    """A changed mapping gives every node a new id: by enola id nothing happened."""
    load = LoadChanges(previous={REPO: "sha256:old"})
    load.added = {A: fact_signature({"body_hash": "one"}), B: fact_signature({"body_hash": "b"})}
    removed = [
        _removed("old-a", A, "app.a", {"body_hash": "one"}),
        _removed("old-b", B, "app.b", {"body_hash": "changed"}),
    ]

    change = _assemble(
        load,
        removed,
        edges_added=[("n-a", "n-b", "calls")],
        edges_removed=[("old-a", "old-b", "calls")],
    )[REPO]

    assert (change.added, change.removed, change.moved) == ({}, {}, [])
    assert change.changed == {B: ["body"]}
    assert (change.edges_added, change.edges_removed) == (set(), set())


def test_a_symbol_that_left_and_arrived_with_one_body_and_name_is_moved():
    load = LoadChanges(previous={REPO: "sha256:old"})
    load.added = {
        A: fact_signature({"body_hash": "same"}),
        B: fact_signature({"body_hash": "other"}),
    }
    refs_moved_from = _removed("old", D, "pkg/old.a", {"body_hash": "same"}, file="pkg/old.py")

    change = assemble_changes(
        [REPO],
        None,
        load,
        {"n-a": A, "n-b": B},
        {A: _ref("pkg/new.a", "pkg/new.py"), B: _ref("pkg/new.b", "pkg/new.py")},
        [refs_moved_from],
        [],
        [],
    )[REPO]

    assert change.moved == [(D, A)]
    assert (sorted(change.added), change.removed) == ([B], {})
    record = change.record()
    assert record["moved"] == [[D, A]]
    assert record["facts"][D] == [REPO, "symbol", "pkg/old.a", "pkg/old.py"]
    assert change.summary()["by_kind"] == {"symbol": {"added": 1, "moved": 1}}


def test_two_candidates_for_one_body_are_not_paired():
    load = LoadChanges(previous={REPO: "sha256:old"})
    load.added = {
        A: fact_signature({"body_hash": "same"}),
        B: fact_signature({"body_hash": "same"}),
    }

    change = assemble_changes(
        [REPO],
        None,
        load,
        {"n-a": A, "n-b": B},
        {A: _ref("one.run", "one.py"), B: _ref("two.run", "two.py")},
        [_removed("old", D, "old.run", {"body_hash": "same"}, file="old.py")],
        [],
        [],
    )[REPO]

    assert change.moved == []
    assert (sorted(change.added), sorted(change.removed)) == ([A, B], [D])


def test_edges_are_named_by_enola_id_and_one_without_an_id_is_left_out():
    load = LoadChanges(previous={REPO: "sha256:old"})
    removed = [
        _removed("old-d", D, "app.d"),
        _removed("old-insight", None, "Cycle", kind="insight"),
    ]

    change = _assemble(
        load,
        removed,
        edges_added=[("n-a", "n-b", "calls"), ("insight", "n-a", "evidences")],
        edges_removed=[("n-a", "old-d", "calls"), ("old-insight", "n-a", "evidences")],
    )[REPO]

    assert change.edges_added == {(A, "calls", B)}
    assert change.edges_removed == {(A, "calls", D)}
    assert change.findings_removed == {"Cycle"}
    summary = change.summary()
    assert summary["edges_by_relation"] == {"calls": {"added": 1, "removed": 1}}
    assert (summary["facts_removed"], summary["findings_removed"]) == (1, 1)
    # Every id a list names is in ``facts``, an edge's far end included.
    assert sorted(change.record()["facts"]) == [A, B, D]


def test_only_a_repository_with_a_stamped_snapshot_is_tracked():
    load = LoadChanges(previous={REPO: None, "other": "sha256:old"})

    class Point:
        def __init__(self, repo, enola_id, kind="symbol", name="n"):
            self.repo, self.enola_id, self.kind, self.name = repo, enola_id, kind, name
            self.fact_properties = {}

    load.note_added(Point(REPO, A))
    load.note_added(Point("other", B))
    load.note_added(Point("other", None, kind="insight", name="Cycle"))
    load.note_added(Point("other", None, kind="flow"))
    load.note_updated(Point("other", C), {"body_hash": "old"})
    load.note_updated(Point("other", D), {})

    assert sorted(load.added) == [B]
    assert load.findings_added == {("other", "Cycle")}
    assert load.untracked_added == {"other": 1}
    # D's enola properties are what they were: a changed fact_hash alone is no change.
    assert load.changed == {C: ["body"]}


def test_a_cluster_member_owns_what_its_load_did():
    """A scoped load's record takes an edge whose source is another member's."""
    load = LoadChanges(previous={"web": "sha256:old"})

    changes = assemble_changes(
        ["web"],
        "web",
        load,
        {"n-a": A, "n-b": B},
        {A: _ref("api.serve", repo="api"), B: _ref("web.call", repo="web")},
        [],
        [("n-a", "n-b", "reaches_route")],
        [],
    )

    assert changes["web"].edges_added == {(A, "reaches_route", B)}


def test_git_comes_from_the_members_entry_of_a_cluster_receipt():
    single = {"git": {"commit": "abc", "ref": "main", "dirty": True}}
    cluster = {
        "members": [
            {"repo": "api", "git": {"commit": "111", "ref": "main", "dirty": False}},
            {"repo": "web", "git": {"commit": "222", "ref": "dev", "dirty": False}},
        ]
    }

    assert receipt_git(single, REPO)["commit"] == "abc"
    assert receipt_git(cluster, "web") == {"commit": "222", "ref": "dev", "dirty": False}
    assert receipt_git(cluster, "missing") == {}
    assert receipt_git(None, REPO) == {}


def test_a_baseline_record_holds_counts_and_no_change_list():
    record = build_revision(
        fact_node_id(REPO, "revision", "x"),
        REPO,
        "sha256:new",
        None,
        "2026-01-01T00:00:00+00:00",
        CODE_GRAPH_MAPPING_VERSION,
        {"enola_version": "0.5.4", "git": {"commit": "abc", "ref": "main", "dirty": False}},
        None,
        {"symbol": 3, "module": 1},
    )

    assert (record.baseline, record.changes) == (True, {})
    assert record.summary == {"facts": 4, "by_kind": {"module": 1, "symbol": 3}}
    assert (record.git_commit, record.git_ref, record.git_dirty) == ("abc", "main", False)
    assert (record.enola_version, record.previous_snapshot_id) == ("0.5.4", None)


# --- a load over a hand-built graph ---------------------------------------------------


def _fact(name, enola_id, file="app/api.py", relations=(), **props):
    return {
        "kind": "symbol",
        "name": name,
        "file": file,
        "repo": REPO,
        "id": enola_id,
        "props": props,
        "relations": list(relations),
    }


def _calls(target, target_id):
    return {"kind": "calls", "target": target, "target_id": target_id}


def _stored(fact, node_id=None, **overrides):
    """The graph node a load of ``fact`` wrote (under ``node_id``, when a mapping differed)."""
    node_id = node_id or str(fact_node_id(REPO, "symbol", fact["name"], fact["file"]))
    return (
        node_id,
        {
            "type": "CodeSymbol",
            "kind": "symbol",
            "name": fact["name"],
            "repo": REPO,
            "file_path": fact["file"],
            "enola_id": fact["id"],
            "fact_properties": json.dumps(fact["props"]),
            "fact_hash": "sha256:written-by-another-mapping",
            **overrides,
        },
    )


REPO_NODE_ID = str(fact_node_id(REPO, "repository", REPO))
HANDLER = _fact("app/api.handler", A, relations=[_calls("app/db.query", B)], body_hash="h1")
QUERY = _fact("app/db.query", B, file="app/db.py", body_hash="q1")
OLD = _fact("app/db.legacy", C, file="app/db.py", body_hash="l1")


async def _load(tmp_path, monkeypatch, facts, nodes, edges=(), snapshot_id="sha256:new", **kwargs):
    """Load ``facts`` over the graph ``nodes``/``edges``; return the revision records written."""
    (tmp_path / "facts.jsonl").write_text("\n".join(json.dumps(fact) for fact in facts) + "\n")
    receipt = {
        "snapshot_id": snapshot_id,
        "enola_version": "0.5.4",
        "git": {"commit": "c0ffee", "ref": "main", "dirty": False},
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    engine = AsyncMock()
    engine.get_graph_data.return_value = (list(nodes), list(edges))
    lookups_through_get_graph_data(engine)
    engine.get_node.return_value = None
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))
    monkeypatch.setattr(
        code_retriever_module, "invalidate_code_graph_snapshot_cache", lambda **kwargs: None
    )
    write = AsyncMock()
    monkeypatch.setattr(storage_module, "add_data_points", write)

    await load_code_graph(repo_path=f"/repos/{REPO}", snapshot_dir=tmp_path, **kwargs)

    calls = [call for call in write.await_args_list if "custom_edges" in call.kwargs]
    assert len(calls) <= 1
    return calls[0] if calls else None


def _repository(snapshot_id):
    return (
        REPO_NODE_ID,
        {"type": "CodeRepository", "name": REPO, "last_snapshot_id": snapshot_id},
    )


@pytest.mark.asyncio
async def test_the_first_load_records_a_baseline_linked_to_the_repository(tmp_path, monkeypatch):
    call = await _load(tmp_path, monkeypatch, [HANDLER, QUERY], nodes=[])

    (record,) = call.args[0]
    assert isinstance(record, CodeRevision)
    assert (record.repo, record.snapshot_id, record.previous_snapshot_id) == (
        REPO,
        "sha256:new",
        None,
    )
    assert (record.baseline, record.changes) == (True, {})
    assert record.summary == {"facts": 2, "by_kind": {"symbol": 2}}
    assert (record.git_commit, record.enola_version) == ("c0ffee", "0.5.4")
    assert record.mapping_version == CODE_GRAPH_MAPPING_VERSION
    assert call.kwargs["custom_edges"] == [(str(record.id), REPO_NODE_ID, REVISION_EDGE, {})]


@pytest.mark.asyncio
async def test_a_changed_tree_records_what_was_added_removed_and_changed(tmp_path, monkeypatch):
    """Over a graph holding handler (another body) and legacy: query is new, legacy gone."""
    handler_id, legacy_id = _stored(HANDLER)[0], _stored(OLD)[0]
    nodes = [
        _repository("sha256:old"),
        _stored({**HANDLER, "props": {"body_hash": "h0"}}),
        _stored(OLD),
    ]
    edges = [(handler_id, legacy_id, "calls", {})]

    call = await _load(tmp_path, monkeypatch, [HANDLER, QUERY], nodes, edges)

    (record,) = call.args[0]
    assert (record.baseline, record.previous_snapshot_id) == (False, "sha256:old")
    changes = record.changes
    assert (changes["added"], changes["removed"], changes["changed"]) == (
        [B],
        [C],
        {A: ["body"]},
    )
    assert changes["edges_added"] == [[A, "calls", B]]
    # The edge into the removed node went with it, and is listed.
    assert changes["edges_removed"] == [[A, "calls", C]]
    assert changes["facts"][C] == [REPO, "symbol", "app/db.legacy", "app/db.py"]
    assert record.summary["by_kind"] == {"symbol": {"added": 1, "changed": 1, "removed": 1}}


@pytest.mark.asyncio
async def test_a_reload_of_the_snapshot_the_graph_holds_records_nothing(tmp_path, monkeypatch):
    """A mapping version bump reloads an unchanged snapshot: no revision."""
    nodes = [
        _repository("sha256:new"),
        _stored(HANDLER, node_id="node-of-an-older-mapping"),
        _stored(QUERY, node_id="another-old-node"),
    ]

    assert await _load(tmp_path, monkeypatch, [HANDLER, QUERY], nodes) is None


@pytest.mark.asyncio
async def test_a_new_snapshot_remapped_under_new_node_ids_records_only_what_changed(
    tmp_path, monkeypatch
):
    """Every node id differs (another mapping), the enola ids do not: one fact changed."""
    nodes = [
        _repository("sha256:old"),
        _stored({**HANDLER, "props": {"body_hash": "h0"}}, node_id="old-handler"),
        _stored(QUERY, node_id="old-query"),
    ]
    edges = [("old-handler", "old-query", "calls", {})]

    call = await _load(tmp_path, monkeypatch, [HANDLER, QUERY], nodes, edges)

    (record,) = call.args[0]
    changes = record.changes
    assert (changes["added"], changes["removed"], changes["moved"]) == ([], [], [])
    assert changes["changed"] == {A: ["body"]}
    assert (changes["edges_added"], changes["edges_removed"]) == ([], [])


@pytest.mark.asyncio
async def test_a_new_snapshot_that_changed_nothing_recorded_records_nothing(tmp_path, monkeypatch):
    """Only a line moved: the snapshot id is new, the enola properties are not."""
    nodes = [_repository("sha256:old"), _stored(HANDLER), _stored(QUERY)]
    edges = [(_stored(HANDLER)[0], _stored(QUERY)[0], "calls", {})]

    moved_down = [{**HANDLER, "line": 40}, QUERY]
    assert await _load(tmp_path, monkeypatch, moved_down, nodes, edges) is None


@pytest.mark.asyncio
async def test_a_repository_whose_last_load_did_not_complete_records_a_baseline(
    tmp_path, monkeypatch
):
    """An unstamped repository node: what the interrupted load wrote cannot be told apart."""
    nodes = [_repository(None), _stored(HANDLER)]

    call = await _load(tmp_path, monkeypatch, [HANDLER, QUERY], nodes)

    (record,) = call.args[0]
    assert (record.baseline, record.previous_snapshot_id, record.changes) == (True, None, {})


@pytest.mark.asyncio
async def test_a_cluster_member_sweeps_and_records_its_own_repository_only(tmp_path, monkeypatch):
    """Another member's stale node is left to that member's load, and to its record."""
    from cognee.tasks.code_graph.enola import ParsedSnapshot
    from cognee.tasks.code_graph.extract_code_graph import build_code_graph_edges

    other = {**_fact("web/app.render", D, file="web/app.ts"), "repo": "web"}
    facts = [HANDLER, QUERY, other]
    stale_here, stale_there = _stored(OLD), _stored(OLD, node_id="web-stale", repo="web")
    nodes = [
        _repository("sha256:old"),
        _stored(HANDLER),
        _stored(QUERY),
        stale_here,
        stale_there,
    ]
    engine = AsyncMock()
    engine.get_graph_data.return_value = (nodes, [])
    lookups_through_get_graph_data(engine)
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))
    monkeypatch.setattr(
        code_retriever_module, "invalidate_code_graph_snapshot_cache", lambda **kwargs: None
    )
    write = AsyncMock()
    monkeypatch.setattr(storage_module, "add_data_points", write)
    receipt = {
        "snapshot_id": "sha256:cluster",
        "members": [{"repo": REPO, "git": {"commit": "111", "ref": "main", "dirty": False}}],
    }
    edges, _skipped = build_code_graph_edges(facts, f"/repos/{REPO}")

    await load_code_graph(
        repo_path=f"/repos/{REPO}",
        repo_scope=REPO,
        snapshot=ParsedSnapshot(snapshot_dir=tmp_path, facts=facts, receipt=receipt, edges=edges),
    )

    deleted = [node_id for call in engine.delete_nodes.await_args_list for node_id in call.args[0]]
    assert deleted == [stale_here[0]]
    (record,) = next(
        call.args[0] for call in write.await_args_list if "custom_edges" in call.kwargs
    )
    assert (record.repo, record.git_commit) == (REPO, "111")
    assert record.changes["removed"] == [C]
    assert record.changes["edges_added"] == [[A, "calls", B]]


@pytest.mark.asyncio
async def test_in_a_real_graph_an_interrupted_load_is_followed_by_a_baseline(tmp_path, monkeypatch):
    """Three snapshots into Ladybug; the second load fails after its nodes are written."""
    from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter

    extract_module = importlib.import_module("cognee.tasks.code_graph.extract_code_graph")
    engine = LadybugAdapter(db_path=str(tmp_path / "graph.lbug"))
    monkeypatch.setattr(graph_engine_module, "get_graph_engine", AsyncMock(return_value=engine))

    async def load(name, facts):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "facts.jsonl").write_text("\n".join(json.dumps(fact) for fact in facts))
        (directory / "receipt.json").write_text(json.dumps({"snapshot_id": f"sha256:{name}"}))
        await load_code_graph(repo_path=f"/repos/{REPO}", snapshot_dir=directory)

    async def revisions():
        nodes, _edges = await engine.get_filtered_graph_data([{"type": ["CodeRevision"]}])
        records = sorted((props for _id, props in nodes), key=lambda props: props["indexed_at"])
        return [(record["snapshot_id"], record["baseline"]) for record in records]

    await load("one", [HANDLER])
    await load("two", [HANDLER, QUERY])
    assert await revisions() == [("sha256:one", True), ("sha256:two", False)]

    edge_step = extract_module.add_code_graph_edges
    monkeypatch.setattr(
        extract_module, "add_code_graph_edges", AsyncMock(side_effect=RuntimeError("stopped"))
    )
    with pytest.raises(RuntimeError):
        await load("three", [HANDLER, QUERY, OLD])
    monkeypatch.setattr(extract_module, "add_code_graph_edges", edge_step)
    assert len(await revisions()) == 2

    # The retry finds the nodes the failed load wrote and cannot tell them from
    # older ones: it records a baseline, not a change list that would miss them.
    (tmp_path / "three").rename(tmp_path / "three-failed")
    await load("three", [HANDLER, QUERY, OLD])
    assert await revisions() == [
        ("sha256:one", True),
        ("sha256:two", False),
        ("sha256:three", True),
    ]
