"""E2E test: code ingestion -> enola code graph -> SearchType.CODE (SDK-395).

Runs the REAL enola binary (the enola-cli wheel included with cognee) over
a small pinned repository that ships with the test suite, against the default
embedded databases (Ladybug graph + SQLite), with NO LLM or embedding
configuration. It covers what the unit tests in tests/unit/tasks/code_graph
mock away: the enola output contract, writing typed code nodes and dynamic
relation edges into a real graph store, reading them back through the CODE
retriever with dataset scoping, idempotent re-ingestion, and teardown.

Verifies:
- remember(content_type="code") ingests the repo and reports a completed run
- the graph holds ONLY the typed enola models (CodeRepository, CodeModule,
  CodeSymbol, ...) — no generic Node / Entity / DocumentChunk / TextSummary
- known files, symbols, modules, dependencies and typed relations
  (calls / imports / declares / part_of) are present, with resolved endpoints
- SearchType.CODE known-answer queries (query_facts, find_path,
  impact_analysis) through both search() and recall()
- re-ingesting the unchanged repo is a no-op (same node/edge counts, same
  snapshot id)
- every remembered repository is one Data row whose id the result carries, and
  forget(data_id=...) removes exactly that repository's graph (SDK-783)
- add(<project dir>) + cognify() routes the repo down the CODE_REPO route and
  produces the same typed graph
- the CODE `locate` operation returns the innermost symbols at file lines with
  enola's span and body hash, and tells a stamp that still exists from one gone
- analyze_code_repo("check") grades a new import in the working tree against
  HEAD, names the edge it adds and stores the verdict, which the CODE `review`
  operation returns, a reload of the graph keeps and forget(data_id=...) removes
- the CODE `test_plan` operation and `review`'s `where_to_look` answer for a
  change from the stored graph; analyze_code_repo("constraints_mine") and
  ("plan") store their answers, which `rule_proposals` and `rules_for_file`
  read back and forget(data_id=...) removes
- every index that changes a repository stores a revision record: the first is
  a baseline, a reload of a changed tree a record of what it added, which the
  CODE `history`, `revision`, two-revision `delta` and `blame` operations read
  back without enola and forget(data_id=...) removes
- forget(everything=True) leaves no datasets or graph state behind

The fixture lives in tests/test_data/code_repo_fixture and is COPIED before
ingestion because enola writes its .enola/ snapshot into the scanned tree.
"""

import asyncio
import hashlib
import importlib.metadata
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from uuid import UUID

import cognee
from cognee import SearchType
from cognee.api.v1.datasets.datasets import datasets
from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.modules.data.methods.get_dataset_processing_status import (
    get_dataset_processing_status,
)
from cognee.modules.retrieval.code_retriever import CODE_NODE_TYPES
from cognee.modules.users.methods import get_default_user
from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.extract_code_graph import fact_node_id
from cognee.tasks.code_graph.kept_snapshot import kept_snapshots_root

# The enola version cognee runs is the enola-cli wheel pinned in pyproject.toml;
# the known answers below are pinned to it.
ENOLA_PINNED_VERSION = importlib.metadata.version("enola-cli")

logger = get_logger()

TESTS_DIR = pathlib.Path(__file__).parent
FIXTURE_DIR = TESTS_DIR / "test_data" / "code_repo_fixture"

REMEMBER_DATASET = "code_graph_e2e_remember"
COGNIFY_DATASET = "code_graph_e2e_cognify"
ANALYSIS_DATASET = "code_graph_e2e_analysis"

# --- Known answers, pinned to the fixture + ENOLA_PINNED_VERSION ------------
# If enola is bumped and these change, update them deliberately. Last
# re-verified against enola 0.5.4: it emits the README as document/section
# symbols, an `extraction` coverage fact and the pyproject's declared package as
# `pkg:pypi/requests`. File-level import facts such as `main -> inventory.store`
# carry the imported file path as their target and no resolved module id. Since
# 0.5.4 the fixture gets no module-level `module-edge:` dependency fact either,
# so the module-to-module `imports` edge is the one cognee derives itself.

EXPECTED_MODULES = {".", "inventory"}

EXPECTED_SYMBOLS = {
    "main.main": "function",
    "inventory/pricing.line_total": "function",
    "inventory/pricing.compute_total": "function",
    "inventory/pricing.apply_discount": "function",
    "inventory/store.InventoryStore": "class",
    "inventory/store.InventoryStore.total": "method",
    "inventory/store.InventoryStore.discounted_total": "method",
}

EXPECTED_FILES = {"main.py", "inventory/pricing.py", "inventory/store.py"}

# A symbol whose file this is, per file — the "known files" check goes through
# the CodeSymbol.file_path field rather than a file node (enola has no such kind).
EXPECTED_DEPENDENCY_NAMES = {
    "inventory/store -> requests",
    "inventory/pricing -> math",
    "inventory/store -> inventory.pricing",
}

EXPECTED_CALLS = {
    ("inventory/pricing.apply_discount", "inventory/pricing.compute_total"),
    ("inventory/pricing.compute_total", "inventory/pricing.line_total"),
    ("inventory/store.InventoryStore.total", "inventory/pricing.compute_total"),
    ("inventory/store.InventoryStore.discounted_total", "inventory/pricing.apply_discount"),
    ("main.main", "inventory/store.InventoryStore.discounted_total"),
}

# main.main -> discounted_total -> apply_discount -> compute_total -> line_total
PATH_SOURCE = "main.main"
PATH_TARGET = "inventory/pricing.line_total"
PATH_HOPS = 4

# Anything ingested by the standard (LLM) cognify pipeline or the DLT route
# would show up as one of these. Their presence means the code did NOT take the
# enola route, or the route emitted generic models.
FORBIDDEN_NODE_TYPES = {
    "Node",
    "Entity",
    "EntityType",
    "Document",
    "TextDocument",
    "CodeFileDocument",
    "DocumentChunk",
    "TextSummary",
    "CodeFile",
    "FunctionDefinition",
    "ClassDefinition",
    "CodePart",
}

# CodeRevision: the record each index that changes a repository leaves (history.py).
ALLOWED_NODE_TYPES = set(CODE_NODE_TYPES) | {"CodeRepository", "CodeRevision"}


# --- Helpers -----------------------------------------------------------------


def _copy_fixture(destination_root: str, name: str = FIXTURE_DIR.name) -> pathlib.Path:
    """Copy the pinned fixture; enola writes .enola/ into the tree it scans.

    The directory name is the repository name, which scopes the fact node ids:
    two copies under the same name would share one set of nodes.
    """
    target = pathlib.Path(destination_root) / name
    shutil.copytree(FIXTURE_DIR, target)
    return target


async def _graph_snapshot():
    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()
    # Ladybug fabricates self-referential edges for an edge-less graph; ignore them.
    edges = [edge for edge in edges if edge[0] != edge[1]]
    return {node_id: props for node_id, props in nodes}, edges


def _by_type(nodes: dict, node_type: str) -> dict:
    return {node_id: p for node_id, p in nodes.items() if p.get("type") == node_type}


def _named(nodes: dict) -> dict:
    """name -> properties, for the typed code nodes (names are unique per kind here)."""
    return {p.get("name"): p for p in nodes.values()}


def _assert_typed_code_graph(nodes: dict, edges: list, repo_name: str) -> None:
    """Structural + known-entity assertions shared by both ingestion routes."""
    assert nodes, "Graph is empty — the code graph pipeline stored nothing"

    # 1. Only the typed enola models, never generic/document nodes.
    types_present = {p.get("type") for p in nodes.values()}
    forbidden = types_present & FORBIDDEN_NODE_TYPES
    assert not forbidden, (
        f"Generic/document node types found in the code graph: {sorted(forbidden)}. "
        "The repository did not take the enola code-graph route or the route "
        "emitted untyped models."
    )
    unexpected = types_present - ALLOWED_NODE_TYPES
    assert not unexpected, f"Unexpected node types in code graph: {sorted(unexpected)}"

    # 2. Exactly one repository node, stamped with the snapshot identity.
    repositories = _by_type(nodes, "CodeRepository")
    assert len(repositories) == 1, (
        f"Expected exactly 1 CodeRepository node, got {len(repositories)}: "
        f"{[p.get('name') for p in repositories.values()]}"
    )
    repository = next(iter(repositories.values()))
    assert repository.get("name") == repo_name, (
        f"CodeRepository name {repository.get('name')!r} != {repo_name!r}"
    )
    assert repository.get("last_snapshot_id"), (
        "CodeRepository.last_snapshot_id was not stamped — add_code_graph_edges did not complete"
    )
    receipt = repository.get("last_receipt")
    if isinstance(receipt, str):
        receipt = json.loads(receipt)
    assert isinstance(receipt, dict) and receipt.get("format_version") == 1, (
        f"CodeRepository.last_receipt should carry the snapshot's receipt projection, got {receipt!r}"
    )
    assert receipt.get("enola_version") == ENOLA_PINNED_VERSION, (
        f"Graph was built by enola {receipt.get('enola_version')!r}, pinned {ENOLA_PINNED_VERSION!r}"
    )
    gaps = repository.get("last_relation_gaps")
    if isinstance(gaps, str):
        gaps = json.loads(gaps)
    assert isinstance(gaps, dict) and set(gaps) == {
        "unresolved",
        "ambiguous",
        "ambiguous_kept",
        "malformed",
    }, f"CodeRepository.last_relation_gaps should count the relations no fact was tied to: {gaps!r}"

    # 3. Known modules, symbols (with symbol_kind), files, dependencies.
    modules = {p.get("name") for p in _by_type(nodes, "CodeModule").values()}
    assert EXPECTED_MODULES <= modules, f"Missing CodeModule nodes: {EXPECTED_MODULES - modules}"

    symbols = _named(_by_type(nodes, "CodeSymbol"))
    missing_symbols = set(EXPECTED_SYMBOLS) - set(symbols)
    assert not missing_symbols, f"Missing CodeSymbol nodes: {sorted(missing_symbols)}"
    for name, expected_kind in EXPECTED_SYMBOLS.items():
        actual_kind = symbols[name].get("symbol_kind")
        assert actual_kind == expected_kind, (
            f"CodeSymbol {name!r}: symbol_kind {actual_kind!r} != {expected_kind!r}"
        )

    files = {p.get("file_path") for p in symbols.values()}
    assert EXPECTED_FILES <= files, (
        f"Known files missing from CodeSymbol.file_path: {EXPECTED_FILES - files}"
    )

    dependencies = {p.get("name") for p in _by_type(nodes, "ExternalDependency").values()}
    assert EXPECTED_DEPENDENCY_NAMES <= dependencies, (
        f"Missing ExternalDependency nodes: {EXPECTED_DEPENDENCY_NAMES - dependencies}"
    )

    # 4. Relations: every endpoint resolves to a node; known calls/declares/part_of exist.
    dangling = [e for e in edges if e[0] not in nodes or e[1] not in nodes]
    assert not dangling, (
        f"{len(dangling)} edge(s) reference nodes that do not exist: {dangling[:3]}"
    )

    name_of = {node_id: p.get("name") for node_id, p in nodes.items()}
    calls = {(name_of[s], name_of[t]) for s, t, rel, _ in edges if rel == "calls"}
    assert EXPECTED_CALLS <= calls, f"Missing 'calls' edges: {sorted(EXPECTED_CALLS - calls)}"

    declares = {(name_of[s], name_of[t]) for s, t, rel, _ in edges if rel == "declares"}
    assert ("inventory/pricing.line_total", "inventory") in declares, (
        "Missing 'declares' edge from inventory/pricing.line_total to module 'inventory'"
    )

    imports = {(name_of[s], name_of[t]) for s, t, rel, _ in edges if rel == "imports"}
    # main.py imports the package: the root module imports module `inventory`
    # (see the known-answers note).
    assert (".", "inventory") in imports, (
        f"Missing 'imports' edge from module '.' to module 'inventory'; "
        f"imports present: {sorted(imports)}"
    )

    repo_id = next(iter(repositories))
    part_of_targets = {t for s, t, rel, _ in edges if rel == "part_of"}
    assert repo_id in part_of_targets, "No 'part_of' edges point at the CodeRepository node"
    entities_without_repo = [
        name_of[node_id]
        for node_id, properties in nodes.items()
        if properties.get("type") in CODE_NODE_TYPES
        and not any(s == node_id and rel == "part_of" for s, _, rel, _ in edges)
    ]
    # Every index that changed the repository left a revision record, linked to it.
    revisions = _by_type(nodes, "CodeRevision")
    assert revisions, "The index left no revision record"
    revision_edges = {(s, t) for s, t, rel, _ in edges if rel == "revision_of"}
    assert {(revision_id, repo_id) for revision_id in revisions} <= revision_edges, (
        "A revision record is not linked to its repository by revision_of"
    )
    assert not entities_without_repo, (
        f"Code entities not linked to their repository via part_of: {entities_without_repo[:5]}"
    )


async def _assert_code_locate(dataset_name: str, repo_path: pathlib.Path) -> None:
    """Known-answer `locate`: the symbols at file lines as enola's stamps, and what
    became of stamps sent back."""
    repo = repo_path.name

    def stamped(name, line, end_line, body_hash, inner_hash):
        # enola's fact id: sha256 over (repo, kind, name, file), 32 hex characters.
        identity = f"{repo}\0symbol\0{name}\0inventory/store.py"
        return {
            "id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32],
            "repo": repo,
            "file": "inventory/store.py",
            "name": name,
            "kind": "method",
            "symbol_kind": "method",
            "line": line,
            "end_line": end_line,
            "body_hash": body_hash,
            "inner_hash": inner_hash,
            "decl_hash": None,
        }

    total = stamped(
        "inventory/store.InventoryStore.total", 15, 16, "db8386bb94180d82", "6d7f79413fe85c43"
    )
    discounted_total = stamped(
        "inventory/store.InventoryStore.discounted_total",
        18,
        19,
        "5a6ab3c2d0ed9639",
        "e7455b03c5c075e0",
    )
    # A stamp of an earlier cognee: no id, the symbol named by repo, file, name and kind.
    stamp = {key: total[key] for key in ("repo", "file", "name", "kind")}
    gone = {**stamp, "name": "inventory/store.InventoryStore.removed"}
    rewritten = {**total, "body_hash": "0000000000000000"}
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text="",
        datasets=[dataset_name],
        code_query={
            "operation": "locate",
            "repo": repo,
            "locations": [
                # Line 16 is inside the class and inside total(): the method wins.
                {"file": "inventory/store.py", "start": 16},
                # An absolute path, over the blank line between two methods.
                {"file": str(repo_path / "inventory" / "store.py"), "start": 16, "end": 18},
                # The import block is inside no symbol.
                {"file": "inventory/store.py", "start": 3, "end": 5},
            ],
            "symbols": [stamp, gone, total, rewritten],
        },
    )
    payload = _single_code_payload(result, dataset_name)
    # enola answered the stamps, from the snapshot the graph holds.
    source = payload.pop("source")
    assert source["locations"] == "cognee_graph" and source["stamps"] == "enola", source
    assert source["enola_version"] == ENOLA_PINNED_VERSION, source
    assert list(source["snapshot_ids"]) == [repo] and source["snapshot_ids"][repo], source
    assert payload == {
        "operation": "locate",
        "symbols": [total, discounted_total],
        "unmatched": [{"file": "inventory/store.py", "start": 3, "end": 5}],
        "stamps": [
            {"stamp": stamp, "status": "present", "symbol": total},
            {"stamp": gone, "status": "gone"},
            {"stamp": total, "status": "current", "symbol": total},
            {"stamp": rewritten, "status": "rewritten", "symbol": total, "change": "signature"},
        ],
        "missing": [gone],
    }, payload


async def _assert_code_search(dataset_name: str) -> None:
    """Known-answer SearchType.CODE queries: search() and recall() surfaces."""
    # query_facts: list symbols, expect the known ones.
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text="",
        datasets=[dataset_name],
        code_query={"operation": "query_facts", "kinds": ["symbol"], "limit": 100},
    )
    payload = _single_code_payload(result, dataset_name)
    assert payload["operation"] == "query_facts", payload
    fact_names = {fact["name"] for fact in payload["facts"]}
    assert set(EXPECTED_SYMBOLS) <= fact_names, (
        f"query_facts is missing symbols: {set(EXPECTED_SYMBOLS) - fact_names}"
    )
    for fact in payload["facts"]:
        assert fact["kind"] == "symbol" and fact["type"] == "CodeSymbol", fact

    # find_path: the fixture's 4-hop call chain.
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text=PATH_SOURCE,
        datasets=[dataset_name],
        code_query={
            "operation": "find_path",
            "source": PATH_SOURCE,
            "target": PATH_TARGET,
            "relation_types": ["calls"],
        },
    )
    payload = _single_code_payload(result, dataset_name)
    assert payload["found"] is True, f"No call path from {PATH_SOURCE} to {PATH_TARGET}: {payload}"
    path_names = [fact["name"] for fact in payload["path"]]
    assert path_names[0] == PATH_SOURCE and path_names[-1] == PATH_TARGET, path_names
    assert len(payload["edges"]) == PATH_HOPS, (
        f"Expected a {PATH_HOPS}-hop call path, got {len(payload['edges'])}: {path_names}"
    )
    assert all(edge["type"] == "calls" for edge in payload["edges"]), payload["edges"]

    # impact_analysis: who depends (transitively) on line_total.
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text=PATH_TARGET,
        datasets=[dataset_name],
        code_query={"operation": "impact_analysis", "target": PATH_TARGET, "max_depth": 5},
    )
    payload = _single_code_payload(result, dataset_name)
    affected = {node["name"] for level in payload["by_depth"].values() for node in level}
    expected_affected = {
        "inventory/pricing.compute_total",
        "inventory/pricing.apply_discount",
        "inventory/store.InventoryStore.total",
        "inventory/store.InventoryStore.discounted_total",
        "main.main",
    }
    assert expected_affected <= affected, (
        f"impact_analysis of {PATH_TARGET} is missing dependents: {expected_affected - affected}"
    )

    # recall(): the memory-API surface reaches the same retriever.
    recall_result = await cognee.recall(
        PATH_SOURCE,
        query_type=SearchType.CODE,
        datasets=[dataset_name],
        # recall() only honours code_query when the code scope is explicit.
        scope=["code"],
        code_query={"operation": "explore", "name": PATH_SOURCE, "max_depth": 1},
    )
    recall_text = str(recall_result)
    assert PATH_SOURCE in recall_text and "InventoryStore.discounted_total" in recall_text, (
        f"recall(query_type=CODE) did not return the explore neighbourhood of {PATH_SOURCE}: "
        f"{recall_text[:500]}"
    )


def _system_metadata(row) -> dict:
    metadata = getattr(row, "system_metadata", None)
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return metadata or {}


def _single_code_payload(result, dataset_name: str):
    """search() returns one {dataset_id, dataset_name, search_result} per dataset; we search one."""
    assert isinstance(result, list) and len(result) == 1, (
        f"Unexpected CODE search shape: {str(result)[:500]}"
    )
    entry = result[0]
    assert isinstance(entry, dict), f"CODE search entry is not a dict: {type(entry)}"
    assert entry.get("dataset_name") == dataset_name, entry.get("dataset_name")
    payload = entry.get("search_result")
    assert isinstance(payload, dict), f"CODE payload is not a dict: {type(payload)}"
    return payload


# --- Scenario ----------------------------------------------------------------


def _git(repo_path: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=e2e", "-c", "user.email=e2e@example.com", *args],
        cwd=repo_path,
        check=True,
        capture_output=True,
    )


async def _stored_reviews() -> list:
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text="",
        datasets=[ANALYSIS_DATASET],
        code_query={"operation": "review"},
    )
    payload = _single_code_payload(result, ANALYSIS_DATASET)
    assert payload["operation"] == "review", payload
    return payload["reviews"]


async def _code(code_query: dict) -> dict:
    result = await cognee.search(
        query_type=SearchType.CODE,
        query_text="",
        datasets=[ANALYSIS_DATASET],
        code_query=code_query,
    )
    return _single_code_payload(result, ANALYSIS_DATASET)


async def _assert_change_and_rule_operations(data_id: UUID) -> None:
    """test_plan and review's where_to_look from the stored graph; the mined rules
    and the planned rules stored by their analyses and read back through CODE."""
    # A change inside line_total (inventory/pricing.py line 13).
    change = [{"file": "inventory/pricing.py", "start": 13, "end": 13}]
    plan = await _code({"operation": "test_plan", "locations": change})
    (symbol,) = plan["symbols"]
    assert symbol["name"] == "inventory/pricing.line_total", symbol
    # compute_total calls it, apply_discount calls that; the fixture has no test.
    assert symbol["direct_dependents"] == 1 and symbol["dependents"] >= 2, symbol
    assert symbol["tests"] == [] and plan["run_first"] == [], plan
    assert [one["name"] for one in plan["untested"]] == ["inventory/pricing.line_total"], plan
    assert plan["repositories"][0]["graph_snapshot_id"], plan["repositories"]
    # Grouped as enola's impact tally groups them, and the stored blind spots.
    assert sum(symbol["dependents_by"]["area"].values()) == symbol["dependents"], symbol
    assert plan["impact"]["dependents"] == symbol["dependents"], plan["impact"]
    assert "not_recorded" not in json.dumps(plan["blind_spots"]), plan["blind_spots"]
    drawn = await _code({"operation": "test_plan", "locations": change, "diagram": "mermaid"})
    assert "inventory/pricing.line_total (changed, no test)" in drawn["diagram"]["source"], drawn
    assert drawn["diagram"]["drawn"]["dependents"] == symbol["direct_dependents"], drawn["diagram"]

    reviewed = await _code({"operation": "review", "locations": change})
    where = reviewed["where_to_look"]
    assert [place["symbol"] for place in where["places"]] == ["inventory/pricing.line_total"], where
    assert where["places"][0]["direct_dependents"] == 1 and where["not_determined"] == [], where
    assert where["places"][0]["dependents_by"] == symbol["dependents_by"] or (
        where["max_depth"] < plan["max_depth"]
    ), where
    rules = await _code({"operation": "review", "diagram": "mermaid"})
    assert rules["diagram"]["view"] == "rules", rules["diagram"]

    # Nothing mined or planned yet.
    assert (await _code({"operation": "rule_proposals"}))["proposals"] == []
    planned_file = {"operation": "rules_for_file", "file": "inventory/pricing.py"}
    assert (await _code(planned_file))["plans"] == []

    mined = await cognee.analyze_code_repo(
        "constraints_mine", {"min_support": 2}, dataset=ANALYSIS_DATASET
    )
    assert mined.stored_as == "rule_proposals" and mined.data_ids == [data_id], mined
    candidates = [record for record in mined.output if record["type"] == "candidate"]
    assert candidates, "enola mined no candidate from the fixture at min_support 2"
    (proposals,) = (await _code({"operation": "rule_proposals"}))["proposals"]
    assert proposals["enola_version"] == ENOLA_PINNED_VERSION, proposals
    assert proposals["graph_snapshot_id"] == proposals["current_graph_snapshot_id"], proposals
    assert proposals["total"] == len(candidates), proposals
    # The graph store gives every candidate back as enola wrote it.
    assert [
        {key: candidate[key] for key in mined_candidate}
        for candidate, mined_candidate in zip(proposals["candidates"], candidates)
    ] == candidates, "the stored candidates differ from the mined ones"
    limited = await _code(
        {"operation": "rule_proposals", "limit": 1, "exclude": [proposals["candidates"][0]["id"]]}
    )
    assert limited["proposals"][0]["excluded"] == 1, limited
    assert limited["proposals"][0]["not_shown"] == len(candidates) - 2, limited

    planned = await cognee.analyze_code_repo(
        "plan", {"paths": ["inventory/pricing.py"], "no_radius": True}, dataset=ANALYSIS_DATASET
    )
    assert planned.stored_as == "rules_for_file", planned
    (target,) = planned.output["targets"]
    (rules,) = (await _code(planned_file))["plans"]
    assert rules["planned"] is True and rules["path"] == "inventory/pricing.py", rules
    # The fixture declares no rule: enola says so, and that is what is stored.
    assert rules["constraints_declared"] is planned.output["constraints_declared"], rules
    assert rules["no_rule_governs"] is target["no_rule_governs"] and rules["rules"] == [], rules
    assert rules["blast_radius"] == target.get("blast_radius"), rules
    (other,) = (await _code({"operation": "rules_for_file", "file": "main.py"}))["plans"]
    assert other["planned"] is False and other["planned_files"] == 1, other


async def _assert_revisions(baseline: dict, repo_path: pathlib.Path) -> None:
    """The reload of the changed working tree is a second revision, read back through CODE."""
    new_import = "inventory/pricing -> inventory"
    (history,) = (await _code({"operation": "history", "repo": "analysis_fixture"}))["repositories"]
    latest, first = history["revisions"]
    assert first == {**baseline, "position": 1}, "the reload rewrote the baseline revision"
    assert latest["previous_snapshot_id"] == first["snapshot_id"], latest
    assert latest["snapshot_id"] == history["current_snapshot_id"], history
    # The tree was indexed with the import uncommitted: same commit, dirty.
    assert (latest["commit"], latest["dirty"]) == (first["commit"], True), latest
    assert latest["summary"]["by_kind"]["dependency"] == {"added": 1}, latest["summary"]

    revision = await _code({"operation": "revision", "revision": latest["snapshot_id"]})
    assert [fact["name"] for fact in revision["facts_added"]] == [new_import], revision
    assert set(revision["not_shown"].values()) == {0}, revision["not_shown"]
    delta = await _code(
        {"operation": "delta", "from_revision": "latest~1", "to_revision": "latest"}
    )
    assert delta["facts_added"] == revision["facts_added"], delta
    assert (delta["from"]["snapshot_id"], delta["to"]["snapshot_id"]) == (
        first["snapshot_id"],
        latest["snapshot_id"],
    ), delta

    (added,) = (await _code({"operation": "blame", "name": new_import}))["results"]
    assert added["present"] and added["introduced"]["snapshot_id"] == latest["snapshot_id"], added
    (older,) = (await _code({"operation": "blame", "name": "inventory/pricing.compute_total"}))[
        "results"
    ]
    assert older["introduced"] is None, older
    assert older["known_since"]["snapshot_id"] == first["snapshot_id"], older
    assert older["message"] == "present since the first recorded revision", older

    # The unchanged tree indexed again is no revision.
    result = await cognee.remember(
        str(repo_path), dataset_name=ANALYSIS_DATASET, content_type="code"
    )
    assert result.status == "completed", result.error
    (history,) = (await _code({"operation": "history"}))["repositories"]
    assert history["revision_count"] == 2, history


async def _assert_code_analysis(scratch_root: str) -> None:
    """enola analyses on an indexed repository: check, its stored verdict, and one other."""
    repo_path = _copy_fixture(os.path.join(scratch_root, "analysis"), name="analysis_fixture")
    _git(repo_path, "init", "-q", "-b", "main")
    _git(repo_path, "add", "-A")
    _git(repo_path, "commit", "-q", "-m", "init")

    result = await cognee.remember(
        str(repo_path), dataset_name=ANALYSIS_DATASET, content_type="code"
    )
    assert result.status == "completed", result.error
    data_id = UUID(result.items[0]["id"])
    assert await _stored_reviews() == [], "a repository never checked has a stored review"
    # The first index is one revision, a baseline, at the committed tree.
    (history,) = (await _code({"operation": "history"}))["repositories"]
    (baseline,) = history["revisions"]
    assert baseline["baseline"] and baseline["dirty"] is False, baseline
    assert baseline["snapshot_id"] == history["current_snapshot_id"], history
    assert baseline["enola_version"] == ENOLA_PINNED_VERSION, baseline

    # A new dependency in the working tree, not committed.
    with open(repo_path / "inventory" / "pricing.py", "a", encoding="utf-8") as pricing:
        pricing.write("\nfrom inventory import store as _store\n")

    checked = await cognee.analyze_code_repo("check", {"base": "HEAD"}, dataset=ANALYSIS_DATASET)
    assert checked.analysis == "check" and checked.data_ids == [data_id], checked
    assert checked.enola_version == ENOLA_PINNED_VERSION, checked.enola_version
    assert checked.exit_code == 0 and checked.output["status"] == "clean", checked.output
    assert checked.output["diff"]["edges_added"] == [
        {
            "source": "inventory/pricing -> inventory",
            "kind": "imports",
            "target": "inventory",
            "repo": "analysis_fixture",
        }
    ], f"check did not name the new import edge: {checked.output['diff']}"
    assert checked.review.rule_files_changed == [], checked.review

    (review,) = await _stored_reviews()
    assert review["verdict"] == checked.output, "the stored verdict differs from the answer"
    assert review["repo"] == "analysis_fixture" and review["base"] == "HEAD", review
    assert review["enola_version"] == ENOLA_PINNED_VERSION and review["exit_code"] == 0, review
    assert review["reviewed_at"] == checked.review.reviewed_at, review
    assert review["graph_snapshot_id"] == review["current_graph_snapshot_id"], review
    assert review["graph_snapshot_id"] == checked.review.graph_snapshot_id, review
    loaded_snapshot_id = review["graph_snapshot_id"]

    # A change that touches a rule file is flagged; the newer verdict replaces the stored one.
    (repo_path / "enola-intent.yaml").write_text("version: 1\n", encoding="utf-8")
    checked = await cognee.analyze_code_repo("check", {"base": "HEAD"}, dataset=ANALYSIS_DATASET)
    assert checked.review.rule_files_changed == ["enola-intent.yaml"], checked.review
    (review,) = await _stored_reviews()
    assert review["rule_files_changed"] == ["enola-intent.yaml"], review
    os.remove(repo_path / "enola-intent.yaml")

    # Another analysis, on the same working tree; nothing is stored for it.
    impact = await cognee.analyze_code_repo(
        "impact", {"target": "compute_total"}, dataset=ANALYSIS_DATASET, data_id=data_id
    )
    assert impact.review is None and impact.exit_code == 0, impact
    assert impact.output["target"] == "inventory/pricing.compute_total", impact.output

    await _assert_change_and_rule_operations(data_id)

    # Reloading the changed repository keeps the review, now of an older graph.
    result = await cognee.remember(
        str(repo_path), dataset_name=ANALYSIS_DATASET, content_type="code"
    )
    assert result.status == "completed", result.error
    (review,) = await _stored_reviews()
    assert review["graph_snapshot_id"] == loaded_snapshot_id, review
    assert review["current_graph_snapshot_id"] != loaded_snapshot_id, (
        "the reload did not change the repository's snapshot id"
    )
    await _assert_revisions(baseline, repo_path)

    # The review belongs to the repository's Data row and goes with it, and so
    # do the snapshot facts cognee kept for stamp checks.
    user = await get_default_user()
    dataset = next(
        ds for ds in await datasets.list_datasets(user=user) if ds.name == ANALYSIS_DATASET
    )
    kept = kept_snapshots_root() / str(dataset.id)
    assert [path.name for path in kept.iterdir()] == [
        str(fact_node_id(repo_path.name, "repository", repo_path.name))
    ], "the load kept no copy of the snapshot's facts"
    await cognee.forget(data_id=data_id, dataset=ANALYSIS_DATASET)
    assert list(kept.iterdir()) == [], "forget(data_id) left the kept snapshot facts behind"
    async with set_database_global_context_variables(dataset.id, user.id):
        nodes, _edges = await _graph_snapshot()
    assert _by_type(nodes, "CodeReview") == {}, "forget(data_id) left the stored review behind"
    assert _by_type(nodes, "CodeRuleProposals") == {} and _by_type(nodes, "CodeRulePlan") == {}, (
        "forget(data_id) left the stored rule proposals or rule plan behind"
    )
    assert _by_type(nodes, "CodeRepository") == {}, "forget(data_id) left the repository node"
    assert _by_type(nodes, "CodeRevision") == {}, "forget(data_id) left revision records behind"


async def main():
    data_directory_path = str((TESTS_DIR / ".data_storage" / "test_code_graph_e2e").resolve())
    cognee_directory_path = str((TESTS_DIR / ".cognee_system" / "test_code_graph_e2e").resolve())
    cognee.config.data_root_directory(data_directory_path)
    cognee.config.system_root_directory(cognee_directory_path)

    # Enola output must not depend on a previous run's snapshot.
    scratch_root = tempfile.mkdtemp(prefix="cognee_code_graph_e2e_")

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)

    try:
        logger.info("enola pinned version: %s", ENOLA_PINNED_VERSION)

        # --- 1. remember(content_type="code") ---------------------------------
        repo_path = _copy_fixture(os.path.join(scratch_root, "remember"))
        result = await cognee.remember(
            str(repo_path), dataset_name=REMEMBER_DATASET, content_type="code"
        )
        assert result.status == "completed", (
            f"remember() did not complete: {result.status} {result.error}"
        )
        assert result.items_processed == 1 and result.items[0]["kind"] == "code_repository", (
            result.items
        )
        assert result.pipeline_run_id, "remember() reported no pipeline_run_id"
        assert (repo_path / ".enola" / "facts.jsonl").is_file(), "enola snapshot was not written"
        first_data_id = result.items[0].get("id")
        assert first_data_id, f"remember() returned no data id for the repository: {result.items}"

        nodes, edges = await _graph_snapshot()
        _assert_typed_code_graph(nodes, edges, repo_name=repo_path.name)
        first_counts = (len(nodes), len(edges))
        first_snapshot_id = next(iter(_by_type(nodes, "CodeRepository").values()))[
            "last_snapshot_id"
        ]
        logger.info("First ingestion: %d nodes, %d edges", *first_counts)

        # --- 2. Known-answer CODE searches ------------------------------------
        await _assert_code_search(REMEMBER_DATASET)
        await _assert_code_locate(REMEMBER_DATASET, repo_path)

        # --- 3. Re-ingest the unchanged repo: must be a no-op -----------------
        result = await cognee.remember(
            str(repo_path), dataset_name=REMEMBER_DATASET, content_type="code"
        )
        assert result.status == "completed", result.error
        nodes, edges = await _graph_snapshot()
        _assert_typed_code_graph(nodes, edges, repo_name=repo_path.name)
        second_counts = (len(nodes), len(edges))
        assert second_counts == first_counts, (
            f"Re-ingesting an unchanged repo changed the graph: {first_counts} -> {second_counts}"
        )
        second_snapshot_id = next(iter(_by_type(nodes, "CodeRepository").values()))[
            "last_snapshot_id"
        ]
        assert second_snapshot_id == first_snapshot_id, (
            "Snapshot id changed although the repository did not"
        )
        assert result.items[0].get("id") == first_data_id, (
            "Re-remembering the same repository minted a new data id"
        )
        await _assert_code_search(REMEMBER_DATASET)

        # --- 3b. One Data row per repo; forget(data_id) drops only it (SDK-783)
        user = await get_default_user()
        remember_dataset = next(
            ds for ds in await datasets.list_datasets(user=user) if ds.name == REMEMBER_DATASET
        )

        # A changed repository refreshes its row in place: same id, new manifest.
        (repo_data_row,) = await datasets.list_data(remember_dataset.id, user=user)
        (repo_path / "inventory" / "audit.py").write_text("def audit():\n    return True\n")
        result = await cognee.remember(
            str(repo_path), dataset_name=REMEMBER_DATASET, content_type="code"
        )
        assert result.status == "completed", result.error
        assert result.items[0].get("id") == first_data_id, "A changed repo minted a new data id"
        (refreshed_row,) = await datasets.list_data(remember_dataset.id, user=user)
        assert refreshed_row.content_hash != repo_data_row.content_hash, (
            "Re-remembering a changed repository kept its old manifest"
        )
        assert (
            _system_metadata(refreshed_row)["file_count"]
            == _system_metadata(repo_data_row)["file_count"] + 1
        )
        async with set_database_global_context_variables(remember_dataset.id, user.id):
            nodes, _edges = await _graph_snapshot()
        assert "inventory/audit.audit" in _named(_by_type(nodes, "CodeSymbol")), (
            "The changed repository refreshed its row but not its graph"
        )

        # An unchanged repository whose re-sync fails keeps its stamps: its graph
        # is still built, so a later cognify() of the dataset must not pick the
        # row up again (it would rerun enola, or fail when the clone is gone).
        import cognee.modules.run_custom_pipeline as custom_pipeline_module

        real_run_custom_pipeline = custom_pipeline_module.run_custom_pipeline

        async def _failing_code_graph_run(*_args, **_kwargs):
            raise RuntimeError("simulated code graph failure")

        custom_pipeline_module.run_custom_pipeline = _failing_code_graph_run
        try:
            result = await cognee.remember(
                str(repo_path),
                dataset_name=REMEMBER_DATASET,
                content_type="code",
                raise_on_error=False,
            )
        finally:
            custom_pipeline_module.run_custom_pipeline = real_run_custom_pipeline
        assert result.status == "errored", result
        assert result.items[0].get("id") == first_data_id, result.items
        processing = await get_dataset_processing_status(remember_dataset.id)
        assert processing["pending"] == 0, (
            f"A failed re-sync of an unchanged repository dropped its cognify stamp: {processing}"
        )

        second_repo_path = _copy_fixture(os.path.join(scratch_root, "second"), name="second_repo")
        result = await cognee.remember(
            str(second_repo_path), dataset_name=REMEMBER_DATASET, content_type="code"
        )
        assert result.status == "completed", result.error
        second_data_id = result.items[0].get("id")

        data_rows = await datasets.list_data(remember_dataset.id, user=user)
        assert {str(row.id) for row in data_rows} == {first_data_id, second_data_id}, (
            f"Expected one Data row per remembered repository, got {[row.name for row in data_rows]}"
        )
        assert all(_system_metadata(row).get("source") == "code_repo" for row in data_rows)
        # Stamped as cognified (a later cognify() of the dataset has nothing to
        # redo) and in the code graph pipeline's own per-item slot.
        for pipeline_name in ("cognify_pipeline", "code_graph_pipeline"):
            processing = await get_dataset_processing_status(remember_dataset.id, pipeline_name)
            assert processing["pending"] == 0, (
                f"Repositories left pending for {pipeline_name}: {processing}"
            )

        # Two repositories in one dataset are one enola cluster: both come from
        # the same snapshot, and each keeps the path it was remembered from.
        async with set_database_global_context_variables(remember_dataset.id, user.id):
            nodes, edges = await _graph_snapshot()
        repositories = _named(_by_type(nodes, "CodeRepository"))
        assert set(repositories) == {repo_path.name, second_repo_path.name}, repositories
        assert len({repo.get("last_snapshot_id") for repo in repositories.values()}) == 1, (
            f"The dataset's repositories were not extracted together: {repositories}"
        )
        for path in (repo_path, second_repo_path):
            stored_path = repositories[path.name].get("path")
            assert os.path.realpath(stored_path) == os.path.realpath(path), (
                f"Repository '{path.name}' does not carry its own path: {stored_path}"
            )
        dangling = [e for e in edges if e[0] not in nodes or e[1] not in nodes]
        assert not dangling, f"Cluster load left dangling edges: {dangling[:3]}"

        # Each member of the cluster keeps the cluster's facts; forgetting one
        # removes its copy and leaves the other's.
        kept = kept_snapshots_root() / str(remember_dataset.id)
        member_copies = {
            str(fact_node_id(path.name, "repository", path.name))
            for path in (repo_path, second_repo_path)
        }
        assert {path.name for path in kept.iterdir()} == member_copies

        await cognee.forget(data_id=UUID(first_data_id), dataset_id=remember_dataset.id)
        assert [path.name for path in kept.iterdir()] == [
            str(fact_node_id(second_repo_path.name, "repository", second_repo_path.name))
        ], "forget(data_id) did not remove exactly the forgotten repository's kept facts"

        async with set_database_global_context_variables(remember_dataset.id, user.id):
            nodes, edges = await _graph_snapshot()
        # Exactly one repository left, no dangling edges: the forgotten
        # repository's nodes and edges are all gone. The survivor is still in
        # the form the cluster snapshot gave it (file paths carry the repo
        # label) — a delete never runs enola — so the per-repository checks
        # wait for the rebuild below.
        repositories = _by_type(nodes, "CodeRepository")
        assert [repo.get("name") for repo in repositories.values()] == [second_repo_path.name], (
            f"forget(data_id) left repositories: {[r.get('name') for r in repositories.values()]}"
        )
        assert {p.get("repo") for p in nodes.values() if p.get("repo")} == {second_repo_path.name}
        dangling = [e for e in edges if e[0] not in nodes or e[1] not in nodes]
        assert not dangling, f"forget(data_id) left dangling edges: {dangling[:3]}"
        remaining_rows = await datasets.list_data(remember_dataset.id, user=user)
        assert [str(row.id) for row in remaining_rows] == [second_data_id]
        # The survivor is marked for re-extraction so the next cognify() of
        # the dataset rebuilds it without the deleted repository.
        cluster_snapshot_id = next(iter(repositories.values())).get("last_snapshot_id")
        processing = await get_dataset_processing_status(remember_dataset.id)
        assert processing["pending"] == 1, (
            f"forget(data_id) of a cluster member left the survivor stamped as done: {processing}"
        )

        # The survivor is rebuilt on its own, from a fresh snapshot, by the
        # next cognify() of the dataset.
        await cognee.cognify(datasets=[REMEMBER_DATASET])
        async with set_database_global_context_variables(remember_dataset.id, user.id):
            nodes, edges = await _graph_snapshot()
        _assert_typed_code_graph(nodes, edges, repo_name=second_repo_path.name)
        rebuilt = next(iter(_by_type(nodes, "CodeRepository").values()))
        assert rebuilt.get("last_snapshot_id") != cluster_snapshot_id, (
            "cognify() after forget(data_id) kept the cluster snapshot instead of rebuilding"
        )
        processing = await get_dataset_processing_status(remember_dataset.id)
        assert processing["pending"] == 0, processing

        # --- 4. add(<project dir>) + cognify(): the CODE_REPO route -----------
        # cognify() probes the embedding provider on a dataset's first run even
        # when every item routes to an LLM-free task list. Skip it via the
        # documented switch — set only NOW so the remember()/cognify() steps
        # above still prove that the code route is keyless on its own.
        os.environ["COGNEE_SKIP_CONNECTION_TEST"] = "true"
        cognify_repo_path = _copy_fixture(os.path.join(scratch_root, "cognify"))
        await cognee.add(str(cognify_repo_path), dataset_name=COGNIFY_DATASET)

        cognify_dataset = next(
            ds for ds in await datasets.list_datasets(user=user) if ds.name == COGNIFY_DATASET
        )
        data_rows = await datasets.list_data(cognify_dataset.id, user=user)
        # The cognify router keys on system_metadata.source, not on the name.
        repo_items = [
            row for row in data_rows if _system_metadata(row).get("source") == "code_repo"
        ]
        assert len(repo_items) == 1, (
            f"Expected exactly one code_repo manifest Data record, got "
            f"{[(row.name, _system_metadata(row).get('source')) for row in data_rows]}"
        )
        # Keyless: the README document is excluded (needs an LLM), so the repo
        # manifest must be the ONLY record — nothing may reach the LLM pipeline.
        assert len(data_rows) == 1, (
            f"Unexpected extra Data records for a keyless code-project add: "
            f"{[row.name for row in data_rows]}"
        )

        await cognee.cognify(datasets=[COGNIFY_DATASET])

        nodes, edges = await _graph_snapshot()
        _assert_typed_code_graph(nodes, edges, repo_name=cognify_repo_path.name)
        await _assert_code_search(COGNIFY_DATASET)
        await _assert_code_locate(COGNIFY_DATASET, cognify_repo_path)

        # Re-adding the changed project reaches ingestion's content check, so the
        # next cognify() rebuilds its graph instead of skipping it as done.
        (cognify_repo_path / "inventory" / "audit.py").write_text("def audit():\n    return True\n")
        await cognee.add(str(cognify_repo_path), dataset_name=COGNIFY_DATASET)
        await cognee.cognify(datasets=[COGNIFY_DATASET])
        async with set_database_global_context_variables(cognify_dataset.id, user.id):
            nodes, _edges = await _graph_snapshot()
        assert "inventory/audit.audit" in _named(_by_type(nodes, "CodeSymbol")), (
            "add() of a changed code project kept its old manifest and graph"
        )

        # --- 4b. enola analyses and the stored review verdict ------------------
        await _assert_code_analysis(scratch_root)

        # --- 5. Teardown leaves nothing behind --------------------------------
        await cognee.forget(everything=True)

        remaining = await datasets.list_datasets(user=user)
        assert remaining == [], (
            f"forget(everything=True) left datasets: {[d.name for d in remaining]}"
        )
        assert list(kept_snapshots_root().iterdir()) == [], (
            "forget(everything=True) left kept snapshot facts behind"
        )

        print("\n✅ Code graph e2e test passed")
        print(
            f"   enola {ENOLA_PINNED_VERSION}; graph: {first_counts[0]} nodes, {first_counts[1]} edges"
        )
    finally:
        # Belt and braces: prune whatever the assertions above did not reach,
        # and remove the scratch copies (including their .enola/ snapshots).
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
        shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
