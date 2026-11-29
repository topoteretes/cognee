"""The CODE operations that take a change or read a stored analysis answer.

``test_plan`` and ``review``'s ``where_to_look`` over a small hand-built graph
(the pinned binary's numbers are held in ``test_enola_test_plan_parity``), and
``rules_for_file`` / ``rule_proposals`` over stored ``CodeRulePlan`` /
``CodeRuleProposals`` nodes.
"""

import json
import re
from unittest.mock import AsyncMock, patch

import pytest

from cognee.modules.retrieval.code_diff import DiffFile, parse_unified_diff
from cognee.modules.retrieval.code_retriever import (
    CodeRetriever,
    CodeSearchValidationError,
    invalidate_code_graph_snapshot_cache,
)
from cognee.tests.utils.mermaid_check import assert_mermaid_well_formed

REPO = "shop"


@pytest.fixture(autouse=True)
def clear_code_graph_snapshot_cache():
    invalidate_code_graph_snapshot_cache(all_entries=True)
    yield
    invalidate_code_graph_snapshot_cache(all_entries=True)


def _symbol(node_id, name, file, line, end_line, kind="function", **props):
    return (
        node_id,
        {
            "type": "CodeSymbol",
            "name": name,
            "repo": REPO,
            "file_path": file,
            "line": line,
            "end_line": end_line,
            "symbol_kind": kind,
            "enola_id": None,
            "fact_properties": props,
        },
    )


def _node(node_id, node_type, name, file=None, line=None, repo=REPO, **props):
    return (
        node_id,
        {
            "type": node_type,
            "name": name,
            "repo": repo,
            "file_path": file,
            "line": line,
            "fact_properties": props,
        },
    )


# api.handle -> service.load -> util.clean; a test file calls service.load;
# a client route in another repository reaches the served route.
NODES = [
    ("repo", {"type": "CodeRepository", "name": REPO, "last_snapshot_id": "sha256:now"}),
    _symbol("handle", "api.handle", "api.py", 5, 8, span_start=4),
    _symbol("load", "service.load", "service.py", 1, 6),
    _symbol("clean", "util.clean", "util.py", 1, 3),
    _symbol("lonely", "util.lonely", "util.py", 6, 8),
    _symbol("box", "util.Box", "util.py", 10, 20, kind="class"),
    _symbol("box_get", "util.Box.get", "util.py", 12, 14, kind="method"),
    _symbol("twin_a", "web.format", "web/a.ts", 1, 3),
    _symbol("twin_b", "web.format", "web/b.ts", 1, 3),
    _node("route", "ApiEndpoint", "/items", "api.py", 4, method="GET", path="/items"),
    _node("loose", "ApiEndpoint", "/loose", "api.py", 30, method="GET", handler="wrapped"),
    _node("test", "CodeTestReference", "tests/test_service.py", "tests/test_service.py"),
    _node("insight", "CodeInsight", "Dead code candidate"),
    _node("client", "ApiEndpoint", "/items", "app/client.ts", 7, repo="web", role="client"),
    _symbol("fetch_items", "app.fetchItems", "app/client.ts", 5, 9),
    (
        "flow",
        {
            "type": "CodeFlow",
            "name": "GET /items",
            "repo": REPO,
            "enola_id": "f" * 32,
            "fact_properties": {
                "rank": 1,
                "mechanism": "route",
                "entry": {"name": "api.handle", "file": "api.py", "line": 5},
                "stages": [{"name": "service.load", "depth": 1}],
            },
        },
    ),
]
EDGES = [
    ("handle", "load", "calls", {}),
    ("load", "clean", "calls", {}),
    ("test", "load", "calls", {}),
    ("route", "handle", "handled_by", {}),
    ("box", "box_get", "has_method", {}),
    ("load", "box_get", "calls", {}),
    ("insight", "clean", "evidences", {}),
    ("client", "route", "reaches_route", {}),
    ("fetch_items", "client", "makes_request", {}),
    ("flow", "handle", "flow_entry", {}),
    ("flow", "load", "flow_stage", {}),
]


async def _code(extra_nodes=(), extra_edges=(), **config):
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(
        return_value=([*NODES, *extra_nodes], [*EDGES, *extra_edges])
    )
    # Each call reads its own graph: the snapshot cache would hand back the last one.
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        return await CodeRetriever(config=config).get_retrieved_objects("")


def _line(file, line):
    return {"file": file, "start": line, "end": line}


# --- the diff ------------------------------------------------------------------

DIFF = """diff --git a/util.py b/util.py
--- a/util.py
+++ b/util.py
@@ -1,9 +1,8 @@
 def clean(value):
-    return value.strip()
+    return value.strip().lower()



 def lonely():
-    pass
     return 1

diff --git a/gone.py b/gone.py
--- a/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def gone():
-    pass
diff --git a/notes.md b/notes.md
--- /dev/null
+++ b/notes.md
@@ -0,0 +1 @@
+hello
"""


def test_a_diff_gives_added_lines_and_the_deletions_between_unchanged_lines():
    assert parse_unified_diff(DIFF) == [
        # The replaced line is an added line; the removed "pass" stood between
        # new lines 6 and 7 and is no half of a replacement.
        DiffFile(path="util.py", lines=[2], deletions=[(7, 1)]),
        DiffFile(path="gone.py", deleted=True),
        DiffFile(path="notes.md", lines=[1]),
    ]


def test_a_hunk_without_new_lines_names_the_line_after_the_deletion():
    diff = "--- a/util.py\n+++ b/util.py\n@@ -7 +6,0 @@\n-    pass\n"
    assert parse_unified_diff(diff) == [DiffFile(path="util.py", deletions=[(7, 1)])]


def test_a_malformed_hunk_header_is_an_error():
    with pytest.raises(ValueError, match="malformed hunk header"):
        parse_unified_diff("--- a/x.py\n+++ b/x.py\n@@ nonsense @@\n")


# --- test_plan -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_test_plan_lists_tests_endpoints_flows_and_what_to_run_first():
    plan = await _code(operation="test_plan", diff=DIFF)

    assert plan["operation"] == "test_plan" and plan["max_depth"] == 6
    assert plan["repositories"] == [{"repo": REPO, "graph_snapshot_id": "sha256:now"}]
    clean, lonely = plan["symbols"]
    assert (clean["name"], clean["changed_lines"]) == ("util.clean", 1)
    # load, then handle and the test file, then the route, the client call that
    # reaches it and the symbol making that call: the insight citing clean is a
    # finding about it, not a dependent.
    assert (clean["dependents"], clean["direct_dependents"]) == (6, 1)
    assert (clean["ambiguous_dependents"], clean["ambiguous_direct_dependents"]) == (0, 0)
    assert clean["tests"] == [
        {"file": "tests/test_service.py", "depth": 2, "node_id": "test", "ambiguous": False}
    ]
    assert plan["source"] == {"dependents": "cognee_graph", "snapshot_ids": {REPO: "sha256:now"}}
    (endpoint,) = clean["endpoints"]
    assert (endpoint["key"], endpoint["handler"], endpoint["depth"]) == (
        "GET /items",
        "api.handle",
        2,
    )
    assert endpoint["callers"] == [
        {
            "name": "app.fetchItems",
            "repo": REPO,
            "file": "app/client.ts",
            "line": 5,
            "via": "/items",
        }
    ]
    (flow,) = clean["flows"]
    assert (flow["name"], flow["via"], flow["distance"]) == ("GET /items", "reach", 2)

    # The deleted line inside lonely is credited to it; nothing references it.
    assert (lonely["name"], lonely["changed_lines"], lonely["tests"]) == ("util.lonely", 1, [])
    assert [symbol["name"] for symbol in plan["untested"]] == ["util.lonely"]
    assert plan["run_first"] == [
        {
            "file": "tests/test_service.py",
            "depth": 2,
            "symbols": ["util.clean"],
            "ambiguous": False,
        }
    ]
    assert [(one["key"], one["depth"], one["through"]) for one in plan["endpoints"]] == [
        ("GET /items", 2, [{"name": "util.clean", "file": "util.py", "depth": 2}])
    ]
    assert [(one["name"], one["through"]) for one in plan["flows"]] == [
        ("GET /items", ["util.clean"])
    ]
    assert plan["files_without_symbols"] == [
        {"file": "gone.py", "reason": "deleted"},
        {"file": "notes.md", "reason": "not_in_graph"},
    ]
    # A served route whose handler is no symbol may or may not reach the change.
    assert plan["not_determined"] == [
        {
            "what": "endpoints",
            "routes": ["GET /loose"],
            "reason": "1 served route(s) have a handler the graph ties to no symbol, so "
            "whether they reach the change is unknown",
        }
    ]


@pytest.mark.asyncio
async def test_test_plan_orders_run_first_by_hops_then_symbols_then_path():
    plan = await _code(
        operation="test_plan",
        locations=[_line("service.py", 2), _line("util.py", 2), _line("util.py", 13)],
    )

    assert [symbol["name"] for symbol in plan["symbols"]] == [
        "service.load",
        "util.clean",
        "util.Box.get",
    ]
    # One test file, nearest at one hop, referencing all three.
    assert plan["run_first"] == [
        {
            "file": "tests/test_service.py",
            "depth": 1,
            "symbols": ["service.load", "util.clean", "util.Box.get"],
            "ambiguous": False,
        }
    ]
    assert plan["untested"] == []


@pytest.mark.asyncio
async def test_a_line_in_a_method_is_the_method_and_a_decorator_line_is_its_function():
    plan = await _code(
        operation="test_plan",
        locations=[_line("util.py", 13), _line("util.py", 18), _line("api.py", 4)],
    )

    assert [(symbol["name"], symbol["changed_lines"]) for symbol in plan["symbols"]] == [
        ("api.handle", 1),
        ("util.Box", 1),
        ("util.Box.get", 1),
    ]
    box = plan["symbols"][1]
    # A type's dependents are those of its methods too (enola's impact seeds).
    assert box["tests"] == [
        {"file": "tests/test_service.py", "depth": 2, "node_id": "test", "ambiguous": False}
    ]


# service.load calls "web.format", a name two symbols carry: enola could not say which,
# and the graph holds the call for each. util.lonely calls the one in web/a.ts for certain.
AMBIGUOUS_EDGES = [
    ("load", "twin_a", "ambiguous_calls", {}),
    ("load", "twin_b", "ambiguous_calls", {}),
    ("lonely", "twin_a", "calls", {}),
]


@pytest.mark.asyncio
async def test_a_reference_to_a_shared_name_counts_for_each_symbol_and_is_marked_ambiguous():
    plan = await _code(
        extra_edges=AMBIGUOUS_EDGES,
        operation="test_plan",
        locations=[_line("web/a.ts", 2), _line("web/b.ts", 2)],
    )

    first, second = plan["symbols"]
    assert (first["file"], first["name_shared_by"]) == ("web/a.ts", 1)
    # lonely for certain; load and what reaches load (handle, the test, the route, the
    # client call and its caller) only if the call meant this symbol.
    assert (first["dependents"], first["direct_dependents"]) == (7, 2)
    assert (first["ambiguous_dependents"], first["ambiguous_direct_dependents"]) == (6, 1)
    assert (second["dependents"], second["direct_dependents"]) == (6, 1)
    assert (second["ambiguous_dependents"], second["ambiguous_direct_dependents"]) == (6, 1)
    for symbol in (first, second):
        assert symbol["tests"] == [
            {"file": "tests/test_service.py", "depth": 2, "node_id": "test", "ambiguous": True}
        ]
        assert [(one["key"], one["depth"], one["ambiguous"]) for one in symbol["endpoints"]] == [
            ("GET /items", 2, True)
        ]
    # A test that may reference the symbol is not "no test", and is said to be a maybe.
    assert plan["untested"] == []
    assert plan["run_first"] == [
        {
            "file": "tests/test_service.py",
            "depth": 2,
            "symbols": ["web.format", "web.format"],
            "ambiguous": True,
        }
    ]
    assert [endpoint["ambiguous"] for endpoint in plan["endpoints"]] == [True]
    assert [
        (note["symbol"], note["file"], note["ambiguous_dependents"])
        for note in plan["not_determined"]
        if note["what"] == "references"
    ] == [("web.format", "web/a.ts", 6), ("web.format", "web/b.ts", 6)]

    # A dependent a resolved relation also reaches is counted once, and for certain.
    certain = await _code(
        extra_edges=[*AMBIGUOUS_EDGES, ("load", "twin_a", "calls", {})],
        operation="test_plan",
        locations=[_line("web/a.ts", 2)],
    )
    (symbol,) = certain["symbols"]
    assert (symbol["dependents"], symbol["ambiguous_dependents"]) == (7, 0)
    assert [test["ambiguous"] for test in symbol["tests"]] == [False]
    assert certain["not_determined"] == [
        note for note in certain["not_determined"] if note["what"] != "references"
    ]

    review = await _code(
        extra_edges=AMBIGUOUS_EDGES, operation="review", locations=[_line("web/b.ts", 2)]
    )
    (changed,) = review["where_to_look"]["changed_symbols"]
    # Three hops, review's depth: load, handle and the test, the route.
    assert (changed["dependents"], changed["ambiguous_dependents"]) == (4, 4)
    (place,) = review["where_to_look"]["places"]
    assert (place["dependents"], place["ambiguous_dependents"]) == (4, 4)
    assert review["where_to_look"]["source"] == {
        "dependents": "cognee_graph",
        "snapshot_ids": {REPO: "sha256:now"},
    }
    assert [
        (note["what"], note.get("ambiguous_dependents"))
        for note in review["where_to_look"]["not_determined"]
    ] == [("references", 4), ("findings", None)]


@pytest.mark.asyncio
async def test_an_ambiguous_reference_is_no_relation_to_any_other_operation():
    """It is counted, marked, by the change operations alone: nothing else reads a
    reference that may mean another symbol as a call."""
    impact = await _code(
        extra_edges=AMBIGUOUS_EDGES, operation="impact_analysis", target_id="twin_a"
    )
    plain = await _code(operation="impact_analysis", target_id="twin_a")
    assert impact["total_dependents"] == plain["total_dependents"] + 1  # lonely, for certain
    traversed = await _code(
        extra_edges=AMBIGUOUS_EDGES, operation="traverse", start="service.load", max_depth=1
    )
    assert "ambiguous_calls" not in json.dumps(traversed)
    assert "web.format" not in json.dumps(traversed)
    with_edges = await _code(extra_edges=AMBIGUOUS_EDGES, operation="capabilities")
    without = await _code(operation="capabilities")
    assert with_edges["counts"]["edges"] == without["counts"]["edges"] + 1


@pytest.mark.asyncio
async def test_a_symbol_sharing_its_name_that_nothing_references_is_untested():
    plan = await _code(operation="test_plan", locations=[_line("web/a.ts", 2)])

    (symbol,) = plan["symbols"]
    assert (symbol["name"], symbol["name_shared_by"], symbol["tests"]) == ("web.format", 1, [])
    assert (symbol["dependents"], symbol["ambiguous_dependents"]) == (0, 0)
    # Every reference to the name is in the graph, for each symbol carrying it: none is.
    assert [symbol["file"] for symbol in plan["untested"]] == ["web/a.ts"]
    assert [note for note in plan["not_determined"] if note["what"] == "references"] == []


@pytest.mark.asyncio
async def test_changed_test_files_and_lines_outside_symbols_are_reported_with_a_reason():
    plan = await _code(
        operation="test_plan",
        locations=[_line("tests/test_service.py", 3), _line("util.py", 5)],
    )

    assert plan["symbols"] == [] and plan["run_first"] == []
    assert plan["files_without_symbols"] == [
        {"file": "tests/test_service.py", "reason": "test_file"},
        {"file": "util.py", "reason": "outside_symbols"},
    ]


@pytest.mark.asyncio
async def test_test_plan_depth_and_repo_narrow_the_answer():
    near = await _code(operation="test_plan", locations=[_line("util.py", 2)], max_depth=1)
    assert near["max_depth"] == 1
    assert near["symbols"][0]["dependents"] == 1 and near["symbols"][0]["tests"] == []
    # The endpoint walk has its own depth (enola's): the route is still found.
    assert [endpoint["key"] for endpoint in near["endpoints"]] == ["GET /items"]

    other = await _code(operation="test_plan", locations=[_line("util.py", 2)], repo="elsewhere")
    assert other["symbols"] == []
    assert other["files_without_symbols"] == [{"file": "util.py", "reason": "not_in_graph"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, param",
    [
        ({}, "diff"),
        ({"diff": "   "}, "diff"),
        ({"diff": 7}, "diff"),
        ({"diff": "not a diff"}, "diff"),
        ({"diff": "--- a/x.py\n+++ b/x.py\n@@ bad @@\n"}, "diff"),
        ({"locations": [{"file": "util.py", "start": 0}]}, "locations"),
        ({"locations": "util.py:1"}, "locations"),
        ({"locations": [_line("util.py", 1)], "max_depth": "deep"}, "max_depth"),
    ],
)
async def test_test_plan_rejects_a_change_it_cannot_read(config, param):
    with pytest.raises(CodeSearchValidationError) as error:
        await _code(operation="test_plan", **config)

    assert (error.value.error_code, error.value.error_param) == ("invalid_argument", param)


def test_the_stored_answer_operations_draw_no_diagram():
    for operation in ("rules_for_file", "rule_proposals"):
        with pytest.raises(CodeSearchValidationError):
            CodeRetriever(config={"operation": operation, "diagram": "mermaid"})


@pytest.mark.asyncio
async def test_capabilities_lists_the_new_operations():
    operations = (await _code(operation="capabilities"))["operations"]

    assert {"test_plan", "rules_for_file", "rule_proposals", "review"} <= set(operations)


# --- review: where to look ------------------------------------------------------

FINDING = {
    "title": "Constraint util-stays-leaf violated",
    "source": "constraints",
    "evidence": [
        {"file": "util.py", "symbol": "util.clean", "line": 1},
        {"file": "other.py", "symbol": "other.far", "line": 40},
    ],
}
VERDICT = {
    "status": "regressed",
    "failures": [FINDING],
    "diff": {
        "findings_new": [FINDING],
        "facts_removed": [
            {"kind": "symbol", "name": "util.old", "file": "util.py", "line": 30},
            {"kind": "dependency", "name": "util -> os", "file": "util.py"},
        ],
    },
}


def _review_node(verdict=VERDICT):
    return (
        "review",
        {
            "type": "CodeReview",
            "name": REPO,
            "repo": REPO,
            "base": "main",
            "base_commit": "c2fcac5e",
            "reviewed_at": "2026-11-26T16:19:34+00:00",
            "enola_version": "0.5.4",
            "exit_code": 1,
            "graph_snapshot_id": "sha256:now",
            "rule_files_changed": [],
            "verdict": json.dumps(verdict),
        },
    )


@pytest.mark.asyncio
async def test_review_without_a_change_answers_as_before():
    result = await _code([_review_node()], operation="review")

    assert set(result) == {"operation", "reviews"}
    assert result["reviews"][0]["verdict"] == VERDICT


@pytest.mark.asyncio
async def test_review_with_a_change_says_where_to_look():
    result = await _code(
        [_review_node()],
        operation="review",
        locations=[_line("util.py", 2), _line("util.py", 7), _line("service.py", 2)],
    )

    assert result["reviews"][0]["verdict"] == VERDICT
    where = result["where_to_look"]
    assert where["max_depth"] == 3
    references = [
        {"list": "failures", "index": 0, "source": "constraints", "title": FINDING["title"]},
        {"list": "findings_new", "index": 0, "source": "constraints", "title": FINDING["title"]},
    ]
    assert [
        (symbol["name"], symbol["dependents"], symbol["direct_dependents"], symbol["findings"])
        for symbol in where["changed_symbols"]
    ] == [
        ("service.load", 4, 2, []),
        ("util.clean", 4, 1, references),
        ("util.lonely", 0, 0, []),
    ]
    # Most depended-on first; then what a finding names; then what was removed.
    assert [
        (
            place["symbol"],
            place["file"],
            place["line"],
            place["changed"],
            place["removed"],
            place["dependents"],
            place["direct_dependents"],
            len(place["findings"]),
        )
        for place in where["places"]
    ] == [
        ("service.load", "service.py", 1, True, False, 4, 2, 0),
        ("util.clean", "util.py", 1, True, False, 4, 1, 2),
        ("other.far", "other.py", 40, False, False, None, None, 2),
        ("util.old", "util.py", 30, False, True, None, None, 0),
    ]
    assert where["files_without_symbols"] == [] and where["not_determined"] == []


@pytest.mark.asyncio
async def test_where_to_look_without_a_stored_verdict_says_findings_are_unknown():
    result = await _code(operation="review", locations=[_line("util.py", 2)])

    assert result["reviews"] == []
    where = result["where_to_look"]
    assert [place["symbol"] for place in where["places"]] == ["util.clean"]
    assert [(note["what"], note["repo"]) for note in where["not_determined"]] == [
        ("findings", REPO)
    ]


# --- rules_for_file -------------------------------------------------------------

RULE = {
    "rule": "util-stays-leaf",
    "statement": "util must not reach service via calls",
    "because": "helpers must not know the service layer",
    "mode": "ratchet",
    "source": "enola/constraints/layers.yaml",
}
PLANNED = {
    "util.py": {
        "measured": True,
        "components": [
            {"component": "util", "source": "enola/constraints/layers.yaml", "rules": [RULE]},
            {"component": "helpers", "source": "enola-intent.yaml", "rules": [RULE]},
        ],
        "no_rule_governs": False,
        "blast_radius": {"fan_in": 1, "fan_out": 0, "in": ["service.load"]},
    },
    "notes.md": {"measured": False, "components": [], "no_rule_governs": True},
}


def _plan_node(files=PLANNED):
    return (
        "plan",
        {
            "type": "CodeRulePlan",
            "name": REPO,
            "repo": REPO,
            "planned_at": "2026-11-29T10:00:00+00:00",
            "enola_version": "0.5.4",
            "graph_snapshot_id": "sha256:then",
            "constraints_declared": True,
            "files": json.dumps(files),
        },
    )


@pytest.mark.asyncio
async def test_rules_for_file_returns_the_stored_rules_once_each():
    result = await _code([_plan_node()], operation="rules_for_file", file="/work/shop/util.py")

    assert result["operation"] == "rules_for_file" and result["file"] == "/work/shop/util.py"
    (plan,) = result["plans"]
    assert plan["planned"] is True and plan["path"] == "util.py"
    assert plan["rules"] == [{**RULE, "components": ["util", "helpers"]}]
    assert plan["components"] == PLANNED["util.py"]["components"]
    assert plan["no_rule_governs"] is False and plan["measured"] is True
    assert plan["blast_radius"] == PLANNED["util.py"]["blast_radius"]
    # The plan was made on another graph than the one loaded now.
    assert (plan["graph_snapshot_id"], plan["current_graph_snapshot_id"]) == (
        "sha256:then",
        "sha256:now",
    )
    assert plan["planned_at"] == "2026-11-29T10:00:00+00:00" and plan["enola_version"] == "0.5.4"


@pytest.mark.asyncio
async def test_a_file_the_plan_does_not_cover_is_unknown_not_ungoverned():
    planned = await _code([_plan_node()], operation="rules_for_file", file="notes.md")
    assert planned["plans"][0]["planned"] is True
    assert planned["plans"][0]["rules"] == [] and planned["plans"][0]["no_rule_governs"] is True

    missing = await _code([_plan_node()], operation="rules_for_file", file="service.py")
    (plan,) = missing["plans"]
    assert plan["planned"] is False and plan["planned_files"] == 2
    assert "rules" not in plan and "no_rule_governs" not in plan

    assert (await _code(operation="rules_for_file", file="util.py"))["plans"] == []
    other_repo = await _code([_plan_node()], operation="rules_for_file", file="util.py", repo="x")
    assert other_repo["plans"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{}, {"file": ""}, {"file": ["util.py"]}])
async def test_rules_for_file_requires_a_file(config):
    with pytest.raises(CodeSearchValidationError) as error:
        await _code([_plan_node()], operation="rules_for_file", **config)

    assert (error.value.error_code, error.value.error_param) == ("invalid_argument", "file")


# --- rule_proposals -------------------------------------------------------------


def _candidate(rank, identity, rule_id, confidence, numerator, exceptions=None):
    return {
        "type": "candidate",
        "rank": rank,
        "family": "forbid-edge",
        "kind": "symbol",
        "identity": identity,
        "statement": f"statement of {rule_id}",
        "numerator": numerator,
        "denominator": numerator + len(exceptions or []),
        "confidence": confidence,
        "exceptions": exceptions,
        "yaml": f'rules:\n  - id: "{rule_id}"\n    mode: "advisory"\n',
    }


CANDIDATES = [
    _candidate(1, "first", "api-through-service", 1, 30),
    _candidate(
        2,
        "second",
        "util stays/leaf",
        0.95,
        19,
        [{"name": "pkg/util.normalize_order", "file": "app/util.py", "detail": "calls service"}],
    ),
    _candidate(3, "third", "low-support", 0.92, 4),
]
REPORT = {"type": "mining-report", "candidates": 3, "min_support": 3, "min_confidence": 0.9}
SUPPRESSED = [{"type": "suppressed", "family": "naming", "tautological": 3}]


def _proposals_node():
    return (
        "proposals",
        {
            "type": "CodeRuleProposals",
            "name": REPO,
            "repo": REPO,
            "mined_at": "2026-11-29T10:00:00+00:00",
            "enola_version": "0.5.4",
            "graph_snapshot_id": "sha256:now",
            "report": json.dumps(REPORT),
            "candidates": json.dumps(CANDIDATES),
            "suppressed": json.dumps(SUPPRESSED),
        },
    )


@pytest.mark.asyncio
async def test_rule_proposals_returns_the_stored_candidates_by_rank():
    result = await _code([_proposals_node()], operation="rule_proposals")

    (proposals,) = result["proposals"]
    assert (proposals["repo"], proposals["mined_at"]) == (REPO, "2026-11-29T10:00:00+00:00")
    assert proposals["graph_snapshot_id"] == proposals["current_graph_snapshot_id"] == "sha256:now"
    assert proposals["report"] == REPORT and proposals["suppressed"] == SUPPRESSED
    assert (proposals["total"], proposals["excluded"], proposals["below_floors"]) == (3, 0, 0)
    assert proposals["not_shown"] == 0
    first, second, third = proposals["candidates"]
    assert [one["rank"] for one in proposals["candidates"]] == [1, 2, 3]
    # enola's record, whole, with what a client needs to write the rule.
    assert {key: first[key] for key in CANDIDATES[0]} == CANDIDATES[0]
    assert len(first["id"]) == 10 and first["id"] != second["id"]
    assert first["rule_file"] == "enola/constraints/api-through-service.yaml"
    assert (second["rule_name"], second["rule_file"]) == (
        "util-stays-leaf",
        "enola/constraints/util-stays-leaf.yaml",
    )
    assert first["lessons"] == [] and third["lessons"] == []


@pytest.mark.asyncio
async def test_rule_proposals_filters_counts_and_puts_related_lessons_first():
    everything = await _code([_proposals_node()], operation="rule_proposals")
    first_id = everything["proposals"][0]["candidates"][0]["id"]
    by_file = {"id": "l1", "files": ["/work/shop/app/util.py"], "body": "keep helpers pure"}
    by_name = {"id": "l2", "symbols": [{"name": "x.normalize_order"}], "body": ""}
    by_word = {"id": "l3", "body": "never call normalize_order from routes"}
    unrelated = {"id": "l4", "files": ["app/api.py"], "body": "normalize_orders is fine"}

    result = await _code(
        [_proposals_node()],
        operation="rule_proposals",
        exclude=[first_id],
        min_support=5,
        min_confidence=0.9,
        lessons=[by_file, by_name, by_word, unrelated],
    )

    (proposals,) = result["proposals"]
    assert (proposals["total"], proposals["excluded"], proposals["below_floors"]) == (3, 1, 1)
    (candidate,) = proposals["candidates"]
    assert candidate["rank"] == 2 and candidate["lessons"] == [by_file, by_name, by_word]

    ranked = await _code(
        [_proposals_node()], operation="rule_proposals", lessons=[by_word], limit=2
    )
    (proposals,) = ranked["proposals"]
    # The candidate a lesson relates to comes first; what the limit left out is counted.
    assert [one["rank"] for one in proposals["candidates"]] == [2, 1]
    assert proposals["not_shown"] == 1


@pytest.mark.asyncio
async def test_rule_proposals_of_a_repository_never_mined_is_empty():
    assert (await _code(operation="rule_proposals"))["proposals"] == []
    narrowed = await _code([_proposals_node()], operation="rule_proposals", repo="elsewhere")
    assert narrowed["proposals"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config, param",
    [
        ({"limit": 0}, "limit"),
        ({"limit": "5"}, "limit"),
        ({"min_support": 0}, "min_support"),
        ({"min_confidence": 2}, "min_confidence"),
        ({"exclude": 7}, "exclude"),
        ({"lessons": "none"}, "lessons"),
        ({"lessons": ["text"]}, "lessons"),
    ],
)
async def test_rule_proposals_rejects_bad_arguments(config, param):
    with pytest.raises(CodeSearchValidationError) as error:
        await _code([_proposals_node()], operation="rule_proposals", **config)

    assert (error.value.error_code, error.value.error_param) == ("invalid_argument", param)


@pytest.mark.asyncio
async def test_stored_answers_stay_out_of_fact_operations_and_counts():
    plain = await _code(operation="capabilities")
    stored = await _code(
        [_review_node(), _plan_node(), _proposals_node()], operation="capabilities"
    )

    assert stored["counts"] == plain["counts"]


# --- impact by area ------------------------------------------------------------


@pytest.mark.asyncio
async def test_dependents_are_counted_by_repository_area_kind_and_depth():
    plan = await _code(operation="test_plan", diff=DIFF)

    clean, lonely = plan["symbols"]
    # load (1 hop), handle and the test file (2), the route (3), the client call
    # reaching it (4) and the symbol making that call (5). An area is the
    # repository and the first directory of the file in it.
    assert clean["dependents_by"] == {
        "repo": {REPO: 5, "web": 1},
        "area": {REPO: 3, f"{REPO}/app": 1, f"{REPO}/tests": 1, "web/app": 1},
        "kind": {"route": 2, "symbol": 3, "test_ref": 1},
        "depth": {"1": 1, "2": 2, "3": 1, "4": 1, "5": 1},
    }
    empty = {"repo": {}, "area": {}, "kind": {}, "depth": {}}
    assert clean["ambiguous_dependents_by"] == empty
    assert lonely["dependents_by"] == empty
    for symbol in plan["symbols"]:
        for grouping in symbol["dependents_by"].values():
            assert sum(grouping.values()) == symbol["dependents"]
    # The change as a whole: lonely has no dependents, so it is clean's.
    assert plan["impact"] == {
        "dependents": 6,
        "direct_dependents": 1,
        "ambiguous_dependents": 0,
        "ambiguous_direct_dependents": 0,
        "dependents_by": clean["dependents_by"],
        "ambiguous_dependents_by": empty,
    }


@pytest.mark.asyncio
async def test_the_impact_of_a_change_counts_each_dependent_once_and_no_changed_symbol():
    plan = await _code(
        operation="test_plan", locations=[_line("util.py", 2), _line("service.py", 2)]
    )

    load, clean = plan["symbols"]
    assert (load["name"], load["dependents"]) == ("service.load", 5)
    assert (clean["name"], clean["dependents"]) == ("util.clean", 6)
    # load depends on clean, and both changed: the change has load's five dependents.
    assert plan["impact"]["dependents"] == 5
    assert plan["impact"]["dependents_by"]["depth"] == {"1": 2, "2": 1, "3": 1, "4": 1}


@pytest.mark.asyncio
async def test_ambiguous_dependents_are_grouped_apart():
    plan = await _code(
        extra_edges=AMBIGUOUS_EDGES, operation="test_plan", locations=[_line("web/a.ts", 2)]
    )

    (symbol,) = plan["symbols"]
    # lonely calls it for certain; load and what reaches load may mean its twin.
    assert (symbol["dependents"], symbol["ambiguous_dependents"]) == (7, 6)
    assert symbol["dependents_by"]["depth"] == {"1": 2, "2": 2, "3": 1, "4": 1, "5": 1}
    assert symbol["ambiguous_dependents_by"] == {
        "repo": {REPO: 5, "web": 1},
        "area": {REPO: 3, f"{REPO}/app": 1, f"{REPO}/tests": 1, "web/app": 1},
        "kind": {"route": 2, "symbol": 3, "test_ref": 1},
        "depth": {"1": 1, "2": 2, "3": 1, "4": 1, "5": 1},
    }
    assert plan["impact"]["ambiguous_dependents_by"] == symbol["ambiguous_dependents_by"]


@pytest.mark.asyncio
async def test_where_to_look_groups_the_dependents_of_each_place():
    result = await _code([_review_node()], operation="review", locations=[_line("util.py", 2)])

    where = result["where_to_look"]
    clean, far, old = where["places"]
    assert clean["dependents_by"] == where["changed_symbols"][0]["dependents_by"]
    assert clean["dependents_by"]["area"] == {REPO: 3, f"{REPO}/tests": 1}
    assert where["impact"]["dependents"] == clean["dependents"] == 4
    # A place that is no changed symbol has no counts.
    assert (far["dependents_by"], old["ambiguous_dependents_by"]) == (None, None)


# --- blind spots ---------------------------------------------------------------

QUALITY = {
    "files_seen": 9,
    "files_parsed": 6,
    "skipped_sample": [".git/ (glob: **/.git/**)", "vendor/lib.py (glob: **/vendor/**)"],
    "parse_errors": 1,
    "parse_error_sample": [{"extractor": "python", "file": "broken.py", "msg": "syntax error"}],
    "census": {
        "excluded_kinds": {".zig": 2},
        "top_skip_causes": [{"cause": "claimed by python, no facts emitted", "count": 1}],
    },
}


def _repository(**fields):
    return (
        "repo",
        {"type": "CodeRepository", "name": REPO, "last_snapshot_id": "sha256:now", **fields},
    )


@pytest.mark.asyncio
async def test_blind_spots_say_what_the_graph_did_not_see_of_the_change():
    plan = await _code(
        [
            _repository(
                last_receipt=json.dumps({"enola_version": "0.5.4", "quality": QUALITY}),
                last_relation_gaps={
                    "unresolved": {"imports": 4, "calls": 0},
                    "ambiguous": {"calls": 1},
                    "ambiguous_kept": {},
                    "malformed": 0,
                },
            ),
            _node(
                "account",
                "CodeExtractionAccount",
                "python:calls",
                unresolved_calls=7,
                unresolved_imports=0,
                parsed_with_errors=["util.py"],
            ),
        ],
        operation="test_plan",
        locations=[
            _line("util.py", 2),
            _line("native/fast.zig", 1),
            _line("/work/shop/broken.py", 3),
            _line("vendor/lib.py", 1),
            _line("notes.md", 1),
        ],
    )

    assert [entry["reason"] for entry in plan["files_without_symbols"]] == ["not_in_graph"] * 4
    spots = plan["blind_spots"]
    assert spots["repositories"] == [
        {
            "repo": REPO,
            "files": {"seen": 9, "parsed": 6, "not_parsed": 3},
            "skip_causes": QUALITY["census"]["top_skip_causes"],
            "excluded_kinds": {".zig": 2},
            "parse_errors": 1,
            "parse_error_sample": QUALITY["parse_error_sample"],
            # Zero counts are not listed.
            "relations": {"unresolved": {"imports": 4}, "ambiguous": {"calls": 1}},
            "extraction": [
                {"name": "python:calls", "unresolved_calls": 7, "parsed_with_errors": ["util.py"]}
            ],
        }
    ]
    # Only the files a receipt names a cause for: notes.md stays unexplained.
    assert [(spot["file"], spot["cause"], spot["detail"]) for spot in spots["files"]] == [
        (
            "native/fast.zig",
            "no_extractor",
            "enola has no extractor for .zig files (2 in this repository)",
        ),
        ("/work/shop/broken.py", "parse_error", "python: syntax error"),
        ("vendor/lib.py", "ignored", "glob: **/vendor/**"),
        ("util.py", "parsed_with_errors", "python:calls read it only in part"),
    ]
    assert spots["files"][0]["statement"] == (
        "native/fast.zig has no symbols in the graph because enola did not parse it: "
        "enola has no extractor for .zig files (2 in this repository)."
    )


@pytest.mark.asyncio
async def test_blind_spots_are_empty_for_a_fully_seen_repository_and_say_what_is_unknown():
    seen = await _code(
        [
            _repository(
                last_receipt={"quality": {"files_seen": 4, "files_parsed": 4, "parse_errors": 0}},
                last_relation_gaps={
                    "unresolved": {},
                    "ambiguous": {},
                    "ambiguous_kept": {},
                    "malformed": 0,
                },
            )
        ],
        operation="test_plan",
        locations=[_line("util.py", 2)],
    )
    assert seen["blind_spots"] == {"repositories": [], "files": []}

    # NODES' repository node was written without a receipt or relation counts.
    older = await _code([_review_node()], operation="review", locations=[_line("util.py", 2)])
    assert older["where_to_look"]["blind_spots"] == {
        "repositories": [{"repo": REPO, "not_recorded": ["quality", "relations"]}],
        "files": [],
    }


# --- diagrams ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_test_plan_draws_the_change_with_its_tests_and_endpoints():
    plan = await _code(operation="test_plan", diff=DIFF, diagram="mermaid")

    diagram = plan["diagram"]
    source = diagram["source"]
    counts = assert_mermaid_well_formed(source)
    assert (diagram["format"], diagram["view"]) == ("mermaid", "change")
    assert (counts["nodes"], counts["edges"]) == (diagram["nodes"], diagram["edges"])
    assert diagram["bound"] == {
        "diagram_depth": 1,
        "diagram_max_nodes": 40,
        "diagram_max_edges": 120,
    }
    # The changed symbols by coverage, the endpoint, the test file, the direct dependent.
    assert '(["util.clean (changed)"])' in source
    assert '(["util.lonely (changed, no test)"])' in source
    assert '>"GET /items"]' in source and '["tests/test_service.py"]' in source
    assert diagram["drawn"] == {"changed": 2, "endpoints": 1, "tests": 1, "dependents": 1}
    # Stored relations between drawn nodes; the endpoint's handler and the
    # test's way to the change run through nodes one hop further, not drawn.
    assert re.search(r'n\d+ -- "calls" --> n0\n', source)
    assert source.count('-- "2 hops" -->') == 1 and source.count('-- "calls" -->') == 2
    for role in ("changed", "untested", "endpoint", "test", "dependent", "collapsed", "note"):
        assert f"classDef {role} " in source
    # Grouped by package, and what is not drawn is counted, in the block and the picture.
    assert 'subgraph repo0["shop"]' in source and 'subgraph repo2["shop/tests"]' in source
    assert diagram["not_drawn"] == {
        "nodes": 3,
        "beyond_diagram_depth": 3,
        "over_diagram_max_nodes": 0,
        "edges": 0,
    }
    # handle, the symbol making the client call, and the client route.
    assert diagram["collapsed"] == [
        {"group": group, "count": 1, "changed": 0, "endpoints": 0, "tests": 0, "dependents": 1}
        for group in (REPO, f"{REPO}/app", "web/app")
    ]
    assert '["+1 more in shop"]' in source and '["+1 more in web/app"]' in source
    assert '["Not drawn: 3 dependent(s) more than 1 hop(s) away"]' in source
    assert set(diagram["legend"]) >= {"changed", "untested", "test", "endpoint", "ambiguous"}

    again = await _code(operation="test_plan", diff=DIFF, diagram=True)
    assert again["diagram"]["source"] == source
    assert "diagram" not in await _code(operation="test_plan", diff=DIFF)


@pytest.mark.asyncio
async def test_a_deeper_diagram_draws_the_relations_the_walk_followed():
    plan = await _code(operation="test_plan", diff=DIFF, diagram="mermaid", diagram_depth=10)

    diagram = plan["diagram"]
    assert_mermaid_well_formed(diagram["source"])
    assert diagram["not_drawn"]["nodes"] == 0 and diagram["collapsed"] == []
    assert "Not drawn" not in diagram["source"] and "more in" not in diagram["source"]
    for relation in ("calls", "handled_by", "reaches_route", "makes_request"):
        assert f'-- "{relation}" -->' in diagram["source"]
    assert "hops" not in diagram["source"]


@pytest.mark.asyncio
async def test_a_bound_collapses_what_it_leaves_out_and_says_how_much():
    plan = await _code(
        operation="test_plan",
        locations=[_line("util.py", 2), _line("util.py", 7), _line("service.py", 2)],
        diagram="mermaid",
        diagram_depth=10,
        diagram_max_nodes=4,
        diagram_max_edges=1,
    )

    diagram = plan["diagram"]
    counts = assert_mermaid_well_formed(diagram["source"])
    # Three changed symbols and the endpoint are drawn; the rest is counted.
    assert diagram["drawn"] == {"changed": 3, "endpoints": 1, "tests": 0, "dependents": 0}
    assert diagram["not_drawn"]["over_diagram_max_nodes"] == 4
    assert diagram["not_drawn"]["edges"] > 0 and counts["edges"] == 1
    assert sum(entry["count"] for entry in diagram["collapsed"]) == 4
    assert sum(entry["tests"] for entry in diagram["collapsed"]) == 1
    assert "4 node(s) over the limit of 4" in diagram["source"]
    assert "edge(s) over the limit of 1" in diagram["source"]
    # Every dependent of the change is either drawn or counted.
    assert (
        diagram["drawn"]["dependents"]
        + diagram["drawn"]["tests"]
        + diagram["drawn"]["endpoints"]
        + diagram["not_drawn"]["nodes"]
        == plan["impact"]["dependents"]
    )


@pytest.mark.asyncio
async def test_an_ambiguous_reference_is_drawn_dashed_and_a_type_with_its_part():
    plan = await _code(
        extra_edges=AMBIGUOUS_EDGES,
        operation="test_plan",
        locations=[_line("web/a.ts", 2), _line("util.py", 10)],
        diagram="mermaid",
    )

    source = plan["diagram"]["source"]
    assert_mermaid_well_formed(source)
    # The test file may reach it, through the ambiguous reference: not "no test".
    assert '(["web.format (changed, name shared by 1 other)"])' in source
    assert '-. "calls (ambiguous)" .->' in source
    assert "classDef ambiguous stroke-dasharray:5 5" in source
    # load calls Box.get, a method of the changed class.
    assert '(["util.Box.get (part of a changed type)"])' in source
    assert '-- "has_method" -->' in source

    dot = await _code(
        extra_edges=AMBIGUOUS_EDGES,
        operation="test_plan",
        locations=[_line("web/a.ts", 2)],
        diagram="dot",
    )
    assert dot["diagram"]["format"] == "dot"
    assert 'label="calls (ambiguous)" style=dashed' in dot["diagram"]["source"]
    assert "subgraph cluster_0 {" in dot["diagram"]["source"]
    assert 'label="shop/web";' in dot["diagram"]["source"]


@pytest.mark.asyncio
async def test_names_are_escaped_in_both_formats():
    odd = _symbol("odd", 'Vec<T>.push "x" & #1', "odd dir/a.py", 1, 3)
    caller = _symbol("caller", "caller", "odd dir/a.py", 5, 6)
    config = {"operation": "test_plan", "locations": [_line("odd dir/a.py", 2)]}

    mermaid = await _code(
        [odd, caller], [("caller", "odd", "calls", {})], diagram="mermaid", **config
    )
    assert_mermaid_well_formed(mermaid["diagram"]["source"])
    assert (
        "Vec#lt;T#gt;.push #quot;x#quot; #38; #35;1 (changed, no test)"
        in (mermaid["diagram"]["source"])
    )
    dot = await _code([odd, caller], [("caller", "odd", "calls", {})], diagram="dot", **config)
    assert 'label="Vec<T>.push \\"x\\" & #1 (changed, no test)"' in dot["diagram"]["source"]


@pytest.mark.asyncio
async def test_review_with_a_change_draws_it_and_marks_what_a_finding_names():
    result = await _code(
        [_review_node()],
        operation="review",
        locations=[_line("util.py", 2), _line("service.py", 2)],
        diagram="mermaid",
    )

    diagram = result["diagram"]
    assert_mermaid_well_formed(diagram["source"])
    assert diagram["view"] == "change"
    assert '(["util.clean (changed, 2 finding(s))"])' in diagram["source"]
    assert "classDef finding stroke:#d64545,stroke-width:4px" in diagram["source"]
    assert "review: 2 changed symbol(s), dependents within 1 of 3 hop(s)" in diagram["source"]


# --- the rules diagram ---------------------------------------------------------


def _intent(node_id, name, repo=REPO, **props):
    return _node(node_id, "CodeIntent", name, "enola/constraints/layers.yaml", repo=repo, **props)


RULES = [
    _intent("c_util", "component: util", intent_kind="component", component="util"),
    _intent("c_service", "component: service", intent_kind="component", component="service"),
    _intent("c_api", "component: api", intent_kind="component", component="api"),
    _intent("c_free", "component: free", intent_kind="component", component="free"),
    _intent(
        "r_leaf",
        "rule: util-stays-leaf",
        intent_kind="rule",
        rule="util-stays-leaf",
        forbid="util",
        to="service",
        via="calls",
        mode="ratchet",
        because="helpers must not know the service layer",
    ),
    _intent(
        "r_api",
        "rule: api-not-store",
        intent_kind="rule",
        rule="api-not-store",
        forbid_reach="api",
        to="store",
        mode="ratchet",
    ),
    _intent(
        "r_only",
        "rule: only-api-serves",
        intent_kind="rule",
        rule="only-api-serves",
        allow="service",
        only="api util",
        via="calls",
        mode="ratchet",
    ),
]
BREACH = {
    "title": "Constraint util-stays-leaf violated: util.clean -> service.load via calls",
    "source": "constraints",
    "evidence": [{"file": "util.py", "symbol": "util.clean", "fact": "service.load"}],
}
GONE = {"title": "Constraint old-rule violated: a -> b via imports", "source": "constraints"}


@pytest.mark.asyncio
async def test_review_draws_the_declared_rules_and_the_violated_one():
    verdict = {
        "status": "regressed",
        "failures": [BREACH],
        "advisories": [BREACH, GONE],
        "diff": {"findings_new": [BREACH, FINDING]},
    }
    result = await _code([*RULES, _review_node(verdict)], operation="review", diagram="mermaid")

    assert "where_to_look" not in result
    diagram = result["diagram"]
    source = diagram["source"]
    counts = assert_mermaid_well_formed(source)
    assert (diagram["view"], diagram["components"], diagram["rules"]) == ("rules", 4, 3)
    # Four declared components, one named but not declared, and the rule of another form.
    assert counts["nodes"] == diagram["nodes"] == 6
    assert '[/"store (not a declared component)"\\]' in source and '[/"free"\\]' in source
    # The violated rule: thick, crossed, red, with the offending relation.
    assert (
        '== "util-stays-leaf: must not reach via calls VIOLATED: '
        'util.clean -#gt; service.load via calls" ==x' in source
    )
    assert "linkStyle 0 stroke:#d64545,stroke-width:3px" in source
    assert '-- "api-not-store: must not reach" --x' in source
    assert '["only-api-serves: allow"]' in source and source.count('-- "allow" -->') == 3
    assert diagram["violated"] == [
        {
            "repo": REPO,
            "rule": "util-stays-leaf",
            "relations": ["util.clean -> service.load via calls"],
        }
    ]
    # The verdict names a rule the graph no longer declares: said, not drawn.
    assert diagram["violations_without_rule"] == [
        {"repo": REPO, "rule": "old-rule", "relations": ["a -> b via imports"]}
    ]
    assert diagram["not_drawn"] == {"components": 0, "rules": 0}

    dot = await _code([*RULES, _review_node(verdict)], operation="review", diagram="dot")
    assert 'penwidth=3 arrowhead=tee color="#d64545"' in dot["diagram"]["source"]


@pytest.mark.asyncio
async def test_the_rules_diagram_is_bounded_and_says_what_it_left_out():
    result = await _code(
        [*RULES, _review_node()],
        operation="review",
        diagram="mermaid",
        diagram_max_nodes=2,
        diagram_max_edges=1,
    )

    diagram = result["diagram"]
    assert_mermaid_well_formed(diagram["source"])
    # The violated rule and its two components are drawn; api and free, and
    # the other two rules, are counted.
    assert '== "util-stays-leaf: must not reach via calls VIOLATED" ==x' in diagram["source"]
    assert diagram["not_drawn"] == {"components": 2, "rules": 2}
    assert (
        '["Not drawn: 2 component(s) and 2 rule(s) over the limit of 2 nodes and 1 edges"]'
        in diagram["source"]
    )


@pytest.mark.asyncio
async def test_view_chooses_the_diagram_of_a_review():
    change = {"locations": [_line("util.py", 2)]}
    rules = await _code(
        [*RULES, _review_node()], operation="review", diagram="mermaid", view="rules", **change
    )
    assert rules["diagram"]["view"] == "rules" and "where_to_look" in rules
    drawn = await _code(
        [*RULES, _review_node()], operation="review", diagram="mermaid", view="change", **change
    )
    assert drawn["diagram"]["view"] == "change"

    # No declaration in the graph: an empty block that says so.
    empty = await _code([_review_node()], operation="review", diagram="mermaid")
    assert (empty["diagram"]["source"], empty["diagram"]["nodes"]) == (None, 0)
    assert empty["diagram"]["note"] == (
        "No components or rules are declared in the indexed code graph."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        {"operation": "review", "diagram": "mermaid", "view": "change"},
        {"operation": "review", "view": "rules"},
        {"operation": "review", "diagram": "mermaid", "view": "flows"},
        {"operation": "test_plan", "diagram": "mermaid", "view": "rules", "diff": DIFF},
        {"operation": "explore", "name": "util.clean", "diagram": "mermaid", "view": "change"},
    ],
)
async def test_a_view_the_operation_cannot_draw_is_rejected(config):
    with pytest.raises(CodeSearchValidationError) as error:
        await _code(**config)

    assert (error.value.error_code, error.value.error_param) == ("invalid_argument", "view")


@pytest.mark.asyncio
async def test_capabilities_name_the_diagram_views_and_their_bounds():
    capabilities = await _code(operation="capabilities")

    assert capabilities["diagram_views"] == {
        "review": ["change", "rules"],
        "test_plan": ["change"],
    }
    assert capabilities["diagram_bounds"]["diagram_max_nodes"] == {"default": 40, "max": 200}
