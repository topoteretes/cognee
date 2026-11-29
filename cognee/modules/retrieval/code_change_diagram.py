"""Node/edge views of a change and of the declared rules, for the diagram renderers.

``test_plan`` and ``review`` answer with lists and counts, not a graph. When a
caller asks them for a diagram, these functions lay their answer out as nodes
and edges the renderers of code_graph_diagram draw:

- ``change_view``: the changed symbols, what depends on them, the test files
  that reference them and the endpoints that reach them.
- ``rules_view``: the declared components and the declared rules between
  them, with the rules the stored check verdict reports as violated.

A picture of a large change is unreadable, and a renderer refuses one past its
size limits (GitHub's Mermaid: 500 edges, 50,000 characters). Both views are
therefore bounded (``DIAGRAM_BOUNDS``), and whatever a bound keeps out is
counted in the diagram block and named inside the picture: never dropped
without a word.
"""

from __future__ import annotations

import posixpath
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from cognee.modules.retrieval.code_graph_diagram import render_dot, render_mermaid

DIAGRAM_VIEWS = ("change", "rules")
# How much of a change a diagram draws, as the request parameters of the same
# names: dependents this many hops from a changed symbol are drawn one by one
# (the walk itself goes max_depth hops; the rest is collapsed per package),
# and at most this many nodes and edges.
DIAGRAM_BOUNDS: dict[str, dict[str, int]] = {
    "diagram_depth": {"default": 1, "max": 10},
    "diagram_max_nodes": {"default": 40, "max": 200},
    "diagram_max_edges": {"default": 120, "max": 500},
}
CHANGE_LEGEND = {
    "changed": "a changed symbol that a test file references",
    "untested": "a changed symbol no test file references within max_depth hops",
    "part": "a method or constructor of a changed type, which the walk also starts from",
    "dependent": "a symbol or fact that depends on the change",
    "test": "a test file that references the change",
    "endpoint": "a served route whose handler is or reaches the change",
    "ambiguous": "dashed: reached only through a reference to a name several symbols carry",
    "finding": "red border: a failure or new finding of the stored check verdict names it",
    "collapsed": "what the bound keeps out of the picture, counted per package",
}
RULES_LEGEND = {
    "component": "a declared component",
    "finding": "red: the stored check verdict reports the rule as violated",
    "collapsed": "what the bound keeps out of the picture, counted",
}
_VIOLATED_STROKE = "#d64545"
# What a relation the walk does not follow, or that says where a fact lives.
_UNDRAWN_RELATIONS = frozenset({"evidences", "part_of"})
# enola's title of a broken declared rule: the rule id and the offending relation.
_VIOLATION_TITLE = re.compile(r"Constraint (?P<rule>\S+) violated(?:: (?P<relation>.+))?")
# The props of a rule fact that say nothing about which components it relates.
_RULE_COMMON_PROPS = frozenset(
    {"rule", "mode", "because", "intent_kind", "source", "via", "exempt", "owns", "recipe"}
    | {"instance"}
)


def package_of(repo: str, file_path: str) -> str:
    """The package a diagram groups a fact under: its repository and its file's directory.

    The file is taken relative to the repository (a cluster load stores it
    with the repository's label in front); a file at the root, or a fact
    without one, is under the repository alone.
    """
    directory = posixpath.dirname(file_path.removeprefix(repo + "/"))
    return f"{repo}/{directory}" if directory else repo


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}(s)"


def change_view(
    graph: Any,
    *,
    title: str,
    changed: list[dict[str, Any]],
    seeds: Iterable[str],
    depths: Mapping[str, int],
    unsure: set[str],
    reach: Mapping[str, int],
    routes: Mapping[str, dict[str, Any]],
    named: Mapping[str, int],
    endpoint_relations: frozenset[str],
    bounds: Mapping[str, int],
) -> dict[str, Any]:
    """The change as nodes and edges, within ``bounds``.

    ``changed`` are the changed symbols (``node_id``, ``tested``,
    ``name_shared_by``), ``seeds`` what the walk started from
    (them, and a changed type's methods and constructor), ``depths`` and
    ``unsure`` the walk back from all of them (``_dependent_depths``),
    ``reach`` the same walk over ``endpoint_relations`` and ``routes`` the
    served routes it found (route id -> ``handler_id``, ``key``,
    ``ambiguous``), ``named`` the node ids a failing finding names with how
    many name each.

    Drawn one by one, in this order until ``diagram_max_nodes`` is reached:
    the changed symbols, the endpoints, the test files, the parts of changed
    types a dependent refers to, then the dependents nearest first up to
    ``diagram_depth`` hops. An edge is a stored relation between two drawn
    nodes (dashed for a reference enola could not tie to one symbol). A drawn
    test file or endpoint whose way to the change runs through nodes that are
    not drawn gets one edge to the first drawn node on that way, labelled with
    its length in hops. Everything else is counted per package in a
    ``+N more in <package>`` node, and in the view's ``not_drawn`` and
    ``collapsed``.
    """
    depth_limit = bounds["diagram_depth"]
    max_nodes = bounds["diagram_max_nodes"]
    max_edges = bounds["diagram_max_edges"]
    seed_ids = set(seeds)
    changed_by_id = {symbol["node_id"]: symbol for symbol in changed}

    def node_type(node_id: str) -> str:
        return str(graph.nodes[node_id].get("type") or "")

    def followed(relation: str) -> bool:
        return relation not in _UNDRAWN_RELATIONS

    tests = sorted(
        (
            node_id
            for node_id in depths
            if node_id not in seed_ids and node_type(node_id) == "CodeTestReference"
        ),
        key=lambda node_id: (depths[node_id], graph.node_sort_key(node_id)),
    )
    endpoints = sorted(routes, key=lambda route_id: (routes[route_id]["key"], route_id))
    test_ids = set(tests)
    special = test_ids | set(endpoints)
    parts = sorted(
        (
            node_id
            for node_id in seed_ids - set(changed_by_id)
            if any(
                followed(edge["type"]) and depths.get(edge["source_id"], 0) > 0
                for edge in graph.reverse.get(node_id, ())
            )
            or any(depths.get(source_id, 0) > 0 for source_id, _relation in _unsure(graph, node_id))
        ),
        key=graph.node_sort_key,
    )
    dependents = sorted(
        (
            node_id
            for node_id, depth in depths.items()
            if depth > 0 and node_id not in special and node_id not in seed_ids
        ),
        key=lambda node_id: (depths[node_id], graph.node_sort_key(node_id)),
    )
    near = [node_id for node_id in dependents if depths[node_id] <= depth_limit]
    candidates = list(dict.fromkeys([*changed_by_id, *endpoints, *tests, *parts, *near]))
    drawn = candidates[:max_nodes]
    drawn_ids = set(drawn)

    def category(node_id: str) -> str | None:
        if node_id in changed_by_id:
            return "changed"
        if node_id in routes:
            return "endpoints"
        if node_id in seed_ids:
            # A part of a changed type is the change, not something that depends on it.
            return None
        return "tests" if node_id in test_ids else "dependents"

    beyond_depth = [node_id for node_id in dependents if depths[node_id] > depth_limit]
    over_limit = [node_id for node_id in candidates[max_nodes:] if category(node_id)]
    collapsed: dict[str, dict[str, Any]] = {}
    for node_id in [*over_limit, *beyond_depth]:
        node = graph.nodes[node_id]
        group = package_of(str(node.get("repo") or ""), graph.file_of(node))
        entry = collapsed.setdefault(
            group,
            {"group": group, "count": 0, "changed": 0, "endpoints": 0, "tests": 0, "dependents": 0},
        )
        entry["count"] += 1
        entry[category(node_id)] += 1
    collapsed_groups = sorted(
        collapsed.values(), key=lambda entry: (-entry["count"], entry["group"])
    )

    nodes = []
    for node_id in drawn:
        fact = graph.fact(node_id, include_relations=False)
        symbol = changed_by_id.get(node_id)
        marks = []
        if symbol is not None:
            roles = ["changed" if symbol["tested"] else "untested"]
            marks.append("changed" if symbol["tested"] else "changed, no test")
            if symbol["name_shared_by"]:
                roles.append("ambiguous")
                marks.append(f"name shared by {symbol['name_shared_by']} other")
        elif node_id in routes:
            roles = ["endpoint", *(["ambiguous"] if routes[node_id]["ambiguous"] else [])]
        elif node_id in seed_ids:
            roles = ["part"]
            marks.append("part of a changed type")
        else:
            roles = ["test" if node_id in test_ids else "dependent"]
            if node_id in unsure:
                roles.append("ambiguous")
        if named.get(node_id):
            roles.append("finding")
            marks.append(_plural(named[node_id], "finding"))
        label = routes[node_id]["key"] if node_id in routes else str(fact.get("name") or node_id)
        nodes.append(
            {
                "id": node_id,
                "kind": fact["kind"],
                "label": f"{label} ({', '.join(marks)})" if marks else label,
                "group": package_of(str(fact.get("repo") or ""), str(fact.get("file") or "")),
                "roles": roles,
            }
        )

    order = {node_id: index for index, node_id in enumerate(drawn)}
    edges: dict[tuple[str, str, str, bool], dict[str, Any]] = {}

    def add_edge(source_id: str, target_id: str, relation: str, **style: Any) -> None:
        key = (source_id, target_id, relation, bool(style.get("line")))
        edges.setdefault(
            key, {"source_id": source_id, "target_id": target_id, "type": relation, **style}
        )

    attached = set()
    for target_id in drawn:
        for edge in graph.reverse.get(target_id, ()):
            source_id = edge["source_id"]
            if source_id in drawn_ids and source_id != target_id and followed(edge["type"]):
                add_edge(source_id, target_id, edge["type"])
                attached.add(source_id)
        for source_id, relation in _unsure(graph, target_id):
            if source_id in drawn_ids and source_id != target_id and followed(relation):
                add_edge(
                    source_id,
                    target_id,
                    relation,
                    label=f"{relation} (ambiguous)",
                    line="dashed",
                )
                attached.add(source_id)

    # A test file or endpoint drawn without the nodes between it and the
    # change: one edge to where its way comes back into the picture.
    unsure_forward: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for target_id, references in graph.ambiguous_reverse.items():
        for source_id, relation in references:
            unsure_forward[source_id].append((target_id, relation))

    def way_back(
        start: str, hops: int, walk: Mapping[str, int], relations: Callable[[str], bool]
    ) -> dict[str, int]:
        """The drawn nodes the walk reaches first from ``start``, with the hops to each."""
        found: dict[str, int] = {}
        seen = {start}
        frontier = [start]
        while frontier:
            hops += 1
            following = []
            for node_id in frontier:
                targets = [
                    edge["target_id"]
                    for edge in graph.forward.get(node_id, ())
                    if relations(edge["type"])
                ]
                targets.extend(
                    target_id
                    for target_id, relation in unsure_forward.get(node_id, ())
                    if relations(relation)
                )
                for target_id in targets:
                    if target_id in seen or walk.get(target_id, -1) != walk[node_id] - 1:
                        continue
                    seen.add(target_id)
                    if target_id in drawn_ids:
                        found.setdefault(target_id, hops)
                    else:
                        following.append(target_id)
            frontier = following
        return found

    for node_id in drawn:
        if node_id in attached or node_id in seed_ids or node_id not in special:
            continue
        if node_id in routes:
            handler_id = routes[node_id]["handler_id"]
            targets = way_back(handler_id, 1, reach, endpoint_relations.__contains__)
        else:
            targets = way_back(node_id, 0, depths, followed)
        ambiguous = routes[node_id]["ambiguous"] if node_id in routes else node_id in unsure
        for target_id, hops in targets.items():
            add_edge(
                node_id,
                target_id,
                "reaches",
                label=f"{hops} hops" + (" (ambiguous)" if ambiguous else ""),
                **({"line": "dashed"} if ambiguous else {}),
            )

    ordered = sorted(
        edges.values(),
        key=lambda edge: (
            edge["target_id"] not in seed_ids,
            order[edge["target_id"]],
            order[edge["source_id"]],
            edge["type"],
            bool(edge.get("line")),
        ),
    )
    not_drawn = {
        "nodes": len(over_limit) + len(beyond_depth),
        "beyond_diagram_depth": len(beyond_depth),
        "over_diagram_max_nodes": len(over_limit),
        "edges": max(0, len(ordered) - max_edges),
    }

    # One node per package for what is not drawn; past the node limit the
    # smallest packages share one, so the picture stays within its bound.
    for entry in collapsed_groups[:max_nodes]:
        nodes.append(
            {
                "id": f"collapsed:{entry['group']}",
                "kind": "collapsed",
                "label": f"+{entry['count']} more in {entry['group']}",
                "group": entry["group"],
                "roles": ["collapsed"],
            }
        )
    rest = collapsed_groups[max_nodes:]
    if rest:
        nodes.append(
            {
                "id": "collapsed",
                "kind": "collapsed",
                "label": f"+{sum(entry['count'] for entry in rest)} more in "
                f"{_plural(len(rest), 'other package')}",
                "roles": ["collapsed"],
            }
        )
    caption = []
    if beyond_depth:
        caption.append(
            f"{_plural(len(beyond_depth), 'dependent')} more than {_plural(depth_limit, 'hop')} away"
        )
    if over_limit:
        caption.append(f"{_plural(len(over_limit), 'node')} over the limit of {max_nodes}")
    if not_drawn["edges"]:
        caption.append(f"{_plural(not_drawn['edges'], 'edge')} over the limit of {max_edges}")
    if caption:
        nodes.append(
            {
                "id": "note",
                "kind": "note",
                "label": "Not drawn: " + "; ".join(caption),
                "roles": ["note"],
            }
        )
    return {
        "view": "change",
        "title": title,
        "nodes": nodes,
        "edges": ordered[:max_edges],
        "report": {
            "bound": dict(bounds),
            "drawn": {
                "changed": sum(1 for node_id in drawn if node_id in changed_by_id),
                "endpoints": sum(1 for node_id in drawn if node_id in routes),
                "tests": sum(1 for node_id in drawn if node_id in test_ids),
                "dependents": sum(1 for node_id in drawn if category(node_id) == "dependents"),
            },
            "not_drawn": not_drawn,
            "collapsed": collapsed_groups,
            "legend": CHANGE_LEGEND,
        },
    }


def _unsure(graph: Any, node_id: str) -> list[tuple[str, str]]:
    """The references to a node enola could not tie to it alone: ``(source id, relation)``."""
    return graph.ambiguous_reverse.get(node_id, [])


def violated_rules(reviews: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], list[str]]:
    """``(repo, rule id)`` -> the offending relations the stored verdicts report.

    A broken declared rule is a finding of enola's ``constraints`` explainer,
    titled ``Constraint <rule> violated: <A> -> <B> via <relation>``, in the
    verdict's ``failures``, ``advisories`` or ``diff.findings_new`` (one
    breach may stand in several of them). A relation is listed once; a
    finding whose title names none gives the rule with no relation.
    """
    violated: dict[tuple[str, str], list[str]] = {}
    for review in reviews:
        verdict = review.get("verdict") if isinstance(review.get("verdict"), Mapping) else {}
        diff = verdict.get("diff") if isinstance(verdict.get("diff"), Mapping) else {}
        for findings in (
            verdict.get("failures"),
            verdict.get("advisories"),
            diff.get("findings_new"),
        ):
            for finding in findings if isinstance(findings, list) else []:
                if not isinstance(finding, Mapping) or finding.get("source") != "constraints":
                    continue
                match = _VIOLATION_TITLE.fullmatch(str(finding.get("title") or ""))
                if match is None:
                    continue
                relations = violated.setdefault((str(review.get("repo")), match["rule"]), [])
                if match["relation"] and match["relation"] not in relations:
                    relations.append(match["relation"])
    return violated


def rules_view(
    graph: Any,
    *,
    in_repo: Callable[[str], bool],
    reviews: Iterable[Mapping[str, Any]],
    bounds: Mapping[str, int],
) -> dict[str, Any]:
    """The declared components and rules of the repositories, and which are violated.

    Both are read off the graph: enola compiles a repository's declaration
    files into ``intent`` facts (``component: <name>`` and ``rule: <id>``)
    with every snapshot, so they are those of the tree last indexed. A rule
    that forbids one component reaching another (``forbid`` or
    ``forbid_reach`` with ``to``) is an edge between the two, ending in a
    cross. A rule of another form is a node of its own, linked to the
    components its declaration names. A rule the stored verdict reports as
    violated (``violated_rules``) is drawn thick and red, labelled with the
    offending relation.

    Components past ``diagram_max_nodes`` and rules past ``diagram_max_edges``
    are left out, those of violated rules last; both are counted in
    ``not_drawn`` and in a note inside the picture. A violation naming a rule the graph does not
    declare (the rules changed since the index) is listed in
    ``violations_without_rule``.
    """
    max_nodes = bounds["diagram_max_nodes"]
    max_edges = bounds["diagram_max_edges"]
    violated = violated_rules(reviews)
    components: dict[tuple[str, str], str] = {}
    rules = []
    for node_id in sorted(graph.by_type.get("CodeIntent", ()), key=graph.node_sort_key):
        node = graph.nodes[node_id]
        repo = str(node.get("repo") or "")
        properties = graph.properties_of(node)
        if not in_repo(repo):
            continue
        if properties.get("intent_kind") == "component" and properties.get("component"):
            components.setdefault((repo, str(properties["component"])), node_id)
        elif properties.get("intent_kind") == "rule" and properties.get("rule"):
            rules.append((repo, str(properties["rule"]), properties))
    declared = {(repo, rule_id) for repo, rule_id, _properties in rules}
    # One subgraph per repository when the declarations are of several.
    grouped = len({repo for repo, _name in components} | {rule[0] for rule in rules}) > 1
    # Violated rules first, so a bound leaves out the ones that hold.
    rules.sort(key=lambda rule: ((rule[0], rule[1]) not in violated, rule[0], rule[1]))

    nodes: dict[str, dict[str, Any]] = {}
    edges = []
    components_left_out: set[str] = set()
    rules_left_out = 0

    def component(repo: str, name: str, breached: bool) -> str | None:
        """The node of a component a rule names, drawn if the node limit allows."""
        node_id = components.get((repo, name)) or f"undeclared:{repo}:{name}"
        if node_id not in nodes:
            if len(nodes) >= max_nodes:
                components_left_out.add(node_id)
                return None
            label = name if (repo, name) in components else f"{name} (not a declared component)"
            nodes[node_id] = {
                "id": node_id,
                "kind": "intent",
                "label": label,
                "group": repo if grouped else None,
                "roles": ["component"],
            }
        if breached and "finding" not in nodes[node_id]["roles"]:
            nodes[node_id]["roles"].append("finding")
        return node_id

    for repo, rule_id, properties in rules:
        relations = violated.get((repo, rule_id))
        breached = relations is not None
        style: dict[str, Any] = {}
        state = ""
        if breached:
            style = {"line": "thick", "stroke": _VIOLATED_STROKE}
            state = " VIOLATED"
            if relations:
                more = f" (+{len(relations) - 1} more)" if len(relations) > 1 else ""
                state += f": {relations[0]}{more}"
        source = properties.get("forbid") or properties.get("forbid_reach")
        if len(edges) >= max_edges:
            rules_left_out += 1
            continue
        if source and properties.get("to"):
            ends = [component(repo, str(name), breached) for name in (source, properties["to"])]
            if None in ends:
                rules_left_out += 1
                continue
            via = f" via {properties['via']}" if properties.get("via") else ""
            edges.append(
                {
                    "source_id": ends[0],
                    "target_id": ends[1],
                    "type": rule_id,
                    "label": f"{rule_id}: must not reach{via}{state}",
                    "arrow": "cross",
                    **style,
                }
            )
            continue
        # Another form (allow/only, protect, private, forbid_cycles, ...): the
        # rule as a node, tied to each declared component its props name.
        form = next(iter(sorted(set(properties) - _RULE_COMMON_PROPS)), "rule")
        mentioned = sorted(
            {
                token
                for key, value in properties.items()
                if key not in _RULE_COMMON_PROPS and isinstance(value, str)
                for token in value.split()
                if (repo, token) in components
            }
        )
        if len(nodes) >= max_nodes:
            rules_left_out += 1
            continue
        rule_node = f"rule:{repo}:{rule_id}"
        nodes[rule_node] = {
            "id": rule_node,
            "kind": "rule",
            "label": f"{rule_id}: {form}{state}",
            "group": repo if grouped else None,
            "roles": ["note", *(["finding"] if breached else [])],
        }
        for name in mentioned:
            end = component(repo, name, breached)
            if end is not None and len(edges) < max_edges:
                edges.append({"source_id": rule_node, "target_id": end, "type": form, **style})

    # Components no rule names are still part of the declaration.
    for repo, name in components:
        component(repo, name, False)
    not_drawn = {"components": len(components_left_out), "rules": rules_left_out}
    drawn = list(nodes.values())
    caption = [
        text
        for count, text in (
            (not_drawn["components"], _plural(not_drawn["components"], "component")),
            (not_drawn["rules"], _plural(not_drawn["rules"], "rule")),
        )
        if count
    ]
    if caption:
        drawn.append(
            {
                "id": "note",
                "kind": "note",
                "label": f"Not drawn: {' and '.join(caption)} over the limit of "
                f"{max_nodes} nodes and {max_edges} edges",
                "roles": ["note"],
            }
        )
    return {
        "view": "rules",
        "title": "declared rules" if components or rules else None,
        "nodes": drawn,
        "edges": edges,
        "report": {
            "bound": {key: bounds[key] for key in ("diagram_max_nodes", "diagram_max_edges")},
            "components": len(components),
            "rules": len(rules),
            "violated": [
                {"repo": repo, "rule": rule_id, "relations": list(violated[(repo, rule_id)])}
                for repo, rule_id in sorted(declared & set(violated))
            ],
            "violations_without_rule": [
                {"repo": repo, "rule": rule_id, "relations": list(violated[(repo, rule_id)])}
                for repo, rule_id in sorted(set(violated) - declared)
                if in_repo(repo)
            ],
            "not_drawn": not_drawn,
            "legend": RULES_LEGEND,
        },
    }


def render_view(view: Mapping[str, Any], diagram_format: str) -> dict[str, Any]:
    """The ``diagram`` block of a view: format, source, counts and what is not drawn."""
    block = {"format": diagram_format, "view": view["view"]}
    if not view["nodes"]:
        return {
            **block,
            "source": None,
            "nodes": 0,
            "edges": 0,
            "note": "No components or rules are declared in the indexed code graph."
            if view["view"] == "rules"
            else "The change touches no symbol of the code graph.",
            **view["report"],
        }
    renderer = render_mermaid if diagram_format == "mermaid" else render_dot
    return {
        **block,
        "source": renderer(view["nodes"], view["edges"], title=view["title"]),
        "nodes": len(view["nodes"]),
        "edges": len(view["edges"]),
        **view["report"],
    }
