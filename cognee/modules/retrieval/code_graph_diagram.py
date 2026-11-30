"""Render a CODE search result as an architecture diagram (Mermaid or Graphviz DOT).

Every ``SearchType.CODE`` operation returns structured facts and edges. When
the caller asks for one (``code_query={"diagram": "mermaid"}``), the same
result is additionally rendered as diagram source text, so a UI, a README,
an agent's reply or a chat client can show the architecture instead of a
JSON blob. Rendering is deterministic and purely textual: the same result
always produces byte-identical source, and nothing here talks to a model,
a database or the network.

Mermaid is the default because it renders natively on GitHub, in most docs
sites and chat clients; DOT is for Graphviz tooling.

``test_plan`` and ``review`` have no node/edge graph in their answer, so they
hand the renderers a view of it (code_change_diagram): nodes that carry a
``label``, a ``group`` (drawn as a subgraph) and ``roles`` (drawn as styles),
and edges that carry a ``line`` (dashed, thick), an ``arrow`` (cross) and a
``stroke``. A node or edge without those fields is drawn as before.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

DIAGRAM_FORMATS = ("mermaid", "dot")

# Fact kinds -> Mermaid node shape (open, close) and Graphviz shape name.
_MERMAID_SHAPES = {
    "module": ("[[", "]]"),
    "symbol": ("([", "])"),
    "route": (">", "]"),
    "storage": ("[(", ")]"),
    "dependency": ("{{", "}}"),
    "service": ("[/", "/]"),
    "insight": ("{", "}"),
    "intent": ("[/", "\\]"),
    "repository": ("[[", "]]"),
}
_DOT_SHAPES = {
    "module": "component",
    "symbol": "ellipse",
    "route": "cds",
    "storage": "cylinder",
    "dependency": "hexagon",
    "service": "box3d",
    "insight": "diamond",
    "intent": "parallelogram",
    "repository": "folder",
}
_ROOT_MODULE_LABEL = "(root)"
# What a node is in a change or rules view, as (Mermaid classDef, Graphviz
# attributes). A node may carry several; they are applied in this order, so a
# later one wins where two set the same property (a finding's red border over
# a changed symbol's).
ROLE_STYLES = {
    "dependent": ("fill:#eef2f7,stroke:#6b7a8f", 'style=filled fillcolor="#eef2f7"'),
    "component": ("fill:#eef2f7,stroke:#6b7a8f", 'style=filled fillcolor="#eef2f7"'),
    "changed": (
        "fill:#ffe8b3,stroke:#b36b00,stroke-width:3px",
        'style=filled fillcolor="#ffe8b3" color="#b36b00" penwidth=3',
    ),
    "untested": (
        "fill:#ffd6d6,stroke:#c0392b,stroke-width:3px",
        'style=filled fillcolor="#ffd6d6" color="#c0392b" penwidth=3',
    ),
    "part": ("fill:#fff4d6,stroke:#b36b00", 'style=filled fillcolor="#fff4d6" color="#b36b00"'),
    "test": ("fill:#d9f2d9,stroke:#2e7d32", 'style=filled fillcolor="#d9f2d9" color="#2e7d32"'),
    "endpoint": ("fill:#d6e9ff,stroke:#1f5fa8", 'style=filled fillcolor="#d6e9ff" color="#1f5fa8"'),
    "collapsed": (
        "fill:#f5f5f5,stroke:#999999,stroke-dasharray:2 2",
        'style="filled,dotted" fillcolor="#f5f5f5" color="#999999"',
    ),
    "note": ("fill:#fffbe6,stroke:#999999", 'style=filled fillcolor="#fffbe6" color="#999999"'),
    "ambiguous": ("stroke-dasharray:5 5", 'style="filled,dashed"'),
    "finding": ("stroke:#d64545,stroke-width:4px", 'color="#d64545" penwidth=4'),
}
# How an edge of a view is drawn: Mermaid (around a label, and without one;
# the arrow head follows) and the Graphviz style.
_MERMAID_LINES = {
    None: ("--", "--", "--"),
    "dashed": ("-.", ".-", "-.-"),
    "thick": ("==", "==", "=="),
}
_DOT_LINES = {"dashed": "style=dashed", "thick": "penwidth=3"}


def _label(node: Mapping[str, Any]) -> str:
    if node.get("label") is not None:
        return str(node["label"])
    name = str(node.get("name") or node.get("id") or "")
    if node.get("kind") == "module" and name == ".":
        return _ROOT_MODULE_LABEL
    return name


def _mermaid_text(text: str) -> str:
    """Escape a node/edge label for Mermaid using its entity codes.

    '#' goes first, or the codes below would be re-escaped; '&' is escaped
    because Mermaid renders labels as HTML and would read it as an entity.
    """
    return (
        text.replace("#", "#35;")
        .replace("&", "#38;")
        .replace('"', "#quot;")
        .replace("<", "#lt;")
        .replace(">", "#gt;")
        .replace("\n", " ")
    )


def _yaml_string(text: str) -> str:
    """A double-quoted YAML scalar, for the Mermaid front-matter title.

    Mermaid HTML-escapes the title and then draws the escaped text literally
    (``Vec<T>`` shows as ``Vec&lt;T&gt;``), so angle brackets become their
    single-guillemet look-alikes, which read the same and render verbatim.
    """
    text = text.replace("<", "\u2039").replace(">", "\u203a")
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _dot_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _edge_label(edge: Mapping[str, Any]) -> str:
    if edge.get("label") is not None:
        return str(edge["label"])
    label = str(edge.get("type") or "")
    count = edge.get("count")
    if isinstance(count, int) and not isinstance(count, bool) and count > 1:
        label = f"{label} x{count}"
    return label


def _subgraphs(nodes: list[Mapping[str, Any]]) -> list[tuple[str | None, list]]:
    """The nodes as ``(subgraph label, nodes)`` in drawing order; None is no subgraph.

    A view's nodes are grouped by their ``group`` (one without stays outside);
    facts are grouped by repository when more than one is present.
    """
    if any(node.get("group") is not None for node in nodes):
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        loose = []
        for node in nodes:
            if node.get("group") is None:
                loose.append(node)
            else:
                groups[str(node["group"])].append(node)
        return [*((label, groups[label]) for label in sorted(groups)), (None, loose)]
    by_repo: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_repo[str(node.get("repo") or "")].append(node)
    if len(by_repo) > 1:
        return [(repo or "(no repo)", by_repo[repo]) for repo in sorted(by_repo)]
    return [(None, nodes)]


def _roles(nodes: list[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Each role some node carries -> the ids of its nodes, in ROLE_STYLES' order."""
    carried: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        for role in node.get("roles") or ():
            carried[role].append(str(node["id"]))
    return {role: carried[role] for role in ROLE_STYLES if role in carried}


def render_mermaid(
    nodes: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    *,
    highlight_ids: Iterable[str] = (),
    title: str | None = None,
) -> str:
    """A Mermaid ``flowchart LR`` of the given facts and edges.

    Nodes are grouped into one subgraph per repository when more than one
    repository is present (a view's by their ``group``); shapes follow the
    fact kind; highlighted nodes (the seeds, focus or path of the operation)
    get a distinct class, and a view's nodes the classes of their roles.
    """
    nodes = list(nodes)
    alias = {str(node["id"]): f"n{index}" for index, node in enumerate(nodes)}
    highlighted = [alias[node_id] for node_id in highlight_ids if node_id in alias]

    lines = []
    if title:
        # The front matter is YAML, not Mermaid text: quote it as YAML, or a
        # '#' in a title starts a comment and a ':' breaks the mapping.
        lines.extend(["---", f"title: {_yaml_string(title)}", "---"])
    lines.append("flowchart LR")

    def node_line(node: Mapping[str, Any], indent: str) -> str:
        open_shape, close_shape = _MERMAID_SHAPES.get(str(node.get("kind")), ("[", "]"))
        return f'{indent}{alias[str(node["id"])]}{open_shape}"{_mermaid_text(_label(node))}"{close_shape}'

    index = 0
    for group, members in _subgraphs(nodes):
        if group is None:
            lines.extend(node_line(node, "    ") for node in members)
            continue
        lines.append(f'    subgraph repo{index}["{_mermaid_text(group)}"]')
        lines.extend(node_line(node, "        ") for node in members)
        lines.append("    end")
        index += 1

    strokes = []
    drawn = 0
    for edge in edges:
        source = alias.get(str(edge.get("source_id")))
        target = alias.get(str(edge.get("target_id")))
        if source is None or target is None:
            continue
        label = _mermaid_text(_edge_label(edge))
        opening, closing, bare = _MERMAID_LINES[edge.get("line")]
        head = "x" if edge.get("arrow") == "cross" else ">"
        arrow = f'{opening} "{label}" {closing}{head}' if label else f"{bare}{head}"
        lines.append(f"    {source} {arrow} {target}")
        if edge.get("stroke"):
            strokes.append(f"    linkStyle {drawn} stroke:{edge['stroke']},stroke-width:3px")
        drawn += 1

    if highlighted:
        lines.append("    classDef highlight stroke:#d64545,stroke-width:3px")
        lines.append(f"    class {','.join(highlighted)} highlight")
    for role, node_ids in _roles(nodes).items():
        lines.append(f"    classDef {role} {ROLE_STYLES[role][0]}")
        lines.append(f"    class {','.join(alias[node_id] for node_id in node_ids)} {role}")
    lines.extend(strokes)
    return "\n".join(lines) + "\n"


def render_dot(
    nodes: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    *,
    highlight_ids: Iterable[str] = (),
    title: str | None = None,
) -> str:
    """A Graphviz ``digraph`` of the given facts and edges (same grouping as Mermaid)."""
    nodes = list(nodes)
    alias = {str(node["id"]): f"n{index}" for index, node in enumerate(nodes)}
    highlight = {node_id for node_id in highlight_ids if node_id in alias}

    lines = ["digraph code_graph {", "    rankdir=LR;", '    node [fontname="Helvetica"];']
    if title:
        lines.append(f'    label="{_dot_text(title)}"; labelloc=t;')

    def node_line(node: Mapping[str, Any], indent: str) -> str:
        node_id = str(node["id"])
        attributes = [
            f'label="{_dot_text(_label(node))}"',
            f"shape={_DOT_SHAPES.get(str(node.get('kind')), 'box')}",
        ]
        if node_id in highlight:
            attributes.append('color="#d64545" penwidth=3')
        # Graphviz keeps the last value of a repeated attribute, as the roles' order needs.
        attributes.extend(
            ROLE_STYLES[role][1] for role in ROLE_STYLES if role in (node.get("roles") or ())
        )
        return f"{indent}{alias[node_id]} [{' '.join(attributes)}];"

    index = 0
    for group, members in _subgraphs(nodes):
        if group is None:
            lines.extend(node_line(node, "    ") for node in members)
            continue
        lines.append(f"    subgraph cluster_{index} {{")
        lines.append(f'        label="{_dot_text(group)}";')
        lines.extend(node_line(node, "        ") for node in members)
        lines.append("    }")
        index += 1

    for edge in edges:
        source = alias.get(str(edge.get("source_id")))
        target = alias.get(str(edge.get("target_id")))
        if source is None or target is None:
            continue
        label = _dot_text(_edge_label(edge))
        attributes = [f'label="{label}"'] if label else []
        if edge.get("line"):
            attributes.append(_DOT_LINES[edge["line"]])
        if edge.get("arrow") == "cross":
            attributes.append("arrowhead=tee")
        if edge.get("stroke"):
            attributes.append(f'color="{edge["stroke"]}"')
        lines.append(
            f"    {source} -> {target} [{' '.join(attributes)}];"
            if attributes
            else f"    {source} -> {target};"
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def collect_diagram_graph(
    result: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]] | None:
    """Extract (nodes, edges, highlight_ids) from any CODE operation result.

    Each operation shapes its result differently; this is the one place that
    knows those shapes, so the renderers stay format-only. Returns None for
    results that carry no graph (``delta``).
    """
    operation = result.get("operation")
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    highlight: list[str] = []
    seen: set[str] = set()

    def add_node(fact: Any) -> None:
        if isinstance(fact, Mapping) and fact.get("id") is not None:
            node_id = str(fact["id"])
            if node_id not in seen:
                seen.add(node_id)
                nodes.append(dict(fact))

    if operation in {"explore", "traverse", "architecture", "subgraph"}:
        for fact in result.get("nodes") or []:
            add_node(fact)
        edges = [dict(edge) for edge in result.get("edges") or []]
        focus = result.get("focus")
        if isinstance(focus, Mapping):
            add_node(focus)
            highlight.append(str(focus["id"]))
        highlight.extend(
            str(fact["id"])
            for fact in result.get("nodes") or []
            if isinstance(fact, Mapping) and fact.get("depth") == 0
        )
    elif operation == "neighbors":
        # Each entry is one edge of the anchor, oriented by its direction.
        anchor = result.get("anchor")
        if isinstance(anchor, Mapping) and anchor.get("id") is not None:
            add_node(anchor)
            highlight.append(str(anchor["id"]))
            for entry in result.get("neighbors") or []:
                node = entry.get("node") if isinstance(entry, Mapping) else None
                if not isinstance(node, Mapping) or node.get("id") is None:
                    continue
                add_node(node)
                ends = (str(anchor["id"]), str(node["id"]))
                source, target = ends if entry.get("direction") == "out" else ends[::-1]
                edges.append(
                    {"source_id": source, "target_id": target, "type": entry.get("relation")}
                )
    elif operation == "find_path":
        for key in ("from", "to", "matched_to"):
            add_node(result.get(key))
        for fact in result.get("path") or []:
            add_node(fact)
            highlight.append(str(fact["id"]))
        edges = [dict(edge) for edge in result.get("edges") or []]
    elif operation == "impact_analysis":
        for key in ("targets", "impact_seeds"):
            for fact in result.get(key) or []:
                add_node(fact)
                highlight.append(str(fact["id"]))
        by_depth = result.get("by_depth") or {}
        for depth in sorted(by_depth, key=lambda value: int(value)):
            for fact in by_depth[depth]:
                add_node(fact)
        edges = [dict(edge) for edge in result.get("edges") or []]
    elif operation == "query_facts":
        for fact in result.get("facts") or []:
            add_node(fact)
        for fact in result.get("facts") or []:
            for relation in fact.get("relations") or []:
                target_id = str(relation.get("target_id"))
                if target_id in seen:
                    edges.append(
                        {
                            "source_id": str(fact["id"]),
                            "target_id": target_id,
                            "type": relation.get("type"),
                        }
                    )
    elif operation == "insights":
        for insight in result.get("insights") or []:
            add_node(insight)
            highlight.append(str(insight["id"]))
            for fact in insight.get("evidence") or []:
                add_node(fact)
                edges.append(
                    {
                        "source_id": str(insight["id"]),
                        "target_id": str(fact["id"]),
                        "type": "evidences",
                    }
                )
    else:
        return None

    # Deterministic, de-duplicated edge order regardless of how the
    # operation happened to list them.
    unique_edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in edges:
        key = (str(edge.get("source_id")), str(edge.get("target_id")), str(edge.get("type")))
        unique_edges.setdefault(key, edge)
    ordered_edges = [unique_edges[key] for key in sorted(unique_edges)]
    unique_highlight = list(dict.fromkeys(highlight))
    return nodes, ordered_edges, unique_highlight


def render_result_diagram(result: Mapping[str, Any], diagram_format: str) -> dict[str, Any]:
    """The ``diagram`` block attached to a CODE result: format, source and counts."""
    if diagram_format not in DIAGRAM_FORMATS:
        raise ValueError(f"Unsupported diagram format {diagram_format!r}.")
    collected = collect_diagram_graph(result)
    if collected is None:
        return {
            "format": diagram_format,
            "source": None,
            "nodes": 0,
            "edges": 0,
            "note": f"The {result.get('operation')!r} operation carries no graph to draw.",
        }
    nodes, edges, highlight = collected
    title = _diagram_title(result)
    renderer = render_mermaid if diagram_format == "mermaid" else render_dot
    return {
        "format": diagram_format,
        "source": renderer(nodes, edges, highlight_ids=highlight, title=title),
        "nodes": len(nodes),
        "edges": len(edges),
    }


def _diagram_title(result: Mapping[str, Any]) -> str | None:
    operation = str(result.get("operation") or "")
    if operation == "explore" and isinstance(result.get("focus"), Mapping):
        return f"explore: {result['focus'].get('name')}"
    if operation == "neighbors" and isinstance(result.get("anchor"), Mapping):
        return f"neighbors: {result['anchor'].get('name')}"
    if operation == "subgraph":
        names = [str(fact.get("name")) for fact in result.get("seeds") or []]
        return f"subgraph: {', '.join(names)}" if names else "subgraph"
    if operation == "find_path":
        source = result.get("from") or {}
        target = result.get("to") or {}
        return f"path: {source.get('name')} -> {target.get('name')}"
    if operation == "impact_analysis":
        names = [str(fact.get("name")) for fact in result.get("targets") or []]
        return f"impact of {', '.join(names)}" if names else "impact analysis"
    if operation == "architecture":
        repos = result.get("repos") or []
        return f"architecture: {', '.join(repos)}" if repos else "architecture"
    return operation or None
