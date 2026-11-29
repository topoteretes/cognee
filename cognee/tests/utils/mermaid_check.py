"""Well-formedness of the Mermaid flowcharts cognee's CODE diagrams emit.

No Mermaid parser runs offline in the test environment, so this checks the
rules a flowchart must keep for one to accept it, over the subset
code_graph_diagram writes: a quoted YAML title, ``flowchart LR``, flat
``subgraph`` blocks, one definition per node with a unique id, edges between
defined nodes with a known arrow, class and link styles that name what
exists, and labels with no character Mermaid would read as syntax. It does
not prove the picture renders.
"""

import re

_NODE = re.compile(
    r"(n\d+)(\[\[|\(\[|\[\(|\{\{|\[/|\{|\[|>)\"([^\"]*)\"(\]\]|\]\)|\)\]|\}\}|/\]|\\\]|\}|\])"
)
_SHAPES = {
    "[[": "]]",
    "([": "])",
    "[(": ")]",
    "{{": "}}",
    "[/": ("/]", "\\]"),
    "{": "}",
    "[": "]",
    ">": "]",
}
_ARROWS = (
    r"-->|--x|-\.->|-\.-x|==>|==x"
    r'|-- "[^"]*" -->|-- "[^"]*" --x|-\. "[^"]*" \.->|-\. "[^"]*" \.-x|== "[^"]*" ==>|== "[^"]*" ==x'
)
_EDGE = re.compile(rf"(n\d+) ({_ARROWS}) (n\d+)")
_SUBGRAPH = re.compile(r'subgraph (repo\d+)\["([^"]*)"\]')
_CLASS_DEF = re.compile(r"classDef (\w+) [\w#:,.\- ]+")
_CLASS = re.compile(r"class (n\d+(?:,n\d+)*) (\w+)")
_LINK_STYLE = re.compile(r"linkStyle (\d+) [\w#:,.\- ]+")
# Text inside quotes: Mermaid's entity codes are the only use of '#', and
# '<', '>', '&' would be read as HTML.
_UNESCAPED = re.compile(r"[<>&]|#(?!\d+;|[a-z]+;)")


def assert_mermaid_well_formed(source: str) -> dict[str, int]:
    """Assert ``source`` keeps those rules; return its node, edge and subgraph counts."""
    lines = source.rstrip("\n").split("\n")
    if lines[0] == "---":
        end = lines.index("---", 1)
        assert end == 2 and re.fullmatch(r'title: "(?:[^"\\]|\\.)*"', lines[1]), lines[1]
        lines = lines[end + 1 :]
    assert lines[0] == "flowchart LR", lines[0]

    nodes: set[str] = set()
    subgraphs: set[str] = set()
    classes: set[str] = set()
    edges = 0
    styled_links = []
    in_subgraph = False
    for line in lines[1:]:
        text = line.strip()
        assert not _UNESCAPED.search("".join(re.findall(r'"([^"]*)"', text))), line
        if match := _SUBGRAPH.fullmatch(text):
            assert not in_subgraph and match[1] not in subgraphs, line
            subgraphs.add(match[1])
            in_subgraph = True
        elif text == "end":
            assert in_subgraph, "end without a subgraph"
            in_subgraph = False
        elif match := _NODE.fullmatch(text):
            closing = _SHAPES[match[2]]
            assert match[4] in closing if isinstance(closing, tuple) else match[4] == closing, line
            assert match[1] not in nodes, f"node id defined twice: {line}"
            nodes.add(match[1])
        elif match := _EDGE.fullmatch(text):
            assert not in_subgraph and {match[1], match[3]} <= nodes, line
            edges += 1
        elif match := _CLASS_DEF.fullmatch(text):
            classes.add(match[1])
        elif match := _CLASS.fullmatch(text):
            assert match[2] in classes and set(match[1].split(",")) <= nodes, line
        elif match := _LINK_STYLE.fullmatch(text):
            styled_links.append(int(match[1]))
        else:
            raise AssertionError(f"not a line of a cognee flowchart: {line!r}")
    assert not in_subgraph, "subgraph without end"
    assert all(index < edges for index in styled_links), styled_links
    return {"nodes": len(nodes), "edges": edges, "subgraphs": len(subgraphs)}
