"""Cognee graph visualization — orchestrator.

Single entry point ``cognee_network_visualization(graph_data, ...)``:

  1. Preprocesses the raw graph into a renderer-facing snapshot
     (``preprocessor.preprocess``).
  2. Reads the HTML shell from ``template.html``.
  3. Asks each view module (``views/*``) and layout module (``layouts/*``)
     to emit its JS chunk.
  4. Substitutes ``__TOKEN__`` placeholders — JS chunks first, then the
     JSON data payloads — and writes the final HTML.

The module also packages the same ``preprocess()`` output for clients
that render the graph themselves: ``build_visualization_payload``
(the full snapshot), ``build_semantic_payload`` (the on-demand semantic
layout) and ``build_brain_summary_payload`` (one dataset's preview for a
multi-dataset overview). Because all of these run the same
``preprocess()`` step, the HTML page and a JSON client show the same nodes,
links and colors for the same input.

These functions render whatever ``graph_data`` they receive; they do not
fetch the graph or check permissions. ``cognee.api.v1.visualize``
(``visualize_graph``, ``visualize_graph_json``, ``visualize_semantic_json``,
``build_brains_payload``) checks read permission on the dataset, fetches a
subgraph bounded by ``max_nodes`` unless ``full=True``, and then calls into
this module.

The split into views/ + layouts/ + preprocessor + template is the
Phase 1c refactor. It preserves the public API for backward
compatibility — every existing caller of ``cognee_network_visualization``
or ``aggregate_multi_user_graphs`` continues to work without change.
"""

import json
import os
from dataclasses import asdict

from cognee.infrastructure.files.storage.LocalFileStorage import LocalFileStorage
from cognee.modules.visualization.embedding_join import fetch_node_embeddings, select_nodes
from cognee.modules.visualization.layouts import pipeline_layout, semantic_layout
from cognee.modules.visualization.preprocessor import preprocess
from cognee.modules.visualization.semantic_clusters import compute_clusters
from cognee.modules.visualization.views import (
    inspector,
    memory_map,
    schema_view,
    semantic_map,
    story_view,
    ui_chrome,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger()


async def _semantic_payload(pre) -> tuple[dict | None, dict | None]:
    """Best-effort semantic positions + clusters. Never blocks the classic render.

    Returns ``(positions, clusters)`` or ``(None, None)`` when they can't be
    computed — in which case the semantic tab shows a friendly empty state.
    Bounded: the layout and clustering run on the same capped node sample as
    the embedding fetch (``select_nodes``).
    """
    try:
        nodes = select_nodes(pre.nodes)
        embeddings = await fetch_node_embeddings(nodes)
        if not embeddings:
            return None, None
        # PCA is the deterministic zero-dependency default; set
        # SEMANTIC_MAP_PROJECTION=umap to opt in when umap-learn is installed
        # (silently falls back to PCA when it isn't).
        method = os.environ.get("SEMANTIC_MAP_PROJECTION", "pca").strip().lower()
        positions = semantic_layout.compute_positions(nodes, pre.links, embeddings, method=method)
        clusters = compute_clusters(nodes, embeddings)
        return positions, clusters
    except Exception as exc:
        logger.warning(
            "Semantic map: payload computation failed (%s); tab shows empty state.",
            exc,
            exc_info=True,
        )
        return None, None


def build_visualization_payload(
    graph_data,
    schema_data: dict | None = None,
    search_events: list | None = None,
) -> dict:
    """JSON-safe snapshot of the graph, for a client that renders it itself.

    Runs the same ``preprocess()`` the HTML path renders from, so the two
    cannot drift on the data — only on how each packages it (template tokens
    here vs. a plain dict there). Everything in the result already passes
    through ``json.dumps`` in the HTML path via ``_safe_json_embed``, which
    is why this needs no custom encoder.

    Returns ``asdict(pre)`` in full, not the eight fields the HTML template
    turns into tokens. ``pipeline_stages``, ``edge_classes``, ``bundles``,
    ``provenance_index`` and ``has_meaningful_topological_rank`` never become
    tokens today — the view modules read them straight off ``pre`` through
    ``emit_js(pre)`` — but a client that replaces those modules needs them.

    Semantic positions/clusters are deliberately not included here; see
    ``build_semantic_payload``. Folding them in would mean every caller pays
    for the embedding fetch and PCA behind them even when the semantic tab is
    never opened, which is exactly the cost this split removes.
    """
    pre = preprocess(graph_data, schema_data=schema_data)
    return {**asdict(pre), "search_events": search_events or []}


async def build_semantic_payload(graph_data, schema_data: dict | None = None) -> dict:
    """Semantic layout for the graph, computed on demand.

    Re-runs ``preprocess()`` rather than accepting an already-built ``pre``:
    that step is cheap dict-shuffling, and keeping this function
    self-contained means a caller reaching for semantic data alone (as the
    JSON API does) never has to thread a ``pre`` through from somewhere else.
    The expensive part this isolates is ``_semantic_payload`` — fetching
    embeddings for up to 2000 nodes, then PCA (or UMAP) over them — which the
    HTML path below runs unconditionally on every render.
    """
    pre = preprocess(graph_data, schema_data=schema_data)
    positions, clusters = await _semantic_payload(pre)
    return {"semantic_positions": positions, "semantic_clusters": clusters}


def build_brain_summary_payload(dataset_name: str, graph_data) -> dict:
    """One dataset's graph, in the shape a multi-dataset overview needs.

    ``{"name", "nodes", "links", "node_set_colors"}`` — not the full
    ``build_visualization_payload`` shape, because this is meant to be called
    once per dataset a user can read (see ``visualize.build_brains_payload``)
    and schema_graph/memory_map/pipeline_stages/etc. are one dataset's worth
    of detail that an overview showing many datasets at once does not need
    multiplied by each of them.

    This is also, deliberately, the exact shape a static Business-view export
    already embeds per dataset under a top-level ``brainsData`` object keyed
    by dataset id — matching it means a client built against that export
    reads this from a live endpoint with no adaptation.
    """
    pre = preprocess(graph_data)
    return {
        "name": dataset_name,
        "nodes": pre.nodes,
        "links": pre.links,
        "node_set_colors": pre.color_maps.get("node_set", {}),
    }


_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "template.html")


def _safe_json_embed(obj) -> str:
    """JSON-encode while neutralising ``</`` so the result is safe to
    embed inside a ``<script>`` element."""
    return json.dumps(obj).replace("</", "<\\/")


def _read_template() -> str:
    with open(_TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return f.read()


async def cognee_network_visualization(
    graph_data,
    destination_file_path: str | None = None,
    schema_data: dict | None = None,
    search_events: list | None = None,
) -> str:
    """Render the graph to a self-contained HTML file and return the HTML.

    The page holds the Graph, Schema, Memory and Semantic tabs, all built
    from one preprocessed snapshot, with the graph data embedded in the
    file. It opens directly in a browser without a Cognee server; the
    browser loads D3 from ``d3js.org``. The Semantic tab is best-effort:
    when node embeddings cannot be fetched or projected, the tab shows an
    empty state and the rest of the page still renders.

    This function neither fetches the graph nor checks permissions. Use
    ``visualize_graph`` to render a dataset with a read-permission check
    and a bounded fetch;
    call this directly when you already hold ``graph_data`` (for example
    from ``aggregate_multi_user_graphs`` or a custom pipeline).

    Args:
        graph_data: ``(nodes_data, edges_data)`` tuple as produced by
            ``GraphDBInterface.get_graph_data()``.
        destination_file_path: Where to write the HTML.  Defaults to
            ``~/graph_visualization.html``. Missing parent directories are
            created, and an existing file at the path is overwritten.
        schema_data: Optional pre-built schema payload.  When absent, the
            preprocessor derives a type-graph from the nodes/links it sees.
        search_events: Optional list of operation events shown on the Memory
            tab's timeline. Two kinds::

                {"kind": "search", "time": "2026-06-10T10:31:02",
                 "qa_id": "...", "question": "...", "answer": "...",
                 "node_ids": ["uuid", ...], "edge_ids": ["uuid", ...]}

                {"kind": "improve", "time": "...", "qa_id": "...",
                 "question": "...", "rating": 5, "feedback_text": "...",
                 "applied": true,
                 "node_ids": ["uuid", ...], "edge_ids": ["uuid", ...]}

            ``search`` renders a retrieval spotlight; ``improve`` renders a
            reinforcement overlay (the elements whose feedback_weight the
            rated answer updated — green for positive ratings, amber for
            negative). Entries without ``kind`` default to ``search``.

            No cache is read here — ``visualize_graph(include_session_events
            =True)`` collects these automatically from the session layer via
            ``cognee.modules.visualization.session_events``; pass them
            explicitly only for custom pipelines.

    Returns:
        The full HTML as a string.
    """
    pre = preprocess(graph_data, schema_data=schema_data)

    # Best-effort semantic layout; guarded so it never blocks the classic render.
    semantic_positions, semantic_clusters = await _semantic_payload(pre)

    html = _read_template()

    # 1) JS chunks: ordered so the first script block (ui_chrome + schema)
    #    runs before the main story-view IIFE in the second block.
    html = html.replace("__UI_CHROME_JS__", ui_chrome.emit_js(pre))
    html = html.replace("__SCHEMA_VIEW_JS__", schema_view.emit_js(pre))
    html = html.replace("__STORY_VIEW_JS__", story_view.emit_js(pre))
    html = html.replace("__PIPELINE_LAYOUT_JS__", pipeline_layout.emit_js(pre))
    html = html.replace("__INSPECTOR_JS__", inspector.emit_js(pre))
    html = html.replace("__MEMORY_VIEW_JS__", memory_map.emit_js(pre))
    html = html.replace("__SEMANTIC_LAYOUT_JS__", semantic_layout.emit_js(pre))
    html = html.replace("__SEMANTIC_VIEW_JS__", semantic_map.emit_js(pre))

    # 2) Data tokens: substituted last so JSON-embedded ``__SCHEMA_GRAPH_DATA__``
    #    inside the schema JS chunk gets resolved correctly.
    html = html.replace("__NODES_DATA__", _safe_json_embed(pre.nodes))
    html = html.replace("__LINKS_DATA__", _safe_json_embed(pre.links))
    html = html.replace("__TASK_COLORS__", _safe_json_embed(pre.color_maps["task"]))
    html = html.replace("__PIPELINE_COLORS__", _safe_json_embed(pre.color_maps["pipeline"]))
    html = html.replace("__NODESET_COLORS__", _safe_json_embed(pre.color_maps["node_set"]))
    html = html.replace("__USER_COLORS__", _safe_json_embed(pre.color_maps["user"]))
    html = html.replace(
        "__SCHEMA_DATA__",
        _safe_json_embed(schema_data) if schema_data else "null",
    )
    html = html.replace(
        "__SCHEMA_GRAPH_DATA__",
        _safe_json_embed(pre.schema_graph or {"nodes": [], "links": []}),
    )
    # Unconditional, JSON-fallback substitutions: a leaked __MEMORY_DATA__ /
    # __SEARCH_EVENTS__ token would fail the no-placeholder assembly test.
    html = html.replace("__MEMORY_DATA__", _safe_json_embed(pre.memory_map or {}))
    html = html.replace("__SEARCH_EVENTS__", _safe_json_embed(search_events or []))
    # Semantic tokens: null when there are no embeddings, so the tab renders a
    # friendly empty state without leaving a placeholder behind.
    html = html.replace(
        "__SEMANTIC_POSITIONS__",
        _safe_json_embed(semantic_positions) if semantic_positions else "null",
    )
    html = html.replace(
        "__SEMANTIC_CLUSTERS__",
        _safe_json_embed(semantic_clusters) if semantic_clusters else "null",
    )

    if not destination_file_path:
        destination_file_path = os.path.join(os.path.expanduser("~"), "graph_visualization.html")

    dir_path = os.path.dirname(destination_file_path)
    file_name = os.path.basename(destination_file_path)
    file_storage = LocalFileStorage(dir_path)
    await file_storage.store(file_name, html, overwrite=True)

    logger.info(f"Graph visualization saved as {destination_file_path}")

    return html


async def aggregate_multi_user_graphs(user_dataset_pairs):
    """Aggregate graph data from multiple user+dataset pairs into a single graph.

    Each pair's graph is read inside its own database context
    (``set_database_global_context_variables``), so datasets stored in
    separate per-user or per-dataset databases can be shown together. Pass
    the result to ``cognee_network_visualization``; the ``source_user`` tag
    feeds the page's per-user colors, so a reader can see whose data each
    node came from.

    A node id seen in several pairs is kept once, from the first pair that
    contains it. An edge is kept once per ``(source, target, relation)``.
    This function does not check permissions; the caller must pass only
    pairs that the viewer may read.

    Args:
        user_dataset_pairs: list of ``(user, dataset)`` tuples where ``user``
            is a User model instance and ``dataset`` is a Dataset model instance.

    Returns:
        A tuple ``(nodes_data, edges_data)`` in the same format as
        ``get_graph_data()``, with nodes tagged with ``source_user`` from
        the owning user's email.
    """
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.databases.graph import get_graph_engine

    all_nodes: dict = {}
    all_edges: list = []
    seen_edges: set = set()

    for user, dataset in user_dataset_pairs:
        async with set_database_global_context_variables(dataset.id, user.id):
            graph_engine = await get_graph_engine()
            nodes_data, edges_data = await graph_engine.get_graph_data()

            user_label = getattr(user, "email", None) or str(user.id)

            for node_id, node_info in nodes_data:
                node_key = str(node_id)
                if node_key not in all_nodes:
                    node_info = (
                        dict(node_info) if not isinstance(node_info, dict) else node_info.copy()
                    )
                    if not node_info.get("source_user"):
                        node_info["source_user"] = user_label
                    all_nodes[node_key] = (node_id, node_info)

            for edge in edges_data:
                source, target, relation = edge[0], edge[1], edge[2]
                edge_key = (str(source), str(target), relation)
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    all_edges.append(edge)

    return (list(all_nodes.values()), all_edges)
