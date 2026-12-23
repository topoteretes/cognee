import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncGenerator
from contextlib import aclosing
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from sqlalchemy import select

from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.data.methods import get_authorized_existing_datasets, get_datasets_graph_counts
from cognee.modules.data.models import Data
from cognee.modules.engine.models.node_set import parse_node_set_names
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models.User import User
from cognee.modules.users.permissions.methods import get_all_user_permission_datasets
from cognee.modules.visualization.cognee_network_visualization import (
    aggregate_multi_user_graphs,
    build_brain_summary_payload,
    build_semantic_payload,
    build_visualization_payload,
    cognee_network_visualization,
)
from cognee.modules.visualization.graph_stream import STREAM_CHUNK_SIZE, stream_graph_events
from cognee.modules.visualization.preprocessor import build_node_set_colors
from cognee.modules.visualization.session_events import collect_session_events
from cognee.modules.visualization.subgraph_data import (
    DEFAULT_MAX_NODES,
    DEFAULT_NEIGHBORHOOD_DEPTH,
    DEFAULT_SEED_TOP_K,
    fetch_visualization_graph_data,
)
from cognee.shared.logging_utils import ERROR, get_logger, setup_logging

logger = get_logger()


async def fetch_visualization_data(
    user: User | None = None,
    dataset: str | UUID | None = DEFAULT_DATASET_NAME,
    *,
    full: bool = False,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    recall_result: Any | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
    include_session_events: bool = True,
    session_ids: list | None = None,
) -> tuple[Any, list | None]:
    """Authorize, fetch and bound the graph data behind a visualization.

    Shared by the HTML renderer (``visualize_graph``) and the JSON payload
    builders (``visualize_graph_json``, ``visualize_semantic_json``) so every
    caller starts from the identical authorized, bounded ``graph_data`` — the
    same ``fetch_visualization_graph_data`` call, the same seed/depth/cap
    knobs, inside the same dataset-scoped database context. What each caller
    does with the result — render HTML or serialize JSON — is the only thing
    that differs from here on.

    Args, Returns: as documented on ``visualize_graph``, which this was split
    out of. Returns ``(graph_data, search_events)``.
    """
    if not user:
        user = await get_default_user()

    # Only authorize when a dataset is given. get_authorized_existing_datasets
    # expects a list, so wrap the single dataset. With no dataset the context
    # is set with None: a no-op when access control is off, and an (expected)
    # error in multi-user mode where a dataset is required.
    resolved_dataset = None
    if dataset:
        authorized = await get_authorized_existing_datasets([dataset], "read", user)
        resolved_dataset = authorized[0] if authorized else None

    graph_data = await fetch_dataset_graph_data(
        resolved_dataset,
        full=full,
        query=query,
        seed_node_ids=seed_node_ids,
        recall_result=recall_result,
        neighborhood_depth=neighborhood_depth,
        neighborhood_seed_top_k=neighborhood_seed_top_k,
        max_nodes=max_nodes,
    )

    search_events = None
    if include_session_events:
        if dataset and resolved_dataset is None:
            # A named dataset that did not resolve: missing, or the caller
            # cannot read it. get_authorized_existing_datasets reports that by
            # returning [] rather than raising, so falling through here would
            # collect with dataset_id=None and widen the listing to every
            # dataset the caller has queried. Failing a scope check must scope
            # to nothing, not to everything.
            search_events = []
        else:
            # Scope to the dataset authorized above, so this page's timeline
            # shows this dataset's activity rather than every dataset the
            # caller has queried. No dataset asked for at all leaves the
            # listing unscoped, which is all a datasetless render can show.
            search_events = await collect_session_events(
                user=user,
                session_ids=session_ids,
                dataset_id=resolved_dataset.id if resolved_dataset else None,
            )

    return graph_data, search_events


async def fetch_dataset_graph_data(
    dataset: Any | None,
    *,
    full: bool = False,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    recall_result: Any | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> Any:
    """Bounded graph read for one already-authorized dataset (or none).

    Split out of ``fetch_visualization_data`` so ``build_brains_payload`` can
    read one dataset at a time without re-running authorization on every one
    of them — it already has the authorized list from
    ``get_all_user_permission_datasets`` and would otherwise be paying for
    the same permission check twice per dataset.

    ``dataset=None`` sets the context with ``None``: a no-op when access
    control is off, and an (expected) error in multi-user mode where a
    dataset is required.
    """
    async with set_database_global_context_variables(
        dataset.id if dataset else None,
        dataset.owner_id if dataset else None,
    ):
        graph_engine = await get_graph_engine()
        return await fetch_visualization_graph_data(
            graph_engine,
            full=full,
            query=query,
            seed_node_ids=seed_node_ids,
            recall_result=recall_result,
            neighborhood_depth=neighborhood_depth,
            seed_top_k=neighborhood_seed_top_k,
            max_nodes=max_nodes,
        )


async def stream_dataset_graph(
    dataset: Any | None,
    *,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
    chunk_size: int = STREAM_CHUNK_SIZE,
) -> AsyncGenerator[tuple[str, dict[str, Any]], None]:
    """The streamed graph read for one already-authorized dataset (or none).

    The streaming counterpart of ``fetch_dataset_graph_data``: the same
    dataset-scoped database context, entered here and held until the last
    chunk, so the whole read runs in the task that iterates this generator.

    Yields ``(event, data)`` pairs in this order: one ``meta`` (the resolved
    seeds and the bounds), one ``chunk`` of compact nodes and links per store
    chunk of up to ``chunk_size`` nodes, ``summary`` events for the graph-wide
    fields, and a final ``done`` with the totals. Chunks carry only the
    compact node properties, so a large graph reaches a client in pieces
    instead of as one response holding every node with all its properties. Seeds
    are resolved as in ``visualize_graph``, except that there is no
    ``recall_result`` source and no ``full`` mode.
    """
    async with set_database_global_context_variables(
        dataset.id if dataset else None,
        dataset.owner_id if dataset else None,
    ):
        graph_engine = await get_graph_engine()
        async with aclosing(
            stream_graph_events(
                graph_engine,
                query=query,
                seed_node_ids=seed_node_ids,
                neighborhood_depth=neighborhood_depth,
                seed_top_k=neighborhood_seed_top_k,
                max_nodes=max_nodes,
                chunk_size=chunk_size,
            )
        ) as events:
            async for event in events:
                yield event


async def visualize_graph(
    destination_file_path: str | None = None,
    include_session_events: bool = True,
    session_ids: list | None = None,
    user: User | None = None,
    dataset: str | UUID | None = DEFAULT_DATASET_NAME,
    *,
    full: bool = False,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    recall_result: Any | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> str:
    """Render the knowledge graph to a self-contained HTML file.

    By default renders a bounded subgraph around relevant seed nodes rather than
    the entire graph. Seeds are chosen by priority: ``seed_node_ids`` >
    ``recall_result`` provenance > ``query`` vector hits > highest-degree nodes.
    A source that yields no seeds passes the choice to the next one, and when
    no source yields any, the page shows an empty graph. Pass ``full=True`` for
    the legacy whole-graph render.

    This connects the graph that add/cognify/remember built with how it was
    later used. Passing a recall() result shows the graph elements behind the
    answers that recorded their graph provenance. The Memory tab's timeline
    shows the recent session history of searches and rated answers (the input
    that improve() reinforces) over the same graph, with no ``search_events``
    built by hand. A named dataset is resolved through a read permission
    check, and an authorized dataset's graph is read inside that dataset's own
    database context. A dataset name that does not resolve (missing, or not the
    caller's) is read with no dataset context: with backend access control off
    that is the shared graph, and with it on the call raises; its session
    timeline is left empty.

    Args:
        destination_file_path: Where to write the HTML (default: home dir).
        include_session_events: When True (default), best-effort collect the
            backend's search and feedback history from the session layer and
            show it on the Memory tab's timeline — searches as retrieval
            spotlights, rated answers as reinforcement (improve) events.
            Collection never fails the render; an unavailable session layer
            simply yields no events.
        session_ids: Restrict event collection to these sessions. An explicit
            list is used as given and is not narrowed to ``dataset``. Defaults
            to the user's most recently active sessions *for* ``dataset``.
        user: User whose sessions are read. Defaults to the default user.
        dataset: Dataset to render, given by name or UUID. Wrapped into a
            single-element list for get_authorized_existing_datasets; the
            first authorized match selects which user+dataset database is
            visualized. Defaults to "main_dataset" (the same default used by
            add/cognify/remember). Pass None to skip dataset resolution and
            render the current context's graph.
        full: When True, render the entire graph (legacy behavior).
        query: Optional query string; its nearest vector hits seed the subgraph.
        seed_node_ids: Explicit seed node ids for neighborhood expansion.
        recall_result: A recall/search result whose graph provenance
            (``used_graph_element_ids``) seeds the subgraph — "the subgraph
            behind this answer". The list that recall() returns can be passed
            as returned; its entries that carry ``used_graph_element_ids``
            (session QA entries) provide the seeds. A single such entry, or a
            mapping with a ``node_ids`` or ``used_graph_element_ids`` list, is
            also accepted; any other shape contributes no seeds.
        neighborhood_depth: k-hop expansion depth around the seeds (default 2).
        neighborhood_seed_top_k: Maximum number of seed nodes (default 10).
        max_nodes: Hard cap on rendered nodes after expansion (default 500).
            When the cap applies, the seeds and the nodes nearest to them
            are kept, and edges to dropped nodes are removed. ``full=True``
            reads the whole graph without using the seed, depth and cap
            arguments, although their values are still validated.

    Returns:
        str: The rendered HTML, which is also written to
        ``destination_file_path`` (default ``~/graph_visualization.html``).

    Raises:
        ValueError: ``neighborhood_depth``, ``neighborhood_seed_top_k`` or
            ``max_nodes`` is below 1.
    """
    graph_data, search_events = await fetch_visualization_data(
        user=user,
        dataset=dataset,
        full=full,
        query=query,
        seed_node_ids=seed_node_ids,
        recall_result=recall_result,
        neighborhood_depth=neighborhood_depth,
        neighborhood_seed_top_k=neighborhood_seed_top_k,
        max_nodes=max_nodes,
        include_session_events=include_session_events,
        session_ids=session_ids,
    )

    graph = await cognee_network_visualization(
        graph_data, destination_file_path, search_events=search_events
    )

    if destination_file_path:
        logger.info(f"The HTML file has been stored at path: {destination_file_path}")
    else:
        logger.info(
            "The HTML file has been stored on your home directory! Navigate there with cd ~"
        )

    return graph


async def visualize_graph_json(
    include_session_events: bool = True,
    session_ids: list | None = None,
    user: User | None = None,
    dataset: str | UUID | None = DEFAULT_DATASET_NAME,
    *,
    full: bool = False,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    recall_result: Any | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> dict:
    """The graph, as a JSON-safe dict, without the semantic layout.

    Same authorization, dataset resolution and bounded fetch as
    ``visualize_graph`` (they share ``fetch_visualization_data``), so a JSON
    caller sees exactly the subgraph the HTML page would have shown for the
    same arguments. Semantic positions/clusters are a separate, heavier call
    — see ``visualize_semantic_json`` — so a client that never opens the
    semantic tab never pays for the embedding fetch and PCA behind it.

    Returns:
        dict: every field of ``PreprocessedGraph`` (nodes, links, color_maps,
        schema_graph, schema_data, pipeline_stages, edge_classes, bundles,
        provenance_index, has_meaningful_topological_rank, memory_map) plus
        ``search_events``.
    """
    graph_data, search_events = await fetch_visualization_data(
        user=user,
        dataset=dataset,
        full=full,
        query=query,
        seed_node_ids=seed_node_ids,
        recall_result=recall_result,
        neighborhood_depth=neighborhood_depth,
        neighborhood_seed_top_k=neighborhood_seed_top_k,
        max_nodes=max_nodes,
        include_session_events=include_session_events,
        session_ids=session_ids,
    )

    return build_visualization_payload(graph_data, search_events=search_events)


async def visualize_semantic_json(
    user: User | None = None,
    dataset: str | UUID | None = DEFAULT_DATASET_NAME,
    *,
    full: bool = False,
    query: str | None = None,
    seed_node_ids: list[str] | None = None,
    recall_result: Any | None = None,
    neighborhood_depth: int = DEFAULT_NEIGHBORHOOD_DEPTH,
    neighborhood_seed_top_k: int = DEFAULT_SEED_TOP_K,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> dict:
    """Semantic positions and clusters for the same subgraph, computed on demand.

    Pass the same dataset/seed/depth/cap arguments used for
    ``visualize_graph_json`` to get semantic layout for the same subgraph.
    This re-runs the (cheap) fetch and preprocessing rather than reusing a
    previous call's result, because the point of splitting this out is to
    make the expensive part — embeddings for up to 2000 nodes, then PCA —
    conditional on the semantic tab actually being opened, not to cache the
    cheap part.
    """
    graph_data, _ = await fetch_visualization_data(
        user=user,
        dataset=dataset,
        full=full,
        query=query,
        seed_node_ids=seed_node_ids,
        recall_result=recall_result,
        neighborhood_depth=neighborhood_depth,
        neighborhood_seed_top_k=neighborhood_seed_top_k,
        max_nodes=max_nodes,
        include_session_events=False,
    )

    return await build_semantic_payload(graph_data)


async def build_brains_payload(
    user: User | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> dict:
    """Every dataset the caller may read, each as a small graph preview.

    ``{dataset_id: {"name", "nodes", "links", "node_set_colors"}}`` — see
    ``build_brain_summary_payload`` for why that shape and not the full
    visualize payload per dataset.

    Built on ``get_all_user_permission_datasets`` (CLO-399's group work), the
    same union already used to decide which datasets a user can see: their
    own, their tenant's, and anything granted to a role they belong to. A
    dataset shared with a group the caller is in appears here with no extra
    code — the authorization this reuses is already group-aware.

    Each dataset's fetch is independently bounded by ``max_nodes``, same as a
    single-dataset visualization; there is no separate, larger cap for "all
    datasets at once" to defeat.
    """
    if not user:
        user = await get_default_user()

    datasets = await get_all_user_permission_datasets(user, "read")

    payload: dict = {}
    for dataset in datasets:
        graph_data = await fetch_dataset_graph_data(dataset, max_nodes=max_nodes)
        payload[str(dataset.id)] = build_brain_summary_payload(dataset.name, graph_data)

    return payload


async def _fetch_dataset_node_sets(dataset_ids: list[UUID]) -> dict[UUID, list[list[str]]]:
    """Every dataset's node sets, one entry per ingested document, in one query.

    Reads the two columns it needs for every dataset at once — the point of the
    summary endpoint is that describing N datasets costs one relational query,
    not N of anything.

    Each document's names stay their own list rather than being flattened per
    dataset: a document carrying several node sets contributes the comma-joined
    form as a single color key (that is what the graph stores in
    ``source_node_set``) while contributing each name separately to
    ``source_names``.
    """
    if not dataset_ids:
        return {}

    db_engine = get_relational_engine()

    async with db_engine.get_async_session() as session:
        rows = (
            await session.execute(
                select(Data.dataset_id, Data.node_set).where(
                    Data.dataset_id.in_(dataset_ids),
                    Data.node_set.isnot(None),
                )
            )
        ).all()

    node_sets: dict[UUID, list[list[str]]] = defaultdict(list)
    for dataset_id, raw in rows:
        names = parse_node_set_names(raw)
        if names:
            node_sets[dataset_id].append(names)

    return node_sets


async def build_brains_summary_payload(user: User | None = None) -> dict:
    """Every dataset the caller may read, described from relational metadata.

    ``{dataset_id: {"name", "source_names", "node_count", "node_set_colors"}}``
    — the overview data ``build_brains_payload`` produces as a side effect of
    fetching each dataset's graph, produced instead from relational metadata
    plus the per-cognify-run count cache. That is the point: ``/brains`` costs
    one bounded graph read per readable dataset on every call, which is what
    makes it unfit for a switcher that only needs names, sources and a size.
    This costs one count query per cognify run whose count is not cached yet
    (see ``get_datasets_graph_counts``) — so a cold cache does open the graph
    engine once per such dataset, and every call after that opens none.

    Same authorization as ``build_brains_payload`` — the group-aware union in
    ``get_all_user_permission_datasets`` — so both list the same datasets.

    Returns:
        dict: keyed by dataset id (as a string), each value holding

        - ``name``: the dataset's name.
        - ``source_names``: distinct node set names across the dataset's
          ingested data, sorted; empty for data ingested without node sets.
        - ``node_count``: nodes in the dataset's graph as of its latest cognify
          run (see ``get_datasets_graph_counts``) — the whole graph, not only
          entity nodes, and 0 for a dataset never cognified. A 0 also stands in
          for a graph that could not be read, and this payload carries nothing
          to tell the two apart; ``GET /datasets/graph-summary`` exposes
          ``computedAt``, which is null in the degraded case, when a caller
          needs to distinguish them.
        - ``node_set_colors``: node set colors from the same
          ``build_node_set_colors`` rule ``/brains`` uses. Same rule and same
          input node sets give the same colors, but the two endpoints do not
          always have the same input: the rule assigns hues by position in the
          sorted set of names, ``/brains`` takes that set from the nodes its
          bounded graph fetch returned, and this takes it from every ``Data``
          row of the dataset. Where those sets differ — notably a node set that
          exists only in the graph, such as the memory sets ``improve()``
          writes, which has no relational row here at all — the colors from the
          divergence onward differ too.
    """
    if not user:
        user = await get_default_user()

    datasets = await get_all_user_permission_datasets(user, "read")
    if not datasets:
        return {}

    # Independent reads against different stores; run them together so the
    # payload costs the slower one rather than their sum.
    node_sets, counts = await asyncio.gather(
        _fetch_dataset_node_sets([dataset.id for dataset in datasets]),
        get_datasets_graph_counts(datasets),
    )

    payload: dict = {}
    for dataset in datasets:
        dataset_node_sets = node_sets.get(dataset.id, [])
        payload[str(dataset.id)] = {
            "name": dataset.name,
            "source_names": sorted({name for names in dataset_node_sets for name in names}),
            "node_count": counts[dataset.id].num_nodes,
            "node_set_colors": build_node_set_colors(
                ", ".join(names) for names in dataset_node_sets
            ),
        }

    return payload


def _as_naive_utc(value: datetime) -> datetime:
    """Normalize cursors and event times to UTC for comparison.

    Events may contain legacy naive UTC timestamps or timezone-aware ones.
    Normalize both sides without changing the timestamp returned as the cursor.
    """
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _event_time(event: dict[str, Any]) -> datetime | None:
    raw = event.get("time")
    if not raw:
        return None
    # RFC 3339 producers may emit a trailing "Z". fromisoformat only accepts it
    # from Python 3.11 on and 3.10 is still supported, so normalize it first;
    # otherwise the event is dropped as unparseable instead of compared.
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        return _as_naive_utc(datetime.fromisoformat(raw))
    except ValueError:
        return None


async def get_live_events(
    dataset_id: UUID,
    since: datetime | None = None,
    user: User | None = None,
) -> dict[str, Any]:
    """Delta of search/improve events since a cursor, for the Memory tab's
    live timeline.

    ``dataset_id`` both gates and scopes. It gates as on every other visualize
    endpoint (``get_authorized_existing_datasets``, read permission), and it
    scopes the events: only sessions attributed to that dataset contribute.
    Attribution is one SQL predicate on the session listing — the row's
    ``dataset_id``, or the per-dataset default session's
    ``{default_session_id}_{dataset_id}`` suffix — not a graph-membership
    check per event, so scoping costs nothing this endpoint's one job (avoid
    recomputing the whole graph payload every ~1.5s just to refresh a
    timeline) cannot afford. ``visualize_graph``'s ``include_session_events``
    scopes the same way, so ``/visualize/json``'s ``search_events`` and this
    endpoint agree for a given dataset.

    A session attributed to no dataset contributes to neither. It could belong
    to any dataset the caller has queried, so surfacing it under all of them
    would reopen exactly the over-disclosure this scoping closes.

    Attribution is per session, not per answered turn, and that is the limit
    of this guarantee: a session id reused across datasets keeps the first one
    it touched, so its later turns show on that dataset's timeline instead of
    the one they came from. ``_list_recent_session_ids`` has the detail.

    ``since=None`` returns every available event — the first call, before a
    client has a cursor of its own.

    Returns ``{"events": [...], "cursor": <ISO datetime or None>}``. The
    filter is strict (``>``, not ``>=``): pass the previous response's
    ``cursor`` straight back as the next call's ``since`` and nothing is
    delivered twice. ``cursor`` is the newest event's own timestamp string,
    not a re-derived one, so it can never drift from what the client actually
    received.

    Raises:
        PermissionDeniedError: dataset does not exist, or the caller lacks
            read permission on it.
    """
    if not user:
        user = await get_default_user()

    authorized = await get_authorized_existing_datasets([dataset_id], "read", user)
    if not authorized:
        raise PermissionDeniedError(message="Not authorized to read this dataset")

    events = await collect_session_events(user=user, dataset_id=dataset_id)

    if since is not None:
        cutoff = _as_naive_utc(since)
        events = [
            event
            for event in events
            if (event_time := _event_time(event)) is not None and event_time > cutoff
        ]

    if events:
        # events[-1] is the newest only because collect_session_events sorts by
        # time; the cursor is the delivered event's own stamp so it can never
        # drift from what the client actually received.
        cursor = events[-1]["time"]
    else:
        cursor = since.isoformat() if since is not None else None

    return {"events": events, "cursor": cursor}


async def visualize_multi_user_graph(
    user_dataset_pairs: list[tuple[Any, Any]],
    destination_file_path: str | None = None,
) -> Any:
    """Generate a visualization combining graph data from multiple user+dataset pairs.

    Reads each pair's whole graph inside that pair's database context and
    merges the results into one page. Each node without a ``source_user`` is
    tagged with the pair's user (that user's email, or the user id when there
    is no email), so the page shows whose memory a node came from. A node
    present in several pairs keeps the tag from the first pair.
    No permission check runs here and no subgraph bound applies. The caller
    chooses which pairs may be combined.

    Args:
        user_dataset_pairs: list of (User, Dataset) tuples to aggregate.
        destination_file_path: optional path to save the HTML output.

    Returns:
        The HTML visualization string.
    """
    graph_data = await aggregate_multi_user_graphs(user_dataset_pairs)

    graph = await cognee_network_visualization(graph_data, destination_file_path)

    if destination_file_path:
        logger.info(f"Multi-user visualization saved at: {destination_file_path}")
    else:
        logger.info(
            "Multi-user visualization saved to your home directory! Navigate there with cd ~"
        )

    return graph


if __name__ == "__main__":
    logger = setup_logging(log_level=ERROR)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(visualize_graph())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
