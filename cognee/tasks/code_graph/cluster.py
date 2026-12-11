"""One enola run per dataset: the code repositories of a dataset as a cluster.

A repository extracted on its own cannot see the others: a frontend's HTTP call
names a path, and only a snapshot that also covers the backend can say which
route serves it. enola links repositories when it is given a cluster config
listing them, and writes the whole linked graph once, to a directory of the
dataset's own outside the repositories (see :func:`cluster_snapshot_dir`).

A dataset is the cluster. When it holds more than one ``code_repo`` Data row,
:func:`snapshot_dataset_code_repos` runs enola once over all of them and the
code graph tasks then load that snapshot one member at a time
(``repo_scope``), each under its own Data row, so ``forget(data_id=...)``
still removes exactly one repository. A dataset with a single repository
keeps the per-repository run.

The cluster config has no file of its own. Its members are the dataset's
``code_repo`` rows, whose ``system_metadata.repo_path`` names the directory;
the config enola needs is rendered from those rows at run time and piped to
it (see :func:`cognee.tasks.code_graph.enola.run_enola_cluster`).

The cluster is always refreshed as a whole. Loading one member from an older
snapshot would keep cross-repository facts the current one no longer holds.
"""

import asyncio
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from uuid import UUID

from cognee.shared.logging_utils import get_logger
from cognee.tasks.code_graph.config import DEFAULT_CODE_GRAPH_BATCH_SIZE
from cognee.tasks.code_graph.enola import (
    ParsedSnapshot,
    parse_enola_snapshot,
    run_enola_cluster,
)

if TYPE_CHECKING:
    from cognee.modules.pipelines.models import PipelineContext

logger = get_logger("code_graph")

# One enola run covers every repository of the cluster, so its budget scales
# with the members (the per-repository ``timeout``), up to this ceiling: a
# dataset of many repositories must not hold its lock for hours on one run.
CLUSTER_ENOLA_TIMEOUT_CAP_SECONDS = 3600.0

# A run that builds some repositories of a dataset (cognify(data=...), as
# remember() runs for a call's declared repositories and the GitHub sync for the
# ones it added) rebuilds the ones already in the dataset together with them, so
# the new ones get their edges to the rest. Beyond this many other
# repositories the run builds only its own and marks the rest for the next
# cognify() of the whole dataset, as a delete does, so one such run stays bounded
# however large the dataset is.
CLUSTER_INLINE_REBUILD_LIMIT = 5

# PipelineContext.extras key: the ids (as text) of the rows a cognify(data=...)
# run was scoped to. Absent for a cognify() of the whole dataset.
SCOPED_DATA_IDS = "scoped_data_ids"


@dataclass(frozen=True)
class ClusterMember:
    """One repository of a dataset's cluster: its Data row, directory and enola label."""

    data: Any
    repo_path: Path
    label: str


@dataclass(frozen=True)
class DatasetCodeSnapshot:
    """The cluster snapshot of a dataset: where it is, who its members are, what it holds.

    ``parsed`` is the snapshot read once — facts, receipt and the edges
    resolved from them — handed to every member's load, so the whole cluster
    is parsed one time rather than once per task per member.
    """

    snapshot_dir: Path
    members: list[ClusterMember]
    parsed: ParsedSnapshot | None = None


def code_repo_path(data_item: Any) -> Path | None:
    """The repository directory a ``code_repo`` Data row points at, or None."""
    metadata = getattr(data_item, "system_metadata", None)
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return None
    repo_path = metadata.get("repo_path") if isinstance(metadata, dict) else None
    return Path(repo_path) if isinstance(repo_path, str) and repo_path else None


async def dataset_code_repo_rows(dataset_id: UUID) -> list:
    """Every ``code_repo`` Data row of a dataset."""
    from cognee.modules.data.methods import get_dataset_data
    from cognee.tasks.code_graph.code_repo import is_code_repo_sourced

    return [row for row in await get_dataset_data(dataset_id) if is_code_repo_sourced(row)]


def cluster_output_dir(dataset_id: UUID) -> str:
    """The working directory enola keeps inside each member for a dataset's cluster runs.

    It holds the member's extractor cache, not a snapshot. A remote clone is
    shared by every dataset that adds its URL, so the name is the dataset's
    own rather than the ``.enola`` a single-repository run writes its snapshot
    to. enola takes the name relative to each repository.
    """
    return f".enola-{dataset_id}"


def cluster_snapshot_dir(dataset_id: UUID) -> Path:
    """Where a dataset's cluster snapshot is written: one directory per dataset.

    enola writes a cluster's graph once and refuses a directory inside a
    member repository, so it lives next to the clones, under
    ``BaseConfig.repos_root_directory`` (``COGNEE_REPOS_DIR``), which is a
    local directory whatever the storage backend. A clone's directory name
    never starts with a dot, so no clone can take this one's place.
    """
    from cognee.tasks.code_graph.resolve_repo import default_clones_dir

    return default_clones_dir() / ".enola-clusters" / str(dataset_id)


def resolve_member_labels(repo_paths: list[Path], receipt: dict | None) -> list[str] | None:
    """The enola label of each member, or None when they cannot be told apart.

    The cluster's receipt lists its members, each with the path it was given
    and the ``repo`` label its facts carry. Members are loaded by label, so a
    member the receipt does not list, or two members under one label (enola
    labels a repository by its name, and two repositories of the same name
    get the same one), means no cluster.
    """
    listed = receipt.get("members") if isinstance(receipt, dict) else None
    if not isinstance(listed, list):
        return None
    label_by_path = {
        os.path.normpath(member["repo_path"]): member["repo"]
        for member in listed
        if isinstance(member, dict)
        and isinstance(member.get("repo_path"), str)
        and isinstance(member.get("repo"), str)
        and member["repo"]
    }
    labels = [label_by_path.get(os.path.normpath(repo_path)) for repo_path in repo_paths]
    if None in labels or len(set(labels)) != len(labels):
        return None
    return labels


async def snapshot_dataset_code_repos(
    dataset_id: UUID,
    repos: list[tuple[Any, Path]],
    timeout: float = 600.0,
) -> DatasetCodeSnapshot | None:
    """Run enola once over a dataset's repositories.

    ``repos`` pairs each ``code_repo`` Data row with its directory. Returns
    None when the dataset is not a cluster: fewer than two repositories whose
    directory exists, or labels that cannot be matched to their repository.
    The caller then runs each repository on its own. The timeout is per
    repository, since one run now covers all of them, capped at
    CLUSTER_ENOLA_TIMEOUT_CAP_SECONDS (never below one repository's budget).

    The snapshot is parsed here, once and off the event loop, and the parse
    travels with the result (``parsed``) to every member's load.
    """
    from cognee.tasks.code_graph.extract_code_graph import (
        _require_code_graph_lookups,
        build_code_graph_edges,
    )

    members = []
    for data, repo_path in repos:
        if repo_path.is_dir():
            members.append((data, repo_path))
        else:
            logger.warning(
                "Code repository '%s' no longer exists; leaving it out of the dataset's cluster.",
                repo_path,
            )
    if len(members) < 2:
        return None

    repo_paths = [repo_path for _data, repo_path in members]
    cluster_timeout = max(timeout, min(timeout * len(members), CLUSTER_ENOLA_TIMEOUT_CAP_SECONDS))
    output_dir = cluster_output_dir(dataset_id)
    # The members' load_code_graph checks too, but only after this enola run:
    # an adapter without the lookups must fail before it.
    await _require_code_graph_lookups()
    snapshot_dir = await run_enola_cluster(
        repo_paths, output_dir, cluster_snapshot_dir(dataset_id), timeout=cluster_timeout
    )

    facts, receipt = await asyncio.to_thread(parse_enola_snapshot, snapshot_dir)
    labels = resolve_member_labels(repo_paths, receipt)
    if labels is None:
        logger.warning(
            "The repositories of dataset %s do not have distinct names; "
            "building each code graph on its own, without cross-repository links.",
            dataset_id,
        )
        return None

    # Every cluster fact carries its repo, so the fallback repo (the first
    # member's) never names an edge endpoint; resolving the edges once here
    # saves one pass per member.
    edges, _skipped = await asyncio.to_thread(build_code_graph_edges, facts, repo_paths[0])
    return DatasetCodeSnapshot(
        snapshot_dir=snapshot_dir,
        members=[
            ClusterMember(data=data, repo_path=repo_path, label=label)
            for (data, repo_path), label in zip(members, labels)
        ],
        parsed=ParsedSnapshot(snapshot_dir=snapshot_dir, facts=facts, receipt=receipt, edges=edges),
    )


async def _mark_rows_for_rebuild(dataset_id: UUID, rows: list) -> None:
    """Drop these ``code_repo`` rows' completion stamps so the next cognify() rebuilds them."""
    from cognee.modules.data.methods.publish_updated_data import reset_data_pipeline_status

    for row in rows:
        await reset_data_pipeline_status(
            row.id, dataset_id, pipeline_names=("cognify_pipeline", "code_graph_pipeline")
        )


async def mark_dataset_code_repos_for_rebuild(dataset: Any) -> None:
    """Mark the remaining repositories for re-extraction after one was deleted.

    The deleted repository's nodes are already gone, and its edges with them.
    What is left are the other members' facts about it (a client call still
    naming the route it reached) and the cluster's own findings, which only a
    fresh snapshot without that repository corrects. That snapshot is not
    taken here — a delete must not turn into an enola run over the whole
    dataset — but on the next ``cognify()`` of the dataset: the survivors'
    completion stamps are dropped so cognify processes them again instead of
    skipping them as done, the same rule ``forget(memory_only=True)``
    follows. Never raises: the delete has succeeded.
    """
    from cognee.modules.retrieval.code_retriever import invalidate_code_graph_snapshot_cache

    invalidate_code_graph_snapshot_cache(dataset_id=dataset.id)
    try:
        rows = await dataset_code_repo_rows(dataset.id)
        await _mark_rows_for_rebuild(dataset.id, rows)
    except Exception:
        logger.exception(
            "Could not mark the code repositories of dataset %s for re-extraction after a "
            "repository was deleted; cognify() the dataset to rebuild their graph.",
            dataset.id,
        )
        return
    if rows:
        logger.info(
            "Marked %d code repositor%s of dataset %s for re-extraction on the next cognify().",
            len(rows),
            "y" if len(rows) == 1 else "ies",
            dataset.id,
        )


@dataclass
class _ClusterRun:
    """The cluster load of one dataset within one cognify pipeline run.

    The CODE_REPO route runs once per Data row, and a dataset's rows run
    concurrently inside one pipeline run. The members of a cluster must load
    one at a time (see add_code_graph_edges), and the cluster needs one enola
    run per pipeline run rather than one per row: the first row to take the
    lock loads every member, and the rows after it only read ``is_cluster``.
    The snapshot is never kept here, whether the load succeeds or fails, so a
    finished run holds nothing but two flags and an error. One entry is kept
    per dataset (the newest run, replaced when the run id or the event loop
    changes), so the registry is bounded by the number of datasets this
    process has cognified.
    """

    run_id: str | None
    loop_id: int
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    done: bool = False
    is_cluster: bool = False
    # The dataset's other repositories a bounded run left out (see
    # ``_rows_to_rebuild``), until its own load succeeds and they are marked.
    deferred: list = field(default_factory=list)
    # The enola or member-load failure that ended this run's cluster load,
    # re-raised for the run's later rows so the load is not repeated per row.
    error: Exception | None = field(default=None, repr=False)


_cluster_runs: dict[str, _ClusterRun] = {}


def _cluster_run(dataset_id: UUID, run_id: Any) -> _ClusterRun:
    key = str(dataset_id)
    loop_id = id(asyncio.get_running_loop())
    run_key = str(run_id) if run_id is not None else None
    current = _cluster_runs.get(key)
    if current is None or current.loop_id != loop_id or current.run_id != run_key:
        current = _ClusterRun(run_id=run_key, loop_id=loop_id)
        _cluster_runs[key] = current
    return current


def _rows_to_rebuild(dataset_id: UUID, rows: list, scoped_data_ids: list | None) -> tuple:
    """``(rows one cognify run extracts together, rows it leaves for a later run)``.

    A cognify() of the whole dataset rebuilds every repository in it. A run
    scoped to some rows (``scoped_data_ids``) rebuilds the dataset's other
    repositories with them, up to CLUSTER_INLINE_REBUILD_LIMIT; with more than
    that it extracts only its own rows and leaves the others to the next
    cognify() of the whole dataset, which rebuilds the cluster, so the edges
    between the repositories arrive with that run. The rows left out are marked
    for it once this run's own load has succeeded (``mark_deferred_code_repos``).
    """
    if scoped_data_ids is None:
        return rows, []
    scoped = {str(data_id) for data_id in scoped_data_ids}
    others = [row for row in rows if str(row.id) not in scoped]
    if len(others) <= CLUSTER_INLINE_REBUILD_LIMIT:
        return rows, []
    logger.info(
        "Dataset %s holds %d other code repositories (limit %d for an inline rebuild): "
        "building the %d selected now and leaving the rest to the next cognify() of the "
        "dataset.",
        dataset_id,
        len(others),
        CLUSTER_INLINE_REBUILD_LIMIT,
        len(rows) - len(others),
    )
    return [row for row in rows if str(row.id) in scoped], others


async def mark_deferred_code_repos(ctx: Optional["PipelineContext"]) -> None:
    """Mark the repositories a bounded run left out, once its own load succeeded.

    Their completion stamps are dropped so the next cognify() of the dataset
    rebuilds them with the repositories this run built. Not before the load: a
    run that fails built nothing, so the others have nothing to catch up with,
    and its rollback does not restore stamps it does not own. Only the rows
    still stamped are written, and each run marks once.
    """
    dataset_id = getattr(getattr(ctx, "dataset", None), "id", None)
    run = _cluster_runs.get(str(dataset_id))
    if run is None or not run.deferred:
        return
    from cognee.modules.pipelines.models.DataItemStatus import is_item_stamped
    from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME

    deferred, run.deferred = run.deferred, []
    await _mark_rows_for_rebuild(
        dataset_id,
        [row for row in deferred if is_item_stamped(row, COGNIFY_PIPELINE_NAME, dataset_id)],
    )


async def load_dataset_cluster(
    ctx: Optional["PipelineContext"],
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
    index_vectors: bool = False,
) -> bool:
    """Load the whole cluster of the dataset a CODE_REPO item belongs to.

    Returns False when the dataset is not a cluster, and the caller then loads
    its one repository as before. Otherwise every member is loaded from one
    cluster snapshot, each under its own Data row, and True is returned — for
    the row that did the loading and for the dataset's other rows reaching
    this route in the same pipeline run, which have nothing left to do.
    Without a pipeline run id nothing is remembered between calls.
    ``index_vectors`` also embeds every member's code facts.

    A run scoped by ``cognify(data=...)`` in a dataset with more than
    CLUSTER_INLINE_REBUILD_LIMIT other repositories extracts only its own rows
    (see ``_rows_to_rebuild``) and, once they are loaded, marks the others for
    the next cognify() of the dataset.
    """
    dataset_id = getattr(getattr(ctx, "dataset", None), "id", None)
    if ctx is None or dataset_id is None:
        return False

    run_id = getattr(ctx, "pipeline_run_id", None)
    run = _cluster_run(dataset_id, run_id)
    async with run.lock:
        if run.done and run.run_id is not None:
            if run.error is not None:
                # enola or a member load already failed on this dataset in this
                # run; loading again for every remaining row would fail the same way.
                raise run.error
            return run.is_cluster

        rows, run.deferred = _rows_to_rebuild(
            dataset_id,
            await dataset_code_repo_rows(dataset_id),
            (getattr(ctx, "extras", None) or {}).get(SCOPED_DATA_IDS),
        )
        repos = [(row, repo_path) for row in rows if (repo_path := code_repo_path(row)) is not None]
        try:
            snapshot = await snapshot_dataset_code_repos(dataset_id, repos)
            if snapshot is not None:
                await _load_cluster_members(
                    snapshot,
                    ctx,
                    batch_size=batch_size,
                    index_vectors=index_vectors,
                )
        except Exception as error:
            # An enola or member-load failure: the run's later rows re-raise
            # it rather than load the whole cluster again, failing the same way.
            run.error = error
            raise
        finally:
            run.done = True
        run.is_cluster = snapshot is not None
    if run.is_cluster:
        # The run's rows are loaded. Without a cluster the caller loads its one
        # repository and marks after that.
        await mark_deferred_code_repos(ctx)
    return run.is_cluster


async def _load_cluster_members(
    snapshot: DatasetCodeSnapshot,
    ctx: "PipelineContext",
    batch_size: int = DEFAULT_CODE_GRAPH_BATCH_SIZE,
    index_vectors: bool = False,
) -> None:
    """Load every member of a cluster snapshot, one at a time, each under its own Data row.

    The cluster snapshot is parsed once and held for all its members
    (``snapshot.parsed``), its edges resolved once: the one case where the
    facts are not streamed from facts.jsonl. Each member's load still writes
    in batches of ``batch_size``.
    """
    from cognee.tasks.code_graph.code_repo import code_repo_node_set
    from cognee.tasks.code_graph.extract_code_graph import load_code_graph

    for member in snapshot.members:
        member_ctx = replace(ctx, data_item=member.data)
        # Each row's own add()/remember() tag, exactly as the per-repo
        # route reads it, so a member's code nodes carry its node_set.
        await load_code_graph(
            repo_path=member.repo_path,
            ctx=member_ctx,
            repo_scope=member.label,
            node_set=code_repo_node_set(member.data),
            snapshot=snapshot.parsed,
            graph_only=not index_vectors,
            batch_size=batch_size,
        )
        logger.info("Code repo graph extracted for %s (%s).", member.repo_path, member.label)
