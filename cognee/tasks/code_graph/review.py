"""Store the verdict of an ``enola check`` next to the code graph it concerns.

A check grades the working tree of a repository against where it left a git
ref. The verdict is kept as one ``CodeReview`` node per repository so it can
be read later without running enola: ``SearchType.CODE``'s ``review``
operation returns it, as ``delta`` returns the last load's record.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cognee.tasks.code_graph.analysis import CodeAnalysisError, changed_rule_files
from cognee.tasks.code_graph.extract_code_graph import _stored_repository_state, fact_node_id
from cognee.tasks.code_graph.models import CodeReview
from cognee.tasks.code_graph.resolve_repo import git_output

REVIEWS_EDGE = "reviews"


async def loaded_snapshot_id(repo_path: Path) -> str:
    """The snapshot id of the code graph loaded for this repository.

    Read off its CodeRepository node, which a completed load stamps. A
    repository whose graph was never built has no node to attach a verdict
    to, and raises. Needs the dataset's database context.
    """
    snapshot_id, _mapping_version, _tagged, _facts = await _stored_repository_state(repo_path.name)
    if snapshot_id is None:
        raise CodeAnalysisError(
            f"The code graph of '{repo_path.name}' is not loaded in this dataset, so a check "
            "has nothing to store its verdict on. Build it first (remember the repository "
            "with content_type='code', or cognify the dataset).",
            code="not_indexed",
        )
    return snapshot_id


async def build_code_review(
    repo_path: Path,
    base: str,
    verdict: dict,
    exit_code: int,
    enola_version: str,
    graph_snapshot_id: str,
) -> CodeReview:
    """The review record of one check: the verdict and what it was graded against."""
    repo = repo_path.name
    return CodeReview(
        id=fact_node_id(repo, "review", repo),
        name=repo,
        repo=repo,
        base=base,
        base_commit=(await git_output(["merge-base", base, "HEAD"], repo_path)).strip(),
        reviewed_at=datetime.now(timezone.utc).isoformat(),
        enola_version=enola_version,
        exit_code=exit_code,
        graph_snapshot_id=graph_snapshot_id,
        rule_files_changed=await changed_rule_files(repo_path, base),
        verdict=verdict,
    )


async def store_repository_record(
    record: Any, edge_name: str, data: Any, dataset: Any, user: Any
) -> None:
    """Write a stored analysis result and its edge to the repository node.

    ``record`` is a DataPoint with a ``repo`` whose id is the repository's own
    under its kind, so the write replaces the previous one. It is owned by the
    repository's Data row. Needs the dataset's database context.
    """
    from cognee.modules.pipelines.models import PipelineContext
    from cognee.modules.retrieval.code_retriever import invalidate_code_graph_snapshot_cache
    from cognee.tasks.storage.add_data_points import add_data_points

    repository_id = fact_node_id(record.repo, "repository", record.repo)
    try:
        await add_data_points(
            [record],
            custom_edges=[(str(record.id), str(repository_id), edge_name, {})],
            ctx=PipelineContext(user=user, dataset=dataset, data_item=data),
            graph_only=True,
            index_edges=False,
            replace_nodes=True,
        )
    finally:
        invalidate_code_graph_snapshot_cache(dataset_id=dataset.id)
