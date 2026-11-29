"""Run one read-only enola analysis on a code repository cognee indexed."""

import os
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from cognee.shared.logging_utils import get_logger

logger = get_logger("analyze_code_repo")


class CodeReviewRecord(BaseModel):
    """What a ``check`` stored with its verdict (the ``CodeReview`` node, verdict aside).

    ``graph_snapshot_id`` is the snapshot of the code graph loaded for the
    repository when the check ran. ``rule_files_changed`` lists the files
    deciding the grade that the graded change itself touches; when it is not
    empty the change altered its own rules.
    """

    repo: str
    base: str
    base_commit: str
    reviewed_at: str
    graph_snapshot_id: str
    rule_files_changed: list[str]


class CodeAnalysisResult(BaseModel):
    """The answer of one analysis.

    ``output`` is enola's JSON, parsed, or its text for the analyses that
    print none (``constraints_lint``, ``baseline_show``). ``exit_code`` is
    enola's: 0, or a code the analysis gives a meaning (``check``: 1
    regression, 3 declined; ``constraints_lint``: 1 validation problems;
    ``baseline_show``: 3 not comparable). ``data_ids`` are the ``code_repo``
    rows the analysis covered: one repository, or every repository of a
    multi-repository dataset. ``review`` is set for ``check``. ``stored_as``
    names the ``SearchType.CODE`` operation that reads this answer back from
    the code graph (``review``, ``rule_proposals``, ``rules_for_file``); None
    when the answer was not stored.
    """

    analysis: str
    dataset_id: UUID
    data_ids: list[UUID]
    enola_version: str
    exit_code: int
    output: Any
    review: CodeReviewRecord | None = None
    stored_as: str | None = None


async def analyze_code_repo(
    analysis: str,
    params: dict | None = None,
    *,
    dataset: str | UUID = "main_dataset",
    data_id: UUID | None = None,
    user: Any = None,
    timeout: float = 600.0,
) -> CodeAnalysisResult:
    """Run an enola analysis on a repository of a dataset and return its answer.

    The analyses are the entries of ``cognee.tasks.code_graph.analysis.ANALYSES``
    (``check``, ``locate``, ``impact``, ``plan``, ...), each with its own
    parameters; none of them writes into the repository::

        result = await cognee.analyze_code_repo("check", {"base": "main"}, dataset="my_repo")
        result.output["status"], result.output["edges_added"]

    The repository is the one the dataset's ``code_repo`` Data row points at
    (``data_id`` names the row when the analysis runs on one repository of
    several). A dataset with several repositories is one enola cluster: the
    analyses that work over a cluster run over all of its repositories, the
    others raise. The call needs write permission on the dataset, and a
    local repository is analysed only where the server would ingest that
    path (``ACCEPT_LOCAL_FILE_PATH``, ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``).
    It holds the dataset's lock while enola runs, as a pipeline run does.

    Three analyses also store their answer on the repository's code graph,
    where a ``SearchType.CODE`` operation reads it back without running enola:
    ``check`` (its verdict, read by ``review``), ``constraints_mine`` (the
    candidate rules, read by ``rule_proposals``) and ``plan`` of ``paths``
    without a ``patch`` (the rules governing each path, read by
    ``rules_for_file``). Each replaces the repository's previous answer of its
    kind, and the repository's code graph must be loaded for it. Over a
    dataset of several repositories ``constraints_mine`` answers for the
    cluster and stores nothing.

    Args:
        analysis: Name of the analysis.
        params: Its parameters, snake_case or camelCase.
        dataset: Dataset name or id (a dataset shared with the caller: its id).
        data_id: The ``code_repo`` Data row, when the dataset holds several.
        user: User context. Resolved to the default user when None.
        timeout: Seconds enola may run, per repository.

    Raises:
        CodeAnalysisError: unknown analysis, invalid parameters, or a dataset
            or repository the analysis cannot run on (``error_code`` says which).
        EnolaCommandError: enola could not run the analysis (its stderr tail).
    """
    from cognee.tasks.code_graph.analysis import build_analysis

    request = build_analysis(analysis, params)

    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        return CodeAnalysisResult.model_validate(
            await client.analyze_code_repo(
                analysis, request.model_dump(exclude_defaults=True), dataset, data_id
            )
        )

    from cognee import __version__ as cognee_version
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.locks import dataset_lock
    from cognee.low_level import setup
    from cognee.modules.users.methods import get_default_user
    from cognee.shared.utils import send_telemetry
    from cognee.tasks.code_graph.analysis import run_cluster_analysis, run_repository_analysis
    from cognee.tasks.code_graph.cluster import (
        cluster_output_dir,
        cluster_snapshot_dir,
        cluster_timeout,
    )
    from cognee.tasks.code_graph.enola import enola_version, render_cluster_config
    from cognee.tasks.code_graph.review import (
        REVIEWS_EDGE,
        build_code_review,
        loaded_snapshot_id,
        store_repository_record,
    )
    from cognee.tasks.code_graph.rules import (
        PLANS_RULES_EDGE,
        PROPOSES_RULES_EDGE,
        build_rule_plan,
        build_rule_proposals,
    )

    await setup()
    if user is None:
        user = await get_default_user()
    send_telemetry(
        "cognee.analyze_code_repo",
        user,
        additional_properties={"analysis": request.name, "cognee_version": cognee_version},
    )

    resolved = await _resolve_dataset(dataset, user)
    repositories = await _dataset_repositories(resolved.id, data_id)
    for _row, repo_path in repositories:
        _require_analysable_path(repo_path)

    async with dataset_lock(resolved.id):
        version = await enola_version()
        review = None
        stored_as = None
        if len(repositories) > 1:
            repo_paths = [repo_path for _row, repo_path in repositories]
            answer = await run_cluster_analysis(
                request,
                render_cluster_config(
                    repo_paths, cluster_output_dir(resolved.id), cluster_snapshot_dir(resolved.id)
                ),
                f"the {len(repo_paths)}-repository dataset {resolved.id}",
                timeout=cluster_timeout(timeout, len(repo_paths)),
            )
        else:
            row, repo_path = repositories[0]
            stores = _stores_result(request)
            if stores:
                # Before enola runs: an answer that cannot be stored is not computed.
                async with set_database_global_context_variables(resolved.id, resolved.owner_id):
                    graph_snapshot_id = await loaded_snapshot_id(repo_path)
            answer = await run_repository_analysis(request, repo_path, timeout=timeout)
            if stores:
                if request.name == "check":
                    record = review = await build_code_review(
                        repo_path,
                        request.base,
                        answer.output,
                        answer.exit_code,
                        version,
                        graph_snapshot_id,
                    )
                    edge = REVIEWS_EDGE
                elif request.name == "constraints_mine":
                    record = build_rule_proposals(
                        repo_path.name, answer.output, version, graph_snapshot_id
                    )
                    edge = PROPOSES_RULES_EDGE
                else:
                    record = build_rule_plan(
                        repo_path.name, answer.output, version, graph_snapshot_id
                    )
                    edge = PLANS_RULES_EDGE
                async with set_database_global_context_variables(resolved.id, resolved.owner_id):
                    await store_repository_record(record, edge, row, resolved, user)
                stored_as = _STORED_AS[request.name]

    return CodeAnalysisResult(
        analysis=request.name,
        dataset_id=resolved.id,
        data_ids=[row.id for row, _repo_path in repositories],
        enola_version=version,
        exit_code=answer.exit_code,
        output=answer.output,
        review=CodeReviewRecord.model_validate(review.model_dump()) if review else None,
        stored_as=stored_as,
    )


# The analyses whose answer is kept on the repository's code graph, and the
# SearchType.CODE operation that reads each back.
_STORED_AS = {"check": "review", "constraints_mine": "rule_proposals", "plan": "rules_for_file"}


def _stores_result(request: Any) -> bool:
    """Whether this analysis leaves its answer on the code graph.

    ``plan`` does for paths planned as they are: a patch is evaluated over a
    scratch copy, which is not the repository's state.
    """
    if request.name == "plan":
        return bool(request.paths) and request.patch is None
    return request.name in _STORED_AS


async def _resolve_dataset(dataset: str | UUID, user: Any) -> Any:
    """The dataset, by name or id, when the user may write to it.

    Write, not read: the call runs a process against a directory and, for
    ``check``, writes the verdict into the dataset's graph. Missing and
    unauthorized read the same, so no reply reveals which datasets exist.
    """
    from cognee.modules.data.exceptions import DatasetNotFoundError
    from cognee.modules.data.methods import get_authorized_dataset_by_name
    from cognee.modules.data.methods.get_authorized_dataset import get_authorized_dataset

    if isinstance(dataset, UUID):
        resolved = await get_authorized_dataset(user, dataset, "write")
    else:
        resolved = await get_authorized_dataset_by_name(dataset, user, "write")
    if resolved is None:
        raise DatasetNotFoundError(message=f"Dataset '{dataset}' not found or not accessible.")
    return resolved


async def _dataset_repositories(dataset_id: UUID, data_id: UUID | None) -> list[tuple[Any, Path]]:
    """The dataset's ``code_repo`` rows with the directories they point at.

    The directory is the row's own ``system_metadata.repo_path``, recorded
    when the repository was added: a caller never names a path here. One row
    is one repository; several are the dataset's cluster, all of them, and
    ``data_id`` must then be one of them.
    """
    from cognee.tasks.code_graph.analysis import CodeAnalysisError
    from cognee.tasks.code_graph.cluster import code_repo_path, dataset_code_repo_rows

    rows = await dataset_code_repo_rows(dataset_id)
    if not rows:
        raise CodeAnalysisError(
            "This dataset holds no code repository. Add one first (remember it with "
            "content_type='code', or add its path or URL).",
            code="no_code_repository",
            param="dataset",
        )
    if data_id is not None and data_id not in {row.id for row in rows}:
        raise CodeAnalysisError(
            f"Data item {data_id} is not a code repository of this dataset.",
            code="no_code_repository",
            param="data_id",
        )

    repositories = []
    for row in rows:
        repo_path = code_repo_path(row)
        if repo_path is None or not repo_path.is_dir():
            raise CodeAnalysisError(
                f"The directory of code repository {row.id} no longer exists; add the "
                "repository again from its current location.",
                code="repository_unavailable",
                param="data_id",
            )
        repositories.append((row, repo_path))
    return repositories


def _require_analysable_path(repo_path: Path) -> None:
    """Raise unless the server may run enola on this directory for this caller.

    The same rule as ingesting it: a repository cognee cloned (under its
    repos root) is cognee's own copy; any other directory is a server path,
    which a network caller may only use when ``ACCEPT_LOCAL_FILE_PATH``
    admits it and ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS`` contains it. The row
    could have been stored under another policy, or by another caller.
    """
    from cognee.infrastructure.files.utils.local_path_safety import (
        is_within_roots,
        resolve_local_path,
    )
    from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError, default_clones_dir
    from cognee.tasks.ingestion.save_data_item_to_storage import require_server_path_access

    clones_root = Path(os.path.realpath(os.path.expanduser(default_clones_dir())))
    if is_within_roots(repo_path, (clones_root,)):
        return
    require_server_path_access()
    try:
        resolve_local_path(repo_path)
    except ValueError:
        raise CodeRepositoryError(
            message=f"Repository path '{repo_path}' is outside the allowed local roots. "
            "Add its root to COGNEE_ALLOWED_LOCAL_FILE_ROOTS to analyse it.",
            status_code=403,
        )
