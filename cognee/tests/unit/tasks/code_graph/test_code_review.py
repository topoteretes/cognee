"""The stored `enola check` verdict: what the review node holds and who owns it."""

import importlib
import shutil
import subprocess
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from cognee.tasks.code_graph.analysis import CodeAnalysisError
from cognee.tasks.code_graph.extract_code_graph import fact_node_id
from cognee.tasks.code_graph.models import CodeReview
from cognee.tasks.code_graph.review import (
    REVIEWS_EDGE,
    build_code_review,
    loaded_snapshot_id,
    store_repository_record,
)

review_module = importlib.import_module("cognee.tasks.code_graph.review")
# The module objects: each package re-exports a function under its module's name.
storage_module = importlib.import_module("cognee.tasks.storage.add_data_points")
retriever_module = importlib.import_module("cognee.modules.retrieval.code_retriever")

VERDICT = {"status": "clean", "edges_added": 1, "diff": {"comparability": {"comparable": True}}}


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.asyncio
async def test_loaded_snapshot_id_reads_the_repository_node(monkeypatch, tmp_path):
    asked = []

    async def stored_state(repo):
        asked.append(repo)
        return "sha256:loaded", 1, False, None

    monkeypatch.setattr(review_module, "_stored_repository_state", stored_state)

    assert await loaded_snapshot_id(tmp_path / "shop") == "sha256:loaded"
    assert asked == ["shop"]


@pytest.mark.asyncio
async def test_a_repository_without_a_loaded_graph_has_nowhere_to_keep_a_verdict(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        review_module, "_stored_repository_state", AsyncMock(return_value=(None, None, False, None))
    )

    with pytest.raises(CodeAnalysisError) as exc_info:
        await loaded_snapshot_id(tmp_path / "shop")

    assert exc_info.value.error_code == "not_indexed"
    assert exc_info.value.status_code == 422


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
@pytest.mark.asyncio
async def test_build_code_review_records_what_the_verdict_was_graded_against(tmp_path):
    repo = tmp_path / "shop"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "main.py").write_text("def main():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    base_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature")
    (repo / "main.py").write_text("def main():\n    return 2\n")
    _git(repo, "commit", "-q", "-am", "change")
    (repo / "enola-intent.yaml").write_text("version: 1\n")

    review = await build_code_review(repo, "main", VERDICT, 1, "0.5.4", "sha256:loaded")

    assert review.id == fact_node_id("shop", "review", "shop")
    assert review.name == review.repo == "shop"
    assert review.base == "main" and review.base_commit == base_commit
    assert review.enola_version == "0.5.4" and review.exit_code == 1
    assert review.graph_snapshot_id == "sha256:loaded"
    assert review.rule_files_changed == ["enola-intent.yaml"]
    assert review.verdict == VERDICT
    assert datetime.fromisoformat(review.reviewed_at).tzinfo is not None

    # One node per repository: the next check replaces this one.
    again = await build_code_review(repo, "main", VERDICT, 0, "0.5.4", "sha256:loaded")
    assert again.id == review.id


def _review() -> CodeReview:
    return CodeReview(
        id=fact_node_id("shop", "review", "shop"),
        name="shop",
        repo="shop",
        base="main",
        base_commit="c2fcac5e",
        reviewed_at="2026-11-26T16:19:34+00:00",
        enola_version="0.5.4",
        exit_code=0,
        graph_snapshot_id="sha256:loaded",
        rule_files_changed=[],
        verdict=VERDICT,
    )


@pytest.mark.asyncio
async def test_a_review_is_stored_as_a_node_under_the_repositorys_data_row(monkeypatch):
    add_data_points = AsyncMock()
    invalidated = []
    monkeypatch.setattr(storage_module, "add_data_points", add_data_points)
    monkeypatch.setattr(
        retriever_module,
        "invalidate_code_graph_snapshot_cache",
        lambda **kwargs: invalidated.append(kwargs),
    )
    review = _review()
    row = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4())
    user = SimpleNamespace(id=uuid4(), tenant_id=None)

    await store_repository_record(review, REVIEWS_EDGE, row, dataset, user)

    (call,) = add_data_points.await_args_list
    assert call.args == ([review],)
    # Attached to the repository's node by an edge, never by rewriting that node.
    assert call.kwargs["custom_edges"] == [
        (str(review.id), str(fact_node_id("shop", "repository", "shop")), "reviews", {})
    ]
    # Owned by the code_repo Data row, so forget() removes it with the repository.
    ctx = call.kwargs["ctx"]
    assert (ctx.user, ctx.dataset, ctx.data_item) == (user, dataset, row)
    # No embedding call, and the latest verdict replaces the stored one.
    assert call.kwargs["graph_only"] is True and call.kwargs["replace_nodes"] is True
    assert invalidated == [{"dataset_id": dataset.id}]


@pytest.mark.asyncio
async def test_storing_a_review_invalidates_the_code_graph_cache_when_the_write_fails(
    monkeypatch,
):
    monkeypatch.setattr(
        storage_module, "add_data_points", AsyncMock(side_effect=RuntimeError("graph is down"))
    )
    invalidated = []
    monkeypatch.setattr(
        retriever_module,
        "invalidate_code_graph_snapshot_cache",
        lambda **kwargs: invalidated.append(kwargs),
    )
    dataset = SimpleNamespace(id=uuid4())

    with pytest.raises(RuntimeError):
        await store_repository_record(
            _review(), REVIEWS_EDGE, SimpleNamespace(id=uuid4()), dataset, None
        )

    assert invalidated == [{"dataset_id": dataset.id}]


def test_a_review_is_no_enola_fact_so_a_reload_neither_rewrites_nor_sweeps_it():
    from cognee.tasks.code_graph.extract_code_graph import _code_graph_node_types

    assert CodeReview.__name__ not in _code_graph_node_types()
