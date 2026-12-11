"""Unit tests for cognee.modules.integrations.github.sync.

Token minting, repo listing, add() and cognify() are mocked. What is under test is
the orchestration: one dataset per installation, each repository added by its
credential-free clone URL with the token in ``codegraph_config``, the added ones
built in one ``cognify(data_ids=...)`` run, a repository that cannot be added logged
without stopping the others, a fresh token before each clone, and the
full-installation default when no explicit repo list is given.
"""

import asyncio
import importlib
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import aiohttp
import pytest

from cognee.modules.pipelines.exceptions import CognifyFailedError
from cognee.modules.pipelines.models import PipelineRunCompleted, PipelineRunErrored
from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError

sync_module = importlib.import_module("cognee.modules.integrations.github.sync")

# The add package's __init__ shadows the submodule with the function, so
# patch the submodule itself.
_add_module = importlib.import_module("cognee.api.v1.add")
_cognify_module = importlib.import_module("cognee.api.v1.cognify.cognify")
_users_methods = importlib.import_module("cognee.modules.users.methods")

_USER_ID = uuid4()


def _credential(**overrides):
    defaults = {
        "id": uuid4(),
        "provider": "github",
        "workspace_id": None,
        "status": "active",
        "provider_account_id": "42",
        "provider_metadata": {"account_login": "Acme-Org"},
        "user_id": _USER_ID,
    }
    return SimpleNamespace(**{**defaults, **overrides})


_DATASET_ID = uuid4()


def _added(data_ids=None):
    return PipelineRunCompleted(
        pipeline_run_id=uuid4(),
        dataset_id=_DATASET_ID,
        dataset_name="github_acme_org",
        data_ingestion_info=[
            {"data_id": data_id, "run_info": None} for data_id in (data_ids or [uuid4()])
        ],
    )


def test_dataset_name_is_one_per_account_and_identifier_safe():
    assert sync_module.dataset_name_for_account("Acme-Org") == "github_acme_org"
    assert sync_module.dataset_name_for_account("user.name") == "github_user_name"
    assert sync_module.dataset_name_for_account("---") == "github_account"


def test_clone_url_carries_no_credentials():
    # Auth travels out-of-band as repo_credentials; a token in the URL would
    # taint every URL-derived string (slugs, logs, git errors) with a secret.
    assert sync_module.clone_url("acme/api") == "https://github.com/acme/api.git"


@pytest.mark.parametrize(
    "name", ["acme", "acme/api/extra", "acme/a b", "-acme/api", "acme/api@evil", "", "a/"]
)
def test_clone_url_refuses_what_is_not_a_github_name(name):
    with pytest.raises(ValueError, match="Not a GitHub repository name"):
        sync_module.clone_url(name)


@pytest.fixture
def mocks(monkeypatch):
    from cognee.modules.integrations.sync_progress import SyncProgressReporter

    observations = []

    original_report = SyncProgressReporter.report

    async def capture(reporter, **kwargs):
        await original_report(reporter, **kwargs)
        observations.append(reporter.snapshot())

    monkeypatch.setattr(SyncProgressReporter, "report", capture)
    monkeypatch.setattr(SyncProgressReporter, "_publish", AsyncMock())
    owner = SimpleNamespace(id=_USER_ID)
    mocked = SimpleNamespace(
        mint=AsyncMock(return_value=("tok123", None)),
        list_repos=AsyncMock(return_value=["acme/api", "acme/web"]),
        add=AsyncMock(side_effect=lambda *args, **kwargs: _added()),
        cognify=AsyncMock(return_value={}),
        get_user=AsyncMock(return_value=owner),
        owner=owner,
        observations=observations,
    )
    monkeypatch.setattr(sync_module, "mint_installation_token", mocked.mint)
    monkeypatch.setattr(sync_module, "list_installation_repositories", mocked.list_repos)
    # Patched at their home modules: the sync imports both lazily.
    monkeypatch.setattr(_add_module, "add", mocked.add)
    monkeypatch.setattr(_cognify_module, "cognify", mocked.cognify)
    monkeypatch.setattr(_users_methods, "get_user", mocked.get_user)
    return mocked


@pytest.mark.asyncio
async def test_default_sync_covers_every_installation_repo(mocks):
    await sync_module.sync_repositories(_credential())

    mocks.list_repos.assert_awaited_once_with("tok123")
    assert [call.args[0] for call in mocks.add.await_args_list] == [
        "https://github.com/acme/api.git",
        "https://github.com/acme/web.git",
    ]
    for call in mocks.add.await_args_list:
        assert call.kwargs == {
            "dataset_name": "github_acme_org",
            "user": mocks.owner,
            "skip_connection_test": True,
            "codegraph_config": {"repo_credentials": "tok123", "include_documents": False},
        }


@pytest.mark.asyncio
async def test_the_added_repositories_are_built_in_one_scoped_run(mocks):
    """A run per repository would leave the others out of each run in an installation
    past CLUSTER_INLINE_REBUILD_LIMIT, and each run would mark them for a rebuild."""
    names = [f"acme/repo{number}" for number in range(8)]
    added = [_added() for _ in names]
    mocks.add.side_effect = added

    await sync_module.sync_repositories(_credential(), names)

    mocks.cognify.assert_awaited_once_with(
        datasets=[_DATASET_ID],
        data_ids=[data_id for run in added for data_id in run.data_ids],
        user=mocks.owner,
    )


@pytest.mark.asyncio
async def test_nothing_is_built_before_every_repository_is_added(mocks):
    order = []
    mocks.add.side_effect = lambda *args, **kwargs: order.append("add") or _added()
    mocks.cognify.side_effect = lambda **kwargs: order.append("cognify") or {}

    await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert order == ["add", "add", "cognify"]


@pytest.mark.asyncio
async def test_a_token_without_an_expiry_is_minted_before_each_clone(mocks):
    mocks.mint.side_effect = [("listing", None), ("first", None), ("second", None)]

    await sync_module.sync_repositories(_credential())

    assert [
        call.kwargs["codegraph_config"]["repo_credentials"] for call in mocks.add.await_args_list
    ] == ["first", "second"]


@pytest.mark.asyncio
async def test_explicit_repo_list_skips_the_listing_call(mocks):
    await sync_module.sync_repositories(_credential(), ["acme/api"])

    mocks.list_repos.assert_not_awaited()
    mocks.add.assert_awaited_once()
    assert mocks.add.await_args.args == ("https://github.com/acme/api.git",)


@pytest.mark.asyncio
async def test_empty_installation_syncs_nothing(mocks):
    mocks.list_repos.return_value = []

    await sync_module.sync_repositories(_credential())

    mocks.add.assert_not_awaited()
    mocks.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_account_login_falls_back_to_the_installation_id(mocks):
    await sync_module.sync_repositories(_credential(provider_metadata=None), ["acme/api"])

    assert mocks.add.await_args.kwargs["dataset_name"] == "github_42"


@pytest.mark.asyncio
async def test_sync_reports_live_work_without_inventing_file_progress(mocks):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def add(*args, **kwargs):
        entered.set()
        await release.wait()
        return _added()

    mocks.add.side_effect = add
    task = asyncio.create_task(sync_module.sync_repositories(_credential(), ["acme/api"]))
    await entered.wait()
    progress = mocks.observations[-1]
    assert progress.state == "running"
    assert progress.unit == "repositories"
    assert progress.completed == 0
    assert progress.total == 1
    release.set()
    await task
    assert mocks.observations[-1].state == "succeeded"
    assert mocks.observations[-1].counts == {"processed": 1, "failed": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing,state",
    [(["acme/api", "acme/web"], "failed"), (["acme/api"], "partial")],
)
async def test_handled_repo_failures_are_not_reported_successful(mocks, failing, state):
    mocks.add.side_effect = [
        CodeRepositoryError(message="secret") if name in failing else _added()
        for name in ("acme/api", "acme/web")
    ]

    await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    progress = mocks.observations[-1]
    assert progress.state == state
    assert progress.counts == {"processed": 2 - len(failing), "failed": len(failing)}
    assert progress.reason == "processing_error"
    assert "secret" not in progress.model_dump_json()


@pytest.mark.asyncio
async def test_a_repository_that_cannot_be_cloned_fails_alone(mocks, caplog):
    mocks.add.side_effect = [CodeRepositoryError(message="Failed to clone"), _added()]

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert mocks.add.await_count == 2 and mocks.cognify.await_count == 1
    assert "failed for acme/api" in caplog.text
    assert mocks.observations[-1].state == "partial"


@pytest.mark.asyncio
async def test_a_failed_add_keeps_its_cause_and_the_token_never_reaches_the_log(mocks, caplog):
    mocks.add.side_effect = [
        PipelineRunErrored(
            pipeline_run_id=uuid4(),
            dataset_id=uuid4(),
            dataset_name="github_acme_org",
            error_class="CodeRepositoryError",
            error_message="Failed to clone with tok123",
        ),
        _added(),
    ]

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert "CodeRepositoryError: Failed to clone" in caplog.text
    assert "tok123" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("data_ids", [None, []], ids=["none", "empty"])
async def test_an_add_without_rows_fails_that_repository_and_builds_nothing(
    mocks, caplog, data_ids
):
    """It would otherwise be counted as added and never built."""
    web = _added()
    mocks.add.side_effect = [SimpleNamespace(dataset_id=_DATASET_ID, data_ids=data_ids), web]

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert mocks.add.await_count == 2
    assert mocks.cognify.await_args.kwargs["data_ids"] == web.data_ids
    assert "failed for acme/api" in caplog.text
    assert mocks.observations[-1].counts == {"processed": 1, "failed": 1}


@pytest.mark.asyncio
async def test_a_failed_build_fails_every_repository_added(mocks, caplog):
    """The build is one run. cognify() wraps what it raises, so the sync sees a cognee error."""
    mocks.add.side_effect = [CodeRepositoryError(message="Failed to clone"), _added(), _added()]
    mocks.cognify.side_effect = CognifyFailedError(
        error_class="RuntimeError", error_message="graph write failed"
    )

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web", "acme/docs"])

    assert mocks.cognify.await_count == 1
    assert "failed to build acme/web, acme/docs" in caplog.text
    progress = mocks.observations[-1]
    assert progress.state == "failed"
    assert progress.counts == {"processed": 0, "failed": 3}


@pytest.mark.asyncio
async def test_a_sync_that_added_nothing_builds_nothing(mocks):
    mocks.add.side_effect = CodeRepositoryError(message="Failed to clone")

    await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    mocks.cognify.assert_not_awaited()
    assert mocks.observations[-1].state == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [OSError("no space left"), asyncio.TimeoutError(), aiohttp.ClientError("connection reset")],
    ids=["os", "timeout", "client"],
)
async def test_an_io_or_network_failure_fails_that_repository_alone(mocks, caplog, error):
    mocks.add.side_effect = [error, _added()]

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert mocks.add.await_count == 2 and mocks.cognify.await_count == 1
    assert "failed for acme/api" in caplog.text
    assert mocks.observations[-1].state == "partial"


@pytest.mark.asyncio
async def test_an_error_add_raises_outside_the_caught_types_aborts_the_sync(mocks):
    mocks.add.side_effect = [TypeError("a bug"), _added()]

    with pytest.raises(TypeError):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert mocks.add.await_count == 1
    mocks.cognify.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_token_mint_aborts_the_sync(mocks):
    mocks.mint.side_effect = [("listing", None), RuntimeError("mint failed")]

    with pytest.raises(RuntimeError, match="mint failed"):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    mocks.add.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_repo_sync_preserves_cancellation(mocks):
    mocks.add.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await sync_module.sync_repositories(_credential(), ["acme/api"])
    assert mocks.observations[-1].state == "cancelled"


@pytest.mark.asyncio
async def test_repository_discovery_reports_each_page_without_claiming_a_total(monkeypatch):
    responses = []
    for names, next_url in [(["acme/api"], "https://api.github.com/page2"), (["acme/web"], None)]:
        response = MagicMock()
        response.status = 200
        response.json = AsyncMock(return_value={"repositories": [{"full_name": n} for n in names]})
        response.links = {"next": {"url": next_url}} if next_url else {}
        response.__aenter__ = AsyncMock(return_value=response)
        responses.append(response)
    session = MagicMock()
    session.get.side_effect = responses
    session.__aenter__ = AsyncMock(return_value=session)
    monkeypatch.setattr(sync_module.aiohttp, "ClientSession", lambda **kwargs: session)
    report = AsyncMock()
    monkeypatch.setattr(sync_module, "report_sync_progress", report)
    assert await sync_module.list_installation_repositories("secret") == ["acme/api", "acme/web"]
    assert [call.kwargs["completed"] for call in report.await_args_list] == [1, 2]
    assert all("total" not in call.kwargs for call in report.await_args_list)
    assert all("secret" not in str(call.kwargs) for call in report.await_args_list)


@pytest.mark.asyncio
async def test_a_token_far_from_expiry_is_reused_for_every_clone(mocks):
    from datetime import datetime, timedelta, timezone

    mocks.mint.return_value = ("tok123", datetime.now(timezone.utc) + timedelta(minutes=50))

    await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web", "acme/docs"])

    mocks.mint.assert_awaited_once()  # the listing token served all three clones
    assert {
        call.kwargs["codegraph_config"]["repo_credentials"] for call in mocks.add.await_args_list
    } == {"tok123"}


@pytest.mark.asyncio
async def test_a_token_close_to_expiry_is_renewed_before_the_clone(mocks):
    from datetime import datetime, timedelta, timezone

    soon = datetime.now(timezone.utc) + timedelta(minutes=2)
    later = datetime.now(timezone.utc) + timedelta(minutes=55)
    mocks.mint.side_effect = [("old", soon), ("new", later)]

    await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert mocks.mint.await_count == 2
    assert [
        call.kwargs["codegraph_config"]["repo_credentials"] for call in mocks.add.await_args_list
    ] == ["new", "new"]


@pytest.mark.asyncio
async def test_the_token_never_reaches_the_log_of_a_failed_repository(mocks, caplog):
    mocks.add.side_effect = [OSError("write failed, token tok123 rejected"), _added()]

    with caplog.at_level(logging.ERROR):
        await sync_module.sync_repositories(_credential(), ["acme/api", "acme/web"])

    assert "failed for acme/api" in caplog.text
    assert "tok123" not in caplog.text


@pytest.mark.asyncio
async def test_repository_discovery_refuses_a_next_page_off_the_api_host(monkeypatch):
    """SDK-832: the next link is the one request target taken from a response.

    The installation token rides along with every page, so a link that leaves
    api.github.com fails the listing instead of being followed (or being
    skipped, which would silently index a prefix of the installation).
    """
    response = MagicMock()
    response.status = 200
    response.json = AsyncMock(return_value={"repositories": [{"full_name": "acme/api"}]})
    response.links = {"next": {"url": "https://api.github.com.evil.example/page2"}}
    response.__aenter__ = AsyncMock(return_value=response)
    session = MagicMock()
    # The first page answers; a second request means the link was followed. The
    # fake fails it outright, since answering the same page again would make a
    # regression hang the test instead of failing it.
    session.get.side_effect = [response, AssertionError("the off-origin page was requested")]
    session.__aenter__ = AsyncMock(return_value=session)
    monkeypatch.setattr(sync_module.aiohttp, "ClientSession", lambda **kwargs: session)
    monkeypatch.setattr(sync_module, "report_sync_progress", AsyncMock())

    with pytest.raises(RuntimeError, match="paged off"):
        await sync_module.list_installation_repositories("secret")

    assert session.get.call_count == 1


@pytest.mark.parametrize(
    ("url", "same"),
    [
        ("https://api.github.com/installation/repositories?page=2", True),
        ("https://api.github.com:443/installation/repositories?page=2", True),
        ("https://api.github.com:8443/installation/repositories?page=2", False),
        ("http://api.github.com/installation/repositories?page=2", False),
        ("https://user:pw@api.github.com/installation/repositories", False),
        ("https://token@api.github.com/installation/repositories", False),
        ("https://api.github.com.evil.example/page2", False),
        ("https://evil.example/api.github.com/page2", False),
        ("https://api.github.com:notaport/page2", False),
        ("not a url", False),
        ("", False),
    ],
)
def test_pagination_stays_on_the_exact_api_origin(url, same):
    """SDK-832 review: scheme, host and effective port, and never userinfo."""
    assert sync_module._same_origin(url, sync_module.API_BASE_URL) is same


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, ""])
async def test_api_started_sync_clones_with_the_variable_unset(mocks, monkeypatch, setting):
    """The URLs are cognee-built on github.com, so the API-request default that refuses
    caller-chosen clone URLs does not apply: the clone runs as system work."""
    from cognee.modules.operations.origin import (
        ORIGIN_API,
        ORIGIN_BACKGROUND,
        get_operation_origin,
        operation_origin_scope,
    )
    from cognee.tasks.web_scraper.ssrf_protection import is_http_requests_allowed

    if setting is None:
        monkeypatch.delenv("ALLOW_HTTP_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("ALLOW_HTTP_REQUESTS", setting)
    seen = {}

    async def add(*args, **kwargs):
        seen["origin"] = get_operation_origin()
        seen["allowed"] = is_http_requests_allowed()
        return _added()

    mocks.add.side_effect = add

    with operation_origin_scope(ORIGIN_API):
        await sync_module.sync_repositories(_credential(), ["acme/api"])
        assert get_operation_origin() == ORIGIN_API  # restored after the clone

    assert seen == {"origin": ORIGIN_BACKGROUND, "allowed": True}
