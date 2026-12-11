"""Sync a GitHub installation's repositories into the code graph.

Thin orchestration over add() and cognify(): mint a fresh installation token,
resolve which repositories to index, ``add()`` each one by its clone URL, then
build the rows those adds returned in one ``cognify(data_ids=...)`` run. One run
for the sync, not one per repository: a dataset's repositories are extracted
together, and a run scoped to one repository of a large installation leaves the
others to a later run (``CLUSTER_INLINE_REBUILD_LIMIT``), so per-repository runs
would mark each other for a rebuild on every sync. Clone reuse and the skip on
unchanged repositories live in ``resolve_repo_source`` and the code graph tasks,
which is what makes re-running this on every webhook cheap and idempotent.

The token reaches git through ``codegraph_config["repo_credentials"]``, never
the URL. The indexed graph is searchable via ``SearchType.CODE`` (the code route
produces no chunks or embeddings by design), and the repositories' documents are
not ingested (``include_documents`` off), so a sync makes no LLM or embedding
calls however many repositories it covers.

One dataset per installation (``github_<org>``), not per repository: per-repo
datasets would mean one isolated database per repo under backend access control.
"""

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from cognee.modules.integrations.github.app_auth import (
    API_BASE_URL,
    _api_headers,
    mint_installation_token,
)
from cognee.modules.integrations.models.IntegrationCredential import IntegrationCredential
from cognee.modules.integrations.outbound import client_session
from cognee.modules.integrations.sync_progress import report_sync_progress, track_sync
from cognee.modules.operations.origin import ORIGIN_BACKGROUND, operation_origin_scope

logger = logging.getLogger(__name__)

_TIMEOUT = aiohttp.ClientTimeout(total=30)

# GitHub's ``owner/repo``: an owner of letters, digits and hyphens, a repository
# of letters, digits, '.', '_' and '-'. Checked before a name becomes a clone URL.
_FULL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")

GITHUB_DATASET_PREFIX = "github"

# A token is renewed before a clone when less than this is left. A clone that outlives
# its token fails for that repository alone.
_TOKEN_RENEWAL = timedelta(minutes=10)


def dataset_name_for_account(account_login: str) -> str:
    """The one dataset an installation's repositories land in."""
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", account_login).strip("_").lower()
    return f"{GITHUB_DATASET_PREFIX}_{slug or 'account'}"


def clone_url(full_name: str) -> str:
    """The credential-free https clone URL for a repository.

    Deliberately carries no token: auth travels out-of-band as
    ``repo_credentials`` (injected into git via environment config by
    ``resolve_repo_source``), so no URL-derived string — clone slugs, result
    items, logs, git error output — can ever leak a secret. Raises ``ValueError``
    for anything that is not a GitHub ``owner/repo`` name.
    """
    if not _FULL_NAME.fullmatch(full_name):
        raise ValueError(f"Not a GitHub repository name: {full_name!r}")
    return f"https://github.com/{full_name}.git"


def _next_page_url(response: aiohttp.ClientResponse) -> str | None:
    """The ``Link: rel="next"`` page, only when it stays on the GitHub API host.

    The header is the one request target this module takes from a response,
    and the installation token travels with every page, so a page is
    followed only on the API origin; anything else fails the listing rather
    than sending the token elsewhere or silently indexing a prefix.
    """
    next_link = response.links.get("next", {}).get("url")
    if not next_link:
        return None
    if not _same_origin(str(next_link), API_BASE_URL):
        raise RuntimeError("GitHub repository listing paged off the API origin; refusing")
    return str(next_link)


def _same_origin(url: str, origin: str) -> bool:
    """Whether ``url`` has exactly ``origin``'s scheme, host and effective port, and no userinfo."""
    try:
        parts, expected = urlsplit(url), urlsplit(origin)
        port, expected_port = parts.port, expected.port
    except ValueError:  # an unparseable port is not the API origin
        return False
    default = {"https": 443, "http": 80}
    return (
        parts.scheme == expected.scheme
        and parts.hostname is not None
        and parts.hostname == expected.hostname
        and parts.username is None
        and parts.password is None
        and (port or default.get(parts.scheme)) == (expected_port or default.get(expected.scheme))
    )


async def list_installation_repositories(token: str) -> list[str]:
    """Full names (``org/repo``) of every repository the installation covers."""
    full_names: list[str] = []
    url: str | None = f"{API_BASE_URL}/installation/repositories?per_page=100"
    async with client_session("github", timeout=_TIMEOUT) as session:
        while url:
            async with session.get(
                url, headers=_api_headers(token), allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"GitHub installation repository listing failed: HTTP {response.status}"
                    )
                payload: dict[str, Any] = await response.json()
                full_names.extend(
                    repo["full_name"] for repo in payload.get("repositories", []) if repo
                )
                await report_sync_progress(
                    phase="discovering",
                    completed=len(full_names),
                    unit="repositories",
                    counts={"scanned": len(full_names)},
                )
                url = _next_page_url(response)
    return full_names


async def _add_repository(full_name: str, dataset_name: str, owner, token: str):
    """Add one repository and return the add's run info: its dataset and the rows to build."""
    from cognee.api.v1.add import add
    from cognee.modules.pipelines.exceptions import PipelineRunFailedError
    from cognee.modules.pipelines.models import PipelineRunErrored

    added = await add(
        clone_url(full_name),
        dataset_name=dataset_name,
        user=owner,
        # A code-only add needs no provider: the sync makes no LLM or embedding calls.
        skip_connection_test=True,
        codegraph_config={
            "repo_credentials": token,
            # The code graph is the point of the sync: indexing every repository's
            # README and docs would mean LLM extraction and embeddings for an
            # installation's whole prose, on every webhook.
            "include_documents": False,
        },
    )
    if isinstance(added, PipelineRunErrored):
        # Git keeps the token out of every string it builds, so this is a second line of
        # defence: the error logs itself when built, so the token goes before that.
        raise PipelineRunFailedError(
            message=f"GitHub repository add failed: {added.error_class}: {added.error_message}".replace(
                token, "[secret]"
            )
        )
    if not added.data_ids:
        # Without rows the repository would be counted as added and never built:
        # this repository fails, the others go on.
        raise PipelineRunFailedError(message="GitHub repository add returned no data to build.")
    return added


async def sync_repositories(
    credential: IntegrationCredential,
    repo_full_names: list[str] | None = None,
) -> None:
    """Index ``repo_full_names`` (default: every repo the installation covers).

    Adds each repository in turn, then builds the added ones in one cognify run —
    callers are already off the request path (the post-install hook and webhook
    handling both run detached), so there is nothing to hand off to. A repository
    that cannot be cloned or stored (a cognee error, an I/O or network failure) is
    logged and the sync moves on. The build is one run, so a build that fails is
    logged and fails every repository added in this sync. A failed token mint
    (installation-wide) aborts the sync, and so does an error of another type from
    add() or from cognify() before its pipeline runs (for example a migration or
    database error while resolving the rows).

    The token is renewed before a clone whenever it is close to expiring, so a very large
    installation never starts a transfer near the end of one token's hour.
    """
    # Imported here, not at module top: this module is imported at API
    # startup (via the adapter registration), and cognee's package root is
    # heavyweight.
    from cognee.api.v1.cognify.cognify import cognify
    from cognee.exceptions import CogneeApiError
    from cognee.modules.operations import scrub_error_message
    from cognee.modules.users.methods import get_user

    async with track_sync("github", credential) as reporter:
        installation_id = int(credential.provider_account_id)
        token, expires_at = await mint_installation_token(installation_id)

        if repo_full_names is None:
            await report_sync_progress(phase="discovering", unit="repositories")
            repo_full_names = await list_installation_repositories(token)
        await report_sync_progress(
            phase="processing", completed=0, total=len(repo_full_names), unit="repositories"
        )
        if not repo_full_names:
            logger.info(
                "GitHub installation %s has no repositories to sync", credential.provider_account_id
            )
            return

        account_login = (credential.provider_metadata or {}).get("account_login") or str(
            credential.provider_account_id
        )
        owner = await get_user(credential.user_id)

        dataset_name = dataset_name_for_account(account_login)
        logger.info(
            "Syncing %d GitHub repositories for %s into dataset %s",
            len(repo_full_names),
            account_login,
            dataset_name,
        )
        handled = (CogneeApiError, OSError, aiohttp.ClientError, asyncio.TimeoutError)
        processed = failed = 0
        dataset_id = None
        added_names: list[str] = []
        data_ids: list = []
        for position, full_name in enumerate(repo_full_names, start=1):
            if expires_at is None or expires_at - datetime.now(timezone.utc) < _TOKEN_RENEWAL:
                token, expires_at = await mint_installation_token(installation_id)
            try:
                # Cloning follows ALLOW_HTTP_REQUESTS, whose unset default refuses API
                # requests because their callers choose the URL. These URLs are built
                # here, on github.com, from names GitHub itself returned, so the sync
                # runs as system work: unset clones, and a set value that disables HTTP
                # still refuses (track_sync above already stopped that case).
                with operation_origin_scope(ORIGIN_BACKGROUND):
                    added = await _add_repository(full_name, dataset_name, owner, token)
            except handled as error:
                message = scrub_error_message(str(error).replace(token, "[secret]"))
                logger.error(
                    "GitHub sync for %s failed for %s: %s", account_login, full_name, message
                )
                failed += 1
            else:
                dataset_id = added.dataset_id
                added_names.append(full_name)
                data_ids.extend(added.data_ids)
            # Nothing is built yet, so none is processed: the build below reports that.
            await report_sync_progress(
                phase="processing",
                completed=position,
                total=len(repo_full_names),
                unit="repositories",
                counts={"processed": 0, "failed": failed},
            )
        if added_names:
            try:
                # One run for every repository added: each is among the run's own rows,
                # so none is left out and marked for a later rebuild, and the edges
                # between them are built. cognify() wraps a failure of the pipeline
                # run in a cognee error (raise_on_error is on).
                with operation_origin_scope(ORIGIN_BACKGROUND):
                    await cognify(datasets=[dataset_id], data_ids=data_ids, user=owner)
            except handled as error:
                message = scrub_error_message(str(error).replace(token, "[secret]"))
                logger.error(
                    "GitHub sync for %s failed to build %s: %s",
                    account_login,
                    ", ".join(added_names),
                    message,
                )
                failed += len(added_names)
            else:
                processed = len(added_names)
            await report_sync_progress(
                phase="processing",
                completed=len(repo_full_names),
                total=len(repo_full_names),
                unit="repositories",
                counts={"processed": processed, "failed": failed},
            )
        if failed:
            logger.warning(
                "GitHub sync for %s finished with %d failed repositories", account_login, failed
            )
            await reporter.finish(
                "partial" if processed else "failed",
                counts={"processed": processed, "failed": failed},
                reason="processing_error",
            )
