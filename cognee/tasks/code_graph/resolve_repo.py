"""Resolve repository specs (local paths or remote git URLs) to local clones.

Used by ``add()`` to recognise a GitHub/GitLab repository URL
(:func:`code_repo_clone_url`) and shallow-clone it for the enola code-graph
route, and to clone every spec of a call that declares its repositories
(``codegraph_config={"treat_as_repository": True}``). Clones live under
``BaseConfig.repos_root_directory`` (``~/.cognee/repos`` by default), in a
directory per tenant (or per user outside a tenant) when a caller is known. An
existing clone is reused only after the caller's own fetch succeeds; a failed
fetch raises. Callers of one clone take turns. A ``branch`` can be chosen for a
remote repository; each branch is cloned into a directory of its own.
"""

import asyncio
import base64
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from fastapi import status

from cognee.base_config import get_base_config
from cognee.exceptions import CogneeSystemError
from cognee.infrastructure.locks.repo_clone_lock import repo_clone_lock
from cognee.shared.logging_utils import get_logger

logger = get_logger("code_graph")

_REMOTE_PREFIXES = ("https://", "http://", "git@", "ssh://")
_ALLOWED_GIT_SSH_HOSTS_ENV = "COGNEE_ALLOWED_GIT_SSH_HOSTS"

# github.com / gitlab.com repository roots are detected by shape; any other
# host is a repository only when the URL ends in ".git". These are the
# two-segment forge paths that are site pages, not <owner>/<repo>.
_GITHUB_RESERVED_OWNERS = frozenset(
    {
        "about",
        "apps",
        "collections",
        "enterprise",
        "explore",
        "features",
        "login",
        "marketplace",
        "notifications",
        "organizations",
        "orgs",
        "pricing",
        "search",
        "security",
        "settings",
        "site",
        "sponsors",
        "topics",
        "trending",
        "users",
    }
)
_GITLAB_RESERVED_GROUPS = frozenset(
    {
        "admin",
        "api",
        "dashboard",
        "explore",
        "groups",
        "help",
        "oauth",
        "profile",
        "projects",
        "search",
        "users",
    }
)


def default_clones_dir() -> Path:
    """Where remote repositories are cloned: ``BaseConfig.repos_root_directory``.

    ``COGNEE_REPOS_DIR``, default ``~/.cognee/repos``. Read at call time. The
    same directory is one of ingestion's always-allowed local roots, so the
    document files of a clone can be added by path.
    """
    return Path(get_base_config().repos_root_directory)


def owner_clones_dir(user) -> Path:
    """The clones of one tenant, or of one user outside any tenant:
    ``<default_clones_dir()>/<tenant id or user id>``.

    Keyed the way a dataset's data root is, so the clones of different tenants
    never share a directory. Users of one tenant share it;
    ``resolve_repo_source`` reuses a clone only for a caller that can fetch the
    repository itself.
    """
    return default_clones_dir() / str(user.tenant_id or user.id)


class CodeRepositoryError(CogneeSystemError):
    def __init__(
        self,
        message: str = "Could not resolve the code repository.",
        name: str = "CodeRepositoryError",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
    ):
        super().__init__(message, name, status_code)


def _extract_ssh_host(url: str) -> str | None:
    """Extract the target hostname or IP literal from an ``ssh://`` or ``git@host:path`` spec."""
    if url.lower().startswith("ssh://"):
        return urlsplit(url).hostname
    if url.startswith("git@"):
        rest = url[len("git@") :]
        if rest.startswith("["):
            end = rest.find("]")
            if end == -1 or end + 1 >= len(rest) or rest[end + 1] != ":":
                return None
            return rest[1:end] or None
        host, sep, _ = rest.partition(":")
        return host or None if sep else None
    return None


def _is_allowlisted_ssh_host(host: str | None) -> bool:
    """Whether ``host`` is explicitly permitted by ``COGNEE_ALLOWED_GIT_SSH_HOSTS``."""
    if not host:
        return False
    raw = os.getenv(_ALLOWED_GIT_SSH_HOSTS_ENV, "")
    allowed = {
        entry.strip().lower().strip("[]") for entry in raw.split(",") if entry.strip()
    }
    return host.lower().strip("[]") in allowed


async def _validate_remote_repo_url(url: str) -> None:
    """Enforce outbound SSRF validation for http(s) and ssh/scp git repository specs."""
    from cognee.tasks.web_scraper.ssrf_protection import (
        SSRFProtectionError,
        validate_outbound_host,
        validate_outbound_url,
    )

    try:
        if url.lower().startswith(("http://", "https://")):
            await validate_outbound_url(url)
        else:
            host = _extract_ssh_host(url)
            if not _is_allowlisted_ssh_host(host):
                await validate_outbound_host(host)
    except SSRFProtectionError as error:
        raise CodeRepositoryError(
            message=f"Refusing to clone '{redact_repo_spec(url)}': {error.message}",
            status_code=error.status_code,
        ) from error


def is_remote_repo(spec) -> bool:
    """Whether the spec is a remote git URL rather than a local path."""
    return isinstance(spec, str) and spec.startswith(_REMOTE_PREFIXES)


def code_repo_clone_url(spec) -> str | None:
    """The clone URL when an http(s) string names a whole git repository, else None.

    This is what lets ``add()`` treat ``https://github.com/<owner>/<repo>`` as a
    code project instead of a web page to scrape. Detected: repository roots on
    github.com (``<owner>/<repo>``) and gitlab.com (``<group>/<repo>``, nested
    groups included), with an optional ``.git`` suffix, trailing slash, ``www.``
    prefix, query or fragment -- and any http(s) URL ending in ``.git`` on any
    host. Deeper forge URLs (``/blob/``, ``/tree/``, ``/issues``, ``/pull/``,
    GitLab's ``/-/`` pages) and forge site pages (``/topics/x``, ``/explore``)
    name pages, not repositories, and are left to the web-page path. ``git@``
    and ``ssh://`` specs are not detected: they have no web-page reading to
    disambiguate from and stay explicit via
    ``codegraph_config={"treat_as_repository": True}``.

    The returned URL is normalised for ``git clone``: query and fragment
    dropped, trailing slash removed, userinfo (a token) kept -- redact it with
    :func:`redact_repo_spec` before persisting or logging.
    """
    if not isinstance(spec, str):
        return None
    parts = urlsplit(spec.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    host = parts.hostname.lower()
    host = host.removeprefix("www.")
    segments = [segment for segment in parts.path.split("/") if segment]
    if len(segments) < 2:
        return None

    if segments[-1].endswith(".git"):
        is_repo = True
    elif host == "github.com":
        is_repo = len(segments) == 2 and segments[0] not in _GITHUB_RESERVED_OWNERS
    elif host == "gitlab.com":
        is_repo = "-" not in segments and segments[0] not in _GITLAB_RESERVED_GROUPS
    else:
        is_repo = False
    if not is_repo:
        return None
    return urlunsplit((parts.scheme, parts.netloc, "/" + "/".join(segments), "", ""))


def redact_repo_spec(spec: str | Path) -> str:
    """The spec with any URL-embedded credentials removed.

    Connectors pass short-lived tokens in the URL userinfo
    (``https://x-access-token:<token>@github.com/...``); anything persisted
    or logged — clone slugs, the stored git remote, result items, error
    messages — must use this form instead of the raw spec.
    """
    url = str(spec)
    if "://" not in url:
        return url
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    host = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))


def _clone_slug(url: str, branch: str | None = None) -> str:
    """A stable directory name for a remote URL, e.g. 'github.com-org-repo'.

    A chosen branch gets its own directory beside it, e.g. 'github.com-org-repo@dev-<hash>',
    so no clone is ever replaced under another caller. The hash of the exact name keeps
    apart branches the readable part merges: case-insensitive file systems, and the
    characters replaced here.
    """
    tail = url.split("://")[-1].replace(":", "/").rstrip("/")
    tail = tail.removesuffix(".git")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", tail).strip("-.")
    if branch is None:
        return slug
    readable = re.sub(r"[^A-Za-z0-9._-]+", "-", branch)[:40]
    return f"{slug}@{readable}-{hashlib.sha256(branch.encode()).hexdigest()[:8]}"


def clone_dir(url: str, branch: str | None = None, clones_dir: Path | None = None) -> Path:
    """Where :func:`resolve_repo_source` clones the credential-free ``url`` on ``branch``
    (None: the remote's default branch, in the directory every clone had before)."""
    return (Path(clones_dir) if clones_dir else default_clones_dir()) / _clone_slug(url, branch)


# git's refname rules that cannot appear anywhere in a branch name: control
# characters, space, ~ ^ : ? * [ and backslash.
_BRANCH_FORBIDDEN_CHARS = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]")


def _invalid_branch_reason(branch) -> str | None:
    """Why ``branch`` cannot be a branch name, or None: ``git check-ref-format --branch``
    semantics (checked on git 2.50.1; a bare ``@`` is refused on purpose), so a name git
    would read as an option never reaches it."""
    if not isinstance(branch, str) or not branch:
        return "it must be a non-empty string"
    if branch.startswith("-"):
        return "it must not start with '-'"
    if branch in ("HEAD", "@"):
        return f"'{branch}' is not a branch name"
    if _BRANCH_FORBIDDEN_CHARS.search(branch):
        return "it contains a space, control character or one of ~ ^ : ? * [ \\"
    if ".." in branch or "@{" in branch or "//" in branch:
        return "it contains '..', '@{' or '//'"
    if branch.startswith("/") or branch.endswith(("/", ".")):
        return "it must not start with '/' or end with '/' or '.'"
    if any(part.startswith(".") or part.endswith(".lock") for part in branch.split("/")):
        return "a path component must not start with '.' or end with '.lock'"
    return None


def check_branch_name(branch) -> None:
    """Raise ``ValueError`` unless ``branch`` is a usable branch name."""
    reason = _invalid_branch_reason(branch)
    if reason is not None:
        raise ValueError(f"Invalid branch name {branch!r}: {reason}.")


def _credential_env(token: str, url: str) -> dict:
    """Auth for git over https, injected as environment-level git config.

    The environment channel (git >= 2.31) keeps the token out of argv (which
    any local process can read from the process listing), out of every
    URL-shaped string (so nothing derived from the URL can leak it into
    logs or error messages), and out of the on-disk remote config.

    The header is scoped to the origin of the credential-free ``url``
    (``http.<origin>/.extraHeader``): git and git-lfs send it only to that
    host, never to another server a request ends up at.
    """
    parts = urlsplit(url)
    # netloc, not hostname: hostname drops an IPv6 literal's brackets, which git needs.
    origin = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"http.{origin}/.extraHeader",
        "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
    }


# Git LFS is disabled for every git command cognee runs: an LFS file is left
# as its small pointer file.
_LFS_OFF_ARGS = (
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.required=false",
)
_LFS_OFF_ENV = {"GIT_LFS_SKIP_SMUDGE": "1"}
# git authenticates with what the caller passed and nothing else: it must never
# ask the server's terminal for a username or password in the caller's place.
_NO_PROMPT_ENV = {"GIT_TERMINAL_PROMPT": "0"}
# Isolate SSH from user/system ssh config (~/.ssh/config aliases, ProxyCommand)
# so the validated host is the host OpenSSH actually connects to.
_SSH_ISOLATION_ENV = {"GIT_SSH_COMMAND": f"ssh -F {os.devnull} -o ProxyCommand=none"}
# A transfer that stalls is stopped by git itself: below 1 KB/s for 60 s, git gives
# up and cleans up after itself, like any failed clone or fetch. A large repository
# that keeps arriving is never cut off, however long it takes. (HTTP(S) remotes,
# the forge URLs; an ssh remote follows the server's own ssh settings.)
_STALL_LIMIT_BYTES_PER_SECOND = 1000
_STALL_SECONDS = 60


def _stall_args() -> tuple:
    return (
        "-c",
        f"http.lowSpeedLimit={_STALL_LIMIT_BYTES_PER_SECOND}",
        "-c",
        f"http.lowSpeedTime={_STALL_SECONDS}",
    )


def read_git(repo_path: Path, *args: str, stdin: str | None = None) -> tuple[int, str] | None:
    """Run one read-only git command in a folder: ``(exit code, stdout)``.

    None when git is not installed. For questions about a checkout (its commit, its
    remote, the files it ignores); it blocks, so call it from a thread.
    """
    git_binary = shutil.which("git")
    if git_binary is None:
        return None
    answer = subprocess.run(
        [git_binary, "-C", str(repo_path), *args],
        input=stdin.encode() if stdin is not None else None,
        capture_output=True,
        check=False,
    )
    return answer.returncode, answer.stdout.decode(errors="replace")


def repository_key(url: str) -> str:
    """What two spellings of one remote share: ``host/owner/repo``, lower-cased.

    ``https://github.com/org/repo.git`` and ``git@github.com:org/repo`` name the
    same repository and get the same key.
    """
    tail = url.strip().split("://")[-1].rsplit("@", 1)[-1].replace(":", "/")
    return tail.rstrip("/").removesuffix(".git").lower()


async def _run_git(args, cwd: Path | None = None, env: dict | None = None) -> tuple:
    git_binary = shutil.which("git")
    if git_binary is None:
        raise CodeRepositoryError(
            message="git is required to clone remote repositories but was not found on PATH."
        )
    process = await asyncio.create_subprocess_exec(
        git_binary,
        *_LFS_OFF_ARGS,
        *_stall_args(),
        *args,
        cwd=str(cwd) if cwd else None,
        env={**os.environ, **_LFS_OFF_ENV, **_NO_PROMPT_ENV, **_SSH_ISOLATION_ENV, **(env or {})},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        # The caller went away (a cancelled request). git has to have stopped before
        # the clone's lock passes to the next caller, who would otherwise meet its lock
        # files. Terminated, not killed, so that git removes those files itself.
        if process.returncode is None:
            process.terminate()
        await process.wait()
        raise
    return process.returncode, stderr.decode(errors="replace")


async def _remote_ref_missing(remote: str, branch: str, env: dict | None) -> bool:
    """Whether the remote answers and has no branch called ``branch``.

    ``ls-remote --exit-code`` ends with status 2 exactly when it reached the remote
    and nothing matched, which git's error text, by locale and version, cannot tell.
    """
    returncode, _stderr = await _run_git(
        ["ls-remote", "--exit-code", remote, f"refs/heads/{branch}"], env=env
    )
    return returncode == 2


async def resolve_repo_source(
    spec: str | Path,
    clones_dir: Path | None = None,
    credentials: str | None = None,
    branch: str | None = None,
) -> Path:
    """Return a local directory for the repo spec, shallow-cloning remote URLs.

    Local paths are validated and returned as-is. Remote URLs are cloned with
    ``--depth 1`` into ``clones_dir`` (default :func:`default_clones_dir`; callers
    with a user pass :func:`owner_clones_dir`). An existing clone is reused only
    after this call fetches the repository with its own ``credentials`` and resets
    the clone to what it fetched; a fetch that fails raises, so a clone made with
    another caller's token is never served to a caller who cannot fetch it.
    Calls for one clone directory take turns (:func:`repo_clone_lock`): git fails a
    fetch that meets another's in the same clone, so a second caller waits for the
    first and then fetches for itself. Other clones are never waited for.
    Remote resolution follows ``ALLOW_HTTP_REQUESTS``: API calls need an
    explicit opt-in; other surfaces allow it unless a set value disables it. The
    refusal names the setting and reports HTTP 403.

    ``branch`` clones that branch instead of the remote's default, into a directory of
    its own (see :func:`_clone_slug`); fetching and resetting follows a force push on
    either. A branch the remote does not have raises, and a local path rejects
    ``branch``.

    ``credentials`` is the preferred way to authenticate against a private
    https remote (e.g. a GitHub App installation token): it reaches git only
    through environment-level config (see :func:`_credential_env`), so the
    URL — and everything derived from it (slug, remote, logs, errors) —
    never carries a secret. Embedding credentials in the URL userinfo still
    works but is the legacy path.
    """
    if not is_remote_repo(spec):
        if branch is not None:
            raise CodeRepositoryError(
                message=f"branch is only supported for remote repositories, but '{spec}' is a "
                "local path. Check the branch out in that directory instead.",
                status_code=status.HTTP_400_BAD_REQUEST,  # a caller mistake, not a failure
            )
        from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path

        # Repo specs can arrive from outside the SDK (CLI arguments, API
        # callers), so local paths take the same containment check as
        # ingestion's local-file reads (enforced only when
        # COGNEE_ALLOWED_LOCAL_FILE_ROOTS is set).
        try:
            path = resolve_local_path(spec)
        except ValueError:
            raise CodeRepositoryError(
                message=f"Repository path '{spec}' is outside the allowed local roots. "
                "Add its root to COGNEE_ALLOWED_LOCAL_FILE_ROOTS to index it."
            )
        if not path.is_dir():
            raise CodeRepositoryError(
                message=f"Repository path '{spec}' is not a directory. "
                "Pass a local repo path or a remote git URL."
            )
        return path

    from cognee.tasks.web_scraper.ssrf_protection import (
        SSRFProtectionError,
        require_http_requests_allowed,
    )

    try:
        require_http_requests_allowed()
    except SSRFProtectionError as error:
        raise CodeRepositoryError(message=error.message, status_code=error.status_code) from error

    url = str(spec)

    # SSRF: the URL is caller-supplied and git runs server-side, so every remote
    # transport (http(s), ssh://, and git@host:) must clear outbound host
    # validation -- resolve the host and refuse internal/reserved addresses.
    # Operators who need an internal git server over SSH can opt in specific
    # hostnames/IPs via COGNEE_ALLOWED_GIT_SSH_HOSTS. Non-http, non-ssh
    # transports (file://, ext::, which git would execute) never reach here --
    # they do not match _REMOTE_PREFIXES and are handled as local paths above.
    await _validate_remote_repo_url(url)

    # Slug, remote, logs, and errors all use the credential-free URL: tokens
    # in the userinfo are short-lived, so persisting one anywhere would both
    # leak it and (via the slug) mint a new clone dir per sync.
    clean_url = redact_repo_spec(url)
    has_credentials = clean_url != url

    def _scrub(text: str) -> str:
        # git error output often echoes the URL, token included. Strip the
        # exact spec first, then any other URL userinfo git may print (e.g.
        # a redirect target or a credential-helper rewrite of the URL).
        if has_credentials:
            text = text.replace(url, clean_url)
        return re.sub(r"://[^/\s@]+@", "://", text)

    auth_env = _credential_env(credentials, clean_url) if credentials else None

    base = Path(clones_dir) if clones_dir else default_clones_dir()
    target = clone_dir(clean_url, branch, base)
    # The slug regex already forbids separators and dot-runs; keep an
    # explicit containment check so a clone can never land outside the
    # clones directory regardless of what the URL decomposed into.
    base_real = os.path.realpath(base)
    if not os.path.realpath(target).startswith(base_real.rstrip(os.sep) + os.sep):
        raise CodeRepositoryError(message=f"Could not derive a safe clone name for {clean_url}.")

    def _branch_not_found() -> CodeRepositoryError:
        return CodeRepositoryError(message=f"Branch '{branch}' was not found in '{clean_url}'.")

    # One caller at a time writes this clone: git fails a clone or a fetch that meets
    # the lock files of another. Held for the git commands only, never while the
    # repository is read, and only callers of this same directory wait.
    async with repo_clone_lock(target):
        if (target / ".git").is_dir():
            # An existing clone is used only once this call has fetched the
            # repository with its own credentials: the clone may have been made with
            # someone else's. So a failed fetch raises; it never falls back to the
            # clone on disk.
            #
            # Fetch and reset, not pull: a rebased or force-pushed branch is not a
            # fast-forward, and a shallow clone that cannot fast-forward would
            # otherwise never refresh again. Legacy URL-embedded credentials fetch
            # from the explicit URL instead of the stored remote (which is
            # deliberately credential-free); out-of-band credentials ride the
            # environment. A branch is spelled out as a ref because git resolves a
            # bare name itself (a tag before a branch, '+x' as a force refspec);
            # no branch follows the remote's default.
            remote = url if has_credentials else "origin"
            ref = f"refs/heads/{branch}" if branch is not None else "HEAD"
            returncode, stderr = await _run_git(
                ["fetch", "--depth", "1", remote, ref], cwd=target, env=auth_env
            )
            if returncode != 0:
                if branch is not None and await _remote_ref_missing(url, branch, auth_env):
                    raise _branch_not_found()
                raise CodeRepositoryError(
                    message=f"Could not fetch '{clean_url}' to refresh its clone: "
                    f"{_scrub(stderr[-1000:])}"
                )
            returncode, stderr = await _run_git(["reset", "--hard", "FETCH_HEAD"], cwd=target)
            if returncode != 0:
                raise CodeRepositoryError(
                    message=f"Could not update the clone of '{clean_url}': {_scrub(stderr[-1000:])}"
                )
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        # Checked first: 'clone --branch' falls back to a tag of that name and leaves HEAD
        # detached, which no later fetch of the branch would follow.
        if branch is not None and await _remote_ref_missing(url, branch, auth_env):
            raise _branch_not_found()
        logger.info("Cloning %s into %s", clean_url, target)
        # core.symlinks=false: git otherwise materializes symlinks committed in the
        # remote, and nothing re-validates paths under the clone afterwards -- a repo
        # containing '.enola -> ~/.ssh' would have the enola snapshot written through it,
        # and 'mod.py -> /proc/self/environ' would be read into the code graph. With this
        # set, git writes each symlink as a regular file containing its target path.
        # Passed via -c on clone so it is persisted into the new repo's config and the
        # later fetch and reset honour it too.
        branch_args = ["--branch", branch] if branch is not None else []
        returncode, stderr = await _run_git(
            ["clone", "-c", "core.symlinks=false", "--depth", "1", *branch_args, url, str(target)],
            env=auth_env,
        )
        if returncode != 0:
            raise CodeRepositoryError(
                message=f"Failed to clone '{clean_url}': {_scrub(stderr[-1000:])}"
            )
        if has_credentials:
            await _run_git(["remote", "set-url", "origin", clean_url], cwd=target)
        return target
