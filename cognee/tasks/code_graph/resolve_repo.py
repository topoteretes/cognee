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
import ipaddress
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


def _pinned_http_env(url: str, addresses: list, env: dict | None) -> dict:
    """Pin libcurl DNS without changing the URL, TLS hostname or credential scope.

    Redirects are refused because git cannot call our guard on a new target.
    Config is process-local, never persisted into the cloned repository.
    """
    parts = urlsplit(url)
    host = parts.hostname
    port = parts.port or (443 if parts.scheme == "https" else 80)
    ips = ",".join(f"[{ip}]" if ip.version == 6 else str(ip) for ip in addresses)
    result = dict(env or {})
    config = [
        ("http.curloptResolve", ""),  # Clear inherited resolution entries.
        ("http.followRedirects", "false"),
        ("http.proxy", ""),
        ("http.sslVerify", "true"),
    ]
    try:
        ipaddress.ip_address(host)
    except ValueError:
        config.insert(1, ("http.curloptResolve", f"{host}:{port}:{ips}"))
    # Literal hosts cannot rebind; curl's HOST:PORT parser cannot encode IPv6
    # literals on all supported versions, so they need no resolution override.
    count = int(result.get("GIT_CONFIG_COUNT", "0"))
    for key, value in config:
        result[f"GIT_CONFIG_KEY_{count}"] = key
        result[f"GIT_CONFIG_VALUE_{count}"] = value
        count += 1
    result["GIT_CONFIG_COUNT"] = str(count)
    result["GIT_CONFIG_PARAMETERS"] = ""
    result.pop("GIT_SSL_NO_VERIFY", None)
    result["GIT_CONFIG_NOSYSTEM"] = "1"
    result["GIT_CONFIG_GLOBAL"] = os.devnull
    for name in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        result[name] = ""
    return result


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


def is_remote_repo(spec) -> bool:
    """Whether the spec is a remote git URL rather than a local path."""
    return isinstance(spec, str) and spec.startswith(_REMOTE_PREFIXES)


def code_repo_clone_url(spec, *, normalize_transport: bool = True) -> str | None:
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
    try:
        parts = urlsplit(spec.strip())
        port = parts.port
    except ValueError:
        return None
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
    scheme, netloc = parts.scheme, parts.netloc
    if normalize_transport and host in {"github.com", "gitlab.com"} and port in {None, 80, 443}:
        scheme = "https"
        userinfo = parts.netloc.rpartition("@")[0]
        netloc = (userinfo + "@" if userinfo else "") + host
        if host == "gitlab.com" and not segments[-1].endswith(".git"):
            segments[-1] += ".git"
    return urlunsplit((scheme, netloc, "/" + "/".join(segments), "", ""))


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
    """The historical directory basename used as the code-graph repository name.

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


def repository_identity(url: str) -> Path:
    """Pre-pinning row identity, independent of the hardened clone cache path.

    This path is only a database identity input, never a directory to open.
    Preserve the caller's historical scheme/host and unhashed slug so existing
    Data rows and their graph ownership survive the cache hardening.
    """
    legacy_url = redact_repo_spec(code_repo_clone_url(url, normalize_transport=False) or url)
    return default_clones_dir() / _clone_slug(legacy_url)


def clone_dir(url: str, branch: str | None = None, clones_dir: Path | None = None) -> Path:
    """Where :func:`resolve_repo_source` clones the credential-free ``url`` on ``branch``
    (None selects the remote's default branch).

    The parent hashes the exact URL to separate colliding readable slugs. Keep
    the basename unchanged: enola and the graph mapper use it for node identity.
    """
    base = Path(clones_dir) if clones_dir else default_clones_dir()
    return base / hashlib.sha256(url.encode()).hexdigest()[:16] / _clone_slug(url, branch)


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
# A transfer that stalls is stopped by git itself: below 1 KB/s for 60 s, git gives
# up and cleans up after itself, like any failed clone or fetch. A large repository
# that keeps arriving is never cut off, however long it takes. (HTTP(S) remotes,
# the forge URLs; an ssh remote follows the server's own ssh settings.)
_STALL_LIMIT_BYTES_PER_SECOND = 1000
_STALL_SECONDS = 60
# git transfers have no total time limit (above), but the address lookup that
# precedes an HTTP(S) clone is not a transfer: bound it so a hung resolver
# cannot hold the caller indefinitely.
_ADDRESS_LOOKUP_TIMEOUT_SECONDS = 600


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


async def _execute_git(args, cwd: Path | None = None, env: dict | None = None) -> tuple:
    git_binary = shutil.which("git")
    if git_binary is None:
        raise CodeRepositoryError(
            message="git is required to clone remote repositories but was not found on PATH."
        )
    process_env = {**os.environ, **_LFS_OFF_ENV, **_NO_PROMPT_ENV, **(env or {})}
    # Git treats even the string "false" as a request to skip TLS verification.
    # Remove it after inheritance, not just from the per-command overrides.
    process_env.pop("GIT_SSL_NO_VERIFY", None)
    process = await asyncio.create_subprocess_exec(
        git_binary,
        *_LFS_OFF_ARGS,
        *_stall_args(),
        *args,
        cwd=str(cwd) if cwd else None,
        env=process_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await process.communicate()
    except asyncio.CancelledError:
        # The caller went away (a cancelled request). git has to have stopped before
        # the clone's lock passes to the next caller, who would otherwise meet its lock
        # files. Terminated, not killed, so that git removes those files itself.
        if process.returncode is None:
            process.terminate()
        await process.wait()
        raise
    return process.returncode, stdout.decode(errors="replace"), stderr.decode(errors="replace")


async def _run_git(args, cwd: Path | None = None, env: dict | None = None) -> tuple:
    returncode, _stdout, stderr = await _execute_git(args, cwd, env)
    return returncode, stderr


_pin_capable_git = set()


async def _require_pinning_git():
    binary = shutil.which("git")
    if binary in _pin_capable_git:
        return
    code, output, _ = await _execute_git(["--version"])
    version = re.search(r"git version (\d+)\.(\d+)", output)
    if code or not version or tuple(map(int, version.groups())) < (2, 37):
        raise CodeRepositoryError(message="HTTP(S) repositories require Git 2.37+ for DNS pinning.")
    _pin_capable_git.add(binary)


async def _http_user_config():
    """Preserve credentials and CA trust without importing network URL rewrites.

    Global/system config is disabled in the pinned process. Copy only settings
    that cannot redirect it to an unvalidated endpoint. Values stay in memory.
    """
    code, output, _ = await _execute_git(["config", "--null", "--list", "--show-scope"])
    if code:
        raise CodeRepositoryError(message="Could not read Git credential/CA configuration.")
    result = {}
    count = 0
    entries = iter(output.split("\0"))
    for scope in entries:
        entry = next(entries, "")
        # A checkout's local credentials belong to that repository, not every
        # URL subsequently cloned by a process started inside the checkout.
        if scope not in {"system", "global"}:
            continue
        key, _, value = entry.partition("\n")
        if (
            key == "safe.directory"
            or key.startswith("credential.")
            or re.fullmatch(
                r"http(?:\..+)?\.(sslcainfo|sslcapath|extraheader|sslcert|sslkey|"
                r"sslcertpasswordprotected|sslcerttype|sslkeytype)",
                key,
            )
        ):
            result[f"GIT_CONFIG_KEY_{count}"] = key
            result[f"GIT_CONFIG_VALUE_{count}"] = value
            count += 1
    result["GIT_CONFIG_COUNT"] = str(count)
    return result


def _append_git_config(base, extra):
    count = int(base.get("GIT_CONFIG_COUNT", "0"))
    for index in range(int(extra.get("GIT_CONFIG_COUNT", "0"))):
        base[f"GIT_CONFIG_KEY_{count}"] = extra[f"GIT_CONFIG_KEY_{index}"]
        base[f"GIT_CONFIG_VALUE_{count}"] = extra[f"GIT_CONFIG_VALUE_{index}"]
        count += 1
    base["GIT_CONFIG_COUNT"] = str(count)
    return base


async def _check_clone_origin(target, clean_url, env):
    code, origin, _ = await _execute_git(
        ["config", "--file", str(target / ".git" / "config"), "--get", "remote.origin.url"], env=env
    )
    if code or redact_repo_spec(origin.strip()) != clean_url:
        raise CodeRepositoryError(
            message=f"Cached repository at {target} has a different origin; refusing to refresh it."
        )


async def _adopt_legacy_clone(base: Path, target: Path, clean_url: str, env) -> None:
    """Move a clone made before the URL-hash cache parent into ``target``.

    Older releases cloned into ``base/<basename of target>``. Such a clone of the
    same URL is moved, not cloned again and left on disk. It must be a real
    directory directly inside ``base`` with its origin set to ``clean_url``; the
    refresh that follows fetches from the validated URL and resets it, like any
    cached clone. Anything else at that path is left alone.
    """
    legacy = base / target.name
    if legacy.is_symlink() or (legacy / ".git").is_symlink() or not (legacy / ".git").is_dir():
        return
    if os.path.dirname(os.path.realpath(legacy)) != os.path.realpath(base):
        return
    try:
        await _check_clone_origin(legacy, clean_url, env)
    except CodeRepositoryError:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(legacy, target)
    except OSError:
        return  # Moved by a concurrent caller; clone instead.
    logger.info("Moved a clone from %s to %s", legacy, target)


def _raise_on_redirect(stderr):
    if re.search(r"(?:error:|code:)\s*30[12378]\b", stderr, re.IGNORECASE):
        raise CodeRepositoryError(message="The repository redirects; pass its canonical URL.")


async def _remote_ref_missing(remote: str, branch: str, env: dict | None) -> bool:
    """Whether the remote answers and has no branch called ``branch``.

    ``ls-remote --exit-code`` ends with status 2 exactly when it reached the remote
    and nothing matched, which git's error text, by locale and version, cannot tell.
    """
    returncode, _stderr = await _run_git(
        ["ls-remote", "--exit-code", remote, f"refs/heads/{branch}"], env=env
    )
    _raise_on_redirect(_stderr)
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

    Hosted callers accepting untrusted specs must allowlist HTTPS repositories
    before calling this function. SSH/git@ and local paths remain trusted-SDK
    features and are not protected by the HTTP destination policy.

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

    url = code_repo_clone_url(str(spec)) or str(spec)

    # SSRF: the URL is caller-supplied and git runs server-side, so an http(s)
    # remote must clear the same outbound check add()'s http items already clear --
    # resolve the host and refuse internal/reserved addresses. Without it,
    # repositories=['http://169.254.169.254/...'] issues the request from inside the
    # VPC and git's stderr (returned to the caller below) distinguishes open ports,
    # live hosts and auth failures: an authenticated internal port scanner.
    #
    # ssh:// and git@host: are deliberately not routed through it: that helper only
    # understands http/https, and internal git servers over SSH are a legitimate and
    # common setup. Non-http, non-ssh transports (file://, ext::, which git would
    # execute) never reach here -- they do not match _REMOTE_PREFIXES and are handled
    # as local paths above.
    resolved_addresses = None
    if url.lower().startswith(("http://", "https://")):
        from cognee.tasks.web_scraper.ssrf_protection import validate_outbound_url

        if not (urlsplit(url).hostname or "").isascii():
            raise CodeRepositoryError(
                message="HTTP(S) repository hosts must be ASCII; use the IDNA/punycode hostname.",
                status_code=status.HTTP_400_BAD_REQUEST,
            )
        try:
            resolved_addresses = await asyncio.wait_for(
                validate_outbound_url(url), _ADDRESS_LOOKUP_TIMEOUT_SECONDS
            )
        except SSRFProtectionError as error:
            raise CodeRepositoryError(
                message=f"Refusing to clone '{redact_repo_spec(url)}': {error.message}",
                status_code=error.status_code,
            ) from error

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
    if resolved_addresses is not None:
        await _require_pinning_git()
        config_env = await _http_user_config()
        auth_env = _pinned_http_env(
            clean_url, resolved_addresses, _append_git_config(config_env, auth_env or {})
        )

    base = Path(clones_dir) if clones_dir else default_clones_dir()
    # Transport canonicalization must not rename an already-indexed repository
    # (e.g. www.github.com -> github.com). Preserve its historical basename.
    identity_url = redact_repo_spec(
        code_repo_clone_url(str(spec), normalize_transport=False) or spec
    )
    target = clone_dir(identity_url, branch, base)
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
        if not target.exists():
            await _adopt_legacy_clone(base, target, clean_url, auth_env)
        if (target / ".git").is_dir():
            await _check_clone_origin(target, clean_url, auth_env)
            # An existing clone is used only once this call has fetched the
            # repository with its own credentials: the clone may have been made with
            # someone else's. So a failed fetch raises; it never falls back to the
            # clone on disk.
            #
            # Fetch and reset, not pull: a rebased or force-pushed branch is not a
            # fast-forward, and a shallow clone that cannot fast-forward would
            # otherwise never refresh again. The fetch names the validated URL, never
            # the stored remote, so the pinned address applies to it; the stored
            # remote is deliberately credential-free and out-of-band credentials ride
            # the environment. A branch is spelled out as a ref because git resolves a
            # bare name itself (a tag before a branch, '+x' as a force refspec); no
            # branch follows the remote's default.
            remote = url
            ref = f"refs/heads/{branch}" if branch is not None else "HEAD"
            returncode, stderr = await _run_git(
                ["fetch", "--depth", "1", remote, ref], cwd=target, env=auth_env
            )
            if returncode != 0:
                _raise_on_redirect(stderr)
                if branch is not None and await _remote_ref_missing(url, branch, auth_env):
                    raise _branch_not_found()
                raise CodeRepositoryError(
                    message=f"Could not fetch '{clean_url}' to refresh its clone: "
                    f"{_scrub(stderr[-1000:])}"
                )
            returncode, stderr = await _run_git(
                ["reset", "--hard", "FETCH_HEAD"], cwd=target, env=auth_env
            )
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
            _raise_on_redirect(stderr)
            raise CodeRepositoryError(
                message=f"Failed to clone '{clean_url}': {_scrub(stderr[-1000:])}"
            )
        if has_credentials:
            await _run_git(["remote", "set-url", "origin", clean_url], cwd=target, env=auth_env)
        return target
