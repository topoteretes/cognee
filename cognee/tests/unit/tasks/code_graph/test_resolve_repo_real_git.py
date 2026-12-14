"""resolve_repo_source against real git and a local origin.

A bare branch name is resolved by git itself (a tag before a branch, ``+x`` as a force
refspec, ``tag`` as a keyword), so a refresh that fetched it unqualified moved the clone
to another commit than ``clone --branch`` had picked. The repository URL is mapped to a
bare repository on disk, so nothing here touches the network.
"""

import asyncio
import importlib
import ipaddress
import os
import shutil
import subprocess
from unittest.mock import AsyncMock

import pytest

resolve_module = importlib.import_module("cognee.tasks.code_graph.resolve_repo")
ssrf_module = importlib.import_module("cognee.tasks.web_scraper.ssrf_protection")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")

_URL = "https://github.com/org/repo"
_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(cwd, *args):
    subprocess.run(
        ["git", *args], cwd=cwd, env={**os.environ, **_IDENTITY}, check=True, capture_output=True
    )


class Origin:
    """A bare repository with a work tree to push from; every commit sets BRANCH.txt."""

    def __init__(self, root):
        root.mkdir(parents=True)
        self.bare = root / "origin.git"
        self.work = root / "work"
        _git(root, "init", "-q", "--bare", "-b", "main", str(self.bare))
        _git(root, "init", "-q", "-b", "main", str(self.work))
        _git(self.work, "remote", "add", "origin", str(self.bare))
        self._commit("main-1")
        _git(self.work, "push", "-q", "origin", "main")

    def _commit(self, text):
        (self.work / "BRANCH.txt").write_text(text)
        _git(self.work, "add", "-A")
        _git(self.work, "commit", "-q", "-m", text)

    def commit(self, branch, text):
        """Commit on ``branch`` (created from main when new) and force-push it."""
        known = subprocess.run(
            ["git", "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
            cwd=self.work,
            capture_output=True,
            check=False,
        )
        if known.returncode == 0:
            _git(self.work, "switch", "-q", branch)
        else:
            _git(self.work, "switch", "-q", "-c", branch, "main")
        self._commit(text)
        # Spelled out: a bare 'rel', 'tag' or '+dev' is exactly what git misreads.
        _git(self.work, "push", "-q", "-f", "origin", f"refs/heads/{branch}:refs/heads/{branch}")

    def rewrite(self, branch, text):
        """Replace the tip of ``branch`` with another commit and force-push it."""
        _git(self.work, "switch", "-q", branch)
        _git(self.work, "reset", "-q", "--hard", "HEAD~1")
        self.commit(branch, text)

    def tag(self, name, text, move=False):
        """Push a tag on a commit that no branch holds; ``move`` re-points an existing tag."""
        flags = ["-f"] if move else []
        _git(self.work, "switch", "-q", "-c", "scratch", "main")
        self._commit(text)
        _git(self.work, "tag", *flags, name)
        _git(self.work, "push", "-q", *flags, "origin", f"refs/tags/{name}:refs/tags/{name}")
        _git(self.work, "switch", "-q", "main")
        _git(self.work, "branch", "-q", "-D", "scratch")

    def delete(self, branch):
        _git(self.work, "push", "-q", "origin", f":refs/heads/{branch}")


@pytest.fixture(autouse=True)
def _hermetic_git(tmp_path, monkeypatch):
    """Run every git command, the test's and resolve_repo's, on a bare configuration.

    The developer's global config (``commit.gpgsign`` with a signer that is not running,
    ``core.hooksPath``, ``init.templateDir``) would fail the commits made here, and a test
    run from a git hook would act on that hook's repository through GIT_DIR.
    """
    empty_config = tmp_path / "gitconfig"  # stands in for /dev/null, absent on Windows
    empty_config.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("GIT_TEMPLATE_DIR", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def origin(tmp_path, monkeypatch):
    origin = Origin(tmp_path / "remote")
    real_run_git = resolve_module._run_git

    async def run_git(args, cwd=None, env=None):
        # A file:// URL, not a path: only then is the clone shallow, like a real remote.
        remote = origin.bare.resolve().as_uri()
        result = await real_run_git([remote if arg == _URL else arg for arg in args], cwd, env)
        if args[0] == "clone" and result[0] == 0:
            _git(args[-1], "remote", "set-url", "origin", _URL)
        return result

    monkeypatch.setattr(resolve_module, "_run_git", run_git)
    monkeypatch.setattr(ssrf_module, "validate_outbound_url", AsyncMock())
    return origin


@pytest.fixture
def clones(tmp_path):
    return tmp_path / "clones"


async def _resolve(clones, branch=None):
    return await resolve_module.resolve_repo_source(_URL, clones_dir=clones, branch=branch)


def _content(path):
    return (path / "BRANCH.txt").read_text().strip()


@pytest.mark.asyncio
@pytest.mark.parametrize("branch,suffix", [(None, ""), ("dev", "@dev-ef260e9a")])
@pytest.mark.parametrize(
    "spec,legacy_name",
    [
        (_URL, "github.com-org-repo"),
        ("http://www.github.com/org/repo?tab=readme", "www.github.com-org-repo"),
    ],
)
async def test_new_cache_preserves_existing_code_graph_ids(
    origin, clones, branch, suffix, spec, legacy_name
):
    from cognee.tasks.code_graph.extract_code_graph import map_facts_to_data_points

    if branch:
        origin.commit(branch, "dev-1")
    legacy = clones / (legacy_name + suffix)
    legacy.mkdir(parents=True)
    (legacy / "existing-cache").write_text("keep")

    resolved = await resolve_module.resolve_repo_source(spec, clones_dir=clones, branch=branch)

    assert resolved != legacy  # A directory that is not a clone of the URL is left alone.
    assert _content(resolved) == ("dev-1" if branch else "main-1")
    assert (legacy / "existing-cache").read_text() == "keep"
    facts = [{"kind": "symbol", "name": "main", "file": "main.py"}]
    before = map_facts_to_data_points(facts, repo_path=legacy)
    after = map_facts_to_data_points(facts, repo_path=resolved)
    assert [(point.name, point.id) for point in after] == [
        (point.name, point.id) for point in before
    ]
    assert resolved.name == legacy.name


def _legacy_clone(origin, clones, name, origin_url=_URL):
    """A clone where releases before the URL-hash cache parent put it."""
    legacy = clones / name
    legacy.parent.mkdir(parents=True, exist_ok=True)
    _git(clones, "clone", "-q", origin.bare.resolve().as_uri(), str(legacy))
    _git(legacy, "remote", "set-url", "origin", origin_url)
    (legacy / ".git" / "made-before-the-move").write_text("")
    return legacy


@pytest.mark.asyncio
@pytest.mark.parametrize("branch,suffix", [(None, ""), ("dev", "@dev-ef260e9a")])
async def test_a_clone_from_before_the_cache_move_is_moved_and_refreshed(
    origin, clones, branch, suffix
):
    origin.commit(branch or "main", "old")
    legacy = _legacy_clone(origin, clones, "github.com-org-repo" + suffix)
    if branch:
        _git(legacy, "switch", "-q", branch)
    origin.commit(branch or "main", "new")

    resolved = await _resolve(clones, branch)

    assert resolved == resolve_module.clone_dir(_URL, branch, clones)
    assert (resolved / ".git" / "made-before-the-move").exists()  # moved, not re-cloned
    assert not legacy.exists()
    assert _content(resolved) == "new"  # refreshed from the remote


@pytest.mark.asyncio
async def test_a_clone_of_another_origin_at_the_old_path_is_left_alone(origin, clones):
    legacy = _legacy_clone(
        origin, clones, "github.com-org-repo", origin_url="https://github.com/other/repo"
    )

    resolved = await _resolve(clones)

    assert resolved == resolve_module.clone_dir(_URL, clones_dir=clones)
    assert not (resolved / ".git" / "made-before-the-move").exists()
    assert (legacy / ".git" / "made-before-the-move").exists()
    assert _content(resolved) == "main-1"


# Each name is one git misreads when fetched bare.
_NAMESAKES = {
    "rel": lambda origin: origin.tag("rel", "rel-tag"),  # a tag is read before the branch
    "+dev": lambda origin: origin.commit("dev", "dev-1"),  # a force refspec for 'dev'
    "tag": lambda origin: None,  # a keyword that wants a tag name
}


@pytest.mark.asyncio
@pytest.mark.parametrize("branch", _NAMESAKES)
async def test_a_refresh_follows_the_branch_and_not_a_namesake(origin, clones, branch):
    _NAMESAKES[branch](origin)
    origin.commit(branch, f"{branch}-1")
    assert _content(await _resolve(clones, branch)) == f"{branch}-1"

    origin.commit(branch, f"{branch}-2")

    assert _content(await _resolve(clones, branch)) == f"{branch}-2"


@pytest.mark.asyncio
async def test_a_tag_is_not_taken_for_a_branch(origin, clones):
    origin.tag("v1", "v1-a")  # 'clone --branch v1' would take it and leave HEAD detached

    with pytest.raises(resolve_module.CodeRepositoryError, match="Branch 'v1' was not found"):
        await _resolve(clones, "v1")

    assert not resolve_module.clone_dir(_URL, "v1", clones).exists()


@pytest.mark.asyncio
async def test_each_branch_is_a_clone_of_its_own_that_follows_force_pushes(origin, clones):
    origin.commit("dev", "dev-1")
    origin.commit("feature/ü", "ü-1")

    dev = await _resolve(clones, "dev")
    feature = await _resolve(clones, "feature/ü")
    default = await _resolve(clones)

    assert [_content(path) for path in (dev, feature, default)] == ["dev-1", "ü-1", "main-1"]
    assert default == resolve_module.clone_dir(_URL, clones_dir=clones)
    assert sorted(path.name for path in default.parent.iterdir()) == sorted(
        path.name for path in (dev, feature, default)
    )

    origin.commit("feature/ü", "ü-2")
    assert _content(await _resolve(clones, "feature/ü")) == "ü-2"
    origin.rewrite("feature/ü", "ü-3")  # a force push is not a fast-forward
    assert _content(await _resolve(clones, "feature/ü")) == "ü-3"
    assert _content(dev) == "dev-1"  # the other branches' clones are never touched
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=feature,
        capture_output=True,
        text=True,
        check=True,
    )
    assert shallow.stdout.strip() == "true"


@pytest.mark.asyncio
async def test_a_missing_branch_is_reported_and_never_replaces_a_clone(origin, clones):
    with pytest.raises(resolve_module.CodeRepositoryError, match="Branch 'nope' was not found"):
        await _resolve(clones, "nope")
    assert not resolve_module.clone_dir(_URL, "nope", clones).exists()

    origin.commit("dev", "dev-1")
    dev = await _resolve(clones, "dev")
    origin.delete("dev")
    origin.tag("dev", "dev-tag")  # a bare 'dev' would still match, and hide the deletion

    with pytest.raises(resolve_module.CodeRepositoryError, match="Branch 'dev' was not found"):
        await _resolve(clones, "dev")
    assert _content(dev) == "dev-1"


@pytest.mark.asyncio
async def test_callers_refreshing_one_clone_at_once_all_get_the_new_commit(origin, clones):
    """git fails a fetch that meets another's lock files in the same clone, so the
    callers of one clone take turns (``repo_clone_lock``)."""
    await _resolve(clones)
    origin.commit("main", "main-2")

    paths = await asyncio.gather(*(_resolve(clones) for _ in range(6)))

    expected = resolve_module.clone_dir(_URL, clones_dir=clones)
    assert {path for path in paths} == {expected}
    assert _content(expected) == "main-2"


@pytest.mark.asyncio
async def test_callers_cloning_one_repository_at_once_share_one_clone(origin, clones):
    paths = await asyncio.gather(*(_resolve(clones) for _ in range(4)))

    expected = resolve_module.clone_dir(_URL, clones_dir=clones)
    assert {path for path in paths} == {expected}
    assert _content(expected) == "main-1"


@pytest.mark.asyncio
async def test_a_clone_being_refreshed_does_not_hold_up_another_clone(
    origin, clones, tmp_path, monkeypatch
):
    """The lock is per clone directory: another tenant's clone of the same repository
    is resolved while this one is held in the middle of its fetch."""
    held = await _resolve(clones)
    run_git = resolve_module._run_git
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_fetch(args, cwd=None, env=None):
        if cwd == held and args[0] == "fetch":
            entered.set()
            await release.wait()
        return await run_git(args, cwd, env)

    monkeypatch.setattr(resolve_module, "_run_git", held_fetch)
    holder = asyncio.create_task(_resolve(clones))
    await entered.wait()

    other = await asyncio.wait_for(_resolve(tmp_path / "other-tenant"), timeout=30)

    assert _content(other) == "main-1"
    assert not holder.done()
    release.set()
    assert await holder == held


@pytest.mark.asyncio
async def test_a_stalled_clone_is_stopped_by_git_and_leaves_nothing_behind(clones, monkeypatch):
    """A server that stops sending is caught by git's own stall check, not by a total
    time limit: git fails the clone and removes it, so the next call starts clean
    instead of meeting a half-made clone's lock files."""
    connections = []

    async def silent(reader, writer):
        connections.append(writer)  # accept the request, then never answer it

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    real_run_git = resolve_module._run_git

    async def run_git(args, cwd=None, env=None):
        remote = f"http://127.0.0.1:{port}/org/repo.git"
        return await real_run_git([remote if arg == _URL else arg for arg in args], cwd, env)

    monkeypatch.setattr(resolve_module, "_run_git", run_git)
    monkeypatch.setattr(resolve_module, "_STALL_SECONDS", 2)
    # The validated addresses git is pinned to; the remote itself is a literal.
    monkeypatch.setattr(
        ssrf_module,
        "validate_outbound_url",
        AsyncMock(return_value=[ipaddress.ip_address("127.0.0.1")]),
    )

    try:
        with pytest.raises(resolve_module.CodeRepositoryError, match="Failed to clone"):
            await asyncio.wait_for(_resolve(clones), timeout=60)
    finally:
        for writer in connections:
            writer.close()
        server.close()
        await server.wait_closed()

    assert not resolve_module.clone_dir(_URL, clones_dir=clones).exists()
