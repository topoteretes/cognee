"""``codegraph_config={"treat_as_repository": True}`` clones what detection won't claim.

``add()``'s own repository detection is deliberately narrow: ``code_repo_clone_url``
claims GitHub/GitLab roots and ``.git`` URLs, and ``detect_code_project`` claims
directories with a build manifest or ``.git``. It has to be, because most http(s)
URLs really are web pages — a wider guess would scrape a repository or, worse,
clone a web page.

``treat_as_repository`` is the explicit declaration that makes the guessing
unnecessary: it takes every item as a repository spec and hands it to
``resolve_repo_source``, which clones any git remote.

Regression guard: without it, ``add("https://bitbucket.org/o/r")`` fetches and
stores the project's web page instead of building its code graph.
"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee.modules.ingestion.exceptions import IngestionError
from cognee.tasks.code_graph.resolve_repo import CodeRepositoryError
from cognee.tasks.ingestion.data_item import DataItem
from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

code_repo = importlib.import_module("cognee.tasks.code_graph.code_repo")

# Real repository URLs that add()'s detection does not claim: cloning them is
# only correct because the caller said they are repositories.
UNDETECTED_REMOTES = [
    "https://bitbucket.org/acme/api",
    "https://gitlab.acme.com/team/api",
    "https://git.acme.io/team/api",
    "git@github.com:acme/api.git",
    "ssh://git@git.acme.com/team/api",
]


class _ClonerCalls(list):
    """(spec, credentials) per clone, plus the branch each was asked for."""

    def __init__(self):
        super().__init__()
        self.branches = []


@pytest.fixture
def cloned(monkeypatch, tmp_path):
    """Record what resolve_repo_source is asked for; hand back a fake clone."""
    seen = _ClonerCalls()

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        seen.append((str(spec), credentials))
        seen.branches.append(branch)
        clone = tmp_path / "clone"
        clone.mkdir(exist_ok=True)
        (clone / ".cogneeignore").write_text("")  # FR-0033 gate (fake clone is a local target)
        return clone

    async def fake_resolve_code_repository(directory, **kwargs):
        item = SimpleNamespace(
            data=f"manifest:{directory}",
            system_metadata={
                "source": "code_repo",
                **({"repo_url": kwargs["source_url"]} if kwargs.get("source_url") else {}),
            },
            kwargs=kwargs,
        )
        documents = (
            [] if kwargs.get("include_documents") is False else [Path(directory) / "README.md"]
        )
        return item, documents, 0

    monkeypatch.setattr(code_repo, "resolve_repo_source", fake_resolve_repo_source)
    monkeypatch.setattr(code_repo, "resolve_code_repository", fake_resolve_code_repository)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", UNDETECTED_REMOTES)
async def test_a_declared_remote_is_cloned_not_sniffed(cloned, spec):
    resolved = await resolve_data_directories([spec], treat_as_repository=True)

    assert cloned == [(spec, None)], "the spec never reached the cloner"
    assert len(resolved) == 2
    assert resolved[0].system_metadata["source"] == "code_repo"
    # The repository's documents ride along as cognee's own paths, like a detected
    # repository's.
    assert isinstance(resolved[1], DataItem) and resolved[1].cognee_path
    assert Path(resolved[1].data).name == "README.md"


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [s for s in UNDETECTED_REMOTES if s.startswith("https://")])
async def test_without_the_declaration_the_same_spec_is_left_alone(cloned, spec):
    # The contrast that makes the option necessary: an undeclared http(s) URL
    # falls through to the web-page path, which is right for a URL nobody declared.
    assert await resolve_data_directories([spec]) == [spec]
    assert cloned == []


@pytest.mark.asyncio
async def test_credentials_and_include_documents_reach_every_declared_spec(cloned):
    resolved = await resolve_data_directories(
        ["https://bitbucket.org/acme/api", "git@github.com:acme/web.git"],
        treat_as_repository=True,
        credentials="tok123",
        include_documents=False,
    )

    assert cloned == [
        ("https://bitbucket.org/acme/api", "tok123"),
        ("git@github.com:acme/web.git", "tok123"),
    ]
    # Code graphs only: no document paths, one manifest per spec, in input order.
    assert [item.system_metadata["repo_url"] for item in resolved] == [
        "https://bitbucket.org/acme/api",
        "git@github.com:acme/web.git",
    ]
    assert all(item.kwargs["include_documents"] is False for item in resolved)
    # The token reaches git and nothing else.
    assert "tok123" not in str([item.system_metadata for item in resolved])


@pytest.mark.asyncio
async def test_a_declared_directory_needs_no_project_marker(cloned, tmp_path):
    # detect_code_project() would reject this tree (no .git, no build manifest).
    plain = tmp_path / "sources"
    (plain / "pkg").mkdir(parents=True)
    (plain / "pkg" / "a.py").write_text("def a():\n    return 1\n")

    resolved = await resolve_data_directories([str(plain)], treat_as_repository=True)

    assert cloned == [(str(plain), None)]
    assert resolved[0].system_metadata["source"] == "code_repo"
    assert "repo_url" not in resolved[0].system_metadata
    assert all(isinstance(item, DataItem) and item.cognee_path for item in resolved[1:])


@pytest.mark.asyncio
async def test_a_non_spec_item_raises_instead_of_being_stored_as_text(cloned):
    # The declaration says every item is a repository; an upload among them is
    # a mistake, and storing it silently is what the declaration rules out.
    with pytest.raises(ValueError, match="treat_as_repository expects repository paths"):
        await resolve_data_directories(
            [SimpleNamespace(file=b"", filename="notes.txt")], treat_as_repository=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("item", ["just some text, not a repo", "/nonexistent/dir/xyz"])
async def test_a_string_that_is_no_repository_is_a_value_error(cloned, item):
    # Neither a git remote nor a directory: a caller mistake, not a clone that
    # failed, so it is refused before anything is cloned.
    with pytest.raises(ValueError, match="is not a repository path or git URL"):
        await resolve_data_directories([item], treat_as_repository=True)

    assert cloned == []


@pytest.mark.asyncio
async def test_local_specs_are_still_gated_by_accept_local_file_path(cloned, monkeypatch, tmp_path):
    # Declaring something a repository is not a licence to read a closed gate's
    # paths, and the refusal comes before the disk is asked whether one exists.
    from cognee.tasks.ingestion.save_data_item_to_storage import settings as save_data_settings

    monkeypatch.setattr(save_data_settings, "accept_local_file_path", False)

    for spec in (str(tmp_path), "/nonexistent/dir/xyz"):
        with pytest.raises(IngestionError, match="ACCEPT_LOCAL_FILE_PATH=false"):
            await resolve_data_directories([spec], treat_as_repository=True)
    assert cloned == []

    # A remote spec is unaffected: nothing is read from this machine.
    assert await resolve_data_directories(
        ["https://bitbucket.org/acme/api"], treat_as_repository=True
    )


@pytest.mark.asyncio
async def test_a_declared_remote_keeps_one_row_whatever_branch_is_cloned(cloned):
    # Same rule as the detected URL path: the row is keyed on the default branch's
    # clone, so another branch replaces that row's graph instead of adding a row.
    # The key is credential-free, so a rotating token does not mint a new row either.
    from cognee.tasks.code_graph.resolve_repo import clone_dir

    spec = "https://x-access-token:secret@bitbucket.org/acme/api"
    on_default = await resolve_data_directories([spec], treat_as_repository=True)
    on_dev = await resolve_data_directories([spec], branch="dev", treat_as_repository=True)

    # The requested branch reaches the cloner.
    assert cloned.branches == [None, "dev"]
    expected = clone_dir("https://bitbucket.org/acme/api")
    assert on_default[0].kwargs["identity"] == expected
    assert on_dev[0].kwargs["identity"] == expected
    # The URL credential is redacted before the repository URL is stored.
    for resolved in (on_default, on_dev):
        assert resolved[0].system_metadata["repo_url"] == "https://bitbucket.org/acme/api"


@pytest.mark.asyncio
async def test_a_branch_with_a_local_spec_raises_before_anything_is_cloned(cloned, tmp_path):
    # Checked up front: otherwise the remote ahead of it would be cloned first.
    with pytest.raises(
        CodeRepositoryError, match="branch is only supported for remote repositories"
    ):
        await resolve_data_directories(
            ["https://bitbucket.org/acme/api", str(tmp_path)],
            branch="dev",
            treat_as_repository=True,
        )

    assert cloned == []


@pytest.mark.asyncio
async def test_declared_local_specs_honour_the_allowed_local_roots(monkeypatch, tmp_path):
    # A declaration is not a licence to read outside COGNEE_ALLOWED_LOCAL_FILE_ROOTS:
    # SDK callers reach this path with arbitrary paths.
    # Resolved paths: the containment check compares realpaths, and a runner's
    # temp directory may be a symlink (macOS /var -> /private/var).
    allowed = (tmp_path / "allowed").resolve()
    outside = (tmp_path / "outside").resolve()
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv("COGNEE_ALLOWED_LOCAL_FILE_ROOTS", str(allowed))

    with pytest.raises(CodeRepositoryError, match="outside the allowed local roots"):
        await code_repo.resolve_declared_repositories(str(outside))


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "detected"])
async def test_tenants_naming_one_url_clone_into_separate_directories(
    monkeypatch, tmp_path, declared
):
    """Each tenant (or a user outside any tenant) clones into its own directory; the
    row's identity stays the URL's, so existing rows keep their ids."""
    import uuid

    from cognee.tasks.code_graph import resolve_repo

    monkeypatch.setattr(resolve_repo, "default_clones_dir", lambda: tmp_path)
    clones_dirs = []

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        clones_dirs.append(clones_dir)
        clone = tmp_path / "clone"
        clone.mkdir(exist_ok=True)
        (clone / ".cogneeignore").write_text("")  # FR-0033 gate (fake clone is a local target)
        return clone

    async def fake_resolve_code_repository(directory, **kwargs):
        return SimpleNamespace(system_metadata={}, kwargs=kwargs), [], 0

    monkeypatch.setattr(code_repo, "resolve_repo_source", fake_resolve_repo_source)
    monkeypatch.setattr(code_repo, "resolve_code_repository", fake_resolve_code_repository)

    url = "https://github.com/acme/private"
    tenant_a, tenant_b, loner = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    users = [
        SimpleNamespace(id=uuid.uuid4(), tenant_id=tenant_a),
        SimpleNamespace(id=uuid.uuid4(), tenant_id=tenant_b),
        SimpleNamespace(id=loner, tenant_id=None),
    ]
    identities = []
    for user in users:
        if declared:
            (item,) = await code_repo.resolve_declared_repositories(url, user=user)
        else:
            item, _documents, _skipped = await code_repo.resolve_code_repository_url(url, user=user)
        identities.append(item.kwargs["identity"])

    assert clones_dirs == [
        tmp_path / str(tenant_a),
        tmp_path / str(tenant_b),
        tmp_path / str(loner),
    ]
    assert identities == [resolve_repo.clone_dir(url)] * 3
