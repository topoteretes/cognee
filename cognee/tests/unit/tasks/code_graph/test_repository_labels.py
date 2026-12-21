"""A label, external_metadata and node_set given for a repository reach every record it produces.

A repository spec (a path or URL) can be wrapped in a DataItem, which is also what the
HTTP routes do when they pair labels and external_metadata with raw_data entries. The
wrapper must not hide the repository: a wrapped GitHub URL is still cloned rather than
fetched as a web page, and a wrapped code project is still one repository. Its
attributes go on the manifest and on each of the repository's document records.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cognee.tasks.ingestion.data_item import DataItem

ATTRIBUTES = {"label": "payments", "external_metadata": {"owner": "team-a"}, "node_set": ["core"]}


def _make_project(root: Path) -> Path:
    project = root / "shop"
    (project / "shop").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "shop"\nversion = "0.1"\n')
    (project / "shop" / "__init__.py").write_text("")
    (project / "shop" / "prices.py").write_text("def price(q):\n    return q * 3\n")
    (project / "README.md").write_text("# Shop\n\nPrices orders.\n")
    (project / ".cogneeignore").write_text("")  # FR-0033 gate
    return project


@pytest.fixture
def llm_key(monkeypatch):
    """Documents are kept only with an LLM key: their pipelines need one."""
    import cognee.infrastructure.llm.config as llm_config_module

    monkeypatch.setattr(
        llm_config_module, "get_llm_config", lambda: SimpleNamespace(llm_api_key="sk-set")
    )


def _attributes_of(item: DataItem) -> dict:
    return {
        "label": item.label,
        "external_metadata": item.external_metadata,
        "node_set": item.node_set,
    }


def _assert_every_record_carries_them(items: list) -> None:
    manifest, *documents = items
    assert manifest.system_metadata["source"] == "code_repo"
    assert _attributes_of(manifest) == ATTRIBUTES
    assert [Path(document.data).name for document in documents] == ["README.md"]
    for document in documents:
        assert document.cognee_path
        assert _attributes_of(document) == ATTRIBUTES


def test_a_wrapped_spec_is_split_and_any_other_item_is_left_alone():
    from cognee.tasks.code_graph.code_repo import split_repository_spec

    url = "https://github.com/org/repo"
    assert split_repository_spec(DataItem(data=url, **ATTRIBUTES)) == (url, ATTRIBUTES)
    assert split_repository_spec(url) == (url, {})
    literal = DataItem(data=url, label="note", literal_text=True)
    assert split_repository_spec(literal) == (literal, {})


@pytest.mark.asyncio
async def test_a_declared_repository_gives_its_attributes_to_every_record(tmp_path, llm_key):
    from cognee.tasks.code_graph.code_repo import resolve_declared_repositories

    project = _make_project(tmp_path)

    items = await resolve_declared_repositories([DataItem(data=str(project), **ATTRIBUTES)])

    _assert_every_record_carries_them(items)


@pytest.mark.asyncio
async def test_a_wrapped_code_project_is_still_detected_as_one_repository(tmp_path, llm_key):
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    project = _make_project(tmp_path)

    items = await resolve_data_directories([DataItem(data=str(project), **ATTRIBUTES)])

    _assert_every_record_carries_them(items)


@pytest.mark.asyncio
async def test_a_wrapped_repository_url_is_cloned_not_fetched_as_a_web_page(
    tmp_path, llm_key, monkeypatch
):
    """The HTTP routes wrap a raw_data entry that has a label: detection must look
    inside, or a labelled GitHub URL is stored as GitHub's HTML page."""
    from cognee.tasks.code_graph import code_repo
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    project = _make_project(tmp_path)
    cloned = []

    async def fake_resolve_repo_source(spec, clones_dir=None, credentials=None, branch=None):
        cloned.append(spec)
        return project

    monkeypatch.setattr(code_repo, "resolve_repo_source", fake_resolve_repo_source)

    items = await resolve_data_directories(
        [DataItem(data="https://github.com/org/shop", **ATTRIBUTES)]
    )

    assert cloned == ["https://github.com/org/shop"]
    _assert_every_record_carries_them(items)
    assert items[0].system_metadata["repo_url"] == "https://github.com/org/shop"


@pytest.mark.asyncio
async def test_without_attributes_the_manifest_keeps_its_own_label(tmp_path, llm_key):
    from cognee.tasks.code_graph.code_repo import resolve_declared_repositories

    project = _make_project(tmp_path)

    manifest, document = await resolve_declared_repositories([str(project)])

    assert manifest.label == "code_repo:shop"
    assert (manifest.external_metadata, manifest.node_set) == (None, None)
    assert (document.label, document.external_metadata) == (None, None)


@pytest.mark.asyncio
async def test_a_repositorys_own_document_passes_a_second_resolve_with_local_paths_refused(
    tmp_path, monkeypatch
):
    """Ingestion resolves a repository's items twice. Its documents (cognee_path) are
    files cognee produced, never caller specs, so the server-path gate must not see
    them: an HTTP add of a repository with documents failed on that."""
    import importlib

    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    gate = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")
    monkeypatch.setattr(gate.settings, "accept_local_file_path", False)
    readme = tmp_path / "README.md"
    readme.write_text("# Shop\n")
    document = DataItem(data=str(readme), cognee_path=True, **ATTRIBUTES)

    assert await resolve_data_directories([document]) == [document]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "identity", [{"data_id": __import__("uuid").uuid4()}, {"system_metadata": {"source": "x"}}]
)
async def test_a_wrapped_repository_may_not_set_its_rows_identity(tmp_path, llm_key, identity):
    """Both would be dropped: the row takes its id and code_repo stamp from the repository."""
    from cognee.tasks.code_graph.code_repo import resolve_declared_repositories
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    wrapped = DataItem(data=str(_make_project(tmp_path)), **identity)
    with pytest.raises(ValueError, match="not data_id or system_metadata"):
        await resolve_data_directories([wrapped])
    with pytest.raises(ValueError, match="not data_id or system_metadata"):
        await resolve_declared_repositories([wrapped])


@pytest.mark.asyncio
async def test_a_repositorys_items_resolve_again_unchanged(tmp_path, llm_key):
    """Ingestion resolves a repository's items a second time: its manifest (with data_id
    and system_metadata set) and its documents must pass through as they are."""
    from cognee.tasks.ingestion.resolve_data_directories import resolve_data_directories

    items = await resolve_data_directories(
        [DataItem(data=str(_make_project(tmp_path)), **ATTRIBUTES)]
    )

    assert await resolve_data_directories(items) == items
