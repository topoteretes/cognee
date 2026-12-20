"""An agent's check scripts in an indexed repository, against the real enola binary.

The Cognee plugin's check and review subagents write throwaway scripts under
``.cognee/adhoc/`` of the user's git checkout. The scripts import the
repository's modules, so enola would read them as code that uses those modules.
The plugin keeps them out of the code graph with a ``.gitignore`` holding ``*``
inside the folder: since 0.5.8 enola leaves out the untracked files that a
``.gitignore`` of a git checkout names (``docs/memory-internals.md``, Code
Files, "Check scripts"). Cognee writes no ignore entry for the folder.

The tests write that ``.gitignore`` as the plugin does and hold both paths that
read a checkout: the one-off ingestion and the ``enola serve`` process. They
also hold what enola does without the file, and that an ``ignore:`` list in
enola's config adds to its built-in list. The tests are skipped when the binary
or git is not installed.
"""

import importlib
import json
import shutil
import subprocess

import pytest
import pytest_asyncio

from cognee.base_config import get_base_config
from cognee.tasks.code_graph import enola_serve
from cognee.tasks.code_graph.enola import (
    EnolaNotInstalledError,
    find_enola_binary,
    parse_enola_snapshot,
    run_enola_generate,
)
from cognee.tasks.code_graph.extract_code_graph import map_facts_to_data_points

storage_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")

CHECK_SCRIPTS_FOLDER = ".cognee/adhoc/"
CHECK_SCRIPT = CHECK_SCRIPTS_FOLDER + "check_x.py"
MODULE = "app/billing.py"
VENV_FILE = ".venv/lib/python3.12/site-packages/dep/__init__.py"
TEST_FILE = "tests/test_billing.py"


def _is_enola_installed() -> bool:
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


pytestmark = [
    pytest.mark.skipif(not _is_enola_installed(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]


@pytest_asyncio.fixture
async def repo(monkeypatch, tmp_path):
    """A git checkout with a module, a test, a virtualenv and a check script.

    The folder of the check script is in ``.git/info/exclude``, which enola does
    not read, and has no ``.gitignore`` yet (``_write_plugin_gitignore``).
    """
    monkeypatch.setattr(get_base_config(), "system_root_directory", str(tmp_path / "system"))
    # enola takes the home folder from HOME, and on Windows from USERPROFILE.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", True)

    # enola_serve stores a checkout under its real path, and tmp_path can lie behind a symlink.
    path = tmp_path.resolve() / "repo"
    files = {
        "app/__init__.py": "",
        MODULE: "def compute_total(items):\n    return sum(items)\n",
        "app/main.py": (
            "from app.billing import compute_total\n\n\n"
            "def main():\n    print(compute_total([1, 2]))\n"
        ),
        TEST_FILE: (
            "from app.billing import compute_total\n\n\n"
            "def test_total():\n    assert compute_total([1]) == 1\n"
        ),
        VENV_FILE: "def dep_function():\n    return 1\n",
        CHECK_SCRIPT: (
            "from app.billing import compute_total\n\n\n"
            "def check_total():\n    assert compute_total([1, 2]) == 3\n"
        ),
    }
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    with open(path / ".git" / "info" / "exclude", "a") as exclude_file:
        exclude_file.write(CHECK_SCRIPTS_FOLDER + "\n")

    yield path
    await enola_serve.stop()


async def _generate(repo) -> tuple[set[str], set[str], set[str]]:
    """Run the one-off ingestion's enola pass. Return the files that the facts, the
    graph nodes and the snapshot's file hashes name."""
    snapshot_dir = await run_enola_generate(repo)
    facts, _receipt = parse_enola_snapshot(snapshot_dir)
    fact_files = {fact["file"] for fact in facts if isinstance(fact.get("file"), str)}
    nodes = map_facts_to_data_points(facts, repo_path=repo)
    node_files = {node.file_path for node in nodes if getattr(node, "file_path", None)}
    meta = json.loads((snapshot_dir / "snapshot.meta.json").read_text())
    return fact_files, node_files, {entry["path"] for entry in meta["file_hashes"]}


def _write_plugin_gitignore(repo) -> None:
    """Keep the folder's files out of git and of enola, as the plugin does."""
    (repo / CHECK_SCRIPTS_FOLDER / ".gitignore").write_text("*\n")


def _find_check_script_files(files: set[str]) -> set[str]:
    return {file for file in files if file.startswith(CHECK_SCRIPTS_FOLDER)}


@pytest.mark.asyncio
async def test_ingestion_leaves_a_check_script_out_of_the_code_graph(repo):
    _write_plugin_gitignore(repo)

    fact_files, node_files, hashed_files = await _generate(repo)

    assert MODULE in fact_files and MODULE in node_files and MODULE in hashed_files
    assert VENV_FILE not in fact_files | node_files | hashed_files
    assert TEST_FILE not in hashed_files
    assert _find_check_script_files(fact_files | node_files | hashed_files) == set()


@pytest.mark.asyncio
async def test_serve_leaves_a_check_script_out_of_its_index_and_its_answers(repo):
    _write_plugin_gitignore(repo)

    answer = await enola_serve.call_tool(str(repo), "impact_analysis", {"target": "compute_total"})
    hashes = enola_serve.index_state(str(repo), [MODULE, VENV_FILE, TEST_FILE, CHECK_SCRIPT])[
        "hashes"
    ]

    assert answer["is_error"] is False
    assert "app/main.main" in answer["text"]
    assert hashes[MODULE] is not None
    assert hashes[VENV_FILE] is None and hashes[TEST_FILE] is None
    assert hashes[CHECK_SCRIPT] is None
    assert CHECK_SCRIPTS_FOLDER not in answer["text"]


@pytest.mark.asyncio
async def test_serve_leaves_out_a_check_script_written_after_its_first_index(repo):
    """A session's order: the index is built, then a subagent writes its script."""
    shutil.rmtree(repo / CHECK_SCRIPTS_FOLDER)
    await enola_serve.call_tool(str(repo), "impact_analysis", {"target": "compute_total"})
    first_index = enola_serve.index_state(str(repo), [])["indexed_at"]

    (repo / CHECK_SCRIPTS_FOLDER).mkdir(parents=True)
    _write_plugin_gitignore(repo)
    (repo / CHECK_SCRIPT).write_text(
        "from app.billing import compute_total\n\n\n"
        "def check_total():\n    assert compute_total([1, 2]) == 3\n"
    )
    enola_serve.request_refresh(str(repo))
    await enola_serve._checkouts[repo].refresh_task

    answer = await enola_serve.call_tool(str(repo), "impact_analysis", {"target": "compute_total"})
    state = enola_serve.index_state(str(repo), [MODULE, CHECK_SCRIPT])
    assert state["indexed_at"] > first_index and state["last_error"] is None
    assert state["hashes"][MODULE] is not None
    assert state["hashes"][CHECK_SCRIPT] is None
    assert answer["is_error"] is False
    assert CHECK_SCRIPTS_FOLDER not in answer["text"]


@pytest.mark.asyncio
async def test_a_check_script_is_indexed_without_the_plugins_gitignore(repo):
    """``.git/info/exclude`` alone does not keep the folder out: the ``.gitignore`` does.

    This is why a plugin that does not write the file still gets its check
    scripts in the answers. If enola starts to read ``.git/info/exclude``, this
    test fails and the doc entry needs the new fact.
    """
    fact_files, _node_files, hashed_files = await _generate(repo)

    assert CHECK_SCRIPT in fact_files and CHECK_SCRIPT in hashed_files


@pytest.mark.asyncio
async def test_an_ignore_entry_adds_to_what_enola_leaves_out_by_default(repo):
    # `enola --generate` reads the config from its working directory, the repository.
    (repo / "mcp-arch.yaml").write_text(f'ignore:\n  - "{CHECK_SCRIPTS_FOLDER}**"\n')

    fact_files, node_files, hashed_files = await _generate(repo)

    assert MODULE in fact_files and MODULE in node_files and MODULE in hashed_files
    assert _find_check_script_files(fact_files | node_files | hashed_files) == set()
    assert {VENV_FILE, TEST_FILE} & hashed_files == set()
