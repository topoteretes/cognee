"""An agent's check scripts in an indexed repository, against the real enola binary.

The Cognee plugin's check and review subagents write throwaway scripts under
``.cognee/adhoc/`` of the user's checkout and keep them out of git through
``.git/info/exclude``. The scripts import the repository's modules, so enola
reads them as code that uses those modules. They should not be in the code
graph, and with the pinned enola cognee cannot keep them out
(``docs/memory-internals.md``, Code Files, "Check scripts").

Each test states what should hold and is a strict xfail that accepts only the
known failure: any other error fails the test, and a pin that fixes the
behaviour makes the test pass, which fails the run and flags the xfail for
removal. enola 0.5.8 makes ``ignore:`` additive and reads ``.gitignore`` (not
``.git/info/exclude``), so a pin bump turns the third test green and leaves the
first two to whichever of the two fixes the doc names. The tests are skipped
when the binary or git is not installed.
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


class CheckScriptIndexed(Exception):
    """enola read a file under ``.cognee/adhoc/`` as code of the repository."""


class DefaultIgnoresReplaced(Exception):
    """An ``ignore:`` entry made enola read a file that it leaves out by default."""


@pytest_asyncio.fixture
async def repo(monkeypatch, tmp_path):
    """A checkout with a module, a test, a virtualenv and a check script that git excludes."""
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


@pytest.mark.xfail(
    strict=True,
    raises=CheckScriptIndexed,
    reason="enola 0.5.4 reads neither .gitignore nor .git/info/exclude, and cognee has "
    "no way to add one entry to its built-in ignore list",
)
@pytest.mark.asyncio
async def test_ingestion_leaves_a_check_script_out_of_the_code_graph(repo):
    fact_files, node_files, hashed_files = await _generate(repo)

    assert MODULE in fact_files and MODULE in node_files and MODULE in hashed_files
    assert VENV_FILE not in fact_files | node_files | hashed_files
    assert TEST_FILE not in hashed_files
    indexed = {
        file
        for file in fact_files | node_files | hashed_files
        if file.startswith(CHECK_SCRIPTS_FOLDER)
    }
    if indexed:
        raise CheckScriptIndexed(sorted(indexed))


@pytest.mark.xfail(
    strict=True,
    raises=CheckScriptIndexed,
    reason="enola 0.5.4 reads neither .gitignore nor .git/info/exclude, and cognee has "
    "no way to add one entry to its built-in ignore list",
)
@pytest.mark.asyncio
async def test_serve_leaves_a_check_script_out_of_its_index_and_its_answers(repo):
    answer = await enola_serve.call_tool(str(repo), "impact_analysis", {"target": "compute_total"})
    hashes = enola_serve.index_state(str(repo), [MODULE, VENV_FILE, TEST_FILE, CHECK_SCRIPT])[
        "hashes"
    ]

    assert answer["is_error"] is False
    assert "app/main.main" in answer["text"]
    assert hashes[MODULE] is not None
    assert hashes[VENV_FILE] is None and hashes[TEST_FILE] is None
    if hashes[CHECK_SCRIPT] is not None or CHECK_SCRIPTS_FOLDER in answer["text"]:
        raise CheckScriptIndexed(answer["text"])


@pytest.mark.xfail(
    strict=True,
    raises=DefaultIgnoresReplaced,
    reason="an `ignore:` list in enola 0.5.4's config replaces the built-in list, so the "
    "one entry that leaves the check scripts out brings .venv, .git and the tests in",
)
@pytest.mark.asyncio
async def test_an_ignore_entry_adds_to_what_enola_leaves_out_by_default(repo):
    # `enola --generate` reads the config from its working directory, the repository.
    (repo / "mcp-arch.yaml").write_text(f'ignore:\n  - "{CHECK_SCRIPTS_FOLDER}**"\n')

    fact_files, node_files, hashed_files = await _generate(repo)

    assert MODULE in fact_files and MODULE in node_files and MODULE in hashed_files
    assert not any(
        file.startswith(CHECK_SCRIPTS_FOLDER) for file in fact_files | node_files | hashed_files
    )
    brought_in = {VENV_FILE, TEST_FILE} & hashed_files
    if brought_in:
        raise DefaultIgnoresReplaced(sorted(brought_in))
