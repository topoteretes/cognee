"""SearchType.CODE's ``locate`` checks stamps as the pinned enola binary does.

A small repository is indexed, every symbol is stamped, the tree is edited (a
body, a signature, a move, a copy made twice, a deletion, overloads rewritten)
and indexed again. ``enola locate --facts <snapshot> --stamps`` answers from the
second snapshot alone; the CODE operation, reading the graph mapped from that
snapshot, must give each stamp the same status, change, symbol and candidates.
"""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from cognee.modules.retrieval.code_retriever import (
    CodeRetriever,
    invalidate_code_graph_snapshot_cache,
)
from cognee.tasks.code_graph.enola import (
    EnolaNotInstalledError,
    find_enola_binary,
    parse_enola_snapshot,
    run_enola_command,
    run_enola_generate,
)
from cognee.tasks.code_graph.extract_code_graph import map_facts_to_data_points


def _enola_available() -> bool:
    try:
        find_enola_binary()
        return True
    except EnolaNotInstalledError:
        return False


pytestmark = [
    pytest.mark.skipif(not _enola_available(), reason="enola binary is not installed"),
    pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed"),
]

FILES = {
    "pkg/a/util.py": (
        'def helper(x):\n    """Help a."""\n    return x + 1\n\n\n'
        "def moving(y):\n    return y * 2\n\n\n"
        "class Thing:\n    def run(self):\n        return helper(1)\n"
    ),
    "pkg/b/util.py": (
        "def helper(x, y):\n    return x - y\n\n\ndef caller():\n    return helper(1, 2)\n"
    ),
    "pkg/a/main.go": (
        "package a\n\ntype T struct{}\n\n"
        "func (t T) Do(x int) int {\n\treturn x + 1\n}\n\n"
        "func Free(x int) int {\n\treturn T{}.Do(x)\n}\n"
    ),
    "pkg/a/over.ts": "export function over(a: any): any {\n  return a;\n}\n",
    "pkg/a/other.ts": "export function over(a: number): number {\n  return a + 1;\n}\n",
    "src/Over.java": (
        "package src;\n\npublic class Over {\n"
        "    public int add(int a) {\n        return a + 1;\n    }\n\n"
        "    public int add(int a, int b) {\n        return a + b;\n    }\n}\n"
    ),
    "src/acc.ts": (
        "export class Box {\n  private v = 0;\n"
        "  get value(): number {\n    return this.v;\n  }\n"
        "  set value(n: number) {\n    this.v = n;\n  }\n}\n"
    ),
}

EDITS = {
    # helper: body rewritten. moving and Thing.run: untouched.
    "pkg/a/util.py": FILES["pkg/a/util.py"].replace("return x + 1", "return x + 100"),
    # helper: signature changed. caller: deleted.
    "pkg/b/util.py": "def helper(x, y, z=0):\n    return x - y\n",
    # T.Do moved to do.go; Free copied into two packages and removed here.
    "pkg/a/main.go": "package a\n\ntype T struct{}\n",
    "pkg/a/do.go": "package a\n\nfunc (t T) Do(x int) int {\n\treturn x + 1\n}\n",
    "pkg/c/free.go": "package c\n\nfunc Free(x int) int {\n\treturn T{}.Do(x)\n}\n",
    "pkg/d/free.go": "package d\n\nfunc Free(x int) int {\n\treturn T{}.Do(x)\n}\n",
    # over.ts deleted: its same-named twin in other.ts is all that is left.
    "pkg/a/over.ts": None,
    # The second overload's body rewritten; the first one's left alone.
    "src/Over.java": FILES["src/Over.java"].replace("return a + b;", "return a + b + 0;"),
    # The setter deleted: the getter is alone under the id they shared.
    "src/acc.ts": (
        "export class Box {\n  private v = 0;\n  get value(): number {\n    return this.v;\n  }\n}\n"
    ),
}

STAMP_FIELDS = ("body_hash", "inner_hash", "decl_hash", "symbol_kind")


def _write(repo: Path, files: dict) -> None:
    for relative, text in files.items():
        path = repo / relative
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _stamps(facts: list[dict]) -> list[dict]:
    """Each symbol's full stamp, and the thinner ones enola also accepts."""
    stamps = []
    for fact in facts:
        if fact["kind"] != "symbol" or not fact.get("line"):
            continue
        props = fact["props"]
        full = {
            "id": fact["id"],
            "name": fact["name"],
            "repo": fact["repo"],
            **{key: props[key] for key in STAMP_FIELDS if props.get(key)},
        }
        stamps.append(full)
        stamps.append({key: full[key] for key in ("id", "name", "repo")})
        stamps.append({key: value for key, value in full.items() if key != "inner_hash"})
        stamps.append({key: value for key, value in full.items() if key not in ("name", "repo")})
    # The operation drops a stamp given twice; a symbol without an inner_hash gives one.
    return list({json.dumps(stamp, sort_keys=True): stamp for stamp in stamps}.values())


def _summary(check: dict) -> dict:
    """What a stamp check says, without the fields only one side reports."""

    def place(symbol):
        return (symbol["id"], symbol["file"], symbol["line"], symbol.get("body_hash"))

    return {
        "status": check["status"],
        "change": check.get("change"),
        "symbol": place(check["symbol"]) if "symbol" in check else None,
        "candidates": sorted(place(one) for one in check.get("candidates", ())),
    }


async def _code_locate(facts: list[dict], stamps: list[dict]) -> list[dict]:
    nodes = [
        (str(point.id), point.model_dump(mode="json", exclude={"part_of"}))
        for point in map_facts_to_data_points(facts)
    ]
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, []))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        result = await CodeRetriever(
            config={"operation": "locate", "symbols": stamps}
        ).get_retrieved_objects("")
    invalidate_code_graph_snapshot_cache(all_entries=True)
    return result["stamps"]


@pytest.mark.asyncio
async def test_code_locate_answers_stamps_as_enola_does_from_a_stored_snapshot(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("ENOLA_PATH", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo, FILES)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run([*git, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)

    before, _receipt = parse_enola_snapshot(await run_enola_generate(repo))
    stamps = _stamps(before)
    _write(repo, EDITS)
    snapshot_dir = await run_enola_generate(repo)
    after, _receipt = parse_enola_snapshot(snapshot_dir)

    stamps_file = tmp_path / "stamps.jsonl"
    stamps_file.write_text("".join(json.dumps(stamp) + "\n" for stamp in stamps))
    answer = await run_enola_command(
        ["locate", "-json", f"-facts={snapshot_dir}", f"-stamps={stamps_file}"],
        repo,
        120.0,
        "the stamp parity repository",
    )
    expected = json.loads(answer.stdout)["stamps"]

    actual = await _code_locate(after, stamps)

    assert [check["stamp"] for check in actual] == [check["stamp"] for check in expected]
    assert [_summary(check) for check in actual] == [_summary(check) for check in expected]
    # The fixture reaches every status and both kinds of rewrite.
    assert {check["status"] for check in expected} == {
        "current",
        "rewritten",
        "present",
        "moved",
        "gone",
        "ambiguous",
    }
    assert {check.get("change") for check in expected} == {None, "signature", "body"}
