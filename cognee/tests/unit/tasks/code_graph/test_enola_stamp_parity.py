"""SearchType.CODE's ``locate`` returns enola's own answer for each stamp.

A small repository is indexed, every symbol is stamped, the tree is edited (a
body, a signature, a move, a copy made twice, a deletion, overloads rewritten)
and indexed again. cognee keeps the second snapshot's facts as a load does;
the repository's ``.enola`` is then rewritten by one more enola run. The CODE
operation must return, for every stamp, what ``enola locate -facts <second
snapshot> -stamps`` answers: cognee decides no status itself, and it reads the
snapshot it kept, not the one in the repository. When the kept facts are
missing or another snapshot's, it fails with ``snapshot_unavailable``.

``ENOLA_PARITY_BINARY`` names the enola binary to hold this against (default:
the one the environment pins); CI also runs it with the newest release.
"""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.retrieval.code_retriever import (
    CodeGraphUnavailableError,
    CodeRetriever,
    invalidate_code_graph_snapshot_cache,
)
from cognee.tasks.code_graph import analysis
from cognee.tasks.code_graph.cluster import resolve_member_labels
from cognee.tasks.code_graph.enola import (
    enola_version,
    parse_enola_snapshot,
    run_enola_cluster,
    run_enola_command,
    run_enola_generate,
    snapshot_identity,
)
from cognee.tasks.code_graph.extract_code_graph import fact_node_id, map_facts_to_data_points
from cognee.tasks.code_graph.kept_snapshot import (
    keep_snapshot_facts,
    kept_snapshot_location,
    remove_kept_snapshots,
)
from cognee.tests.utils.enola_parity import enola_available, use_parity_enola

pytestmark = [
    pytest.mark.skipif(not enola_available(), reason="enola binary is not installed"),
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
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]


def _write(repo: Path, files: dict) -> None:
    for relative, text in files.items():
        path = repo / relative
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _commit(repo: Path) -> None:
    subprocess.run([*GIT, "init", "-q", "-b", "main"], cwd=repo, check=True)
    subprocess.run([*GIT, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*GIT, "commit", "-q", "-m", "init"], cwd=repo, check=True)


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


def _place(symbol: dict) -> tuple:
    """A symbol of either answer, by the fields both carry."""
    return (
        symbol["id"],
        symbol["repo"],
        symbol["file"],
        symbol["name"],
        symbol.get("symbol_kind"),
        symbol["line"],
        symbol.get("end_line"),
        symbol.get("body_hash"),
        symbol.get("inner_hash"),
        symbol.get("decl_hash"),
    )


def _summary(check: dict) -> dict:
    """Everything a stamp check says, the symbols by their fields."""
    return {
        "status": check["status"],
        "change": check.get("change"),
        "cited": check.get("cited"),
        "symbol": _place(check["symbol"]) if "symbol" in check else None,
        "candidates": [_place(one) for one in check.get("candidates", ())],
    }


def _graph_nodes(facts: list[dict], repositories: dict[str, dict]) -> list[tuple]:
    """The nodes a load of ``facts`` stores, the repository nodes stamped as given."""
    nodes = []
    for point in map_facts_to_data_points(facts):
        properties = point.model_dump(mode="json", exclude={"part_of"})
        if properties.get("type") == "CodeRepository":
            properties.update(repositories.get(properties["name"], {}))
        nodes.append((str(point.id), properties))
    return nodes


async def _code_locate(nodes: list[tuple], **arguments) -> dict:
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, []))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    try:
        with patch(
            "cognee.modules.retrieval.code_retriever.get_graph_engine",
            AsyncMock(return_value=engine),
        ):
            return await CodeRetriever(
                config={"operation": "locate", **arguments}
            ).get_retrieved_objects("")
    finally:
        invalidate_code_graph_snapshot_cache(all_entries=True)


async def _enola_locate(snapshot_dir: Path, stamps: list[dict], tmp_path: Path) -> list[dict]:
    stamps_file = tmp_path / f"stamps-{uuid4().hex}.jsonl"
    stamps_file.write_text("".join(json.dumps(stamp) + "\n" for stamp in stamps))
    answer = await run_enola_command(
        ["locate", "-json", f"-facts={snapshot_dir}", f"-stamps={stamps_file}"],
        tmp_path,
        120.0,
        "the stamp parity repository",
    )
    return json.loads(answer.stdout)["stamps"]


@pytest.fixture
def kept_root(monkeypatch, tmp_path):
    """The directory cognee keeps snapshot facts in, for this test alone."""
    root = tmp_path / "kept"
    monkeypatch.setattr("cognee.tasks.code_graph.kept_snapshot.kept_snapshots_root", lambda: root)
    return root


@pytest.mark.asyncio
async def test_code_locate_returns_enolas_answer_for_every_stamp_from_the_kept_snapshot(
    monkeypatch, tmp_path, kept_root
):
    use_parity_enola(monkeypatch, tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    _write(repo, FILES)
    _commit(repo)

    before, _receipt = parse_enola_snapshot(await run_enola_generate(repo))
    stamps = _stamps(before)
    _write(repo, EDITS)
    snapshot_dir = await run_enola_generate(repo)
    after, receipt = parse_enola_snapshot(snapshot_dir)
    snapshot_id = snapshot_identity(snapshot_dir, receipt)

    expected = await _enola_locate(snapshot_dir, stamps, tmp_path)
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

    # What a load does when it completes: keep the facts it read, name them on the node.
    dataset_id = uuid4()
    location = kept_snapshot_location(dataset_id, fact_node_id("repo", "repository", "repo"))
    assert keep_snapshot_facts(location, snapshot_dir, snapshot_id, receipt)
    nodes = _graph_nodes(
        after, {"repo": {"last_snapshot_id": snapshot_id, "snapshot_facts": location}}
    )

    # The user runs enola in the repository again: .enola is another snapshot's now.
    _write(repo, {"pkg/a/util.py": "def unrelated():\n    return 0\n"})
    await run_enola_generate(repo)
    assert snapshot_identity(snapshot_dir, parse_enola_snapshot(snapshot_dir)[1]) != snapshot_id

    runs = []
    check_stamps = analysis.check_stamps

    async def counted(facts_path, asked, *args, **kwargs):
        runs.append((facts_path, len(asked)))
        return await check_stamps(facts_path, asked, *args, **kwargs)

    monkeypatch.setattr(analysis, "check_stamps", counted)
    result = await _code_locate(nodes, symbols=stamps)

    # One enola run for all the stamps, on the kept file.
    assert runs == [(kept_root / location / "facts.jsonl", len(stamps))]
    assert [check["stamp"] for check in result["stamps"]] == stamps
    assert [_summary(check) for check in result["stamps"]] == [
        _summary(check) for check in expected
    ]
    assert result["missing"] == [
        check["stamp"]
        for check in result["stamps"]
        if check["status"] in ("moved", "gone", "ambiguous")
    ]
    assert result["source"] == {
        "locations": "cognee_graph",
        "stamps": "enola",
        "enola_version": await enola_version(),
        "snapshot_ids": {"repo": snapshot_id},
    }
    # A returned symbol is a stamp in cognee's shape, and checks as current when sent back.
    current = next(check for check in result["stamps"] if check["status"] == "current")
    assert list(current["symbol"]) == [
        "id",
        "repo",
        "file",
        "name",
        "kind",
        "symbol_kind",
        "line",
        "end_line",
        "body_hash",
        "inner_hash",
        "decl_hash",
    ]
    assert current["symbol"] in result["symbols"]
    again = await _code_locate(nodes, symbols=[current["symbol"]])
    assert [(check["status"], check["symbol"]) for check in again["stamps"]] == [
        ("current", current["symbol"])
    ]

    # A stamp of an earlier cognee has no id: the graph gives the symbol's, enola checks it.
    old_shape = {key: current["symbol"][key] for key in ("repo", "file", "name", "kind")}
    unknown = {**old_shape, "name": "pkg/a/util.never_there"}
    by_names = await _code_locate(nodes, symbols=[old_shape, unknown])
    assert [(check["stamp"], check["status"]) for check in by_names["stamps"]] == [
        (old_shape, "present"),
        (unknown, "gone"),
    ]
    assert by_names["stamps"][0]["symbol"] == current["symbol"]

    # The kept facts are another snapshot's, or gone: no answer by other rules.
    reloaded = _graph_nodes(
        after, {"repo": {"last_snapshot_id": "sha256:another", "snapshot_facts": location}}
    )
    never_kept = _graph_nodes(after, {"repo": {"last_snapshot_id": snapshot_id}})
    for unavailable in (reloaded, never_kept):
        with pytest.raises(CodeGraphUnavailableError) as raised:
            await _code_locate(unavailable, symbols=stamps[:1])
        assert raised.value.error_code == "snapshot_unavailable"
        assert "Index the repository again" in str(raised.value.message)
    remove_kept_snapshots(dataset_id, {location.split("/")[1]})
    assert not (kept_root / location).exists()
    with pytest.raises(CodeGraphUnavailableError) as raised:
        await _code_locate(nodes, symbols=stamps[:1])
    assert raised.value.error_code == "snapshot_unavailable"
    # Locations need no snapshot: they are read off the graph.
    located = await _code_locate(nodes, locations=[{"file": "pkg/b/util.py", "start": 2}])
    assert [symbol["name"] for symbol in located["symbols"]] == ["pkg/b/util.helper"]
    assert located["source"] == {
        "locations": "cognee_graph",
        "snapshot_ids": {"repo": snapshot_id},
    }


@pytest.mark.asyncio
async def test_code_locate_checks_the_stamps_of_a_cluster_against_its_one_snapshot(
    monkeypatch, tmp_path, kept_root
):
    """A dataset's repositories share one snapshot: one enola run answers for all of
    them, a stamp's ``repo`` keeps a same-named symbol of the other repository apart,
    and a returned symbol is the stamp a location gives for it."""
    use_parity_enola(monkeypatch, tmp_path)
    source = "def helper(x):\n    return x + 1\n"
    repos = []
    for name in ("alpha", "beta"):
        repo = tmp_path / name
        _write(repo, {"pkg/util.py": source})
        _commit(repo)
        repos.append(repo)
    snapshot_dir = await run_enola_cluster(repos, ".enola-parity", tmp_path / "cluster")
    facts, receipt = parse_enola_snapshot(snapshot_dir)
    assert resolve_member_labels(repos, receipt) == ["alpha", "beta"]
    snapshot_id = snapshot_identity(snapshot_dir, receipt)

    dataset_id = uuid4()
    stamped = {}
    for name in ("alpha", "beta"):
        location = kept_snapshot_location(dataset_id, fact_node_id(name, "repository", name))
        assert keep_snapshot_facts(location, snapshot_dir, snapshot_id, receipt)
        stamped[name] = {"last_snapshot_id": snapshot_id, "snapshot_facts": location}
    nodes = _graph_nodes(facts, stamped)

    helpers = {
        fact["repo"]: fact
        for fact in facts
        if fact["kind"] == "symbol" and fact["name"] == "pkg/util.helper"
    }
    stamps = [
        {
            "id": helpers[name]["id"],
            "name": "pkg/util.helper",
            "repo": name,
            "body_hash": helpers[name]["props"]["body_hash"],
        }
        for name in ("alpha", "beta")
    ]
    # Under an id no fact has: enola finds it by name and body, in the stamp's repository.
    elsewhere = {**stamps[0], "id": "0" * 32}
    anywhere = {key: value for key, value in elsewhere.items() if key != "repo"}
    stamps += [elsewhere, anywhere]

    runs = []
    check_stamps = analysis.check_stamps

    async def counted(facts_path, asked, *args, **kwargs):
        runs.append(len(asked))
        return await check_stamps(facts_path, asked, *args, **kwargs)

    monkeypatch.setattr(analysis, "check_stamps", counted)
    result = await _code_locate(nodes, symbols=stamps)

    assert runs == [4]
    expected = await _enola_locate(snapshot_dir, stamps, tmp_path)
    assert [_summary(check) for check in result["stamps"]] == [
        _summary(check) for check in expected
    ]
    assert [check["status"] for check in result["stamps"]] == [
        "current",
        "current",
        "moved",
        "ambiguous",
    ]
    assert [(symbol["repo"], symbol["file"]) for symbol in result["symbols"]] == [
        ("alpha", "alpha/pkg/util.py"),
        ("beta", "beta/pkg/util.py"),
    ]
    assert result["source"]["snapshot_ids"] == {"alpha": snapshot_id, "beta": snapshot_id}
    # The symbol a location gives is the one enola returns for its stamp.
    located = await _code_locate(
        nodes, repo="beta", locations=[{"file": "beta/pkg/util.py", "start": 1}]
    )
    assert located["symbols"] == [result["stamps"][1]["symbol"]]
