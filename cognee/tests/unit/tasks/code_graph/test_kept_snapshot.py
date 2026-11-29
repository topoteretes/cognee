"""The copy of a snapshot's facts cognee keeps for stamp checks, and the enola run on it."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest

from cognee.tasks.code_graph import analysis
from cognee.tasks.code_graph.analysis import LocateStamp, check_stamps
from cognee.tasks.code_graph.enola import EnolaCommandError, EnolaCommandResult
from cognee.tasks.code_graph.kept_snapshot import (
    keep_snapshot_facts,
    kept_snapshot_facts,
    kept_snapshot_location,
    kept_snapshots_root,
    remove_kept_snapshots,
)

FACTS = b'{"kind":"symbol","name":"a.f","id":"' + b"a" * 32 + b'"}\n'


@pytest.fixture
def kept_root(monkeypatch, tmp_path):
    root = tmp_path / "kept"
    monkeypatch.setattr("cognee.tasks.code_graph.kept_snapshot.kept_snapshots_root", lambda: root)
    return root


def _snapshot(directory: Path, content: bytes = FACTS) -> tuple[Path, dict]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "facts.jsonl").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    return directory, {
        "snapshot_id": "sha256:one",
        "output_hashes": {"facts.jsonl": f"sha256:{digest}"},
    }


def test_the_kept_copies_live_beside_the_clones(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "cognee.tasks.code_graph.resolve_repo.default_clones_dir", lambda: tmp_path / "repos"
    )
    assert kept_snapshots_root() == tmp_path / "repos" / ".enola-snapshots"


def test_a_kept_copy_is_the_facts_byte_for_byte_stamped_with_its_snapshot(kept_root, tmp_path):
    snapshot_dir, receipt = _snapshot(tmp_path / "repo" / ".enola")
    dataset_id, repository_id = uuid4(), uuid4()
    location = kept_snapshot_location(dataset_id, repository_id)
    assert location == f"{dataset_id}/{repository_id}"

    assert keep_snapshot_facts(location, snapshot_dir, "sha256:one", receipt) is True

    directory = kept_root / str(dataset_id) / str(repository_id)
    assert sorted(path.name for path in directory.iterdir()) == ["facts.jsonl", "snapshot.json"]
    assert (directory / "facts.jsonl").read_bytes() == FACTS
    assert json.loads((directory / "snapshot.json").read_text()) == {
        "snapshot_id": "sha256:one",
        "facts_sha256": hashlib.sha256(FACTS).hexdigest(),
        "facts_bytes": len(FACTS),
    }
    assert kept_snapshot_facts(location, "sha256:one") == directory / "facts.jsonl"

    # Another enola run rewrites the repository's snapshot: the kept one is untouched.
    (snapshot_dir / "facts.jsonl").write_bytes(b"{}\n")
    assert (directory / "facts.jsonl").read_bytes() == FACTS


def test_a_kept_copy_answers_only_for_the_snapshot_it_is_stamped_with(kept_root, tmp_path):
    snapshot_dir, receipt = _snapshot(tmp_path / "snapshot")
    location = kept_snapshot_location(uuid4(), uuid4())
    keep_snapshot_facts(location, snapshot_dir, "sha256:one", receipt)
    directory = kept_root / location

    assert kept_snapshot_facts(location, "sha256:two") is None
    assert kept_snapshot_facts(location, None) is None
    # Not a place this module wrote: nothing is read outside the kept root.
    for foreign in (None, "", "../../etc", f"{uuid4()}", f"{uuid4()}/../{uuid4()}", "a/b"):
        assert kept_snapshot_facts(foreign, "sha256:one") is None
    # A facts file that is not the size it was stamped with.
    (directory / "facts.jsonl").write_bytes(FACTS[:10])
    assert kept_snapshot_facts(location, "sha256:one") is None
    (directory / "facts.jsonl").unlink()
    assert kept_snapshot_facts(location, "sha256:one") is None


def test_facts_rewritten_since_the_load_read_them_are_not_kept(kept_root, tmp_path):
    """The receipt the load read names the facts it read; a file that hashes
    differently is a later run's, and the copy kept before is no longer the graph's."""
    snapshot_dir, receipt = _snapshot(tmp_path / "snapshot")
    location = kept_snapshot_location(uuid4(), uuid4())
    assert keep_snapshot_facts(location, snapshot_dir, "sha256:one", receipt)

    (snapshot_dir / "facts.jsonl").write_bytes(b'{"kind":"symbol","name":"b.g"}\n')

    assert keep_snapshot_facts(location, snapshot_dir, "sha256:two", receipt) is False
    assert not (kept_root / location).exists()
    assert kept_snapshot_facts(location, "sha256:one") is None
    assert kept_snapshot_facts(location, "sha256:two") is None


def test_a_reload_replaces_the_kept_copy(kept_root, tmp_path):
    location = kept_snapshot_location(uuid4(), uuid4())
    first_dir, first_receipt = _snapshot(tmp_path / "first")
    keep_snapshot_facts(location, first_dir, "sha256:one", first_receipt)
    second_dir, second_receipt = _snapshot(tmp_path / "second", FACTS * 2)

    assert keep_snapshot_facts(location, second_dir, "sha256:two", second_receipt)

    assert kept_snapshot_facts(location, "sha256:one") is None
    assert kept_snapshot_facts(location, "sha256:two").read_bytes() == FACTS * 2
    assert sorted(path.name for path in (kept_root / location).iterdir()) == [
        "facts.jsonl",
        "snapshot.json",
    ]


def test_kept_copies_go_with_their_repository_nodes_or_their_dataset(kept_root, tmp_path):
    snapshot_dir, receipt = _snapshot(tmp_path / "snapshot")
    dataset_id, other_dataset_id = uuid4(), uuid4()
    first, second = uuid4(), uuid4()
    for dataset, repository in (
        (dataset_id, first),
        (dataset_id, second),
        (other_dataset_id, first),
    ):
        keep_snapshot_facts(
            kept_snapshot_location(dataset, repository), snapshot_dir, "sha256:one", receipt
        )

    # The node ids a delete removed: the one that names a kept copy takes it along.
    remove_kept_snapshots(dataset_id, {str(first), str(uuid4())})
    assert [path.name for path in (kept_root / str(dataset_id)).iterdir()] == [str(second)]
    assert (kept_root / str(other_dataset_id) / str(first)).is_dir()

    remove_kept_snapshots(dataset_id)
    assert not (kept_root / str(dataset_id)).exists()
    assert (kept_root / str(other_dataset_id) / str(first)).is_dir()
    # A dataset that never kept one.
    remove_kept_snapshots(uuid4())


@pytest.mark.asyncio
async def test_check_stamps_is_one_enola_run_on_the_facts_that_writes_nowhere_else(
    monkeypatch, tmp_path
):
    calls = []

    async def run(arguments, cwd, timeout, subject, **kwargs):
        calls.append((arguments, cwd, timeout, kwargs))
        assert cwd.is_dir()
        return EnolaCommandResult(
            returncode=0,
            stdout=json.dumps({"stamps": [{"status": "current"}, {"status": "gone"}]}),
        )

    monkeypatch.setattr(analysis, "run_enola_command", run)
    stamps = [
        LocateStamp(id="a" * 32, body_hash="b1", name="a.f", repo="r"),
        LocateStamp(id="b" * 32),
    ]

    answer = await check_stamps(tmp_path / "facts.jsonl", stamps)

    assert answer == [{"status": "current"}, {"status": "gone"}]
    ((arguments, scratch, timeout, kwargs),) = calls
    assert arguments == ["locate", "-json", f"-facts={tmp_path / 'facts.jsonl'}", "-stamps=-"]
    assert timeout == analysis.STAMP_CHECK_TIMEOUT_SECONDS
    assert kwargs["stdin_data"].decode().splitlines() == [
        json.dumps({"id": "a" * 32, "body_hash": "b1", "name": "a.f", "repo": "r"}),
        json.dumps({"id": "b" * 32}),
    ]
    # enola's home and working directory are the run's scratch directory, gone afterwards.
    assert set(kwargs["env"]) >= {"HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME"}
    assert set(kwargs["env"].values()) == {str(scratch)}
    assert not scratch.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("stdout", ["", "{}", json.dumps({"stamps": [{"status": "current"}]})])
async def test_check_stamps_rejects_an_answer_that_is_not_one_entry_per_stamp(
    monkeypatch, tmp_path, stdout
):
    async def run(*_args, **_kwargs):
        return EnolaCommandResult(returncode=0, stdout=stdout)

    monkeypatch.setattr(analysis, "run_enola_command", run)
    with pytest.raises(EnolaCommandError):
        await check_stamps(
            tmp_path / "facts.jsonl", [LocateStamp(id="a" * 32), LocateStamp(id="b" * 32)]
        )
