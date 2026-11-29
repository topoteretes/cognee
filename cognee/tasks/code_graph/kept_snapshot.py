"""The copy of a snapshot's facts cognee keeps for each repository it loaded.

A stamp check (SearchType.CODE's ``locate``) is answered by enola itself, from
the snapshot the code graph was loaded from: ``enola locate -facts <file>``.
The snapshot enola wrote cannot serve for that. A single repository's is in the
repository's own ``.enola/`` and a cluster's in ``cluster_snapshot_dir``, and
either is rewritten by the next enola run, which may be the user's or another
tool's, between the load and the search.

So when a load completes, the ``facts.jsonl`` it read is copied to a directory
only cognee writes, one per repository of a dataset::

    <BaseConfig.repos_root_directory>/.enola-snapshots/<dataset id>/<repository node id>/
        facts.jsonl      the snapshot's facts, byte for byte
        snapshot.json    {"snapshot_id", "facts_sha256", "facts_bytes"}

next to the clones and the cluster snapshots, a local directory whatever the
storage backend (enola reads a file). The repository node names its directory
(``CodeRepository.snapshot_facts``, ``<dataset id>/<repository node id>``), so
a search finds it from the graph alone. Each member of a cluster keeps its own
copy of the cluster's facts. The copy is replaced by the repository's next
load and removed when the repository or its dataset is forgotten. A load
outside a dataset keeps none.
"""

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from cognee.shared.logging_utils import get_logger

logger = get_logger("code_graph")

_FACTS_FILE = "facts.jsonl"
_STAMP_FILE = "snapshot.json"
_COPY_CHUNK_BYTES = 1024 * 1024


def kept_snapshots_root() -> Path:
    """Where the kept copies live: a directory of cognee's own, beside the clones."""
    from cognee.tasks.code_graph.resolve_repo import default_clones_dir

    return default_clones_dir() / ".enola-snapshots"


def kept_snapshot_location(dataset_id: UUID, repository_node_id: UUID) -> str:
    """The directory of a repository's kept copy, relative to ``kept_snapshots_root``."""
    return f"{dataset_id}/{repository_node_id}"


def _kept_directory(location: Any) -> Path | None:
    """The directory a location names, or None when it is not one this module wrote."""
    if not isinstance(location, str):
        return None
    parts = location.split("/")
    if len(parts) != 2:
        return None
    try:
        return kept_snapshots_root() / str(UUID(parts[0])) / str(UUID(parts[1]))
    except ValueError:
        return None


def receipt_facts_hash(receipt: dict | None) -> str | None:
    """The sha256 of facts.jsonl a receipt records (``output_hashes``), as hex, or None."""
    output_hashes = receipt.get("output_hashes") if isinstance(receipt, dict) else None
    recorded = output_hashes.get(_FACTS_FILE) if isinstance(output_hashes, dict) else None
    if isinstance(recorded, str) and recorded.startswith("sha256:"):
        return recorded.removeprefix("sha256:")
    return None


def keep_snapshot_facts(
    location: str, snapshot_dir: str | Path, snapshot_id: str, receipt: dict | None
) -> bool:
    """Copy a loaded snapshot's facts.jsonl to ``location`` and stamp it with its id.

    Blocking: call it off the event loop. The copy is hashed as it is written.
    When the receipt the load read records another hash for facts.jsonl, the
    file was rewritten after the load read it (another enola run): nothing is
    kept, the previous copy is removed, and False is returned, so a stamp
    check says the snapshot is unavailable instead of answering from facts the
    graph does not hold. The stamp is written last and removed first, so a
    copy cut short is never taken for a whole one.
    """
    directory = _kept_directory(location)
    if directory is None:
        raise ValueError(f"'{location}' is not a kept snapshot location.")
    directory.mkdir(parents=True, exist_ok=True)
    partial = directory / f"{_FACTS_FILE}.{uuid4().hex}.partial"
    digest = hashlib.sha256()
    size = 0
    with open(Path(snapshot_dir) / _FACTS_FILE, "rb") as source, open(partial, "wb") as target:
        while chunk := source.read(_COPY_CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
            target.write(chunk)
    expected = receipt_facts_hash(receipt)
    if expected is not None and expected != digest.hexdigest():
        shutil.rmtree(directory)
        return False
    stamp = directory / _STAMP_FILE
    stamp.unlink(missing_ok=True)
    os.replace(partial, directory / _FACTS_FILE)
    partial_stamp = directory / f"{_STAMP_FILE}.{uuid4().hex}.partial"
    partial_stamp.write_text(
        json.dumps(
            {"snapshot_id": snapshot_id, "facts_sha256": digest.hexdigest(), "facts_bytes": size}
        ),
        encoding="utf-8",
    )
    os.replace(partial_stamp, stamp)
    return True


def kept_snapshot_facts(location: Any, snapshot_id: Any) -> Path | None:
    """The kept facts file at ``location`` if it is snapshot ``snapshot_id``'s, else None.

    None for a location that names no kept copy, a copy stamped with another
    snapshot id, and a facts file that is missing or not the size it was
    stamped with.
    """
    directory = _kept_directory(location)
    if directory is None or not isinstance(snapshot_id, str) or not snapshot_id:
        return None
    try:
        stamp = json.loads((directory / _STAMP_FILE).read_text(encoding="utf-8"))
        size = (directory / _FACTS_FILE).stat().st_size
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(stamp, dict) or stamp.get("snapshot_id") != snapshot_id:
        return None
    if stamp.get("facts_bytes") != size:
        return None
    return directory / _FACTS_FILE


def remove_kept_snapshots(dataset_id: UUID, node_ids: set[str] | None = None) -> None:
    """Remove a dataset's kept copies: all of them, or those of the repository nodes in ``node_ids``.

    Blocking: call it off the event loop. ``node_ids`` may hold any deleted
    graph node ids; only the ones naming a kept copy matter.
    """
    dataset_directory = kept_snapshots_root() / str(dataset_id)
    if not dataset_directory.is_dir():
        return
    if node_ids is None:
        shutil.rmtree(dataset_directory)
        return
    for directory in dataset_directory.iterdir():
        if directory.name in node_ids:
            shutil.rmtree(directory)
