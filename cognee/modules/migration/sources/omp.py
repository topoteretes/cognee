"""Open Memory Protocol source: import an OMP export payload (COGX 1.0).

The payload is a bundle directory or an inline ``.json`` file, read through
:func:`cognee.modules.migration.omp_bundle.read_payload`. A bundle written by
Cognee may carry the dataset's graph beside the memories. A packed bundle
(``.tar``, ``.zip``) is unpacked first with
:func:`cognee.modules.migration.archive.unpack_archive`.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import TypeVar

from cognee.modules.migration.cogx import (
    MANIFEST_FILE,
    COGXRecord,
    _archive_file,
    read_social_layer,
)
from cognee.modules.migration.omp import OMPMemory, OMPTombstone, OMPWithdrawal
from cognee.modules.migration.omp_bundle import InvalidRecord, read_payload
from cognee.modules.migration.sources.base import MemorySource
from cognee.modules.migration.sources.cogx_archive import COGXArchiveSource

# The major COGX version whose archives are OMP payloads.
OMP_COGX_MAJOR = 1
# The manifest key stating the exporting store's data-migration revision.
MIGRATION_REVISION_FIELD = "cognee.migration_revision"
# Records parsed per worker-thread hop while streaming a record file.
RECORDS_PER_READ = 500

Record = TypeVar("Record")


async def _stream(records: Callable[[], Iterator[Record]]) -> AsyncIterator[Record]:
    """Run a blocking record iterator in worker threads, a chunk at a time."""
    iterator = records()
    while chunk := await asyncio.to_thread(lambda: list(islice(iterator, RECORDS_PER_READ))):
        for record in chunk:
            yield record


class OMPSource(MemorySource):
    """Stream the memories and tombstones of an OMP export.

    Args:
        source: A bundle directory or an inline ``.json`` file.
        mode: ``"preserve"`` (default) stores the memories as they are;
            ``"hybrid"`` and ``"re-derive"`` also run Cognee's extraction over
            the ones that land.
        apply_permissions: Restore the accounts and grants of the bundle's
            ``permissions.json``, a Cognee file outside the protocol. Needs a
            superuser importer. The manifest's ``grants`` are never applied.

    Raises ``ValueError`` when the manifest is missing or malformed. A record
    that is not a well-formed OMP record is yielded as an ``InvalidRecord``.
    """

    source_system = "omp"
    # The graph records of a bundle name nodes by the exporting store's ids.
    keeps_node_ids = True

    def __init__(self, source: str | Path, mode: str = "preserve", apply_permissions: bool = False):
        super().__init__(mode=mode)
        path = Path(source)
        self.payload = read_payload(path)
        self.manifest = self.payload.manifest
        revision = (self.manifest.model_extra or {}).get(MIGRATION_REVISION_FIELD)
        if isinstance(revision, str):
            self.migration_revision = revision
        if apply_permissions and path.is_dir():
            self.social_layer = read_social_layer(path)

    @property
    def origin(self) -> str:
        return self.manifest.origin

    def records(self) -> AsyncIterator[COGXRecord]:
        """The graph records of the bundle's graph extension.

        The content of an OMP payload is its memories, never COGX records; a
        payload without the extension yields nothing here.
        """
        return _stream(self.payload.graph_records)

    def memories(self) -> AsyncIterator[OMPMemory | InvalidRecord]:
        return _stream(self.payload.memories)

    def tombstones(self) -> AsyncIterator[OMPTombstone | InvalidRecord]:
        return _stream(self.payload.tombstones)

    def withdrawals(self) -> AsyncIterator[OMPWithdrawal | InvalidRecord]:
        return _stream(self.payload.withdrawals)


def open_archive_source(path: str | Path, mode: str = "preserve") -> MemorySource:
    """The source that reads an export, chosen by what the export says it is.

    - a file is an inline OMP payload;
    - a directory whose manifest states ``cogx_version`` major 0, or no
      version at all, is a COGX 0.2 archive (:class:`COGXArchiveSource`);
    - a directory whose manifest states ``cogx_version`` major 1, or only
      ``protocol_version``, is an OMP bundle (:class:`OMPSource`).

    Raises ``ValueError`` for a ``cogx_version`` this reader does not know.
    """
    path = Path(path)
    if path.is_file():
        return OMPSource(path, mode=mode)
    manifest_path = _archive_file(path, MANIFEST_FILE)
    manifest = {}
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"{MANIFEST_FILE} is not a JSON object.")
    version = manifest.get("cogx_version")
    if version is None:
        if "protocol_version" in manifest:
            return OMPSource(path, mode=mode)
        return COGXArchiveSource(path, mode=mode)
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        raise ValueError(f"Unrecognized COGX version {version!r}.") from None
    if major == 0:
        return COGXArchiveSource(path, mode=mode)
    if major == OMP_COGX_MAJOR:
        return OMPSource(path, mode=mode)
    raise ValueError(
        f"COGX archive version {version} is newer than this reader supports. "
        "Upgrade cognee to import it."
    )
