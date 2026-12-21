"""COGX record-archive source: re-import a COGX 0.x archive.

COGX 0.x is what ``cognee.export()`` wrote before the 1.0 bundle: a manifest
plus one JSONL file per record kind. An export of any version is opened with
:func:`cognee.modules.migration.sources.omp.open_archive_source`, which picks
this source for a 0.x archive.
"""

from collections.abc import AsyncIterator
from pathlib import Path

from cognee.modules.migration.cogx import (
    COGXRecord,
    read_archive,
    read_manifest,
    read_social_layer,
)
from cognee.modules.migration.sources.base import MemorySource


class COGXArchiveSource(MemorySource):
    """Stream records from a COGX 0.x archive directory.

    Defaults to ``mode="preserve"``: cognee-origin archives already carry an
    extracted graph (plus raw nodes for full fidelity), so the restore is
    zero-LLM — matching the default of ``cognee.push()`` and the remember
    router. Pass ``mode="hybrid"`` to additionally re-cognify the raw content,
    or ``mode="re-derive"`` for extraction-only imports.

    Raises ValueError when the archive was written by a newer major COGX
    version than this reader supports, and for a COGX 1.x bundle, which is
    read by ``OMPSource``.
    """

    source_system = "cogx"

    def __init__(self, directory: str | Path, mode: str = "preserve"):
        super().__init__(mode=mode)
        self.directory = Path(directory)
        # read_manifest validates the archive's cogx_version (raises ValueError
        # when the archive is ahead of this reader).
        manifest = read_manifest(self.directory)
        if manifest is not None:
            if manifest.cogx_version.split(".")[0] != "0":
                raise ValueError(
                    f"COGX {manifest.cogx_version} exports are Open Memory Protocol bundles. "
                    "Open one with open_archive_source() or OMPSource."
                )
            self.source_system = manifest.source_system
            # Cognee-origin archives carry the source store's stamped
            # data-migration revision; the import re-stamps to it (see
            # MemorySource.migration_revision). Absent on older archives
            # and external-system exports -> None.
            self.migration_revision = manifest.migration_revision
        # Present only when exported with include_permissions=True.
        self.social_layer = read_social_layer(self.directory)

    async def records(self) -> AsyncIterator[COGXRecord]:
        for record in read_archive(self.directory):
            yield record
