"""Base class for memory-migration sources.

A :class:`MemorySource` adapts an external memory system (or an export file
produced by one) into a stream of COGX records. ``cognee.remember()`` accepts
any MemorySource instance and routes it through the migration loader, so

    await cognee.remember(Mem0Source("mem0_export.json"))

works the same way as remembering text, with the provider specifics fully
encapsulated in the source object.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path

from cognee.modules.migration.cogx import COGXRecord
from cognee.modules.migration.omp import OMPMemory, OMPTombstone, OMPWithdrawal

IMPORT_MODES = ("re-derive", "preserve", "hybrid")


def read_export_file(path: str | Path) -> str:
    """Read an export file through the local-path allowlist.

    Export paths can arrive from outside the SDK (CLI arguments, callers
    forwarding request data), so they take the same containment check as
    ingestion's local-file reads: symlink-safe resolution, confined to
    ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS`` when that allowlist is set (unset by
    default, meaning any local path).
    """
    from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path

    return resolve_local_path(path, must_exist=True).read_text(encoding="utf-8")


class MemorySource(ABC):
    """An async stream of COGX records read from an external memory system.

    Args:
        mode: Import fidelity mode.
            - ``"re-derive"`` (default): ingest raw content (episodes,
              documents, memories) and run Cognee's own extraction (cognify).
              Costs LLM tokens; the source system's derived graph is ignored.
            - ``"preserve"``: map the source's already-extracted entities and
              facts directly into the graph with zero LLM calls; raw content
              is stored as data items but not cognified.
            - ``"hybrid"``: preserve the source graph and cognify raw content.
    """

    source_system: str = "unknown"

    # Whether ``records()`` may be called more than once, each call returning
    # a fresh iterator over the same records. True for all built-in sources
    # (they re-read a file on each call) and required for the streaming
    # preserve-mode import, which passes over the records twice (nodes, then
    # facts) to keep memory bounded. Set False on one-shot sources (e.g. live
    # API cursors) to force the buffered import path instead.
    replayable: bool = True

    # Cognee-origin archives only (COGXArchiveSource sets it from
    # permissions.json, written by export(include_permissions=True)): the
    # dataset's social layer — owner and ACL grants with user credentials.
    # The import recreates the accounts and grants, and runs AS the owner so
    # the per-dataset databases land under the right identity. None (all
    # other sources / archives without the file) keeps today's behavior:
    # the importing user owns everything.
    social_layer: dict | None = None

    # Cognee-origin archives only (COGXArchiveSource sets it from the
    # manifest): the SOURCE store's stamped data-migration revision at export
    # time. Raw nodes keep their source-store ids, so the import re-stamps
    # the target back to this revision when it is behind the target's stamp —
    # the next migration gate then replays revision -> head over the imported
    # rows. External systems (Mem0, Zep, Letta, ...) leave it None: their
    # records are written entirely by current-code pipelines, so the target's
    # own stamp is already correct.
    migration_revision: str | None = None

    @property
    def keeps_node_ids(self) -> bool:
        """Whether the graph records name nodes by the ids of a Cognee store.

        The import then keeps those ids, so the imported graph is an exact
        copy; otherwise node ids are derived from entity names.
        """
        return self.source_system == "cognee"

    def __init__(self, mode: str = "re-derive"):
        if mode not in IMPORT_MODES:
            raise ValueError(f"Unknown import mode {mode!r}. Expected one of {IMPORT_MODES}.")
        self.mode = mode

    @property
    def origin(self) -> str:
        """The OMP origin of the source's memories, for those that name none."""
        return f"source:{self.source_system}"

    @abstractmethod
    def records(self) -> AsyncIterator[COGXRecord]:
        """Yield COGX records from the source."""

    async def memories(self) -> AsyncIterator[OMPMemory]:
        """Yield the source's content as OMP memory objects.

        By default every content-bearing COGX record (document, episode,
        memory, memory block) is one memory without ``rev``; graph records are
        not memories. See :func:`cognee.modules.migration.loader.memory_from_record`.
        """
        from cognee.modules.migration.loader import memory_from_record

        async for record in self.records():
            memory = memory_from_record(record)
            if memory is not None:
                yield memory

    async def tombstones(self) -> AsyncIterator[OMPTombstone]:
        """Yield the source's forget tombstones. A source has none by default."""
        return
        yield

    async def withdrawals(self) -> AsyncIterator[OMPWithdrawal]:
        """Yield the source's withdrawal records. A source has none by default."""
        return
        yield
