"""Base class for memory-migration sources.

A :class:`MemorySource` adapts an external memory system (or an export file
produced by one) into a stream of COGX records. ``cognee.remember()`` accepts
any MemorySource instance and routes it through the migration loader, so

    await cognee.remember(Mem0Source("mem0_export.json"))

works the same way as remembering text, with the provider specifics fully
encapsulated in the source object.

A new source only has to translate its system's data into COGX records. The
shared import flow (``import_memory_source``) handles the rest. It runs the
data-migration gate before writing and stores content-bearing records
(documents, episodes, memories, memory blocks) through ``add()``, tagged with
the node set ``import:<source_system>`` unless the caller passes ``node_set``.
In ``"preserve"`` and ``"hybrid"`` modes it writes entities, facts and raw
nodes into the graph through a ``migration_import_pipeline`` run. Each
record's memory identifier derives from ``external_system`` and
``external_id``, so re-running an interrupted or repeated import reports
unchanged records as ``unchanged`` instead of duplicating them, and a changed
record replaces the item imported before.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path

from cognee.modules.migration.cogx import COGXRecord
from cognee.modules.migration.omp import OMPMemory, OMPTombstone, OMPWithdrawal

IMPORT_MODES = ("re-derive", "preserve", "hybrid")


def read_export_file(path: str | Path) -> str:
    """Read an export file through the local-path allowlist.

    File-based sources call this to read their export as UTF-8 text. Export
    paths can arrive from outside the SDK (CLI arguments, callers
    forwarding request data), so they take the same containment check as
    ingestion's local-file reads: symlink-safe resolution, confined to
    ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS`` when that allowlist is set (unset by
    default, meaning any local path).
    """
    from cognee.infrastructure.files.utils.local_path_safety import resolve_local_path

    return resolve_local_path(path, must_exist=True).read_text(encoding="utf-8")


class MemorySource(ABC):
    """An async stream of COGX records read from an external memory system.

    Subclasses set ``source_system`` (a short name such as ``"mem0"``),
    implement :meth:`records`, and pass ``mode`` to ``super().__init__``. The
    import uses ``source_system`` in the default node set, in deterministic
    ids and in telemetry. The value ``"cognee"`` keeps UUID entity ids from
    the source verbatim instead of deriving them from entity names.

    Args:
        mode: Import fidelity mode.
            - ``"re-derive"`` (default): ingest raw content (episodes,
              documents, memories) and run Cognee's own extraction (cognify).
              Costs LLM tokens. The source system's derived graph is not
              stored as a graph: entity descriptions and facts are rendered
              into digest documents that cognify re-extracts, and raw nodes
              are dropped.
            - ``"preserve"``: map the source's already-extracted entities and
              facts directly into the graph with zero LLM calls; raw content
              is stored as data items but not cognified, so a later cognify
              can still process it.
            - ``"hybrid"``: preserve the source graph and cognify raw content.

    Raises:
        ValueError: If ``mode`` is not one of ``IMPORT_MODES``.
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
        """Yield COGX records from the source.

        Content records (documents, episodes, memories, memory blocks) become
        stored data items. Entities, facts and raw nodes are handled according
        to ``mode`` (see the class docstring). Return a fresh iterator on each call when
        ``replayable`` is True.
        """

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
