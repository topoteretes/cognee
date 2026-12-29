from .base import MemorySource, IMPORT_MODES
from .cogx_archive import COGXArchiveSource
from .langmem import LangMemSource
from .letta import LettaSource
from .mem0 import Mem0Source
from .omp import OMPSource, open_archive_source
from .zep import GraphitiSource, ZepSource

# The systems an import stores records of (a Data row's ``external_system``):
# each adapter's, plus ``cognee``, which COGX records Cognee exported carry.
SOURCE_SYSTEMS = frozenset(
    {
        source.source_system
        for source in (
            COGXArchiveSource,
            GraphitiSource,
            LangMemSource,
            LettaSource,
            Mem0Source,
            OMPSource,
            ZepSource,
        )
    }
    | {"cognee"}
)

__all__ = [
    "IMPORT_MODES",
    "SOURCE_SYSTEMS",
    "COGXArchiveSource",
    "GraphitiSource",
    "LangMemSource",
    "LettaSource",
    "Mem0Source",
    "MemorySource",
    "OMPSource",
    "ZepSource",
    "open_archive_source",
]
