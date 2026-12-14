from enum import Flag, auto


class EngineCapability(Flag):
    """Capability flags for unified store engines.

    Describes what operations a store engine supports:
    - GRAPH: Can perform graph operations (implements GraphDBInterface)
    - VECTOR: Can perform vector operations (implements VectorDBInterface)
    - HYBRID_WRITE: Supports atomic graph+vector writes in a single backend
    - HYBRID_SEARCH: One statement can read the graph and the vectors together: a
      single backend, or a Postgres graph and pgvector in one database (two adapters)
    """

    NONE = 0
    GRAPH = auto()
    VECTOR = auto()
    HYBRID_WRITE = auto()
    HYBRID_SEARCH = auto()
