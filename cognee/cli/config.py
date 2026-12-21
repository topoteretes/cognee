"""
CLI configuration and constants to avoid hardcoded values
"""

# CLI Constants
CLI_DESCRIPTION = "Cognee CLI - Manage your knowledge graphs and cognitive processing pipelines."
DEFAULT_DOCS_URL = "https://docs.cognee.ai"

# Command descriptions - these should match the actual command implementations
COMMAND_DESCRIPTIONS = {
    "add": "Add data to Cognee for knowledge graph processing",
    "search": "Search and query the knowledge graph for insights, information, and connections",
    "cognify": "Transform ingested data into a structured knowledge graph",
    "cancel": "Request cancellation of a background cognify run on a connected API",
    "delete": "Delete data from cognee knowledge base",
    "config": "Manage cognee configuration settings",
    "datasets": "Manage datasets (list, create, inspect, status, delete)",
    "agents": "Manage agents (create, list, get, delete, register, unregister, connections)",
    "sessions": "View conversation sessions and Q&A history",
    "feedback": "Add or remove feedback on session Q&A entries",
    "memify": "Deprecated: run the memory enrichment pipeline (use improve)",
    "remember": "Ingest data and build the knowledge graph in a single call",
    "recall": "Search the knowledge graph for relevant information",
    "improve": "Enrich an existing knowledge graph with additional context and rules",
    "forget": "Remove data from the knowledge graph",
    "serve": "Connect to a Cognee instance (cloud or local)",
    "eval": "Run a memory-quality benchmark end to end (corpus, answer, evaluate)",
    "upgrade": "Apply pending relational + data migrations (alembic-style; head or a revision)",
    "downgrade": "Revert data migrations to a revision ('base' or a slug); rewrites data",
    "stamp": "Set the stored migration revision WITHOUT running migrations (bookkeeping repair)",
    "history": "List the data-migration chain, newest first",
    "current": "Show each database's stamped migration revision (and last failure, if any)",
    "push": "Upload a local dataset's knowledge graph to Cognee Cloud",
    "report": "Generate a Graph Insight Report (hub nodes, surprising links, confidence tags, suggested questions)",
    "demo": "Load a bundled demo knowledge graph and search it — no API key needed",
    "doctor": "Diagnose configuration and local services (config traps, databases, providers)",
    "telemetry": "Generate local telemetry pseudonyms for sensitive values",
    "provenance": "Inspect, verify, anchor and export the audit provenance ledger",
    "ignore": "Create or check the .cogneeignore file required at ingested folder roots",
}

# Cognify processing modes (FR-0025). "sequential" = one data item and one GLiNER runtime batch
# at a time (chunks per storage batch default to 1), for low-memory hosts. Kept in sync with
# cognee.modules.cognify.processing_mode.PROCESSING_MODES by a unit test.
PROCESSING_MODE_CHOICES = ["parallel", "sequential"]


def positive_int(value: str) -> int:
    """argparse ``type=`` for controls that must be a positive integer."""
    import argparse

    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


# Search type choices
SEARCH_TYPE_CHOICES = [
    "GRAPH_COMPLETION",
    "HYBRID_COMPLETION",
    "RAG_COMPLETION",
    "CHUNKS",
    "CHUNKS_LEXICAL",
    "SUMMARIES",
    "CODE",
    "CYPHER",
    "GRAPH_REPORT",
    "BROAD",
    "SKILLS",
    "TEMPORAL",
]

DEFAULT_SEARCH_TYPE = "HYBRID_COMPLETION"
# Label for a recall with no -t: the SDK or server picks the type.
AUTO_QUERY_TYPE = "auto"
COMPLETION_SEARCH_TYPES = frozenset({"GRAPH_COMPLETION", "HYBRID_COMPLETION", "RAG_COMPLETION"})

# Chunker choices
CHUNKER_CHOICES = ["TextChunker", "LangchainChunker", "CsvChunker"]

# Output format choices
OUTPUT_FORMAT_CHOICES = ["json", "pretty", "simple"]
