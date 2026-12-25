"""Public Python API for Cognee.

This module exposes the main functions and objects intended for direct use
through ``import cognee``. It groups the stable V1 API, memory-oriented V2 API,
visualization helpers, tracing utilities, migration helpers, and session models
behind a single package-level entrypoint.

Common entrypoints include:
    add: Add data to a Cognee dataset.
    cognify: Process ingested data into Cognee's knowledge representation.
    search: Query processed data using the configured search type.
    remember: Store memory-oriented entries using the V2 API.
    recall: Retrieve information from memory-oriented entries.
    delete: Remove data from Cognee-managed storage.
"""

# ruff: noqa: E402
from cognee.version import get_cognee_version

# NOTE: __version__ extraction must be at the top of the __init__.py otherwise
#       there will be circular import issues
__version__ = get_cognee_version()

# The .env must be loaded before logging is configured, because LOG_LEVEL comes
# from it. One resolver for the whole process — see cognee.shared.env_file for
# the search order (working directory first, then the package's own tree).
from cognee.shared.env_file import load_env_file, describe_resolution

_env_file = load_env_file()

# NOTE: Log level can be set with the LOG_LEVEL env variable
from cognee.shared.logging_utils import setup_logging

logger = setup_logging()
logger.info(describe_resolution(_env_file))

# ---------------------------------------------------------------------------
# V1 API
# ---------------------------------------------------------------------------
from .api.v1.add import add
from .api.v1.delete import delete
from .api.v1.cognify import cognify
from .api.v1.memify import memify  # deprecated (SDK-1115), removed in the next release
from .modules.run_custom_pipeline import run_custom_pipeline
from .api.v1.update import update
from .api.v1.change_node_set import change_node_set
from .api.v1.config.config import config
from .api.v1.datasets.datasets import datasets
from .api.v1.agents.agents import agents
from .api.v1.prune import prune
from .api.v1.search import SearchType, search
from .api.v1.report import report
from .api.v1.validate import validate, ValidationReport, ValidationIssue, ValidationStatus
from .api.v1.visualize import (
    visualize_graph,
    start_visualization_server,
    get_schema_inventory,
    get_memory_provenance_graph,
    visualize_memory_provenance,
)
from cognee.modules.visualization.cognee_network_visualization import (
    cognee_network_visualization,
)
from .api.v1.ui import start_ui
from .api.v1.session import session
from .api.v1.conflicts import list_conflicts, resolve_conflict, ConflictDetail, ConflictFact

# Pipelines
from .modules import pipelines
from .pipelines import Drop

# Migrations
from cognee.run_migrations import run_migrations

# ---------------------------------------------------------------------------
# V2 memory-oriented API
# ---------------------------------------------------------------------------
from .api.v1 import (
    remember,
    RememberResult,
    recall,
    improve,
    forget,
    serve,
    disconnect,
    visualize,
    push,
    PushResult,
    export,
    ExportResult,
    lookup,
    resolve_memory_conflict,
)
from .memory import MemoryEntry, QAEntry, TraceEntry, FeedbackEntry
from .infrastructure.session.session_node_set import SessionNodeSetConflictError

# Background work: wait for fire-and-forget tasks (background remember, the
# session-to-graph improve bridge) before the process exits.
from cognee.infrastructure.background_tasks import wait_for_background_tasks

# Memory migration (cognee.migration has the provider sources:
# Mem0Source, ZepSource/GraphitiSource, LettaSource, COGXArchiveSource)
from . import migration

# Tracing / Observability
from cognee.modules.observability.trace_context import (
    enable_tracing,
    disable_tracing,
    get_last_trace,
    get_all_traces,
    clear_traces,
)

# Agent memory
from cognee.modules.agent_memory import agent_memory

# Tool connections (authorized external databases for recall's "tools" scope)
from .api.v1.tools import tools

# Relational DB models
from cognee.modules.session_lifecycle.models import SessionModelUsage, SessionRecord
import cognee.modules.migrations.models  # registers global_database_version
import cognee.modules.tools.models  # registers tool_connections
import cognee.modules.provenance.edge_evidence.models  # registers provenance_edge_evidence
import cognee.modules.memory_revisions.models  # registers omp_store, memory_revisions, memory_tombstones, memory_withdrawals
