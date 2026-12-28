"""Per-adapter capability probe for the improve loop (plan Part 5.6).

Feedback weights exist on the Ladybug and Neo4j adapters, truth state on
Ladybug alone, and edge deletion (``delete_edge_triples``) on the Ladybug,
Neo4j, Postgres-demo and Turso adapters. Everywhere else
``GraphDBInterface`` holds stubs that raise instead of working. Rather than
letting a stage discover that by failing into a swallowed warning, the
orchestrator probes the adapter once per run and hands the answer to every
stage on ``ImproveRunInputs.capabilities``.

An adapter supports a method when its class overrides the interface's stub
(compared by function identity), or when it declares an explicit boolean class
attribute of the same ``supports_*`` name.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from cognee.shared.logging_utils import get_logger

logger = get_logger("improve.capabilities")

_FEEDBACK_WEIGHT_METHODS = ("set_node_feedback_weights", "set_edge_feedback_weights")
_TRUTH_STATE_METHODS = ("get_node_truth_state", "set_node_truth_state")
_EDGE_DELETE_METHODS = ("delete_edge_triples",)


class GraphCapabilities(BaseModel):
    """What the run's graph adapter can do. Resolved once per run."""

    model_config = ConfigDict(frozen=True)

    supports_feedback_weights: bool
    supports_truth_state: bool
    # Default True keeps pre-probe constructions fail-open; the probe and
    # assume_supported() always set it explicitly.
    supports_edge_delete: bool = True
    adapter: str | None = None

    @classmethod
    def assume_supported(cls, adapter: str | None = None) -> "GraphCapabilities":
        """Fail-open answer used when the adapter could not be probed.

        A stage that runs against an unsupported backend reports ``errored`` —
        the behaviour before the probe existed — instead of being skipped on
        a guess.
        """
        return cls(
            supports_feedback_weights=True,
            supports_truth_state=True,
            supports_edge_delete=True,
            adapter=adapter,
        )


def _overrides_interface(engine: Any, method_name: str) -> bool:
    """True when ``engine``'s class implements ``method_name`` beyond the interface stub."""
    from cognee.infrastructure.databases.graph.graph_db_interface import GraphDBInterface

    interface_method = getattr(GraphDBInterface, method_name, None)
    if isinstance(engine, GraphDBInterface):
        # engine.__class__, not type(engine): get_graph_engine() hands back the
        # engine wrapped in lease/handle proxies whose type defines none of the
        # adapter methods but whose __class__ forwards to the real adapter class.
        adapter_method = getattr(engine.__class__, method_name, None)
        if adapter_method is None:
            return False
        return adapter_method is not interface_method
    # Duck-typed engines (community adapters, test doubles): any callable counts.
    return callable(getattr(engine, method_name, None))


def _explicit_flag(engine: Any, flag_name: str) -> bool | None:
    value = getattr(engine, flag_name, None)
    return value if isinstance(value, bool) else None


def _supports(engine: Any, flag_name: str, method_names: tuple) -> bool:
    explicit = _explicit_flag(engine, flag_name)
    if explicit is not None:
        return explicit
    return all(_overrides_interface(engine, name) for name in method_names)


def probe_graph_capabilities(engine: Any) -> GraphCapabilities:
    """Answer the improve loop's capability questions for one graph engine."""
    return GraphCapabilities(
        supports_feedback_weights=_supports(
            engine, "supports_feedback_weights", _FEEDBACK_WEIGHT_METHODS
        ),
        supports_truth_state=_supports(engine, "supports_truth_state", _TRUTH_STATE_METHODS),
        supports_edge_delete=_supports(engine, "supports_edge_delete", _EDGE_DELETE_METHODS),
        adapter=engine.__class__.__name__,
    )


async def resolve_graph_capabilities(dataset_id: UUID, owner_id: UUID | None) -> GraphCapabilities:
    """Probe the graph adapter that serves ``dataset_id``.

    Enters the dataset's database scope only for the probe and leaves it
    before any stage runs (holding the scope's queue slot while a pipeline
    waits on the dataset lock can deadlock — SDK-483). Fails open: if the
    engine cannot be created, the run assumes support and lets the stages
    report their own errors.
    """
    from cognee.context_global_variables import set_database_global_context_variables
    from cognee.infrastructure.databases.graph import get_graph_engine

    try:
        async with set_database_global_context_variables(dataset_id, owner_id):
            engine = await get_graph_engine()
            return probe_graph_capabilities(engine)
    except Exception as error:
        logger.warning(
            "improve: graph capability probe failed, assuming support: %s", error, exc_info=True
        )
        return GraphCapabilities.assume_supported()
