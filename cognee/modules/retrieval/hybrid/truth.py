from collections.abc import Sequence
from typing import Any, NamedTuple

from cognee.context_global_variables import current_dataset_id
from cognee.modules.retrieval.utils.results import display_value
from cognee.modules.truth_subspace import align
from cognee.modules.truth_subspace.centroids import load_centroids, pad_coords
from cognee.modules.truth_subspace.constants import DEFAULT_K
from cognee.shared.logging_utils import get_logger

logger = get_logger("HybridRetriever")


class TruthContext(NamedTuple):
    """Query-level truth-subspace alignment context for hybrid chunk ranking."""

    q_coords: list[float] | None = None
    truth_state_by_id: dict | None = None
    current_truth_epoch: int | None = None


async def build_truth_context(
    unified_engine: Any,
    query_vector: list[float],
    *,
    use_truth_weight: bool,
    chunks_top_k: int | None = None,
    node_name: list[str] | None = None,
    node_name_filter_operator: str = "OR",
) -> TruthContext:
    """Truth-subspace alignment context for the chunk lane.

    Computes ``(q_coords, current_truth_epoch)`` from the dataset's centroid slots;
    per-chunk truth state is loaded once the full candidate pool is assembled.
    Values are ``None`` when the truth weight is off or centroid slots are absent,
    so ranking stays at exact baseline. Fails open to baseline on any error.
    """
    _ = (chunks_top_k, node_name, node_name_filter_operator)
    if not use_truth_weight:
        return TruthContext()

    try:
        dataset_id = current_dataset_id.get()
        if dataset_id is None:
            return TruthContext()

        centroids = await load_centroids(unified_engine.vector, str(dataset_id))
        if not centroids:
            return TruthContext()

        centroid_vectors = [centroid.centroid for centroid in centroids]
        q_coords = pad_coords(align.query_coords(query_vector, centroid_vectors), DEFAULT_K)
        current_truth_epoch = max(centroid.truth_epoch for centroid in centroids)
        return TruthContext(q_coords=q_coords, current_truth_epoch=current_truth_epoch)
    except Exception as error:
        logger.debug(
            "Truth-subspace lookup failed; using baseline ranking: %s", error, exc_info=True
        )
        return TruthContext()


async def load_truth_state_for_ids(
    graph_engine: Any,
    candidate_ids: Sequence[Any],
) -> dict[str, Any]:
    """Batch-load graph truth-alignment state for candidate chunk IDs.

    Filters empty IDs, deduplicates while preserving order, and fails open to an
    empty mapping when no IDs are present or the graph lookup errors.
    """
    if graph_engine is None:
        return {}

    ids = list(
        dict.fromkeys(
            normalized
            for raw_id in candidate_ids
            if (normalized := display_value(raw_id)) is not None
        )
    )
    if not ids:
        return {}

    try:
        truth_state = await graph_engine.get_node_truth_state(ids)
    except Exception as error:
        logger.debug(
            "Truth-subspace lookup failed; using baseline ranking: %s", error, exc_info=True
        )
        return {}
    return truth_state or {}
