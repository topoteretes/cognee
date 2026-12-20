"""What a recall or search found, kept on its operation record.

A ``recall`` or ``search`` row in ``pipeline_runs`` says the call ran and how
long it took, not whether it found anything. The helpers here add that to the
row's ``run_info`` under ``RECALL_OUTCOME_KEY``, so memory coverage (hit rate, why a
recall missed, which questions keep missing) can be read from stored rows:

- ``hit`` (bool): the call returned stored memory. A completion written over an
  empty retrieval context is not a hit.
- ``miss_cause`` (str|None): ``None`` on a hit. On a miss, the status of the
  memory-state marker recall returned (``build_failed``, ``memory_warming_up``,
  ``memory_<state>``), or ``MISS_NO_MATCH`` when the memory was searched and
  held nothing for the question.
- ``datasets_searched`` / ``datasets_answered`` (int): datasets the graph search
  ran over, and those whose retrieval was not empty.
- ``widened`` (bool): dataset routing's picks retrieved nothing and the search
  went on to the datasets it had skipped.
- ``sources`` (dict[str, int]): recall only, returned entries per source.

The question's text is not copied here: it is in the search-history rows
(``queries``) whose ``operation_id`` is this operation, so it exists only where
search history is kept and goes when that history is deleted.

Nothing is recorded outside a ``recall`` or ``search`` operation: a search run
inside another operation (an improve stage, a pipeline) is that operation's work.

A note is a record of the call, not part of it: like the recorder's own writes,
a note that fails is logged and the recall or search goes on without it.
"""

from collections import Counter
from collections.abc import Callable, Iterable
from functools import wraps
from typing import Any, ParamSpec
from uuid import UUID

from cognee.shared.logging_utils import get_logger

from .record_operation import OperationContext, get_current_operation

logger = get_logger("recall_outcome")

Params = ParamSpec("Params")

RECALL_OUTCOME_KEY = "recall_outcome"
MISS_NO_MATCH = "no_match"

RECALL_OPERATION = "recall"
SEARCH_OPERATION = "search"

# The source recall gives a memory-state marker, which is not stored memory.
_MARKER_SOURCE = "system"
# Recall's graph lane: its entries count as found only when a dataset's
# retrieval was not empty, since a completion is written either way.
_GRAPH_SOURCE = "graph"
# An entry that names no source: counted as found, under this name.
_UNNAMED_SOURCE = "unknown"


def _never_fails_the_call(note: Callable[Params, None]) -> Callable[Params, None]:
    """Log a note's own failure instead of raising it into the recall or search."""

    name = getattr(note, "__name__", repr(note))

    @wraps(note)
    def noted(*args: Params.args, **kwargs: Params.kwargs) -> None:
        try:
            note(*args, **kwargs)
        except Exception as note_error:
            logger.warning("recall_outcome: %s failed (%s)", name, note_error, exc_info=True)

    return noted


def _recorded_operation() -> OperationContext | None:
    operation = get_current_operation()
    if operation is None or operation.operation_name not in (RECALL_OPERATION, SEARCH_OPERATION):
        return None
    return operation


def _note(operation: OperationContext, **facts: Any) -> dict:
    outcome = {**(operation.run_info or {}).get(RECALL_OUTCOME_KEY, {}), **facts}
    operation.merge_run_info({RECALL_OUTCOME_KEY: outcome}, allow_overwrite=True)
    return outcome


@_never_fails_the_call
def note_searched_datasets(dataset_ids: Iterable[UUID] | None) -> None:
    """Bind the recall to its dataset when it was asked to search exactly one.

    The same rule ``search`` follows, so usage and coverage for one dataset count
    the recalls that named it. A recall over several datasets, or over every
    readable one, stays without a dataset.
    """
    operation = _recorded_operation()
    searched = list(dataset_ids or ())
    if operation is not None and len(searched) == 1:
        operation.set_dataset(searched[0])


@_never_fails_the_call
def note_dataset_routing_widened() -> None:
    """Record that the search went past the datasets routing picked."""
    operation = _recorded_operation()
    if operation is not None:
        _note(operation, widened=True)


def current_recall_operation_id() -> UUID | None:
    """The id of the ``recall`` or ``search`` operation in progress, else ``None``."""
    operation = _recorded_operation()
    return operation.operation_id if operation is not None else None


@_never_fails_the_call
def note_search_results(search_results: Iterable[Any]) -> None:
    """Record what the dataset search retrieved.

    ``search_results`` are the per-dataset ``SearchResultPayload`` objects. A
    ``search`` operation ends here, so its hit or miss is decided here; a
    ``recall`` decides in ``note_recall_entries``, once its other sources ran.
    """
    operation = _recorded_operation()
    if operation is None:
        return
    payloads = [item[0] if isinstance(item, tuple) else item for item in search_results]
    answered = sum(1 for payload in payloads if not payload.retrieved_nothing())
    facts: dict[str, Any] = {
        "datasets_searched": len(payloads),
        "datasets_answered": answered,
    }
    if operation.operation_name == SEARCH_OPERATION:
        facts["hit"] = answered > 0
        facts["miss_cause"] = None if answered else MISS_NO_MATCH
    _note(operation, **facts)


@_never_fails_the_call
def note_recall_entries(entries: Iterable[Any]) -> None:
    """Record what a recall returned across its sources, and whether it was a hit.

    ``entries`` are the recall's merged response entries. Entries of the graph
    source count as found only when ``note_search_results`` saw a dataset answer.
    """
    operation = _recorded_operation()
    if operation is None:
        return
    named = [(getattr(entry, "source", None) or _UNNAMED_SOURCE, entry) for entry in entries]
    markers = [entry for source, entry in named if source == _MARKER_SOURCE]
    sources = Counter(source for source, _ in named if source != _MARKER_SOURCE)
    previous = (operation.run_info or {}).get(RECALL_OUTCOME_KEY, {})
    found_outside_graph = sum(count for source, count in sources.items() if source != _GRAPH_SOURCE)
    hit = found_outside_graph > 0 or previous.get("datasets_answered", 0) > 0
    # A marker always carries a status; one without is a miss with no known cause.
    marker_status = getattr(markers[0], "status", None) if markers else None
    miss_cause = None if hit else (marker_status or MISS_NO_MATCH)
    _note(operation, sources=dict(sources), hit=hit, miss_cause=miss_cause)
