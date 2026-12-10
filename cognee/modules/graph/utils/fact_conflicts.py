"""Stored fact-conflict names and backend-independent property readers."""

import json

from cognee.context_global_variables import current_dataset_id
from cognee.modules.graph.utils.prepare_edges_for_storage import get_edge_retrieval_text

CONFLICT_ABOUT = "conflict_about"
CONFLICT_VALUE = "conflict_value"
CONFLICT_CITES = "conflict_cites"
CONFLICT_EDGE_PREFIX = "conflict_"


def is_conflict_edge(relationship_name: str) -> bool:
    return relationship_name.startswith(CONFLICT_EDGE_PREFIX)


def read_list_property(properties: dict, name: str) -> list:
    """Read a list or Neo4j's JSON alias, preserving an explicit empty list."""
    value = properties.get(name)
    if value is None:
        alias = properties.get(f"{name}_json")
        # Most edges carry neither; every ranked edge is read several times.
        if not alias:
            return []
        try:
            value = json.loads(alias)
        except (ValueError, TypeError):
            return []
    return value if isinstance(value, list) else []


def read_conflict_marks(properties: dict) -> list[dict]:
    return [
        mark for mark in read_list_property(properties, "conflict_marks") if isinstance(mark, dict)
    ]


def effective_date_display(value) -> str:
    return str(value)[:10] if value is not None else ""


# A fact can hold marks from several conflicts; the most alarming status wins, unless
# the user selected the fact: their decision outranks every review.
STATUS_PRECEDENCE = ("conflicting", "superseded", "current")


def fact_status(properties: dict) -> str | None:
    if is_user_selected_fact(properties):
        return "accepted by user"
    statuses = {mark.get("status") for mark in read_conflict_marks(properties)}
    return next((status for status in STATUS_PRECEDENCE if status in statuses), None)


def status_label(properties: dict) -> str:
    """How a reviewed fact is annotated wherever it is shown to a reader or an LLM."""
    status = fact_status(properties)
    if status is None:
        return ""
    date = effective_date_display(properties.get("effective_date"))
    if not date:
        return f"[{status}]"
    if status == "current":
        return f"[as of {date}]"
    return f"[{status}; as of {date}]"


def user_selected_facts(properties: dict) -> list[str]:
    """The accepted facts attached to a user-resolved claim, including a rejected one."""
    return sorted(
        {
            mark["selected_fact"]
            for mark in read_conflict_marks(properties)
            if _is_user_resolution_in_scope(mark) and mark.get("selected_fact")
        }
    )


def is_rejected_fact(properties: dict) -> bool:
    return any(
        _is_user_resolution_in_scope(mark) and mark.get("status") == "superseded"
        for mark in read_conflict_marks(properties)
    )


def is_user_selected_fact(properties: dict) -> bool:
    return any(
        _is_user_resolution_in_scope(mark) and mark.get("status") == "current"
        for mark in read_conflict_marks(properties)
    )


def fact_retrieval_text(fact: dict) -> str:
    """The text the fact's EdgeType row is indexed under, to match a standalone vector hit."""
    return get_edge_retrieval_text(fact["properties"].get("edge_text"), fact["relationship"])


def is_user_decision_live(decision: dict, fact_ids) -> bool:
    """Whether a user decision still stands on a fact that exists.

    A choice stands on its selected fact, an explanation on the facts it covers, and it
    holds until the last of them is forgotten. ``decision`` is a stored conflict record.
    """
    selected = decision.get("selected_fact_id")  # None on an explanation
    return any(fact_id in fact_ids for fact_id in [selected, *decision["kept_fact_ids"]])


def _is_user_resolution_in_scope(mark: dict) -> bool:
    dataset_id = current_dataset_id.get()
    return mark.get("resolution_source") == "user" and (
        dataset_id is None or str(mark.get("dataset_id")) == str(dataset_id)
    )
