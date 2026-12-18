"""Public conflict inspection and resolution results.

Conflict review (``improve(review_conflicts=True)``) stores competing facts about one
subject as a conflict. ``list_conflicts()`` returns these models, and ``resolve_conflict()``
returns the updated conflict after a user decision. The SDK, ``GET /api/v1/conflicts`` and
``POST /api/v1/conflicts/{id}/resolve`` return the same models. After ``cognee.serve()``,
the SDK reads them from the connected instance. HTTP responses use camelCase keys.
"""

from typing import Literal
from uuid import UUID

from pydantic import Field

from cognee.api.DTO import OutDTO


class ConflictFact(OutDTO):
    """One graph fact (edge) that a conflict lists, with the documents that state it.

    Pass ``id`` as ``selected_fact_id`` to choose this fact. An explanation would list it
    in ``fact_ids``, but this release refuses to write explanations. ``text`` is the edge text, or else the source name,
    relationship and target name. ``status`` is this conflict's mark on the fact:
    ``conflicting`` while it is undecided, and ``current`` or ``superseded`` after a review
    ordered the facts or a user chose one. ``sources`` cites each supporting chunk with its
    ``chunk_id``, ``data_id``, ``document`` name and ``effective_date``, so a reviewer can
    check the evidence before deciding.
    """

    id: UUID
    text: str
    source_id: str
    target_id: str
    relationship: str
    status: str
    sources: list[dict] = Field(default_factory=list)


class ConflictDetail(OutDTO):
    """One conflict about an attribute of the ``about_id`` entity, with its competing facts.

    ``kind`` comes from the review: ``time_varying`` when the value can change over time, so a
    review can mark the latest fact current and close the conflict itself, and ``fixed``
    when only one value can hold, which leaves the conflict ``unresolved`` for a user.
    ``text`` is the conflict's explanation, which retrieval presents with the passages that
    the conflict cites; a user decision replaces it. ``resolution_source`` is ``user`` once
    ``resolve_conflict()`` has decided the conflict.
    Automatic reviews then keep that decision while a fact it stands on exists.
    ``selected_fact_id`` and ``selected_fact`` name a chosen fact, and ``resolved_by``,
    ``resolved_at`` (ISO 8601) and ``resolution_reason`` record who decided, when and why.
    For an explanation, ``resolution_reason`` holds the explanation, ``selected_fact_id``
    is empty and ``kept_fact_ids`` lists the facts it covers. ``write_pending`` is true
    while the decision's graph write or session cache cleanup has not finished; repeating
    the same request completes it.
    """

    id: UUID
    dataset_id: UUID
    about_id: str
    attribute: str
    kind: Literal["time_varying", "fixed"]
    status: Literal["resolved", "unresolved"]
    text: str
    facts: list[ConflictFact] = Field(default_factory=list)
    resolution_source: Literal["review", "user"] = "review"
    selected_fact_id: UUID | None = None
    selected_fact: str | None = None
    resolved_by: UUID | None = None
    resolved_at: str | None = None
    resolution_reason: str | None = None
    # The facts an explanation covers; a fact a later review lists is not among them.
    kept_fact_ids: list[UUID] = Field(default_factory=list)
    write_pending: bool = False
