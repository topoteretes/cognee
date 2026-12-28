"""Dataset-authorized conflict decisions, serialized with ingestion and improve.

Conflict review (``improve(review_conflicts=True)``) stores disagreements between facts as
``FactConflict`` nodes and leaves unresolved the ones that it cannot settle.
``list_conflicts`` shows those conflicts with their competing facts, and ``resolve_conflict``
records the user's decision in the graph. Retrieval then reads that decision: it presents
the accepted fact in place of the rejected facts, or an explanation next to the facts it
covers. Cached session answers
that used a competing fact are invalidated, and later automatic reviews keep the decision
while a fact it stands on exists. The HTTP routes under ``/api/v1/conflicts`` call these
same functions.

Like the memory API and the other remote-aware entry points, both functions go to
the remote instance once ``cognee.serve()`` is connected: the dataset and its
conflicts live there. On that path the API key identifies the caller, so ``user``
is ignored, and HTTP errors surface as RuntimeError carrying the status.
"""

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from cognee.context_global_variables import set_database_global_context_variables
from cognee.exceptions import CogneeValidationError
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.locks.dataset_lock import dataset_lock
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.graph.exceptions.exceptions import EntityNotFoundError
from cognee.modules.graph.utils.fact_conflicts import (
    is_user_decision_live,
    read_conflict_marks,
)
from cognee.modules.operations import record_operation
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.session_lifecycle.invalidate_sessions import (
    invalidate_sessions_for_deleted_data,
)
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.tasks.memify.review_conflicts.accept_review import _collect_conflict_values
from cognee.tasks.memify.review_conflicts.models import (
    AcceptedConflict,
    ConflictsToFinalize,
    ConflictsToWrite,
)
from cognee.tasks.memify.review_conflicts.read_facts import (
    _is_reviewable_entity,
    _read_nodes_or_raise,
    _to_conflict_record,
    read_dataset_node_ids,
    read_entity_facts,
)
from cognee.tasks.memify.review_conflicts.write_conflicts import (
    _collect_cited_sources,
    _rebuild_stored_conflict,
    write_conflicts,
)

from .models import ConflictDetail, ConflictFact

# This release reads, keeps and retrieves explanations but does not write them. A release
# without it reads an explanation as a decision whose fact was forgotten and deletes it at
# the next document delete or conflict review, so writing one while any process of the
# dataset still runs that release would lose it silently. The next release writes them and
# removes this guard.
EXPLANATIONS_WRITABLE = False


def _fact_text(fact: dict, nodes: dict) -> str:
    return fact["properties"].get("edge_text") or " ".join(
        (
            nodes.get(fact["source"], {}).get("name", fact["source"]),
            fact["relationship"].replace("_", " "),
            nodes.get(fact["target"], {}).get("name", fact["target"]),
        )
    )


def _conflict_facts(stored: dict, scope) -> dict[str, str]:
    """The facts a conflict lists, with this conflict's status on each.

    Its marks name them. A user explanation also covers the facts in ``kept_fact_ids`` that
    still exist: an edge rewrite can drop the marks without deleting a fact, and the
    explanation stands on the stored ids, so those facts stay listed as current.
    """
    conflict_id = str(stored["id"])
    facts = {
        fact_id: mark["status"]
        for fact_id, fact in scope.facts.items()
        for mark in read_conflict_marks(fact["properties"])
        if str(mark.get("conflict_id")) == conflict_id
    }
    for fact_id in stored["kept_fact_ids"]:
        if fact_id in scope.facts:
            facts.setdefault(fact_id, "current")
    return facts


def conflict_detail(stored: dict, scope) -> ConflictDetail:
    facts = [
        ConflictFact(
            id=UUID(fact_id),
            text=_fact_text(scope.facts[fact_id], scope.nodes),
            source_id=scope.facts[fact_id]["source"],
            target_id=scope.facts[fact_id]["target"],
            relationship=scope.facts[fact_id]["relationship"],
            status=status,
            sources=scope.facts[fact_id]["sources"],
        )
        for fact_id, status in sorted(_conflict_facts(stored, scope).items())
    ]
    return ConflictDetail.model_validate({**stored, "facts": facts})


async def _authorized_dataset(dataset_id: UUID, user: User | None, permission: str):
    user = user or await get_default_user()
    datasets = await get_authorized_existing_datasets([dataset_id], permission, user)
    if not datasets:
        raise PermissionDeniedError(message="Not authorized for this dataset")
    return user, datasets[0]


async def list_conflicts(
    dataset_id: UUID,
    *,
    status: Literal["resolved", "unresolved"] | None = None,
    user: User | None = None,
) -> list[ConflictDetail]:
    """List a readable dataset's conflicts with selectable fact ids and source evidence.

    Each ``ConflictDetail`` lists its facts with their text, their status in this conflict
    and the chunks cited for them. The fact ids are the values that ``resolve_conflict``
    accepts as ``selected_fact_id`` or ``fact_ids``. ``status`` keeps only resolved or
    only unresolved conflicts; ``None`` returns both. Conflicts are sorted by id, and a
    dataset without conflicts returns an empty list. Requires read permission on the
    dataset (the default user when ``user`` is omitted); otherwise PermissionDeniedError.
    """
    if status not in (None, "resolved", "unresolved"):
        raise CogneeValidationError(
            message="status must be resolved or unresolved", status_code=422
        )
    from cognee.api.v1.serve.state import get_remote_client

    client = get_remote_client()
    if client is not None:
        return await client.list_conflicts(dataset_id, status=status)
    user, dataset = await _authorized_dataset(dataset_id, user, "read")
    async with set_database_global_context_variables(dataset.id, dataset.owner_id):
        graph = await get_graph_engine()
        rows, _ = await graph.get_filtered_graph_data(
            [{"type": ["FactConflict"]}], include_edges=False
        )
        conflicts = [
            _to_conflict_record(node_id, props)
            for node_id, props in rows
            if str(props.get("dataset_id")) == str(dataset.id)
            and (status is None or props.get("status") == status)
        ]
        if not conflicts:
            return []
        scope = await read_entity_facts(
            None,
            entity_ids=sorted({stored["about_id"] for stored in conflicts}),
            ctx=PipelineContext(user=user, dataset=dataset),
        )
        return [
            conflict_detail(stored, scope) for stored in sorted(conflicts, key=lambda c: c["id"])
        ]


async def resolve_conflict(
    conflict_id: UUID,
    *,
    dataset_id: UUID,
    selected_fact_id: UUID | None = None,
    reason: str | None = None,
    explanation: str | None = None,
    fact_ids: list[UUID] | None = None,
    user: User | None = None,
) -> ConflictDetail:
    """Choose an existing competing fact, or explain why the listed facts stand.

    Exactly one of ``selected_fact_id`` and ``explanation`` is given; anything else is
    refused with a 422 before any permission check. A choice rejects the other facts,
    keeps them as historical evidence, and may carry a ``reason``. An explanation closes
    the conflict, rejects nothing, and is retrieved as the conflict's text. It names the
    facts it was written for in ``fact_ids``, the ids the conflict listed when the user
    read it: a conflict that lists other facts now, a replay after a review added
    evidence among them, is refused with a 409 and has to be sent again with its current
    ids. A decision is idempotent over the same facts and a new one revises it; automatic
    improve preserves it while a fact it stands on exists.

    While ``EXPLANATIONS_WRITABLE`` is false, an explanation is refused with
    ``ExplanationsNotEnabled``, so choosing a fact is the only way to resolve a
    conflict. Requires write permission on the dataset (the default user when ``user`` is
    omitted). The graph write holds the same dataset lock as ingestion and improve. After
    the write, cached session answers that used a competing fact, the conflict or one of
    its source chunks are invalidated. The returned ``ConflictDetail`` shows the decision
    and the fact statuses it set. A conflict outside the dataset raises
    EntityNotFoundError, and a ``selected_fact_id`` that the conflict does not list is
    refused with a 422. If a write or cache cleanup fails, the conflict stays
    ``write_pending``, and sending the same request again completes it.
    """
    from cognee.api.v1.serve.state import get_remote_client

    reason = (reason or "").strip() or None
    explanation = (explanation or "").strip() or None
    if (selected_fact_id is None) == (explanation is None):
        raise CogneeValidationError(
            message="send exactly one of selected_fact_id, to accept one fact, or a "
            "non-blank explanation, to say why the listed facts are correct or what is "
            "correct when none of them is",
            status_code=422,
        )
    if explanation is not None and not EXPLANATIONS_WRITABLE:
        raise CogneeValidationError(
            message="Resolving a conflict with an explanation is not available in this "
            "release: a release before it deletes an explanation at the next document "
            "delete or conflict review. It is written from the next release; until then "
            "choose one of the listed facts.",
            name="ExplanationsNotEnabled",
        )
    if explanation is not None and reason is not None:
        raise CogneeValidationError(
            message="reason belongs to a selected fact; an explanation is the whole decision",
            status_code=422,
        )
    if explanation is not None and not fact_ids:
        raise CogneeValidationError(
            message="an explanation names the facts it was written for: send fact_ids, "
            "the ids of the facts the conflict lists",
            status_code=422,
        )
    if explanation is None and fact_ids is not None:
        raise CogneeValidationError(
            message="fact_ids belongs to an explanation; a selected fact names itself",
            status_code=422,
        )
    client = get_remote_client()
    if client is not None:
        return await client.resolve_conflict(
            conflict_id,
            dataset_id=dataset_id,
            selected_fact_id=selected_fact_id,
            reason=reason,
            explanation=explanation,
            fact_ids=fact_ids,
        )
    user, dataset = await _authorized_dataset(dataset_id, user, "write")
    conflict_id = str(conflict_id)
    selected_fact_id = str(selected_fact_id) if selected_fact_id is not None else None
    async with record_operation("resolve_conflict") as operation:
        operation.set_user(user)
        operation.set_dataset(dataset.id)
        async with (
            dataset_lock(dataset.id),
            set_database_global_context_variables(dataset.id, dataset.owner_id),
        ):
            graph = await get_graph_engine()
            rows, _ = await graph.get_filtered_graph_data(
                [{"id": [conflict_id]}], include_edges=False
            )
            stored = next(
                (
                    _to_conflict_record(node_id, props)
                    for node_id, props in rows
                    if str(node_id) == conflict_id
                    and props.get("type") == "FactConflict"
                    and str(props.get("dataset_id")) == str(dataset.id)
                ),
                None,
            )
            if stored is None:
                raise EntityNotFoundError(message="Conflict not found in this dataset")
            ctx = PipelineContext(user=user, dataset=dataset)
            scope = await read_entity_facts(None, entity_ids=[stored["about_id"]], ctx=ctx)
            statuses = _conflict_facts(stored, scope)
            if selected_fact_id is not None and selected_fact_id not in statuses:
                raise CogneeValidationError(
                    message="selected_fact_id must be an existing fact belonging to this conflict",
                    status_code=422,
                )
            if selected_fact_id is None:
                if not statuses:
                    raise CogneeValidationError(
                        message="this conflict lists no facts at the moment, so an explanation "
                        "has nothing to cover; it is listed again once a review marks its facts",
                        status_code=422,
                    )
                if {str(fact_id) for fact_id in fact_ids} != set(statuses):
                    named = {str(fact_id) for fact_id in fact_ids}
                    raise CogneeValidationError(
                        message="the conflict does not list the facts this explanation was "
                        f"written for any more. Listed now and not named: "
                        f"{sorted(set(statuses) - named)}; named and not listed: "
                        f"{sorted(named - set(statuses))}. Read the conflict again and send "
                        "the explanation with its current fact_ids.",
                        name="ConflictFactsChanged",
                        status_code=409,
                    )
                # An explanation covers every listed fact and rejects none of them. Its text
                # names the subject and attribute: an indexed text shared by two conflicts
                # would lose its vector row when either one is rewritten.
                kept_fact_ids, rejected_fact_ids = sorted(statuses), []
                fact_statuses = dict.fromkeys(statuses, "current")
                selected_text = None
                subject = scope.nodes[stored["about_id"]]["name"]
                text = (
                    f"Explained by user about {subject} {stored['attribute'].replace('_', ' ')} "
                    f"(none of the competing claims is rejected; read them with this "
                    f"explanation): {explanation}"
                )
            else:
                kept_fact_ids = []
                rejected_fact_ids = sorted(fid for fid in statuses if fid != selected_fact_id)
                fact_statuses = {
                    fid: "current" if fid == selected_fact_id else "superseded" for fid in statuses
                }
                selected_text = _fact_text(scope.facts[selected_fact_id], scope.nodes)
                text = f"Resolved by user: {selected_text}. Use this accepted fact; competing claims are superseded."
            # An explanation is the whole decision, so it is stored where a choice's reason is.
            resolution_reason = explanation or reason
            # The same decision over the same competing facts changes nothing. A fact a review
            # listed since makes it a new decision, one that rejects that fact as well.
            same_choice = (
                stored.get("resolution_source") == "user"
                and stored.get("selected_fact_id") == selected_fact_id
                and stored.get("resolution_reason") == resolution_reason
                and sorted(stored.get("rejected_fact_ids", [])) == rejected_fact_ids
                and sorted(stored["kept_fact_ids"]) == kept_fact_ids
            )
            resolved = _rebuild_stored_conflict(
                stored,
                status="resolved",
                resolution_source="user",
                cache_cleanup_pending=True,
                selected_fact_id=selected_fact_id,
                selected_fact=selected_text,
                rejected_fact_ids=rejected_fact_ids,
                rejected_fact_texts=sorted(
                    {_fact_text(scope.facts[fid], scope.nodes) for fid in rejected_fact_ids}
                ),
                kept_fact_ids=kept_fact_ids,
                # Its links are rebuilt from the facts, so the node must agree with them.
                sources=sorted(_collect_cited_sources(statuses, scope.facts)),
                values=sorted(_collect_conflict_values(stored["about_id"], statuses, scope)),
                resolved_by=stored.get("resolved_by") if same_choice else str(user.id),
                resolved_at=stored.get("resolved_at")
                if same_choice
                else datetime.now(timezone.utc).isoformat(),
                resolution_reason=resolution_reason,
                text=text,
            )
            accepted = AcceptedConflict(resolved, fact_statuses)
            if not same_choice or stored.get("write_pending"):
                await write_conflicts(
                    [ConflictsToWrite(scope, [accepted], shown_fact_ids=set(statuses))], ctx
                )
            else:
                await graph.add_nodes([resolved.model_copy(update={"write_pending": True})])
            result = conflict_detail(resolved.model_dump(mode="json"), scope)

        # Session storage is independent of the dataset lock and database queue slot.
        # The pending marker survives a cleanup failure, so an identical request retries it.
        # Only answers that used a competing fact, the conflict, or a passage cited for
        # it are stale; the subject entity is a hub every unrelated answer about it cites.
        await invalidate_sessions_for_deleted_data(
            dataset.id,
            deleted_node_ids={conflict_id, *stored.get("sources", []), *resolved.sources},
            deleted_edge_ids=set(statuses),
            user_id=user.id,
            strict=True,
        )
        async with (
            dataset_lock(dataset.id),
            set_database_global_context_variables(dataset.id, dataset.owner_id),
        ):
            graph = await get_graph_engine()
            rows, _ = await graph.get_filtered_graph_data(
                [{"id": [conflict_id]}], include_edges=False
            )
            current = next((props for node_id, props in rows if str(node_id) == conflict_id), None)
            # Another resolution, review or forget may have run during cache cleanup.
            # Finalize only this decision, using the fresh node so new evidence survives.
            if (
                current
                and current.get("resolution_source") == "user"
                and current.get("selected_fact_id") == resolved.selected_fact_id
                and current.get("resolved_at") == resolved.resolved_at
            ):
                await graph.add_nodes(
                    [
                        _rebuild_stored_conflict(
                            _to_conflict_record(conflict_id, current),
                            write_pending=False,
                            cache_cleanup_pending=False,
                        )
                    ]
                )
        return result.model_copy(update={"write_pending": False})


async def retire_forgotten_decisions(dataset, user: User) -> set[str]:
    """Delete the conflicts a document delete left without support, and return their ids.

    Run after a document is deleted, inside the dataset's lock and database context;
    ``update()``'s chunk-level path runs it once the edit is written instead (see
    ``retire_decisions_after_edit``). A conflict is retired when its subject entity is
    gone, is no longer an entity, or has left the dataset; when it named at least two
    values and fewer than two of them remain, unless it is a user explanation; or, for a
    user decision, when none of the facts it stands on exists (a user explanation covering
    several facts holds while any one of them remains, even if another value is gone,
    while a selected-fact choice retires once the other side is gone).
    A fact supported by several documents stays in the graph until the last of them is
    deleted, so its conflict stays until then too. The check
    reads what the graph holds now rather than what one delete removed, so a retried
    delete still finds it. The full fact read runs only when a user decision must be
    checked or a conflict is being retired; otherwise only the conflicts' subject and
    value nodes are read, so an ordinary delete stays cheap.
    """
    graph = await get_graph_engine()
    rows, _ = await graph.get_filtered_graph_data([{"type": ["FactConflict"]}], include_edges=False)
    conflicts = {
        str(node_id): _to_conflict_record(node_id, props)
        for node_id, props in rows
        if str(props.get("dataset_id")) == str(dataset.id)
    }
    if not conflicts:
        return set()
    dataset_node_ids = await read_dataset_node_ids(graph, str(dataset.id))
    required = {
        node_id
        for conflict in conflicts.values()
        for node_id in [str(conflict["about_id"]), *conflict["values"]]
    }
    existing = {
        str(node["id"]): node for node in await _read_nodes_or_raise(graph, sorted(required))
    }

    def _present(node_id: str) -> bool:
        return node_id in existing and (dataset_node_ids is None or node_id in dataset_node_ids)

    unsupported = set()
    for conflict_id, conflict in conflicts.items():
        subject_id = str(conflict["about_id"])
        subject = existing.get(subject_id)
        if (
            not subject
            or not _is_reviewable_entity(subject)
            or (dataset_node_ids is not None and subject_id not in dataset_node_ids)
        ):
            unsupported.add(conflict_id)
            continue
        values = conflict["values"]
        # Only a user explanation (no selected fact) is exempt from the two-value
        # rule: it holds while any fact it covers exists (checked below). A
        # selected-fact choice retires once fewer than two values remain.
        is_user_explanation = conflict.get("resolution_source") == "user" and not conflict.get(
            "selected_fact_id"
        )
        if (
            not is_user_explanation
            and len(values) >= 2
            and sum(_present(value) for value in values) < 2
        ):
            unsupported.add(conflict_id)
    decisions = {
        conflict_id: conflict
        for conflict_id, conflict in conflicts.items()
        if conflict.get("resolution_source") == "user"
    }
    if not unsupported and not decisions:
        return set()
    ctx = PipelineContext(user=user, dataset=dataset)
    scope = await read_entity_facts(
        None,
        entity_ids=sorted(
            {str(conflicts[cid]["about_id"]) for cid in unsupported | decisions.keys()}
        ),
        ctx=ctx,
    )
    forgotten = sorted(
        unsupported
        | {
            conflict_id
            for conflict_id, decision in decisions.items()
            if not is_user_decision_live(decision, scope.facts)
        }
    )
    if forgotten:
        # The same drop a conflict review makes: the node goes, and the marks it left
        # on the remaining facts are cleared.
        await write_conflicts([ConflictsToWrite(scope, dropped_conflict_ids=list(forgotten))], ctx)
        await write_conflicts([ConflictsToFinalize(dropped_conflict_ids=list(forgotten))], ctx)
    return set(forgotten)


async def retire_decisions_after_edit(dataset, user: User) -> set[str]:
    """Retire the decisions an edit left without their facts, and invalidate sessions.

    ``update()``'s chunk-level path drops the facts of the chunks an edit touched and
    extracts the new chunks. A decision whose fact the new extraction does not restore,
    because the text changed or the fact came back under another relationship, would go
    on presenting it as accepted and hiding its competitors. Run inside the dataset's
    lock and database context, after the edit was written: a failed write may only not
    have restored the fact yet. A failed session invalidation fails the update.
    """
    retired = await retire_forgotten_decisions(dataset, user)
    if retired:
        await invalidate_sessions_for_deleted_data(dataset.id, retired, set(), user_id=user.id)
    return retired
