from enum import Enum
from typing import Any
from uuid import UUID

from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.locks import dataset_lock
from cognee.modules.observability import (
    COGNEE_DATASET_NAME,
    COGNEE_FORGET_TARGET,
    COGNEE_RESULT_COUNT,
    MEMORY_OPERATION,
    MEMORY_SYSTEM,
    increment_items_deleted,
    new_span,
    record_operation_duration,
)
from cognee.modules.operations import record_operation
from cognee.shared.logging_utils import get_logger
from cognee.shared.pipeline_names import COGNIFY_PIPELINE_NAME, INDEXING_PIPELINE_NAME

logger = get_logger("forget")


class ForgetTarget(str, Enum):
    """What forget() reports it removed, picked from its arguments (telemetry and tracing)."""

    EVERYTHING = "everything"
    DATA_ITEM_MEMORY_ONLY = "data_item_memory_only"
    DATASET_MEMORY_ONLY = "dataset_memory_only"
    DATA_ITEM = "data_item"
    DATASET = "dataset"
    SEARCH_HISTORY = "search_history"
    UNKNOWN = "unknown"


async def forget(
    *,
    data_id: UUID | None = None,
    dataset: str | None = None,
    dataset_id: UUID | None = None,
    everything: bool = False,
    memory_only: bool = False,
    clean_history: bool = False,
    reason: str | None = None,
    user: Any = None,
) -> dict:
    """Remove data, or only its derived memory, from Cognee in one call.

    The arguments pick the scope: one data item, one dataset, or everything the
    user may delete, and with ``memory_only`` just the graph and vector memory
    so the kept files can be cognified again. Cognee removes what was derived
    from the target with it: graph nodes/edges, vector embeddings, session
    memory that would keep replaying the removed content (best-effort, except
    that ``everything`` raises if its sessions cannot be deleted), and search
    history as described under ``clean_history``.

    A dataset target needs ``delete`` permission, checked before any of its
    data is touched; ``everything`` covers only the datasets the user may
    delete. Dataset-scoped deletes take the same per-dataset lock as
    pipeline runs, so they wait for an in-flight cognify on that dataset in
    the same process rather than racing it; the lock does not reach other
    processes or workers. After ``cognee.serve()`` the call is forwarded to the
    connected instance, which authenticates the request itself (``user`` is not
    sent).

    Usage patterns::

        # Forget a specific data item from a dataset
        await cognee.forget(data_id=data_id, dataset_id=dataset_id)

        # Forget an entire dataset (all data + graph nodes + vector entries)
        await cognee.forget(dataset="scientists")

        # Forget everything the current user owns
        await cognee.forget(everything=True)

        # Forget only memory (graph + vector) for a dataset (keep raw files)
        await cognee.forget(dataset="scientists", memory_only=True)

        # Forget only memory for a single file in a dataset
        await cognee.forget(dataset="scientists", data_id=data_id, memory_only=True)

        # Forget a memory for good and say why: the tombstone travels with every export
        await cognee.forget(data_id=data_id, dataset_id=dataset_id, reason="user_request")

        # Forget one item and the caller's own search history with it
        await cognee.forget(data_id=data_id, dataset_id=dataset_id, clean_history=True)

        # Delete only the caller's own search history, no data
        await cognee.forget(clean_history=True)

    Args:
        data_id: UUID of a specific data item to remove.
            Requires ``dataset`` or ``dataset_id`` to also be set.
        dataset: Dataset name. When set alone, deletes the
            entire dataset. When set with ``data_id``, deletes that item
            from this dataset.
        dataset_id: Dataset UUID. Alternative to ``dataset``.
        everything: If True, delete every dataset the user may delete, and every
            session the user owns or that belongs to one of those datasets.
            Other users' sessions stay: the session cache is shared and is never
            pruned here. Ignores ``data_id``, ``dataset``, and ``dataset_id``.
        memory_only: If True (requires ``dataset`` or ``dataset_id``), delete only memory
            (graph nodes/edges and vector embeddings) and reset pipeline status.
            Raw files and data records are preserved so the dataset can
            be re-cognified with different settings. A search that finds nothing
            afterwards does not mean the data is gone: the document is still
            stored and the next cognify processes it again.
        clean_history: If True, also delete the caller's own search and recall
            history: every ``queries``/``results`` row this user owns, in any
            dataset, the same rows ``DELETE /api/v1/search/history`` removes.
            It runs before the data is deleted and raises if it fails, so the
            forget can be retried. Default False: a document forget keeps
            history, because answers are recorded per dataset, not per
            document. A dataset or everything forget purges the deleted
            datasets' history for every user regardless of this flag. Alone,
            with no target, the call deletes only the history.
        reason: Why a data item is forgotten: ``user_request``, ``legal``,
            ``retention_expiry`` or ``error``. Only with ``data_id`` and without
            ``memory_only``; it is written on the tombstone (see below).
        user: User context. Resolved to default user when None.

    Tombstones:
        A data item that was exported or imported as an Open Memory Protocol
        memory has a revision record. Forgetting it by ``data_id`` first writes
        a tombstone for the whole memory, so no later import brings it back,
        then deletes every data item holding a current revision of it: when an
        import left two conflicting revisions, both go. If the tombstone cannot
        be written nothing is deleted. The tombstone outlives the dataset.
        Forgetting a dataset, everything, or memory only writes no tombstone,
        and neither does ``datasets.delete_data``.

    Returns:
        Dict summarizing the deletion; its keys depend on the mode, and every
        mode reports ``history_cleaned`` (whether the caller's own search
        history was removed). A dataset forget reports ``dataset_id`` and
        ``search_history_removed``; ``everything`` reports ``datasets_removed``,
        ``sessions_removed`` and ``search_history_removed``; ``memory_only`` on a
        dataset reports
        ``data_records_reset``. A data-item forget returns the
        ``datasets.delete_data`` receipt, whose ``status`` is ``"not_found"``
        when nothing existed for the id, so a repeated forget is safe, plus
        ``tombstoned`` (whether a tombstone covers the memory). Removing
        a dataset's last item keeps the empty dataset.

    Raises:
        ValueError: Both ``dataset`` and ``dataset_id`` are given, a required
            dataset is missing, no target is given, ``reason`` is not one of
            the four values, or ``reason`` is given for anything but a data-item
            forget.
        PermissionDeniedError: A dataset UUID is not found or not deletable by
            the user.
        DatasetNotFoundError: A dataset name is not found or not deletable by
            the user (one message for both, so names do not leak).

        A data-item forget can also raise the errors of ``datasets.delete_data``
        (e.g. ``DataDeletionIncompleteError``). After ``cognee.serve()``, every check
        above except passing both ``dataset`` and ``dataset_id`` and the ``reason``
        checks runs on the remote instance, and its failures raise ``RuntimeError``.

    What stays on disk:
        Every mode removes the records and the memory it names; it does not
        scrub the bytes from the storage engines. LanceDB keeps deleted rows in
        its append-only fragments until compaction rewrites them, and it
        rewrites a fragment only once enough of it is deleted, so a small
        delete in a large table can stay on disk indefinitely. The embedded
        graph file has no user-facing compaction. A byte-level erasure
        guarantee needs the engine's own compaction or vacuum, or a new store.
    """
    from cognee import __version__ as cognee_version
    from cognee.shared.utils import send_telemetry

    dataset_ref = dataset_id or dataset

    if dataset and dataset_id:
        raise ValueError("Provide either dataset or dataset_id, not both.")

    if reason is not None:
        from cognee.modules.memory_revisions.record_forget import validate_forget_reason

        validate_forget_reason(reason)
        if everything or memory_only or data_id is None:
            raise ValueError("reason applies only to forgetting a data item (data_id).")

    if everything:
        target = ForgetTarget.EVERYTHING
    elif memory_only and data_id:
        target = ForgetTarget.DATA_ITEM_MEMORY_ONLY
    elif memory_only and dataset_ref:
        target = ForgetTarget.DATASET_MEMORY_ONLY
    elif data_id:
        target = ForgetTarget.DATA_ITEM
    elif dataset_ref:
        target = ForgetTarget.DATASET
    elif clean_history:
        target = ForgetTarget.SEARCH_HISTORY
    else:
        target = ForgetTarget.UNKNOWN

    send_telemetry(
        "cognee.forget",
        user if user and hasattr(user, "id") else "sdk",
        additional_properties={
            "target": target.value,
            "dataset_name": dataset or "",
            "dataset_id": str(dataset_id) if dataset_id else "",
            "data_id": str(data_id) if data_id else "",
            "cognee_version": cognee_version,
        },
    )

    import time as _time

    _forget_start_ns = _time.monotonic_ns()

    with new_span("memory.delete") as span:
        span.set_attribute(MEMORY_SYSTEM, "cognee")
        span.set_attribute(MEMORY_OPERATION, "delete")
        span.set_attribute(COGNEE_FORGET_TARGET, target.value)
        if dataset_ref:
            span.set_attribute(COGNEE_DATASET_NAME, str(dataset_ref))

        from cognee.api.v1.serve.state import get_remote_client

        client = get_remote_client()
        if client is not None:
            result = await client.forget(
                data_id=data_id,
                dataset=dataset,
                dataset_id=dataset_id,
                everything=everything,
                memory_only=memory_only,
                clean_history=clean_history,
                reason=reason,
            )
            span.set_attribute(
                COGNEE_RESULT_COUNT,
                result.get("datasets_removed", 0) if isinstance(result, dict) else 0,
            )
            return result

        async with record_operation("forget", user=user) as operation_context:
            # In case there is no database, forget will fail when getting a user
            from cognee.low_level import setup
            from cognee.modules.users.methods import get_default_user

            await setup()

            if user is None:
                user = await get_default_user()
            operation_context.set_user(user)

            # Validate the target before any side effect.
            if dataset_ref is None and not everything:
                if memory_only:
                    raise ValueError("memory_only requires dataset or dataset_id.")
                if data_id is not None:
                    raise ValueError("data_id requires dataset or dataset_id.")
                if not clean_history:
                    raise ValueError(
                        "Specify dataset, dataset_id, data_id+dataset, everything=True, "
                        "or clean_history=True."
                    )

            # Before any data is deleted and not caught, like the dataset purges:
            # if it fails nothing is gone yet and the forget can be retried.
            # `everything` removes the caller's history itself (_forget_everything).
            if clean_history and not everything:
                from cognee.modules.search.operations import delete_user_search_history

                removed = await delete_user_search_history(user.id)
                logger.info(
                    "forget: cleaned search history for user=%s (%d queries, %d results)",
                    user.id,
                    removed["queries_deleted"],
                    removed["results_deleted"],
                )
                if dataset_ref is None:
                    # clean_history alone: the history was the whole request.
                    return {"history_cleaned": True, "status": "success"}

            # `everything` deletes across all datasets; the per-dataset DB context is
            # established per-dataset inside datasets.delete_all -> empty_dataset, so we
            # must NOT enter a single-dataset context here (dataset_ref is None, which
            # would try to create a dataset_database row for a non-existent dataset).
            if everything:
                result = await _forget_everything(user)
                _removed = result.get("datasets_removed", 0)
                span.set_attribute(COGNEE_RESULT_COUNT, _removed)
                _duration_ms = (_time.monotonic_ns() - _forget_start_ns) / 1_000_000
                _attrs = {"memory.system": "cognee", "memory.operation": "delete"}
                record_operation_duration(_duration_ms, _attrs)
                increment_items_deleted(_removed, _attrs)
                return result

            # All remaining operations are scoped to a single dataset.
            # Authorize before any dataset database context is entered: context
            # entry provisions per-dataset database registry rows, a write that
            # must never happen for a caller without delete permission (an
            # unauthorized caller used to surface as a UniqueViolation 500 — or,
            # for an unprovisioned dataset, actually created rows).
            resolved_dataset_id = await _resolve_dataset_id(dataset_ref, user)
            operation_context.set_dataset(resolved_dataset_id)

            # No database context here: each path below establishes it AFTER
            # acquiring the per-dataset lock (the memory helpers directly, the
            # others via datasets.delete_data/empty_dataset). Entering it first
            # would hold a dataset-queue slot while waiting on the lock —
            # the SDK-483 order inversion (canonical: dataset lock -> queue slot).
            if memory_only and data_id is not None:
                result = await _forget_data_memory(data_id, dataset_ref, user)
            elif memory_only:
                result = await _forget_dataset_memory(dataset_ref, user)
            elif data_id is not None:
                result = await _forget_data_item(data_id, dataset_ref, user, reason)
            else:
                result = await _forget_dataset(dataset_ref, user)
            result["history_cleaned"] = clean_history
            return result


async def _forget_everything(user: Any) -> dict:
    """Delete every dataset the user may delete, and the sessions that go with it.

    Cleanup scope:
    - Relational DB (datasets, data records): yes
    - Graph DB (nodes, edges): yes
    - Vector DB (embeddings): yes
    - dlt staging of each deleted dataset: yes (see ``_forget_dataset``)
    - Sessions: the same rule as datasets. Every session the user owns, plus
      every session attributed to a dataset the user may delete, whoever ran
      it, goes entirely (cache content, Q&A vectors, dashboard and usage
      rows, via ``delete_sessions``). The user's own sessions are read from
      the cache as well as from ``session_records``, whose rows are written
      best-effort; another user's session is found only through its row,
      since its dataset attribution lives there. Other users' sessions on
      datasets the user cannot delete, the cache's shared key/value rows
      (locks) and the usage logs are never touched: the cache is shared by
      every user and is never pruned here.
    - Search history (queries/results rows): yes — every user's rows on each
      deleted dataset, shared ones included (inside datasets.empty_dataset),
      plus every row this user owns, including rows saved without a dataset
      (before cognee 1.5.0, or a search over several datasets with backend
      access control off). Other users' rows without a dataset stay
    """
    from cognee.api.v1.datasets.datasets import datasets
    from cognee.infrastructure.session.get_session_manager import get_session_manager
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.search.operations import delete_user_search_history
    from cognee.modules.session_lifecycle import (
        list_sessions_for_datasets,
        list_sessions_for_user,
    )
    from cognee.modules.session_lifecycle.delete_session import delete_sessions

    # The datasets delete_all removes: the ones the user may delete, not
    # every one they can read.
    deletable_datasets = await get_authorized_existing_datasets([], "delete", user)
    count = len(deletable_datasets)

    # Resolve the sessions before anything is deleted; nothing to list
    # without session memory (CACHING=false).
    session_manager = get_session_manager()
    session_pairs: list[tuple[UUID, str]] = []
    if session_manager.is_available:
        session_pairs.extend(await list_sessions_for_user(user.id))
        session_pairs.extend(
            (user.id, session_id)
            for session_id in await session_manager.list_session_ids(user_id=str(user.id))
        )
        session_pairs.extend(
            await list_sessions_for_datasets([dataset.id for dataset in deletable_datasets])
        )
        session_pairs = list(dict.fromkeys(session_pairs))

    # Before the data, and not caught, as in empty_dataset: if it fails,
    # nothing is deleted yet and the forget can be retried.
    removed = await delete_user_search_history(user.id)
    if removed["queries_deleted"] or removed["results_deleted"]:
        logger.info(
            "forget: removed %d search history queries and %d results for user=%s",
            removed["queries_deleted"],
            removed["results_deleted"],
            user.id,
        )

    # Also before the data, and not caught: the dataset half of the session
    # rule finds its sessions only while the datasets exist, so a failure here
    # must leave them in place for the retry. The deletable datasets' stores
    # are not detagged: delete_all drops them, Q&A vectors included.
    sessions_removed = (
        await delete_sessions(
            session_pairs,
            datasets_being_deleted=[dataset.id for dataset in deletable_datasets],
        )
        if session_pairs
        else 0
    )

    await datasets.delete_all(user=user)

    logger.info(
        "forget: deleted all data for user=%s (%d datasets, %d sessions)",
        user.id,
        count,
        sessions_removed,
    )
    return {
        "datasets_removed": count,
        "sessions_removed": sessions_removed,
        "search_history_removed": True,
        "history_cleaned": True,
        "status": "success",
    }


async def _forget_dataset(dataset_ref: str | UUID, user: Any) -> dict:
    """Delete an entire dataset by name or UUID.

    Cleanup scope:
    - Relational DB (datasets, data records): yes
    - Graph DB (nodes, edges): yes
    - Vector DB (embeddings): yes
    - dlt staging (the staged rows, sync cursors and pipeline directories of the
      CSV, database and connector sources that filled the dataset): yes, inside
      ``delete_dataset``
    - Session cache: yes — sessions attributed to the dataset (via
      session_records.dataset_id or the per-dataset default session id)
      are deleted inside datasets.empty_dataset (non-fatal, best-effort)
    - Search history: yes, every user's rows recorded for this dataset, inside
      datasets.empty_dataset — the dataset is gone for everyone it was shared
      with. Rows saved without a dataset stay (see _forget_everything)
    """
    from cognee.api.v1.datasets.datasets import datasets

    dataset_id = await _resolve_dataset_id(dataset_ref, user)

    await datasets.empty_dataset(dataset_id, user=user)

    logger.info("forget: deleted dataset=%s for user=%s", dataset_id, user.id)
    return {
        "dataset_id": str(dataset_id),
        "search_history_removed": True,
        "status": "success",
    }


async def _tombstone_memory(
    dataset_id: UUID, data_id: UUID, user: Any, reason: str | None
) -> list[UUID] | None:
    """Write the tombstone of the memory ``data_id`` holds, before anything is deleted.

    Returns the ids of the Data rows holding the memory's content, or ``None``
    when the item has no revision record and so leaves no tombstone.
    """
    from cognee.modules.data.methods import get_data
    from cognee.modules.memory_revisions.record_forget import record_forget

    # The revision record names the resolved id; a legacy id resolves to it.
    # No row at all is a forget repeated after its erasure was interrupted.
    data = await get_data(user.id, data_id, dataset_id, verify_owner=False)
    forgotten = await record_forget(
        dataset_id, data.id if data is not None else data_id, forgotten_by=user, reason=reason
    )
    return None if forgotten is None else forgotten.data_ids


async def _forget_data_item(
    data_id: UUID, dataset_ref: str | UUID, user: Any, reason: str | None = None
) -> dict:
    """Delete a single data item from a dataset.

    An item that holds a revision of an OMP memory is forgotten as that
    memory: its tombstone is written first, then every Data row holding the
    memory's content is deleted, the conflicting heads with it.

    Dataset search history is NOT purged here: rows are attributed to a
    dataset, not to a document, so the only purge available would drop every
    user's history for the whole dataset because one file went. Answers that
    quoted this document's chunks therefore stay until ``forget(dataset=...)``
    or ``forget(everything=True)``; the result says so with
    ``search_history_removed: False``. The caller's own rows go when the
    forget is called with ``clean_history=True`` (handled in ``forget``).
    """
    from cognee.api.v1.datasets.datasets import datasets

    dataset_id = await _resolve_dataset_id(dataset_ref, user)

    memory_data_ids = await _tombstone_memory(dataset_id, data_id, user, reason)

    receipt = await datasets.delete_data(
        dataset_id=dataset_id,
        data_id=data_id,
        user=user,
        delete_dataset_if_empty=False,
    )

    if memory_data_ids is not None:
        from cognee.modules.memory_revisions.erasure import confirm_erased

        # The receipt names the resolved id of the item just deleted; the
        # other rows are the memory's other heads.
        for other_data_id in memory_data_ids:
            if str(other_data_id) != receipt["data_id"]:
                await datasets.delete_data(
                    dataset_id=dataset_id,
                    data_id=other_data_id,
                    user=user,
                    delete_dataset_if_empty=False,
                )
        await confirm_erased(dataset_id, memory_data_ids)

    if receipt["status"] == "not_found":
        # Nothing existed for the id (wrong id, or already deleted): say so, so
        # the log never reads as a deletion that did not happen.
        logger.info(
            "forget: nothing to delete for data_id=%s in dataset=%s for user=%s (not found)",
            data_id,
            dataset_id,
            user.id,
        )
    else:
        logger.info(
            "forget: deleted data_id=%s from dataset=%s for user=%s",
            data_id,
            dataset_id,
            user.id,
        )
    # The receipt keeps its own status, dataset_id and data_id — the latter the
    # *resolved* id, which differs from the input when a legacy id was passed, so
    # it must not be overwritten with the caller's value. Dataset search history
    # is never purged for one item (see the docstring).
    return {
        **receipt,
        "search_history_removed": False,
        "tombstoned": memory_data_ids is not None,
    }


async def _forget_dataset_memory(dataset_ref: str | UUID, user: Any) -> dict:
    """Delete only memory (graph + vector) for a dataset, preserving raw files.

    This allows re-cognifying the dataset with different settings
    (e.g. a new custom prompt or graph model).

    Cleanup scope:
    - Graph DB (nodes, edges): yes
    - Vector DB (embeddings): yes
    - Session cache: yes — attributed sessions are deleted; QAs in
      dataset-unattributed sessions that used the removed graph ids are
      removed (non-fatal, best-effort)
    - Pipeline status: reset (so cognify re-processes all data)
    - Relational DB (dataset, data records): preserved
    - Raw files: preserved
    """
    from sqlalchemy import select
    from sqlalchemy.orm import attributes as orm_attributes

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data
    from cognee.modules.graph.methods.delete_dataset_nodes_and_edges import (
        delete_dataset_nodes_and_edges,
    )

    dataset_id = await _resolve_dataset_id(dataset_ref, user)

    # Same per-dataset lock as pipeline runs: wait for any in-flight pipeline
    # on this dataset and exclude concurrent deletes. The database context comes
    # AFTER the lock — canonical order (dataset lock -> queue slot), SDK-483.
    async with (
        dataset_lock(dataset_id),
        set_database_global_context_variables(dataset_id, user.id),
    ):
        # 0. The routing rows mirrored the index this dataset is about to lose.
        # They live in the default store, which can be unreachable, so they go
        # before the irreversible step: a failure here leaves the memory in
        # place and the forget can be retried, instead of deleted memory whose
        # summary text survives in the routing collection.
        from cognee.modules.search.dataset_routing import remove_dataset_routes

        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:
            data_ids = [
                record.id
                for record in (
                    await session.execute(select(Data).where(Data.dataset_id == dataset_id))
                )
                .scalars()
                .all()
            ]
        await remove_dataset_routes(dataset_id, data_ids)

        # 1. Delete graph nodes/edges and vector embeddings
        deleted_elements = await delete_dataset_nodes_and_edges(dataset_id, user.id)

        # 1b. Drop sessions attributed to this dataset, then remove tagged
        # QAs from dataset-unattributed sessions (non-fatal).
        try:
            from cognee.modules.session_lifecycle.invalidate_sessions import (
                invalidate_sessions_for_dataset,
                invalidate_sessions_for_deleted_data,
            )

            await invalidate_sessions_for_dataset(dataset_id)
            await invalidate_sessions_for_deleted_data(
                dataset_id,
                deleted_elements.node_ids,
                deleted_elements.edge_ids,
                user_id=user.id,
            )
        except Exception as error:
            logger.warning(
                "forget: session invalidation failed for dataset %s (non-fatal): %s",
                dataset_id,
                error,
                exc_info=True,
            )

        # 1c. The edges are gone, so the evidence rows describing them are stale;
        # the Data rows stay, so a row left here would be cited by conflict review.
        # A failure fails the forget, which can be retried.
        from cognee.modules.provenance.edge_evidence import delete_edge_evidence

        await delete_edge_evidence(dataset_id)

        # 2. Reset pipeline_status on all data records in this dataset
        async with db_engine.get_async_session() as session:
            data_records = (
                (await session.execute(select(Data).where(Data.dataset_id == dataset_id)))
                .scalars()
                .all()
            )

            dataset_id_str = str(dataset_id)
            for data_record in data_records:
                if not data_record.pipeline_status:
                    continue
                updated = False
                for pipeline_name in list(data_record.pipeline_status.keys()):
                    if dataset_id_str in data_record.pipeline_status[pipeline_name]:
                        del data_record.pipeline_status[pipeline_name][dataset_id_str]
                        updated = True
                if updated:
                    orm_attributes.flag_modified(data_record, "pipeline_status")

            await session.commit()

    logger.info(
        "forget: cleared memory for dataset=%s, user=%s (%d data records reset)",
        dataset_id,
        user.id,
        len(data_records),
    )
    return {
        "dataset_id": str(dataset_id),
        "data_records_reset": len(data_records),
        "status": "success",
    }


async def delete_data_memory(dataset_id: UUID, data_id: UUID, user: Any):
    """Delete the memory one data item wrote in a dataset: its graph nodes and edges,
    vector embeddings, edge evidence, routing rows and index bucket. The row, its raw
    file and its pipeline status stay.

    Holds the dataset's lock (re-entrant) and database context. Checks the user's
    ``delete`` permission before anything is removed, since callers such as
    ``judge_stored_lessons`` hold only ``write``. Returns the deleted graph elements
    (``node_ids``, ``edge_ids``).
    """
    from cognee.modules.data.methods.get_authorized_dataset import get_authorized_dataset
    from cognee.modules.graph.methods.delete_data_nodes_and_edges import (
        delete_data_nodes_and_edges,
    )
    from cognee.modules.provenance.edge_evidence import delete_edge_evidence
    from cognee.modules.search.dataset_routing import remove_dataset_routes
    from cognee.tasks.memify.global_context_index import (
        rebuild_document_index_root,
        remove_document_index,
    )

    async with (
        dataset_lock(dataset_id),
        set_database_global_context_variables(dataset_id, user.id),
    ):
        # Before the routing rows and the evidence: the graph delete below checks it
        # too, but only after those are gone.
        await get_authorized_dataset(user, dataset_id, "delete")

        # The routing rows that mirrored the item's bucket and the dataset's root
        # (its text names the item) go first: they live in the default store, which
        # can be unreachable, and a failure there must leave the memory in place
        # for a retry.
        await remove_dataset_routes(dataset_id, [data_id])

        # The item's edge evidence goes before its edges: a failure here leaves the
        # graph in place, so a retry still finds the elements whose sessions it
        # invalidates. Evidence gone first only hides facts from review until then.
        await delete_edge_evidence(dataset_id, data_id)

        deleted_elements = await delete_data_nodes_and_edges(dataset_id, data_id, user.id)

        # The index: the item's bucket and the dataset's root, which names the
        # item, go by their derived ids (the memory delete above does not reach
        # them). The root is then written again from what remains, so broad
        # queries keep routing to the dataset; a failure there leaves it to the
        # next improve. A dataset that had no index gets none.
        if await remove_document_index(dataset_id, [data_id]):
            await rebuild_document_index_root(dataset_id, user)
    return deleted_elements


async def reset_memory_status(dataset_id: UUID, data_id: UUID) -> None:
    """Clear a data item's indexing and cognify status in a dataset, so the next
    cognify of the dataset processes it again. Its add status stays."""
    from sqlalchemy import select
    from sqlalchemy.orm import attributes as orm_attributes

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.data.models import Data

    async with get_relational_engine().get_async_session() as session:
        data_record = (
            (await session.execute(select(Data).where(Data.id == data_id))).scalars().first()
        )
        if not data_record or not data_record.pipeline_status:
            return
        dataset_id_str = str(dataset_id)
        updated = False
        # The indexing stamp goes too: a kept one would skip the document's early
        # indexing.
        for pipeline_name in (INDEXING_PIPELINE_NAME, COGNIFY_PIPELINE_NAME):
            if dataset_id_str in data_record.pipeline_status.get(pipeline_name, {}):
                del data_record.pipeline_status[pipeline_name][dataset_id_str]
                updated = True
        if updated:
            orm_attributes.flag_modified(data_record, "pipeline_status")
        await session.commit()


async def _forget_data_memory(data_id: UUID, dataset_ref: str | UUID, user: Any) -> dict:
    """Delete only memory (graph + vector) for a single data item, preserving the raw file.

    This allows re-cognifying a specific file with different settings
    without affecting the rest of the dataset.

    Cleanup scope:
    - Graph DB (nodes, edges for this data item): yes
    - Vector DB (embeddings for this data item): yes
    - Session cache: targeted — session entries whose answers used the
      deleted graph elements are removed (non-fatal, best-effort)
    - Pipeline status (for this data item): reset for cognify only
    - Relational DB (data record): preserved
    - Raw file: preserved
    - Search history: untouched — the document stays, and history is
      attributed per dataset, not per document (see _forget_data_item)
    """
    dataset_id = await _resolve_dataset_id(dataset_ref, user)

    # Same per-dataset lock as pipeline runs: wait for any in-flight pipeline
    # on this dataset and exclude concurrent deletes. The database context comes
    # AFTER the lock — canonical order (dataset lock -> queue slot), SDK-483.
    async with (
        dataset_lock(dataset_id),
        set_database_global_context_variables(dataset_id, user.id),
    ):
        deleted_elements = await delete_data_memory(dataset_id, data_id, user)

        # Retire conflict notes this delete left without support, as a full
        # delete does. Not best-effort: a kept note would go on asserting a
        # dispute the remaining data no longer supports.
        from cognee.modules.conflicts.methods import retire_forgotten_decisions
        from cognee.modules.data.methods.get_authorized_dataset import (
            get_authorized_dataset,
        )

        dataset = await get_authorized_dataset(user, dataset_ref, "delete")
        retired_conflicts = await retire_forgotten_decisions(dataset, user)

        # Remove session entries whose answers used the deleted graph elements,
        # so completions stop asserting the removed content (non-fatal).
        try:
            from cognee.modules.session_lifecycle.invalidate_sessions import (
                invalidate_sessions_for_deleted_data,
            )

            await invalidate_sessions_for_deleted_data(
                dataset_id,
                deleted_elements.node_ids | retired_conflicts,
                deleted_elements.edge_ids,
                user_id=user.id,
            )
        except Exception as error:
            logger.warning(
                "forget: session invalidation failed for data %s in dataset %s (non-fatal): %s",
                data_id,
                dataset_id,
                error,
                exc_info=True,
            )

        await reset_memory_status(dataset_id, data_id)

    logger.info(
        "forget: cleared memory for data_id=%s in dataset=%s, user=%s",
        data_id,
        dataset_id,
        user.id,
    )
    return {
        "data_id": str(data_id),
        "dataset_id": str(dataset_id),
        "status": "success",
    }


async def _resolve_dataset_id(dataset_ref: str | UUID, user: Any) -> UUID:
    """Resolve a dataset name or UUID to a UUID, with permission check."""
    if isinstance(dataset_ref, UUID):
        from cognee.modules.data.methods.get_authorized_dataset import get_authorized_dataset

        dataset = await get_authorized_dataset(user, dataset_ref, "delete")
        if not dataset:
            raise ValueError(f"Dataset {dataset_ref} not found or not accessible.")
        return dataset.id

    from cognee.modules.data.exceptions import DatasetNotFoundError
    from cognee.modules.data.methods import get_authorized_dataset_by_name

    dataset = await get_authorized_dataset_by_name(dataset_ref, user, "delete")
    if dataset is None:
        # Same message for missing and unauthorized: the name lookup returns None
        # for both, and distinguishing them would leak which dataset names exist.
        raise DatasetNotFoundError(message=f"Dataset '{dataset_ref}' not found or not accessible.")
    return dataset.id
