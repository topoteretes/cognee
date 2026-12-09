"""SDK entry point: read one memory by its identifier (OMP ``lookup``, RUNTIME.md 4.3)."""

from typing import Any
from uuid import UUID

from cognee.modules.observability import new_span

NOT_FOUND = {"error": "not_found"}
UNAVAILABLE = {"error": "unavailable"}


async def lookup(
    identifier: str,
    rev: str | None = None,
    origin: str | None = None,
    *,
    datasets: list[str] | list[UUID] | None = None,
    user=None,
) -> dict[str, Any]:
    """Return exactly one memory: no ranking, no substitution, no following of links.

    A memory is one data item of a dataset, named by the ``identifier`` and
    ``rev`` an export gives it (``cognee.export(format="cogx")``) or it was
    imported with. The datasets the caller may read are searched.

    Args:
        identifier: The memory's identifier.
        rev: The revision to read. Absent: the current head, one entry per
            head when the memory has several.
        origin: The origin the identifier belongs to. Absent: this store's own.
        datasets: Look only in these datasets (names or ids).
        user: User context; defaults to the default user.

    Returns:
        ``{"results": [{"memory": {...}, "conflict": "<id>"?}, ...]}``, the
        memory in the protocol's runtime shape: never ``scope``, ``access`` or
        ``checksum``. ``conflict`` is present on each head of a memory with
        several. Otherwise one of:

        - ``{"error": "not_found"}``: unknown, forgotten, held only in a
          dataset the caller may not read, or a revision whose content is no
          longer kept (Cognee keeps the content of heads only). These cases
          cannot be told apart.
        - ``{"error": "unavailable"}``: held, but its body is still being
          stored by a running import; the caller may retry.

    Before reading, local edits of the memory become revisions, so the ``rev``
    returned names the content returned; that writes to the revision store.

    Example::

        answer = await cognee.lookup("9b2e7c14-3f6a-4d1e-8a5b-2c7f9e0d4b31")
        for entry in answer.get("results", []):
            print(entry["memory"]["rev"], entry["memory"]["body"])
    """
    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.memory_revisions.get_store_origin import get_store_origin
    from cognee.modules.memory_revisions.queries import list_memory_revisions
    from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions
    from cognee.modules.migration.export import content_rows, read_body, revision_fields
    from cognee.modules.users.exceptions import PermissionDeniedError
    from cognee.modules.users.methods import get_default_user

    with new_span("cognee.api.lookup"):
        if user is None:
            user = await get_default_user()
        try:
            readable = await get_authorized_existing_datasets(datasets, "read", user)
        except PermissionDeniedError:  # a dataset named in ``datasets`` is not readable
            return NOT_FOUND
        if not readable:
            return NOT_FOUND
        dataset_ids = [dataset.id for dataset in readable]
        store_origin = await get_store_origin()
        origin = origin or store_origin

        holding = {
            revision.dataset_id
            for revision in await list_memory_revisions(dataset_ids, origin, identifier)
        }
        for dataset_id in holding:
            await sync_local_revisions(dataset_id, [identifier])
        revisions = await list_memory_revisions(list(holding), origin, identifier)

        results: dict[str, dict[str, Any]] = {}
        unavailable = False
        for dataset_id in holding:
            held = [revision for revision in revisions if revision.dataset_id == dataset_id]
            # Only a head holds content: a superseded revision's was erased
            # with its Data row, an emptied one's by a tombstone.
            wanted = [
                revision
                for revision in held
                if revision.is_head
                and not revision.emptied
                and (rev is None or revision.rev == rev)
                and revision.rev not in results
            ]
            unavailable = unavailable or any(not revision.landed for revision in wanted)
            wanted = [revision for revision in wanted if revision.landed]
            if not wanted:
                continue
            data_rows = await content_rows(dataset_id, [revision.data_id for revision in wanted])
            lineage = {revision.rev: (revision.parents, revision.ancestors) for revision in held}
            for revision in wanted:
                data_row = data_rows.get(revision.data_id)
                if data_row is None:  # deleted locally since the sync
                    continue
                body = await read_body(
                    data_row.raw_data_location
                    if revision.imported_at is None
                    else data_row.original_data_location
                )
                entry = {"memory": revision_fields(revision, data_row, body, store_origin, lineage)}
                if revision.conflict_id is not None:
                    entry["conflict"] = revision.conflict_id
                results[revision.rev] = entry

        if results:
            return {"results": list(results.values())}
        return UNAVAILABLE if unavailable else NOT_FOUND
