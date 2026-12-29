"""Orchestrate importing a MemorySource into Cognee.

Called by ``cognee.remember()`` when it receives a :class:`MemorySource`.
Heavy Cognee imports happen lazily inside the function to avoid import cycles
(remember -> migration -> remember).

Every source takes one path, :func:`_import`:

- its **content** is a stream of Open Memory Protocol memories
  (``source.memories()``; an adapter's records are mapped by
  :func:`cognee.modules.migration.loader.memory_from_record`), and each one
  goes through the receiving rule of the revision store before its body is
  stored with ``add()``;
- its **graph records** (entities, facts, raw nodes) are streamed into the
  graph by one pipeline task, in two passes with bounded memory
  (:func:`stream_graph_from_source`), or rendered as text for ``re-derive``.
"""

import asyncio
import shutil
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.modules.data.constants import DEFAULT_DATASET_NAME
from cognee.modules.migration.cogx import COGXRecord
from cognee.modules.migration.loader import (
    GraphAttribution,
    data_item_from_memory,
    digest_memories,
    stream_graph_from_source,
)
from cognee.modules.migration.omp import OMPMemory, OMPTombstone, claimed_principals
from cognee.modules.migration.omp_bundle import MEMORIES_KIND, InvalidRecord
from cognee.modules.migration.receipt import ImportReceipt, RecordOutcome
from cognee.modules.migration.sources.base import IMPORT_MODES, MemorySource
from cognee.modules.migration.sources.omp import OMPSource
from cognee.shared.canonical_json import unsafe_integers_as_strings
from cognee.shared.logging_utils import get_logger
from cognee.tasks.ingestion.data_item import DataItem

if TYPE_CHECKING:
    from cognee.api.v1.remember.remember import RememberResult

logger = get_logger("migration.import")

# Data items are stored in chunks of this size in the streaming path so raw
# content never fully materializes in memory.
DATA_ITEMS_PER_ADD = 200

_GRAPH_RECORD_KINDS = ("entity", "fact", "raw_node")


def _source_label(source: MemorySource) -> str:
    """A loggable identifier for a source. Sources can carry archive data
    (including credentials in the social layer), so their attribute values
    must never reach the logs — the class name identifies the system instead."""
    return type(source).__name__


def _mode_label(source: MemorySource) -> str:
    """The static IMPORT_MODES copy of the source's (validated) mode, so the
    logged string never derives from the source object itself."""
    return IMPORT_MODES[IMPORT_MODES.index(source.mode)]


async def _ensure_user(user_payload: dict[str, Any]):
    """Create-or-match a user by email, transferring credentials on creation.

    An existing target user is returned untouched — their credentials are
    never clobbered by an import. A missing user is created and then given
    the archived credentials (hashed password + account flags) directly, so
    restored accounts authenticate with their original passwords.
    """
    import secrets

    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.users.methods import create_user, get_user_by_email
    from cognee.modules.users.models import User

    existing = await get_user_by_email(user_payload["email"])
    if existing is not None:
        return existing

    created = await create_user(user_payload["email"], secrets.token_urlsafe(32))
    db_engine = get_relational_engine()
    async with db_engine.get_async_session() as session:
        record = await session.get(User, created.id)
        record.hashed_password = user_payload["hashed_password"]
        record.is_active = user_payload.get("is_active", True)
        record.is_superuser = user_payload.get("is_superuser", False)
        record.is_verified = user_payload.get("is_verified", False)
        await session.commit()
    # CALLERS MUST GATE: this writes hashed_password and is_superuser straight from
    # the archive. Both current callers go through _require_social_layer_superuser.
    # The payload carries credentials (hashed password, email) — log nothing from it.
    logger.info("Restored a user account from the archive social layer.")
    return created


async def _resolve_import_user(source: MemorySource, user):
    """The identity the import runs as.

    Archives carrying a social layer import AS the archived dataset OWNER
    (created/matched by email first): per-dataset databases derive their
    physical location from the owner id, so ownership must be right BEFORE
    the rows land — it cannot be reassigned afterwards. All other imports
    run as the caller's user, exactly as before.

    Processing a social layer requires a SUPERUSER importer: the archive
    supplies emails, password hashes, and account flags verbatim, so an
    unprivileged importer could otherwise mint arbitrary accounts (including
    superusers) with credentials of their choosing — both via the SDK and via
    the /v1/remember archive-upload endpoint.
    """
    social_layer = getattr(source, "social_layer", None)
    if not social_layer:
        return user

    # Gate on the social layer EXISTING, not on it carrying an "owner". Both
    # consumers of the layer create accounts through _ensure_user, and checking
    # owner_payload first let an archive whose permissions.json carried "grants"
    # but no "owner" return here before the check ever ran.
    await _require_social_layer_superuser(user)

    owner_payload = social_layer.get("owner")
    if owner_payload is None:
        # Nothing to reassign ownership to; the import runs as the caller, and the
        # grants are replayed later by _apply_social_grants under the same gate.
        return user
    return await _ensure_user(owner_payload)


async def _require_social_layer_superuser(user):
    """Resolve the importing identity and require it to be a superuser.

    The archive supplies emails, password hashes and account flags verbatim, and
    every path that consumes a social layer mints accounts through ``_ensure_user``,
    which writes ``hashed_password`` and ``is_superuser`` straight from the payload.
    So this must gate the layer as a whole: gating only the owner-restore path left
    the grant-replay path reachable by any caller, which is privilege escalation to
    superuser with an attacker-chosen password hash.

    Returns the resolved importer so callers do not resolve the default user twice.
    """
    importer = user
    if importer is None:
        from cognee.modules.users.methods import get_default_user

        importer = await get_default_user()
    if not importer.is_superuser:
        from cognee.modules.users.exceptions.exceptions import PermissionDeniedError

        raise PermissionDeniedError(
            message="Importing an archive that carries a social layer (permissions.json) "
            "requires a superuser: it restores user accounts and credentials."
        )
    return importer


async def _apply_social_grants(source: MemorySource, dataset_name: str, owner, importer) -> None:
    """Re-apply the archive's ACL grants onto the freshly imported dataset.

    Users are created/matched by email (credentials transfer on creation);
    ``give_permission_on_dataset`` deduplicates existing ACL rows, so
    re-importing is idempotent. The importing user additionally keeps read
    access — they held the archive bytes, and this prevents silent lockout
    when restoring someone else's dataset.
    """
    social_layer = getattr(source, "social_layer", None)
    if not social_layer:
        return

    # Re-asserted here rather than trusted from the caller: this function creates
    # accounts through _ensure_user independently of the owner-restore path, and it
    # is reached from import_source() on any truthy social layer.
    importer = await _require_social_layer_superuser(importer)

    from cognee.modules.data.methods import get_authorized_existing_datasets
    from cognee.modules.users.permissions.methods import give_permission_on_dataset

    datasets = await get_authorized_existing_datasets([dataset_name], "read", owner)
    if not datasets:
        logger.warning(
            "No dataset %r found after import; cannot restore its social layer.", dataset_name
        )
        return
    dataset_id = datasets[0].id

    for grant in social_layer.get("grants", []):
        principal = await _ensure_user(grant["user"])
        for permission_name in grant.get("permissions", []):
            await give_permission_on_dataset(principal, dataset_id, permission_name)

    if importer.id != owner.id:
        await give_permission_on_dataset(importer, dataset_id, "read")


def _revision_to_stamp(
    archive_revision: str | None,
    stored_revision: str | None,
    ordered_revisions: list[str],
) -> str | None:
    """The revision the imported store should be re-stamped at, or None.

    Stamps only BACKWARD — when the archive's revision is strictly behind the
    store's current stamp — so the next migration run replays exactly
    archive -> head over the imported rows (idempotent over already-current
    data). Never forward: stamping ahead would mark the store's own data as
    migrated when it is not. Unknown revisions (either side written by newer
    code) and an unstamped store (None = base, already minimal) leave the
    stamp untouched.
    """
    if archive_revision is None or stored_revision is None:
        return None
    if archive_revision not in ordered_revisions or stored_revision not in ordered_revisions:
        return None
    if ordered_revisions.index(archive_revision) < ordered_revisions.index(stored_revision):
        return archive_revision
    return None


async def _restamp_to_source_revision(source: MemorySource, dataset_name: str, user) -> None:
    """Align the target's migration stamp with a cognee-origin archive.

    Preserve/hybrid imports write the archive's raw nodes with their
    source-store ids, so the target must not claim a newer data-migration
    revision than the exported data actually has. When the archive carries a
    revision behind the target's stamp, re-stamp backward; the next migration
    gate then replays revision -> head over the imported data. External
    sources carry no revision (their records are written entirely by
    current-code pipelines) and are skipped, as are re-derive imports (no raw
    nodes land).
    """
    archive_revision = getattr(source, "migration_revision", None)
    if archive_revision is None or source.mode == "re-derive":
        return

    from cognee.context_global_variables import backend_access_control_enabled
    from cognee.infrastructure.databases.relational import get_relational_engine
    from cognee.modules.migrations.migration import order_migrations
    from cognee.modules.migrations.registry import MIGRATIONS
    from cognee.modules.migrations.runner import stamp_revisions

    ordered_revisions = [migration.revision for migration in order_migrations(MIGRATIONS)]
    if archive_revision not in ordered_revisions:
        logger.warning(
            "Archive migration revision is unknown to this chain — the archive was "
            "exported by newer code; leaving the store's migration stamp unchanged."
        )
        return

    db_engine = get_relational_engine()
    if backend_access_control_enabled():
        from cognee.modules.data.methods import get_authorized_existing_datasets
        from cognee.modules.users.methods import get_default_user
        from cognee.modules.users.models import DatasetDatabase

        if user is None:
            user = await get_default_user()
        datasets = await get_authorized_existing_datasets([dataset_name], "read", user)
        if not datasets:
            logger.warning(
                "No dataset %r found after import; cannot align its migration stamp.",
                dataset_name,
            )
            return
        dataset_id = datasets[0].id
        async with db_engine.get_async_session() as session:
            record = await session.get(DatasetDatabase, dataset_id)
        stored_revision = record.migration_revision if record else None
        target = _revision_to_stamp(archive_revision, stored_revision, ordered_revisions)
        if target is None:
            return
        await stamp_revisions(target=target, dataset_ids=[dataset_id])
    else:
        from cognee.modules.migrations.models import (
            GLOBAL_DATABASE_VERSION_ROW_ID,
            GlobalDatabaseVersion,
        )

        async with db_engine.get_async_session() as session:
            record = await session.get(GlobalDatabaseVersion, GLOBAL_DATABASE_VERSION_ROW_ID)
        stored_revision = record.global_migration_revision if record else None
        target = _revision_to_stamp(archive_revision, stored_revision, ordered_revisions)
        if target is None:
            return
        await stamp_revisions(target=target)

    # Log the registry's own copy of the revision string — archive-derived
    # values must never reach the logs (target is guaranteed to be in the chain).
    stamped_revision = ordered_revisions[ordered_revisions.index(target)]
    logger.info(
        "Stamped store back to archive migration revision %r (was %r); the next "
        "migration run replays %r -> head over the imported data.",
        stamped_revision,
        stored_revision,
        stamped_revision,
    )


def _pipeline_run_id(pipeline_result: Any) -> str | None:
    """Extract the pipeline run id from a run_custom_pipeline return value.

    Blocking runs return ``{dataset_id: PipelineRunCompleted}``; background
    runs return ``{dataset_id: PipelineRunStarted}``. Both carry
    ``pipeline_run_id``.
    """
    if not pipeline_result:
        return None
    infos = pipeline_result.values() if isinstance(pipeline_result, dict) else [pipeline_result]
    for info in infos:
        run_id = getattr(info, "pipeline_run_id", None)
        if run_id:
            return str(run_id)
    return None


class _UploadDirectory:
    """A directory of an import's source files, removed after their last read."""

    def __init__(self, path: str | None):
        self.path = path
        # Set when a background graph pass reads the files after the import
        # returns: that pass removes the directory instead.
        self.handed_to_graph_pass = False

    async def remove(self) -> None:
        """Remove the directory, once; nothing when the import owns none."""
        if self.path is not None:
            path, self.path = self.path, None
            await asyncio.to_thread(shutil.rmtree, path, True)


async def import_memory_source(
    source: MemorySource,
    dataset_name: str = DEFAULT_DATASET_NAME,
    user=None,
    run_in_background: bool = False,
    node_set: list | None = None,
    graph_only: bool = False,
    upload_directory: str | None = None,
    **kwargs,
) -> "RememberResult":
    """Import all records from a memory source into a dataset.

    Returns a RememberResult with one outcome per content record on
    ``receipt`` and a ``migration_import`` summary item. With
    ``run_in_background=True`` the bodies still land in the foreground;
    ``status`` is ``"started"`` while the graph import or the cognify run is
    left running, ``pipeline_run_id`` polls it, and graph counts then reflect
    scheduling, not completion. The import is idempotent: importing the same
    records again reports them ``unchanged``, and graph node ids are
    deterministic.

    ``graph_only=True`` persists the imported graph without initializing or
    writing a vector engine, and skips the first-run LLM/embedding connection
    checks: a preserve-mode import then needs no API key at all. Only
    vector-independent search (e.g. ``CHUNKS_LEXICAL``) can retrieve from such
    a dataset until it is indexed. Raw content stored via ``add()`` is
    unaffected.

    ``upload_directory`` is a directory holding the source's files that the
    import owns: it is removed after the last read, at the end of the import
    or, when the graph pass runs in the background, at the end of that pass.
    """
    from cognee.modules.migrations.startup import run_migrations_and_block

    upload = _UploadDirectory(upload_directory)
    try:
        # Imports are writes, so they take the same migration gate as
        # remember()/cognify() (the remember() MemorySource dispatch happens
        # before its own gate). This also records the data-migration revision —
        # stamping a fresh store at head — BEFORE the imported rows arrive;
        # without it the populated store has no recorded revision and the first
        # migration-aware startup replays the entire data chain over it. It must
        # run before user resolution: on a fresh store it also creates the
        # relational schema that user lookup needs.
        await run_migrations_and_block(dataset_name, user)

        # Archives carrying a social layer import AS the archived owner (see
        # _resolve_import_user); everything else runs as the caller's user.
        importer = user
        user = await _resolve_import_user(source, user)

        result = await _import(
            source, dataset_name, user, run_in_background, node_set, graph_only, upload, **kwargs
        )

        # After the rows land: cognee-origin archives may need the migration
        # stamp aligned backward to the SOURCE store's revision (see
        # _restamp_to_source_revision) and their social layer restored (grants
        # re-applied for recreated users).
        await _restamp_to_source_revision(source, dataset_name, user)
        if getattr(source, "social_layer", None):
            await _apply_social_grants(source, dataset_name, owner=user, importer=importer)

        return result
    finally:
        if not upload.handed_to_graph_pass:
            await upload.remove()


class _BufferedSource(MemorySource):
    """A one-shot source read into memory, so the import can pass over it again."""

    def __init__(self, source: MemorySource, records: list[COGXRecord]):
        super().__init__(mode=source.mode)
        self.source_system = source.source_system
        self._source = source
        self._records = records

    @property
    def origin(self) -> str:
        return self._source.origin

    @property
    def keeps_node_ids(self) -> bool:
        return self._source.keeps_node_ids

    async def records(self) -> AsyncIterator[COGXRecord]:
        for record in self._records:
            yield record


async def _import_graph(
    source: MemorySource,
    dataset,
    user,
    run_in_background: bool,
    graph_only: bool,
    stats: dict[str, int],
    attribution: GraphAttribution | None,
    upload: _UploadDirectory | None = None,
) -> Any:
    """Stream the source's graph records into the dataset's graph, in one pipeline run.

    The run's single data item is the import itself: it owns every element
    ``attribution`` gives to no memory. Returns the pipeline's run info.
    """
    from cognee.modules.pipelines.tasks.task import Task
    from cognee.modules.run_custom_pipeline import run_custom_pipeline

    async def stream_import_graph(items, ctx=None):
        try:
            return await stream_graph_from_source(
                source, stats, ctx=ctx, graph_only=graph_only, attribution=attribution
            )
        finally:
            if upload is not None and upload.handed_to_graph_pass:
                await upload.remove()

    pipeline_data_item = DataItem(
        data={"source_system": source.source_system, "kind": "graph_stream"},
        label=f"migration-stream-{source.source_system}",
        external_metadata={
            "external_system": source.source_system,
            "kind": "graph_stream",
        },
        data_id=uuid5(NAMESPACE_OID, f"cogx-import:{source.source_system}:{dataset.name}"),
    )
    if upload is not None:
        # Before the run starts, so the pass never ends before it is set.
        upload.handed_to_graph_pass = run_in_background
    try:
        return await run_custom_pipeline(
            tasks=[Task(stream_import_graph)],
            data=[pipeline_data_item],
            dataset=dataset.name,
            user=user,
            run_in_background=run_in_background,
            pipeline_name="migration_import_pipeline",
            # A graph-only import touches neither the LLM nor the embedding
            # engine, so the first-run connection checks must not demand an
            # API key (mirrors the code-graph pipeline's posture).
            skip_connection_test=graph_only,
        )
    except BaseException:
        if upload is not None:
            upload.handed_to_graph_pass = False  # the pass never started
        raise


async def _resolve_target(dataset_name: str, user):
    """The dataset an import lands in, and whether the importer may erase from it.

    The dataset is created when the importer has none of that name. Landing
    needs ``write`` on it, which the resolver checks (``PermissionDeniedError``
    otherwise); ``delete`` is read once and decides every tombstone and
    supersession.
    """
    from cognee.modules.pipelines.layers.resolve_authorized_user_dataset import (
        resolve_authorized_user_dataset,
    )
    from cognee.modules.users.permissions.methods import get_all_user_permission_datasets

    user, dataset = await resolve_authorized_user_dataset(dataset_name=dataset_name, user=user)
    deletable = await get_all_user_permission_datasets(user, "delete")
    return user, dataset, any(candidate.id == dataset.id for candidate in deletable)


async def _erase_data_rows(dataset_id: UUID, data_ids: list[UUID], user) -> None:
    """Delete the Data rows of superseded or forgotten revisions and record it.

    An id may name a row that never existed (a revision whose landing was
    interrupted); deleting it removes nothing.
    """
    if not data_ids:
        return
    from cognee.api.v1.datasets.datasets import datasets
    from cognee.modules.memory_revisions.erasure import confirm_erased

    for data_id in data_ids:
        await datasets.delete_data(
            dataset_id=dataset_id, data_id=data_id, user=user, delete_dataset_if_empty=False
        )
    await confirm_erased(dataset_id, data_ids)


async def _sync_local(dataset_id: UUID, identifiers: set[str] | None, eraser) -> None:
    """Turn local changes of these memories into revisions; ``None`` means every memory.

    The receiving rule, a tombstone and an export act on revision rows, so all
    need the rows to match the Data rows first. Data rows the pass finds
    waiting to be erased are erased as ``eraser``, a user holding ``delete``;
    with none they are left waiting.
    """
    from cognee.modules.memory_revisions.sync_local_revisions import sync_local_revisions

    synced = await sync_local_revisions(dataset_id, identifiers)
    if eraser is not None:
        await _erase_data_rows(dataset_id, synced.awaiting_erasure, eraser)


def _invalid_outcome(invalid: InvalidRecord, default_origin: str) -> RecordOutcome:
    """The receipt entry of a record that is not a well-formed OMP record."""
    record = invalid.record if isinstance(invalid.record, dict) else {}

    def named(key: str) -> str | None:
        return record[key] if isinstance(record.get(key), str) else None

    return RecordOutcome(
        kind="memory" if invalid.kind == MEMORIES_KIND else "tombstone",
        origin=named("origin") or default_origin,
        identifier=named("identifier"),
        rev=named("rev"),
        outcome="rejected",
        reason="invalid",
        detail=invalid.detail,
    )


async def _land_memories(
    memories: list[OMPMemory],
    *,
    dataset,
    user,
    default_origin: str,
    can_delete: bool,
    node_set: list | None,
    receipt: ImportReceipt,
    principals: set[str],
    revless_supersedes: bool,
) -> int:
    """Apply the receiving rule to one batch of memories and land what it stores.

    Local edits of the batch's memories become revisions first, so the rule
    compares against the store as it is. Each stored revision already has its
    row (``landed`` false) when its body is added under the row's data id; the
    Data rows it superseded are deleted next and the row is marked landed
    last. A run that dies in between finds the row unlanded on the next
    import and repeats only these steps. Returns the number of bodies landed.

    ``revless_supersedes``: a memory without ``rev`` replaces the memory's
    current heads instead of branching beside them (an adapter's record
    replaces what the adapter imported before; an OMP payload's does not).
    """
    from cognee.api.v1.add import add
    from cognee.modules.memory_revisions.receive_revision import (
        mark_landed,
        receive_revision,
        require_data_rows,
    )

    # Canonical JSON cannot hold an integer past 2**53, so no exporter could
    # have checksummed one, and a revision this store mints from the memory
    # later must be checksummable: such an integer is kept as its string.
    memories = [
        OMPMemory.model_validate(unsafe_integers_as_strings(memory.to_wire()))
        for memory in memories
    ]

    await _sync_local(
        dataset.id, {memory.identifier for memory in memories}, user if can_delete else None
    )

    # By revision row: a revision listed twice in the batch lands once.
    stored: dict[UUID, tuple[UUID, OMPMemory]] = {}
    superseded: dict[UUID, None] = {}
    for memory in memories:
        received = await receive_revision(
            dataset.id,
            memory,
            default_origin=default_origin,
            can_delete=can_delete,
            revless_supersedes=revless_supersedes,
        )
        receipt.add(received.outcome)
        if received.outcome.outcome != "rejected":
            principals.update(claimed_principals(memory))
        if received.revision_id is not None:
            stored[received.revision_id] = (received.data_id, memory)
            superseded.update(dict.fromkeys(received.superseded_data_ids))

    # A revision superseded later in the same batch never lands its body.
    landing = {
        revision_id: (data_id, memory)
        for revision_id, (data_id, memory) in stored.items()
        if data_id not in superseded
    }
    if landing:
        await add(
            [data_item_from_memory(memory, data_id) for data_id, memory in landing.values()],
            dataset_name=dataset.name,
            dataset_id=dataset.id,
            user=user,
            node_set=node_set,
        )
    await require_data_rows(dataset.id, [data_id for data_id, _ in landing.values()])
    if can_delete:
        await _erase_data_rows(dataset.id, list(superseded), user)
    for revision_id in landing:
        await mark_landed(revision_id)
    return len(landing)


async def _import(
    source: MemorySource,
    dataset_name: str,
    user,
    run_in_background: bool,
    node_set: list | None,
    graph_only: bool = False,
    upload: _UploadDirectory | None = None,
    **kwargs,
) -> "RememberResult":
    """Import a memory source into one dataset.

    In order:

    0. An OMP payload's envelope is checked before anything is applied:
       ``ValueError`` for ``intent: federation`` and for a record file whose
       count or checksum differs from the manifest's. (A missing or malformed
       manifest already failed when the source was opened.)
    1. The target dataset is resolved or created; the importer needs ``write``
       and ``share`` on it. A manifest's ``grants`` are reported, never
       applied.
    2. Tombstones are applied first, so nothing they cover lands. Local edits
       of the memories they name become revisions before, so a tombstone
       erases what it covers and no later revision. Withdrawal records erase
       nothing: they are stored as received, for the next export to send on.
    3. Every memory goes through the receiving rule
       (:func:`cognee.modules.memory_revisions.receive_revision.receive_revision`)
       and the ones it stores are landed, in batches. A memory without ``rev``
       from an OMP payload branches beside the held heads; one from any other
       source replaces them. ``re-derive`` also lands the source's entities
       and facts as text (:func:`digest_memories`), except for an OMP payload,
       whose graph was derived from the memories themselves.
    4. ``preserve`` and ``hybrid`` import the source's graph records. Those of
       an OMP bundle are owned by the landed memories they name
       (:class:`GraphAttribution`); a record whose memories did not land is
       skipped, and one naming none stays owned by the import. Graph records
       of other sources name no memory.
    5. ``hybrid`` and ``re-derive`` cognify the dataset; ``preserve`` stores
       the memories only.

    Every memory lands in the target dataset alone: the ``scope`` and
    ``access`` it carries are kept as the exporter's claims and listed in the
    receipt, and no principal is matched to a local one. The result carries
    the receipt, one outcome per tombstone and memory, as ``receipt`` and in
    the import summary. A record that is not a well-formed OMP record is
    ``rejected: invalid`` there and stops nothing else.
    """
    from cognee.api.v1.remember.remember import _ADD_ONLY, RememberResult
    from cognee.modules.memory_revisions.receive_tombstone import receive_tombstone
    from cognee.modules.memory_revisions.withdrawals import store_withdrawals

    # Records land through the importer's own add() calls, so these would be
    # dropped: refuse them before anything is imported.
    refused = sorted(set(kwargs) & _ADD_ONLY)
    if refused:
        raise ValueError(
            f"remember() of a memory source does not accept {', '.join(refused)}; "
            "only node_set applies to imported records."
        )

    started_at = time.monotonic()

    is_omp = isinstance(source, OMPSource)
    if is_omp:
        if source.manifest.intent == "federation":
            raise ValueError(
                "An OMP export with intent 'federation' transfers nothing and cannot be imported."
            )
        await asyncio.to_thread(source.payload.verify_files)
    else:
        # Tags travel with each OMP memory; other sources get an import tag.
        node_set = node_set or [f"import:{source.source_system}"]
        if not source.replayable:
            source = _BufferedSource(source, [record async for record in source.records()])

    user, dataset, can_delete = await _resolve_target(dataset_name, user)
    receipt = ImportReceipt(grants_seen=source.manifest.grants if is_omp else None)

    async def forget(tombstones: list[OMPTombstone]) -> None:
        await _sync_local(
            dataset.id,
            {tombstone.identifier for tombstone in tombstones},
            user if can_delete else None,
        )
        for tombstone in tombstones:
            received = await receive_tombstone(
                dataset.id, tombstone, default_origin=source.origin, can_delete=can_delete
            )
            receipt.add(received.outcome)
            await _erase_data_rows(dataset.id, received.data_ids, user)

    async def in_batches(records, apply) -> None:
        """Give the valid records to ``apply`` in batches; an invalid one goes to the receipt."""
        batch = []
        async for record in records:
            if isinstance(record, InvalidRecord):
                receipt.add(_invalid_outcome(record, source.origin))
                continue
            batch.append(record)
            if len(batch) >= DATA_ITEMS_PER_ADD:
                await apply(batch)
                batch = []
        if batch:
            await apply(batch)

    await in_batches(source.tombstones(), forget)

    withdrawals: list[dict[str, Any]] = []
    async for withdrawal in source.withdrawals():
        if isinstance(withdrawal, InvalidRecord):
            receipt.withdrawals_ignored += 1
        else:
            # Without its own origin a withdrawal means the payload's; stated,
            # it keeps that meaning when this store exports it.
            withdrawals.append({"origin": source.origin, **withdrawal.to_wire()})
    for start in range(0, len(withdrawals), DATA_ITEMS_PER_ADD):
        await store_withdrawals(dataset.id, withdrawals[start : start + DATA_ITEMS_PER_ADD])
    receipt.withdrawals_stored = len(withdrawals)

    landed = 0
    principals: set[str] = set()

    async def land(memories: list[OMPMemory]) -> None:
        nonlocal landed
        landed += await _land_memories(
            memories,
            dataset=dataset,
            user=user,
            default_origin=source.origin,
            can_delete=can_delete,
            node_set=node_set,
            receipt=receipt,
            principals=principals,
            revless_supersedes=not is_omp,
        )

    await in_batches(source.memories(), land)
    if source.mode == "re-derive" and not is_omp:
        digests = await digest_memories(source.records())
        for start in range(0, len(digests), DATA_ITEMS_PER_ADD):
            await land(digests[start : start + DATA_ITEMS_PER_ADD])
    receipt.unmapped_principals = sorted(principals)

    record_counts: dict[str, int] = {}
    async for record in source.records():
        record_counts[record.kind] = record_counts.get(record.kind, 0) + 1
    outcome_counts = receipt.counts()
    logger.info(
        "Importing from %s (mode=%s): records %s, outcomes %s, %d bodies landed",
        _source_label(source),
        _mode_label(source),
        record_counts,
        outcome_counts,
        landed,
    )

    stats = dict.fromkeys(
        (
            "graph_nodes",
            "graph_edges",
            "skipped_facts",
            "deduped_edges",
            "graph_skipped",
            "graph_unattributed",
        ),
        0,
    )
    graph_run = None
    if source.mode != "re-derive" and any(record_counts.get(kind) for kind in _GRAPH_RECORD_KINDS):
        attribution = None
        if is_omp:
            from cognee.modules.memory_revisions.queries import landed_head_data_ids

            attribution = GraphAttribution(await landed_head_data_ids(dataset.id), source.origin)
        graph_run = await _import_graph(
            source, dataset, user, run_in_background, graph_only, stats, attribution, upload
        )
    if stats["skipped_facts"]:
        logger.warning(
            "Skipped %d facts with unresolvable UUID references during import from %s.",
            stats["skipped_facts"],
            _source_label(source),
        )

    # Also when nothing landed this time: a repeated import has to cognify
    # what an interrupted or preserve-mode one stored.
    held = any(
        record.kind == "memory" and record.outcome in ("accepted", "branched", "unchanged")
        for record in receipt.records
    )
    derive = source.mode != "preserve" and held

    graph_run_id = _pipeline_run_id(graph_run)
    backgrounded = run_in_background and (graph_run is not None or derive)
    result = RememberResult(
        status="started" if backgrounded else "completed",
        dataset_name=dataset.name,
        dataset_id=str(dataset.id),
    )
    # The graph import's run until a cognify run replaces it; the graph
    # import's own run id stays in the summary.
    result.pipeline_run_id = graph_run_id
    result.raw_result = graph_run
    result.items_processed = landed + stats["graph_nodes"]
    result.receipt = receipt
    summary = {
        "kind": "migration_import",
        "source_system": source.source_system,
        "mode": source.mode,
        "record_counts": record_counts,
        "outcome_counts": outcome_counts,
        **stats,
        "pipeline_run_id": graph_run_id,
        "receipt": receipt.model_dump(mode="json", exclude_none=True),
    }
    if run_in_background and graph_run is not None:
        # Graph counts reflect scheduling, not completion: the pipeline is
        # still running. Poll via pipeline_run_id.
        summary["graph_import"] = "running"
    result.items.append(summary)
    result.elapsed_seconds = time.monotonic() - started_at
    if derive:
        await _derive_dataset(result, dataset, user, run_in_background, kwargs)
    return result


async def _derive_dataset(result, dataset, user, run_in_background: bool, kwargs: dict) -> None:
    """Cognify the dataset, then improve it, as ``remember`` processes added content.

    In the background both run in one task, so the improve follows a
    finished cognify; ``result`` gets the cognify run when it ends.
    """
    from cognee.api.v1.remember.remember import _anchor_background_task

    if not run_in_background:
        await _cognify_and_improve(result, dataset, user, kwargs)
        return

    async def in_background():
        try:
            await _cognify_and_improve(result, dataset, user, kwargs)
        except Exception as error:
            result._fail(error)
            logger.exception("Background import processing failed")

    result._task = _anchor_background_task(asyncio.create_task(in_background()))


async def _cognify_and_improve(result, dataset, user, kwargs: dict) -> None:
    """Cognify the dataset, then run ``remember``'s automatic improve on it."""
    from cognee.api.v1.cognify import cognify
    from cognee.api.v1.remember.remember import _ADD_ONLY, _auto_improve_gate, _run_auto_improve

    self_improvement = kwargs.get("self_improvement", False)
    cognify_kwargs = {
        key: value
        for key, value in kwargs.items()
        if key not in _ADD_ONLY and key not in ("self_improvement", "distillation_mode")
    }
    cognify_run = await cognify(
        datasets=[dataset.id], user=user, run_in_background=False, **cognify_kwargs
    )
    result.pipeline_run_id = _pipeline_run_id(cognify_run)
    result.raw_result = cognify_run

    auto_improve, result.improve_skipped = await _auto_improve_gate(
        self_improvement, user, dataset.id
    )
    if auto_improve:
        await _run_auto_improve(
            result, dataset.id, user, distillation_mode=kwargs.get("distillation_mode")
        )
