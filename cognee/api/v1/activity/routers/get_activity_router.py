"""Activity & telemetry endpoints.

Exposes `pipeline_runs` history — pipeline runs and, since SDK-399, one
record per non-pipeline operation — plus in-memory OTEL spans, so the
frontend can render an activity timeline and trace viewer.
"""

from datetime import datetime, timedelta
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse

from cognee.exceptions import CogneeApiError
from cognee.modules.integrations.agent_identity import PLUGIN_EMAIL_TAG
from cognee.modules.users.methods.get_authenticated_user import get_authenticated_user
from cognee.modules.users.methods.get_visible_user_ids import get_visible_user_ids
from cognee.modules.users.models import User
from cognee.modules.users.permissions.methods.get_specific_user_permission_datasets import (
    get_specific_user_permission_datasets,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger(__name__)

_DATASET_DESCRIPTION = (
    "Restrict to a single dataset. When given, a missing read permission on that "
    "dataset is a 403 rather than an empty answer."
)
_SINCE_DESCRIPTION = (
    "Start of the window, ISO-8601 (UTC when it has no offset). "
    "Defaults to seven days before `until`."
)
_UNTIL_DESCRIPTION = "End of the window, exclusive, ISO-8601. Defaults to now."


def get_activity_router() -> APIRouter:
    router = APIRouter()

    @router.get("/pipeline-runs")
    async def get_pipeline_runs(
        dataset_id: UUID | None = Query(
            None,
            description=(
                "Restrict the feed to a single dataset. When given, a missing read "
                "permission on that dataset is a 403 rather than an empty list."
            ),
        ),
        pipeline_name: str | None = Query(
            None,
            description=(
                "Return only rows whose pipeline_name matches exactly. Operation "
                "records carry no pipeline_name, so this excludes them too — use it to "
                "stop a specific pipeline's history being crowded off the page by "
                "unrelated operation records."
            ),
        ),
        session_id: str | None = Query(
            None,
            description=(
                "Return only rows that belong to this session-cache id: the operation "
                "record of a session-bound call (e.g. an improve given one or more "
                "sessions) and the pipeline runs it launched."
            ),
        ),
        limit: int = Query(50, ge=1, le=500, description="Page size (max 500)."),
        offset: int = Query(0, ge=0, description="Rows to skip for pagination."),
        user: User = Depends(get_authenticated_user),
    ):
        """Recent `pipeline_runs` rows, newest first, with dataset owner info.

        The table records both pipeline runs and one row per
        non-pipeline operation (`search`, `recall`, `remember`, `forget`,
        `delete`, `prune`). Use the **kind** field to tell them apart:

        - `"pipeline"` — a pipeline run (`pipeline_name` is set).
        - `"operation"` — a single-row operation record (`pipeline_name` and
          `status` are NULL, so these are invisible to status-based readers).

        ## Request Parameters
        - **dataset_id** (Optional[UUID]): Restrict to one dataset (403 if not readable).
        - **pipeline_name** (Optional[str]): Exact-match filter; also excludes
          operation records, which have no `pipeline_name`.
        - **session_id** (Optional[str]): Rows that belong to this session-cache
          id. Pipeline runs inherit their sessions from the operation that
          launched them, so `pipeline_name=memify_pipeline&session_id=…` lists
          every memify run of each improve given that session: the stages that
          bridge the session and the graph-wide stages (conflict review, the
          global context index) alike, and an improve over several sessions is
          listed under each of them. Each row lists its sessions in
          `session_ids`. Rows written before that inheritance carry it on the
          operation record only.
        - **limit** (int): Page size, 1-500 (default: 50).
        - **offset** (int): Rows to skip for pagination (default: 0).

        Results are a bare JSON array, not a paged envelope. This endpoint has
        always returned a top-level array, so wrapping it in a `{"runs": [...],
        "total": N}` envelope would break every existing caller — hence no
        `total`. `len(results) == limit` means another page may exist.

        ## Visibility
        Without `dataset_id`: rows owned by the caller (and their child agents),
        plus rows on any dataset shared with them. Operation records for
        `recall`, `prune`, and multi-dataset `search` carry no `dataset_id`, so a
        dataset-only filter would omit them entirely.

        ## Response
        A JSON array. Alongside the original `id`, `pipeline_name`, `status`,
        `dataset_id`, `dataset_name`, `owner_id`, `owner_email`, `created_at`
        and `pipeline_run_id` keys, each row carries the operation columns
        below. **Every one of them is nullable** except `kind` and
        `session_ids`: rows written before these columns existed were not
        backfilled, and each writer sets only the subset it knows.

        - **kind** (str): `"pipeline"` or `"operation"` (never null).
        - **operation_name** (str|null): Operation name; for pipeline rows this
          mirrors `pipeline_name`, so it does *not* distinguish the two kinds.
        - **origin** (str|null): Initiating surface — `sdk`/`api`/`cli`/`mcp`/`background`.
        - **outcome** (str|null): `"succeeded"` / `"failed"` / `"noop"` (the call ran
          nothing — e.g. an improve that lost its lock claim). NULL on non-terminal rows.
          **Read together with `background`**: when `background` is true, a
          `"succeeded"` outcome means the work was *accepted and started*, not that
          it finished. Treating those rows as completions inflates any success-rate
          or cost figure computed from this feed.
        - **background** (bool|null): True when the call launched background work.
          NULL means not applicable / not recorded.
        - **error_class** (str|null): Exception class name when `outcome="failed"`.
        - **error_message** (str|null): The failure's message when `outcome="failed"`.
          Emails, secret-like tokens, home-directory user names and long digit runs
          are replaced with `[email]`, `[secret]`, `[user]` and `[number]`, and the
          text is cut to 512 characters. It can name the dataset's content, so it is
          withheld, like `dataset_name`, on a row whose dataset the caller cannot read.
        - **lessons** (dict|null): On `improve` and `first_lessons` rows of a dataset
          the caller can read (the key is absent on every other row): the coding
          lessons the run stored and rejected. An improve row has the lessons of its
          `distill_sessions` stage, as `{"stored": [{session_id, data_id, statement,
          lesson_type}], "rejected": [{session_id, statement, reason}]}`; NULL when
          the run did not distill in coding mode. A `first_lessons` row has the
          lessons written from a repository's Markdown files, as `{"stored": [{data_id,
          statement, lesson_type, source_file}], "rejected": [{statement, reason}]}`;
          NULL when the run was skipped.
        - **tokens_in** / **tokens_out** (int|null): Provider-billed LLM token counts.
          NULL means *not measured*; `0` means *measured zero* — do not conflate.
        - **embedding_tokens** (int|null): Embedding token count, same NULL/0 convention.
        - **started_at** / **ended_at** (str|null): ISO-8601 timestamps.
        - **user_id** (str|null): Triggering user.
        - **session_ids** (list[str]): Every session-cache id the row belongs to:
          one for a session-bound search, recall or remember, several for an
          improve or remember given several sessions, `[]` for most rows.
          Never null. Replaces the former single `session_id` field.
        - **parent_operation_id** (str|null): Parent's `pipeline_run_id`.

        ## Aggregation caveats (append-only table)
        Rows are append-only, so totals must not be summed naively:

        1. A pipeline run emits several rows sharing one `pipeline_run_id`
           (initiated → started → terminal). Only the terminal row carries
           `outcome` and `tokens_*`. Deduplicate by `pipeline_run_id` before
           summing, or you will multiply-count.
        2. `parent_operation_id` forms a tree whose token counts already chain
           into the parent. Summing across levels double-counts; sum one level.
        """
        from sqlalchemy import outerjoin, select

        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.modules.data.models.Dataset import Dataset
        from cognee.modules.improve.result import LESSONS_RUN_INFO_KEY
        from cognee.modules.improve.watermarks import IMPROVE_OPERATION_NAME
        from cognee.modules.operations.run_visibility import visible_runs
        from cognee.modules.pipelines.models import PipelineRun
        from cognee.modules.pipelines.operations.run_sessions import (
            get_run_session_ids,
            rows_of_session,
        )
        from cognee.modules.session_distillation.first_lessons import FIRST_LESSONS_OPERATION
        from cognee.modules.users.models import User

        # An explicit dataset the caller cannot read raises PermissionDeniedError
        # (the original 403) instead of answering with a silently empty feed.
        visibility, permitted_dataset_id_set = await visible_runs(user.id, dataset_id)

        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:
            # Join pipeline runs → dataset → owner user for agent attribution
            stmt = (
                select(
                    PipelineRun,
                    Dataset.name.label("ds_name"),
                    Dataset.owner_id,
                    User.email.label("owner_email"),
                )
                .select_from(
                    outerjoin(PipelineRun, Dataset, PipelineRun.dataset_id == Dataset.id).outerjoin(
                        User, Dataset.owner_id == User.id
                    )
                )
                .where(visibility)
                # id breaks created_at ties. Without it, OFFSET paging over a
                # table that gains a row on every operation re-serves rows the
                # client already saw, because equal timestamps order arbitrarily.
                .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
                .limit(limit)
                .offset(offset)
            )
            if pipeline_name is not None:
                stmt = stmt.where(PipelineRun.pipeline_name == pipeline_name)
            if session_id is not None:
                stmt = stmt.where(PipelineRun.id.in_(rows_of_session(session_id)))

            result = await session.execute(stmt)
            rows = result.all()

        sessions_by_row = await get_run_session_ids(run.id for run, *_ in rows)

        def run_lessons(run) -> dict | None:
            run_info = run.run_info or {}
            if run.operation_name == IMPROVE_OPERATION_NAME:
                return run_info.get(LESSONS_RUN_INFO_KEY)
            return (run_info.get(FIRST_LESSONS_OPERATION) or {}).get("lessons")

        return [
            {
                "id": str(run.id),
                # Operation rows leave pipeline_name NULL; every pipeline writer
                # sets it. Derived here so clients need not know that convention.
                "kind": "pipeline" if run.pipeline_name is not None else "operation",
                "pipeline_name": run.pipeline_name,
                "status": run.status.value if run.status else None,
                "dataset_id": str(run.dataset_id) if run.dataset_id else None,
                # The row itself is visible via the user_id term even when its
                # dataset_id is not in permitted_dataset_id_set (the caller has
                # write, not read, on it, or read was revoked since the run).
                # The joined dataset name and owner email are read-gated
                # information, unlike the id the caller already knows from
                # having triggered the run — withhold them for that case.
                "dataset_name": ds_name if run.dataset_id in permitted_dataset_id_set else None,
                "owner_id": str(owner_id)
                if owner_id and run.dataset_id in permitted_dataset_id_set
                else None,
                "owner_email": owner_email if run.dataset_id in permitted_dataset_id_set else None,
                "created_at": run.created_at.isoformat() if run.created_at else None,
                "pipeline_run_id": str(run.pipeline_run_id) if run.pipeline_run_id else None,
                # Operation-record columns (SDK-399), all nullable — see docstring.
                "operation_name": run.operation_name,
                "origin": run.origin,
                "outcome": run.outcome,
                # Qualifies outcome: with background true, "succeeded" means
                # accepted-and-started, not finished. See docstring.
                "background": run.background,
                "error_class": run.error_class,
                # Scrubbed when stored (modules/operations/scrub_error.py).
                # Read-gated like dataset_name: the message can name the
                # dataset's content (a file, a repository path).
                "error_message": run.error_message
                if run.dataset_id is None or run.dataset_id in permitted_dataset_id_set
                else None,
                # Passed through untouched: 0 is "measured zero" and NULL is
                # "not measured", so a truthiness check would destroy the
                # distinction the schema deliberately encodes.
                "tokens_in": run.tokens_in,
                "tokens_out": run.tokens_out,
                "embedding_tokens": run.embedding_tokens,
                "started_at": run.started_at.isoformat() if run.started_at else None,
                "ended_at": run.ended_at.isoformat() if run.ended_at else None,
                "user_id": str(run.user_id) if run.user_id else None,
                # Every session the row belongs to: one for a session-bound
                # search or recall, several for an improve over several
                # sessions, none for most rows. Stored in pipeline_run_sessions.
                "session_ids": sessions_by_row.get(run.id, []),
                "parent_operation_id": str(run.parent_operation_id)
                if run.parent_operation_id
                else None,
                # The lessons an improve or first-lessons run stored and rejected.
                # They are the dataset's content, so they are read-gated like
                # dataset_name.
                **(
                    {"lessons": run_lessons(run)}
                    if run.operation_name in (IMPROVE_OPERATION_NAME, FIRST_LESSONS_OPERATION)
                    and run.dataset_id in permitted_dataset_id_set
                    else {}
                ),
            }
            for run, ds_name, owner_id, owner_email in rows
        ]

    @router.get("/usage")
    async def get_usage(
        dataset_id: UUID | None = Query(None, description=_DATASET_DESCRIPTION),
        since: datetime | None = Query(None, description=_SINCE_DESCRIPTION),
        until: datetime | None = Query(None, description=_UNTIL_DESCRIPTION),
        user: User = Depends(get_authenticated_user),
    ):
        """Memory usage per day, operation, user and dataset.

        Calls, failures, latency and tokens of every operation the caller may
        see (its own and its agents', and those of datasets shared with it),
        aggregated from their operation records: `remember`, `recall`,
        `search`, `forget`, `improve`, `delete`, the prunes, and others that
        write one, such as a data source sync (`integration_sync_progress`).

        ## Response
        `{"since", "until", "usage": [...]}`. Each entry of `usage`:
        - **day** (str): `YYYY-MM-DD`, UTC. **operation** (str).
        - **user_id** (str|null), **dataset_id** (str|null; null for a call that
          named no single dataset).
        - **calls** (int), and of those **succeeded**, **failed** and **noop**
          (ran and found nothing to do; neither a success nor a failure).
        - **duration_seconds_total** / **duration_seconds_max** (float|null). A
          call that launched background work counts the time to accept it.
        - **tokens_in** / **tokens_out** / **embedding_tokens** (int|null): NULL
          means no call in the entry measured them, `0` is a measured zero.

        Work an operation launches (the pipelines and the improve of a
        `remember`) is counted in that operation's entry, not on its own.
        """
        from cognee.modules.operations.memory_reports import memory_report

        return await memory_report("usage", user.id, since, until, dataset_id)

    @router.get("/coverage")
    async def get_coverage(
        dataset_id: UUID | None = Query(None, description=_DATASET_DESCRIPTION),
        since: datetime | None = Query(None, description=_SINCE_DESCRIPTION),
        until: datetime | None = Query(None, description=_UNTIL_DESCRIPTION),
        user: User = Depends(get_authenticated_user),
    ):
        """Memory coverage: hit rate, miss causes, missed questions.

        Reads what each `recall` and `search` recorded about its result, over
        the calls the caller may see. Calls made before results were recorded
        count as `unmeasured`.

        ## Response
        - **since** / **until** (str).
        - **recalls** (int): recall and search calls, and of those **failed**
          (raised), **hits** (returned stored memory), **misses** and
          **unmeasured**.
        - **hit_rate** (float|null): `hits / (hits + misses)`.
        - **widened** (int): calls where the datasets routing picked retrieved
          nothing and the search went on to the ones it had skipped.
        - **misses_by_cause** (dict[str, int]): `no_match` (memory was searched
          and held nothing for the question) or the memory state recall
          reported instead of searching (`build_failed`, `memory_warming_up`,
          `memory_<state>`).
        - **failed_by_error** (dict[str, int]): failed calls per error class.
        - **questions** (list): questions that missed at least once or were
          asked more than once: `{question, asked, missed, last_asked_at,
          last_missed_at, answered_since}`. `answered_since` is true when a
          later call for the same question was a hit. Only the caller's own
          and its agents' questions, and none where `COGNEE_LOG_SEARCH_HISTORY`
          is off: question text lives in search history.

        Failed store, build and improve runs are in `GET /activity/health`.
        """
        from cognee.modules.operations.memory_reports import memory_report

        return await memory_report("coverage", user.id, since, until, dataset_id)

    @router.get("/health")
    async def get_health(
        dataset_id: UUID | None = Query(None, description=_DATASET_DESCRIPTION),
        since: datetime | None = Query(None, description=_SINCE_DESCRIPTION),
        until: datetime | None = Query(None, description=_UNTIL_DESCRIPTION),
        stale_after_hours: float | None = Query(
            None,
            gt=0,
            description=(
                "Report a data source as `stale` when its last sync is older than this "
                "many hours, or it never synced. Without it no age is called stale."
            ),
        ),
        user: User = Depends(get_authenticated_user),
    ):
        """Memory health: is memory in a state to answer, and is its data fresh.

        The data sources and datasets are read as they are now; `since` and
        `until` bound `failed_runs` only.

        ## Response
        - **since** / **until** (str).
        - **status** (str): `ok` when no source has issues, no dataset is in a
          failed state (`indexing_failed`, `extraction_failed`) and
          `failed_runs` is empty; otherwise `degraded`.
        - **checked_at** (str): when the sources and datasets were read.
        - **sources** (list): the active integration connections of the caller
          and its agents: `{connection_id, provider, account, last_synced_at,
          seconds_since_sync, sync_status, latest_sync, issues}`. `latest_sync`
          is null or `{state, phase, reason, started_at, ended_at, dataset_id}`
          of the newest sync run. `issues` (list[str]) is empty when nothing is
          wrong, else any of `never_synced`, `sync_degraded`,
          `sync_<state>[:<reason>]` (the newest sync ended `failed`, `partial`,
          `blocked` or `cancelled`) and `stale`. With `dataset_id`, only the
          sources whose newest sync wrote to that dataset.
        - **datasets** (list): the datasets the caller can read: `{dataset_id,
          name, state, search_level, searchable, graph_ready, message,
          indexing_status, cognify_status, error_class, error_message,
          last_built_at}`, as `GET /datasets/status/memory` reports them, plus
          the time of the newest completed run that built the dataset (adding
          or indexing data is not a build).
        - **failed_runs** (list): every failed run in the window that is not a
          recall, a search or a source sync (remember, improve, pipelines):
          `{name, error_class, count, last_failed_at}`. A source's newest sync
          speaks for it under `sources`.
        """
        from cognee.modules.operations.memory_reports import memory_report

        stale_after = timedelta(hours=stale_after_hours) if stale_after_hours else None
        return await memory_report("health", user.id, since, until, dataset_id, stale_after)

    @router.get("/spans")
    async def get_spans(user: User = Depends(get_authenticated_user)):
        """Return the caller's and their own agents' traces from the in-memory buffer.

        A trace belongs to the users its requests authenticated as
        (``bind_trace_owner``); one with no owner is returned to nobody.
        """
        try:
            from cognee.modules.observability.trace_context import is_tracing_enabled
            from cognee.modules.observability.tracing import get_exporter

            # Lazily initialize tracing if enabled but not yet set up
            # (exporter is None until first span or explicit enable_tracing call)
            is_tracing_enabled()

            exporter = get_exporter()
            if exporter is None:
                return []

            visible_ids = {str(user_id) for user_id in await get_visible_user_ids(user.id)}
            visible_traces = exporter.get_traces_owned_by(visible_ids)

            result = []
            for trace_id, spans in visible_traces.items():
                # Spans are buffered as they finish, children before their
                # parent, so the root is the span without a parent, not spans[0].
                root = next(
                    (s for s in spans if s.get("parent_span_id") is None),
                    min(spans, key=lambda s: s.get("start_time_ns") or 0, default=None),
                )
                duration = max((s.get("duration_ms", 0) for s in spans), default=0)
                result.append(
                    {
                        "trace_id": trace_id,
                        "root_name": root.get("name") if root else None,
                        "duration_ms": duration,
                        "span_count": len(spans),
                        "status": root.get("status") if root else None,
                        "spans": spans,
                    }
                )

            return result
        except CogneeApiError:
            raise
        except Exception:
            logger.exception("Failed to retrieve activity traces")
            return JSONResponse(
                status_code=500,
                content={"error": "Unable to retrieve activity traces."},
            )

    @router.get("/users")
    async def get_tenant_users(user: User = Depends(get_authenticated_user)):
        """Return users in the caller's tenant as [{"id", "email", "roles"}].

        Requires user-management permission in that tenant (tenant owner or an
        admin role); a denial propagates as 403. A caller outside any tenant
        (single-user/local mode) has no tenant to list and gets [].
        """
        from cognee.modules.users.tenants.methods import get_users_in_tenant

        if user.tenant_id is None:
            return []

        return await get_users_in_tenant(user.tenant_id, user)

    @router.get("/agents")
    async def get_agents(user: User = Depends(get_authenticated_user)):
        """Return the caller and the agents they own (``parent_user_id == caller``).

        Every query below is scoped to that id set, so nothing about other
        users — accounts, key counts or activity — is read or returned.
        """
        from datetime import datetime, timedelta, timezone

        from sqlalchemy import func, select

        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.modules.data.models.Data import Data
        from cognee.modules.search.models.Query import Query
        from cognee.modules.users.models import User
        from cognee.modules.users.models.UserApiKey import UserApiKey

        visible_ids = await get_visible_user_ids(user.id)

        db_engine = get_relational_engine()
        async with db_engine.get_async_session() as session:
            # The caller plus their agents (agents have @cognee.agent emails)
            users_q = select(User).filter(User.is_active.is_(True), User.id.in_(visible_ids))
            users_result = await session.execute(users_q)
            all_users = users_result.scalars().all()

            # Count API keys per user
            keys_q = (
                select(UserApiKey.user_id, func.count().label("key_count"))
                .filter(UserApiKey.user_id.in_(visible_ids))
                .group_by(UserApiKey.user_id)
            )
            keys_result = await session.execute(keys_q)
            key_counts = {str(row.user_id): row.key_count for row in keys_result}

            # Get latest data ingestion per user
            data_created_q = (
                select(Data.owner_id, func.max(Data.created_at).label("ts"))
                .filter(Data.owner_id.in_(visible_ids))
                .group_by(Data.owner_id)
            )
            data_created_result = await session.execute(data_created_q)
            last_active_map = {
                str(row.owner_id): row.ts for row in data_created_result if row.owner_id
            }

            # Get latest data access per user
            data_accessed_q = (
                select(Data.owner_id, func.max(Data.last_accessed).label("ts"))
                .filter(Data.last_accessed.isnot(None), Data.owner_id.in_(visible_ids))
                .group_by(Data.owner_id)
            )
            data_accessed_result = await session.execute(data_accessed_q)
            for row in data_accessed_result:
                if not row.owner_id:
                    continue
                uid = str(row.owner_id)
                if uid not in last_active_map or (row.ts and row.ts > last_active_map[uid]):
                    last_active_map[uid] = row.ts

            # Get latest search query per user
            search_q = (
                select(Query.user_id, func.max(Query.created_at).label("ts"))
                .filter(Query.user_id.in_(visible_ids))
                .group_by(Query.user_id)
            )
            search_result = await session.execute(search_q)
            for row in search_result:
                if not row.user_id:
                    continue
                uid = str(row.user_id)
                if uid not in last_active_map or (row.ts and row.ts > last_active_map[uid]):
                    last_active_map[uid] = row.ts

        now = datetime.now(timezone.utc)
        live_cutoff = now - timedelta(minutes=30)

        agents = []
        for u in all_users:
            email = u.email or ""
            is_agent = email.endswith("@cognee.agent")
            is_default = email == "default_user@example.com"

            # Parse agent type from email
            # Internal email format: "sanitized-name+{parent_user_id}@cognee.agent"
            # The +{parent_user_id} suffix ensures uniqueness across users but
            # must be stripped for display purposes. An agent the plugin
            # provision route minted carries "+plugin.{parent_user_id}" instead
            # (see cognee.modules.integrations.agent_identity); the tag is
            # not part of the id.
            # Legacy agents used "-" throughout, so we fall back to rsplit("-", 1)
            # when no "+" is present and the suffix looks like a hex UUID fragment.
            if is_agent:
                local_part = email.split("@")[0]
                if "+" in local_part:
                    # Current format: name+user_id
                    display_name, agent_short_id = local_part.rsplit("+", 1)
                    agent_short_id = agent_short_id.removeprefix(PLUGIN_EMAIL_TAG)
                elif "-" in local_part:
                    # Legacy format: name-part-of-uuid — strip UUID suffix
                    prefix, suffix = local_part.rsplit("-", 1)
                    if len(suffix) >= 8 and all(c in "0123456789abcdef" for c in suffix):
                        display_name, agent_short_id = prefix, suffix
                    else:
                        display_name, agent_short_id = local_part, ""
                else:
                    display_name, agent_short_id = local_part, ""
                agent_type = display_name.replace("-", " ").replace("_", " ")
            else:
                agent_type = "Human User" if is_default else email.split("@")[0]
                agent_short_id = ""

            api_key_count = key_counts.get(str(u.id), 0)
            last_active = last_active_map.get(str(u.id))

            # Determine status based on actual activity
            if last_active and last_active.tzinfo is None:
                last_active = last_active.replace(tzinfo=timezone.utc)

            if last_active and last_active > live_cutoff:
                status = "LIVE"
            elif last_active:
                status = "INACTIVE"
            else:
                status = "NEVER_CONNECTED"

            agents.append(
                {
                    "id": str(u.id),
                    "email": email,
                    "agent_type": agent_type,
                    "agent_short_id": agent_short_id,
                    "is_agent": is_agent,
                    "is_default": is_default,
                    "status": status,
                    "api_key_count": api_key_count,
                    "created_at": u.created_at.isoformat()
                    if hasattr(u, "created_at") and u.created_at
                    else None,
                    "last_active": last_active.isoformat() if last_active else None,
                }
            )

        return agents

    @router.get("/export/{dataset_id}")
    async def export_dataset_markdown(dataset_id: UUID, user=Depends(get_authenticated_user)):
        """Export a dataset's knowledge graph as a Markdown memory report.

        ## Path Parameters
        - **dataset_id** (UUID): UUID of the dataset (from GET /api/v1/datasets).
        """
        from datetime import datetime, timezone

        from fastapi.responses import Response
        from sqlalchemy import select

        from cognee.infrastructure.databases.relational import get_relational_engine
        from cognee.modules.data.models.Data import Data
        from cognee.modules.data.models.Dataset import Dataset
        from cognee.modules.graph.methods import get_formatted_graph_data

        dataset_ids = await get_specific_user_permission_datasets(user.id, "read", [dataset_id])
        dataset_id = dataset_ids[0].id

        db_engine = get_relational_engine()

        # Get dataset info
        async with db_engine.get_async_session() as session:
            ds_result = await session.execute(select(Dataset).filter(Dataset.id == dataset_id))
            dataset = ds_result.scalar_one_or_none()
            if not dataset:
                return Response(content="Dataset not found", status_code=404)

            # Get documents (dataset-scoped rows)
            docs_result = await session.execute(select(Data).filter(Data.dataset_id == dataset_id))
            docs = docs_result.scalars().all()

        # Get graph data
        try:
            graph = await get_formatted_graph_data(dataset_id, user)
            nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
            edges = graph.get("edges", []) if isinstance(graph, dict) else []
        except Exception:
            logger.debug(
                "Ignoring exception in get_activity_router.export_dataset_markdown", exc_info=True
            )
            nodes, edges = [], []

        # Build markdown
        now = datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")
        ds_name = dataset.name or str(dataset_id)

        # Categorize nodes
        entities = [n for n in nodes if n.get("type") == "Entity"]
        summaries = [n for n in nodes if n.get("type") == "TextSummary"]
        other_nodes = [
            n
            for n in nodes
            if n.get("type") not in ("Entity", "TextSummary", "DocumentChunk", "TextDocument")
        ]

        lines = []
        lines.append(f"# Dataset: {ds_name}")
        lines.append("")
        lines.append(
            f"Exported: {now} | {len(docs)} documents | {len(entities)} entities | {len(edges)} relationships"
        )
        lines.append("")

        # Summaries
        if summaries:
            lines.append("## Summaries")
            lines.append("")
            for s in summaries:
                text = s.get("properties", {}).get("text", "")
                if text:
                    lines.append(f"> {text}")
                    lines.append("")

        # Entities
        if entities:
            lines.append("## Entities")
            lines.append("")
            lines.append("| Entity | Description |")
            lines.append("|--------|-------------|")
            for e in entities:
                label = e.get("label", "?")
                desc = e.get("properties", {}).get("description", "")
                # Escape pipes in markdown
                label = label.replace("|", "\\|")
                desc = desc.replace("|", "\\|").replace("\n", " ")
                lines.append(f"| {label} | {desc} |")
            lines.append("")

        # Relationships
        if edges:
            # Build label lookup
            node_labels = {n.get("id"): n.get("label", n.get("id", "?")[:12]) for n in nodes}
            lines.append("## Relationships")
            lines.append("")
            lines.append("| Source | Relationship | Target |")
            lines.append("|--------|-------------|--------|")
            for e in edges:
                src = node_labels.get(e.get("source"), e.get("source", "?")[:12])
                tgt = node_labels.get(e.get("target"), e.get("target", "?")[:12])
                rel = e.get("label", "related_to")
                src = src.replace("|", "\\|")
                tgt = tgt.replace("|", "\\|")
                rel = rel.replace("|", "\\|")
                lines.append(f"| {src} | {rel} | {tgt} |")
            lines.append("")

        # Documents
        if docs:
            lines.append("## Documents")
            lines.append("")
            for d in docs:
                name = d.name or "unnamed"
                ext = (d.extension or "").upper()
                created = d.created_at.strftime("%b %d, %Y") if d.created_at else "?"
                lines.append(f"- **{name}** ({ext}, {created})")
            lines.append("")

        # Other node types
        if other_nodes:
            lines.append("## Other Nodes")
            lines.append("")
            for n in other_nodes:
                ntype = n.get("type", "?")
                label = n.get("label", "?")
                lines.append(f"- [{ntype}] {label}")
            lines.append("")

        markdown = "\n".join(lines)
        filename = f"{ds_name}-memory-export.md"

        return Response(
            content=markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return router
