"""SDK surface for managing authorized tool connections.

Exposed as ``cognee.tools``:

    await cognee.tools.register_sql_connection(
        name="analytics",
        connection_string="postgresql://ro_user:pw@host:5432/analytics",
    )
    await cognee.tools.list_sql_connections()
    await cognee.tools.remove_sql_connection("analytics")

Connections registered here become usable via
``cognee.recall(query, scope=["tools"])`` once ``TOOL_CALLS_ENABLED=true``.
Recall then queries the live source database alongside the other requested
sources: for each connection, the LLM writes a SELECT from the
introspected schema, and cognee validates and runs it in a rolled-back
transaction. The rows come back as ``source="tools"`` entries.
``recall(..., tools_trigger="on_empty")`` queries the databases only when the
other requested sources return nothing.

Write-back is a separate opt-in (``TOOL_WRITE_CALLS_ENABLED=true`` plus
``allow_writes=True`` on the connection) with a propose → review → apply
lifecycle: :func:`propose_sql_write`, :func:`list_write_proposals`, then
:func:`apply_write_proposal` or :func:`reject_write_proposal`.

Every function acts for ``user`` (the default user when ``None``). Registered
connections and proposals are scoped to that user: an unknown name or proposal
and one owned by another user produce the same not-found error.
Deployment-level ``TOOL_SQL_CONNECTIONS`` entries are visible to every user.
"""

from typing import Any


async def _resolve_user_id(user: object | None):
    from cognee.modules.users.methods import get_default_user

    if user is None:
        user = await get_default_user()
    return user.id


async def register_sql_connection(
    name: str,
    connection_string: str,
    *,
    provider: str | None = None,
    allowed_tables: list[str] | None = None,
    max_rows: int | None = None,
    description: str | None = None,
    allow_writes: bool = False,
    user: object | None = None,
) -> dict[str, Any]:
    """Register (or replace) an authorized external SQL database for the user.

    The connection string is encrypted at rest and never returned by any
    listing or recall response. Use a database role that only has SELECT
    grants — cognee additionally enforces read-only execution, but the
    role is the final safety layer.

    Registering again under the same ``name`` replaces the stored connection.
    A user-registered connection hides a deployment-level
    ``TOOL_SQL_CONNECTIONS`` entry with the same name.

    Set ``allow_writes=True`` (with a role that has UPDATE grants) to opt
    this connection into approval-gated write-back: correction proposals
    drafted via :func:`propose_sql_write` and applied only by an explicit
    :func:`apply_write_proposal` call. Recall reads never need it.

    Args:
        name: Name used by ``recall(tool_connections=[...])``, by
            :func:`propose_sql_write` and by :func:`remove_sql_connection`.
        connection_string: Database URL. Only Postgres and SQLite are supported.
        provider: ``"postgres"`` or ``"sqlite"``; ``None`` infers it from the URL scheme.
        allowed_tables: Limits the tables whose schema the LLM sees when
            drafting queries. Write proposals must also target one of these tables.
            ``None`` exposes every table (up to ``TEXT_TO_SQL_MAX_SCHEMA_TABLES``).
        max_rows: Row limit for each recall query; ``None`` uses
            ``TEXT_TO_SQL_MAX_ROWS`` (default 100).
        description: Free-text note returned by :func:`list_sql_connections`.

    Returns:
        The stored connection without the connection string: ``name``,
        ``provider``, ``allowed_tables``, ``max_rows``, ``description``,
        ``allow_writes`` and ``origin="user"``.

    Raises:
        ToolError: ``name`` is empty or the provider is unsupported.
        RuntimeError: No credential encryption key is configured
            (``INTEGRATION_CREDENTIALS_KEYS``, or the legacy single-key
            ``INTEGRATION_CREDENTIALS_KEY``); the connection string is never
            stored in plaintext.
    """
    from cognee.modules.tools.connections import register_tool_connection

    user_id = await _resolve_user_id(user)
    return await register_tool_connection(
        user_id,
        name,
        connection_string,
        provider=provider,
        allowed_tables=allowed_tables,
        max_rows=max_rows,
        description=description,
        allow_writes=allow_writes,
    )


async def list_sql_connections(user: object | None = None) -> list[dict[str, Any]]:
    """The user's authorized connections (plus deployment-level ones), without secrets.

    These are the connections that ``recall(scope=["tools"])`` queries when
    ``tool_connections`` is ``None``. Each entry has an ``origin`` of ``"user"``
    or ``"env"`` (from ``TOOL_SQL_CONNECTIONS``, visible to every user).
    """
    from cognee.modules.tools.connections import list_tool_connections

    user_id = await _resolve_user_id(user)
    return await list_tool_connections(user_id)


async def remove_sql_connection(name: str, user: object | None = None) -> bool:
    """Remove an authorized connection. Returns False when nothing matched.

    Only user-registered connections are removed; deployment-level
    ``TOOL_SQL_CONNECTIONS`` entries stay configured.
    """
    from cognee.modules.tools.connections import delete_tool_connection

    user_id = await _resolve_user_id(user)
    return await delete_tool_connection(user_id, name)


async def propose_sql_write(
    connection: str,
    instruction: str,
    *,
    evidence: dict[str, Any] | None = None,
    user: object | None = None,
) -> dict[str, Any]:
    """Draft a correction UPDATE as a reviewable proposal — nothing executes.

    Requires ``TOOL_WRITE_CALLS_ENABLED=true`` and a connection registered
    with ``allow_writes=True``. The returned proposal carries the drafted
    SQL and a dry-run affected-row estimate; apply it after review with
    :func:`apply_write_proposal`.

    The LLM drafts one UPDATE from ``instruction`` and the connection's schema.
    Cognee accepts only a single UPDATE with a WHERE clause, on one of the
    connection's ``allowed_tables`` when those are set. It then executes the
    UPDATE in a transaction that is always rolled back to count the affected
    rows. Failed drafts are retried with the error as feedback, for up to
    ``TEXT_TO_SQL_MAX_ATTEMPTS`` attempts in total.

    Args:
        connection: Name of a registered or deployment-level connection.
        instruction: The correction to make, in natural language.
        evidence: Optional facts that support the correction (for example,
            recall results). They are passed to the LLM prompt and stored on
            the proposal for review.

    Returns:
        The stored proposal with ``status="proposed"``: ``proposal_id``, ``sql``,
        ``target_table``, ``estimated_rows``, ``instruction`` and ``evidence``.

    Raises:
        ToolCallsDisabledError: ``TOOL_CALLS_ENABLED`` or ``TOOL_WRITE_CALLS_ENABLED``
            is off.
        ToolWriteNotAllowedError: The connection was not registered with
            ``allow_writes=True``.
        ToolConnectionNotFoundError: No such connection for this user.
        ToolError: The database exposes no readable tables, the LLM judged the
            correction impossible as a single UPDATE, or no valid draft was
            produced within the attempt limit.
    """
    from cognee.modules.tools.text_to_sql import propose_sql_write as _propose

    user_id = await _resolve_user_id(user)
    return await _propose(user_id, connection, instruction, evidence=evidence)


async def list_write_proposals(
    status: str | None = None, user: object | None = None
) -> list[dict[str, Any]]:
    """The user's write proposals, optionally filtered by status.

    ``status`` is one of ``"proposed"``, ``"applied"``, ``"rejected"`` or ``"failed"``;
    ``None`` returns all. Newest proposals come first. Use ``status="proposed"`` to
    list the proposals that still await review.
    """
    from cognee.modules.tools.text_to_sql import list_write_proposals as _list

    user_id = await _resolve_user_id(user)
    return await _list(user_id, status=status)


async def apply_write_proposal(proposal_id, user: object | None = None) -> dict[str, Any]:
    """Execute a reviewed proposal against its source database.

    This is the ONLY path that commits a write. Rolls back (and marks the
    proposal failed) when the affected rowcount exceeds the configured cap
    or no longer matches the dry-run estimate.

    The write gates (both feature flags and ``allow_writes``) are checked again
    at apply time, because they may have changed since the proposal was drafted.
    The cap is ``TEXT_TO_SQL_MAX_AFFECTED_ROWS`` (default 50). A rowcount that
    differs from the estimate means the data changed since review; propose
    again to get a fresh estimate.

    Returns:
        The updated proposal. ``status="applied"`` includes ``applied_rows``;
        ``status="failed"`` includes the rollback reason in ``error``. Execution
        errors are recorded this way rather than raised.

    Raises:
        ToolError: The proposal is not in the ``"proposed"`` status.
        ToolConnectionNotFoundError: No such proposal or connection for this user.
        ToolCallsDisabledError, ToolWriteNotAllowedError: A write gate is now closed.
    """
    from uuid import UUID

    from cognee.modules.tools.text_to_sql import apply_write_proposal as _apply

    user_id = await _resolve_user_id(user)
    if not isinstance(proposal_id, UUID):
        proposal_id = UUID(str(proposal_id))
    return await _apply(user_id, proposal_id)


async def reject_write_proposal(proposal_id, user: object | None = None) -> dict[str, Any]:
    """Mark a proposal rejected so it can never be applied.

    Only ``"proposed"`` proposals can be rejected; others raise ``ToolError``. The
    rejected proposal stays visible through :func:`list_write_proposals`.
    """
    from uuid import UUID

    from cognee.modules.tools.text_to_sql import reject_write_proposal as _reject

    user_id = await _resolve_user_id(user)
    if not isinstance(proposal_id, UUID):
        proposal_id = UUID(str(proposal_id))
    return await _reject(user_id, proposal_id)
