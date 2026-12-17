from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from threading import RLock
from uuid import UUID

from pydantic import ValidationError

from cognee.modules.agents.models import (
    AgentConnection,
    AgentConnectionType,
    AgentDatasetRef,
    AgentMemoryMode,
    AgentSource,
    MemorySourceType,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger("agents.registry")

AGENT_CONFIG_NAME = "agent_configuration"

_registered_agent_connections: dict[str, AgentConnection] = {}
_registry_lock = RLock()


def classify_memory_source_type(name: str | None) -> MemorySourceType:
    normalized = (name or "").lower()
    if "brain" in normalized:
        return "company_brain"
    if "wiki" in normalized:
        return "knowledge_wiki"
    if "project" in normalized:
        return "project_dataset"
    return "dataset"


def derive_memory_mode(
    *,
    with_memory: bool = False,
    with_session_memory: bool = False,
    save_session_traces: bool = False,
) -> AgentMemoryMode:
    if with_memory and (with_session_memory or save_session_traces):
        return "hybrid"
    if with_memory:
        return "cognee"
    if with_session_memory or save_session_traces:
        return "session"
    return "none"


def derive_connection_type(
    *,
    origin_function: str | None = None,
    session_id: str | None = None,
    source: str | None = None,
) -> AgentConnectionType:
    source_lower = (source or "").lower()
    if source_lower in {"mcp", "api", "api_key", "serve", "workflow", "sdk"}:
        if source_lower == "serve":
            return "api"
        if source_lower == "api_key":
            return "api"
        return source_lower  # type: ignore[return-value]

    text = f"{origin_function or ''} {session_id or ''}".lower()
    if "claude" in text or "claude_code" in text or (session_id or "").lower().startswith("cc_"):
        return "claude_code"
    if "codex" in text:
        return "codex"
    if "slack" in text:
        return "slack"
    if "mcp" in text:
        return "mcp"
    return "sdk" if origin_function else "unknown"


def build_agent_connection_id(
    *,
    agent_session_name: str,
    user_id: str | None = None,
) -> str:
    identity = f"{agent_session_name}|{user_id or ''}"
    digest = hashlib.blake2s(identity.encode("utf-8"), digest_size=8).hexdigest()
    base = re.sub(r"[^a-zA-Z0-9_-]+", "-", agent_session_name).strip("-")
    base = base[-48:] if len(base) > 48 else base
    return f"{base or 'agent'}-{digest}"


def _normalize_datasets(datasets: Iterable[AgentDatasetRef | dict] | None) -> list[AgentDatasetRef]:
    normalized = []
    for dataset in datasets or []:
        if isinstance(dataset, AgentDatasetRef):
            ref = dataset
        else:
            ref = AgentDatasetRef(**dataset)
        if ref.type == "dataset":
            ref = ref.model_copy(update={"type": classify_memory_source_type(ref.name)})
        normalized.append(ref)
    return normalized


async def _persist_agent_connection(user_id: UUID, connection: AgentConnection) -> None:
    from cognee.modules.users.methods.get_principal_configuration import (
        get_principal_all_configuration,
    )
    from cognee.modules.users.methods.store_principal_configuration import (
        store_principal_configuration,
    )

    all_configs = await get_principal_all_configuration(user_id)
    existing_config = {}
    for config in all_configs:
        if config.get("name") == AGENT_CONFIG_NAME:
            existing_config = config.get("configuration", {})
            break

    agents = existing_config.get("agents", {})
    agents[connection.id] = connection.model_dump(mode="json")

    await store_principal_configuration(
        principal_id=user_id,
        name=AGENT_CONFIG_NAME,
        configuration={**existing_config, "agents": agents},
    )


async def register_agent_connection(
    *,
    agent_session_name: str,
    connection_type: AgentConnectionType = "unknown",
    memory_mode: AgentMemoryMode = "unknown",
    source: AgentSource = "api",
    agent_id: str | None = None,
    origin_function: str | None = None,
    user_id: UUID | None = None,
    tenant_id: UUID | None = None,
    session_id: str | None = None,
    datasets: Iterable[AgentDatasetRef | dict] | None = None,
    status: str = "active",
    last_active_at: datetime | None = None,
    metadata: dict | None = None,
) -> AgentConnection:
    dataset_refs = _normalize_datasets(datasets)
    resolved_agent_id = agent_id or build_agent_connection_id(
        agent_session_name=agent_session_name,
        user_id=str(user_id) if user_id is not None else None,
    )
    connection = AgentConnection(
        id=resolved_agent_id,
        agent_session_name=agent_session_name,
        type=connection_type,
        memory_mode=memory_mode,
        session_id=session_id,
        user_id=user_id,
        tenant_id=tenant_id,
        datasets=dataset_refs,
        last_active_at=last_active_at or datetime.now(timezone.utc),
        status=status if status in {"active", "inactive", "unknown"} else "unknown",
        source=source,
        origin_function=origin_function,
        metadata=metadata or {},
    )

    with _registry_lock:
        existing = _registered_agent_connections.get(connection.id)
        if existing:
            merged_metadata = {**existing.metadata, **connection.metadata}
            connection = connection.model_copy(update={"metadata": merged_metadata})
        _registered_agent_connections[connection.id] = connection

    if user_id:
        await _persist_agent_connection(user_id, connection)

    if user_id and session_id:
        # Attribute the session to this connection in the relational store
        # (fill-if-null), so agent↔session attribution survives registry
        # restarts and is joinable by SQL. Best-effort: the session_records
        # table is optional for registry correctness.
        try:
            from cognee.modules.session_lifecycle.metrics import set_session_agent

            await set_session_agent(session_id=session_id, user_id=user_id, agent_id=connection.id)
        except Exception as error:  # — attribution must not break registration
            logger.debug("Session agent attribution skipped: %s", error, exc_info=True)

    return connection


def list_registered_agent_connections() -> list[AgentConnection]:
    with _registry_lock:
        return list(_registered_agent_connections.values())


def persisted_agent_connections_from_configs(
    user_id: UUID, configs: Iterable[dict], active_only: bool = True
) -> list[AgentConnection]:
    """The agent connections stored in ``user_id``'s configuration records.

    ``configs`` are the records :func:`get_principals_all_configuration`
    returns for that one owner; only the ``AGENT_CONFIG_NAME`` ones hold
    connections. The blob is writable by its owner through the public
    configuration endpoint, so an entry is only trusted for the user whose
    configuration holds it. Otherwise anyone could name another user here
    and read their sessions.
    """
    agents: list[AgentConnection] = []
    for config in configs:
        if config.get("name") != AGENT_CONFIG_NAME:
            continue
        agents_dict = config.get("configuration", {}).get("agents", {})
        for data in agents_dict.values():
            try:
                connection = AgentConnection(**data)
            except ValidationError:
                logger.debug(
                    "Skipping malformed agent connection of user %s", user_id, exc_info=True
                )
                continue
            if connection.user_id != user_id:
                continue
            if not active_only or connection.status == "active":
                agents.append(connection)
    return agents


async def list_persisted_agent_connections(
    user_ids: list[UUID], active_only: bool = True
) -> list[AgentConnection]:
    """Active (or all) persisted connections of ``user_ids``, in that order, in one read."""
    from cognee.modules.users.methods.get_principal_configuration import (
        get_principals_all_configuration,
    )

    configs_by_owner = await get_principals_all_configuration(user_ids)
    agents: list[AgentConnection] = []
    for user_id in user_ids:
        agents.extend(
            persisted_agent_connections_from_configs(
                user_id, configs_by_owner.get(user_id, []), active_only
            )
        )
    return agents


def _remove_from_registry(user_id: UUID) -> None:
    with _registry_lock:
        to_remove = [
            key
            for key, conn in _registered_agent_connections.items()
            if conn.user_id is not None and conn.user_id == user_id
        ]
        for key in to_remove:
            del _registered_agent_connections[key]


def _remove_connection_from_registry(connection_id: str) -> None:
    with _registry_lock:
        _registered_agent_connections.pop(connection_id, None)


async def deactivate_agent_connection(user_id: UUID, connection_id: str) -> None:
    _remove_connection_from_registry(connection_id)
    await _deactivate_persisted_connection(user_id, connection_id)


async def delete_user_agent_connections(user_id: UUID) -> None:
    _remove_from_registry(user_id)
    await _delete_persisted_agent_connections(user_id)


async def _deactivate_persisted_connection(user_id: UUID, connection_id: str) -> None:
    from cognee.modules.users.methods.get_principal_configuration import (
        get_principal_all_configuration,
    )
    from cognee.modules.users.methods.store_principal_configuration import (
        store_principal_configuration,
    )

    all_configs = await get_principal_all_configuration(user_id)
    for config in all_configs:
        if config.get("name") == AGENT_CONFIG_NAME:
            existing_config = config.get("configuration", {})
            agents = existing_config.get("agents", {})
            if connection_id in agents:
                agents[connection_id]["status"] = "inactive"
                await store_principal_configuration(
                    principal_id=user_id,
                    name=AGENT_CONFIG_NAME,
                    configuration={**existing_config, "agents": agents},
                )
            return


async def _delete_persisted_agent_connections(user_id: UUID) -> None:
    from cognee.modules.users.methods.get_principal_configuration import (
        get_principal_all_configuration,
    )
    from cognee.modules.users.methods.store_principal_configuration import (
        store_principal_configuration,
    )

    all_configs = await get_principal_all_configuration(user_id)
    for config in all_configs:
        if config.get("name") == AGENT_CONFIG_NAME:
            existing_config = config.get("configuration", {})
            existing_config.pop("agents", None)
            await store_principal_configuration(
                principal_id=user_id,
                name=AGENT_CONFIG_NAME,
                configuration=existing_config,
            )
            return


def clear_registered_agent_connections() -> None:
    with _registry_lock:
        _registered_agent_connections.clear()


async def invalidate_agent_connections_for_dataset(
    dataset_id: UUID,
    session_ids: Iterable[str] = (),
    user_ids: Iterable[UUID] = (),
) -> int:
    """Unbind a deleted dataset from registered and persisted agent connections,
    and mark connections bound to its invalidated sessions (or left with no
    datasets) as inactive."""
    ds_id_str = str(dataset_id)
    session_id_set = {s for s in session_ids if s}
    affected_users: set[UUID] = {
        UUID(str(u)) if not isinstance(u, UUID) else u for u in user_ids if u is not None
    }
    invalidated = 0

    with _registry_lock:
        for conn_id, conn in list(_registered_agent_connections.items()):
            had_ds = any(d.id == ds_id_str for d in conn.datasets)
            had_session = bool(conn.session_id and conn.session_id in session_id_set)
            if not had_ds and not had_session:
                continue
            remaining_ds = [d for d in conn.datasets if d.id != ds_id_str]
            new_status = (
                "inactive" if (had_session or (had_ds and not remaining_ds)) else conn.status
            )
            _registered_agent_connections[conn_id] = conn.model_copy(
                update={"datasets": remaining_ds, "status": new_status}
            )
            if conn.user_id is not None:
                affected_users.add(conn.user_id)
            invalidated += 1

    if affected_users:
        from cognee.modules.users.methods.get_principal_configuration import (
            get_principal_all_configuration,
        )
        from cognee.modules.users.methods.store_principal_configuration import (
            store_principal_configuration,
        )

        for uid in affected_users:
            try:
                all_configs = await get_principal_all_configuration(uid)
                for config in all_configs:
                    if config.get("name") != AGENT_CONFIG_NAME:
                        continue
                    existing_config = config.get("configuration", {})
                    agents = existing_config.get("agents", {})
                    changed = False
                    for cdata in list(agents.values()):
                        if not isinstance(cdata, dict):
                            continue
                        ds_list = cdata.get("datasets") or []
                        had_ds = any(
                            isinstance(d, dict) and d.get("id") == ds_id_str for d in ds_list
                        )
                        had_sess = bool(cdata.get("session_id") in session_id_set)
                        if not had_ds and not had_sess:
                            continue
                        rem_ds = [
                            d
                            for d in ds_list
                            if not (isinstance(d, dict) and d.get("id") == ds_id_str)
                        ]
                        cdata["datasets"] = rem_ds
                        if had_sess or (had_ds and not rem_ds):
                            cdata["status"] = "inactive"
                        changed = True
                    if changed:
                        await store_principal_configuration(
                            principal_id=uid,
                            name=AGENT_CONFIG_NAME,
                            configuration={**existing_config, "agents": agents},
                        )
            except Exception as error:
                logger.debug(
                    "Persisted agent connection invalidation skipped for user %s: %s",
                    uid,
                    error,
                    exc_info=True,
                )

    return invalidated
