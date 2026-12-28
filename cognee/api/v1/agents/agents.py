from __future__ import annotations

from uuid import UUID

from cognee.modules.agents.agent_mode import register_agent, unregister_agent
from cognee.modules.agents.create_agent import create_agent
from cognee.modules.agents.delete_agent import delete_agent
from cognee.modules.agents.get_agent import get_agent
from cognee.modules.agents.list_agents import list_agents
from cognee.modules.agents.models import (
    AgentConnectionType,
    AgentMemoryMode,
    AgentSource,
    RegisterAgentRequest,
    UnregisterAgentRequest,
)
from cognee.modules.agents.operations import (
    RangeLiteral,
    get_agent_connection_detail,
    list_agent_connections,
)
from cognee.modules.data.methods import get_authorized_dataset, get_datasets_by_name
from cognee.modules.users.exceptions import PermissionDeniedError
from cognee.modules.users.methods import get_default_user
from cognee.modules.users.models import User
from cognee.modules.users.permissions.methods import give_permission_on_dataset


def _display_email(email: str) -> str:
    """Convert an internal agent email to its display form.

    Internal agent emails are minted as ``{slug}+{parent_id}@cognee.agent``;
    this strips the ``+{parent_id}`` segment to produce ``{slug}@cognee.agent``.
    """
    local, _, domain = email.partition("@")
    slug = local.split("+", 1)[0]
    return f"{slug}@{domain}"


async def _can_write(user: User, dataset_id: UUID) -> bool:
    """Whether ``user`` holds write permission on the dataset."""
    try:
        return await get_authorized_dataset(user, dataset_id, "write") is not None
    except PermissionDeniedError:
        return False


class agents:
    """
    Agent management namespace for Cognee.

    All methods are static and provide operations for creating, listing,
    inspecting, and deleting agents, as well as registering and listing
    agent connections. Permission scoping is enforced per acting user.

    The namespace covers two related concepts:

    - An **agent** is a child user of the acting user, with its own API key.
      An external agent process that authenticates with that key gets its own
      identity and only the dataset access granted to it, instead of sharing
      its owner's credentials.
    - An **agent connection** is a named record of an agent session that a
      user registers. It is stored in the registering user's configuration and
      records the client type, memory mode, session id and datasets.
      ``list_connections`` shows what each agent is connected to, and with a
      ``session_id``, ``get_connection`` also returns the recent activity of
      that session. When ``COGNEE_AGENT_MODE=true``, registered connections
      also keep the server alive: after the first registration, it shuts down
      once no connections remain.

    A user sees the connections that the user and its child agents
    registered. Every method uses the default user when ``user`` is omitted.

    Example:
        ```python
        import cognee

        # Create an agent with read/write on a dataset
        agent = await cognee.agents.create("my-agent", datasets=["my_project"])

        # List your agents
        all_agents = await cognee.agents.list()

        # Register an agent connection
        connection = await cognee.agents.register("session-1")
        ```
    """

    @staticmethod
    async def create(
        name: str,
        datasets: list[str | UUID] | None = None,
        user: User | None = None,
    ) -> dict:
        """Create an agent user owned by ``user`` and return its new API key.

        The agent gets the same access as ``user`` on each dataset in
        ``datasets``: read, and write where ``user`` can write. A process using
        its API key then works with those datasets under the agent's own
        identity. Every dataset is resolved and checked before the agent is
        created; a failed check leaves no agent, API key or partial grant behind.

        Args:
            name: Agent name. It is lowercased and spaces become hyphens; the
                result names the agent's email and labels its API key.
            datasets: Dataset ids, or names of datasets owned by ``user``. A
                dataset shared with ``user`` must be given by id. ``user``
                needs read permission on each one; the agent gets write only
                on the datasets ``user`` can write.
            user: Owner of the new agent. An agent cannot create agents.

        Returns:
            ``agent_id``, ``agent_email`` (display form ``{name}@cognee.agent``)
            and ``agent_api_key``. ``list`` and ``get`` do not return the API key.

        Raises:
            ValueError: A dataset name matches no dataset of ``user``.
            PermissionDeniedError: ``user`` cannot read a requested dataset,
                or ``user`` is itself an agent.
        """
        if user is None:
            user = await get_default_user()

        # Resolve and authorize EVERY requested dataset before minting the agent.
        # Doing this first means a failed authorization never leaves an orphaned
        # agent user with a live API key (and no partial dataset grants).
        grants: list[tuple[UUID, tuple[str, ...]]] = []
        for entry in datasets or []:
            # Resolve the entry to a dataset id (UUID).
            try:
                dataset_id = UUID(str(entry))
            except ValueError:
                matched = await get_datasets_by_name(str(entry), user.id)
                if not matched:
                    raise ValueError(f"Dataset '{entry}' not found.") from None
                dataset_id = UUID(str(matched[0].id))

            # Verify the CALLING user is authorized read on the dataset BEFORE
            # granting the new agent any access.
            authorized_dataset = await get_authorized_dataset(user, dataset_id, "read")
            if authorized_dataset is None:
                raise PermissionDeniedError(f"Dataset {dataset_id} not accessible.")

            # The agent mirrors the user's access: write only where the user writes.
            permissions = ("read", "write") if await _can_write(user, dataset_id) else ("read",)
            grants.append((dataset_id, permissions))

        agent_user, agent_api_key = await create_agent(name, user)

        for dataset_id, permissions in grants:
            for permission in permissions:
                await give_permission_on_dataset(agent_user, dataset_id, permission)

        return {
            "agent_id": str(agent_user.id),
            "agent_email": _display_email(agent_user.email),
            "agent_api_key": agent_api_key,
        }

    @staticmethod
    async def list(user: User | None = None) -> list[dict]:
        """List the agents owned by ``user``.

        Returns:
            One dict per agent with ``agent_id``, ``agent_email`` and
            ``api_key_label``. API keys themselves are not returned.
        """
        if user is None:
            user = await get_default_user()

        infos = await list_agents(user.id)

        return [
            {
                "agent_id": str(info.user.id),
                "agent_email": _display_email(info.user.email),
                "api_key_label": info.api_key_label,
            }
            for info in infos
        ]

    @staticmethod
    async def get(agent_id: str | UUID, user: User | None = None) -> dict:
        """Return one agent owned by ``user``, in the same form as ``list``.

        Raises:
            ValueError: The id is not a valid UUID.
            EntityNotFoundError: No user has this id.
            PermissionDeniedError: The agent belongs to another user.
        """
        if user is None:
            user = await get_default_user()

        agent_uuid = agent_id if isinstance(agent_id, UUID) else UUID(str(agent_id))

        try:
            info = await get_agent(agent_uuid, user.id)
        except LookupError:
            raise ValueError(f"Agent {agent_id} not found") from None
        except PermissionError:
            raise PermissionDeniedError("Not authorized to view this agent") from None

        return {
            "agent_id": str(info.user.id),
            "agent_email": _display_email(info.user.email),
            "api_key_label": info.api_key_label,
        }

    @staticmethod
    async def delete(agent_id: str | UUID, user: User | None = None) -> None:
        """Delete an agent owned by ``user``, together with its agent connections.

        Raises:
            ValueError: The id is not a valid UUID.
            EntityNotFoundError: No user has this id.
            PermissionDeniedError: The agent belongs to another user.
        """
        if user is None:
            user = await get_default_user()

        agent_uuid = agent_id if isinstance(agent_id, UUID) else UUID(str(agent_id))

        try:
            await delete_agent(agent_uuid, user.id)
        except LookupError:
            raise ValueError(f"Agent {agent_id} not found") from None
        except PermissionError:
            raise PermissionDeniedError("Not authorized to delete this agent") from None

    @staticmethod
    async def register(
        agent_session_name: str,
        user: User | None = None,
        type: AgentConnectionType = "api",
        memory_mode: AgentMemoryMode = "unknown",
        session_id: str | None = None,
        dataset_ids: list[str] | None = None,
        dataset_names: list[str] | None = None,
        source: AgentSource = "api",
        origin_function: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        """Register an active agent connection for ``user``.

        The connection id is derived from ``agent_session_name`` and the user
        id. Registering the same name again updates that connection; in the
        same process, the new ``metadata`` is merged into the earlier one.
        With ``session_id``, an existing session record is attributed to this
        connection unless another connection already claimed it. This
        attribution is best-effort and never fails the registration.

        Args:
            agent_session_name: Name of the connection, unique per user. Pass
                it to ``unregister`` and ``get_connection`` later.
            type: Client type, such as ``"sdk"``, ``"api"``, ``"mcp"``,
                ``"claude_code"`` or ``"codex"``. The value is free-form; a
                client that matches none of these passes its own lowercase name.
            memory_mode: How the agent uses memory: ``"session"`` (session
                memory or traces only), ``"cognee"`` (the knowledge graph),
                ``"hybrid"`` (both), ``"none"`` or ``"unknown"``.
            session_id: Session that this connection's activity is stored in.
                ``get_connection`` reads recent questions, answers and traces
                from it.
            dataset_ids: Datasets the agent uses, recorded with role
                ``read_write``. ``user`` needs read permission on each one.
            dataset_names: Names of datasets owned by ``user``; same permission
                check as ``dataset_ids``.
            source: Where the registration came from.
            origin_function: Name of the function or tool that registered it.
            metadata: Free-form data stored with the connection.

        Returns:
            The registered connection as a JSON-compatible dict.

        Raises:
            PermissionDeniedError: A listed dataset is not readable by ``user``
                or cannot be found.
        """
        if user is None:
            user = await get_default_user()

        request = RegisterAgentRequest(
            agent_session_name=agent_session_name,
            type=type,
            memory_mode=memory_mode,
            session_id=session_id,
            dataset_ids=dataset_ids or [],
            dataset_names=dataset_names or [],
            source=source,
            origin_function=origin_function,
            metadata=metadata or {},
        )

        connection = await register_agent(user, request)

        return connection.model_dump(mode="json")

    @staticmethod
    async def unregister(agent_session_name: str, user: User | None = None) -> int:
        """Mark the connection that ``user`` registered under this name as inactive.

        The connection record is kept, so ``get_connection`` with
        ``agent_session_name`` still finds it. In agent mode, once the last
        registered connection is unregistered, the server shuts down at the
        next 60-second check.

        Returns:
            How many of ``user``'s connections remain active in this process.
        """
        if user is None:
            user = await get_default_user()

        request = UnregisterAgentRequest(agent_session_name=agent_session_name)

        return await unregister_agent(user, request)

    @staticmethod
    async def list_connections(
        user: User | None = None,
        agent_id: str | UUID | None = None,
        range_key: RangeLiteral = "30d",
        status_filter: str | None = None,
        include_sources: bool = True,
        active_only: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> dict:
        """List the agent connections of ``user`` and of the agents it owns.

        Connections registered in this process are merged with the ones stored
        in user configuration, newest activity first. Connections of other
        users stay hidden even when they use a dataset shared with ``user``.

        Args:
            agent_id: Keep only connections registered by this user id, for
                example one agent created with ``create``.
            range_key: Accepted for API compatibility; it does not currently
                filter the result.
            status_filter: Keep only connections with this status:
                ``"active"``, ``"inactive"`` or ``"unknown"``.
            include_sources: Also return the datasets ``user`` can read, each
                with the ids of the listed connections that use it.
            active_only: Leave out inactive stored connections. Set it to
                ``False`` to include unregistered connections.
            limit: Page size.
            offset: Number of connections to skip.

        Returns:
            ``agents``, ``memory_sources``, ``total`` (before paging),
            ``limit``, ``offset`` and ``has_more``, as a JSON-compatible dict.
        """
        if user is None:
            user = await get_default_user()

        if agent_id is not None and not isinstance(agent_id, UUID):
            agent_id = UUID(str(agent_id))

        response = await list_agent_connections(
            user=user,
            agent_id=agent_id,
            range_key=range_key,
            status_filter=status_filter,
            include_sources=include_sources,
            active_only=active_only,
            limit=limit,
            offset=offset,
        )

        return response.model_dump(mode="json")

    @staticmethod
    async def get_connection(
        agent_id: str | UUID,
        user: User | None = None,
        agent_session_name: str | None = None,
    ) -> dict | None:
        """Return one connection of ``agent_id`` with its recent session activity.

        Args:
            agent_id: User id that registered the connection, such as an agent
                created with ``create``. Connections of users other than
                ``user`` and its agents are not visible.
            agent_session_name: Connection to return, including an inactive
                one. Without it, the most recently active of the active
                connections is used.

        Returns:
            ``agent``, ``memory_sources`` (the datasets ``user`` can read),
            ``recent_sessions``, and up to 20 recent ``recent_qas`` and
            ``recent_traces`` from the connection's session, as a
            JSON-compatible dict. The session lists stay empty when the
            connection has no ``session_id`` or the session cannot be read.
            ``None`` when no matching connection exists.
        """
        if user is None:
            user = await get_default_user()

        agent_uuid = agent_id if isinstance(agent_id, UUID) else UUID(str(agent_id))

        detail = await get_agent_connection_detail(
            user=user,
            agent_id=agent_uuid,
            agent_session_name=agent_session_name,
        )

        return detail.model_dump(mode="json") if detail is not None else None
