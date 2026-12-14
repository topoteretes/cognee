from __future__ import annotations

import functools
import inspect
import uuid
from collections.abc import Callable
from typing import Any

from cognee.exceptions import CogneeValidationError
from cognee.modules.agent_memory.runtime import (
    AgentMemoryContext,
    build_method_params,
    persist_trace,
    reset_current_agent_memory_context,
    resolve_agent_dataset_scope,
    resolve_agent_user,
    retrieve_memory_context,
    set_current_agent_memory_context,
    validate_agent_memory_config,
)
from cognee.modules.agents.registry import (
    deactivate_agent_connection,
    derive_memory_mode,
    register_agent_connection,
)
from cognee.modules.users.models import User


def agent_memory(
    *,
    agent_session_name: str | None = None,
    with_memory: bool = True,
    with_session_memory: bool = False,
    save_session_traces: bool = False,
    memory_query_fixed: str | None = None,
    memory_query_from_method: str | None = None,
    memory_system_prompt: str | None = None,
    memory_top_k: int = 5,
    memory_only_context: bool = False,
    session_memory_last_n: int = 5,
    session_id: str | None = None,
    user: User | None = None,
    dataset_name: str | None = None,
    session_trace_summary: bool = False,
    persist_session_trace_after: int | None = None,
    persist_session_trace_raw_content: bool = False,
    persist_session_trace_node_set_name: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """
    Decorate an async agent entrypoint with Cognee memory retrieval and trace recording.

    The decorator adds memory to an existing agent function without changing its signature or
    return value. Before each call it retrieves memory text. LLM calls made inside the call
    through ``LLMGateway.acreate_structured_output`` get that text prepended to their input
    automatically. Code using another LLM client can read it from
    ``get_current_agent_memory_context().memory_context``. After the call returns or raises,
    the decorator can record the call as a trace step in the session cache. The same traces
    feed ``improve(session_ids=...)``, and with ``persist_session_trace_after`` the decorator
    files them into the dataset's knowledge graph, where later ``with_memory=True`` searches
    of that dataset can reach them.

    Memory sources, combined and capped at 4000 characters:

    - Graph memory (``with_memory``): a ``GRAPH_SUMMARY_COMPLETION`` search over one dataset,
      scoped to the resolved user. The query comes from ``memory_query_from_method``, then
      ``memory_query_fixed``, then the first non-empty string argument other than ``user``,
      ``dataset_name`` or ``session_id``. When no query can be derived, retrieval is skipped.
    - Session memory (``with_session_memory``): the ``session_feedback`` lines of the last
      ``session_memory_last_n`` trace steps in ``session_id``. Without
      ``session_trace_summary`` each line is the deterministic status line,
      "<function> succeeded." or "<function> failed. Reason: <error>.", so an error's text
      reaches later calls' memory.

    Each call also registers an ``"sdk"`` agent connection with its memory mode and dataset.
    When a memory or trace option is on, the connection belongs to the resolved user, appears
    in that user's ``/agents/connections`` API, and is marked inactive when the call ends.

    Use a dedicated ``session_id`` for each decorated method. Reusing one across entrypoints
    mixes unrelated trace history into session memory and periodic persistence, especially
    when their trace-persistence settings differ.

    Args:
        agent_session_name: Name of the registered agent connection. Defaults to a random UUID.
        with_memory: Retrieve graph memory from ``dataset_name`` before each call.
        with_session_memory: Retrieve recent trace feedback from ``session_id``.
        save_session_traces: Record each call's parameters, return value or error, memory
            query and memory context as a trace step.
        memory_query_fixed: Use the same graph-memory query on every call.
        memory_query_from_method: Name of the wrapped function's parameter whose value is
            the graph-memory query. Must match a parameter of the wrapped function.
        memory_system_prompt: System prompt passed to the graph-memory search.
        memory_top_k: ``top_k`` for the graph-memory search.
        memory_only_context: Use the retrieved graph context instead of an LLM-generated
            answer. This skips the search's answer completion; the context is still the
            search's LLM summary of the retrieved edges.
        session_memory_last_n: Number of recent trace steps read as session memory.
        session_id: Session for trace storage and session memory. ``None`` uses the
            session manager's default session; an empty or blank value means the same,
            and surrounding spaces are removed.
        user: User whose permissions and sessions are used. Defaults to the default user.
        dataset_name: Dataset to search and persist traces into. Defaults to
            ``"main_dataset"``. With ``with_memory``, the user needs both read and write
            permission on exactly one dataset with this name.
        session_trace_summary: Store a one-line LLM summary of the return value as each
            step's ``session_feedback``. Defaults to ``False`` (earlier releases defaulted to
            ``True``). This costs one extra LLM call per call and runs only
            when ``CACHING`` and ``AUTO_FEEDBACK`` are on. Otherwise the step stores the
            status line. Graph persistence and ``improve()`` do not depend on it: they use the
            stored return value when only the status line exists.
        persist_session_trace_after: Every N stored steps in the session, cognify the last N
            into ``dataset_name``'s knowledge graph. The cognify runs inline at the end of
            the call that reaches the multiple. Requires ``save_session_traces``.
        persist_session_trace_raw_content: Persist raw return values instead of
            ``session_feedback`` lines.
        persist_session_trace_node_set_name: Node set for persisted traces. Defaults to the
            agent-trace-feedback node set.

    Raises:
        CogneeValidationError: At decoration time, when an option is invalid, when
            ``memory_query_fixed`` and ``memory_query_from_method`` are both set, when a
            session option is used without ``CACHING``, when the function is not async, or
            when ``memory_query_from_method`` names no parameter. At call time, when
            ``with_memory`` cannot resolve a dataset with read and write access.
        Exception: At call time, when a memory or trace option is on, whatever the default
            user lookup or the agent connection's relational write raises. Registration runs
            before the wrapped function, so it does not run; deactivation runs afterwards in
            ``finally``, so its error replaces the wrapped function's return value or
            exception.

    Retrieval and trace-persistence failures are logged and never change the call's outcome;
    recording the agent connection is not best-effort (see Raises). Otherwise, exceptions
    from the wrapped function are re-raised; with ``save_session_traces`` their error step is
    recorded first.
    """
    config = validate_agent_memory_config(
        with_memory=with_memory,
        with_session_memory=with_session_memory,
        save_session_traces=save_session_traces,
        memory_query_fixed=memory_query_fixed,
        memory_query_from_method=memory_query_from_method,
        memory_system_prompt=memory_system_prompt,
        memory_top_k=memory_top_k,
        memory_only_context=memory_only_context,
        session_memory_last_n=session_memory_last_n,
        session_id=session_id,
        user=user,
        dataset_name=dataset_name,
        session_trace_summary=session_trace_summary,
        persist_session_trace_after=persist_session_trace_after,
        persist_session_trace_raw_content=persist_session_trace_raw_content,
        persist_session_trace_node_set_name=persist_session_trace_node_set_name,
    )

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not inspect.iscoroutinefunction(fn):
            raise CogneeValidationError(
                f"cognee.agent_memory requires an async function; got {fn!r}",
                log=False,
            )
        if config.memory_query_from_method:
            fn_params = inspect.signature(fn).parameters
            if config.memory_query_from_method not in fn_params:
                raise CogneeValidationError(
                    (
                        f"memory_query_from_method={config.memory_query_from_method!r} "
                        f"does not match a parameter on {fn.__qualname__}."
                    ),
                    log=False,
                )

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            resolved_user = None
            scope = None
            if config.with_memory or config.with_session_memory or config.save_session_traces:
                resolved_user = await resolve_agent_user(config)
                if config.with_memory:
                    scope = await resolve_agent_dataset_scope(config, resolved_user)
            context = AgentMemoryContext(
                origin_function=fn.__qualname__,
                config=config,
                method_params=build_method_params(fn, args, kwargs),
                user=resolved_user,
                scope=scope,
            )
            connection_name = agent_session_name or str(uuid.uuid4())
            connection = await register_agent_connection(
                agent_session_name=connection_name,
                connection_type="sdk",
                memory_mode=derive_memory_mode(
                    with_memory=config.with_memory,
                    with_session_memory=config.with_session_memory,
                    save_session_traces=config.save_session_traces,
                ),
                source="agent_memory",
                origin_function=fn.__qualname__,
                user_id=resolved_user.id if resolved_user is not None else None,
                tenant_id=(
                    getattr(resolved_user, "tenant_id", None) if resolved_user is not None else None
                ),
                session_id=config.session_id,
                datasets=[
                    {
                        "id": str(scope.dataset_id),
                        "name": scope.dataset_name,
                        "role": "read_write",
                    }
                ]
                if scope is not None
                else (
                    [{"name": config.dataset_name, "role": "read_write"}]
                    if config.dataset_name
                    else []
                ),
                metadata={
                    "memory_top_k": config.memory_top_k,
                    "memory_only_context": config.memory_only_context,
                    "save_session_traces": config.save_session_traces,
                    "with_session_memory": config.with_session_memory,
                    "with_memory": config.with_memory,
                },
            )
            token = set_current_agent_memory_context(context)

            try:
                context.memory_context = await retrieve_memory_context(context)
                result = await fn(*args, **kwargs)
                context.method_return_value = result
                context.status = "success"
                return result
            except Exception as error:
                context.status = "error"
                context.error_message = str(error)
                raise
            finally:
                reset_current_agent_memory_context(token)
                await persist_trace(context)
                if resolved_user is not None and resolved_user.id is not None:
                    await deactivate_agent_connection(resolved_user.id, connection.id)

        return wrapper

    return decorator
