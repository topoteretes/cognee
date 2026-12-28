"""Context variables shared between the AgenticRetriever and built-in tools.

AgenticRetriever sets `active_skills_var` to the set of resolved Skill objects
before each turn so the `load_skill` tool can return their procedure bodies
without another round-trip to the graph.

`opened_skills_var` accumulates the names of skills the LLM actually opens
via `load_skill` during one agentic loop. Used at SkillRun-write time to
attribute runs only to skills the agent consulted, not to every skill in
the prefilter catalog.

`memory_search_scope_var` carries the request's node_type / node_name /
node_name_filter_operator so the `memory_search` tool searches the same scope
as the initial retrieval. It is set by the retriever, never by tool arguments.
"""

from contextvars import ContextVar
from typing import Any

from cognee.modules.engine.models import Skill

active_skills_var: ContextVar[dict[str, Skill]] = ContextVar("cognee_active_skills")

opened_skills_var: ContextVar[set[str] | None] = ContextVar("cognee_opened_skills", default=None)

memory_search_scope_var: ContextVar[dict[str, Any] | None] = ContextVar(
    "cognee_memory_search_scope", default=None
)
