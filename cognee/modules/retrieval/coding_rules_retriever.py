import asyncio
from functools import reduce
from typing import Any

from cognee.modules.retrieval.base_retriever import BaseRetriever
from cognee.shared.logging_utils import get_logger
from cognee.tasks.codingagents.coding_rule_associations import get_existing_rules

logger = get_logger("CodingRulesRetriever")


class CodingRulesRetriever(BaseRetriever):
    """Retriever for handling coding rule based searches."""

    def __init__(self, rules_nodeset_name: list[str] | None = None):
        """Initialize retriever with search parameters.

        Parameters
        ----------
        rules_nodeset_name:
            Names of the nodesets that hold the coding rules to retrieve.
            When *None* or an empty list is passed, defaults to
            ``["coding_agent_rules"]``.
        """
        if (
            isinstance(rules_nodeset_name, list) or rules_nodeset_name is None
        ) and not rules_nodeset_name:
            # If there is no provided nodeset set to coding_agent_rules
            rules_nodeset_name = ["coding_agent_rules"]

        self.rules_nodeset_name = rules_nodeset_name

    async def get_retrieved_objects(self, query: str) -> list[str]:
        """Fetch all rules from the configured nodesets.

        Parameters
        ----------
        query:
            The search query (unused for rule retrieval; rules are returned
            in full regardless of the query text).

        Returns
        -------
        list[str]
            Flat list of rule texts gathered from every nodeset, or an empty
            list when no nodeset is configured.
        """
        if not self.rules_nodeset_name:
            return []

        rules_list = await asyncio.gather(
            *[
                get_existing_rules(rules_nodeset_name=nodeset)
                for nodeset in self.rules_nodeset_name
            ]
        )
        return reduce(lambda x, y: x + y, rules_list, [])

    async def get_context_from_objects(self, query: str, retrieved_objects: Any) -> Any:
        """Return the retrieved rules as context unchanged.

        Parameters
        ----------
        query:
            The search query (unused).
        retrieved_objects:
            The list of rule texts returned by :meth:`get_retrieved_objects`.

        Returns
        -------
        Any
            The same ``retrieved_objects`` passed in.
        """
        return retrieved_objects

    async def get_completion_from_context(
        self, query: str, retrieved_objects: Any, context: Any
    ) -> Any:
        """Return the context directly without calling an LLM.

        Parameters
        ----------
        query:
            The search query (unused).
        retrieved_objects:
            The list of rule texts returned by :meth:`get_retrieved_objects`.
        context:
            The context returned by :meth:`get_context_from_objects`.

        Returns
        -------
        Any
            The ``context`` passed in (the list of rule texts).
        """
        return context
