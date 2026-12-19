"""Letta (MemGPT) agent-file source.

Reads a Letta Agent File (``.af``, a JSON serialization of agents) and yields:

- core memory blocks -> :class:`COGXMemoryBlock`
- message history    -> one :class:`COGXEpisode` per agent
- archival memory    -> one :class:`COGXDocument` per passage

The parser is tolerant of key-name variations across Letta versions
(``core_memory``/``blocks``/``memory_blocks``, ``messages``/``in_context_messages``,
``archival_memory``/``passages``). Message content may be a string or a list of
typed parts; only text parts are imported.

Passing a :class:`LettaSource` to ``cognee.remember()`` imports a Letta agent's memory into a
Cognee dataset. Every record becomes a text data item. In the default ``"re-derive"`` mode,
Cognee's own extraction then builds the graph from it, so the agent's core memory,
conversation history and archival passages become searchable next to the rest of the
dataset. Letta files carry no extracted entities or facts, so there is no source graph to
preserve.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from cognee.modules.migration.cogx import (
    COGXDocument,
    COGXEpisode,
    COGXMemoryBlock,
    COGXRecord,
    COGXScope,
    COGXTurn,
    parse_timestamp,
)
from cognee.modules.migration.sources.base import MemorySource, read_export_file


def _first_list(container: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    """Return the records under the first alias that carries any.

    An agent file may emit several aliases for the same collection and fill
    only one, so an empty alias must not shadow a populated one later in the
    list -- returning on it imports nothing at all.
    """
    for key in keys:
        value = container.get(key)
        if isinstance(value, list):
            records = [item for item in value if isinstance(item, dict)]
            if records:
                return records
    return []


def _message_text(message: dict[str, Any]) -> str:
    """Return the text of a message, from ``content`` or the ``text`` alias.

    ``content`` is optional in the message schema, and a serializer that keeps
    unset fields writes it as null instead of omitting it. ``dict.get``'s
    default only fires on a missing key, so the fallback has to be explicit or
    a null content silently yields no text and the message is dropped.
    """
    content = message.get("content")
    if content is None:
        content = message.get("text")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


class LettaSource(MemorySource):
    """Import the memory of one or more Letta agents with ``cognee.remember()``.

    Example::

        await cognee.remember(LettaSource("assistant.af"), dataset_name="support_agent")

    Each agent in the ``agents`` list is imported. A file without that list is read as a
    single agent serialized at the top level. An agent without its own blocks receives the
    blocks from the top-level ``blocks`` list that it references through ``block_ids`` or
    ``core_memory_block_ids``.

    The import loader turns each record into a data item:

    - a core memory block becomes the text ``"<label>:\\n<value>"``, labelled with its label;
    - the message history becomes a transcript of ``role [timestamp]: text`` lines,
      ordered by timestamp. System and tool messages are left out;
    - each archival passage becomes a document, and its ``created_at`` is kept as
      ``external_created_at`` metadata.

    Empty blocks, messages and passages are skipped. Every record carries the agent name
    as ``scope.agent_id`` in its external metadata. Imported items go to the node set
    ``import:letta`` unless the caller passes another ``node_set``.

    Each record has a stable external id: the Letta ``id`` when present, otherwise one
    built from the agent name (``<agent>:block:<label>``, ``<agent>:messages``,
    ``<agent>:passage:<index>``). The loader derives the memory identifier from it, so
    importing the same file again reports its records ``unchanged`` instead of duplicating
    them; a changed record, such as a longer message history, replaces the item imported
    before.

    Args:
        data: Path to an agent file, or an already-parsed agent file as a dict. Paths are
            read through ``read_export_file``, so ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``
            restricts them when it is set.
        mode: Import fidelity mode (see :class:`MemorySource`). ``"re-derive"`` (default)
            and ``"hybrid"`` both run add and cognify on the imported text, because a
            Letta file has no source graph. ``"preserve"`` stores the text with ``add()``
            only, with no LLM calls; run ``cognify()`` on the dataset later to build
            the graph.

    Raises:
        ValueError: From ``records()`` when the file does not contain a JSON object, and
            from the constructor for an unknown ``mode``.
    """

    source_system = "letta"

    def __init__(self, data: str | Path | dict[str, Any], mode: str = "re-derive"):
        super().__init__(mode=mode)
        self._data = data

    def _load_raw(self) -> dict[str, Any]:
        data = self._data
        if isinstance(data, (str, Path)):
            data = json.loads(read_export_file(data))
        if not isinstance(data, dict):
            raise ValueError("Unrecognized Letta agent file: expected a JSON object.")
        return data

    async def records(self) -> AsyncIterator[COGXRecord]:
        data = self._load_raw()
        agents = _first_list(data, "agents")
        if not agents:
            # A file may serialize a single agent at the top level.
            agents = [data]

        shared_blocks = {
            str(block.get("id")): block for block in _first_list(data, "blocks") if block.get("id")
        }

        for agent_index, agent in enumerate(agents):
            agent_name = str(agent.get("name") or f"agent-{agent_index}")
            scope = COGXScope(agent_id=agent_name)

            blocks = _first_list(agent, "core_memory", "blocks", "memory_blocks")
            if not blocks and shared_blocks:
                block_ids = agent.get("block_ids") or agent.get("core_memory_block_ids") or []
                blocks = [shared_blocks[str(bid)] for bid in block_ids if str(bid) in shared_blocks]
            for block_index, block in enumerate(blocks):
                value = block.get("value") or block.get("content") or ""
                if not isinstance(value, str) or not value.strip():
                    continue
                label = str(block.get("label") or block.get("name") or f"block-{block_index}")
                yield COGXMemoryBlock(
                    external_system=self.source_system,
                    external_id=str(block.get("id") or f"{agent_name}:block:{label}"),
                    label=label,
                    value=value,
                    limit=block.get("limit"),
                    scope=scope,
                )

            messages = _first_list(agent, "messages", "in_context_messages", "message_history")
            turns = []
            for message in messages:
                text = _message_text(message)
                role = str(message.get("role") or "unknown")
                if not text.strip() or role in ("system", "tool"):
                    continue
                turns.append(
                    COGXTurn(
                        role=role,
                        content=text,
                        occurred_at=parse_timestamp(
                            message.get("created_at") or message.get("timestamp")
                        ),
                    )
                )
            if turns:
                yield COGXEpisode(
                    external_system=self.source_system,
                    external_id=f"{agent_name}:messages",
                    title=f"Conversation history of agent {agent_name}",
                    turns=turns,
                    scope=scope,
                )

            passages = _first_list(agent, "archival_memory", "passages", "archival_passages")
            for passage_index, passage in enumerate(passages):
                text = passage.get("text") or passage.get("content")
                if not isinstance(text, str) or not text.strip():
                    continue
                yield COGXDocument(
                    external_system=self.source_system,
                    external_id=str(passage.get("id") or f"{agent_name}:passage:{passage_index}"),
                    content=text,
                    created_at=parse_timestamp(passage.get("created_at")),
                    scope=scope,
                )
