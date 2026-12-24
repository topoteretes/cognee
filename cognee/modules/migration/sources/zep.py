"""Zep / Graphiti memory source.

Reads a JSON export of a Zep or Graphiti (OSS) knowledge graph and yields:

- episodes (verbatim ingested content) -> :class:`COGXEpisode`
- entity nodes                          -> :class:`COGXEntity`
- relation edges ("facts")              -> :class:`COGXFact` carrying the
  bi-temporal ``valid_at``/``invalid_at`` fields (``expired_at`` is read as
  ``invalid_at`` when ``invalid_at`` is absent)

Pass a source to ``cognee.remember()`` to move a Zep or Graphiti memory into Cognee
through the shared migration loader. In ``preserve`` and ``hybrid`` mode, the exported
entities and facts are written straight into the graph with no LLM calls. Each entity
gets the id that Cognee's own extraction would give it (``Entity.id_for(name)``), so
same-named entities merge and later cognified content connects to the same nodes. Fact
validity lands on the edge as ``valid_at``/``invalid_at`` properties. Episodes become
timestamped transcripts, and ``hybrid`` mode cognifies them. Memory identifiers derive
from the source system and record id, so importing the same export again reports
unchanged records as ``unchanged`` instead of duplicating them, and a changed record
replaces the item imported before.

Expected shape (tolerant of key-name variants)::

    {
      "episodes": [{"uuid", "name", "content"|"episode_body", "created_at", ...}],
      "entities"|"nodes": [{"uuid", "name", "labels"|"label", "summary", ...}],
      "facts"|"edges": [{"uuid", "source_node_uuid", "target_node_uuid",
                          "name"|"relation", "fact", "valid_at", "invalid_at", ...}]
    }

For OSS Graphiti the export JSON can be produced with a direct Cypher dump of
EntityNode/EpisodicNode/RELATES_TO records. Defaults to ``hybrid`` mode since
Graphiti keeps both verbatim episodes and a derived graph.
"""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from cognee.modules.migration.cogx import (
    COGXEntity,
    COGXEpisode,
    COGXFact,
    COGXRecord,
    COGXScope,
    COGXTurn,
    parse_timestamp,
)
from cognee.modules.migration.sources.base import MemorySource, read_export_file


def _first_list(container: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    """Return the records under the first alias that carries any.

    A graph export may emit several aliases for the same collection and fill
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


class ZepSource(MemorySource):
    """Memory source for a Zep or Graphiti knowledge-graph export.

    Example::

        await cognee.remember(ZepSource("graphiti_dump.json"))

    Args:
        data: Path to the JSON export, or the already-parsed export object. A path is
            read through the local-path allowlist (``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``).
        mode: Import mode (see :class:`MemorySource`). Defaults to ``"hybrid"``, which
            keeps Zep's derived graph and also cognifies the verbatim episodes.
            ``"preserve"`` stores episodes without cognify; ``"re-derive"`` renders
            entity descriptions and facts as text digests and cognifies them with the
            episodes, so Cognee extracts its own graph.

    Records that cannot be mapped are skipped: episodes without text content,
    entities without a name, and facts without both endpoints. The first label
    other than ``"Entity"`` becomes the entity type, which the loader stores as an
    ``EntityType`` node in ``preserve`` and ``hybrid`` mode. ``group_id`` (or
    ``session_id``) is kept as the record scope. The edge ``episodes`` list is
    copied to ``COGXFact.provenance``; the loader does not write it to the graph.

    Raises:
        ValueError: At construction, if ``mode`` is unknown. While iterating
            ``records()``, if the export is not valid JSON, is not a JSON object,
            or its path is outside ``COGNEE_ALLOWED_LOCAL_FILE_ROOTS``.
        FileNotFoundError: While iterating ``records()``, if the export path does not exist.
    """

    source_system = "zep"

    def __init__(self, data: str | Path | dict[str, Any], mode: str = "hybrid"):
        super().__init__(mode=mode)
        self._data = data

    def _load_raw(self) -> dict[str, Any]:
        data = self._data
        if isinstance(data, (str, Path)):
            data = json.loads(read_export_file(data))
        if not isinstance(data, dict):
            raise ValueError("Unrecognized Zep/Graphiti export: expected a JSON object.")
        return data

    async def records(self) -> AsyncIterator[COGXRecord]:
        data = self._load_raw()

        for index, episode in enumerate(_first_list(data, "episodes", "episodic_nodes")):
            content = episode.get("content") or episode.get("episode_body")
            if not isinstance(content, str) or not content.strip():
                continue
            occurred_at = parse_timestamp(episode.get("valid_at") or episode.get("created_at"))
            yield COGXEpisode(
                external_system=self.source_system,
                external_id=str(episode.get("uuid") or episode.get("id") or f"episode-{index}"),
                title=episode.get("name"),
                turns=[COGXTurn(role="episode", content=content, occurred_at=occurred_at)],
                created_at=parse_timestamp(episode.get("created_at")),
                scope=COGXScope(
                    user_id=episode.get("user_id"),
                    session_id=episode.get("group_id") or episode.get("session_id"),
                ),
                metadata=(
                    {"source_description": episode.get("source_description")}
                    if episode.get("source_description")
                    else {}
                ),
            )

        for index, node in enumerate(_first_list(data, "entities", "nodes", "entity_nodes")):
            name = node.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            labels = node.get("labels") or node.get("label") or []
            if isinstance(labels, str):
                labels = [labels]
            entity_type = next((label for label in labels if label != "Entity"), None)
            yield COGXEntity(
                external_system=self.source_system,
                external_id=str(node.get("uuid") or node.get("id") or f"entity-{index}"),
                name=name,
                entity_type=entity_type,
                description=node.get("summary") or node.get("description"),
                attributes=node.get("attributes") or {},
                created_at=parse_timestamp(node.get("created_at")),
                scope=COGXScope(session_id=node.get("group_id") or node.get("session_id")),
            )

        for index, edge in enumerate(_first_list(data, "facts", "edges", "entity_edges")):
            subject_ref = edge.get("source_node_uuid") or edge.get("source")
            object_ref = edge.get("target_node_uuid") or edge.get("target")
            if not subject_ref or not object_ref:
                continue
            yield COGXFact(
                external_system=self.source_system,
                external_id=str(edge.get("uuid") or edge.get("id") or f"fact-{index}"),
                subject_ref=str(subject_ref),
                predicate=str(edge.get("name") or edge.get("relation") or "relates_to"),
                object_ref=str(object_ref),
                fact_text=edge.get("fact"),
                valid_at=parse_timestamp(edge.get("valid_at")),
                invalid_at=parse_timestamp(edge.get("invalid_at") or edge.get("expired_at")),
                created_at=parse_timestamp(edge.get("created_at")),
                provenance=[str(episode) for episode in edge.get("episodes") or []],
                scope=COGXScope(session_id=edge.get("group_id") or edge.get("session_id")),
            )


class GraphitiSource(ZepSource):
    """Alias for OSS Graphiti exports (same shape as Zep graph exports)."""

    source_system = "graphiti"
