"""Move Ladybug provenance from growing artifact columns to row-per-ref tables.

The upgrade is resumable and idempotent. It batches legacy Node and EDGE rows,
MERGEs one deterministic ref row per (artifact, source_ref_key), and drops the
legacy columns only after copying both tables. Re-running after interruption
starts at the same batches and MERGEs already-copied rows.
"""

from __future__ import annotations

from uuid import NAMESPACE_OID, UUID, uuid5

from cognee.infrastructure.databases.provenance.source_refs import (
    get_dataset_id_from_source_ref_key,
    get_pipeline_run_id_from_source_run_ref,
    get_source_ref_key_from_source_run_ref,
)
from cognee.modules.migrations.migration import MigrationContext
from cognee.shared.logging_utils import get_logger

logger = get_logger("migration.ladybug_graph_source_ref_tables")

_BATCH_ROWS = 1000
_REF_BATCH_ROWS = 10_000
_LEGACY_COLUMNS = (
    "source_ref_keys",
    "source_dataset_ids",
    "source_run_ids",
    "source_run_refs",
)


def _is_ladybug_graph(graph_engine) -> bool:
    try:
        from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
    except ImportError:
        return False
    return isinstance(graph_engine, LadybugAdapter)


def _decode_refs(value) -> list[str]:
    if value is None or value == "":
        return []
    if not isinstance(value, str):
        raise TypeError("legacy Ladybug provenance column must be a string or None")
    return [item for item in value.strip("|").split("|") if item]


def _encode_refs(items: list[str]) -> str:
    if not items:
        return "|"
    if any("|" in item for item in items):
        raise ValueError("provenance entry must not contain '|'")
    return "|" + "|".join(items) + "|"


def _node_ref_id(node_id: str, source_ref_key: str) -> str:
    return str(uuid5(NAMESPACE_OID, f"ladybug-node-ref:{node_id}:{source_ref_key}"))


def _edge_ref_id(
    source_id: str,
    target_id: str,
    relationship_name: str,
    source_ref_key: str,
) -> str:
    return str(
        uuid5(
            NAMESPACE_OID,
            f"ladybug-edge-ref:{source_id}:{target_id}:{relationship_name}:{source_ref_key}",
        )
    )


async def _existing_tables(graph_engine) -> set[str]:
    rows = await graph_engine.query("CALL SHOW_TABLES() RETURN *")
    return {row[1] for row in rows}


async def _table_columns(graph_engine, table: str) -> set[str]:
    rows = await graph_engine.query(f"CALL TABLE_INFO('{table}') RETURN *")
    return {row[1] for row in rows}


async def _create_ref_tables(graph_engine) -> None:
    await graph_engine.query(
        """
        CREATE NODE TABLE IF NOT EXISTS NodeSourceRef(
            id STRING PRIMARY KEY,
            node_id STRING,
            source_ref_key STRING,
            dataset_id STRING,
            pipeline_run_id STRING,
            position INT64
        )
        """
    )
    await graph_engine.query(
        """
        CREATE NODE TABLE IF NOT EXISTS EdgeSourceRef(
            id STRING PRIMARY KEY,
            source_id STRING,
            target_id STRING,
            relationship_name STRING,
            source_ref_key STRING,
            dataset_id STRING,
            pipeline_run_id STRING,
            position INT64
        )
        """
    )


def _run_ids_for_keys(keys: list[str], run_refs: list[str]) -> dict[str, str | None]:
    run_for_key: dict[str, str | None] = {key: None for key in keys}
    for run_ref in run_refs:
        try:
            key = get_source_ref_key_from_source_run_ref(run_ref)
            run_id = str(get_pipeline_run_id_from_source_run_ref(run_ref))
        except (TypeError, ValueError):
            continue
        if key in run_for_key and run_for_key[key] is None:
            run_for_key[key] = run_id
    return run_for_key


async def _copy_node_refs(graph_engine) -> None:
    after: str | None = None
    batch_count = 0
    while True:
        if after is None:
            rows = await graph_engine.query(
                """
                MATCH (n:Node)
                RETURN n.id, n.source_ref_keys, n.source_run_refs
                ORDER BY n.id
                LIMIT $limit
                """,
                {"limit": _BATCH_ROWS},
            )
        else:
            rows = await graph_engine.query(
                """
                MATCH (n:Node)
                WHERE n.id > $after
                RETURN n.id, n.source_ref_keys, n.source_run_refs
                ORDER BY n.id
                LIMIT $limit
                """,
                {"after": after, "limit": _BATCH_ROWS},
            )
        if not rows:
            break
        ref_rows = []
        for node_id, raw_keys, raw_run_refs in rows:
            keys = _decode_refs(raw_keys)
            run_for_key = _run_ids_for_keys(keys, _decode_refs(raw_run_refs))
            for position, source_ref_key in enumerate(keys):
                ref_rows.append(
                    {
                        "id": _node_ref_id(str(node_id), source_ref_key),
                        "node_id": str(node_id),
                        "source_ref_key": source_ref_key,
                        "dataset_id": str(get_dataset_id_from_source_ref_key(source_ref_key)),
                        "pipeline_run_id": run_for_key[source_ref_key],
                        "position": position,
                    }
                )
        if ref_rows:
            for start in range(0, len(ref_rows), _REF_BATCH_ROWS):
                await graph_engine.query(
                    """
                    UNWIND $rows AS ref
                    MERGE (r:NodeSourceRef {id: ref.id})
                    SET r.node_id = ref.node_id,
                        r.source_ref_key = ref.source_ref_key,
                        r.dataset_id = ref.dataset_id,
                        r.pipeline_run_id = ref.pipeline_run_id,
                        r.position = ref.position
                    """,
                    {"rows": ref_rows[start : start + _REF_BATCH_ROWS]},
                )
        after = str(rows[-1][0])
        batch_count += 1
        if batch_count % 100 == 0:
            logger.info(
                "Ladybug node provenance migration: %d node batches copied",
                batch_count,
            )


async def _copy_edge_refs(graph_engine) -> None:
    after: str | None = None
    batch_count = 0
    while True:
        if after is None:
            source_rows = await graph_engine.query(
                """
                MATCH (n:Node)
                RETURN n.id
                ORDER BY n.id
                LIMIT $limit
                """,
                {"limit": _BATCH_ROWS},
            )
        else:
            source_rows = await graph_engine.query(
                """
                MATCH (n:Node)
                WHERE n.id > $after
                RETURN n.id
                ORDER BY n.id
                LIMIT $limit
                """,
                {"after": after, "limit": _BATCH_ROWS},
            )
        if not source_rows:
            break
        source_ids = [str(row[0]) for row in source_rows]
        rows = await graph_engine.query(
            """
            UNWIND $source_ids AS source_id
            MATCH (a:Node {id: source_id})-[r:EDGE]->(b:Node)
            RETURN a.id, b.id, r.relationship_name,
                   r.source_ref_keys, r.source_run_refs
            """,
            {"source_ids": source_ids},
        )
        ref_rows = []
        for source_id, target_id, relationship_name, raw_keys, raw_run_refs in rows:
            keys = _decode_refs(raw_keys)
            run_for_key = _run_ids_for_keys(keys, _decode_refs(raw_run_refs))
            for position, source_ref_key in enumerate(keys):
                ref_rows.append(
                    {
                        "id": _edge_ref_id(
                            str(source_id),
                            str(target_id),
                            relationship_name,
                            source_ref_key,
                        ),
                        "source_id": str(source_id),
                        "target_id": str(target_id),
                        "relationship_name": relationship_name,
                        "source_ref_key": source_ref_key,
                        "dataset_id": str(get_dataset_id_from_source_ref_key(source_ref_key)),
                        "pipeline_run_id": run_for_key[source_ref_key],
                        "position": position,
                    }
                )
        if ref_rows:
            for start in range(0, len(ref_rows), _REF_BATCH_ROWS):
                await graph_engine.query(
                    """
                    UNWIND $rows AS ref
                    MERGE (r:EdgeSourceRef {id: ref.id})
                    SET r.source_id = ref.source_id,
                        r.target_id = ref.target_id,
                        r.relationship_name = ref.relationship_name,
                        r.source_ref_key = ref.source_ref_key,
                        r.dataset_id = ref.dataset_id,
                        r.pipeline_run_id = ref.pipeline_run_id,
                        r.position = ref.position
                    """,
                    {"rows": ref_rows[start : start + _REF_BATCH_ROWS]},
                )
        after = source_ids[-1]
        batch_count += 1
        if batch_count % 25 == 0:
            logger.info(
                "Ladybug edge provenance migration: %d source-node batches copied",
                batch_count,
            )


async def migrate(context: MigrationContext) -> None:
    graph_engine = context.graph_engine
    if not _is_ladybug_graph(graph_engine):
        return

    tables = await _existing_tables(graph_engine)
    if "Node" not in tables:
        await _create_ref_tables(graph_engine)
        return

    node_columns = await _table_columns(graph_engine, "Node")
    edge_columns = await _table_columns(graph_engine, "EDGE") if "EDGE" in tables else set()
    has_legacy_layout = bool(set(_LEGACY_COLUMNS) & node_columns)

    await _create_ref_tables(graph_engine)
    if has_legacy_layout:
        await _copy_node_refs(graph_engine)
        if "EDGE" in tables:
            await _copy_edge_refs(graph_engine)

        for column in _LEGACY_COLUMNS:
            if column in node_columns:
                await graph_engine.query(f"ALTER TABLE Node DROP {column}")
            if "EDGE" in tables and column in edge_columns:
                await graph_engine.query(f"ALTER TABLE EDGE DROP {column}")
    await graph_engine.set_graph_metadata({"ladybug_provenance_layout": "row-per-ref-v1"})


async def downgrade(context: MigrationContext) -> None:
    graph_engine = context.graph_engine
    if not _is_ladybug_graph(graph_engine):
        return

    tables = await _existing_tables(graph_engine)
    if "Node" not in tables or "NodeSourceRef" not in tables:
        return

    node_columns = await _table_columns(graph_engine, "Node")
    if not set(_LEGACY_COLUMNS) & node_columns:
        for column in _LEGACY_COLUMNS:
            await graph_engine.query(f"ALTER TABLE Node ADD {column} STRING")
    edge_columns = await _table_columns(graph_engine, "EDGE") if "EDGE" in tables else set()
    if "EDGE" in tables and not set(_LEGACY_COLUMNS) & edge_columns:
        for column in _LEGACY_COLUMNS:
            await graph_engine.query(f"ALTER TABLE EDGE ADD {column} STRING")

    node_offset = 0
    while True:
        rows = await graph_engine.query(
            """
            MATCH (n:Node)
            RETURN n.id
            SKIP $offset LIMIT $limit
            """,
            {"offset": node_offset, "limit": _BATCH_ROWS},
        )
        if not rows:
            break
        for (node_id,) in rows:
            refs = await graph_engine.query(
                """
                MATCH (r:NodeSourceRef)
                WHERE r.node_id = $node_id
                RETURN r.source_ref_key, r.pipeline_run_id
                """,
                {"node_id": str(node_id)},
            )
            keys = [row[0] for row in refs]
            dataset_ids = sorted({str(get_dataset_id_from_source_ref_key(key)) for key in keys})
            run_ids = sorted({str(row[1]) for row in refs if row[1]})
            run_refs = [f"source_run_ref:v1:{row[1]}:{row[0]}" for row in refs if row[1]]
            await graph_engine.query(
                """
                MATCH (n:Node {id: $node_id})
                SET n.source_ref_keys = $refs,
                    n.source_dataset_ids = $datasets,
                    n.source_run_ids = $runs,
                    n.source_run_refs = $run_refs
                """,
                {
                    "node_id": str(node_id),
                    "refs": _encode_refs(keys),
                    "datasets": _encode_refs(dataset_ids),
                    "runs": _encode_refs(run_ids),
                    "run_refs": _encode_refs(run_refs),
                },
            )
        node_offset += _BATCH_ROWS

    edge_offset = 0
    while "EDGE" in tables:
        rows = await graph_engine.query(
            """
            MATCH (a:Node)-[r:EDGE]->(b:Node)
            RETURN a.id, b.id, r.relationship_name
            SKIP $offset LIMIT $limit
            """,
            {"offset": edge_offset, "limit": _BATCH_ROWS},
        )
        if not rows:
            break
        for source_id, target_id, relationship_name in rows:
            refs = await graph_engine.query(
                """
                MATCH (r:EdgeSourceRef)
                WHERE r.source_id = $source_id
                  AND r.target_id = $target_id
                  AND r.relationship_name = $relationship_name
                RETURN r.source_ref_key, r.pipeline_run_id
                """,
                {
                    "source_id": str(source_id),
                    "target_id": str(target_id),
                    "relationship_name": relationship_name,
                },
            )
            keys = [row[0] for row in refs]
            dataset_ids = sorted({str(get_dataset_id_from_source_ref_key(key)) for key in keys})
            run_ids = sorted({str(row[1]) for row in refs if row[1]})
            run_refs = [f"source_run_ref:v1:{row[1]}:{row[0]}" for row in refs if row[1]]
            await graph_engine.query(
                """
                MATCH (a:Node {id: $source_id})-[r:EDGE]->(b:Node {id: $target_id})
                WHERE r.relationship_name = $relationship_name
                SET r.source_ref_keys = $refs,
                    r.source_dataset_ids = $datasets,
                    r.source_run_ids = $runs,
                    r.source_run_refs = $run_refs
                """,
                {
                    "source_id": str(source_id),
                    "target_id": str(target_id),
                    "relationship_name": relationship_name,
                    "refs": _encode_refs(keys),
                    "datasets": _encode_refs(dataset_ids),
                    "runs": _encode_refs(run_ids),
                    "run_refs": _encode_refs(run_refs),
                },
            )
        edge_offset += _BATCH_ROWS

    await graph_engine.query("DROP TABLE IF EXISTS EdgeSourceRef")
    await graph_engine.query("DROP TABLE IF EXISTS NodeSourceRef")
