"""Opt-in Ladybug hub-growth benchmark for FR-0031."""

from __future__ import annotations

import os
import statistics
import time
from uuid import uuid4

import pytest

from cognee.infrastructure.databases.graph.ladybug.adapter import LadybugAdapter
from cognee.infrastructure.databases.provenance import make_source_ref_key
from cognee.infrastructure.engine import DataPoint

pytestmark = pytest.mark.skipif(
    os.getenv("COGNEE_RUN_LADYBUG_HUB_BENCH") != "1",
    reason="set COGNEE_RUN_LADYBUG_HUB_BENCH=1 to run the opt-in benchmark",
)


class _Hub(DataPoint):
    name: str
    metadata: dict = {"index_fields": ["name"]}


@pytest.mark.asyncio
async def test_ladybug_hub_storage_cost_is_flat(tmp_path):
    graph = LadybugAdapter(str(tmp_path / "hub-growth.lbug"))
    hubs = [_Hub(id=uuid4(), name=f"hub-{index}") for index in range(8)]
    await graph.add_nodes(hubs)
    try:
        durations: list[float] = []
        dataset_id = uuid4()
        hub_ids = [str(hub.id) for hub in hubs]
        for item_index in range(100):
            source_ref_key = make_source_ref_key(dataset_id, uuid4())
            started = time.perf_counter()
            await graph.attach_node_source_refs(
                hub_ids,
                [source_ref_key],
                str(uuid4()),
            )
            durations.append(time.perf_counter() - started)

        first = statistics.median(durations[:25])
        last = statistics.median(durations[-25:])
        assert last <= first * 1.20
    finally:
        await graph.close()
