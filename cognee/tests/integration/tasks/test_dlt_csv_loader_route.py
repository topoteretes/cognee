"""A CSV through plain add()/cognify() must take the DLT route via the loader engine.

CSV handling moved out of resolve_dlt_sources into the loader system:
``dlt_csv_loader`` (registered above the text-flattening ``csv_loader``) runs
staging ingestion inside the ingest pipeline and returns the manifest as a
``LoaderResult`` carrying the stable ``data_id`` and the ``system_metadata``
route stamp. This drives the whole path end to end, hermetically: local CSV,
mocked embeddings (the DLT route makes no LLM calls).
"""

import json
import logging
import pathlib
from unittest.mock import patch

import pytest
import pytest_asyncio

import cognee
from cognee.context_global_variables import graph_db_config, vector_db_config
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import EmbeddingResult
from cognee.infrastructure.databases.vector.embeddings.LiteLLMEmbeddingEngine import (
    LiteLLMEmbeddingEngine,
)
from cognee.modules.data.methods import get_authorized_existing_datasets
from cognee.modules.data.methods.get_dataset_data import get_dataset_data
from cognee.modules.engine.operations.setup import setup as engine_setup
from cognee.modules.users.methods import get_default_user
from cognee.tasks.ingestion.dlt_utils import is_dlt_source_manifest

logger = logging.getLogger(__name__)

DATASET = "csv_loader_ds"
CSV_CONTENT = "id,name,section\n1,anemometer,weather\n2,barometer,weather\n3,seismograph,geology\n"


async def _mock_embed_text(self, texts):
    vectors = [[float(len(t) % 7) / 10.0 + 0.1] * self.dimensions for t in texts]
    return EmbeddingResult(vectors=vectors, tokens=0)


@pytest_asyncio.fixture
async def clean_env(tmp_path, monkeypatch):
    pytest.importorskip("dlt")
    pytest.importorskip("ladybug")

    monkeypatch.setenv("COGNEE_SKIP_CONNECTION_TEST", "true")
    monkeypatch.setenv("ENABLE_BACKEND_ACCESS_CONTROL", "false")
    root = pathlib.Path(tmp_path)
    monkeypatch.setenv("DLT_DATA_DIR", str(root / "dlt"))

    from cognee.infrastructure.databases.graph.get_graph_engine import _create_graph_engine
    from cognee.infrastructure.databases.relational.create_relational_engine import (
        create_relational_engine,
    )
    from cognee.infrastructure.databases.vector.create_vector_engine import _create_vector_engine

    _create_graph_engine.cache_clear()
    _create_vector_engine.cache_clear()
    create_relational_engine.cache_clear()
    graph_db_config.set(None)
    vector_db_config.set(None)

    cognee.config.set_relational_db_config({"db_provider": "sqlite"})
    cognee.config.system_root_directory(str(root / "system"))
    cognee.config.data_root_directory(str(root / "data"))
    cognee.config.set_vector_db_url(str(root / "system" / "databases" / "cognee.lancedb"))

    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    await engine_setup()

    csv_file = root / "instruments.csv"
    csv_file.write_text(CSV_CONTENT)

    with patch.object(LiteLLMEmbeddingEngine, "embed_text", new=_mock_embed_text):
        yield str(csv_file)

    try:
        await cognee.prune.prune_data()
        await cognee.prune.prune_system(metadata=True)
    except Exception:
        logger.debug("Ignoring exception in clean_env", exc_info=True)


@pytest.mark.asyncio
async def test_csv_takes_dlt_route_through_loader(clean_env):
    csv_path = clean_env

    await cognee.add([csv_path], dataset_name=DATASET)

    user = await get_default_user()
    dataset = (
        await get_authorized_existing_datasets(
            user=user, permission_type="read", datasets=[DATASET]
        )
    )[0]
    records = await get_dataset_data(dataset.id)
    manifests = [record for record in records if is_dlt_source_manifest(record)]
    assert len(manifests) == 1, f"CSV must become one manifest record, got {len(manifests)}"
    manifest = manifests[0]
    assert manifest.system_metadata.get("row_count") == 3
    assert manifest.loader_engine == "dlt_csv_loader"

    # raw_data_location holds the manifest text the DLT cognify route reads.
    from cognee.infrastructure.files.utils.open_data_file import open_data_file

    async with open_data_file(manifest.raw_data_location) as manifest_file:
        manifest_body = json.loads(manifest_file.read())
    assert len(manifest_body["rows"]) == 3

    # Re-adding the identical CSV must not mint a second record.
    await cognee.add([csv_path], dataset_name=DATASET)
    records_after = await get_dataset_data(dataset.id)
    manifests_after = [r for r in records_after if is_dlt_source_manifest(r)]
    assert len(manifests_after) == 1
    assert manifests_after[0].id == manifest.id

    await cognee.cognify(datasets=[DATASET])

    from cognee.infrastructure.databases.graph import get_graph_engine

    graph = await get_graph_engine()
    nodes, _ = await graph.get_graph_data()
    census: dict = {}
    for _, props in nodes:
        census[props.get("type", "?")] = census.get(props.get("type", "?"), 0) + 1

    assert census.get("DltRow") == 3, f"expected 3 DltRow nodes, census: {census}"
    assert census.get("SchemaTable") == 1, f"schema node missing: {census}"


@pytest.mark.asyncio
async def test_two_csvs_in_one_add_stage_concurrently(clean_env, tmp_path):
    """Two CSVs in one add() reach the dlt_csv_loader in parallel (the add
    pipeline runs items concurrently). Staging serializes on the shared dlt
    working directory — regression guard: dlt's normalize cleanup used to
    race the sibling run's package folders and crash ingestion."""
    first_csv = clean_env
    second = pathlib.Path(tmp_path) / "sensors.csv"
    second.write_text("id,kind,unit\n1,thermometer,C\n2,hygrometer,%\n3,anemometer,m/s\n")

    await cognee.add([first_csv, str(second)], dataset_name="csv_pair_ds")

    user = await get_default_user()
    dataset = (
        await get_authorized_existing_datasets(
            user=user, permission_type="read", datasets=["csv_pair_ds"]
        )
    )[0]
    manifests = [r for r in await get_dataset_data(dataset.id) if is_dlt_source_manifest(r)]
    assert len(manifests) == 2, f"both CSVs must become manifests, got {len(manifests)}"
    assert {m.system_metadata.get("source_name") for m in manifests} == {"instruments", "sensors"}
    assert all(m.loader_engine == "dlt_csv_loader" for m in manifests)

    await cognee.cognify(datasets=["csv_pair_ds"])

    from cognee.infrastructure.databases.graph import get_graph_engine

    graph = await get_graph_engine()
    nodes, _ = await graph.get_graph_data()
    census: dict = {}
    for _, props in nodes:
        census[props.get("type", "?")] = census.get(props.get("type", "?"), 0) + 1
    assert census.get("DltRow") == 6, f"3 rows per CSV expected, census: {census}"
    assert census.get("SchemaTable") == 2, f"one schema table per CSV, census: {census}"


DATED_CSV = (
    "order_id,customer,order_date,shipped_at,amount\n"
    "1,Acme,2024-03-01,2024-03-02 10:15:00,120.5\n"
    "2,Globex,2024-03-15,2024-03-16 08:00:00,80.0\n"
    "3,Initech,2024-06-20,,42.0\n"
)


def _ms(day: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


@pytest.mark.asyncio
async def test_dated_csv_rows_anchor_to_shared_timestamps(clean_env, tmp_path):
    """A CSV's date cells become edges into Timestamp nodes, which the temporal
    range lookup and the candidate-side anchors read like LLM-extracted dates,
    and hybrid retrieval sees the rows as chunk candidates. No LLM anywhere."""
    from cognee.infrastructure.databases.graph import get_graph_engine
    from cognee.modules.engine.utils.timestamp_from_text import timestamp_from_text
    from cognee.modules.retrieval.hybrid_retriever import HybridRetriever

    csv_path = pathlib.Path(tmp_path) / "orders.csv"
    csv_path.write_text(DATED_CSV)
    await cognee.add([str(csv_path)], dataset_name="csv_dated_ds")
    await cognee.cognify(datasets=["csv_dated_ds"])

    graph = await get_graph_engine()
    nodes, edges = await graph.get_graph_data()
    rows = {str(node_id) for node_id, props in nodes if props.get("type") == "DltRow"}
    timestamps = {
        props["timestamp_str"]: str(node_id)
        for node_id, props in nodes
        if props.get("type") == "Timestamp"
    }
    assert len(rows) == 3
    # dlt typed shipped_at as DATETIME and order_date as TEXT; both are read by shape.
    assert set(timestamps) == {
        "2024-03-01",
        "2024-03-02 10:15:00",
        "2024-03-15",
        "2024-03-16 08:00:00",
        "2024-06-20",
    }
    # The row's date is the node a document saying "1 March 2024" resolves to.
    assert timestamps["2024-03-01"] == str(timestamp_from_text("1 March 2024").id)

    date_edges = [(str(s), str(t)) for s, t, rel, _ in edges if rel == "order_date"]
    shipped_edges = [(str(s), str(t)) for s, t, rel, _ in edges if rel == "shipped_at"]
    assert len(date_edges) == 3 and len(shipped_edges) == 2  # the empty cell makes no edge
    assert {s for s, _ in date_edges} == rows
    assert {t for _, t in date_edges} <= set(timestamps.values())

    march = (_ms("2024-03-01"), _ms("2024-04-01"))
    in_march = sorted(node["timestamp_str"] for node in await graph.get_timestamps_in_range(*march))
    assert in_march == ["2024-03-01", "2024-03-02 10:15:00", "2024-03-15", "2024-03-16 08:00:00"]

    anchors = await graph.get_temporal_anchors(rows, [], *march)
    june_row = next(s for s, t in date_edges if t == timestamps["2024-06-20"])
    assert anchors["chunk_ids"] == rows - {june_row}, (
        "rows are anchored as chunks, by their own edges"
    )
    assert anchors["entity_ids"] == set()
    assert len(anchors["timestamp_ids"]) == 4

    # Hybrid's chunk lane reads DltRow_text: with no documents in the dataset,
    # every chunk candidate is a row.
    retrieved = await HybridRetriever(chunks_top_k=3, entities_top_k=0).get_retrieved_objects(
        "orders placed in March"
    )
    retrieved_ids = {str(chunk.payload["id"]) for chunk in retrieved["chunks"]}
    assert retrieved_ids == rows


@pytest.mark.asyncio
async def test_dlt_config_narrows_the_csv_time_edges(clean_env, tmp_path):
    """``add(csv, dlt_config={"temporal_columns": ...})`` reaches the CSV loader:
    only the selected column anchors, so a bookkeeping date stays out."""
    from cognee.infrastructure.databases.graph import get_graph_engine

    csv_path = pathlib.Path(tmp_path) / "orders.csv"
    csv_path.write_text(DATED_CSV)
    await cognee.add(
        [str(csv_path)],
        dataset_name="csv_narrowed_ds",
        dlt_config={"temporal_columns": {"orders": ["order_date"]}},
    )
    await cognee.cognify(datasets=["csv_narrowed_ds"])

    graph = await get_graph_engine()
    nodes, edges = await graph.get_graph_data()
    timestamp_ids = {str(i) for i, props in nodes if props.get("type") == "Timestamp"}
    timestamps = {props["timestamp_str"] for _, props in nodes if props.get("type") == "Timestamp"}
    assert timestamps == {"2024-03-01", "2024-03-15", "2024-06-20"}
    # shipped_at no longer anchors in time; its cells are plain value nodes instead.
    shipped_targets = {str(t) for _, t, rel, _ in edges if rel == "shipped_at"}
    assert shipped_targets and not shipped_targets & timestamp_ids


@pytest.mark.asyncio
async def test_a_same_named_csv_in_a_same_named_dataset_of_another_user_is_not_read(
    clean_env, tmp_path
):
    """Dataset names are unique only per owner. Staging keyed by the name put both users'
    ``customers`` table in one database, and the second user's manifest (their raw
    download) held the first user's rows."""
    from cognee.infrastructure.files.utils.open_data_file import open_data_file
    from cognee.modules.users.methods import create_user

    async def add_customers(owner: str, row: str):
        folder = pathlib.Path(tmp_path) / owner
        folder.mkdir()
        (folder / "customers.csv").write_text(f"id,name\n{row}\n")
        user = await create_user(f"{owner}@example.com", "password")
        await cognee.add(
            [str(folder / "customers.csv")],
            dataset_name="main_dataset",
            user=user,
            preferred_loaders={"dlt_csv_loader": {"write_disposition": "append"}},
        )
        dataset = (
            await get_authorized_existing_datasets(
                user=user, permission_type="read", datasets=["main_dataset"]
            )
        )[0]
        manifests = [r for r in await get_dataset_data(dataset.id) if is_dlt_source_manifest(r)]
        location = manifests[0].raw_data_location
        async with open_data_file(location, mode="r", encoding="utf-8") as manifest_file:
            return dataset.id, manifest_file.read()

    alice_dataset, _ = await add_customers("alice", "1,Alice secret")
    mallory_dataset, mallory_manifest = await add_customers("mallory", "2,Mallory")

    assert alice_dataset != mallory_dataset
    assert "Mallory" in mallory_manifest
    assert "Alice secret" not in mallory_manifest
