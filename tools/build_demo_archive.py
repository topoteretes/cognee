"""Build the COGX archive bundled with `cognee-cli demo`.

Maintainer tool, run once when the demo content changes:

    LLM_API_KEY=... uv run python tools/build_demo_archive.py

It cognifies the bundled quickstart sample (`cognee/cli/samples/quickstart.txt`)
in a throwaway store, exports the dataset as a COGX 1.0 bundle, and writes the
bundle's graph extension into `cognee/cli/samples/demo_graph/` as a COGX 0.2
record archive of graph records only:

- The bundle's memories are left out. Importing a memory calls `add()`, whose
  pipeline demands a working LLM connection — the whole point of the demo is
  to need no API key. The chunk text survives regardless: the exporter writes
  every DocumentChunk as a raw node, which is exactly what CHUNKS_LEXICAL
  retrieval reads.
- The records no longer name the memories they were derived from, since the
  archive carries none.

The resulting archive is committed; `cognee-cli demo` restores it graph-only
(no embeddings) via `remember(open_archive_source(...), index_vectors=False)`.

Requires a configured LLM (and embedding) provider — this script performs the
one real cognify so end users never have to.
"""

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "cognee" / "cli" / "samples"
QUICKSTART = SAMPLES_DIR / "quickstart.txt"
ARCHIVE_DIR = SAMPLES_DIR / "demo_graph"
DATASET_NAME = "demo_archive_seed"


async def build() -> None:
    # Isolate the build in a scratch store so it never touches (or reads)
    # the developer's own cognee databases.
    scratch = Path(tempfile.mkdtemp(prefix="cognee_demo_build_"))
    print(f"Scratch store: {scratch}")

    import cognee
    from cognee import config

    config.system_root_directory(str(scratch / "system"))
    config.data_root_directory(str(scratch / "data"))

    text = QUICKSTART.read_text(encoding="utf-8")
    print("Cognifying the quickstart sample (this makes real LLM calls)...")
    # Small chunks, one per paragraph-ish: CHUNKS_LEXICAL returns whole chunks
    # as answers and the demo prints them in full, so a chunk must BE a
    # displayable answer — with one document-sized chunk every query returns
    # the same intro text and the facts never fit on screen.
    await cognee.remember(text, dataset_name=DATASET_NAME, self_improvement=False, chunk_size=60)

    from cognee.modules.migration.cogx import COGXArchiveWriter, COGXRawNode, read_archive
    from cognee.modules.migration.omp_bundle import GRAPH_DIRECTORY

    bundle = scratch / "bundle"
    print(f"Exporting the dataset to {bundle} ...")
    await cognee.export(DATASET_NAME, format="cogx", destination=bundle)

    print(f"Writing the graph records to {ARCHIVE_DIR} ...")
    if ARCHIVE_DIR.exists():
        shutil.rmtree(ARCHIVE_DIR)
    exported = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    with COGXArchiveWriter(ARCHIVE_DIR, source_system="cognee") as writer:
        writer.embedding_model = exported.get("cognee.embedding_model")
        writer.migration_revision = exported.get("cognee.migration_revision")
        writer.coverage = exported.get("cognee.coverage", {})
        writer.add_note(
            "Bundled cognee-cli demo archive: graph records only, so the "
            "import is zero-LLM and key-free (built by tools/build_demo_archive.py)."
        )
        for record in read_archive(bundle / GRAPH_DIRECTORY):
            if isinstance(record, COGXRawNode):
                # The exporter records absolute build-machine paths in
                # raw_data_location; null them so the bundled archive neither
                # ships the maintainer's filesystem layout nor imports dead
                # file:// provenance on user machines.
                node = dict(record.properties)
                if "raw_data_location" in node:
                    node["raw_data_location"] = None
                writer.write_raw_node(node)
            else:
                record.derived_from = None
                writer.write(record)

    print(f"Final counts: {writer.counts}")
    for path in sorted(ARCHIVE_DIR.iterdir()):
        print(f"  {path.name}  {path.stat().st_size} bytes")

    shutil.rmtree(scratch, ignore_errors=True)
    print("Done. Commit the archive directory.")


if __name__ == "__main__":
    if not QUICKSTART.exists():
        sys.exit(f"Quickstart sample not found: {QUICKSTART}")
    asyncio.run(build())
