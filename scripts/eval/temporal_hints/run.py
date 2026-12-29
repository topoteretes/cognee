"""Run graph extraction over the prepared documents with one prompt variant (SDK-961).

Each document is chunked with cognee's TextChunker. Every chunk goes through
cognee's extraction call with the default graph prompt; the Timestamp nodes the
LLM returns are appended to ``results/<variant>-<chunk_size>-run<n>.jsonl``.
Chunks already in that file are skipped, so an interrupted run resumes.

Variants: ``none`` (no date hints) and ``cognee`` (the hints of the cognee
checkout on ``PYTHONPATH``, from ``document_temporal_hints``). The hints are
passed through untouched, so the same script measures any revision: put a
worktree of an older commit first on ``PYTHONPATH`` to measure its hints.
"""

import argparse
import asyncio
import json
from pathlib import Path

from cognee.infrastructure.llm.extraction.knowledge_graph.extract_content_graph import (
    extract_content_graph,
)
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.data.processing.document_types import TextDocument
from cognee.modules.engine.utils.temporal_hints import document_temporal_hints
from cognee.shared.data_models import KnowledgeGraph

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"


async def main(variant: str, chunk_size: int, run: int, documents: str, tag: str) -> None:
    out_dir = RESULTS_DIR if documents == "documents" else RESULTS_DIR / documents
    out_dir.mkdir(exist_ok=True)
    name = f"{variant}-{tag}" if tag else variant
    out_path = out_dir / f"{name}-{chunk_size}-run{run}.jsonl"
    done = finished_chunks(out_path)
    await asyncio.gather(
        *(
            process_document(document, variant, chunk_size, done, out_path)
            for document in read_documents(documents)
        )
    )


async def process_document(
    document: dict, variant: str, chunk_size: int, done: set, out_path: Path
) -> None:
    """Extract every unfinished chunk of one document and append its results."""
    chunks = await chunk_document(document, chunk_size)
    hints = HINT_BUILDERS[variant]([c["text"] for c in chunks])
    pending = [
        (c, h)
        for c, h in zip(chunks, hints)
        if (document["corpus"], document["name"], c["index"]) not in done
    ]
    timestamps = await asyncio.gather(*(extract_timestamps(c["text"], h) for c, h in pending))
    append_results(out_path, document, [c for c, _ in pending], timestamps)


def parse_args() -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", required=True, choices=list(HINT_BUILDERS))
    parser.add_argument("--chunk-size", type=int, required=True, help="chunk limit in tokens")
    parser.add_argument("--run", type=int, default=1, help="repeat number, one file per run")
    parser.add_argument(
        "--documents",
        default="documents",
        choices=["documents", "sanity"],
        help="labelled corpora, or the unlabelled sanity texts (results in results/sanity/)",
    )
    parser.add_argument(
        "--tag", default="", help="added to the results file name, e.g. the measured revision"
    )
    args = parser.parse_args()
    return {
        "variant": args.variant,
        "chunk_size": args.chunk_size,
        "run": args.run,
        "documents": args.documents,
        "tag": args.tag,
    }


async def extract_timestamps(text: str, hints) -> list[str]:
    """Names of the Timestamp nodes cognee's extraction call returns for one chunk.

    ``hints`` is whatever this cognee revision's ``document_temporal_hints`` returns
    for the chunk (or None); cognee renders it into its default prompt.
    """
    graph = await extract_content_graph(text, KnowledgeGraph, temporal_hints=hints)
    return [node.name for node in graph.nodes if node.type.lower() == "timestamp"]


async def chunk_document(document: dict, chunk_size: int) -> list[dict]:
    """The document's chunks as ingestion cuts them, with their offsets in its text."""
    source = TextDocument(
        name=document["name"], raw_data_location="", external_metadata=None, mime_type="text/plain"
    )

    async def get_text():
        yield document["text"]

    texts = [chunk.text async for chunk in TextChunker(source, get_text, chunk_size).read()]
    if "".join(texts) != document["text"]:
        raise ValueError(f"{document['name']}: chunks do not tile the text, offsets would be wrong")
    starts = [sum(len(text) for text in texts[:i]) for i in range(len(texts))]
    return [
        {"index": i, "start": s, "end": s + len(t), "text": t}
        for i, (s, t) in enumerate(zip(starts, texts))
    ]


def read_documents(documents: str) -> list[dict]:
    with (HERE / "data" / f"{documents}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def finished_chunks(path: Path) -> set[tuple[str, str, int]]:
    """(corpus, document name, chunk index) of every chunk already saved in ``path``.

    The corpus is part of the key: translated corpora reuse their documents' names.
    """
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as file:
        return {(row["corpus"], row["document"], row["index"]) for row in map(json.loads, file)}


def append_results(path: Path, document: dict, chunks: list[dict], timestamps: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for chunk, names in zip(chunks, timestamps):
            row = {"corpus": document["corpus"], "document": document["name"]}
            row |= {"index": chunk["index"], "start": chunk["start"], "end": chunk["end"]}
            file.write(json.dumps(row | {"timestamps": names}, ensure_ascii=False) + "\n")


HINT_BUILDERS = {
    "none": lambda texts: [None] * len(texts),
    "cognee": document_temporal_hints,
}


if __name__ == "__main__":
    asyncio.run(main(**parse_args()))
