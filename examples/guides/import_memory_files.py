"""Import a repository's memory files (CLAUDE.md, AGENTS.md, ...) as stamped coding lessons.

What it shows:
    - Indexing a repository into a code graph (enola, no LLM)
    - cognee.datasets.import_memory_files: each statement of the files becomes one
      coding lesson, anchored to the files and symbols it is about and stamped with
      their current version
    - Reading the report: what was stored, how each anchor was found, which
      references the code no longer holds
    - Importing again: unchanged statements are left alone
    - Checking the stamps later with the CODE `locate` operation, which says
      whether the code a lesson describes changed since

Requires: LLM_API_KEY (one batched call judges the statements, and the lessons are
cognified like any document), the enola binary included with cognee.
Run: MEMORY_FILES_REPO_PATH=/path/to/repo uv run python examples/guides/import_memory_files.py
"""

import asyncio
import os
from pathlib import Path

import cognee
from cognee import SearchType
from cognee.tasks.code_graph import get_code_graph_tasks

CODE_DATASET = "memory_files_guide_code"
MEMORY_DATASET = "memory_files_guide"
MEMORY_FILES = ("CLAUDE.md", "AGENTS.md", "GEMINI.md", ".cursorrules", "MEMORY.md")


async def main():
    repo_path = Path(os.getenv("MEMORY_FILES_REPO_PATH", os.getcwd()))

    # Start clean (optional in your app)
    await cognee.forget(everything=True)

    # The code graph the lessons are stamped against.
    await cognee.run_custom_pipeline(
        tasks=get_code_graph_tasks(str(repo_path)),
        data=str(repo_path),
        dataset=CODE_DATASET,
        pipeline_name="code_graph_pipeline",
        skip_connection_test=True,
    )

    # The caller reads the files; cognee only gets their content.
    files = [
        {"path": name, "content": (repo_path / name).read_text()}
        for name in MEMORY_FILES
        if (repo_path / name).is_file()
    ]
    if not files:
        raise SystemExit(f"No memory file ({', '.join(MEMORY_FILES)}) in {repo_path}")

    # The dataset the lessons live in.
    await cognee.remember("Project memory.", dataset_name=MEMORY_DATASET, self_improvement=False)

    result = await cognee.datasets.import_memory_files(
        dataset=MEMORY_DATASET,
        files=files,
        project_node_sets=[f"repo:{repo_path.name}"],
        code_dataset=CODE_DATASET,
    )
    for report in result.files:
        print(
            f"{report.path}: {report.found} statements, {report.stored} stored, "
            f"{len(report.dropped)} dropped"
        )
    for lesson in result.lessons:
        print(f"\n[{lesson.lesson_type}] {lesson.statement}")
        for anchor in lesson.anchors:
            print(f"  -> {anchor.kind} {anchor.name} ({anchor.evidence}, {anchor.stamp})")
        for reference in lesson.unresolved:
            print(f"  ?? {reference['reference']}: {reference['reason']}")

    # Importing the same files again writes nothing.
    again = await cognee.datasets.import_memory_files(
        dataset=MEMORY_DATASET,
        files=files,
        project_node_sets=[f"repo:{repo_path.name}"],
        code_dataset=CODE_DATASET,
    )
    print(f"\nSecond import: {again.totals.unchanged} unchanged, {again.llm_calls} model calls")

    # Later: what became of the code the lessons were stamped on.
    stamps = [stamp for lesson in result.lessons for stamp in lesson.symbols]
    if stamps:
        located = await cognee.search(
            query_type=SearchType.CODE,
            query_text="",
            datasets=[CODE_DATASET],
            code_query={"operation": "locate", "symbols": stamps},
        )
        print(located)


if __name__ == "__main__":
    asyncio.run(main())
