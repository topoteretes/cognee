"""Give a repository its first lessons, then read them with their stamp status.

What it shows:
    - First lessons: after a repository is indexed, cognee writes instruction
      lessons from its CLAUDE.md, AGENTS.md and README files, and keeps the ones
      that pass the quality gate
    - cognee.datasets.lessons(): a project's lessons with their gate status, the
      status of the code each one names, and the distance from a query
    - cognee.datasets.increase_lesson_use(): counting a lesson as used

Requirements:
    - DISTILLATION_MODE=coding and ACCEPT_LOCAL_FILE_PATH=true (set below)
    - An LLM API key (LLM_API_KEY), which writes and judges the lessons
    - The enola binary included with cognee

The repository must have a CLAUDE.md, AGENTS.md or README, and a project marker
such as pyproject.toml or package.json in its root.

Run it:
    CODING_LESSONS_REPO_PATH=/path/to/some/repo uv run python examples/guides/coding_lessons.py
"""

import asyncio
import os

os.environ.setdefault("DISTILLATION_MODE", "coding")
os.environ.setdefault("ACCEPT_LOCAL_FILE_PATH", "true")

import cognee
from cognee.shared.logging_utils import ERROR, setup_logging
from cognee.tasks.code_graph import enola_serve

DATASET = "coding_lessons_demo"
# The project the lessons belong to. A coding agent's plugin pins its sessions to
# the same node set, so session lessons and first lessons are read together.
PROJECT = ["repo:coding-lessons-demo"]


async def main():
    repo_path = os.environ.get("CODING_LESSONS_REPO_PATH")
    if not repo_path:
        raise SystemExit("Set CODING_LESSONS_REPO_PATH to the folder of a repository.")
    repo_path = os.path.abspath(repo_path)

    print(f"Indexing {repo_path}")
    await cognee.add(repo_path, dataset_name=DATASET, node_set=PROJECT)
    await cognee.cognify(datasets=[DATASET])
    # Indexing the repository starts its first lessons in the background, as an
    # operation of their own. A script waits for them before it reads them.
    await cognee.wait_for_background_tasks()

    dataset = next(d for d in await cognee.datasets.list_datasets() if d.name == DATASET)

    print("\nThe project's lessons, most used first")
    answer = await cognee.datasets.lessons(dataset.id, PROJECT, checkout=repo_path)
    for lesson in answer["lessons"]:
        # stamp_status says whether the code the lesson names changed since the
        # lesson was written: unchanged, changed, moved, removed or several_matches.
        status = lesson.get("stamp_status", "no stamp")
        print(f"  [{lesson['gate_status']}, {status}] {lesson['statement']}")
    if not answer["lessons"]:
        print("  none: the Markdown files held no guidance that passed the quality gate")
        return

    print("\nThe lessons nearest to a question")
    nearest = await cognee.datasets.lessons(
        dataset.id, PROJECT, query="How do I run the tests?", checkout=repo_path
    )
    for lesson in nearest["lessons"][:3]:
        print(f"  {lesson['distance']:.3f}  {lesson['statement']}")

    print("\nCounting the nearest lesson as used")
    used = await cognee.datasets.increase_lesson_use(dataset.id, [nearest["lessons"][0]["data_id"]])
    print(f"  increased: {used['increased']}")


async def run():
    try:
        await main()
    finally:
        # cognee keeps one enola process running to answer about checkouts. A server
        # stops it at shutdown; a script has to stop it itself.
        await enola_serve.stop()


if __name__ == "__main__":
    setup_logging(log_level=ERROR)
    asyncio.run(run())
