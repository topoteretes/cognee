"""Local-folder source demo: a folder stays in sync with its dataset (FR-0032).

A folder source binds one root directory to one dataset. Each sync lists the
root the way ingest would, compares it with the rows that came from that
root, and applies the difference: new files are added, edited files updated
in place, deleted or renamed files forgotten — behind a preview, under the
dataset lock, with every run recorded.

This script builds a small folder in a temporary directory, creates a source
for it (adopting nothing, since the dataset is empty), previews and applies,
then edits, deletes, renames and adds files and syncs again. The same source
is available over REST at ``/api/v1/integrations/local_folder/...`` and on a
schedule through the integrations sync policy; the team CLI wraps it as
``scripts/cognee_ingest.py source|sync|schedule``.

Setup: set your LLM key (``LLM_API_KEY``) in ``.env`` like any other cognee
example. Run it against a throwaway instance (scratch ``SYSTEM_ROOT_DIRECTORY``
and ``DATA_ROOT_DIRECTORY``): it prunes the instance it runs against.

Run it:

    uv run python examples/guides/local_folder_sync.py
"""

import asyncio
import tempfile
from pathlib import Path

import cognee
from cognee.modules.data.methods import load_or_create_datasets
from cognee.modules.integrations.local_folder.options import LocalFolderOptions
from cognee.modules.integrations.local_folder.service import create_source, execute_run
from cognee.modules.users.methods import get_default_user

DATASET_NAME = "local_folder_demo"


async def main():
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)
    user = await get_default_user()
    [dataset] = await load_or_create_datasets(
        dataset_names=[DATASET_NAME], existing_datasets=[], user=user
    )

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "alpha.md").write_text("Alpha tells the story of the first comet.")
        (root / "bravo.md").write_text("Bravo marks the second comet.")
        (root / "charlie.md").write_text("Charlie charts the third comet.")

        source = await create_source(
            user,
            root=str(root),
            dataset_id=dataset.id,
            options=LocalFolderOptions(documents_only=True),
        )
        print(f"source {source.provider_account_id} created for {root}")

        preview = await execute_run(source, mode="preview", trigger="api", actor_user=user)
        print(f"preview: {preview.state} {preview.counts}")

        applied = await execute_run(source, mode="apply", trigger="api", actor_user=user)
        print(f"apply: {applied.state} {applied.applied_counts}")

        # Drift: edit one file, delete one, rename one (identical bytes), add one.
        (root / "alpha.md").write_text("Alpha tells the story of the first comet, revised.")
        (root / "bravo.md").unlink()
        (root / "charlie.md").rename(root / "charlie2.md")
        (root / "delta.md").write_text("Delta discovers the fourth comet.")

        preview = await execute_run(source, mode="preview", trigger="api", actor_user=user)
        print(f"preview after drift: {preview.state} {preview.counts}")

        applied = await execute_run(source, mode="apply", trigger="api", actor_user=user)
        print(f"apply after drift: {applied.state} {applied.applied_counts}")

        results = await cognee.search(
            "Who revised the story of the first comet?",
            datasets=[DATASET_NAME],
            query_type=cognee.SearchType.CHUNKS,
        )
        print(results)


if __name__ == "__main__":
    asyncio.run(main())
