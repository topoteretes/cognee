"""Move a dataset between Cognee stores as a COGX 1.0 file, and keep a forget forgotten.

COGX 1.0 is an Open Memory Protocol export: every data item of a dataset travels as one
memory with a permanent identifier and a revision, and every forget as a tombstone. Two notes
are stored and exported to one JSON file, and one is read back by its identifier with
cognee.lookup. That note is then forgotten and the dataset exported again. A second dataset
imports the newer file, then the older one that still holds the forgotten note: the receipt
shows the note refused, because its tombstone is already there.

Requires: an embedding provider (the default one needs LLM_API_KEY). No LLM call is made.
Run: uv run python examples/guides/portable_memory_cogx.py
"""

import asyncio
import json
import os

import cognee
from cognee.migration import OMPSource
from cognee.tasks.ingestion.data_item import DataItem

ARTIFACTS = os.path.join(os.path.dirname(__file__), ".artifacts")


def print_receipt(title: str, result) -> None:
    """One line per memory and tombstone of an import: what the store did with it."""
    print(title)
    for record in result.receipt.records:
        reason = f" ({record.reason})" if record.reason else ""
        print(f"  {record.kind:9} {record.identifier}  {record.outcome}{reason}")


async def main():
    await cognee.forget(everything=True)

    await cognee.add(
        [
            DataItem("Status updates are due on Fridays.", label="status-day", literal_text=True),
            DataItem("The staging password is hunter2.", label="password", literal_text=True),
        ],
        dataset_name="team_notes",
    )

    # One JSON file: the manifest, then tombstones, then memories. format="cogx" writes the
    # same records as a directory, with the knowledge graph beside them.
    before = os.path.join(ARTIFACTS, "team_notes_before.json")
    exported = await cognee.export("team_notes", format="cogx_inline", destination=before)
    print(f"Exported {exported.num_memories} memories to {exported.destination}")

    # The export names every memory. lookup returns exactly that one: no search, no ranking.
    with open(before, encoding="utf-8") as file:
        memories = {memory["title"]: memory for memory in json.load(file)["memories"]}
    identifier = memories["password"]["identifier"]
    answer = await cognee.lookup(identifier)
    memory = answer["results"][0]["memory"]
    print(f"lookup {identifier} -> rev {memory['rev'][:12]}: {memory['body']}")

    # Forget the note. A tombstone with the reason replaces it and travels in every export.
    datasets = {dataset.name: dataset for dataset in await cognee.datasets.list_datasets()}
    rows = await cognee.datasets.list_data(datasets["team_notes"].id)
    password_row = next(row for row in rows if row.label == "password")
    await cognee.forget(data_id=password_row.id, dataset="team_notes", reason="error")
    print("lookup after forget:", await cognee.lookup(identifier))

    after = os.path.join(ARTIFACTS, "team_notes_after.json")
    exported = await cognee.export("team_notes", format="cogx_inline", destination=after)
    print(f"Exported {exported.num_memories} memory and {exported.num_tombstones} tombstone")

    # Import into another dataset. Here it is the same store; on another one the call is the same.
    result = await cognee.remember(OMPSource(after), dataset_name="team_notes_copy")
    print_receipt("Import of the newer file:", result)

    # The older file still holds the forgotten note. The tombstone refuses it.
    result = await cognee.remember(OMPSource(before), dataset_name="team_notes_copy")
    print_receipt("Import of the older file:", result)


if __name__ == "__main__":
    asyncio.run(main())
