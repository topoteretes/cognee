"""Memory usage, coverage and health: what memory costs, answers, and whether it is fresh.

Three reports over what memory already records:

- ``cognee.memory.usage()``: calls, failures, latency and tokens per day,
  operation, user and dataset.
- ``cognee.memory.coverage()``: how often recall found stored memory, why the
  others missed, and which questions missed and whether a later call answered.
- ``cognee.memory.health()``: when each connected data source last synced and
  what is wrong with it, the state of each dataset, and the runs that failed.

This guide asks a question before anything is stored (a miss), stores the
answer, asks again (a hit), and prints the three reports. The same reports are
served by ``GET /api/v1/activity/usage``, ``/coverage`` and ``/health``, and by
the MCP tools ``memory_usage``, ``memory_coverage`` and ``memory_health``.
"""

import asyncio
import json
from datetime import timedelta

import cognee

DATASET = "memory_reports_guide"
QUESTION = "Who owns the billing service?"


async def main():
    # Prune data and system metadata before running, only if we want "fresh" state.
    await cognee.forget(everything=True)

    # Nothing is stored yet: recall answers with the state of the memory, a miss.
    await cognee.recall(QUESTION)

    await cognee.remember(
        "The billing service is owned by the payments team, led by Dana Okafor.",
        dataset_name=DATASET,
        self_improvement=False,
    )

    # The same question again: now a hit, so coverage reads it as answered since.
    await cognee.recall(QUESTION)

    usage = await cognee.memory.usage(since=timedelta(hours=1))
    print("Usage")
    for entry in usage["usage"]:
        print(
            f"  {entry['day']} {entry['operation']:<9} calls={entry['calls']} "
            f"failed={entry['failed']} seconds={entry['duration_seconds_total']:.1f} "
            f"tokens_in={entry['tokens_in']}"
        )

    print("\nCoverage")
    print(json.dumps(await cognee.memory.coverage(since=timedelta(hours=1)), indent=2))

    # No data source is connected in this guide, so `sources` is empty; with
    # connectors, stale_after flags the ones that have not synced for a day.
    print("\nHealth")
    health = await cognee.memory.health(since=timedelta(hours=1), stale_after=timedelta(days=1))
    print(json.dumps(health, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
