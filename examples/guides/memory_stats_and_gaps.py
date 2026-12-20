"""Memory stats and gaps: how memory was used, and where it failed to answer.

Every ``remember``, ``recall`` and ``search`` call leaves one operation record.
``get_memory_stats`` aggregates them into calls, failures, latency and tokens per
day, operation, user and dataset. ``get_memory_gaps`` reads what each recall
found: the hit rate, why the others missed, and which questions missed and
whether a later call answered them.

This guide asks a question before anything is stored (a miss), stores the
answer, asks again (a hit), and prints both reports. The same reports are served
by ``GET /api/v1/activity/stats`` and ``GET /api/v1/activity/gaps``, and by the
MCP tools ``memory_stats`` and ``memory_gaps``.
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import cognee
from cognee.modules.operations.memory_gaps import get_memory_gaps
from cognee.modules.operations.memory_stats import get_memory_stats
from cognee.modules.users.methods import get_default_user

DATASET = "memory_stats_guide"
QUESTION = "Who owns the billing service?"


async def main():
    # Prune data and system metadata before running, only if we want "fresh" state.
    await cognee.forget(everything=True)
    started = datetime.now(timezone.utc)

    # Nothing is stored yet: recall answers with the state of the memory, a miss.
    await cognee.recall(QUESTION)

    await cognee.remember(
        "The billing service is owned by the payments team, led by Dana Okafor.",
        dataset_name=DATASET,
        self_improvement=False,
    )

    # The same question again: now a hit, so the gap reads as answered since.
    await cognee.recall(QUESTION)

    user = await get_default_user()
    window = (started, datetime.now(timezone.utc) + timedelta(seconds=1))

    print("Stats")
    for entry in await get_memory_stats(user.id, *window):
        print(
            f"  {entry['day']} {entry['operation']:<9} calls={entry['calls']} "
            f"failed={entry['failed']} seconds={entry['duration_seconds_total']:.1f} "
            f"tokens_in={entry['tokens_in']}"
        )

    gaps = await get_memory_gaps(user.id, *window)
    print("\nGaps")
    print(json.dumps(gaps, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
