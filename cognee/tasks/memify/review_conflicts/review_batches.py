"""Review a planned run batch by batch, several at a time when no fact links them.

``review_batches`` is the task between the plan and the writer. Each batch is read,
reviewed by ``review_entities`` and written before its facts are let go, so a run holds
only the batches in flight. With ``concurrent_batches`` above 1 the reads and LLM calls
of several batches wait at the same time. Only the waiting is shared: every
item still leaves through this task's one stream, so the writer handles one at a time
and no two writes overlap.

The plan orders batches linked by stored conflicts, including those whose facts
were deleted. Live facts can reveal more links during a read. A batch whose facts
touch an earlier batch that had not finished when it was read is put back and
read again once that batch has finished.
"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass

from cognee.shared.logging_utils import get_logger

from .facts import get_endpoints
from .models import ConflictsToFinalize, ConflictsToWrite, ReviewScope
from .plan_review import ReviewBatch, ReviewPlan
from .review_entities import review_entities

logger = get_logger("review_conflicts")

# What a batch's stream answers once it has no item left.
_FINISHED = object()


ReviewItems = AsyncGenerator[ConflictsToWrite | ConflictsToFinalize, None]


@dataclass
class _Lane:
    """One batch in flight: its read, then its review, and the step it is waiting on."""

    batch: ReviewBatch
    step: asyncio.Future
    # How many batches had finished when the read started: the read saw their writes.
    finished_before_read: int
    # Once the read is accepted: the batch's facts, and the review working through them.
    review: tuple[ReviewScope, ReviewItems] | None = None


async def _next_item(stream: AsyncIterator):
    """The stream's next item, or ``_FINISHED``."""
    try:
        return await anext(stream)
    except StopAsyncIteration:
        return _FINISHED


def _find_earlier_batches_to_wait_for(
    plan: ReviewPlan, lane: _Lane, scope: ReviewScope, finished: dict[int, int]
) -> set[int]:
    """Earlier batches whose writes this read may have missed.

    Those hold an entity that one of this batch's facts touches, and had not finished
    when the read started. Only an Entity can be reviewed, so a Timestamp or a chunk at
    the other end of a fact links no batches.
    """
    earlier: set[int] = set()
    for fact in scope.facts.values():
        for endpoint in get_endpoints(fact):
            if scope.nodes[endpoint].get("type") != "Entity":
                continue
            index = plan.batch_of.get(endpoint)
            if index is None or index >= lane.batch.index:
                continue
            if finished.get(index, lane.finished_before_read) >= lane.finished_before_read:
                earlier.add(index)
    return earlier


async def review_batches(
    plan: ReviewPlan,
    failed_entity_ids: list[str],
    skipped_entity_ids: list[str],
    concurrent_batches: int,
) -> AsyncIterator[ConflictsToWrite | ConflictsToFinalize]:
    """Review the plan's batches, ``concurrent_batches`` at a time, and yield each call's
    conflicts to the writer.

    A batch's items come in the order ``review_entities`` yields them, its
    ``ConflictsToFinalize`` last, so the writer finalizes a batch's conflicts as soon as
    that batch is done. Its next LLM call starts only after the item before it was
    written, as within one batch today. The subjects the run failed to review or
    skipped are added to the caller's two lists.
    """
    waiting = list(plan.batches)  # in plan order
    finished: dict[int, int] = {}  # batch index -> how many batches finished before it
    lanes: list[_Lane] = []
    try:
        while waiting or lanes:
            ready = [
                batch for batch in waiting if all(index in finished for index in batch.waits_for)
            ]
            for batch in ready[: concurrent_batches - len(lanes)]:
                waiting.remove(batch)
                read = asyncio.ensure_future(plan.read_batch(batch))
                lanes.append(_Lane(batch, read, finished_before_read=len(finished)))
            await asyncio.wait([lane.step for lane in lanes], return_when=asyncio.FIRST_COMPLETED)
            done = sorted(
                (lane for lane in lanes if lane.step.done()), key=lambda lane: lane.batch.index
            )
            for lane in done:
                result = lane.step.result()
                if lane.review is None:
                    earlier = _find_earlier_batches_to_wait_for(plan, lane, result, finished)
                    if earlier:
                        # Its facts may change under an earlier batch still writing.
                        lane.batch.waits_for |= earlier
                        lanes.remove(lane)
                        waiting.append(lane.batch)
                        waiting.sort(key=lambda batch: batch.index)
                        continue
                    review = lane.review = (
                        result,
                        review_entities(result, failed_entity_ids, skipped_entity_ids),
                    )
                else:
                    review = lane.review
                    if result is _FINISHED:
                        lanes.remove(lane)
                        finished[lane.batch.index] = len(finished)
                        continue
                    yield result
                    if isinstance(result, ConflictsToFinalize):
                        plan.keep_conflict_changes(review[0], result)
                lane.step = asyncio.ensure_future(_next_item(review[1]))
            # These still name the lanes that finished or were put back in this pass, and
            # through them their batches' facts. Let go before the next read starts.
            done = lane = read = result = review = None
    finally:
        # Reached with lanes only when the run stops early: nothing may keep running.
        for lane in lanes:
            lane.step.cancel()
        await asyncio.gather(*(lane.step for lane in lanes), return_exceptions=True)
        for lane in lanes:
            if lane.review is not None:
                await lane.review[1].aclose()
