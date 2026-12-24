"""How a planned run's batches are reviewed: in order, several at once, and never out of step.

The first half drives the scheduler with a scripted reader and reviewer, to pin what runs
when. The second half runs the real plan, reader, reviewer and writer against a graph
kept in memory, and checks that several batches at once leave the graph exactly as one
batch at a time does.
"""

import asyncio
import copy
import gc
import importlib
import random
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest

from cognee.infrastructure.llm.exceptions import LLMPaymentRequiredError
from cognee.modules.engine.models import FactConflict
from cognee.modules.engine.utils.generate_edge_object_id import generate_edge_object_id
from cognee.modules.graph.utils.fact_conflicts import fact_status
from cognee.modules.pipelines.models import PipelineContext
from cognee.modules.provenance.edge_evidence.lookup import EdgeEvidenceRecord, EntityEvidence
from cognee.tasks.memify.consolidate_entities import plan_edge_repointing
from cognee.tasks.memify.review_conflicts import plan_review, read_facts, write_conflicts
from cognee.tasks.memify.review_conflicts.models import (
    AcceptedConflict,
    ConflictsToFinalize,
    ConflictsToWrite,
    ReviewScope,
)
from cognee.tasks.memify.review_conflicts.plan_review import ReviewBatch, ReviewPlan
from cognee.tasks.memify.review_conflicts.read_facts import StoredConflicts
from cognee.tasks.memify.review_conflicts.schema import ReportedConflict, ReviewResponse

review_batches = importlib.import_module("cognee.tasks.memify.review_conflicts.review_batches")
review_entities = importlib.import_module("cognee.tasks.memify.review_conflicts.review_entities")


# --- a scripted reader and reviewer ------------------------------------------


class Script:
    """Batches of named entities, the claims between them, and a log of what ran when."""

    def __init__(self, monkeypatch, batches, claims=(), calls_per_batch=1, kinds=None):
        self.claims = list(claims)
        self.calls_per_batch = calls_per_batch
        self.kinds = kinds or {}  # node id -> type, for the ones that are not entities
        self.log = []
        self.in_flight = 0
        self.most_in_flight = 0
        self.before_read = {}  # batch index -> coroutine function awaited by its reads
        self.before_call = {}  # (batch index, call number) -> coroutine function
        self.plan = ReviewPlan(
            dataset_id="dataset",
            since=None,
            dataset_node_ids=None,
            stored_conflicts=StoredConflicts({}, [], []),
            batches=[ReviewBatch(index, list(ids)) for index, ids in enumerate(batches)],
            batch_of={entity: index for index, ids in enumerate(batches) for entity in ids},
        )
        monkeypatch.setattr(plan_review, "read_batch_facts", self.read)
        monkeypatch.setattr(review_batches, "review_entities", self.review)

    def index_of(self, scope):
        return self.plan.batch_of[next(iter(scope.entities))]

    async def read(self, entity_ids, *, stored_conflicts, **kwargs):
        index = self.plan.batch_of[entity_ids[0]]
        self.log.append(("read", index))
        if index in self.before_read:
            await self.before_read[index]()
        entities = {entity: {"id": entity, "type": "Entity"} for entity in entity_ids}
        nodes = dict(entities)
        facts = {}
        for number, (source, target) in enumerate(self.claims):
            if source in entities or target in entities:
                for endpoint in (source, target):
                    nodes.setdefault(
                        endpoint, {"id": endpoint, "type": self.kinds.get(endpoint, "Entity")}
                    )
                facts[f"claim-{number}"] = {"source": source, "target": target}
        self.log.append(("read done", index, sorted(stored_conflicts.by_id)))
        return ReviewScope("dataset", entities, facts, nodes=nodes)

    async def review(self, scope, failed_entity_ids, skipped_entity_ids):
        index = self.index_of(scope)
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            for call in range(self.calls_per_batch):
                self.log.append(("call", index, call))
                if (index, call) in self.before_call:
                    await self.before_call[(index, call)]()
                await asyncio.sleep(0)
                yield ConflictsToWrite(scope, dropped_conflict_ids=[f"call {index}.{call}"])
            yield ConflictsToFinalize(dropped_conflict_ids=[f"batch {index}"])
        finally:
            self.in_flight -= 1
            self.log.append(("closed", index))

    async def run(self, concurrent_batches, write=None):
        """Drive the stream as the pipeline runner does: one item at a time to the writer."""
        async for item in review_batches.review_batches(self.plan, [], [], concurrent_batches):
            name = item.dropped_conflict_ids[0]
            self.log.append(("write", name))
            if write is not None:
                await write(item)
            self.log.append(("written", name))

    def position(self, *event):
        return self.log.index(event)

    def reads(self):
        return [event[1] for event in self.log if event[0] == "read"]


async def finish(awaitable):
    """Fail instead of hanging when batches wait for each other forever."""
    return await asyncio.wait_for(awaitable, timeout=10)


@pytest.mark.asyncio
async def test_one_batch_at_a_time_reads_and_finishes_each_batch_in_plan_order(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], claims=[("a", "b")], calls_per_batch=2)

    await finish(script.run(concurrent_batches=1))

    assert script.reads() == [0, 1, 2]  # nothing is read twice
    assert script.most_in_flight == 1
    assert [event for event in script.log if event[0] in ("read", "written")] == [
        ("read", 0),
        ("written", "call 0.0"),
        ("written", "call 0.1"),
        ("written", "batch 0"),  # finalized before the next batch is even read
        ("read", 1),
        ("written", "call 1.0"),
        ("written", "call 1.1"),
        ("written", "batch 1"),
        ("read", 2),
        ("written", "call 2.0"),
        ("written", "call 2.1"),
        ("written", "batch 2"),
    ]
    assert all(batch.waits_for == set() for batch in script.plan.batches)


@pytest.mark.asyncio
async def test_batches_no_fact_links_wait_for_their_llm_calls_together(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"]])
    both_started = asyncio.Event()

    async def call_started():
        if sum(1 for event in script.log if event[0] == "call") == 2:
            both_started.set()
        await both_started.wait()  # each call ends only once the other is in flight too

    script.before_call = {(0, 0): call_started, (1, 0): call_started}

    await finish(script.run(concurrent_batches=2))

    assert script.most_in_flight == 2
    assert script.reads() == [0, 1]
    assert script.position("call", 1, 0) < script.position("write", "call 0.0")


@pytest.mark.asyncio
async def test_no_more_batches_are_in_flight_than_the_setting_allows(monkeypatch):
    script = Script(monkeypatch, [[f"e{index}"] for index in range(7)], calls_per_batch=3)

    await finish(script.run(concurrent_batches=3))

    assert script.most_in_flight == 3
    assert sorted(script.reads()) == list(range(7))
    assert sum(1 for event in script.log if event[0] == "written") == 7 * 4


@pytest.mark.asyncio
async def test_a_batch_linked_to_an_unfinished_earlier_batch_is_read_again_after_it(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], claims=[("a", "b")])
    second_was_read = asyncio.Event()

    async def until_second_was_read():
        while ("read done", 1, []) not in script.log:
            await asyncio.sleep(0)
        second_was_read.set()

    script.before_call = {(0, 0): until_second_was_read}  # batch 0 is still calling

    await finish(script.run(concurrent_batches=3))

    assert second_was_read.is_set()
    assert script.reads() == [0, 1, 2, 1]  # read, put back, read again
    assert script.plan.batches[1].waits_for == {0}
    assert script.plan.batches[2].waits_for == set()  # no fact links it: it ran alongside
    # The second read, and so every call of batch 1, follows batch 0's last write.
    second_read = len(script.log) - 1 - script.log[::-1].index(("read", 1))
    assert script.position("written", "batch 0") < second_read < script.position("call", 1, 0)
    assert script.position("call", 2, 0) < script.position("written", "batch 0")


@pytest.mark.asyncio
async def test_a_batch_read_while_an_earlier_one_was_finishing_is_read_again(monkeypatch):
    """Its read began before the earlier batch's last write, so it may hold what that write changed."""
    script = Script(monkeypatch, [["a"], ["b"]], claims=[("a", "b")])
    slow_reads = iter([True])

    async def until_first_batch_finished():
        if next(slow_reads, False):
            while ("closed", 0) not in script.log:
                await asyncio.sleep(0)

    script.before_read = {1: until_first_batch_finished}

    await finish(script.run(concurrent_batches=2))

    assert script.reads() == [0, 1, 1]
    assert script.position("written", "batch 0") < script.position("call", 1, 0)


def _watch_facts_held(script, monkeypatch):
    """Return a function that lists the batches whose read facts are still held."""
    scopes = []
    read = script.read

    async def watched_read(entity_ids, **kwargs):
        scope = await read(entity_ids, **kwargs)
        scopes.append(weakref.ref(scope))
        return scope

    def batches_held():
        gc.collect()
        return sorted(script.index_of(scope()) for scope in scopes if scope() is not None)

    monkeypatch.setattr(plan_review, "read_batch_facts", watched_read)
    return batches_held


@pytest.mark.asyncio
async def test_a_finished_batchs_facts_are_let_go_before_the_next_read(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], calls_per_batch=2)
    batches_held = _watch_facts_held(script, monkeypatch)
    held_at_read_start = []

    async def note_what_is_held():
        held_at_read_start.append(batches_held())

    script.before_read = {0: note_what_is_held, 1: note_what_is_held, 2: note_what_is_held}

    await finish(script.run(concurrent_batches=1))

    assert script.reads() == [0, 1, 2]
    assert held_at_read_start == [[], [], []]


@pytest.mark.asyncio
async def test_a_put_back_batchs_facts_are_let_go_while_it_waits(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], claims=[("a", "b")])
    batches_held = _watch_facts_held(script, monkeypatch)
    held_during_first_call = []

    async def after_second_was_read():
        while ("read done", 1, []) not in script.log:
            await asyncio.sleep(0)
        held_during_first_call.append(batches_held())

    script.before_call = {(0, 0): after_second_was_read}  # batch 0 is still calling

    await finish(script.run(concurrent_batches=3))

    assert script.reads() == [0, 1, 2, 1]  # read, put back, read again
    # Batch 1 was put back to wait for batch 0, so the facts of its first read are gone.
    assert held_during_first_call == [[0, 2]]


@pytest.mark.asyncio
async def test_only_a_shared_entity_makes_a_batch_wait(monkeypatch):
    """A date or a chunk two batches both name is reviewed by neither."""
    script = Script(
        monkeypatch,
        [["a", "2020"], ["b"]],  # the Timestamp is a candidate of batch 0 until it is read
        claims=[("b", "2020"), ("chunk", "b"), ("a", "2020")],
        kinds={"2020": "Timestamp", "chunk": "DocumentChunk"},
    )
    both_started = asyncio.Event()

    async def call_started():
        if sum(1 for event in script.log if event[0] == "call") == 2:
            both_started.set()
        await both_started.wait()

    script.before_call = {(0, 0): call_started, (1, 0): call_started}

    await finish(script.run(concurrent_batches=2))

    assert script.reads() == [0, 1]
    assert script.plan.batches[1].waits_for == set()


@pytest.mark.asyncio
async def test_a_batch_asks_for_its_next_call_only_after_its_last_was_written(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], calls_per_batch=3)
    writing = []

    async def slow_write(item):
        assert not writing  # the writer has one item at a time
        writing.append(item)
        for _ in range(5):
            await asyncio.sleep(0)
        writing.clear()

    await finish(script.run(concurrent_batches=3, write=slow_write))

    assert script.most_in_flight == 3
    for index in range(3):
        for call in range(1, 3):
            assert script.position("written", f"call {index}.{call - 1}") < script.position(
                "call", index, call
            )
        assert script.position("written", f"call {index}.2") < script.position(
            "write", f"batch {index}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [LLMPaymentRequiredError(), RuntimeError("the read failed")])
async def test_an_error_in_one_batch_stops_the_others_and_leaves_nothing_running(
    monkeypatch, error
):
    script = Script(monkeypatch, [["a"], ["b"], ["c"]], calls_per_batch=2)
    never = asyncio.Event()

    async def fail():
        while ("call", 1, 0) not in script.log:
            await asyncio.sleep(0)
        raise error

    script.before_call = {(0, 0): fail, (1, 0): never.wait}

    with pytest.raises(type(error)):
        await finish(script.run(concurrent_batches=2))

    assert ("closed", 1) in script.log  # its review was closed, not left waiting
    assert ("read", 2) not in script.log
    assert script.in_flight == 0
    assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []


@pytest.mark.asyncio
async def test_closing_the_stream_stops_every_batch(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"]], calls_per_batch=2)
    stream = review_batches.review_batches(script.plan, [], [], 2)

    await finish(anext(stream))
    await finish(stream.aclose())

    assert ("closed", 0) in script.log and ("closed", 1) in script.log
    assert script.in_flight == 0
    assert [task for task in asyncio.all_tasks() if task is not asyncio.current_task()] == []


@pytest.mark.asyncio
async def test_a_later_batch_reads_the_conflicts_an_earlier_one_wrote(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"]], claims=[("a", "b")])
    conflict = SimpleNamespace(id="about-a")

    async def review(scope, failed_entity_ids, skipped_entity_ids):
        if script.index_of(scope) == 0:
            accepted = AcceptedConflict(conflict, {})
            yield ConflictsToWrite(scope, [accepted])
            yield ConflictsToFinalize(accepted_conflicts=[accepted])
        else:
            yield ConflictsToFinalize()

    monkeypatch.setattr(review_batches, "review_entities", review)
    async for item in review_batches.review_batches(script.plan, [], [], 2):
        if isinstance(item, ConflictsToWrite):
            # What the writer does once the conflict is stored.
            item.scope.conflicts["about-a"] = {"id": "about-a", "about_id": "a"}

    assert script.plan.stored_conflicts.by_id == {"about-a": {"id": "about-a", "about_id": "a"}}
    # Batch 1 was read once before the conflict existed, and again with it.
    assert [event[2] for event in script.log if event[:2] == ("read done", 1)] == [
        [],
        ["about-a"],
    ]


@pytest.mark.asyncio
async def test_failed_and_skipped_entities_of_every_batch_reach_the_callers_lists(monkeypatch):
    script = Script(monkeypatch, [["a"], ["b"]])

    async def review(scope, failed_entity_ids, skipped_entity_ids):
        failed_entity_ids.extend(scope.entities)
        skipped_entity_ids.append(f"skipped with {next(iter(scope.entities))}")
        yield ConflictsToFinalize()

    monkeypatch.setattr(review_batches, "review_entities", review)
    failed, skipped = [], []
    _ = [item async for item in review_batches.review_batches(script.plan, failed, skipped, 2)]

    assert sorted(failed) == ["a", "b"]
    assert sorted(skipped) == ["skipped with a", "skipped with b"]


@pytest.mark.asyncio
async def test_a_plan_without_batches_yields_nothing(monkeypatch):
    script = Script(monkeypatch, [])
    await finish(script.run(concurrent_batches=4))
    assert script.log == []


# --- several batches at once leave the graph as one at a time does -----------


class MemoryGraph:
    """A graph the real reader and writer both work on."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.reads = 0

    def node(self, name, type="Entity", **properties):
        node_id = str(uuid5(NAMESPACE_URL, f"test:{type}:{name}"))
        self.nodes[node_id] = {"id": node_id, "name": name, "type": type, **properties}
        return node_id

    def edge(self, source, target, relationship, **properties):
        edge_id = generate_edge_object_id(source, target, relationship)
        self.edges[(source, target, relationship)] = {"edge_object_id": edge_id, **properties}
        return edge_id

    async def get_filtered_graph_data(self, filters, *, include_edges=True):
        key, wanted = next(iter(filters[0].items()))
        return [
            (node_id, copy.deepcopy(node))
            for node_id, node in self.nodes.items()
            if (node_id if key == "id" else node["type"]) in wanted
        ], []

    async def get_neighborhood(self, ids, depth=1, edge_types=None):
        self.reads += 1
        await asyncio.sleep(0)  # a real read lets other batches run
        selected = set(ids)
        for source, target, relationship in self.edges:
            if edge_types and relationship not in edge_types:
                continue
            if source in ids or target in ids:
                selected.update((source, target))
        return (
            [(key, copy.deepcopy(node)) for key, node in self.nodes.items() if key in selected],
            [
                (source, target, relationship, copy.deepcopy(properties))
                for (source, target, relationship), properties in self.edges.items()
                if source in selected and target in selected
            ],
        )

    async def add_nodes(self, items):
        await asyncio.sleep(0)
        for node in items:
            self.nodes[str(node.id)] = node.model_dump(mode="json")

    async def add_edges(self, items):
        await asyncio.sleep(0)
        for source, target, relationship, properties in items:
            self.edges[(source, target, relationship)] = copy.deepcopy(properties)

    async def delete_edge_triples(self, items):
        for edge in items:
            self.edges.pop((edge.source_id, edge.target_id, edge.relationship_name), None)

    async def delete_nodes(self, ids):
        for node_id in ids:
            self.nodes.pop(node_id, None)
        for key in [key for key in self.edges if key[0] in ids or key[1] in ids]:
            del self.edges[key]

    def state(self):
        """Everything stored, sorted, without the times a node was written at.

        Batches no fact links may write in either order, so the order nodes and edges
        were stored in is not part of the result.
        """
        volatile = ("created_at", "updated_at")
        return (
            sorted(
                (node_id, {key: value for key, value in node.items() if key not in volatile})
                for node_id, node in self.nodes.items()
            ),
            sorted(self.edges.items()),
        )


class WordTokenizer:
    def count_tokens(self, text):
        return len(text.split())


def build_run(monkeypatch, delay_seed, extra_citations=0):
    """Companies and people who each claim the other, in batches a claim often links.

    A company names two CEOs and a person is named by several companies, so one claim
    belongs to the sections of two subjects that are usually in different batches: each
    of their conflicts marks it.
    """
    graph = MemoryGraph()
    # The same dataset on every build: a conflict's id is derived from it.
    dataset_id = str(uuid5(NAMESPACE_URL, "test:dataset"))
    people = [graph.node(f"Person {index}") for index in range(7)]
    records, claims, rows, facts = [], [], {}, {}
    for index in range(20):
        company = graph.node(f"Company {index}")
        # Company 17 to 19 name people nobody else does: their batches wait for no one.
        named = (
            [graph.node(f"Lone {index}.{offset}") for offset in (0, 1)]
            if index >= 17
            else [people[(index + offset) % len(people)] for offset in (0, 2)]
        )
        for offset, person in enumerate(named):
            chunk = graph.node(f"chunk {index}.{offset}", "DocumentChunk")
            claim = graph.edge(company, person, "has_ceo", edge_text=f"claim {index}.{offset}")
            facts[claim] = (company, person)
            claims.append((company, person))
            # Extra chunks can put the two claims on opposite sides of a batch boundary.
            data_id = uuid4()
            chunks = [chunk]
            if index == 0 and offset == 0:
                chunks.extend(
                    graph.node(f"extra {i}", "DocumentChunk") for i in range(extra_citations)
                )
            for i, source in enumerate(chunks):
                records.append(EdgeEvidenceRecord(UUID(claim), data_id, UUID(source), i, "doc"))
            for entity in (company, person):
                rows[entity] = rows.get(entity, 0) + len(chunks)

    async def get_entity_evidence(asked_dataset_id, entity_ids=None):
        linked = {}
        for source, target in claims:
            linked.setdefault(source, set()).add(target)
            linked.setdefault(target, set()).add(source)
        return EntityEvidence(dict(rows), linked)

    async def get_edge_sources(asked_dataset_id, edge_ids):
        requested = set(edge_ids)
        return [record for record in records if record.edge_id in requested]

    delays = random.Random(delay_seed)

    async def ask_llm(prompt, system_prompt):
        """Report every subject's CEO claims as one conflict, after a wait of its own length."""
        await asyncio.sleep(delays.random() / 200)
        label_of_node = {node_id: label for label, node_id in prompt.node_labels.items()}
        label_of_fact = {fact_id: label for label, fact_id in prompt.fact_labels.items()}
        conflicts = []
        for subject, fact_ids in prompt.shown_facts.items():
            labels = [label_of_fact[fact_id] for fact_id in fact_ids if subject in facts[fact_id]]
            if len(labels) >= 2:
                conflicts.append(
                    ReportedConflict(
                        about=label_of_node[subject],
                        attribute="has_ceo",
                        kind="fixed",
                        text="The documents disagree.",
                        conflicting=labels,
                    )
                )
        return ReviewResponse(
            reviewed=[label_of_node[subject] for subject in prompt.shown_facts],
            conflicts=conflicts,
        )

    async def store(items, custom_edges=None, ctx=None):
        await graph.add_nodes(items)
        await graph.add_edges(custom_edges or [])

    vector = SimpleNamespace(delete_data_points=AsyncMock())
    monkeypatch.setattr(plan_review, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(plan_review, "get_entity_evidence", get_entity_evidence)
    monkeypatch.setattr(plan_review, "get_evidence_endpoints", AsyncMock(return_value=facts))
    monkeypatch.setattr(read_facts, "get_graph_engine", AsyncMock(return_value=graph))
    monkeypatch.setattr(read_facts, "backend_access_control_enabled", lambda: True)
    monkeypatch.setattr(read_facts, "get_edge_sources", get_edge_sources)
    monkeypatch.setattr(review_entities, "get_llm_tokenizer", lambda: WordTokenizer())
    monkeypatch.setattr(review_entities, "get_llm_token_ceiling", lambda: 16_384)
    monkeypatch.setattr(review_entities, "_ask_llm", ask_llm)
    monkeypatch.setattr(
        write_conflicts,
        "get_unified_engine",
        AsyncMock(return_value=SimpleNamespace(graph=graph, vector=vector)),
    )
    monkeypatch.setattr(write_conflicts, "add_data_points", store)
    ctx = PipelineContext(dataset=SimpleNamespace(id=dataset_id), data_item={})
    return graph, ctx


@pytest.mark.asyncio
async def test_first_review_follows_cited_facts_after_consolidation(monkeypatch):
    graph, ctx = build_run(monkeypatch, delay_seed=0)
    duplicate = next(k for k, node in graph.nodes.items() if node["name"] == "Company 17")
    canonical = graph.node("Company-17")
    edges = [(*key, props) for key, props in graph.edges.items()]
    await graph.add_edges(plan_edge_repointing(edges, {duplicate: canonical}))
    await graph.delete_nodes([duplicate])

    plan = await plan_review.plan_review(None, evidence_rows_per_batch=6, ctx=ctx)
    assert duplicate not in plan.batch_of
    batch = plan.batches[plan.batch_of[canonical]]
    scope = await plan.read_batch(batch)
    cited = [fact for fact in scope.facts.values() if fact["source"] == canonical]
    assert len(cited) == 2 and all(fact["sources"] for fact in cited)
    comparisons = review_entities.find_fact_comparisons(scope.facts, scope.nodes, None)
    assert canonical in review_entities.select_subject_ids(scope, comparisons)


@pytest.mark.asyncio
async def test_value_waits_for_conflict_repair_after_its_link_was_removed(monkeypatch):
    graph, ctx = build_run(monkeypatch, delay_seed=0)
    owner, value = sorted(
        key for key, node in graph.nodes.items() if node["name"] in ("Company 17", "Company 18")
    )
    # The old link and its citing chunk have gone. These two subjects now have
    # independent claims, but the second subject's header still names the conflict.
    stored = FactConflict(
        dataset_id=str(ctx.dataset.id),
        about_id=owner,
        attribute="has_ceo",
        kind="fixed",
        status="unresolved",
        text="Earlier conflict",
        values=[value],
        sources=[str(uuid4())],
    )
    await graph.add_nodes([stored])
    plan = await plan_review.plan_review(
        None, entity_ids=[owner, value], evidence_rows_per_batch=2, ctx=ctx
    )
    assert len(plan.batches) == 2
    assert str(stored.id) in plan.stored_conflicts.ids_to_review
    prompts = {}
    ask = review_entities._ask_llm

    async def record(prompt, system):
        prompts[prompt.subject_ids[0]] = prompt.text
        return await ask(prompt, system)

    monkeypatch.setattr(review_entities, "_ask_llm", record)
    failed, skipped = [], []
    async for item in review_batches.review_batches(plan, failed, skipped, 2):
        await write_conflicts.write_conflicts([item], ctx)

    assert not failed and not skipped
    assert value not in graph.nodes[str(stored.id)]["values"]
    assert "Existing has_ceo (value)" not in prompts[value]
    assert len([n for n in graph.nodes.values() if n["type"] == "FactConflict"]) == 2


async def run_review(ctx, rows, concurrent_batches, entity_ids=None):
    plan = await plan_review.plan_review(
        [{}], evidence_rows_per_batch=rows, entity_ids=entity_ids, ctx=ctx
    )
    failed, skipped, in_flight = [], [], []
    original_read = plan.read_batch

    async def read_batch(batch):
        scope = await original_read(batch)
        in_flight.append(batch.index)
        return scope

    plan.read_batch = read_batch
    async for item in review_batches.review_batches(plan, failed, skipped, concurrent_batches):
        await write_conflicts.write_conflicts([item], ctx)
    assert (failed, skipped) == ([], [])
    return plan, in_flight


async def review_whole_graph(monkeypatch, concurrent_batches, delay_seed=0):
    graph, ctx = build_run(monkeypatch, delay_seed)
    plan, in_flight = await run_review(ctx, 6, concurrent_batches)
    return graph, plan, in_flight


@pytest.mark.asyncio
async def test_oversized_subject_keeps_both_claims_and_every_citation(monkeypatch):
    async def review(rows):
        graph, ctx = build_run(monkeypatch, delay_seed=0, extra_citations=999)
        plan, _ = await run_review(ctx, rows, 8)
        company = next(k for k, node in graph.nodes.items() if node["name"] == "Company 0")
        if rows == 1_000:
            assert plan.batches[plan.batch_of[company]].entity_ids == [company]
        else:
            assert len(plan.batches) == 1
        conflicts = {
            key: (node["status"], node["values"], node["sources"])
            for key, node in graph.nodes.items()
            if node["type"] == "FactConflict"
        }
        (conflict_id,) = (k for k, node in graph.nodes.items() if node.get("about_id") == company)
        assert len(conflicts[conflict_id][1]) == 2
        assert len(conflicts[conflict_id][2]) == 1_001
        marks = {
            key: sorted((mark["conflict_id"], mark["status"]) for mark in props["conflict_marks"])
            for key, props in graph.edges.items()
            if key[2] == "has_ceo"
        }
        return conflicts, marks

    assert await review(1_000) == await review(5_000)


async def merge_reviewed_company(monkeypatch):
    graph, ctx = build_run(monkeypatch, delay_seed=0)
    await run_review(ctx, 1_000, 1)
    duplicate = next(k for k, node in graph.nodes.items() if node["name"] == "Company 17")
    canonical = graph.node("Company-17")
    (conflict_id,) = (k for k, node in graph.nodes.items() if node.get("about_id") == duplicate)
    edges = [(*key, props) for key, props in graph.edges.items()]
    await graph.add_edges(plan_edge_repointing(edges, {duplicate: canonical}))
    await graph.delete_nodes([duplicate])
    # The scripted reviewer knows only the original company. It won't create a
    # replacement conflict on the canonical, so the old marks must disappear.
    return graph, ctx, canonical, conflict_id


@pytest.mark.asyncio
@pytest.mark.parametrize("rows", [2, 6, 1_000])
@pytest.mark.parametrize("concurrent_batches", [1, 8])
async def test_merged_subjects_marks_are_removed_in_any_batch(
    monkeypatch, rows, concurrent_batches
):
    graph, ctx, canonical, conflict_id = await merge_reviewed_company(monkeypatch)

    def statuses():
        return [
            fact_status(props)
            for (source, _, rel), props in graph.edges.items()
            if source == canonical and rel == "has_ceo"
        ]

    assert statuses() == ["conflicting", "conflicting"]
    plan, _ = await run_review(ctx, rows, concurrent_batches)
    if rows < 1_000:
        assert plan.batch_of[canonical] > 0
    assert conflict_id not in graph.nodes
    assert statuses() == [None, None]
    assert not any(node.get("write_pending") for node in graph.nodes.values())
    await run_review(ctx, rows, concurrent_batches)
    assert statuses() == [None, None]


@pytest.mark.asyncio
async def test_scoped_cleanup_survives_an_interrupted_write_and_keeps_other_marks(monkeypatch):
    graph, ctx, canonical, conflict_id = await merge_reviewed_company(monkeypatch)
    shared = next(key for key in graph.edges if key[0] == canonical and key[2] == "has_ceo")
    other = {
        "conflict_id": str(uuid4()),
        "dataset_id": str(uuid4()),
        "status": "current",
        "resolution_source": "user",
    }
    graph.edges[shared]["conflict_marks"].append(other)
    # No requested entities or evidence endpoints. The repointed conflict_about
    # link still identifies the subject whose marks need clearing.
    monkeypatch.setattr(
        plan_review, "get_entity_evidence", AsyncMock(return_value=EntityEvidence({}, {}))
    )
    ask = AsyncMock()
    monkeypatch.setattr(review_entities, "_ask_llm", ask)
    add_edges = graph.add_edges

    async def interrupt(items):
        if any(rel == "has_ceo" for _, _, rel, _ in items):
            await add_edges(items[:1])
            raise RuntimeError("interrupted")
        await add_edges(items)

    with monkeypatch.context() as fail:
        fail.setattr(graph, "add_edges", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            await run_review(ctx, 2, 8, entity_ids=[])
    assert graph.nodes[conflict_id]["write_pending"]

    await run_review(ctx, 2, 8, entity_ids=[])
    ask.assert_not_awaited()
    assert conflict_id not in graph.nodes
    assert graph.edges[shared]["conflict_marks"] == [other]
    assert not any(
        mark["conflict_id"] == conflict_id
        for props in graph.edges.values()
        for mark in props.get("conflict_marks", [])
    )


@pytest.mark.asyncio
async def test_one_batch_at_a_time_reviews_the_whole_graph_and_reads_each_batch_once(monkeypatch):
    graph, plan, reads = await finish(review_whole_graph(monkeypatch, concurrent_batches=1))

    assert len(plan.batches) > 5
    assert reads == [batch.index for batch in plan.batches]
    conflicts = [node for node in graph.nodes.values() if node["type"] == "FactConflict"]
    # Every company names two CEOs, and every shared person is named by several companies.
    assert len(conflicts) == 20 + 7
    assert not any(conflict["write_pending"] for conflict in conflicts)  # every batch finalized
    # A claim between a company and a shared person carries both of their conflicts' marks.
    shared = [
        properties
        for (source, target, relationship), properties in graph.edges.items()
        if relationship == "has_ceo" and graph.nodes[target]["name"].startswith("Person")
    ]
    assert shared and all(len(properties["conflict_marks"]) == 2 for properties in shared)


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_batches", [2, 4, 16])
@pytest.mark.parametrize("delay_seed", [1, 2, 3])
async def test_several_batches_at_once_leave_the_graph_as_one_at_a_time_does(
    monkeypatch, concurrent_batches, delay_seed
):
    with monkeypatch.context() as first:
        sequential, _, _ = await finish(review_whole_graph(first, 1))
    parallel, plan, reads = await finish(
        review_whole_graph(monkeypatch, concurrent_batches, delay_seed)
    )

    # Compared piece by piece: a whole-state diff of a failure takes pytest minutes to draw.
    sequential_nodes, sequential_edges = sequential.state()
    parallel_nodes, parallel_edges = parallel.state()
    assert [node_id for node_id, _ in parallel_nodes] == [
        node_id for node_id, _ in sequential_nodes
    ]
    for (node_id, parallel_node), (_, sequential_node) in zip(parallel_nodes, sequential_nodes):
        assert parallel_node == sequential_node, node_id
    assert [key for key, _ in parallel_edges] == [key for key, _ in sequential_edges]
    for (key, parallel_edge), (_, sequential_edge) in zip(parallel_edges, sequential_edges):
        assert parallel_edge == sequential_edge, key
    # The run did overlap batches, and did make linked ones wait and read again.
    assert reads != sorted(reads) or len(reads) > len(plan.batches)
    assert any(batch.waits_for for batch in plan.batches)
    assert len(set(reads)) == len(plan.batches)
