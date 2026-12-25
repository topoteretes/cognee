"""Incremental update and the graph prompt's date hints (SDK-821).

The hints a chunk is extracted with are a pure function of the document's
chunk texts in order, so an edit upstream of a year-less date ("27 April")
changes what a later, textually untouched chunk means. These tests pin the
two cases the temporal review raised: an earlier year edited must re-date the
later chunk, and an edited later chunk must still see the earlier year.
"""

import hashlib
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cognee.modules.chunking.chunk_policy import ChunkPlan
from cognee.modules.chunking.models import DocumentChunk
from cognee.modules.chunking.TextChunker import TextChunker
from cognee.modules.data.processing.document_types.TextDocument import TextDocument

incremental = importlib.import_module("cognee.api.v1.update.incremental")
temporal_hints = importlib.import_module("cognee.modules.engine.utils.temporal_hints")

VISIT_1947 = "The visit began on 23 March 1947. "
VISIT_1948 = "The visit began on 23 March 1948. "
RETURN = "On 27 April, they returned."
RETURN_EDITED = "On 27 April, they finally returned."
UNDATED = "The museum has three floors. "
# Over 150 characters with no year: the snippet around a year never reaches past it,
# so an edit beyond it leaves the year context of later chunks unchanged.
FILLER = (
    "The guide showed them the halls one by one, the old maps and the long gallery of "
    "portraits, and then the garden behind the house where the gardeners kept their tools. "
)


def _document():
    return TextDocument(
        id=uuid4(),
        title="visit.md",
        name="visit",
        raw_data_location="/tmp/visit.md",
        mime_type="text/markdown",
        external_metadata="{}",
    )


def _stored(text: str, index: int) -> dict:
    """A stored chunk node, as _get_stored_chunks hands it to the writer."""
    return {
        "id": str(uuid4()),
        "text": text,
        "chunk_index": index,
        "chunk_size": len(text.split()),
        "content_hash": hashlib.sha256(text.encode()).hexdigest(),
        "cut_type": "paragraph_end",
    }


def _fresh(document, text: str, index: int) -> DocumentChunk:
    return DocumentChunk(
        id=uuid4(),
        text=text,
        chunk_size=len(text.split()),
        chunk_index=index,
        cut_type="paragraph_end",
        is_part_of=document,
    )


async def _redate(plan: ChunkPlan, stored: list[dict], timestamps: dict | None = None):
    """``_plan_redating`` with each chunk's stored Timestamps given, not read from a graph."""
    timestamps = timestamps or {}

    async def stored_timestamp_years(chunk_ids):
        return {i: temporal_hints.timestamp_years(timestamps.get(i, [])) for i in chunk_ids}

    with patch.object(incremental, "_stored_timestamp_years", stored_timestamp_years):
        return await incremental._plan_redating(plan, stored)


# --- the replan -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_editing_an_earlier_year_redates_the_later_chunk_that_inferred_from_it():
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    plan = ChunkPlan(fresh=[_fresh(_document(), VISIT_1948, 0)], deleted_ids=[first["id"]])

    new_hints, redated = await _redate(plan, [first, second], {second["id"]: ["1947-04-27"]})

    assert redated == [second["id"]]  # unchanged text, changed meaning
    assert new_hints[0].year_context == ()
    assert new_hints[1].year_context[0].startswith("- 1948:")


@pytest.mark.asyncio
async def test_editing_the_later_chunk_keeps_the_earlier_year_in_its_hints():
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    plan = ChunkPlan(fresh=[_fresh(_document(), RETURN_EDITED, 1)], deleted_ids=[second["id"]])

    new_hints, redated = await _redate(plan, [first, second])

    assert redated == []  # the kept chunk's hints did not change
    # the fresh chunk sees the whole document
    assert new_hints[1].year_context[0].startswith("- 1947:")


@pytest.mark.asyncio
async def test_edits_that_do_not_touch_date_context_redate_nothing():
    first = _stored(VISIT_1947 + FILLER, 0)
    second, third = _stored(UNDATED, 1), _stored(RETURN, 2)
    # The undated middle chunk is rewritten; the year upstream of "27 April" is intact,
    # and the edit is beyond the text its snippet carries (an edit inside it would
    # change the year context, and re-date the chunks that see it).
    plan = ChunkPlan(
        fresh=[_fresh(_document(), "The museum has four floors. ", 1)], deleted_ids=[second["id"]]
    )

    _new_hints, redated = await _redate(plan, [first, second, third])

    assert redated == []


@pytest.mark.asyncio
async def test_replan_follows_moved_and_reused_positions():
    """A chunk that shifts position is compared at its FINAL position in the new text."""
    # The filler keeps the inserted paragraph outside the text around the year.
    first, second = _stored(FILLER + VISIT_1947, 0), _stored(RETURN, 1)
    # An undated paragraph is inserted at the front: both stored chunks move down one.
    plan = ChunkPlan(
        fresh=[_fresh(_document(), UNDATED, 0)],
        kept_moves={first["id"]: 1},
        reused={second["id"]: 2},
    )

    new_hints, redated = await _redate(plan, [first, second])

    assert redated == []
    assert new_hints[0].year_context == () and new_hints[1].year_context == ()
    assert new_hints[2].year_context[0].startswith("- 1947:")


@pytest.mark.asyncio
async def test_editing_text_around_a_year_redates_nothing():
    """The snippet around 1947 changes, the year does not: "27 April" keeps its date."""
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    edited = "The visit began on 23 March 1947, in the rain. "
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[first["id"]])

    new_hints, redated = await _redate(plan, [first, second], {second["id"]: ["1947-04-27"]})

    assert "in the rain" in new_hints[1].year_context[0]  # the edit is inside the snippet
    assert redated == []


@pytest.mark.asyncio
async def test_a_chunk_that_states_the_lost_year_is_not_redated():
    """1947 leaves the later chunk's context, but its 1947 Timestamp came from its own text."""
    first, second = _stored(VISIT_1947, 0), _stored("They returned on 27 April 1947.", 1)
    plan = ChunkPlan(fresh=[_fresh(_document(), VISIT_1948, 0)], deleted_ids=[first["id"]])

    new_hints, redated = await _redate(plan, [first, second], {second["id"]: ["1947-04-27"]})

    assert new_hints[1].year_context[0].startswith("- 1948:")  # the context years changed
    assert redated == []


@pytest.mark.asyncio
async def test_a_chunk_whose_own_hints_change_is_redated(monkeypatch):
    """The edit changes the document's language: the chunk's own hints differ."""
    languages = iter(["en", None])  # the old text, then the new one
    monkeypatch.setattr(temporal_hints, "document_language", lambda text: next(languages))
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    edited = "The visit began on 23 March 1947, in the rain. "
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[first["id"]])

    new_hints, redated = await _redate(plan, [first, second])

    assert new_hints[1].date_hints == ()  # no usable language, no date hints
    assert redated == [second["id"]]


@pytest.mark.asyncio
async def test_an_edit_that_keeps_every_year_redates_no_unchanged_chunk():
    """The reviewer's case on PR #7088: 200 sections, the only year in the first one.

    A word added next to 2021 changes the text of every later chunk's year context,
    not its years; comparing whole hints re-dated all 199.
    """
    stored = _committee_sections()
    edited = stored[0]["text"].replace("in 2021", "in 2021 officially")
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[stored[0]["id"]])

    _new_hints, redated = await _redate(plan, stored)

    assert redated == []


@pytest.mark.asyncio
async def test_an_added_year_redates_a_chunk_naming_a_month():
    """2021 becomes 2022 in the reviewer's 200 sections, none dated yet: only those naming a month."""
    stored = _committee_sections()
    edited = stored[0]["text"].replace("2021", "2022")
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[stored[0]["id"]])

    _new_hints, redated = await _redate(plan, stored)

    dated = [chunk["id"] for chunk in stored if "27 April" in chunk["text"]]
    assert len(dated) == 3
    assert sorted(redated) == sorted(dated)


@pytest.mark.asyncio
async def test_a_chunk_without_a_timestamp_in_the_lost_year_is_not_redated():
    """1947 is removed upstream; the later chunk's only Timestamp is in another year."""
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    edited = "The visit began long ago. "
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[first["id"]])

    _new_hints, redated = await _redate(plan, [first, second], {second["id"]: ["1950-04-27"]})

    assert redated == []


@pytest.mark.asyncio
async def test_a_relative_date_after_a_redated_month_is_redated():
    """1948 reaches "27 April" and the relative date that counts from it."""
    stored = [_stored(VISIT_1947, 0), _stored(RETURN, 1), _stored("Two days later they left.", 2)]
    plan = ChunkPlan(fresh=[_fresh(_document(), VISIT_1948, 0)], deleted_ids=[stored[0]["id"]])

    _new_hints, redated = await _redate(plan, stored)

    assert redated == [stored[1]["id"], stored[2]["id"]]


@pytest.mark.asyncio
async def test_an_added_year_redates_nothing_in_undated_text():
    """A year added to undated text: no month for it to date, so a relative phrase cannot use it."""
    texts = ["The house was quiet. ", "We sat by the river. ", "Two days later they left."]
    stored = [_stored(text, i) for i, text in enumerate(texts)]
    edited = "The house was quiet in 1890. "
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[stored[0]["id"]])

    _new_hints, redated = await _redate(plan, stored)

    assert redated == []


@pytest.mark.asyncio
async def test_the_walk_stops_at_the_first_dated_chunk():
    """The chunk after a dated one takes its year from there, not from the edited 1948."""
    stored = [_stored(VISIT_1947, 0), _stored(RETURN, 1), _stored("On 3 May they left.", 2)]
    plan = ChunkPlan(fresh=[_fresh(_document(), VISIT_1948, 0)], deleted_ids=[stored[0]["id"]])

    _new_hints, redated = await _redate(plan, stored, {stored[1]["id"]: ["1947-04-27"]})

    assert redated == [stored[1]["id"]]


@pytest.mark.asyncio
async def test_a_number_outside_the_year_range_redates_nothing():
    first, second = _stored("The server listens on port 8080. ", 0), _stored(RETURN, 1)
    edited = "The server listens on port 8081. "
    plan = ChunkPlan(fresh=[_fresh(_document(), edited, 0)], deleted_ids=[first["id"]])

    _new_hints, redated = await _redate(plan, [first, second])

    assert redated == []


def _committee_sections() -> list[dict]:
    """200 stored sections: the first states the only year, sections 50, 100, 150 a year-less date."""
    texts = [
        f"Section {k}. The committee met and discussed item {k} at length. " for k in range(200)
    ]
    texts[0] = "The committee was founded in 2021 by three members. " + texts[0]
    for k in (50, 100, 150):
        texts[k] += "On 27 April the committee met again. "
    return [_stored(text, k) for k, text in enumerate(texts)]


# --- the writer -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_writer_retires_a_redated_chunk_before_re_extracting_it(monkeypatch):
    document = _document()
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    fresh = _fresh(document, VISIT_1948, 0)
    plan = ChunkPlan(fresh=[fresh], deleted_ids=[first["id"]], regions=1)

    events = []

    async def extract(batch, **kwargs):
        events.append(("extract", [(c.text, c.chunk_index, c._temporal_hints) for c in batch]))
        return []

    async def delete(chunk_ids, dataset_id, data_id):
        events.append(("delete", list(chunk_ids)))

    config = SimpleNamespace(
        chunks_per_batch=10,
        triplet_embedding=False,
        summary_method="llm",
    )
    publish = AsyncMock()
    monkeypatch.setattr(incremental, "get_cognify_config", lambda: config)
    monkeypatch.setattr(incremental, "_resolve_extraction_config", lambda: None)
    monkeypatch.setattr(incremental, "extract_graph_and_summarize", extract)
    monkeypatch.setattr(incremental, "add_data_points", AsyncMock())
    monkeypatch.setattr(incremental, "delete_chunks_incremental", delete)
    monkeypatch.setattr(incremental, "publish_updated_data", publish)
    # "27 April" was dated 1947 from the first chunk; no graph is read.
    years = {second["id"]: temporal_hints.timestamp_years(["1947-04-27"])}
    monkeypatch.setattr(incremental, "_stored_timestamp_years", AsyncMock(return_value=years))

    result = await incremental._write_and_publish(
        {
            "staged": SimpleNamespace(content_hash="staged-hash"),
            "document": document,
            "stored_chunks": [first, second],
            "plan": plan,
        },
        document.id,
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
        None,
        object,
        None,
        uuid4(),
        TextChunker,
    )

    # The re-dated chunk's old subgraph goes first, then one extraction writes
    # the fresh chunk and the re-dated one — same id, final position, new hints.
    assert [kind for kind, _ in events] == ["delete", "extract", "delete"]
    assert events[0][1] == [second["id"]]
    extracted = events[1][1]
    assert [(text, index) for text, index, _ in extracted] == [(VISIT_1948, 0), (RETURN, 1)]
    assert extracted[0][2].year_context == ()
    assert extracted[1][2].year_context[0].startswith("- 1948:")
    assert events[2][1] == [first["id"]]  # the plan's own deletions still run after the write
    assert result["redated_chunks"] == 1
    assert result["added_chunks"] == 2 and result["kept_chunks"] == 0
    # Token count: both chunks of the new document, nothing counted twice.
    assert publish.await_args.args[3] == fresh.chunk_size + second["chunk_size"]


@pytest.mark.asyncio
async def test_writer_leaves_untouched_dates_alone(monkeypatch):
    document = _document()
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    fresh = _fresh(document, RETURN_EDITED, 1)
    plan = ChunkPlan(fresh=[fresh], deleted_ids=[second["id"]], regions=1)

    deletes = []

    async def extract(batch, **kwargs):
        assert [c.text for c in batch] == [RETURN_EDITED]
        # year context from the kept first chunk
        assert batch[0]._temporal_hints.year_context[0].startswith("- 1947:")
        return []

    async def delete(chunk_ids, dataset_id, data_id):
        deletes.append(list(chunk_ids))

    config = SimpleNamespace(
        chunks_per_batch=10,
        triplet_embedding=False,
        summary_method="llm",
    )
    monkeypatch.setattr(incremental, "get_cognify_config", lambda: config)
    monkeypatch.setattr(incremental, "_resolve_extraction_config", lambda: None)
    monkeypatch.setattr(incremental, "extract_graph_and_summarize", extract)
    monkeypatch.setattr(incremental, "add_data_points", AsyncMock())
    monkeypatch.setattr(incremental, "delete_chunks_incremental", delete)
    monkeypatch.setattr(incremental, "publish_updated_data", AsyncMock())

    result = await incremental._write_and_publish(
        {
            "staged": SimpleNamespace(content_hash="staged-hash"),
            "document": document,
            "stored_chunks": [first, second],
            "plan": plan,
        },
        document.id,
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
        None,
        object,
        None,
        uuid4(),
        TextChunker,
    )

    assert deletes == [[second["id"]]]  # only the plan's replacement; nothing re-dated
    assert result["redated_chunks"] == 0 and result["kept_chunks"] == 1


# --- the writer under the GLiNER extractor -------------------------------------------


def _writer_stubs(monkeypatch, events):
    """The writer's storage collaborators, recording deletes; the LLM step forbidden."""

    async def delete(chunk_ids, dataset_id, data_id):
        events.append(("delete", list(chunk_ids)))

    config = SimpleNamespace(
        chunks_per_batch=10,
        triplet_embedding=False,
        summary_method="llm",
    )
    monkeypatch.setattr(incremental, "get_cognify_config", lambda: config)
    monkeypatch.setattr(
        incremental,
        "extract_graph_and_summarize",
        AsyncMock(side_effect=AssertionError("the LLM step must not run under GLiNER")),
    )
    monkeypatch.setattr(incremental, "add_data_points", AsyncMock())
    monkeypatch.setattr(incremental, "delete_chunks_incremental", delete)
    monkeypatch.setattr(incremental, "publish_updated_data", AsyncMock())
    monkeypatch.setattr(incremental, "get_max_chunk_tokens", AsyncMock(return_value=512))


@pytest.mark.asyncio
async def test_gliner_extracts_fresh_chunks_without_the_llm_and_redates_nothing(monkeypatch):
    """The same edit as above, extracted by GLiNER: no LLM call, and no re-dating.

    GLiNER never reads the date hints — only the LLM prompt does — so the
    later chunk whose hints the year edit changed is extracted identically
    either way, and retiring it would be a pointless delete and re-extract.
    """
    document = _document()
    first, second = _stored(VISIT_1947, 0), _stored(RETURN, 1)
    fresh = _fresh(document, VISIT_1948, 0)
    plan = ChunkPlan(fresh=[fresh], deleted_ids=[first["id"]], regions=1)

    events = []
    resolver = object()
    schema = object()
    gliner_schema = importlib.import_module("cognee.tasks.graph.gliner_demo.schema")
    gliner_tasks = importlib.import_module("cognee.tasks.graph.gliner_demo.tasks")

    async def prepare(documents, prepared_schema, max_chunk_size, chunker=None, **_):
        events.append(("schema", [doc.id for doc in documents], prepared_schema, chunker))
        return documents

    async def extract(batch, **kwargs):
        events.append(("gliner", [(chunk.text, chunk.chunk_index) for chunk in batch]))
        return []

    _writer_stubs(monkeypatch, events)
    monkeypatch.setattr(
        incremental,
        "_resolve_extraction_config",
        lambda: {"ontology_config": {"ontology_resolver": resolver}},
    )
    monkeypatch.setattr(
        gliner_schema,
        "resolve_schema",
        lambda **kwargs: schema if kwargs == {"ontology_resolver": resolver} else None,
    )
    monkeypatch.setattr(gliner_tasks, "prepare_gliner_schema", prepare)
    monkeypatch.setattr(gliner_tasks, "extract_graph_and_summarize_with_gliner", extract)

    result = await incremental._write_and_publish(
        {
            "staged": SimpleNamespace(content_hash="staged-hash"),
            "document": document,
            "stored_chunks": [first, second],
            "plan": plan,
        },
        document.id,
        SimpleNamespace(id=uuid4()),
        SimpleNamespace(id=uuid4()),
        None,
        object,
        None,
        uuid4(),
        chunker=TextChunker,
        extractor="gliner_demo",
    )

    # Schema once for the document (from the configured ontology resolver, with
    # the update's chunker), then one GLiNER extraction of the fresh chunk only;
    # the plan's own deletion is the only delete — nothing was re-dated.
    assert [event[0] for event in events] == ["schema", "gliner", "delete"]
    assert events[0][1:] == ([document.id], schema, TextChunker)
    assert events[1][1] == [(VISIT_1948, 0)]
    assert events[2][1] == [first["id"]]
    assert result["redated_chunks"] == 0
    assert result["added_chunks"] == 1 and result["kept_chunks"] == 1


@pytest.mark.asyncio
async def test_an_unknown_extractor_is_refused_before_anything_is_written(monkeypatch):
    document = _document()
    first = _stored(VISIT_1947, 0)
    plan = ChunkPlan(fresh=[_fresh(document, VISIT_1948, 0)], deleted_ids=[first["id"]], regions=1)
    events = []
    _writer_stubs(monkeypatch, events)
    monkeypatch.setattr(incremental, "_resolve_extraction_config", lambda: None)

    with pytest.raises(ValueError, match="Unknown extractor"):
        await incremental._write_and_publish(
            {
                "staged": SimpleNamespace(content_hash="staged-hash"),
                "document": document,
                "stored_chunks": [first],
                "plan": plan,
            },
            document.id,
            SimpleNamespace(id=uuid4()),
            SimpleNamespace(id=uuid4()),
            None,
            object,
            None,
            uuid4(),
            TextChunker,
            extractor="spacy",
        )
    assert events == []
