"""Unit tests for the lessons request and the use count (SDK-2023). Rows, the
vector store and enola are faked. Judging stored lessons is in ``test_stored_lessons``
and first lessons are in ``test_first_lessons``."""

import asyncio
import importlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cognee.infrastructure.files.utils.local_path_safety import ALLOWED_LOCAL_FILE_ROOTS_ENV
from cognee.modules.improve.constants import SESSION_LEARNINGS_NODE_SET
from cognee.modules.session_distillation import lessons
from cognee.modules.session_distillation.lesson_gate import (
    GATE_FAILED,
    GATE_PASSED,
    GATE_UNJUDGED,
    REASON_STARTS_WITH_LABEL,
)
from cognee.modules.session_distillation.lesson_store import MARKDOWN_SOURCE
from cognee.modules.session_distillation.lessons import (
    LESSON_READ_CONCURRENCY,
    increase_use_counts,
    lesson_statement,
    read_lessons,
)

storage_module = importlib.import_module("cognee.tasks.ingestion.save_data_item_to_storage")

DATASET = SimpleNamespace(id=uuid4(), name="agent_sessions", owner_id=uuid4())
PROJECT = ["repo:shop"]
OTHER_PROJECT = ["repo:docs"]


def _lesson(statement, project=PROJECT, **metadata):
    return SimpleNamespace(
        id=uuid4(),
        statement=statement,
        node_set=[SESSION_LEARNINGS_NODE_SET, *project],
        system_metadata={"lesson_type": "convention", "session_id": "s-1", **metadata},
        external_metadata={},
        raw_data_location="",
    )


def _patch_rows(monkeypatch, rows, summaries=()):
    """Fake the row reads. Returns the reads made: ``"lessons"`` or ``"summaries"``
    with what was asked for."""
    reads = []

    async def fake_rows(dataset_id, file=None):
        reads.append(("lessons", file))
        # The database selects the lessons of one file (``test_lesson_rows``).
        return [
            row
            for row in rows
            if file is None
            or any(stamp.get("file") == file for stamp in row.system_metadata.get("stamps") or [])
        ]

    async def fake_statement(row):
        return row.statement

    async def fake_summaries(dataset_id):
        reads.append(("summaries", None))
        return [SimpleNamespace(system_metadata=summary) for summary in summaries]

    monkeypatch.setattr(lessons, "lesson_rows", fake_rows)
    monkeypatch.setattr(lessons, "read_statement", fake_statement)
    monkeypatch.setattr(lessons, "summary_rows", fake_summaries)
    return reads


def _patch_updates(monkeypatch, rows):
    """Apply metadata changes to the fake rows, as the row-locked write does."""

    async def fake_update(dataset_id, changes):
        updated = []
        for row in rows:
            if row.id in changes and row.system_metadata.get("lesson_type"):
                for key, value in changes[row.id].items():
                    stored = row.system_metadata.get(key)
                    row.system_metadata[key] = value(stored) if callable(value) else value
                updated.append(row.id)
        return updated

    monkeypatch.setattr(lessons, "update_lesson_metadata", fake_update)


# -- The lessons request ----------------------------------------------------------


def test_the_statement_is_the_text_below_the_headers_and_the_title():
    text = "Lesson-Type: pitfall\nState-Key: pitfall:x\n# Session learning (session s)\n\nDo X.\n"
    assert lesson_statement(text) == "Do X."
    assert lesson_statement("Lesson-Type: convention\n# Project lesson (CLAUDE.md)\n\nDo Y.\n") == (
        "Do Y."
    )


@pytest.mark.asyncio
async def test_a_projects_lessons_come_back_most_used_first_without_the_failed_ones(monkeypatch):
    """SDK-2023, acceptance criterion 5: a failed lesson is absent from the default list."""
    used = _lesson("Use A.", use_count=3, gate_status=GATE_PASSED)
    newer = _lesson("Use B.", session_date="2026-12-02")
    older = _lesson("Use C.", session_date="2026-12-01")
    failed = _lesson("Solution: D.", gate_status=GATE_FAILED, gate_reason=REASON_STARTS_WITH_LABEL)
    elsewhere = _lesson("Use E.", project=OTHER_PROJECT)
    _patch_rows(monkeypatch, [older, failed, newer, elsewhere, used])

    answer = await read_lessons(DATASET, PROJECT)

    assert [lesson["statement"] for lesson in answer["lessons"]] == ["Use A.", "Use B.", "Use C."]
    assert [lesson["gate_status"] for lesson in answer["lessons"]] == [
        GATE_PASSED,
        GATE_UNJUDGED,
        GATE_UNJUDGED,
    ]
    assert answer["lessons"][0]["use_count"] == 3 and answer["lessons"][1]["use_count"] == 0
    assert answer["stamps_checked"] is False and "stamp_status" not in answer["lessons"][0]
    assert all("distance" not in lesson for lesson in answer["lessons"])

    with_failed = await read_lessons(DATASET, PROJECT, include_failed=True)
    failed_lesson = next(
        lesson for lesson in with_failed["lessons"] if lesson["gate_status"] == GATE_FAILED
    )
    assert failed_lesson["gate_reason"] == REASON_STARTS_WITH_LABEL


@pytest.mark.asyncio
async def test_each_lesson_says_whether_it_comes_from_a_session_or_from_markdown(monkeypatch):
    """A first lesson is the repository's own text, so a client can label or filter it."""
    learned = _lesson("Use A.")
    first = _lesson("Use B.", source=MARKDOWN_SOURCE, source_file="CLAUDE.md")
    _patch_rows(monkeypatch, [learned, first])

    answer = await read_lessons(DATASET, PROJECT)

    assert {lesson["statement"]: lesson["origin"] for lesson in answer["lessons"]} == {
        "Use A.": "session",
        "Use B.": "markdown",
    }


@pytest.mark.asyncio
async def test_lesson_files_are_read_a_bounded_number_at_a_time_and_all_of_them(monkeypatch):
    rows = [_lesson(f"Use {number}.") for number in range(LESSON_READ_CONCURRENCY * 3)]
    _patch_rows(monkeypatch, rows)
    reading = most_at_once = 0

    async def slow_statement(row):
        nonlocal reading, most_at_once
        reading += 1
        most_at_once = max(most_at_once, reading)
        await asyncio.sleep(0)
        reading -= 1
        return row.statement

    monkeypatch.setattr(lessons, "read_statement", slow_statement)

    answer = await read_lessons(DATASET, PROJECT)

    assert len(answer["lessons"]) == len(rows)
    assert most_at_once == LESSON_READ_CONCURRENCY


@pytest.mark.asyncio
async def test_a_query_returns_a_distance_for_every_lesson_nearest_first(monkeypatch):
    """SDK-2023, acceptance criterion 6."""
    near = _lesson("Use A.")
    far = _lesson("Use B.")
    stamped_elsewhere = _lesson("Use C.", project=OTHER_PROJECT, stamps=[{"kind": "file"}])
    unstamped_elsewhere = _lesson("Use D.", project=OTHER_PROJECT)
    rows = [far, unstamped_elsewhere, near, stamped_elsewhere]
    _patch_rows(monkeypatch, rows)
    scores = {near.id: 0.1, stamped_elsewhere.id: 0.2, far.id: 0.3, unstamped_elsewhere.id: 0.4}

    async def fake_distances(dataset, query):
        assert query == "how do I send a batch?"
        return {str(row_id): score for row_id, score in scores.items()}

    monkeypatch.setattr(lessons, "lesson_distances", fake_distances)

    answer = await read_lessons(DATASET, PROJECT, query="how do I send a batch?")
    assert [(lesson["statement"], lesson["distance"]) for lesson in answer["lessons"]] == [
        ("Use A.", 0.1),
        ("Use C.", 0.2),
        ("Use B.", 0.3),
        ("Use D.", 0.4),
    ]

    # SDK-2023: the filter for lessons of other projects that have no stamp; a stamped
    # lesson of another project is about code this project does not have.
    filtered = await read_lessons(
        DATASET, PROJECT, query="how do I send a batch?", only_unstamped_from_other_projects=True
    )
    assert [lesson["statement"] for lesson in filtered["lessons"]] == ["Use A.", "Use B.", "Use D."]


@pytest.mark.asyncio
async def test_a_query_can_read_one_side_cut_at_a_distance_and_limited(monkeypatch):
    """SDK-2027: at most 5 lessons of the user's other projects without a stamp and
    within the cutoff, and a query over the project's own lessons only."""
    own_near = _lesson("Use A.")
    own_far = _lesson("Use B.")
    other_near = _lesson("Use C.", project=OTHER_PROJECT)
    other_stamped = _lesson("Use D.", project=OTHER_PROJECT, stamps=[{"kind": "file"}])
    other_mid = _lesson("Use E.", project=OTHER_PROJECT)
    other_far = _lesson("Use F.", project=OTHER_PROJECT)
    no_chunk = _lesson("Use G.", project=OTHER_PROJECT)
    rows = [own_near, own_far, other_near, other_stamped, other_mid, other_far, no_chunk]
    _patch_rows(monkeypatch, rows)
    scores = {
        own_near.id: 0.1,
        other_near.id: 0.2,
        other_stamped.id: 0.3,
        other_mid.id: 0.5,
        own_far.id: 0.6,
        other_far.id: 0.9,
    }

    async def fake_distances(dataset, query):
        return {str(row_id): score for row_id, score in scores.items()}

    monkeypatch.setattr(lessons, "lesson_distances", fake_distances)

    async def statements(**options):
        answer = await read_lessons(DATASET, PROJECT, query="q", **options)
        return [lesson["statement"] for lesson in answer["lessons"]]

    assert await statements(projects="own") == ["Use A.", "Use B."]
    assert await statements(projects="others") == ["Use C.", "Use D.", "Use E.", "Use F.", "Use G."]
    assert await statements(
        projects="others", only_unstamped_from_other_projects=True, max_distance=0.8
    ) == ["Use C.", "Use E."]
    assert await statements(projects="others", limit=2) == ["Use C.", "Use D."]
    # Each lesson says its project, so one of another project can be shown with it, and
    # the answer counts the lessons a limit left out.
    limited = await read_lessons(DATASET, PROJECT, query="q", projects="others", limit=2)
    assert limited["total_lessons"] == 5
    assert [lesson["project_node_sets"] for lesson in limited["lessons"]] == [
        OTHER_PROJECT,
        OTHER_PROJECT,
    ]
    everything = await read_lessons(DATASET, PROJECT, query="q")
    assert everything["total_lessons"] == len(everything["lessons"]) == 7
    assert everything["lessons"][0]["project_node_sets"] == PROJECT
    # The cutoff includes its own distance and leaves out a lesson with no distance.
    assert await statements(max_distance=0.5) == ["Use A.", "Use C.", "Use D.", "Use E."]


@pytest.mark.asyncio
async def test_lessons_can_be_read_for_one_file_and_limited(monkeypatch):
    """SDK-2027: on the first read of a file, the lessons stamped on that file."""
    on_queue = _lesson(
        "Use A.", use_count=2, stamps=[{"kind": "symbol", "name": "send_batch", "file": "queue.py"}]
    )
    also_queue = _lesson("Use B.", use_count=1, stamps=[{"kind": "file", "file": "queue.py"}])
    on_worker = _lesson("Use C.", use_count=5, stamps=[{"kind": "file", "file": "worker.py"}])
    unstamped = _lesson("Use D.", use_count=9)
    _patch_rows(monkeypatch, [on_queue, also_queue, on_worker, unstamped])

    answer = await read_lessons(DATASET, PROJECT, file="queue.py")
    assert [lesson["statement"] for lesson in answer["lessons"]] == ["Use A.", "Use B."]

    answer = await read_lessons(DATASET, PROJECT, limit=2)
    assert [lesson["statement"] for lesson in answer["lessons"]] == ["Use D.", "Use C."]
    # SDK-2027: the start of a session shows the project's count next to the ten lessons.
    assert answer["total_lessons"] == 4


@pytest.mark.asyncio
async def test_the_answer_names_the_files_that_have_a_stamped_lesson(monkeypatch):
    """A client with this list asks for the lessons of no other file."""
    stamps_of_two_files = [
        {"kind": "symbol", "id": "1", "name": "send_batch", "file": "src/queue.py"},
        {"kind": "file", "file": "README.md"},
        # A name enola found several times is stamped without a file.
        {"kind": "symbol", "name": "retry"},
    ]
    rows = [
        _lesson("Use A.", use_count=3, stamps=stamps_of_two_files),
        _lesson("Use B.", stamps=[{"kind": "file", "file": "README.md"}]),
        _lesson("Use C."),
        _lesson("Use D.", gate_status=GATE_FAILED, stamps=[{"kind": "file", "file": "old.py"}]),
        _lesson("Use E.", project=OTHER_PROJECT, stamps=[{"kind": "file", "file": "docs.py"}]),
    ]
    _patch_rows(monkeypatch, rows)

    async def no_distances(dataset, query):
        return {}

    monkeypatch.setattr(lessons, "lesson_distances", no_distances)

    own_files = ["README.md", "src/queue.py"]
    assert (await read_lessons(DATASET, PROJECT))["stamped_files"] == own_files
    # The list is of the whole project: no limit, query or distance narrows it.
    for options in (
        {"limit": 1},
        {"query": "q"},
        {"query": "q", "projects": "others"},
        {"query": "q", "max_distance": 0.1},
    ):
        answer = await read_lessons(DATASET, PROJECT, **options)
        assert answer["stamped_files"] == own_files, options
    with_failed = await read_lessons(DATASET, PROJECT, include_failed=True)
    assert with_failed["stamped_files"] == ["README.md", "old.py", "src/queue.py"]
    assert (await read_lessons(DATASET, OTHER_PROJECT))["stamped_files"] == ["docs.py"]
    assert (await read_lessons(DATASET, []))["stamped_files"] == []

    # Every named file, and no other, returns a lesson when asked for.
    for file in (*own_files, "old.py", "docs.py", "src/worker.py"):
        answer = await read_lessons(DATASET, PROJECT, file=file)
        assert bool(answer["lessons"]) == (file in own_files), file


@pytest.mark.asyncio
async def test_a_file_request_reads_only_the_lessons_of_that_file(monkeypatch):
    """The first read of each file asks, so the request reads no other lesson and no
    to-do summary, and does not name the stamped files."""
    summary = {
        "summary_type": "session_summary",
        "session_id": "s-1",
        "updated_at": "2026-12-01T10:00:00+00:00",
        "project_node_sets": PROJECT,
        "opened_items": [{"id": "a", "text": "Add a retry test", "git_branch": "main"}],
        "closed_items": [],
    }
    rows = [_lesson("Use A.", stamps=[{"kind": "file", "file": "queue.py"}]), _lesson("Use B.")]
    reads = _patch_rows(monkeypatch, rows, summaries=[summary])

    answer = await read_lessons(DATASET, PROJECT, file="queue.py")

    assert reads == [("lessons", "queue.py")]
    assert [lesson["statement"] for lesson in answer["lessons"]] == ["Use A."]
    assert answer["total_lessons"] == 1
    assert "stamped_files" not in answer and answer["todo_items"] == []

    reads.clear()
    answer = await read_lessons(DATASET, PROJECT)
    assert reads == [("lessons", None), ("summaries", None)]
    assert answer["stamped_files"] == ["queue.py"] and len(answer["todo_items"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"projects": "own"},
        {"only_unstamped_from_other_projects": True},
        {"max_distance": 0.8},
        {"projects": "mine", "query": "q"},
        {"limit": 0},
    ],
)
async def test_query_options_without_a_query_or_out_of_range_are_refused(monkeypatch, options):
    _patch_rows(monkeypatch, [_lesson("Use A.")])

    with pytest.raises(ValueError):
        await read_lessons(DATASET, PROJECT, **options)


@pytest.mark.asyncio
async def test_distances_are_read_per_lesson_from_its_nearest_chunk(monkeypatch):
    lesson_id = uuid4()
    results = [
        SimpleNamespace(score=0.4, payload={"document_id": str(lesson_id)}),
        SimpleNamespace(score=0.2, payload={"document_id": str(lesson_id)}),
        SimpleNamespace(score=0.1, payload={}),
    ]
    seen = {}

    class FakeEngine:
        async def search(self, collection, **kwargs):
            seen.update(collection=collection, **kwargs)
            return results

    class FakeContext:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    async def fake_engine():
        return FakeEngine()

    monkeypatch.setattr(lessons, "set_database_global_context_variables", lambda *a: FakeContext())
    monkeypatch.setattr(lessons, "get_vector_engine_async", fake_engine)

    assert await lessons.lesson_distances(DATASET, "q") == {str(lesson_id): 0.2}
    assert seen["collection"] == "DocumentChunk_text"
    assert seen["limit"] is None and seen["node_name"] == [SESSION_LEARNINGS_NODE_SET]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("graph_is_empty", "reason"),
    [
        (True, "holds 1 data item(s) but its knowledge graph is empty; run cognify"),
        (False, "has no document chunks to search"),
    ],
)
async def test_a_query_on_a_dataset_with_no_chunks_says_so_as_a_search_does(
    monkeypatch, graph_is_empty, reason
):
    """No chunk collection: the 404 a search raises, naming the dataset and the fix."""
    from cognee.infrastructure.databases.vector.exceptions import CollectionNotFoundError
    from cognee.modules.search.methods.search import NoSearchableMemoryError

    _patch_rows(monkeypatch, [_lesson("Use A.")])

    class NoCollection:
        async def search(self, collection, **kwargs):
            raise CollectionNotFoundError(f"Collection '{collection}' not found!")

    class FakeContext:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *args):
            return False

    async def fake_engine():
        return NoCollection()

    async def fake_graph():
        return SimpleNamespace(is_empty=lambda: asyncio.sleep(0, graph_is_empty))

    async def one_item(dataset_id):
        return 1

    monkeypatch.setattr(lessons, "set_database_global_context_variables", lambda *a: FakeContext())
    monkeypatch.setattr(lessons, "get_vector_engine_async", fake_engine)
    monkeypatch.setattr(lessons, "get_graph_engine", fake_graph)
    monkeypatch.setattr(lessons, "count_dataset_data", one_item)

    with pytest.raises(NoSearchableMemoryError) as raised:
        await read_lessons(DATASET, PROJECT, query="how do I send a batch?")

    assert raised.value.status_code == 404
    assert raised.value.message.startswith(
        f"No searchable memory in dataset 'agent_sessions' (id: {DATASET.id}): "
    )
    assert reason in raised.value.message
    # Without a query nothing is searched: the dataset's lessons come back.
    assert (await read_lessons(DATASET, PROJECT))["total_lessons"] == 1


@pytest.mark.asyncio
async def test_with_a_checkout_each_lesson_of_the_project_gets_one_stamp_status(monkeypatch):
    symbol = {"kind": "symbol", "id": "1", "name": "queue.send_batch", "body_hash": "h"}
    file = {"kind": "file", "file": "queue.py", "content_hash": "c"}
    stamped = _lesson("Use A.", stamps=[symbol, file])
    bare = _lesson("Use B.")
    elsewhere = _lesson("Use C.", project=OTHER_PROJECT, stamps=[file])
    _patch_rows(monkeypatch, [stamped, bare, elsewhere])

    async def fake_distances(dataset, query):
        return {}

    async def no_changes(root):
        return set()

    async def fake_statuses(root, stamps, changed):
        assert root == Path("/work/shop") and stamps == [symbol, file] and changed == set()
        return [{**symbol, "status": "unchanged"}, {**file, "status": "changed"}]

    def no_refresh(checkout):
        raise AssertionError("no file changed, so no new index is needed")

    monkeypatch.setattr(lessons, "lesson_distances", fake_distances)
    monkeypatch.setattr(lessons, "stamp_statuses", fake_statuses)
    monkeypatch.setattr(lessons.enola_serve, "resolve_checkout_path", Path)
    monkeypatch.setattr(lessons.enola_serve, "files_changed_since_index", no_changes)
    monkeypatch.setattr(lessons.enola_serve, "request_refresh", no_refresh)

    answer = await read_lessons(DATASET, PROJECT, query="q", checkout="/work/shop")
    by_statement = {lesson["statement"]: lesson for lesson in answer["lessons"]}
    assert answer["stamps_checked"] is True
    assert by_statement["Use A."]["stamp_status"] == "changed"
    assert [stamp["status"] for stamp in by_statement["Use A."]["stamps"]] == [
        "unchanged",
        "changed",
    ]
    assert by_statement["Use B."]["stamps"] == [] and "stamp_status" not in by_statement["Use B."]
    # A lesson of another project cannot be checked against this checkout.
    assert "stamps" not in by_statement["Use C."]
    assert by_statement["Use C."]["distance"] is None


@pytest.mark.asyncio
async def test_after_a_change_stamps_are_checked_against_the_old_index_without_waiting(
    monkeypatch,
):
    symbol = {"kind": "symbol", "id": "1", "name": "queue.send_batch", "file": "queue.py"}
    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[symbol])])
    refreshed = []

    async def changed_files(root):
        return {"queue.py"}

    async def fake_statuses(root, stamps, changed):
        # The new index was asked for before the stamps were checked, and not awaited.
        assert refreshed == ["/work/shop"] and changed == {"queue.py"}
        return [{**symbol, "status": "not_checked"}]

    async def never(path):
        raise AssertionError("the lessons request does not wait for a new index")

    monkeypatch.setattr(lessons, "stamp_statuses", fake_statuses)
    monkeypatch.setattr(lessons.enola_serve, "resolve_checkout_path", Path)
    monkeypatch.setattr(lessons.enola_serve, "files_changed_since_index", changed_files)
    monkeypatch.setattr(lessons.enola_serve, "request_refresh", refreshed.append)
    monkeypatch.setattr(lessons.enola_serve, "ensure_index_current", never)

    answer = await read_lessons(DATASET, PROJECT, checkout="/work/shop")
    assert answer["stamps_checked"] is True
    assert answer["lessons"][0]["stamp_status"] == "not_checked"


@pytest.mark.asyncio
async def test_no_stamp_status_when_enola_cannot_read_the_checkout(monkeypatch):
    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[{"kind": "file", "file": "a.py"}])])

    def unavailable(checkout):
        raise lessons.enola_serve.EnolaUnavailableError("no local paths")

    monkeypatch.setattr(lessons.enola_serve, "resolve_checkout_path", unavailable)
    answer = await read_lessons(DATASET, PROJECT, checkout="/work/shop")
    assert answer["stamps_checked"] is False and "stamps" not in answer["lessons"][0]


@pytest.fixture
def no_enola(monkeypatch):
    """The real check of the checkout runs; reaching enola at all fails the test."""

    async def never(*args, **kwargs):
        raise AssertionError("enola must not be asked about a checkout the server refuses")

    monkeypatch.setattr(lessons.enola_serve, "files_changed_since_index", never)
    monkeypatch.setattr(lessons.enola_serve, "call_tool_at", never)


@pytest.mark.asyncio
async def test_a_checkout_is_refused_when_the_server_accepts_no_local_paths(
    monkeypatch, tmp_path, no_enola
):
    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[{"kind": "file", "file": "a.py"}])])
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", False)

    answer = await read_lessons(DATASET, PROJECT, checkout=str(tmp_path))

    assert answer["stamps_checked"] is False and "stamps" not in answer["lessons"][0]


@pytest.mark.asyncio
async def test_a_checkout_outside_the_allowed_roots_is_refused(monkeypatch, tmp_path, no_enola):
    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[{"kind": "file", "file": "a.py"}])])
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", True)
    monkeypatch.setenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, str(allowed))

    answer = await read_lessons(DATASET, PROJECT, checkout=str(outside))

    assert answer["stamps_checked"] is False and "stamps" not in answer["lessons"][0]


@pytest.mark.asyncio
async def test_a_checkout_inside_cognees_own_storage_is_refused(monkeypatch, tmp_path, no_enola):
    """The storage folders hold the data of every user, so no caller may name one."""
    from cognee.base_config import get_base_config

    _patch_rows(monkeypatch, [_lesson("Use A.", stamps=[{"kind": "file", "file": "a.py"}])])
    data_root = tmp_path / "data"
    (data_root / "tenant").mkdir(parents=True)
    monkeypatch.setattr(get_base_config(), "data_root_directory", str(data_root))
    monkeypatch.setattr(storage_module.settings, "accept_local_file_path", True)
    monkeypatch.delenv(ALLOWED_LOCAL_FILE_ROOTS_ENV, raising=False)

    for checkout in (data_root, data_root / "tenant"):
        answer = await read_lessons(DATASET, PROJECT, checkout=str(checkout))
        assert answer["stamps_checked"] is False and "stamps" not in answer["lessons"][0]


@pytest.mark.asyncio
async def test_todo_items_are_the_open_ones_of_the_named_branch(monkeypatch):
    def summary(session_id, updated_at, opened, closed=()):
        return {
            "summary_type": "session_summary",
            "session_id": session_id,
            "updated_at": updated_at,
            "project_node_sets": PROJECT,
            "opened_items": opened,
            "closed_items": list(closed),
        }

    first = summary(
        "s-1",
        "2026-12-01T10:00:00+00:00",
        [
            {"id": "a", "text": "Add a retry test", "git_branch": "feature/queue"},
            {"id": "b", "text": "Update the README", "git_branch": "feature/queue"},
            {"id": "c", "text": "Rename the flag", "git_branch": "main"},
        ],
    )
    second = summary("s-2", "2026-12-02T10:00:00+00:00", [], closed=["a"])
    other = {
        **summary(
            "s-3", "2026-12-03T10:00:00+00:00", [{"id": "d", "text": "x", "git_branch": "main"}]
        ),
        "project_node_sets": OTHER_PROJECT,
    }
    _patch_rows(monkeypatch, [], summaries=[first, second, other])

    on_branch = await read_lessons(DATASET, PROJECT, git_branch="feature/queue")
    assert on_branch["todo_items"] == [
        {
            "id": "b",
            "text": "Update the README",
            "git_branch": "feature/queue",
            "session_id": "s-1",
            "updated_at": "2026-12-01T10:00:00+00:00",
        }
    ]
    every_branch = await read_lessons(DATASET, PROJECT)
    assert [item["id"] for item in every_branch["todo_items"]] == ["b", "c"]


@pytest.mark.asyncio
async def test_the_empty_project_has_no_shared_todo_list(monkeypatch):
    """Sessions with no pinned node set share the empty project, although they can
    belong to unrelated repositories."""
    unpinned = {
        "summary_type": "session_summary",
        "session_id": "s-1",
        "updated_at": "2026-12-01T10:00:00+00:00",
        "project_node_sets": [],
        "opened_items": [{"id": "a", "text": "Add a retry test", "git_branch": "main"}],
        "closed_items": [],
    }
    _patch_rows(monkeypatch, [], summaries=[unpinned])

    assert (await read_lessons(DATASET, []))["todo_items"] == []


# -- Use count --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_each_named_lesson_gets_one_more_use_and_unknown_ids_are_reported(monkeypatch):
    used = _lesson("Use A.", use_count=2)
    fresh = _lesson("Use B.")
    document = SimpleNamespace(id=uuid4(), system_metadata={}, external_metadata={})
    missing = uuid4()
    _patch_updates(monkeypatch, [used, fresh, document])

    answer = await increase_use_counts(
        DATASET.id, [used.id, fresh.id, used.id, document.id, missing]
    )

    assert answer == {
        "increased": [str(used.id), str(fresh.id)],
        "unknown": [str(document.id), str(missing)],
    }
    assert used.system_metadata["use_count"] == 3 and fresh.system_metadata["use_count"] == 1
