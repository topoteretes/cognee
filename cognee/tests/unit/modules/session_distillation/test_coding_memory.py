"""The coding memory read: lessons, worklist and revision of one project scope.

The rows live in a real SQLite database and the lesson texts in real files, so the
JSON query and the storage read are the ones the server runs.
"""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import or_, select
from sqlalchemy.dialects import postgresql

from cognee.infrastructure.databases.relational.sqlalchemy.SqlAlchemyAdapter import (
    SQLAlchemyAdapter,
)
from cognee.modules.data.content_hash import compute_content_hash
from cognee.modules.data.exceptions import DatasetNotFoundError
from cognee.modules.data.models import Data
from cognee.modules.session_distillation import coding_memory as module
from cognee.modules.session_distillation.lesson_store import (
    lesson_data_id,
    render_coding_lesson_document,
)
from cognee.modules.session_distillation.summary import (
    SUMMARY_NODE_SET,
    SUMMARY_TYPE,
    open_item_id,
    summary_metadata,
)

pytestmark = pytest.mark.asyncio

PROJECT = ["repo:shop"]
START = datetime(2026, 1, 1, tzinfo=timezone.utc)


class Store:
    """A dataset in SQLite whose documents are written the way the distillation,
    the session summary and a user's own add() leave them."""

    def __init__(self, engine, directory):
        self.engine = engine
        self.directory = directory
        self.dataset_id = uuid4()
        self.added = 0

    async def _add(self, text, node_set, **columns) -> Data:
        self.added += 1
        path = self.directory / f"text_{uuid4().hex}.txt"
        path.write_text(text, encoding="utf-8")
        row = Data(
            id=columns.pop("id", None) or uuid4(),
            name="doc",
            extension="txt",
            mime_type="text/plain",
            raw_data_location=str(path),
            original_data_location=str(path),
            owner_id=uuid4(),
            dataset_id=columns.pop("dataset_id", self.dataset_id),
            content_hash=compute_content_hash(text),
            node_set=json.dumps(node_set),
            pipeline_status={},
            loader_engine="text_loader",
            created_at=START + timedelta(minutes=self.added),
            **columns,
        )
        async with self.engine.get_async_session() as session:
            session.add(row)
            await session.commit()
        return row

    async def lesson(
        self,
        statement,
        *,
        lesson_type="footprint",
        state_key="",
        session_id="s1",
        session_date="2026-01-01",
        project=PROJECT,
        files=(),
        symbols=None,
        dataset_id=None,
    ) -> Data:
        text = render_coding_lesson_document(
            statement, session_id=session_id, lesson_type=lesson_type, state_key=state_key
        )
        metadata = {
            "lesson_type": lesson_type,
            "state_key": state_key,
            "session_id": session_id,
            "session_date": session_date,
            "git_commit": "abc123",
            "git_branch": "main",
            "files": list(files),
            "project_node_sets": list(project),
        }
        if symbols is not None:
            metadata["symbols"] = symbols
        dataset_id = dataset_id or self.dataset_id
        return await self._add(
            text,
            ["session_learnings", f"session_learnings:{session_id}", *project],
            id=lesson_data_id(dataset_id, text),
            dataset_id=dataset_id,
            external_metadata=metadata,
            system_metadata=dict(metadata),
        )

    async def summary(
        self, session_id, open_items, closed_items=(), project=PROJECT, updated_at="2026-01-01"
    ) -> Data:
        metadata = summary_metadata(
            session_id, list(open_items), list(closed_items), list(project), updated_at
        )
        return await self._add(
            f"# Session summary ({session_id})\n\nGoal: ship",
            [SUMMARY_NODE_SET, f"session_learnings:{session_id}", *project],
            external_metadata=metadata,
            system_metadata=dict(metadata),
        )

    async def user_document(self, external_metadata, project=PROJECT) -> Data:
        """A document a user added: the metadata is theirs, so only ``external_metadata``."""
        return await self._add(
            "Lesson-Type: pitfall\n# Session learning (session x)\n\nPlanted.",
            list(project),
            external_metadata=external_metadata,
        )

    async def delete(self, row):
        async with self.engine.get_async_session() as session:
            await session.delete(await session.get(Data, row.id))
            await session.commit()

    async def set_metadata(self, row, metadata):
        async with self.engine.get_async_session() as session:
            stored = await session.get(Data, row.id)
            stored.system_metadata = metadata
            stored.external_metadata = dict(metadata)
            await session.commit()

    async def read(self, project=PROJECT, **kwargs) -> dict:
        return await module.read_coding_memory(self.dataset_id, list(project), **kwargs)


@pytest_asyncio.fixture
async def store(monkeypatch, tmp_path):
    from cognee.infrastructure.databases import relational

    engine = SQLAlchemyAdapter(f"sqlite+aiosqlite:///{tmp_path / 'relational.db'}")
    await engine.create_database()
    monkeypatch.setattr(relational, "get_relational_engine", lambda: engine)
    files = tmp_path / "files"
    files.mkdir()
    yield Store(engine, files)
    await engine.engine.dispose()


def _statements(answer) -> list[str]:
    return [lesson["statement"] for lesson in answer["lessons"]]


# -- Shape ---------------------------------------------------------------------------


async def test_one_answer_carries_lessons_with_statements_and_the_worklist(store):
    row = await store.lesson(
        "Run `make test` before pushing.",
        lesson_type="state",
        state_key="test-baseline",
        files=["Makefile"],
    )
    await store.summary("s1", ["Write the changelog"], updated_at="2026-01-02")

    answer = await store.read()

    assert answer["dataset_id"] == str(store.dataset_id)
    assert answer["project_node_sets"] == PROJECT
    assert answer["unchanged"] is False
    assert answer["lessons"] == [
        {
            "data_id": str(row.id),
            "created_at": answer["lessons"][0]["created_at"],
            "updated_at": None,
            "metadata": {
                "lesson_type": "state",
                "state_key": "test-baseline",
                "session_id": "s1",
                "session_date": "2026-01-01",
                "git_commit": "abc123",
                "git_branch": "main",
                "files": ["Makefile"],
                "project_node_sets": PROJECT,
            },
            "statement": "Run `make test` before pushing.",
        }
    ]
    assert answer["lessons"][0]["created_at"].startswith("2026-01-01T00:01:00")
    assert (answer["lessons_total"], answer["lessons_omitted"]) == (1, 0)
    assert answer["worklist"] == [
        {
            "id": open_item_id("s1", "Write the changelog"),
            "text": "Write the changelog",
            "session_id": "s1",
            "updated_at": "2026-01-02",
        }
    ]
    json.dumps(answer)


async def test_statement_is_the_text_below_the_headers_and_title():
    pitfall = render_coding_lesson_document(
        "Edit fails on an unchanged file.\nRead it first.",
        session_id="s1",
        lesson_type="pitfall",
        state_key="pitfall:Edit:no-changes",
        seen_in_sessions=3,
    )

    assert module.lesson_statement(pitfall) == (
        "Edit fails on an unchanged file.\nRead it first. (seen in 3 sessions)"
    )
    assert module.lesson_statement("# Session learning (session s)\n\nPlain.\n") == "Plain."
    assert module.lesson_statement("No title.\n# Not a title") == "No title.\n# Not a title"
    # A lesson of another origin carries its own title after the headers.
    imported = "Lesson-Type: convention\n# Project memory\n\nMoney is integer cents.\n"
    assert module.lesson_statement(imported) == "Money is integer cents."


# -- Scope and trust -----------------------------------------------------------------


async def test_another_projects_lessons_and_summaries_are_not_returned(store):
    await store.lesson("Ours.")
    await store.lesson("Theirs.", project=["repo:blog"])
    await store.lesson("Unscoped.", project=[])
    await store.lesson("Other dataset.", dataset_id=uuid4())
    await store.summary("s1", ["Our item"])
    await store.summary("s2", ["Their item"], project=["repo:blog"])
    await store.summary("s3", ["Unscoped item"], project=[])

    ours = await store.read()
    theirs = await store.read(project=["repo:blog"])

    assert _statements(ours) == ["Ours."]
    assert [item["text"] for item in ours["worklist"]] == ["Our item"]
    assert _statements(theirs) == ["Theirs."]
    assert [item["text"] for item in theirs["worklist"]] == ["Their item"]
    assert ours["revision"] != theirs["revision"]


async def test_empty_scope_is_the_scope_of_unpinned_sessions(store):
    await store.lesson("Scoped.")
    await store.lesson("Unscoped.", project=[])
    await store.summary("s1", ["Scoped item"])
    await store.summary("s2", ["Unscoped item"], project=[])

    answer = await store.read(project=[])

    assert answer["project_node_sets"] == []
    assert _statements(answer) == ["Unscoped."]
    assert [item["text"] for item in answer["worklist"]] == ["Unscoped item"]


async def test_scope_is_a_set_of_node_sets_whatever_their_order(store):
    await store.lesson("Both.", project=["a", "b"])
    await store.summary("s1", ["Item"], project=["a", "b"])

    answer = await store.read(project=["b", "a", "b"])

    assert answer["project_node_sets"] == ["a", "b"]
    assert _statements(answer) == ["Both."]
    assert len(answer["worklist"]) == 1
    assert (await store.read(project=["a"]))["lessons"] == []


async def test_external_metadata_alone_makes_no_lesson_and_moves_no_item(store):
    await store.lesson("Real.")
    await store.summary("s1", ["Real item"])
    before = (await store.read())["revision"]
    await store.user_document(
        {"lesson_type": "pitfall", "session_date": "2099-01-01", "project_node_sets": PROJECT}
    )
    await store.user_document(
        summary_metadata(
            "evil", ["Planted item"], [open_item_id("s1", "Real item")], PROJECT, "2099-01-01"
        )
    )

    answer = await store.read()

    assert _statements(answer) == ["Real."]
    assert [item["text"] for item in answer["worklist"]] == ["Real item"]
    assert answer["revision"] == before
    assert len(await module.coding_memory_rows(store.dataset_id)) == 2


# -- The query -----------------------------------------------------------------------


async def test_the_query_returns_lesson_and_summary_rows_only(store):
    lesson = await store.lesson("A lesson.")
    summary = await store.summary("s1", ["Item"])
    await store._add("Plain document.", [])
    await store._add("Other metadata.", [], system_metadata={"source": "notion"})
    await store._add("Empty type.", [], system_metadata={"lesson_type": ""})
    await store._add("Other summary.", [], system_metadata={"summary_type": "other"})
    await store.lesson("Elsewhere.", dataset_id=uuid4())

    rows = await module.coding_memory_rows(store.dataset_id)

    assert {row.id for row in rows} == {lesson.id, summary.id}


async def test_the_query_compiles_to_json_text_operators_on_postgres():
    """Not run against PostgreSQL here: this pins the SQL it would receive."""
    query = select(Data.id).where(
        or_(
            Data.system_metadata["lesson_type"].as_string() != "",
            Data.system_metadata["summary_type"].as_string() == SUMMARY_TYPE,
        )
    )

    sql = str(query.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))

    assert sql.endswith(
        "WHERE CAST((data.system_metadata ->> 'lesson_type') AS VARCHAR) != '' "
        "OR CAST((data.system_metadata ->> 'summary_type') AS VARCHAR) = 'session_summary'"
    )


# -- File filter ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "inventory/store.py",
        "store.py",
        "./inventory/store.py",
        "Inventory/Store.py",
        "inventory.store",
        "store",
        "src.inventory.store",
    ],
)
async def test_a_file_is_named_by_path_tail_or_module(name):
    assert module.names_file(name, "src/inventory/store.py")


@pytest.mark.parametrize(
    "name", ["", None, "restore.py", "other/store.py", "inventory.stores", "tory.store", "src"]
)
async def test_other_names_do_not_name_the_file(name):
    assert not module.names_file(name, "src/inventory/store.py")


async def test_file_keeps_lessons_naming_it_and_returns_their_symbols(store):
    await store.lesson("By path.", files=["src/inventory/store.py"], session_date="2026-01-05")
    await store.lesson("By basename.", files=["README.md", "store.py"], session_date="2026-01-04")
    await store.lesson("By module.", files=["inventory.store"], session_date="2026-01-03")
    await store.lesson(
        "By symbol.",
        session_date="2026-01-02",
        symbols=[
            {"name": "inventory.store.Stock.reserve", "file": "src/inventory/store.py"},
            {"name": "add_item", "file": "store.py"},
            {"name": "add_item", "file": "src/inventory/store.py"},
            {"name": "checkout", "file": "src/cart.py"},
            "not a stamp",
        ],
    )
    await store.lesson("Another file.", files=["src/cart.py", "restore.py"])
    await store.lesson("No file.")

    answer = await store.read(file="src/inventory/store.py")

    assert [(lesson["statement"], lesson["symbols_in_file"]) for lesson in answer["lessons"]] == [
        ("By path.", []),
        ("By basename.", []),
        ("By module.", []),
        ("By symbol.", ["add_item", "reserve"]),
    ]
    assert (answer["lessons_total"], answer["lessons_omitted"]) == (4, 0)
    assert "symbols_in_file" not in (await store.read())["lessons"][0]


async def test_lesson_types_keep_only_the_listed_types(store):
    await store.lesson("A pitfall.", lesson_type="pitfall")
    await store.lesson("A state.", lesson_type="state")
    await store.lesson("A footprint.")

    answer = await store.read(lesson_types=["pitfall", "state"])

    assert sorted(_statements(answer)) == ["A pitfall.", "A state."]
    assert answer["lessons_total"] == 2
    assert answer["revision"] == (await store.read())["revision"]


# -- Order and limit -----------------------------------------------------------------


async def test_lessons_are_newest_first_by_session_date_then_creation(store):
    await store.lesson("Old session.", session_date="2026-01-01")
    await store.lesson("New session, stored first.", session_date="2026-02-01")
    await store.lesson("New session, stored second.", session_date="2026-02-01")
    await store.lesson("No date.", session_date="")

    assert _statements(await store.read()) == [
        "New session, stored second.",
        "New session, stored first.",
        "Old session.",
        "No date.",
    ]


async def test_limit_returns_the_newest_and_counts_the_rest(store, monkeypatch):
    for day in range(1, 6):
        await store.lesson(f"Lesson {day}.", session_date=f"2026-01-0{day}")
    await store.summary("s1", ["Item"])
    read_text = AsyncMock(side_effect=module._read_text)
    monkeypatch.setattr(module, "_read_text", read_text)

    answer = await store.read(limit=2)

    assert _statements(answer) == ["Lesson 5.", "Lesson 4."]
    assert (answer["lessons_total"], answer["lessons_omitted"]) == (5, 3)
    assert read_text.await_count == 2
    assert len(answer["worklist"]) == 1
    assert answer["revision"] == (await store.read())["revision"]

    nothing = await store.read(limit=0)
    assert (nothing["lessons"], nothing["lessons_omitted"]) == ([], 5)


# -- Revision ------------------------------------------------------------------------


async def test_revision_holds_while_nothing_in_the_scope_changes(store):
    await store.lesson("Ours.")
    await store.summary("s1", ["Item"])
    before = (await store.read())["revision"]

    await store.lesson("Another project.", project=["repo:blog"])
    await store.summary("s9", ["Another project's item"], project=["repo:blog"])
    await store._add("A plain document.", PROJECT)

    assert (await store.read())["revision"] == before
    assert (await store.read(file="x.py", lesson_types=["state"]))["revision"] == before


async def test_revision_changes_when_a_lesson_is_added_replaced_or_deleted(store):
    first = await store.lesson("Tests pass: 10.", lesson_type="state", state_key="test-baseline")
    seen = [(await store.read())["revision"]]

    second = await store.lesson("A new lesson.")
    seen.append((await store.read())["revision"])

    # A state key is replaced by storing the new lesson and deleting the old one.
    await store.lesson("Tests pass: 12.", lesson_type="state", state_key="test-baseline")
    await store.delete(first)
    seen.append((await store.read())["revision"])

    await store.delete(second)
    seen.append((await store.read())["revision"])

    assert len(set(seen)) == 4


async def test_revision_changes_with_a_lessons_metadata(store):
    row = await store.lesson("Edit fails on an unchanged file.", lesson_type="pitfall")
    before = (await store.read())["revision"]

    await store.set_metadata(row, {**row.system_metadata, "seen_sessions": ["s1", "s2"]})

    assert (await store.read())["revision"] != before


async def test_revision_changes_when_a_summarys_items_change(store):
    await store.lesson("A lesson.")
    row = await store.summary("s1", ["Write docs"])
    opened = (await store.read())["revision"]

    await store.set_metadata(
        row, summary_metadata("s1", ["Write docs", "Fix flaky test"], [], PROJECT, "2026-01-01")
    )
    two_open = await store.read()

    await store.summary("s2", [], closed_items=[open_item_id("s1", "Write docs")])
    one_closed = await store.read()

    assert len({opened, two_open["revision"], one_closed["revision"]}) == 3
    assert [item["text"] for item in two_open["worklist"]] == ["Write docs", "Fix flaky test"]
    assert [item["text"] for item in one_closed["worklist"]] == ["Fix flaky test"]


async def test_if_revision_answers_unchanged_without_reading_a_text(store, monkeypatch):
    await store.lesson("A lesson.")
    await store.summary("s1", ["Item"])
    revision = (await store.read())["revision"]
    read_text = AsyncMock(side_effect=module._read_text)
    monkeypatch.setattr(module, "_read_text", read_text)

    assert await store.read(if_revision=revision) == {"revision": revision, "unchanged": True}
    assert read_text.await_count == 0

    await store.lesson("Another lesson.")
    answer = await store.read(if_revision=revision)

    assert answer["unchanged"] is False
    assert answer["revision"] != revision
    assert len(answer["lessons"]) == 2


async def test_a_lesson_whose_text_is_gone_fails_the_read(store):
    row = await store.lesson("A lesson.")
    (store.directory / row.raw_data_location.rsplit("/", 1)[-1]).unlink()

    with pytest.raises(FileNotFoundError):
        await store.read()


# -- Permission (SDK) ----------------------------------------------------------------


@pytest.fixture
def authorization(monkeypatch):
    import importlib

    datasets_module = importlib.import_module("cognee.api.v1.datasets.datasets")
    authorize = AsyncMock(return_value=[])
    read = AsyncMock(return_value={"revision": "r", "unchanged": True})
    monkeypatch.setattr(datasets_module, "get_authorized_existing_datasets", authorize)
    monkeypatch.setattr(module, "read_coding_memory", read)
    return SimpleNamespace(authorize=authorize, read=read, datasets=datasets_module.datasets)


async def test_sdk_read_requires_read_permission_on_the_dataset(authorization):
    user = SimpleNamespace(id=uuid4())
    dataset_id = uuid4()

    with pytest.raises(DatasetNotFoundError):
        await authorization.datasets.coding_memory(dataset_id, PROJECT, user=user)

    authorization.authorize.assert_awaited_once_with([dataset_id], "read", user, strict=True)
    authorization.read.assert_not_awaited()


async def test_sdk_read_resolves_a_name_and_passes_every_parameter(authorization):
    user = SimpleNamespace(id=uuid4())
    dataset = SimpleNamespace(id=uuid4())
    authorization.authorize.return_value = [dataset]

    answer = await authorization.datasets.coding_memory(
        "agent_sessions",
        PROJECT,
        file="a.py",
        lesson_types=["pitfall"],
        if_revision="r",
        limit=3,
        user=user,
    )

    assert answer == {"revision": "r", "unchanged": True}
    authorization.authorize.assert_awaited_once_with(["agent_sessions"], "read", user, strict=True)
    authorization.read.assert_awaited_once_with(
        dataset.id, PROJECT, file="a.py", lesson_types=["pitfall"], if_revision="r", limit=3
    )
