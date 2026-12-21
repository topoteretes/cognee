"""Unit tests for the Notion dlt source's tree walk, rendering, and sync logic.

No network: the Notion API is faked with ``httpx.MockTransport``. These tests
exercise ``_iter_rows``/``_resolve_roots``/rendering directly, the same shape
as ``test_google_drive_source.py``.
"""

import json
import sys

import httpx
import pytest
from fake_sleep import patch_sleep

from cognee.tasks.ingestion.connectors import notion as notion_module
from cognee.tasks.ingestion.connectors.notion import (
    NotionAPIError,
    NotionResponseError,
    _is_gone,
    _iter_rows,
    _NotionClient,
    _resolve_workspace_id,
    notion_source,
)
from cognee.tasks.ingestion.dlt_utils import DOCUMENT_SOURCE_ATTR, NODE_SET_COLUMN, STRUCTURE_COLUMN

WORKSPACE_ID = "11111111-1111-1111-1111-111111111111"
ROOT_PAGE_ID = "page-root"
CHILD_PAGE_ID = "page-child"
DB_BLOCK_ID = "db-block"
DATA_SOURCE_ID = "ds-1"
ROW_PAGE_ID = "row-1"
_PAGE_ANCESTOR = {"kind": "page", "id": ROOT_PAGE_ID, "document": True}


def _title_prop(text):
    return {"type": "title", "title": [{"plain_text": text}]}


def _rich_text_block(block_id, block_type, text, *, has_children=False):
    return {
        "id": block_id,
        "type": block_type,
        "has_children": has_children,
        block_type: {"rich_text": [{"plain_text": text}]},
    }


def _page_object(
    page_id, title, *, parent, last_edited="2024-01-01T00:00:00.000Z", properties=None
):
    props = {"Name": _title_prop(title)}
    if properties:
        props.update(properties)
    return {
        "object": "page",
        "id": page_id,
        "url": f"https://notion.so/{page_id}",
        "last_edited_time": last_edited,
        "archived": False,
        "in_trash": False,
        "parent": parent,
        "properties": props,
    }


class FakeNotion:
    """In-memory Notion backend driving an httpx.MockTransport."""

    def __init__(self):
        self.pages: dict[str, dict] = {}
        self.blocks: dict[str, list[dict]] = {}
        self.databases: dict[str, dict] = {}
        self.data_sources: dict[str, dict] = {}
        self.data_source_rows: dict[str, list[str]] = {}
        self.gone: set[str] = set()
        self.fail_next: dict[str, int] = {}
        self.requests: list[tuple[str, str]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/v1/")
        self.requests.append((request.method, path))

        if path == "users/me":
            return httpx.Response(200, json={"bot": {"workspace_id": WORKSPACE_ID}})

        for prefix, store in (
            ("pages/", self.pages),
            ("databases/", self.databases),
            ("data_sources/", self.data_sources),
        ):
            if path.startswith(prefix) and not path.endswith(("/children", "/query")):
                object_id = path[len(prefix) :]
                return self._object_response(object_id, store)

        if path.startswith("blocks/") and path.endswith("/children"):
            block_id = path[len("blocks/") : -len("/children")]
            return self._object_response(block_id, self.blocks, wrap_list=True)

        if path.startswith("data_sources/") and path.endswith("/query"):
            data_source_id = path[len("data_sources/") : -len("/query")]
            if data_source_id in self.gone:
                return httpx.Response(404, json={"message": "not found"})
            ids = self.data_source_rows.get(data_source_id, [])
            return httpx.Response(
                200,
                json={
                    "results": [self.pages[pid] for pid in ids],
                    "has_more": False,
                    "next_cursor": None,
                },
            )

        return httpx.Response(404, json={"message": f"unhandled path {path}"})

    def _object_response(self, object_id, store, *, wrap_list=False):
        if self.fail_next.get(object_id, 0) > 0:
            self.fail_next[object_id] -= 1
            return httpx.Response(
                429, headers={"Retry-After": "0"}, json={"message": "rate limited"}
            )
        if object_id in self.gone:
            return httpx.Response(404, json={"message": "not found"})
        if object_id not in store:
            return httpx.Response(404, json={"message": "not found"})
        if wrap_list:
            return httpx.Response(
                200, json={"results": store[object_id], "has_more": False, "next_cursor": None}
            )
        return httpx.Response(200, json=store[object_id])


def _client(fake: FakeNotion, check_active=None) -> _NotionClient:
    transport = httpx.MockTransport(fake.handler)
    http_client = httpx.Client(transport=transport)
    return _NotionClient(http_client, "secret_token", check_active)


def _basic_tree():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        _rich_text_block("b1", "paragraph", "hello root"),
        {
            "id": CHILD_PAGE_ID,
            "type": "child_page",
            "has_children": False,
            "child_page": {"title": "Child"},
        },
    ]
    fake.pages[CHILD_PAGE_ID] = _page_object(
        CHILD_PAGE_ID, "Child", parent={"type": "page_id", "page_id": ROOT_PAGE_ID}
    )
    fake.blocks[CHILD_PAGE_ID] = [_rich_text_block("b2", "paragraph", "hello child")]
    return fake


def test_walk_tags_every_page_with_its_root_node_set():
    fake = _basic_tree()
    client = _client(fake)
    stats = {}
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, stats))

    by_id = {row["id"]: row for row in rows}
    assert set(by_id) == {ROOT_PAGE_ID, CHILD_PAGE_ID}
    for row in rows:
        assert row[NODE_SET_COLUMN] == [f"notion:{WORKSPACE_ID}:{ROOT_PAGE_ID}"]
    assert "hello root" in by_id[ROOT_PAGE_ID]["content"]
    assert stats["pages_scanned"] == 2
    assert stats["pages_changed"] == 2


def test_database_row_gets_its_properties_rendered():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        {
            "id": DB_BLOCK_ID,
            "type": "child_database",
            "has_children": False,
            "child_database": {"title": "Tasks"},
        }
    ]
    fake.databases[DB_BLOCK_ID] = {"data_sources": [{"id": DATA_SOURCE_ID, "name": "Tasks"}]}
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID]
    fake.pages[ROW_PAGE_ID] = _page_object(
        ROW_PAGE_ID,
        "Row one",
        parent={
            "type": "data_source_id",
            "data_source_id": DATA_SOURCE_ID,
            "database_id": DB_BLOCK_ID,
        },
        properties={
            "Status": {"type": "status", "status": {"name": "Done"}},
            "Tags": {"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]},
            "Done": {"type": "checkbox", "checkbox": True},
        },
    )
    fake.blocks[ROW_PAGE_ID] = [_rich_text_block("b3", "paragraph", "row body")]

    client = _client(fake)
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    row = next(r for r in rows if r["id"] == ROW_PAGE_ID)

    assert "Status: Done" in row["content"]
    assert "Tags: a, b" in row["content"]
    assert "Done: Yes" in row["content"]
    assert "row body" in row["content"]


def test_table_and_toggle_rendering():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    table_id = "table-1"
    toggle_id = "toggle-1"
    fake.blocks[ROOT_PAGE_ID] = [
        {
            "id": table_id,
            "type": "table",
            "has_children": True,
            "table": {"has_column_header": True},
        },
        {
            "id": toggle_id,
            "type": "toggle",
            "has_children": True,
            "toggle": {"rich_text": [{"plain_text": "More"}]},
        },
    ]
    fake.blocks[table_id] = [
        {
            "id": "r1",
            "type": "table_row",
            "has_children": False,
            "table_row": {"cells": [[{"plain_text": "A"}], [{"plain_text": "B"}]]},
        },
        {
            "id": "r2",
            "type": "table_row",
            "has_children": False,
            "table_row": {"cells": [[{"plain_text": "1"}], [{"plain_text": "2"}]]},
        },
    ]
    fake.blocks[toggle_id] = [_rich_text_block("t1", "paragraph", "hidden text")]

    client = _client(fake)
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    content = rows[0]["content"]
    assert "| A | B |" in content
    assert "| --- | --- |" in content
    assert "| 1 | 2 |" in content
    assert "More" in content
    assert "hidden text" in content


def test_container_children_are_listed_once_per_run():
    # Toggle children are listed on every run (sub-pages can hide there) and the
    # renderer reuses that listing, so a changed page does not fetch them twice.
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    toggle_id = "toggle-1"
    fake.blocks[ROOT_PAGE_ID] = [
        {
            "id": toggle_id,
            "type": "toggle",
            "has_children": True,
            "toggle": {"rich_text": [{"plain_text": "More"}]},
        }
    ]
    fake.blocks[toggle_id] = [_rich_text_block("t1", "paragraph", "hidden text")]

    client = _client(fake)
    state: dict = {}
    first = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    assert "hidden text" in first[0]["content"]
    assert fake.requests.count(("GET", f"blocks/{toggle_id}/children")) == 1

    previous_pages = dict(state["pages"])
    fake.requests.clear()
    second = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))
    assert second == []
    assert fake.requests.count(("GET", f"blocks/{toggle_id}/children")) == 1


def test_sub_pages_inside_columns_are_synced_and_kept():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        {"id": "cols", "type": "column_list", "has_children": True, "column_list": {}}
    ]
    fake.blocks["cols"] = [{"id": "col1", "type": "column", "has_children": True, "column": {}}]
    fake.blocks["col1"] = [
        {"id": CHILD_PAGE_ID, "type": "child_page", "has_children": True, "child_page": {}}
    ]
    fake.pages[CHILD_PAGE_ID] = _page_object(
        CHILD_PAGE_ID, "Child", parent={"type": "block_id", "block_id": "col1"}
    )
    fake.blocks[CHILD_PAGE_ID] = [_rich_text_block("b2", "paragraph", "hello child")]

    state: dict = {}
    first = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    assert {row["id"] for row in first} == {ROOT_PAGE_ID, CHILD_PAGE_ID}

    second = list(
        _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, dict(state["pages"]), {}, {})
    )
    assert not any(row.get("_deleted") for row in second)


def test_vanished_page_is_tombstoned():
    fake = _basic_tree()
    client = _client(fake)
    state: dict = {}
    list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    previous_pages = dict(state["pages"])

    # The child page is no longer linked from root's blocks.
    fake.blocks[ROOT_PAGE_ID] = [_rich_text_block("b1", "paragraph", "hello root")]
    del fake.pages[CHILD_PAGE_ID]

    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))
    tombstones = [r for r in rows if r.get("_deleted")]
    assert tombstones == [{"id": CHILD_PAGE_ID, "_deleted": True}]


def test_a_page_reached_from_another_root_is_synced_again_under_it():
    """Narrowing the selection to the child page moves it to its own root.

    Its last_edited_time is unchanged, so only the root stored in state shows
    that the row needs a new cognee_node_set.
    """
    fake = _basic_tree()
    state: dict = {}
    list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))

    rows = list(
        _iter_rows(_client(fake), [CHILD_PAGE_ID], [], WORKSPACE_ID, dict(state["pages"]), {}, {})
    )
    assert rows == [
        {
            "id": CHILD_PAGE_ID,
            "url": f"https://notion.so/{CHILD_PAGE_ID}",
            "title": "Child",
            "content": "hello child",
            "_deleted": False,
            NODE_SET_COLUMN: [f"notion:{WORKSPACE_ID}:{CHILD_PAGE_ID}"],
            STRUCTURE_COLUMN: {"ancestors": []},
        },
        {"id": ROOT_PAGE_ID, "_deleted": True},
    ]


@pytest.mark.parametrize(
    "roots",
    [
        [ROOT_PAGE_ID, CHILD_PAGE_ID],
        # The child root listed last is what a depth-first walk would get wrong.
        [CHILD_PAGE_ID, ROOT_PAGE_ID],
    ],
)
def test_a_page_under_two_selected_roots_belongs_to_the_nearest(roots):
    fake = _basic_tree()
    rows = list(_iter_rows(_client(fake), roots, [], WORKSPACE_ID, {}, {}, {}))
    assert {row["id"]: row[NODE_SET_COLUMN] for row in rows} == {
        ROOT_PAGE_ID: [f"notion:{WORKSPACE_ID}:{ROOT_PAGE_ID}"],
        CHILD_PAGE_ID: [f"notion:{WORKSPACE_ID}:{CHILD_PAGE_ID}"],
    }


@pytest.mark.parametrize("flag", ["in_trash", "archived"])
def test_a_trashed_or_archived_page_is_tombstoned(flag):
    fake = _basic_tree()
    state: dict = {}
    list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))

    fake.pages[CHILD_PAGE_ID][flag] = True
    rows = list(
        _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, dict(state["pages"]), {}, {})
    )
    assert rows == [{"id": CHILD_PAGE_ID, "_deleted": True}]


def _paginate(fake, path, results):
    """Serve ``results`` for ``path`` one per response, following start_cursor.

    A walk that ignores the cursor asks for more pages than exist and gets a
    400, so the test fails instead of looping.
    """
    original = fake.handler
    served = []

    def handler(request):
        if request.url.path.removeprefix("/v1/") != path:
            return original(request)
        served.append(request)
        if len(served) > len(results):
            return httpx.Response(400, json={"message": "cursor not followed"})
        if request.method == "POST":
            cursor = json.loads(request.content).get("start_cursor")
        else:
            cursor = request.url.params.get("start_cursor")
        index = int(cursor or 0)
        more = index + 1 < len(results)
        return httpx.Response(
            200,
            json={
                "results": [results[index]],
                "has_more": more,
                "next_cursor": str(index + 1) if more else None,
            },
        )

    fake.handler = handler


def test_block_listing_follows_the_cursor_to_every_page():
    fake = _basic_tree()
    _paginate(fake, f"blocks/{ROOT_PAGE_ID}/children", fake.blocks[ROOT_PAGE_ID])
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert {row["id"] for row in rows} == {ROOT_PAGE_ID, CHILD_PAGE_ID}


def test_data_source_query_follows_the_cursor_to_every_page():
    fake = _tree_with_database()
    second_row = "row-2"
    fake.pages[second_row] = dict(fake.pages[ROW_PAGE_ID], id=second_row)
    fake.blocks[second_row] = []
    _paginate(
        fake,
        f"data_sources/{DATA_SOURCE_ID}/query",
        [fake.pages[ROW_PAGE_ID], fake.pages[second_row]],
    )
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert {ROW_PAGE_ID, second_row} <= {row["id"] for row in rows}


def test_an_incomplete_data_source_query_aborts_without_tombstones():
    """Notion stops a query at 10,000 rows with has_more false; the rest must not be forgotten."""
    fake = _tree_with_database()
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"data_sources/{DATA_SOURCE_ID}/query"):
            return httpx.Response(
                200,
                json={
                    "results": [],
                    "has_more": False,
                    "next_cursor": None,
                    "request_status": {"type": "incomplete"},
                },
            )
        return original(request)

    fake.handler = handler
    previous = {ROOT_PAGE_ID: {}, CHILD_PAGE_ID: {}, ROW_PAGE_ID: {}}
    state: dict = {}
    rows = []
    with pytest.raises(NotionResponseError, match="incomplete"):
        rows.extend(
            _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, state, {})
        )
    assert not any(row.get("_deleted") for row in rows)
    assert state == {}


def _resync_aborts(fake, answer_for, message, *, roots=([ROOT_PAGE_ID], [])):
    """Sync once, then walk again where ``answer_for(request)`` may replace an answer; the walk
    must raise ``message`` before any tombstone is emitted and before state is written."""
    state: dict = {}
    list(_iter_rows(_client(fake), *roots, WORKSPACE_ID, {}, state, {}))
    previous = dict(state["pages"])
    original, requests = fake.handler, []

    def handler(request):
        requests.append(request)
        # A walk that reads the bad page as "more" asks for the next one for ever.
        assert len(requests) < 200, "the walk did not stop"
        return answer_for(request) or original(request)

    fake.handler = handler
    rows, new_state = [], {}
    with pytest.raises(NotionResponseError, match=message):
        rows.extend(_iter_rows(_client(fake), *roots, WORKSPACE_ID, previous, new_state, {}))
    assert not any(row.get("_deleted") for row in rows)
    assert new_state == {}


_BLOCKS = f"blocks/{ROOT_PAGE_ID}/children"
_QUERY = f"data_sources/{DATA_SOURCE_ID}/query"
_NO_RESULTS = "without a results list"
_NO_HAS_MORE = "without a has_more flag"
# A page whose answer cannot be read as a page of results, and the error that says why.
_BAD_PAGES = [
    ({"has_more": False}, _NO_RESULTS),
    ({"results": None}, _NO_RESULTS),
    ({"results": {}}, _NO_RESULTS),
    ({"results": [None], "has_more": False}, "not an object"),
    ({"results": []}, _NO_HAS_MORE),
    ({"results": [], "next_cursor": "c"}, _NO_HAS_MORE),
    # Truthy, so only the type check stops it from reading as "more pages".
    ({"results": [], "has_more": "false", "next_cursor": "c"}, _NO_HAS_MORE),
    ({"results": [], "has_more": True}, "more results without a next_cursor"),
]


@pytest.mark.parametrize(("body", "message"), _BAD_PAGES)
@pytest.mark.parametrize("listing", [_BLOCKS, _QUERY])
def test_a_listing_page_that_cannot_be_read_aborts_without_tombstones(listing, body, message):
    """A missing field is not an empty or last page: reading it as one would end the walk and
    tombstone every page synced from below it."""

    def answer_for(request):
        if request.url.path.endswith(listing):
            return httpx.Response(200, json={"object": "list", **body})

    _resync_aborts(_tree_with_database(), answer_for, message)


@pytest.mark.parametrize(("body", "message"), _BAD_PAGES)
@pytest.mark.parametrize("listing", [_BLOCKS, _QUERY])
def test_a_later_page_that_cannot_be_read_aborts_without_tombstones(listing, body, message):
    """The page that is cut short is the second one: the first is complete and well formed."""

    def answer_for(request):
        if not request.url.path.endswith(listing):
            return None
        sent = request.url.params.get("start_cursor") or json.loads(request.content or b"{}").get(
            "start_cursor"
        )
        if sent:
            return httpx.Response(200, json={"object": "list", **body})
        return httpx.Response(
            200, json={"object": "list", "results": [], "has_more": True, "next_cursor": "c2"}
        )

    _resync_aborts(_tree_with_database(), answer_for, message)


@pytest.mark.parametrize(
    "content",
    [b"[]", b'"x"', b"1", b"null", b"not json"],
    ids=["list", "str", "int", "null", "raw"],
)
@pytest.mark.parametrize("listing", [_BLOCKS, _QUERY])
def test_an_answer_that_is_not_a_json_object_aborts_without_tombstones(listing, content):
    def answer_for(request):
        if request.url.path.endswith(listing):
            return httpx.Response(200, content=content)

    _resync_aborts(_tree_with_database(), answer_for, "without a JSON object")


@pytest.mark.parametrize(
    "block",
    [
        {"id": "b", "has_children": False},
        {"id": "b", "type": "toggle"},
        {"id": "b", "type": "toggle", "has_children": "false"},
        {"id": "b", "type": None, "has_children": False},
    ],
    ids=["no-type", "no-has_children", "has_children-not-bool", "type-null"],
)
def test_a_block_missing_its_type_or_has_children_aborts_without_tombstones(block):
    """Without ``has_children`` a toggle's nested page is never listed, and without ``type`` a
    child page is not recognised: both would be tombstoned."""

    def answer_for(request):
        if request.url.path.endswith(_BLOCKS):
            return httpx.Response(
                200, json={"object": "list", "results": [block], "has_more": False}
            )

    _resync_aborts(_tree_with_database(), answer_for, "block lacking type or has_children")


@pytest.mark.parametrize("database", [{"object": "database"}, {"data_sources": None}])
@pytest.mark.parametrize(
    "roots", [([ROOT_PAGE_ID], []), ([], [DB_BLOCK_ID])], ids=["child database", "root database"]
)
def test_a_database_without_its_data_sources_aborts_without_tombstones(database, roots):
    """A database answers at least one data source; a missing list is not a database without
    rows, which would tombstone every row synced from it."""

    def answer_for(request):
        if request.url.path.endswith(f"databases/{DB_BLOCK_ID}"):
            return httpx.Response(200, json=database)

    _resync_aborts(_tree_with_database(), answer_for, "without data_sources", roots=roots)


def test_a_response_error_has_no_http_status_and_is_not_read_as_gone():
    error = NotionResponseError("Notion answered x without a results list.")
    assert isinstance(error, NotionAPIError)
    assert error.status_code == 0
    assert not _is_gone(error)


def test_a_wiki_data_source_in_query_results_is_walked_as_a_data_source():
    """A wiki's query returns its child data sources next to its pages."""
    fake = _tree_with_database()
    nested_source, nested_row = "ds-2", "row-2"
    fake.data_source_rows[DATA_SOURCE_ID] = []
    fake.data_source_rows[nested_source] = [nested_row]
    fake.pages[nested_row] = dict(fake.pages[ROW_PAGE_ID], id=nested_row)
    fake.blocks[nested_row] = []
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"data_sources/{DATA_SOURCE_ID}/query"):
            return httpx.Response(
                200,
                json={
                    "results": [{"object": "data_source", "id": nested_source}],
                    "has_more": False,
                    "next_cursor": None,
                },
            )
        return original(request)

    fake.handler = handler
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert nested_row in {row["id"] for row in rows}
    assert ("GET", f"blocks/{nested_source}/children") not in fake.requests


def test_transient_error_aborts_without_tombstones(monkeypatch):
    fake = _basic_tree()
    client = _client(fake)
    state: dict = {}
    list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    previous_pages = dict(state["pages"])

    # The child page now 500s on every attempt: retries are exhausted, and the
    # generator must raise instead of yielding tombstones for it.
    def always_500(request: httpx.Request) -> httpx.Response:
        if "pages/" + CHILD_PAGE_ID in str(request.url):
            return httpx.Response(500, json={"message": "boom"})
        return fake.handler(request)

    client._http = httpx.Client(transport=httpx.MockTransport(always_500))
    monkeypatch.setattr(notion_module, "_MAX_RETRIES", 1)
    with pytest.raises(NotionAPIError):
        list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))


def test_a_redirect_answer_is_an_error_not_an_empty_listing(monkeypatch):
    """SDK-832: redirects are not followed, and a 3xx that carries a JSON body
    must not be read as a page with nothing below it (which would tombstone its
    children and index a prefix of the tree)."""
    fake = _basic_tree()
    client = _client(fake)
    state: dict = {}
    list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    previous_pages = dict(state["pages"])

    def redirects_children(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/blocks/{ROOT_PAGE_ID}/children"):
            return httpx.Response(
                301, headers={"Location": "https://elsewhere.example/"}, json={"results": []}
            )
        return fake.handler(request)

    client._http = httpx.Client(transport=httpx.MockTransport(redirects_children))
    with pytest.raises(NotionAPIError) as caught:
        list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))
    assert caught.value.status_code == 301

    fake = _basic_tree()
    client = _client(fake)
    state: dict = {}
    list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    previous_pages = dict(state["pages"])

    fake.gone.add(CHILD_PAGE_ID)
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))
    assert {"id": CHILD_PAGE_ID, "_deleted": True} in rows


def test_a_200_without_results_is_an_error_not_an_empty_listing():
    """A 200 answer without a ``results`` list is malformed, not empty: read as
    empty it would walk nothing below the page and tombstone every previously
    synced page under it."""
    fake = _basic_tree()
    client = _client(fake)
    state: dict = {}
    list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    previous_pages = dict(state["pages"])

    def results_less_listing(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/blocks/{ROOT_PAGE_ID}/children"):
            return httpx.Response(200, json={"has_more": False, "next_cursor": None})
        return fake.handler(request)

    client._http = httpx.Client(transport=httpx.MockTransport(results_less_listing))
    with pytest.raises(NotionAPIError) as caught:
        list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous_pages, {}, {}))
    assert "results" in str(caught.value)


def test_a_200_without_results_on_a_data_source_query_is_an_error():
    fake = _tree_with_database()
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"data_sources/{DATA_SOURCE_ID}/query"):
            return httpx.Response(200, json={"has_more": False, "next_cursor": None})
        return original(request)

    fake.handler = handler
    previous = {ROOT_PAGE_ID: {}, CHILD_PAGE_ID: {}, ROW_PAGE_ID: {}}
    rows = []
    with pytest.raises(NotionAPIError) as caught:
        rows.extend(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, {}, {}))
    assert "results" in str(caught.value)
    assert not any(row.get("_deleted") for row in rows)


def test_explicit_root_gone_raises():
    fake = FakeNotion()
    client = _client(fake)
    with pytest.raises(NotionAPIError):
        list(_iter_rows(client, ["missing-root"], [], WORKSPACE_ID, {}, {}, {}))


def test_a_root_that_is_neither_data_source_nor_database_names_both_misses():
    with pytest.raises(NotionAPIError, match="is not a page, data source, or database") as raised:
        list(_iter_rows(_client(FakeNotion()), [], ["missing-db"], WORKSPACE_ID, {}, {}, {}))
    assert raised.value.status_code == 404
    # The cause is the database lookup, the last thing that was tried.
    assert "databases/missing-db" in str(raised.value.__cause__)


def test_a_database_root_failing_for_another_reason_is_not_called_inaccessible():
    fake = FakeNotion()
    original = fake.handler
    fake.handler = lambda request: (
        httpx.Response(400, json={"code": "validation_error", "message": "bad database"})
        if request.url.path.endswith("databases/some-db")
        else original(request)
    )
    with pytest.raises(NotionAPIError) as raised:
        list(_iter_rows(_client(fake), [], ["some-db"], WORKSPACE_ID, {}, {}, {}))
    assert raised.value.status_code == 400
    assert "can access" not in str(raised.value)


def test_429_is_retried_then_succeeds():
    fake = _basic_tree()
    fake.fail_next[ROOT_PAGE_ID] = 2
    client = _client(fake)
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert any(r["id"] == ROOT_PAGE_ID for r in rows if not r.get("_deleted"))


def _answering(*answers):
    """A client whose requests get ``answers`` in turn (the last one repeats); and its sleeps."""
    pending = list(answers)
    sent = []

    def handler(request):
        sent.append(request)
        answer = pending.pop(0) if len(pending) > 1 else pending[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return _NotionClient(httpx.Client(transport=httpx.MockTransport(handler)), "secret_token"), sent


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_status_that_never_recovers_is_retried_and_raised_as_a_notion_api_error(
    monkeypatch, status
):
    sleeps = []
    patch_sleep(monkeypatch, sleeps.append)
    client, sent = _answering(httpx.Response(status, json={"message": "busy"}))

    with pytest.raises(NotionAPIError) as caught:
        client.request("GET", "users/me")

    assert type(caught.value) is NotionAPIError
    assert caught.value.status_code == status
    assert len(sent) == notion_module._MAX_RETRIES
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


def test_a_retry_waits_what_retry_after_asks(monkeypatch):
    sleeps = []
    patch_sleep(monkeypatch, sleeps.append)
    client, _ = _answering(
        httpx.Response(429, headers={"Retry-After": "7"}, json={}),
        httpx.Response(200, json={"object": "user"}),
    )

    assert client.request("GET", "users/me") == {"object": "user"}
    assert sleeps == [7.0]


def test_a_dropped_connection_is_retried_with_backoff(monkeypatch):
    sleeps = []
    patch_sleep(monkeypatch, sleeps.append)
    client, sent = _answering(httpx.ConnectError("refused"))

    with pytest.raises(httpx.ConnectError):
        client.request("GET", "users/me")

    assert len(sent) == notion_module._MAX_RETRIES
    assert sleeps == [1.0, 2.0, 4.0, 8.0]


class _Revoked(Exception):
    """What a host's check raises once the connection is gone."""


def _revoked_on_third_check():
    # The first check is the row loop's, before it reads anything; the second is the walk's,
    # before the root page; the third is the client's, before the wait after its request.
    checks = iter([None, None, _Revoked()])

    def check_active():
        failure = next(checks)
        if failure is not None:
            raise failure

    return check_active


@pytest.mark.parametrize(
    "answer",
    [
        {"status_code": 503},
        {"status_code": 429, "headers": {"Retry-After": "5"}},
        {"error": httpx.ConnectError("refused")},
    ],
    ids=["outage", "rate_limit", "transport"],
)
def test_a_revoked_connection_stops_a_retry_before_it_waits(monkeypatch, answer):
    """The host's check runs before every wait, so a revoked run does not sleep a backoff."""
    pytest.importorskip("dlt")
    from dlt.extract.exceptions import ResourceExtractionError

    requests, sleeps = [], []
    patch_sleep(monkeypatch, sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if "error" in answer:
            raise answer["error"]
        return httpx.Response(json={"message": "try later"}, **answer)

    resource = notion_source(
        token="secret",
        root_page_ids=[ROOT_PAGE_ID],
        workspace_id=WORKSPACE_ID,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        check_active=_revoked_on_third_check(),
    )
    # dlt wraps whatever a resource raises; the host's error is its cause, unchanged.
    with pytest.raises(ResourceExtractionError) as captured:
        list(resource)

    assert isinstance(captured.value.__cause__, _Revoked)
    assert len(requests) == 1
    assert sleeps == []


def test_refuses_core_without_document_row_contract(monkeypatch):
    pytest.importorskip("dlt")
    monkeypatch.setattr(notion_module.dlt_utils, "DOCUMENT_SYNC_VERSION", 1)
    with pytest.raises(RuntimeError, match="DOCUMENT_SYNC_VERSION"):
        notion_source(token="secret", root_page_ids=["x"])


def test_workspace_id_resolution_failure_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"bot": {}})

    client = _NotionClient(httpx.Client(transport=httpx.MockTransport(handler)), "secret")
    with pytest.raises(RuntimeError, match="workspace"):
        _resolve_workspace_id(client)


def test_requires_a_root():
    pytest.importorskip("dlt")
    with pytest.raises(ValueError, match="root_page_ids"):
        notion_source(token="secret")


def test_requires_a_token(monkeypatch):
    pytest.importorskip("dlt")
    monkeypatch.delenv("NOTION_API_KEY", raising=False)
    with pytest.raises(ValueError, match="token"):
        notion_source(root_page_ids=["x"])


def test_moving_database_root_resolves_data_sources():
    fake = FakeNotion()
    fake.databases[DB_BLOCK_ID] = {"data_sources": [{"id": DATA_SOURCE_ID, "name": "Tasks"}]}
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID]
    fake.pages[ROW_PAGE_ID] = _page_object(
        ROW_PAGE_ID,
        "Row one",
        parent={
            "type": "data_source_id",
            "data_source_id": DATA_SOURCE_ID,
            "database_id": DB_BLOCK_ID,
        },
    )
    fake.blocks[ROW_PAGE_ID] = []
    client = _client(fake)

    rows = list(_iter_rows(client, [], [DB_BLOCK_ID], WORKSPACE_ID, {}, {}, {}))
    assert rows[0][NODE_SET_COLUMN] == [f"notion:{WORKSPACE_ID}:{DB_BLOCK_ID}"]


def test_unreadable_children_of_a_readable_page_abort_without_tombstones():
    fake = _basic_tree()
    grandchild = "page-grandchild"
    fake.blocks[CHILD_PAGE_ID].append(
        {"id": grandchild, "type": "child_page", "has_children": False, "child_page": {}}
    )
    fake.pages[grandchild] = _page_object(
        grandchild, "Grandchild", parent={"type": "page_id", "page_id": CHILD_PAGE_ID}
    )
    fake.blocks[grandchild] = []
    previous = {ROOT_PAGE_ID: "2024-01-01T00:00:00.000Z", CHILD_PAGE_ID: "x", grandchild: "y"}
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"blocks/{CHILD_PAGE_ID}/children"):
            return httpx.Response(403, json={"message": "restricted"})
        return original(request)

    fake.handler = handler
    state: dict = {}
    rows = []
    with pytest.raises(NotionAPIError):
        rows.extend(
            _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, state, {})
        )
    assert not any(row.get("_deleted") for row in rows)
    assert state == {}


def test_dashed_and_undashed_root_ids_are_one_page():
    page_id = "12345678-1234-1234-1234-123456789abc"
    fake = FakeNotion()
    fake.pages[page_id] = _page_object(
        page_id, "P", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[page_id] = []
    rows = list(
        _iter_rows(_client(fake), [page_id.replace("-", ""), page_id], [], WORKSPACE_ID, {}, {}, {})
    )
    assert [row["id"] for row in rows] == [page_id]
    assert rows[0][NODE_SET_COLUMN] == [f"notion:{WORKSPACE_ID}:{page_id}"]


def test_has_more_without_a_cursor_aborts_instead_of_tombstoning():
    fake = _basic_tree()
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"blocks/{ROOT_PAGE_ID}/children"):
            return httpx.Response(200, json={"results": [], "has_more": True, "next_cursor": None})
        return original(request)

    fake.handler = handler
    previous = {ROOT_PAGE_ID: "2024-01-01T00:00:00.000Z", CHILD_PAGE_ID: "x"}
    with pytest.raises(NotionAPIError):
        list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, {}, {}))


def test_check_active_runs_for_every_walked_page_even_when_nothing_changed():
    # Once per walked page, not per request: in Cloud every check is a control-plane call.
    fake = _basic_tree()
    unchanged = {"last_edited_time": "2024-01-01T00:00:00.000Z", "root_id": ROOT_PAGE_ID}
    previous = {
        ROOT_PAGE_ID: {**unchanged, "ancestors": []},
        CHILD_PAGE_ID: {**unchanged, "ancestors": [_PAGE_ANCESTOR]},
    }
    calls = []
    rows = list(
        _iter_rows(
            _client(fake, lambda: calls.append(1)),
            [ROOT_PAGE_ID],
            [],
            WORKSPACE_ID,
            previous,
            {},
            {},
            lambda: calls.append(1),
        )
    )
    assert rows == []
    assert len(calls) == 2


def test_table_cells_with_pipes_and_newlines_keep_the_table_shape():
    fake = FakeNotion()
    fake.blocks["table-1"] = [
        {
            "id": "r1",
            "type": "table_row",
            "has_children": False,
            "table_row": {"cells": [[{"plain_text": "a|b"}], [{"plain_text": "x"}]]},
        },
        {
            "id": "r2",
            "type": "table_row",
            "has_children": False,
            "table_row": {"cells": [[{"plain_text": "line1\nline2"}], [{"plain_text": "y"}]]},
        },
    ]
    rendered = notion_module._render_table(_client(fake), {"id": "table-1"})
    assert rendered.splitlines() == [
        "| a\\|b | x |",
        "| --- | --- |",
        "| line1 line2 | y |",
    ]


def test_owned_http_client_is_closed_after_the_sync(monkeypatch):
    fake = _basic_tree()
    closed = []

    class TrackingClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            super().__init__(transport=httpx.MockTransport(fake.handler))

        def close(self):
            closed.append(True)
            super().close()

    monkeypatch.setattr(httpx, "Client", TrackingClient)
    resource = notion_source(
        token="secret", root_page_ids=[ROOT_PAGE_ID], workspace_id=WORKSPACE_ID
    )
    assert closed == []
    rows = list(resource)
    assert {row["id"] for row in rows} == {ROOT_PAGE_ID, CHILD_PAGE_ID}
    assert closed == [True]


def _tree_with_database():
    fake = _basic_tree()
    fake.blocks[ROOT_PAGE_ID].append(
        {"id": DB_BLOCK_ID, "type": "child_database", "has_children": False, "child_database": {}}
    )
    fake.databases[DB_BLOCK_ID] = {"data_sources": [{"id": DATA_SOURCE_ID, "name": "Tasks"}]}
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID]
    fake.pages[ROW_PAGE_ID] = _page_object(
        ROW_PAGE_ID,
        "Row",
        parent={
            "type": "data_source_id",
            "data_source_id": DATA_SOURCE_ID,
            "database_id": DB_BLOCK_ID,
        },
    )
    fake.blocks[ROW_PAGE_ID] = []
    return fake


def test_failing_query_of_a_readable_database_aborts_without_tombstones():
    fake = _tree_with_database()
    fake.gone.add(DATA_SOURCE_ID)
    previous = {ROOT_PAGE_ID: "x", CHILD_PAGE_ID: "x", ROW_PAGE_ID: "x"}
    state: dict = {}
    rows = []
    with pytest.raises(NotionAPIError):
        rows.extend(
            _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, state, {})
        )
    assert not any(row.get("_deleted") for row in rows)
    assert state == {}


def test_query_has_more_without_a_cursor_aborts():
    fake = _tree_with_database()
    original = fake.handler

    def handler(request):
        if request.url.path.endswith(f"data_sources/{DATA_SOURCE_ID}/query"):
            return httpx.Response(200, json={"results": [], "has_more": True, "next_cursor": None})
        return original(request)

    fake.handler = handler
    with pytest.raises(NotionAPIError):
        list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))


def test_child_page_and_query_result_ids_are_canonical():
    root = "11111111-2222-3333-4444-555555555555"
    child = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    data_source = "99999999-8888-7777-6666-555555555555"
    row = "12121212-3434-5656-7878-909090909090"
    fake = FakeNotion()
    fake.pages[root] = _page_object(root, "Root", parent={"type": "workspace", "workspace": True})
    fake.blocks[root] = [
        {
            "id": child.replace("-", ""),
            "type": "child_page",
            "has_children": False,
            "child_page": {},
        }
    ]
    fake.pages[child] = _page_object(child, "Child", parent={"type": "page_id", "page_id": root})
    fake.blocks[child] = []
    fake.data_sources[data_source] = {"id": data_source}
    fake.pages[row] = dict(
        _page_object(row, "Row", parent={"type": "data_source_id", "data_source_id": data_source}),
        id=row.replace("-", ""),
    )
    fake.data_source_rows[data_source] = [row]
    fake.blocks[row] = []

    rows = list(_iter_rows(_client(fake), [root], [data_source], WORKSPACE_ID, {}, {}, {}))
    assert sorted(r["id"] for r in rows) == sorted([root, child, row])


def test_workspace_id_is_canonical_in_node_set():
    fake = _basic_tree()
    resource = notion_source(
        token="secret",
        root_page_ids=[ROOT_PAGE_ID],
        workspace_id=WORKSPACE_ID.replace("-", ""),
        http_client=httpx.Client(transport=httpx.MockTransport(fake.handler)),
    )
    rows = list(resource)
    assert {tuple(r[NODE_SET_COLUMN]) for r in rows} == {(f"notion:{WORKSPACE_ID}:{ROOT_PAGE_ID}",)}


def _nested_toggles(fake, levels, leaf):
    parent = ROOT_PAGE_ID
    for level in range(levels):
        toggle = f"toggle-{level}"
        fake.blocks[parent] = [
            {"id": toggle, "type": "toggle", "has_children": True, "toggle": {"rich_text": []}}
        ]
        parent = toggle
    fake.blocks[parent] = [leaf]


def test_a_sub_page_below_any_number_of_container_blocks_is_found():
    # Deeper than the interpreter's recursion limit: discovery must not recurse.
    levels = sys.getrecursionlimit() + 100
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    _nested_toggles(
        fake,
        levels,
        {"id": CHILD_PAGE_ID, "type": "child_page", "has_children": False, "child_page": {}},
    )
    fake.pages[CHILD_PAGE_ID] = _page_object(
        CHILD_PAGE_ID, "Deep", parent={"type": "block_id", "block_id": f"toggle-{levels - 1}"}
    )
    fake.blocks[CHILD_PAGE_ID] = []
    # The root is unchanged, so only discovery walks the toggles, not rendering.
    previous = {
        ROOT_PAGE_ID: {
            "last_edited_time": "2024-01-01T00:00:00.000Z",
            "root_id": ROOT_PAGE_ID,
            "ancestors": [],
        }
    }
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, {}, {}))
    assert {row["id"] for row in rows} == {CHILD_PAGE_ID}
    assert not any(row.get("_deleted") for row in rows)


def test_deeply_nested_text_is_rendered_in_full():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    _nested_toggles(fake, 25, _rich_text_block("deep", "paragraph", "bottom of the tree"))
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert [row["id"] for row in rows] == [ROOT_PAGE_ID]
    assert "bottom of the tree" in rows[0]["content"]


def test_text_below_more_levels_than_the_recursion_limit_is_rendered():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    levels = sys.getrecursionlimit() + 100
    _nested_toggles(fake, levels, _rich_text_block("deep", "paragraph", "bottom of the tree"))
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert "bottom of the tree" in rows[0]["content"]


def test_a_synced_copy_of_an_unreadable_original_neither_aborts_nor_is_searched():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        _rich_text_block("b1", "paragraph", "before"),
        {
            "id": "copy-1",
            "type": "synced_block",
            "has_children": True,
            "synced_block": {"synced_from": {"type": "block_id", "block_id": "original-1"}},
        },
    ]
    fake.gone.add("copy-1")
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert [row["id"] for row in rows] == [ROOT_PAGE_ID]
    assert "before" in rows[0]["content"]
    assert ("GET", "blocks/copy-1/children") in fake.requests


def test_resource_carries_its_pipeline_scope_and_document_marker():
    from cognee.tasks.ingestion.dlt_utils import PIPELINE_SCOPE_ATTR

    resource = notion_source(
        token="secret", root_page_ids=[ROOT_PAGE_ID], resource_name="notion_conn_1"
    )
    assert getattr(resource, PIPELINE_SCOPE_ATTR) == "notion_conn_1"
    assert getattr(resource, DOCUMENT_SOURCE_ATTR) == "notion"


def test_a_long_page_chain_is_walked_to_the_end():
    fake = FakeNotion()
    chain = [ROOT_PAGE_ID] + [f"p{index}" for index in range(150)]
    for index, page_id in enumerate(chain):
        parent = (
            {"type": "workspace", "workspace": True}
            if index == 0
            else {"type": "page_id", "page_id": chain[index - 1]}
        )
        fake.pages[page_id] = _page_object(page_id, page_id, parent=parent)
        fake.blocks[page_id] = (
            [
                {
                    "id": chain[index + 1],
                    "type": "child_page",
                    "has_children": False,
                    "child_page": {},
                }
            ]
            if index + 1 < len(chain)
            else []
        )
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert [row["id"] for row in rows] == chain


def test_an_original_synced_block_is_searched_for_sub_pages():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        {
            "id": "original-1",
            "type": "synced_block",
            "has_children": True,
            "synced_block": {"synced_from": None},
        }
    ]
    fake.blocks["original-1"] = [
        {"id": CHILD_PAGE_ID, "type": "child_page", "has_children": False, "child_page": {}}
    ]
    fake.pages[CHILD_PAGE_ID] = _page_object(
        CHILD_PAGE_ID, "Child", parent={"type": "block_id", "block_id": "original-1"}
    )
    fake.blocks[CHILD_PAGE_ID] = []
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert {row["id"] for row in rows} == {ROOT_PAGE_ID, CHILD_PAGE_ID}


def test_a_readable_synced_copy_with_an_unreadable_block_inside_still_renders():
    fake = FakeNotion()
    fake.pages[ROOT_PAGE_ID] = _page_object(
        ROOT_PAGE_ID, "Root", parent={"type": "workspace", "workspace": True}
    )
    fake.blocks[ROOT_PAGE_ID] = [
        _rich_text_block("b1", "paragraph", "before"),
        {
            "id": "copy-1",
            "type": "synced_block",
            "has_children": True,
            "synced_block": {"synced_from": {"type": "block_id", "block_id": "original-1"}},
        },
    ]
    fake.blocks["copy-1"] = [_rich_text_block("inner", "toggle", "toggle", has_children=True)]
    fake.gone.add("inner")
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))
    assert [row["id"] for row in rows] == [ROOT_PAGE_ID]
    assert "before" in rows[0]["content"]


def _structure_by_id(rows):
    return {row["id"]: row[STRUCTURE_COLUMN]["ancestors"] for row in rows if not row["_deleted"]}


def test_a_page_records_its_parent_page_and_a_database_row_its_containers():
    fake = _tree_with_database()
    fake.databases[DB_BLOCK_ID]["title"] = [{"plain_text": "Tasks db"}]

    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))

    assert _structure_by_id(rows) == {
        ROOT_PAGE_ID: [],
        CHILD_PAGE_ID: [_PAGE_ANCESTOR],
        ROW_PAGE_ID: [
            {"kind": "data_source", "id": DATA_SOURCE_ID, "name": "Tasks"},
            {"kind": "database", "id": DB_BLOCK_ID, "name": "Tasks db"},
            _PAGE_ANCESTOR,
        ],
    }


def test_a_data_source_root_names_the_database_it_belongs_to():
    fake = FakeNotion()
    fake.data_sources[DATA_SOURCE_ID] = {
        "id": DATA_SOURCE_ID,
        "title": [{"plain_text": "Tasks"}],
        "parent": {"type": "database_id", "database_id": DB_BLOCK_ID},
    }
    fake.databases[DB_BLOCK_ID] = {"title": [{"plain_text": "Tasks db"}], "data_sources": []}
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID]
    fake.pages[ROW_PAGE_ID] = _page_object(ROW_PAGE_ID, "Row", parent={"type": "data_source_id"})
    fake.blocks[ROW_PAGE_ID] = []

    rows = list(_iter_rows(_client(fake), [], [DATA_SOURCE_ID], WORKSPACE_ID, {}, {}, {}))

    assert _structure_by_id(rows)[ROW_PAGE_ID] == [
        {"kind": "data_source", "id": DATA_SOURCE_ID, "name": "Tasks"},
        {"kind": "database", "id": DB_BLOCK_ID, "name": "Tasks db"},
    ]


def test_a_page_moved_under_another_parent_is_emitted_again_without_an_edit():
    state: dict = {}
    list(_iter_rows(_client(_basic_tree()), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    fake = _basic_tree()
    other_id = "page-other"
    fake.pages[other_id] = _page_object(
        other_id, "Other", parent={"type": "page_id", "page_id": ROOT_PAGE_ID}
    )
    fake.blocks[other_id] = [fake.blocks[ROOT_PAGE_ID].pop()]
    fake.blocks[ROOT_PAGE_ID].append(
        {"id": other_id, "type": "child_page", "has_children": False, "child_page": {}}
    )

    rows = list(
        _iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, dict(state["pages"]), {}, {})
    )

    assert _structure_by_id(rows) == {
        other_id: [_PAGE_ANCESTOR],
        CHILD_PAGE_ID: [{"kind": "page", "id": other_id, "document": True}],
    }


def test_state_stored_before_structure_existed_emits_every_page_again():
    """What an upgrade finds: stored entries without ancestors, so every page is read
    again once and gets its position, with no edit in Notion."""
    legacy = {"last_edited_time": "2024-01-01T00:00:00.000Z", "root_id": ROOT_PAGE_ID}
    previous = {ROOT_PAGE_ID: dict(legacy), CHILD_PAGE_ID: dict(legacy)}

    rows = list(
        _iter_rows(_client(_basic_tree()), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, {}, {})
    )

    assert _structure_by_id(rows) == {ROOT_PAGE_ID: [], CHILD_PAGE_ID: [_PAGE_ANCESTOR]}


_UNSUPPORTED_TYPES = ("external_object_instance_page", "ai_block")


def _with_block_response(fake, block_id, response):
    def handler(request):
        if request.url.path == f"/v1/blocks/{block_id}/children":
            fake.requests.append((request.method, f"blocks/{block_id}/children"))
            return response(request)
        return fake.handler(request)

    return _NotionClient(httpx.Client(transport=httpx.MockTransport(handler)), "secret")


def _unsupported_response(block_type, for_bot_type=None):
    # The production sync logged the suffix for ai_block and not for the other type.
    if for_bot_type is None:
        for_bot_type = block_type == "ai_block"
    suffix = " for your bot type" if for_bot_type else ""
    return httpx.Response(
        400,
        json={
            "code": "validation_error",
            "message": f"Block type {block_type} is not supported via the API{suffix}.",
        },
    )


@pytest.mark.parametrize("block_type", _UNSUPPORTED_TYPES)
@pytest.mark.parametrize("for_bot_type", [False, True])
@pytest.mark.parametrize("inside_copy", [False, True])
def test_unsupported_children_keep_surrounding_text_and_retry_without_page_edit(
    block_type, for_bot_type, inside_copy, caplog
):
    fake = _basic_tree()
    block = _rich_text_block("unsupported", block_type, "available own text", has_children=True)
    siblings = [
        _rich_text_block("before", "paragraph", "before"),
        block,
        _rich_text_block("after", "paragraph", "after"),
    ]
    if inside_copy:
        fake.blocks[ROOT_PAGE_ID].append(
            {
                "id": "copy",
                "type": "synced_block",
                "has_children": True,
                "synced_block": {"synced_from": {"block_id": "original"}},
            }
        )
        fake.blocks["copy"] = siblings
    else:
        fake.blocks[ROOT_PAGE_ID].append(
            _rich_text_block("toggle", "toggle", "container", has_children=True)
        )
        fake.blocks["toggle"] = siblings
    client = _with_block_response(
        fake, "unsupported", lambda _: _unsupported_response(block_type, for_bot_type)
    )
    state = {}
    with caplog.at_level("WARNING"):
        rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    content = next(row["content"] for row in rows if row["id"] == ROOT_PAGE_ID)
    assert "before\navailable own text\nafter" in content
    # A synced copy is listed while rendering alone, so it never marks the page.
    assert ("incomplete_content" in state["pages"][ROOT_PAGE_ID]) is (not inside_copy)
    skipped = f"skipping unavailable children of block unsupported (type {block_type})"
    assert sum(skipped in message for message in caplog.messages) == 1
    assert fake.requests.count(("GET", "blocks/unsupported/children")) == 1

    fake.blocks["unsupported"] = [_rich_text_block("recovered", "paragraph", "now available")]
    previous = state["pages"]
    rows = list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, state, {}))
    if inside_copy:
        assert rows == []  # rendered again when the page is edited, see notion.md
        return
    assert len(rows) == 1
    assert "now available" in rows[0]["content"]
    assert "incomplete_content" not in state["pages"][ROOT_PAGE_ID]
    assert (
        list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, state["pages"], {}, {}))
        == []
    )


@pytest.mark.parametrize(
    "status,code,message",
    [
        (400, "validation_error", "body failed validation"),
        (400, "validation_error", "Block type other is not supported via the API."),
        (400, "other_error", "Block type ai_block is not supported via the API."),
        (401, "validation_error", "Block type ai_block is not supported via the API."),
        (403, "validation_error", "Block type ai_block is not supported via the API."),
        (404, "validation_error", "Block type ai_block is not supported via the API."),
    ],
)
@pytest.mark.parametrize("render_only", [False, True])
def test_other_block_errors_still_fail(status, code, message, render_only):
    fake = _basic_tree()
    block = _rich_text_block("bad", "ai_block", "", has_children=True)
    client = _with_block_response(
        fake, "bad", lambda _: httpx.Response(status, json={"code": code, "message": message})
    )
    with pytest.raises(NotionAPIError) as raised:
        if render_only:
            notion_module._render_blocks_list(client, [block])
        else:
            notion_module._collect_nested_children(client, [block], {})
    assert raised.value.status_code == status
    assert raised.value.code == code
    assert raised.value.api_message == message


@pytest.mark.parametrize("payload", [[], None, "not json"])
def test_unstructured_error_response_preserves_api_error(payload):
    fake = _basic_tree()
    response = (
        httpx.Response(400, text=payload)
        if isinstance(payload, str)
        else httpx.Response(400, json=payload)
    )
    client = _with_block_response(fake, "bad", lambda _: response)
    with pytest.raises(NotionAPIError) as raised:
        notion_module._list_block_children(client, "bad", block_type="ai_block")
    assert raised.value.status_code == 400
    assert raised.value.code is None


@pytest.mark.parametrize("first_results", [[], [_rich_text_block("first", "paragraph", "keep")]])
def test_unsupported_error_after_first_page_is_not_swallowed(first_results):
    fake = _basic_tree()

    def response(request):
        if "start_cursor" in request.url.params:
            return _unsupported_response("ai_block")
        return httpx.Response(
            200, json={"results": first_results, "has_more": True, "next_cursor": "next"}
        )

    client = _with_block_response(fake, "bad", response)
    with pytest.raises(NotionAPIError):
        notion_module._list_block_children(client, "bad", block_type="ai_block")


def _child_page_block(page_id):
    return {
        "id": page_id,
        "type": "child_page",
        "has_children": False,
        "child_page": {"title": page_id},
    }


def _add_page(fake, page_id, parent_id, blocks=()):
    fake.pages[page_id] = _page_object(
        page_id, page_id, parent={"type": "page_id", "page_id": parent_id}
    )
    fake.blocks[page_id] = list(blocks)


def _unsupported_client(fake):
    return _with_block_response(fake, "bad", lambda _: _unsupported_response("ai_block"))


def _sync(client, previous, stats=None):
    state = {}
    stats = {} if stats is None else stats
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, previous, state, stats))
    return rows, state, stats


@pytest.mark.parametrize("legacy_state", [False, True])
def test_incomplete_discovery_withholds_deletions_and_still_advances(legacy_state, caplog):
    fake = _basic_tree()
    _, state, _ = _sync(_client(fake), {})
    previous = state["pages"]
    if legacy_state:
        for page in previous.values():
            page.pop("ancestors")
    child_before = dict(previous[CHILD_PAGE_ID])
    fake.blocks[ROOT_PAGE_ID] = [_rich_text_block("bad", "ai_block", "", has_children=True)]
    with caplog.at_level("WARNING"):
        rows, state, stats = _sync(_unsupported_client(fake), previous)
    assert not any(row["_deleted"] for row in rows)
    assert [row["id"] for row in rows] == [ROOT_PAGE_ID]  # the sync goes on and advances
    assert state["pages"][CHILD_PAGE_ID] == child_before
    assert state["pages"][ROOT_PAGE_ID]["incomplete_content"] is True
    assert (stats["deleted"], stats["deletions_withheld"], stats["pages_incomplete"]) == (0, 1, 1)
    assert any(f"page {ROOT_PAGE_ID} is stored without" in m for m in caplog.messages)
    assert any("keeping 1 page(s)" in m and CHILD_PAGE_ID in m for m in caplog.messages)

    # Once the block reads completely, the page that is really gone is forgotten.
    fake.blocks[ROOT_PAGE_ID] = [_rich_text_block("b1", "paragraph", "hello root")]
    rows, state, stats = _sync(_client(fake), state["pages"])
    assert {row["id"] for row in rows if row["_deleted"]} == {CHILD_PAGE_ID}
    assert CHILD_PAGE_ID not in state["pages"]
    assert stats["deletions_withheld"] == 0


def test_a_withheld_page_withholds_everything_below_it():
    fake = _basic_tree()
    _add_page(fake, "page-grand", CHILD_PAGE_ID)
    fake.blocks[CHILD_PAGE_ID].append(_child_page_block("page-grand"))
    _, state, _ = _sync(_client(fake), {})
    assert state["pages"]["page-grand"]["ancestors"][0]["id"] == CHILD_PAGE_ID
    fake.blocks[ROOT_PAGE_ID] = [_rich_text_block("bad", "ai_block", "", has_children=True)]
    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])
    assert not any(row["_deleted"] for row in rows)
    assert {CHILD_PAGE_ID, "page-grand"} <= set(state["pages"])
    assert stats["deletions_withheld"] == 2


def test_only_pages_below_the_incomplete_page_are_withheld():
    fake = _basic_tree()
    _add_page(fake, "page-sibling", ROOT_PAGE_ID)
    _add_page(fake, "page-gone", "page-sibling")
    fake.blocks[ROOT_PAGE_ID].append(_child_page_block("page-sibling"))
    fake.blocks["page-sibling"].append(_child_page_block("page-gone"))
    _, state, _ = _sync(_client(fake), {})
    # The child page now holds the unsupported block; a page under the readable sibling is
    # really deleted, and the same root must not make that ambiguous.
    fake.blocks[CHILD_PAGE_ID] = [_rich_text_block("bad", "ai_block", "", has_children=True)]
    fake.blocks["page-sibling"] = []
    fake.pages.pop("page-gone")
    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])
    assert {row["id"] for row in rows if row["_deleted"]} == {"page-gone"}
    assert "page-gone" not in state["pages"]
    assert stats["deletions_withheld"] == 0


def test_a_blocked_page_is_not_rendered_again_until_it_reads_completely():
    fake = _basic_tree()
    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("bad", "ai_block", "", has_children=True))
    client = _unsupported_client(fake)
    _, state, _ = _sync(client, {})
    for _ in range(2):
        rows, state, stats = _sync(client, state["pages"])
        assert rows == []
        assert (stats["pages_changed"], stats["pages_incomplete"]) == (0, 1)
    fake.blocks["bad"] = [_rich_text_block("ok", "paragraph", "now readable")]
    rows, state, _ = _sync(_client(fake), state["pages"])
    assert [row["id"] for row in rows] == [ROOT_PAGE_ID]
    assert "incomplete_content" not in state["pages"][ROOT_PAGE_ID]


def test_a_page_blocked_only_inside_a_synced_copy_is_not_rendered_again():
    """Discovery does not expand a synced copy, so the blocked block inside it is first met
    while rendering. Marking the page then would make the next run's comparison differ from
    the stored state for as long as the block stays blocked."""
    fake = _basic_tree()
    fake.blocks[ROOT_PAGE_ID].append(
        {
            "id": "copy",
            "type": "synced_block",
            "has_children": True,
            "synced_block": {"synced_from": {"block_id": "original"}},
        }
    )
    fake.blocks["copy"] = [_rich_text_block("bad", "ai_block", "own text", has_children=True)]
    client = _unsupported_client(fake)
    rows, state, _ = _sync(client, {})
    assert "own text" in next(r["content"] for r in rows if r["id"] == ROOT_PAGE_ID)
    for _ in range(2):
        rows, state, stats = _sync(client, state["pages"])
        assert rows == []
        assert stats["pages_changed"] == 0


def test_a_page_that_turns_incomplete_is_rendered_in_the_same_run():
    fake = _basic_tree()
    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("toggle", "toggle", "t", has_children=True))
    fake.blocks["toggle"] = [_rich_text_block("secret", "paragraph", "secret text")]
    rows, state, _ = _sync(_client(fake), {})
    assert "secret text" in next(r["content"] for r in rows if r["id"] == ROOT_PAGE_ID)
    # Same last_edited_time: only the API's willingness to list the toggle changed.
    client = _with_block_response(fake, "toggle", lambda _: _unsupported_response("toggle"))
    rows, state, _ = _sync(client, state["pages"])
    content = next(r["content"] for r in rows if r["id"] == ROOT_PAGE_ID)
    assert "secret text" not in content
    assert state["pages"][ROOT_PAGE_ID]["incomplete_content"] is True


def _listed_as_unsupported(block_id, block_type):
    """A block the way Notion lists a type its API does not support."""
    return {
        "id": block_id,
        "type": "unsupported",
        "has_children": True,
        "unsupported": {"block_type": block_type},
    }


@pytest.mark.parametrize("block_type", _UNSUPPORTED_TYPES)
@pytest.mark.parametrize("for_bot_type", [False, True])
def test_a_block_listed_as_unsupported_is_skipped_by_its_own_type(block_type, for_bot_type, caplog):
    """Notion's error names the block's own type, not the "unsupported" it is listed as."""
    fake = _basic_tree()
    fake.blocks[ROOT_PAGE_ID].extend(
        [
            _rich_text_block("before", "paragraph", "before"),
            _listed_as_unsupported("unsupported", block_type),
            _rich_text_block("after", "paragraph", "after"),
        ]
    )
    client = _with_block_response(
        fake, "unsupported", lambda _: _unsupported_response(block_type, for_bot_type)
    )
    state = {}
    with caplog.at_level("WARNING"):
        rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    content = next(row["content"] for row in rows if row["id"] == ROOT_PAGE_ID)
    assert "before" in content and "after" in content
    assert state["pages"][ROOT_PAGE_ID]["incomplete_content"] is True
    skipped = f"skipping unavailable children of block unsupported (type {block_type})"
    assert sum(skipped in message for message in caplog.messages) == 1


def test_a_block_listed_as_unsupported_without_its_type_still_fails():
    fake = _basic_tree()
    block = _listed_as_unsupported("unsupported", "ai_block")
    block["unsupported"] = {}
    fake.blocks[ROOT_PAGE_ID].append(block)
    client = _with_block_response(fake, "unsupported", lambda _: _unsupported_response("ai_block"))
    with pytest.raises(NotionAPIError, match="ai_block is not supported"):
        list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))


@pytest.mark.parametrize("how", ["404", "in_trash", "archived"])
def test_a_child_the_walk_finds_gone_under_an_incomplete_page_is_forgotten(how):
    """The walk itself proved the child gone, so the unreadable block on its parent does not
    make its deletion uncertain; nor that of the page below it."""
    fake = _basic_tree()
    grandchild = "page-grandchild"
    fake.blocks[CHILD_PAGE_ID].append(
        {"id": grandchild, "type": "child_page", "has_children": False, "child_page": {}}
    )
    fake.pages[grandchild] = _page_object(
        grandchild, "Grandchild", parent={"type": "page_id", "page_id": CHILD_PAGE_ID}
    )
    fake.blocks[grandchild] = []
    _, state, _ = _sync(_client(fake), {})
    assert {CHILD_PAGE_ID, grandchild} <= set(state["pages"])

    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("bad", "ai_block", "", has_children=True))
    if how == "404":
        fake.gone.add(CHILD_PAGE_ID)
    else:
        fake.pages[CHILD_PAGE_ID][how] = True
    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])

    assert {row["id"] for row in rows if row["_deleted"]} == {CHILD_PAGE_ID, grandchild}
    assert stats["deletions_withheld"] == 0
    assert state["pages"][ROOT_PAGE_ID]["incomplete_content"] is True


def test_rows_of_a_database_the_walk_finds_gone_under_an_incomplete_page_are_forgotten():
    fake = _tree_with_database()
    _, state, _ = _sync(_client(fake), {})
    assert ROW_PAGE_ID in state["pages"]

    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("bad", "ai_block", "", has_children=True))
    fake.gone.add(DB_BLOCK_ID)
    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])

    assert [row["id"] for row in rows if row["_deleted"]] == [ROW_PAGE_ID]
    assert stats["deletions_withheld"] == 0


def test_a_row_deleted_from_a_queried_data_source_on_an_incomplete_page_is_forgotten():
    """The query reads the data source to the end, so a missing row is gone, whatever
    else on the page holding the database could not be read."""
    fake = _tree_with_database()
    second_row = "row-2"
    fake.pages[second_row] = dict(fake.pages[ROW_PAGE_ID], id=second_row)
    fake.blocks[second_row] = []
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID, second_row]
    _, state, _ = _sync(_client(fake), {})

    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("bad", "ai_block", "", has_children=True))
    fake.data_source_rows[DATA_SOURCE_ID] = [ROW_PAGE_ID]
    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])

    assert [row["id"] for row in rows if row["_deleted"]] == [second_row]
    assert stats["deletions_withheld"] == 0
    assert second_row not in state["pages"]
    assert state["pages"][ROOT_PAGE_ID]["incomplete_content"] is True


def test_a_row_of_a_data_source_hidden_by_an_unsupported_block_is_withheld():
    """A database inside the unreadable block is not reached, so its rows cannot be
    proved gone."""
    fake = _tree_with_database()
    database_block = fake.blocks[ROOT_PAGE_ID].pop()
    fake.blocks[ROOT_PAGE_ID].append(_rich_text_block("bad", "ai_block", "", has_children=True))
    fake.blocks["bad"] = [database_block]
    _, state, _ = _sync(_client(fake), {})
    assert ROW_PAGE_ID in state["pages"]

    rows, state, stats = _sync(_unsupported_client(fake), state["pages"])

    assert not any(row["_deleted"] for row in rows)
    assert stats["deletions_withheld"] == 1
    assert ROW_PAGE_ID in state["pages"]


def test_unsupported_block_does_not_prevent_deletion_under_another_page():
    fake = _basic_tree()
    fake.pages["other"] = _page_object("other", "Other", parent={"type": "workspace"})
    fake.blocks["other"] = []
    state = {}
    roots = [ROOT_PAGE_ID, "other"]
    list(_iter_rows(_client(fake), roots, [], WORKSPACE_ID, {}, state, {}))
    fake.blocks["other"] = [_rich_text_block("bad", "ai_block", "", has_children=True)]
    fake.blocks[ROOT_PAGE_ID] = []
    client = _with_block_response(fake, "bad", lambda _: _unsupported_response("ai_block"))
    rows = list(_iter_rows(client, roots, [], WORKSPACE_ID, state["pages"], {}, {}))
    assert {row["id"] for row in rows if row["_deleted"]} == {CHILD_PAGE_ID}


def test_page_listing_never_uses_unsupported_block_exception():
    fake = _basic_tree()
    client = _with_block_response(fake, ROOT_PAGE_ID, lambda _: _unsupported_response("ai_block"))
    with pytest.raises(NotionAPIError):
        list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, {}, {}))


def test_unsupported_synced_copy_does_not_block_real_child_deletion():
    fake = _basic_tree()
    state = {}
    list(_iter_rows(_client(fake), [ROOT_PAGE_ID], [], WORKSPACE_ID, {}, state, {}))
    fake.blocks[ROOT_PAGE_ID] = [
        {
            "id": "copy",
            "type": "synced_block",
            "has_children": True,
            "synced_block": {"synced_from": {"block_id": "original"}},
        }
    ]
    fake.blocks["copy"] = [_rich_text_block("bad", "ai_block", "", has_children=True)]
    fake.pages[ROOT_PAGE_ID]["last_edited_time"] = "2026-10-29T00:00:00.000Z"
    client = _with_block_response(fake, "bad", lambda _: _unsupported_response("ai_block"))
    rows = list(_iter_rows(client, [ROOT_PAGE_ID], [], WORKSPACE_ID, state["pages"], {}, {}))
    assert {row["id"] for row in rows if row["_deleted"]} == {CHILD_PAGE_ID}


def test_table_listing_is_still_required():
    fake = _basic_tree()
    client = _with_block_response(fake, "table", lambda _: _unsupported_response("table"))
    with pytest.raises(NotionAPIError):
        notion_module._render_blocks_list(client, [{"id": "table", "type": "table", "table": {}}])
