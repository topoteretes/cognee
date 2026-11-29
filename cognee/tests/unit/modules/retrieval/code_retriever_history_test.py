"""The CODE operations that read stored revision records.

``history``, ``revision``, two-revision ``delta`` and ``blame`` over a small
hand-built graph and its ``CodeRevision`` nodes (the pinned binary's answers
are held in ``test_code_graph_history_enola``).
"""

from unittest.mock import AsyncMock, patch

import pytest

from cognee.modules.retrieval.code_history import compose_changes
from cognee.modules.retrieval.code_retriever import (
    CodeRetriever,
    CodeSearchValidationError,
    CodeSeedNotFoundError,
    invalidate_code_graph_snapshot_cache,
)

REPO = "shop"
ORDER, PRICE, OLD_DISCOUNT, DISCOUNT, LEGACY, MODULE = ("0" * 31 + digit for digit in "123456")
REFS = {
    ORDER: [REPO, "symbol", "app/orders.create_order", "app/orders.py"],
    PRICE: [REPO, "symbol", "app/pricing.price", "app/pricing.py"],
    OLD_DISCOUNT: [REPO, "symbol", "app/pricing.discount", "app/pricing.py"],
    DISCOUNT: [REPO, "symbol", "app/discounts.discount", "app/discounts.py"],
    LEGACY: [REPO, "symbol", "app/orders.legacy_total", "app/orders.py"],
    MODULE: [REPO, "module", "app", "app"],
}


@pytest.fixture(autouse=True)
def clear_code_graph_snapshot_cache():
    invalidate_code_graph_snapshot_cache(all_entries=True)
    yield
    invalidate_code_graph_snapshot_cache(all_entries=True)


def _changes(**lists):
    changes = {
        "added": [],
        "removed": [],
        "changed": {},
        "moved": [],
        "edges_added": [],
        "edges_removed": [],
        "findings_added": [],
        "findings_removed": [],
        **lists,
    }
    named = {*changes["added"], *changes["removed"], *changes["changed"]}
    named.update(enola_id for pair in changes["moved"] for enola_id in pair)
    for source, _relation, target in changes["edges_added"] + changes["edges_removed"]:
        named.update((source, target))
    changes["facts"] = {enola_id: REFS[enola_id] for enola_id in sorted(named)}
    return changes


def _revision(number, commit, changes=None, repo=REPO, snapshot=None, **more):
    return (
        f"rev-{repo}-{number}",
        {
            "type": "CodeRevision",
            "name": f"{repo}@{number}",
            "repo": repo,
            "snapshot_id": snapshot or f"sha256:{number}{number}{number}{number}aa",
            "previous_snapshot_id": None if changes is None else "sha256:before",
            "indexed_at": f"2026-01-0{number}T00:00:00+00:00",
            "enola_version": "0.5.4",
            "mapping_version": 3,
            "git_commit": commit,
            "git_ref": "main",
            "git_dirty": False,
            "baseline": changes is None,
            "summary": {"facts": 4} if changes is None else {"facts_added": len(changes["added"])},
            "changes": changes or {},
            **more,
        },
    )


# 1: baseline. 2: discount added. 3: create_order calls it. 4: discount moves
# to another file (a new enola id). 5: legacy_total removed.
REVISIONS = [
    _revision(1, "c1c1c1c1"),
    _revision(
        2,
        "c2c2c2c2",
        _changes(
            added=[OLD_DISCOUNT],
            edges_added=[[OLD_DISCOUNT, "declares", MODULE]],
            findings_added=["Dead code: discount"],
        ),
    ),
    _revision(
        3,
        "c3c3c3c3",
        _changes(
            changed={ORDER: ["body"], OLD_DISCOUNT: ["props"]},
            edges_added=[[ORDER, "calls", OLD_DISCOUNT]],
            findings_removed=["Dead code: discount"],
        ),
    ),
    _revision(
        4,
        "c4c4c4c4",
        _changes(
            moved=[[OLD_DISCOUNT, DISCOUNT]],
            edges_added=[[DISCOUNT, "declares", MODULE], [ORDER, "calls", DISCOUNT]],
            edges_removed=[[OLD_DISCOUNT, "declares", MODULE], [ORDER, "calls", OLD_DISCOUNT]],
        ),
    ),
    _revision(
        5,
        "c5c5c5c5",
        _changes(removed=[LEGACY], edges_removed=[[LEGACY, "declares", MODULE]]),
        enola_version="0.5.5",
    ),
]
OTHER_REPO = [_revision(1, "0r0r0r0r", repo="shop-origin", snapshot="sha256:9999bb")]


def _symbol(enola_id, repo=REPO):
    _repo, kind, name, file_path = REFS[enola_id]
    return (
        f"node-{enola_id[-1]}",
        {
            "type": "CodeSymbol" if kind == "symbol" else "CodeModule",
            "kind": kind,
            "name": name,
            "repo": repo,
            "file_path": file_path,
            "enola_id": enola_id,
            "fact_properties": {},
        },
    )


NODES = [
    ("repo", {"type": "CodeRepository", "name": REPO, "last_snapshot_id": "sha256:5555aa"}),
    ("repo-2", {"type": "CodeRepository", "name": "shop-origin"}),
    *(_symbol(enola_id) for enola_id in (ORDER, PRICE, DISCOUNT, MODULE)),
]
EDGES = [
    ("node-1", "node-2", "calls", {}),
    ("node-1", "node-4", "calls", {}),
    ("node-1", "node-6", "declares", {}),
]


async def _code(revisions=None, **config):
    engine = AsyncMock()
    nodes = [*NODES, *(REVISIONS + OTHER_REPO if revisions is None else revisions)]
    engine.get_filtered_graph_data = AsyncMock(return_value=(nodes, EDGES))
    invalidate_code_graph_snapshot_cache(all_entries=True)
    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        return await CodeRetriever(config=config).get_retrieved_objects("")


def _names(facts):
    return [fact["name"] for fact in facts]


# --- history -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_lists_each_repositorys_revisions_newest_first():
    result = await _code(operation="history")

    assert [entry["repo"] for entry in result["repositories"]] == [REPO, "shop-origin"]
    shop = result["repositories"][0]
    assert (shop["revision_count"], shop["not_shown"]) == (5, 0)
    assert shop["current_snapshot_id"] == "sha256:5555aa"
    assert [item["commit"] for item in shop["revisions"]] == [
        "c5c5c5c5",
        "c4c4c4c4",
        "c3c3c3c3",
        "c2c2c2c2",
        "c1c1c1c1",
    ]
    assert [item["position"] for item in shop["revisions"]] == [0, 1, 2, 3, 4]
    newest, oldest = shop["revisions"][0], shop["revisions"][-1]
    assert (oldest["baseline"], oldest["summary"]) == (True, {"facts": 4})
    assert (newest["ref"], newest["dirty"], newest["indexed_at"]) == (
        "main",
        False,
        "2026-01-05T00:00:00+00:00",
    )
    # The revision indexed by another enola says so; the ones before it do not.
    assert [item["enola_version_changed"] for item in shop["revisions"]] == [True] + [False] * 4


@pytest.mark.asyncio
async def test_an_exact_repo_name_wins_over_the_names_containing_it():
    exact = await _code(operation="history", repo="shop")
    partial = await _code(operation="history", repo="origin")
    part_of_both = await _code(operation="history", repo="sho")

    assert [entry["repo"] for entry in exact["repositories"]] == [REPO]
    assert [entry["repo"] for entry in partial["repositories"]] == ["shop-origin"]
    assert [entry["repo"] for entry in part_of_both["repositories"]] == [REPO, "shop-origin"]


@pytest.mark.asyncio
async def test_a_limit_counts_the_revisions_it_leaves_out():
    shop = (await _code(operation="history", repo=REPO, limit=2))["repositories"][0]

    assert [item["commit"] for item in shop["revisions"]] == ["c5c5c5c5", "c4c4c4c4"]
    assert (shop["revision_count"], shop["not_shown"]) == (5, 3)


# --- revision ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_revision_is_addressed_by_position_snapshot_or_commit():
    latest = await _code(operation="revision", repo=REPO)
    assert latest["revision"]["commit"] == "c5c5c5c5"

    for address in (1, "latest~1", "sha256:4444", "4444aa", "c4c4"):
        result = await _code(operation="revision", repo=REPO, revision=address)
        assert result["revision"]["commit"] == "c4c4c4c4", address

    # A hash is searched in every repository: it names one revision by itself.
    assert (await _code(operation="revision", revision="9999"))["repo"] == "shop-origin"


@pytest.mark.asyncio
async def test_a_revision_lists_everything_it_changed_by_enola_id():
    result = await _code(operation="revision", repo=REPO, revision="c4c4c4c4")

    assert result["facts_moved"] == [
        {
            "from": {
                "id": OLD_DISCOUNT,
                "repo": REPO,
                "kind": "symbol",
                "name": "app/pricing.discount",
                "file": "app/pricing.py",
            },
            "to": {
                "id": DISCOUNT,
                "repo": REPO,
                "kind": "symbol",
                "name": "app/discounts.discount",
                "file": "app/discounts.py",
            },
        }
    ]
    assert (result["facts_added"], result["facts_removed"]) == ([], [])
    assert sorted(
        (edge["source"]["name"], edge["relation"], edge["target"]["name"])
        for edge in result["relations_added"]
    ) == [
        ("app/discounts.discount", "declares", "app"),
        ("app/orders.create_order", "calls", "app/discounts.discount"),
    ]
    assert result["counts"]["relations_removed"] == 2
    assert set(result["not_shown"].values()) == {0}

    cut = await _code(operation="revision", repo=REPO, revision="c4c4c4c4", limit=1)
    assert len(cut["relations_added"]) == 1
    assert (cut["not_shown"]["relations_added"], cut["counts"]["relations_added"]) == (1, 2)

    changed = await _code(operation="revision", repo=REPO, revision=2)
    assert changed["facts_changed"] == [
        {
            "id": ORDER,
            "repo": REPO,
            "kind": "symbol",
            "name": "app/orders.create_order",
            "file": "app/orders.py",
            "changed": ["body"],
        },
        {
            "id": OLD_DISCOUNT,
            "repo": REPO,
            "kind": "symbol",
            "name": "app/pricing.discount",
            "file": "app/pricing.py",
            "changed": ["props"],
        },
    ]
    assert changed["findings_removed"] == ["Dead code: discount"]


@pytest.mark.asyncio
async def test_revision_addresses_that_name_none_or_several_are_errors():
    with pytest.raises(CodeSeedNotFoundError) as missing:
        await _code(operation="revision", repo=REPO, revision="dead")
    assert missing.value.error_code == "not_found"

    with pytest.raises(CodeSeedNotFoundError) as far:
        await _code(operation="revision", repo=REPO, revision=9)
    assert "5 recorded revision(s)" in str(far.value)

    # A position without a repository, in a dataset of two.
    with pytest.raises(CodeSearchValidationError) as no_repo:
        await _code(operation="revision", revision="latest")
    assert no_repo.value.error_param == "repo"

    for bad in ("zz", "abc", 1.5, ["latest"], True):
        with pytest.raises(CodeSearchValidationError):
            await _code(operation="revision", repo=REPO, revision=bad)

    with pytest.raises(CodeSearchValidationError):
        await _code(operation="revision", repo=REPO, limit=0)

    # The tree was indexed twice at one commit (once dirty): the commit names both.
    twice = [*REVISIONS, _revision(6, "c5c5c5c5", _changes(added=[PRICE]))]
    with pytest.raises(CodeSeedNotFoundError) as ambiguous:
        await _code(twice, operation="revision", repo=REPO, revision="c5c5")
    assert ambiguous.value.error_code == "ambiguous"
    assert "position=0" in str(ambiguous.value) and "position=1" in str(ambiguous.value)


# --- delta ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_delta_without_revisions_is_the_last_loads_record():
    result = await _code(operation="delta")

    assert set(result) == {"operation", "repositories"}
    assert [entry["repo"] for entry in result["repositories"]] == [REPO, "shop-origin"]
    # As before, its repo is a substring: "shop" is also "shop-origin".
    assert len((await _code(operation="delta", repo="shop"))["repositories"]) == 2


@pytest.mark.asyncio
async def test_delta_between_two_revisions_is_the_net_of_the_records_between():
    result = await _code(
        operation="delta", repo=REPO, from_revision="c2c2c2c2", to_revision="latest"
    )

    assert (result["from"]["commit"], result["to"]["commit"]) == ("c2c2c2c2", "c5c5c5c5")
    assert [item["commit"] for item in result["revisions"]] == ["c5c5c5c5", "c4c4c4c4", "c3c3c3c3"]
    assert _names(result["facts_removed"]) == ["app/orders.legacy_total"]
    assert [(fact["name"], fact["changed"]) for fact in result["facts_changed"]] == [
        ("app/orders.create_order", ["body"])
    ]
    assert [(move["from"]["name"], move["to"]["name"]) for move in result["facts_moved"]] == [
        ("app/pricing.discount", "app/discounts.discount")
    ]
    relations = sorted(
        (edge["source"]["name"], edge["relation"], edge["target"]["name"])
        for edge in result["relations_added"]
    )
    # The call added at c3 and re-pointed at c4 is one added relation, to where it points now.
    assert relations == [
        ("app/discounts.discount", "declares", "app"),
        ("app/orders.create_order", "calls", "app/discounts.discount"),
    ]
    assert result["findings_removed"] == ["Dead code: discount"]


@pytest.mark.asyncio
async def test_delta_sides_default_to_the_oldest_and_the_latest():
    since_first = await _code(operation="delta", repo=REPO, to_revision="c3c3c3c3")
    to_latest = await _code(operation="delta", repo=REPO, from_revision="latest~1")
    nothing = await _code(operation="delta", repo=REPO, from_revision=0, to_revision=0)

    assert (since_first["from"]["commit"], since_first["to"]["commit"]) == ("c1c1c1c1", "c3c3c3c3")
    assert _names(since_first["facts_added"]) == ["app/pricing.discount"]
    # Added at c2 and resolved at c3: no finding either way.
    assert (since_first["findings_added"], since_first["findings_removed"]) == ([], [])
    assert (to_latest["from"]["commit"], to_latest["to"]["commit"]) == ("c4c4c4c4", "c5c5c5c5")
    assert (nothing["revisions"], set(nothing["counts"].values())) == ([], {0})


@pytest.mark.asyncio
async def test_delta_refuses_a_reversed_range_and_one_across_an_unrecorded_change():
    with pytest.raises(CodeSearchValidationError) as reversed_range:
        await _code(operation="delta", repo=REPO, from_revision=0, to_revision=2)
    assert "newer" in str(reversed_range.value)

    interrupted = [*REVISIONS, _revision(6, "c6c6c6c6"), _revision(7, "c7c7c7c7", _changes())]
    with pytest.raises(CodeSearchValidationError) as unrecorded:
        await _code(interrupted, operation="delta", repo=REPO, from_revision="c5c5c5c5")
    assert unrecorded.value.error_code == "not_itemized"
    after = await _code(interrupted, operation="delta", repo=REPO, from_revision="c6c6c6c6")
    assert after["to"]["commit"] == "c7c7c7c7"


def test_composition_cancels_what_came_and_went():
    def record(**lists):
        return {"changes": _changes(**lists)}

    added_then_removed = compose_changes([record(added=[PRICE]), record(removed=[PRICE])])
    restored = compose_changes([record(removed=[PRICE]), record(added=[PRICE])])
    changed_then_removed = compose_changes(
        [record(changed={PRICE: ["body"]}), record(removed=[PRICE])]
    )
    added_then_moved = compose_changes(
        [record(added=[OLD_DISCOUNT]), record(moved=[[OLD_DISCOUNT, DISCOUNT]])]
    )
    moved_then_removed = compose_changes(
        [record(moved=[[OLD_DISCOUNT, DISCOUNT]]), record(removed=[DISCOUNT])]
    )
    moved_twice = compose_changes(
        [record(moved=[[OLD_DISCOUNT, DISCOUNT]]), record(moved=[[DISCOUNT, LEGACY]])]
    )

    assert (added_then_removed["added"], added_then_removed["removed"]) == ([], [])
    assert restored["changed"] == {PRICE: ["restored"]}
    assert (changed_then_removed["removed"], changed_then_removed["changed"]) == ([PRICE], {})
    assert (added_then_moved["added"], added_then_moved["moved"]) == ([DISCOUNT], [])
    assert (moved_then_removed["removed"], moved_then_removed["moved"]) == ([OLD_DISCOUNT], [])
    assert moved_twice["moved"] == [[OLD_DISCOUNT, LEGACY]]


# --- blame ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_blame_follows_a_moved_symbol_to_the_revision_that_introduced_it():
    for arguments in (
        {"name": "discount"},
        {"id": DISCOUNT},
        {"id": OLD_DISCOUNT},
        {"id": "node-4"},
        {"stamp": {"id": DISCOUNT, "name": "app/discounts.discount", "body_hash": "x"}},
        {"name": "discount", "file": "app/discounts.py"},
    ):
        result = await _code(operation="blame", **arguments)

        assert result["subject_kind"] == "symbol"
        (blame,) = result["results"]
        assert blame["subject"]["name"] == "app/discounts.discount", arguments
        assert blame["ids"] == [OLD_DISCOUNT, DISCOUNT]
        assert blame["present"] is True
        assert blame["introduced"]["commit"] == "c2c2c2c2"
        assert (blame["known_since"], blame["removed"]) == (None, None)
        assert (blame["last_changed"]["commit"], blame["last_changed"]["changed"]) == (
            "c3c3c3c3",
            ["props"],
        )
        (move,) = blame["moves"]
        assert (move["revision"]["commit"], move["from"]["file"], move["to"]["file"]) == (
            "c4c4c4c4",
            "app/pricing.py",
            "app/discounts.py",
        )
        assert [event["event"] for event in blame["events"]] == ["added", "changed", "moved"]


@pytest.mark.asyncio
async def test_blame_never_invents_an_origin_older_than_the_records():
    (price,) = (await _code(operation="blame", name="app/pricing.price"))["results"]

    assert (price["introduced"], price["present"], price["events"]) == (None, True, [])
    assert price["known_since"]["commit"] == "c1c1c1c1"
    assert price["message"] == "present since the first recorded revision"

    # No baseline at all (indexed before revisions were kept): older than every record.
    (unknown,) = (await _code(REVISIONS[1:], operation="blame", name="app/pricing.price"))[
        "results"
    ]
    assert (unknown["introduced"], unknown["known_since"]) == (None, None)
    assert unknown["message"] == "present since before the first recorded revision"

    # A change list lost to an interrupted index: present since that revision, no more.
    interrupted = [*REVISIONS, _revision(6, "c6c6c6c6")]
    (later,) = (await _code(interrupted, operation="blame", name="app/pricing.price"))["results"]
    assert later["known_since"]["commit"] == "c6c6c6c6"
    assert "change list was not recorded" in later["message"]


@pytest.mark.asyncio
async def test_blame_names_the_revision_that_removed_something_gone():
    (legacy,) = (await _code(operation="blame", name="legacy_total"))["results"]

    assert legacy["present"] is False
    assert legacy["subject"]["name"] == "app/orders.legacy_total"
    assert legacy["removed"]["commit"] == "c5c5c5c5"
    assert (legacy["introduced"], legacy["known_since"]["commit"]) == (None, "c1c1c1c1")
    assert legacy["message"] == (
        "present since the first recorded revision; removed in a recorded revision"
    )


@pytest.mark.asyncio
async def test_blame_of_a_relation_follows_its_ends():
    result = await _code(
        operation="blame", source="create_order", target="discount", relation="calls"
    )

    assert result["subject_kind"] == "relation"
    (blame,) = result["results"]
    assert blame["subject"]["source"]["name"] == "app/orders.create_order"
    assert blame["subject"]["target"]["name"] == "app/discounts.discount"
    assert (blame["present"], blame["introduced"]["commit"], blame["removed"]) == (
        True,
        "c3c3c3c3",
        None,
    )
    # The move re-pointed the call: an event, not a removal and a second origin.
    assert [(event["event"], event["revision"]["commit"]) for event in blame["events"]] == [
        ("added", "c3c3c3c3"),
        ("moved", "c4c4c4c4"),
    ]

    (older,) = (await _code(operation="blame", source="create_order", target={"id": PRICE}))[
        "results"
    ]
    assert (older["subject"]["relation"], older["present"], older["introduced"]) == (
        "calls",
        True,
        None,
    )
    assert older["message"] == "present since the first recorded revision"

    (gone,) = (await _code(operation="blame", source="legacy_total", target="app"))["results"]
    assert (gone["subject"]["relation"], gone["present"]) == ("declares", False)
    assert gone["removed"]["commit"] == "c5c5c5c5"


@pytest.mark.asyncio
async def test_blame_rejects_what_it_cannot_resolve():
    with pytest.raises(CodeSearchValidationError):
        await _code(operation="blame")
    with pytest.raises(CodeSearchValidationError) as half:
        await _code(operation="blame", source="create_order")
    assert half.value.error_param == "target"
    with pytest.raises(CodeSeedNotFoundError):
        await _code(operation="blame", name="nothing_like_this")
    with pytest.raises(CodeSeedNotFoundError):
        await _code(operation="blame", id="f" * 32)
    with pytest.raises(CodeSeedNotFoundError):
        await _code(operation="blame", source="price", target="discount")
    with pytest.raises(CodeSearchValidationError):
        await _code(operation="blame", name=["discount"])
    with pytest.raises(CodeSearchValidationError):
        await _code(operation="blame", stamp={"file": "app/x.py"})


# --- the operations are listed ----------------------------------------------------------


@pytest.mark.asyncio
async def test_capabilities_lists_the_history_operations_and_they_draw_no_diagram():
    operations = (await _code(operation="capabilities"))["operations"]

    assert {"history", "revision", "blame", "delta"} <= set(operations)
    for operation in ("history", "revision", "blame"):
        with pytest.raises(CodeSearchValidationError):
            CodeRetriever(config={"operation": operation, "diagram": "mermaid"})


@pytest.mark.asyncio
async def test_a_dataset_without_revisions_has_an_empty_history():
    assert await _code([], operation="history") == {"operation": "history", "repositories": []}
    with pytest.raises(CodeSeedNotFoundError):
        await _code([], operation="revision")


@pytest.mark.asyncio
async def test_only_the_history_operations_read_the_revision_records():
    """The records grow with every index: an operation that does not read them never loads them."""
    engine = AsyncMock()
    engine.get_filtered_graph_data = AsyncMock(return_value=([*NODES, *REVISIONS], EDGES))

    def requested_types():
        return [call.args[0][0]["type"] for call in engine.get_filtered_graph_data.await_args_list]

    with patch(
        "cognee.modules.retrieval.code_retriever.get_graph_engine",
        AsyncMock(return_value=engine),
    ):
        for operation in ("delta", "capabilities", "query_facts"):
            await CodeRetriever(config={"operation": operation}).get_retrieved_objects("")
        assert len(requested_types()) == 1
        assert "CodeRevision" not in requested_types()[0]

        # Read by the first operation that needs them, then kept with the graph.
        for config in (
            {"operation": "history"},
            {"operation": "blame", "name": "discount"},
            {"operation": "delta", "to_revision": "latest"},
        ):
            await CodeRetriever(config=config).get_retrieved_objects("")
        assert requested_types()[1:] == [["CodeRevision"]]
