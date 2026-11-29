"""Unit tests for pairing a coding session's traces to its turns (SDK-1335)."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from cognee.infrastructure.session.coding_turns import (
    build_turns,
    group_by_turn,
    owning_turn_index,
    parse_event_time,
    settled_traces,
    turn_symbols,
)


def _row(qa_id, time, prompt_time="", **context):
    return {
        "qa_id": qa_id,
        "question": f"request {qa_id}",
        "answer": f"answer {qa_id}",
        "time": time,
        "prompt_time": prompt_time,
        "context": json.dumps(context) if context else "",
    }


def _trace(trace_id, time=""):
    return SimpleNamespace(trace_id=trace_id, time=time)


T = "2026-11-05T10:{:02d}:00+00:00".format


def test_parse_event_time_reads_aware_naive_and_zulu_and_rejects_the_rest():
    assert parse_event_time("2026-11-05T10:00:00+02:00") == datetime(
        2026, 11, 5, 8, 0, tzinfo=timezone.utc
    )
    assert parse_event_time("2026-11-05T10:00:00") == datetime(2026, 11, 5, 10, tzinfo=timezone.utc)
    assert parse_event_time("2026-11-05T10:00:00Z") == datetime(
        2026, 11, 5, 10, tzinfo=timezone.utc
    )
    assert parse_event_time("") is None and parse_event_time(None) is None
    assert parse_event_time("yesterday") is None


def test_turns_are_in_time_order_and_start_at_their_prompt():
    turns = build_turns(
        [
            _row("q2", T(9), prompt_time=T(6)),
            _row("q1", T(5), prompt_time=T(0), cwd="/repo"),
        ]
    )
    assert [turn.qa_id for turn in turns] == ["q1", "q2"]
    assert turns[0].start == parse_event_time(T(0)) and turns[0].end == parse_event_time(T(5))
    assert turns[0].qa_context == {"cwd": "/repo"}
    assert turns[1].request == "request q2" and turns[1].final_answer == "answer q2"


def test_without_a_prompt_time_a_turn_starts_at_the_previous_answer():
    turns = build_turns([_row("q1", T(5)), _row("q2", T(9))])
    assert turns[0].start is None
    assert turns[1].start == parse_event_time(T(5))


def test_a_trace_belongs_to_the_latest_turn_started_before_it():
    turns = build_turns([_row("q1", T(5), prompt_time=T(0)), _row("q2", T(9), prompt_time=T(6))])
    assert owning_turn_index(turns, _trace("t", T(1))) == 0
    assert owning_turn_index(turns, _trace("t", T(7))) == 1
    # Between the first answer and the next prompt: the first turn's late work.
    assert owning_turn_index(turns, _trace("t", "2026-11-05T10:05:30+00:00")) == 0
    # Before every start: the first turn. No time: the newest turn.
    assert owning_turn_index(turns, _trace("t", "2026-11-04T00:00:00+00:00")) == 0
    assert owning_turn_index(turns, _trace("t")) == 1
    with pytest.raises(ValueError):
        owning_turn_index([], _trace("t", T(1)))


def test_settled_traces_stop_at_the_first_trace_newer_than_the_last_answer():
    turns = build_turns([_row("q1", T(5)), _row("q2", T(9))])
    traces = [_trace("a", T(1)), _trace("b", T(7)), _trace("new", T(10)), _trace("replayed", T(8))]
    assert [trace.trace_id for trace in settled_traces(traces, turns)] == ["a", "b"]
    assert settled_traces(traces, []) == []
    assert [t.trace_id for t in settled_traces([_trace("untimed")], turns)] == ["untimed"]


def test_group_by_turn_keeps_arrival_order_within_a_turn_and_orders_turns():
    turns = build_turns([_row("q1", T(5), prompt_time=T(0)), _row("q2", T(9), prompt_time=T(6))])
    # Arrival order: the second turn's first trace lands before the first turn's last one.
    traces = [_trace("a", T(1)), _trace("c", T(7)), _trace("b", "2026-11-05T10:05:30+00:00")]
    grouped = group_by_turn(traces, turns)
    assert [(turn.qa_id, [t.trace_id for t in turn.traces]) for turn in grouped] == [
        ("q1", ["a", "b"]),
        ("q2", ["c"]),
    ]
    assert group_by_turn([], turns) == []


STAMP = {
    "repo": "shop",
    "file": "inventory/store.py",
    "name": "inventory/store.InventoryStore.total",
    "kind": "method",
    "body_hash": "db8386bb9418",
}


def test_turn_symbols_are_read_from_the_turn_context():
    (turn,) = build_turns([_row("q1", T(5), cwd="/work/shop", symbols=[STAMP])])
    assert turn_symbols(turn.qa_context) == [STAMP]
    # locate's line fields are dropped, a stamp is kept once, a missing hash is None.
    hashless = {key: value for key, value in STAMP.items() if key != "body_hash"}
    located = {**STAMP, "line": 15, "end_line": 16}
    assert turn_symbols({"symbols": [located, STAMP, hashless]}) == [
        STAMP,
        {**hashless, "body_hash": None},
    ]
    assert turn_symbols({}) == [] and turn_symbols({"symbols": []}) == []


def test_turn_symbols_keep_enolas_whole_stamp():
    enola = {
        "id": "2eddd1f2fc60c32664809f508d0f9020",
        "symbol_kind": STAMP["kind"],
        "inner_hash": "b84fa4a0d5efb5f9",
        "decl_hash": "d09415ac9ff217f6",
        "cited_hash": "5981539c7c44cf94",
        "cited_lines": 3,
    }
    full = {**STAMP, **enola}
    # locate's line span is not part of a stamp, and a hash it had none of is no key.
    located = {**full, "line": 4, "end_line": 6, "decl_hash": None}
    assert turn_symbols({"symbols": [full, located, STAMP]}) == [
        full,
        {key: value for key, value in full.items() if key != "decl_hash"},
        # A stamp stored before the new fields existed stays as it was.
        STAMP,
    ]
    for key, value in (
        ("id", 7),
        ("inner_hash", ["x"]),
        ("cited_lines", "3"),
        ("cited_lines", True),
    ):
        assert turn_symbols({"symbols": [{**full, key: value}]}) == []


@pytest.mark.parametrize(
    "value",
    [
        "inventory/store.py",
        {"repo": "shop"},
        [STAMP, "inventory/store.InventoryStore.total"],
        [STAMP, {**STAMP, "name": ""}],
        [{**STAMP, "kind": None}],
        [{key: value for key, value in STAMP.items() if key != "repo"}],
        [{**STAMP, "file": 3}],
        [{**STAMP, "body_hash": 12}],
    ],
)
def test_a_malformed_symbols_value_is_no_stamps(value):
    assert turn_symbols({"cwd": "/work/shop", "symbols": value}) == []
