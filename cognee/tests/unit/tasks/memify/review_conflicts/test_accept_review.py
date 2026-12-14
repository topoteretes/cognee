"""What of the model's answer a review keeps: labels, statuses, drops and partial answers."""

from collections import Counter
from copy import deepcopy

import pytest

from cognee.tasks.memify.review_conflicts import schema
from cognee.tasks.memify.review_conflicts.accept_review import accept_review_response
from cognee.tests.unit.tasks.memify.review_conflicts.review_builders import (
    build_located_in_scope,
    build_prompt,
    existing_conflict,
    fact,
    response,
)


def accept(scope, output):
    prompt = build_prompt(scope, list(scope.entities))
    return accept_review_response(output, scope, prompt)


def move_to_paris(current: list[str], superseded: list[str]) -> schema.ReviewResponse:
    """An answer to Acme's `located_in` lines, with these line labels in each status."""
    conflict = schema.ReportedConflict(
        about="n1",
        attribute="located_in",
        kind="time_varying",
        text="Acme moved from Berlin to Paris.",
        current=current,
        superseded=superseded,
    )
    return schema.ReviewResponse(reviewed=["n1"], conflicts=[conflict])


def test_dated_conflict_uses_relationship_identity_and_preserves_facts(scope):
    before = deepcopy(scope.facts)
    batch = accept(scope, response())
    accepted = batch.accepted_conflicts[0]
    assert accepted.conflict.attribute == "has_ceo"
    assert accepted.conflict.status == "resolved"
    assert accepted.conflict.values == ["alice", "bob"]
    assert accepted.conflict.sources == ["chunk-e1", "chunk-e2"]
    assert accepted.fact_statuses == {"e2": "current", "e1": "superseded"}
    assert batch.scope is scope
    assert scope.facts == before


@pytest.mark.parametrize(
    "case", ["undated", "time_words", "fixed", "restored", "reversed", "mixed"]
)
def test_status_rules(scope, case):
    output = response()
    result = output.conflicts[0]
    expected = "resolved"
    if case in {"undated", "time_words"}:
        for value in scope.facts.values():
            value["effective_date"] = None
            value["sources"][0]["effective_date"] = None
        if case == "undated":
            result.current = result.superseded = []
            result.conflicting = ["r1", "r2"]
            expected = "unresolved"
        else:
            scope.facts["e1"]["properties"]["edge_text"] = "Alice was the former CEO."
    elif case == "fixed":
        result.kind = "fixed"
        expected = "unresolved"
    elif case == "restored":
        scope.facts["e1"]["effective_date"] = "2027-03-01"
        result.current, result.superseded = ["r1"], ["r2"]
    else:
        scope.facts["e1"]["effective_date"] = "2027-03-01"
        expected = "unresolved"
        if case == "mixed":
            scope.facts["e1"]["relationship"] = "led_by"
            result.attribute = "CEO's Office"
    accepted = accept(scope, output).accepted_conflicts[0]
    assert accepted.conflict.status == expected
    if expected == "unresolved":
        assert set(accepted.fact_statuses.values()) == {"conflicting"}
    if case in {"reversed", "mixed"}:
        assert "dates disagree" in accepted.conflict.text
    if case == "mixed":
        assert accepted.conflict.attribute == "ceos office"


@pytest.mark.parametrize(
    "case",
    ["unknown", "overlap", "unrelated", "duplicate", "none_reviewed", "unknown_subject", "empty"],
)
def test_invalid_output_rejects_call(scope, case):
    output = response()
    if case == "unknown":
        output.conflicts[0].current = ["r99"]
    elif case == "overlap":
        output.conflicts[0].current = ["r1"]
    elif case == "unrelated":
        output.conflicts[0].about = "n2"
    elif case == "duplicate":
        output.conflicts.append(output.conflicts[0])
    elif case == "none_reviewed":
        output.reviewed.clear()
    elif case == "unknown_subject":
        output.reviewed[0] = "n99"
    else:
        output.conflicts[0].current = output.conflicts[0].superseded = []
    with pytest.raises(ValueError):
        accept(scope, output)


def test_a_line_status_covers_every_fact_behind_it():
    scope = build_located_in_scope(berlin=300, paris=60)
    prompt = build_prompt(scope, ["acme"])
    berlin, paris = sorted(prompt.fact_labels, key=lambda label: -len(prompt.fact_labels[label]))
    batch = accept_review_response(move_to_paris([paris], [berlin]), scope, prompt)
    statuses = batch.accepted_conflicts[0].fact_statuses
    assert Counter(statuses.values()) == {"current": 60, "superseded": 300}
    current = {
        scope.facts[fact_id]["target"]
        for fact_id, status in statuses.items()
        if status == "current"
    }
    assert current == {"paris"}
    assert batch.shown_fact_ids == set(scope.facts)


@pytest.mark.parametrize("returned", [False, True])
def test_a_value_takes_one_status_across_its_lines(returned):
    scope = build_located_in_scope(berlin=3, paris=2)
    scope.facts["hq"] = fact(
        "hq", "berlin", "2030-01-01", relationship="headquartered_in", text="HQ back in Berlin"
    )
    prompt = build_prompt(scope, ["acme"])
    label_of = {
        (scope.facts[facts[0]]["relationship"], scope.facts[facts[0]]["target"]): label
        for label, facts in prompt.fact_labels.items()
    }
    berlin, paris = label_of["located_in", "berlin"], label_of["located_in", "paris"]
    hq = label_of["headquartered_in", "berlin"]
    if not returned:
        with pytest.raises(ValueError, match="one value two statuses"):
            accept_review_response(move_to_paris([paris, hq], [berlin]), scope, prompt)
        return
    batch = accept_review_response(move_to_paris([berlin, hq], [paris]), scope, prompt)
    statuses = batch.accepted_conflicts[0].fact_statuses
    assert Counter(statuses.values()) == {"current": 4, "superseded": 2}


def test_conflict_about_an_unreviewed_subject_is_not_accepted(scope):
    output = response()
    output.reviewed.remove("n1")
    batch = accept(scope, output)
    assert batch.accepted_conflicts == []
    assert batch.unreviewed_entity_ids == ["acme"]


def test_drop_checks_all_surviving_support_and_replacement_collision(scope):
    conflict_id = existing_conflict(scope)
    output = response()
    output.drop = ["f1"]
    with pytest.raises(ValueError, match="replaced drop"):
        accept(scope, output)
    output.conflicts = []
    assert accept(scope, output).dropped_conflict_ids == [conflict_id]
    prompt = build_prompt(scope, list(scope.entities), leaving_out=["e1"])
    assert accept_review_response(output, scope, prompt).dropped_conflict_ids == []


@pytest.mark.parametrize(
    "forgotten, reviewed, retired",
    [
        (True, ["n1", "n2", "n3"], True),
        (False, ["n1", "n2", "n3"], False),
        (True, ["n2", "n3"], False),
    ],
)
def test_a_user_decision_whose_selected_fact_is_gone_retires_with_its_subjects_review(
    scope, forgotten, reviewed, retired
):
    """A response that leaves the decision out still retires it once its fact is forgotten."""
    conflict_id = existing_conflict(scope)
    scope.conflicts[conflict_id].update(
        resolution_source="user", selected_fact_id="e1", rejected_fact_ids=["e2"]
    )
    if forgotten:
        del scope.facts["e1"]
    batch = accept(scope, schema.ReviewResponse(reviewed=reviewed))
    assert batch.dropped_conflict_ids == ([conflict_id] if retired else [])


@pytest.mark.parametrize("covers, retired", [(["e1"], True), (["e1", "e2"], False)])
def test_an_explanation_retires_with_its_subjects_review_only_when_every_fact_it_covers_is_gone(
    scope, covers, retired
):
    """A response that leaves the explanation out keeps it while one covered fact exists."""
    conflict_id = existing_conflict(scope)
    scope.conflicts[conflict_id].update(
        resolution_source="user", selected_fact_id=None, kept_fact_ids=covers
    )
    del scope.facts["e1"]
    batch = accept(scope, schema.ReviewResponse(reviewed=["n1", "n2", "n3"]))
    assert batch.dropped_conflict_ids == ([conflict_id] if retired else [])


def test_partial_answer_writes_nothing_for_an_unreviewed_subject(scope):
    existing_conflict(scope)
    output = response()
    output.conflicts = []
    output.drop = ["f1"]
    output.reviewed.remove("n1")
    batch = accept(scope, output)
    assert batch.unreviewed_entity_ids == ["acme"]
    assert batch.dropped_conflict_ids == []


def test_pending_subject_header_requests_reconciliation_without_auto_acceptance(scope):
    conflict_id = existing_conflict(scope)
    scope.conflicts[conflict_id]["write_pending"] = True
    assert "Existing [f1] has_ceo (subject; pending write)" in build_prompt(scope, ["acme"]).text
    assert "pending write" not in build_prompt(scope, ["alice"]).text

    # Incomplete evidence still permits omission, and cannot authorize a drop.
    prompt = build_prompt(scope, ["acme"], leaving_out=["e1"])
    output = schema.ReviewResponse(reviewed=["n1"], drop=["f1"])
    batch = accept_review_response(output, scope, prompt)
    assert batch.accepted_conflicts == [] and batch.dropped_conflict_ids == []
    assert scope.conflicts[conflict_id]["write_pending"] is True


def test_acceptance_uses_the_snapshot_sent_to_the_llm(scope):
    sent = build_prompt(scope, list(scope.entities))
    later = build_prompt(scope, list(scope.entities), leaving_out=["e1"])
    assert later.fact_labels != sent.fact_labels
    batch = accept_review_response(response(), scope, sent)
    assert batch.shown_fact_ids == {"e1", "e2"}
    assert batch.accepted_conflicts[0].fact_statuses == {"e2": "current", "e1": "superseded"}


@pytest.mark.parametrize(
    "other, kept",
    [("2015-05-12", True), ("Bristol", False)],
    ids=["two dates compete", "a date beside a place does not"],
)
def test_a_date_competes_only_with_another_date(scope, other, kept):
    # A year alone is no ISO date; the Timestamp type says it is one.
    for name, node_type in (("2014", "Timestamp"), (other, "Timestamp" if kept else "Entity")):
        scope.nodes[name] = {"id": name, "name": name, "type": node_type}
    scope.facts = {
        "e1": fact("e1", "2014", None, relationship="incorporated_at"),
        "e2": fact("e2", other, "2026-01-10", relationship="incorporated_at"),
    }
    # A stored conflict's marks keep both facts in the section whether or not they group.
    existing_conflict(scope)
    output = schema.ReviewResponse(
        reviewed=["n1", "n2", "n3"],
        conflicts=[
            schema.ReportedConflict(
                about="n1",
                attribute="incorporated_at",
                kind="fixed",
                text="Two incorporation dates are recorded.",
                conflicting=["r1", "r2"],
            )
        ],
    )
    batch = accept(scope, output)
    assert [item.conflict.values for item in batch.accepted_conflicts] == (
        [sorted(["2014", other])] if kept else []
    )
