import json
from pathlib import Path

import pytest

from cognee.tasks.code_graph.enola import (
    EnolaSnapshotError,
    normalize_relation,
    parse_enola_snapshot,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parse_enola_snapshot_reads_all_valid_facts():
    facts, _receipt = parse_enola_snapshot(FIXTURES_DIR)

    # The fixture has 16 facts and one blank line.
    assert len(facts) == 16
    assert all(isinstance(fact, dict) for fact in facts)
    assert {fact["kind"] for fact in facts} == {
        "module",
        "symbol",
        "route",
        "storage",
        "dependency",
        "service",
    }


@pytest.mark.parametrize("bad_line", ["{not valid json", '["a", "list"]', '"text"'])
def test_parse_enola_snapshot_refuses_a_line_that_is_no_fact(tmp_path, bad_line):
    (tmp_path / "facts.jsonl").write_text(
        '{"kind": "module", "name": "app"}\n\n' + bad_line + '\n{"kind": "module", "name": "b"}\n'
    )

    with pytest.raises(EnolaSnapshotError) as exc_info:
        parse_enola_snapshot(tmp_path)

    assert "Line 3" in exc_info.value.message
    assert str(tmp_path / "facts.jsonl") in exc_info.value.message


def test_parse_enola_snapshot_reads_receipt():
    _facts, receipt = parse_enola_snapshot(FIXTURES_DIR)

    assert receipt is not None
    assert receipt["enola_version"] == "0.4.12"
    assert receipt["format_version"] == 1
    assert receipt["snapshot_id"] == "sha256:abc123def456"


def test_parse_enola_snapshot_missing_receipt_is_not_fatal(tmp_path):
    (tmp_path / "facts.jsonl").write_text('{"kind": "module", "name": "app"}\n')

    facts, receipt = parse_enola_snapshot(tmp_path)

    assert len(facts) == 1
    assert receipt is None


def test_parse_enola_snapshot_missing_facts_raises(tmp_path):
    with pytest.raises(EnolaSnapshotError):
        parse_enola_snapshot(tmp_path)


@pytest.mark.parametrize(
    "relation, expected",
    [
        ({"type": "calls", "target": "helper"}, ("calls", "helper")),
        ({"kind": "imports", "to": "utils"}, ("imports", "utils")),
        ({"rel": "calls", "target_name": "helper"}, ("calls", "helper")),
        ({"relation": "implements", "name": "Storer"}, ("implements", "Storer")),
        ({"foo": "bar"}, None),
        ({"type": "calls"}, None),
        ({"target": "helper"}, None),
        ("not a dict", None),
    ],
)
def test_normalize_relation_tolerates_alternate_key_spellings(relation, expected):
    assert normalize_relation(relation) == expected


def _write_minimal_snapshot(tmp_path, insights):
    (tmp_path / "facts.jsonl").write_text(
        '{"kind": "symbol", "name": "app/db.Database", "file": "app/db.py"}\n'
    )
    (tmp_path / "insights.json").write_text(json.dumps(insights))


def test_parse_enola_snapshot_synthesizes_insight_facts(tmp_path):
    _write_minimal_snapshot(
        tmp_path,
        [
            {
                "title": "Call-graph hotspot: app/db.Database",
                "source": "hotspots",
                "confidence": 0.7,
                "description": "A pinch point.",
                "evidence": [
                    {"symbol": "app/db.Database", "detail": "fan-in 9"},
                    {"detail": "no target here"},
                ],
            }
        ],
    )

    facts, _receipt = parse_enola_snapshot(tmp_path)

    insight_facts = [fact for fact in facts if fact["kind"] == "insight"]
    assert len(insight_facts) == 1
    insight = insight_facts[0]
    assert insight["name"] == "Call-graph hotspot: app/db.Database"
    assert insight["props"]["source"] == "hotspots"
    assert insight["props"]["confidence"] == 0.7
    assert insight["relations"] == [{"kind": "evidences", "target": "app/db.Database"}]


def test_parse_enola_snapshot_tolerates_bad_insights(tmp_path):
    _write_minimal_snapshot(tmp_path, ["not-a-dict", {"no_title": True}])

    facts, _receipt = parse_enola_snapshot(tmp_path)

    assert [fact["kind"] for fact in facts] == ["symbol"]


def test_parse_enola_snapshot_refuses_a_corrupt_insights_file(tmp_path):
    (tmp_path / "facts.jsonl").write_text('{"kind": "module", "name": "app"}\n')
    (tmp_path / "insights.json").write_text("{ not json")

    with pytest.raises(EnolaSnapshotError) as exc_info:
        parse_enola_snapshot(tmp_path)

    assert str(tmp_path / "insights.json") in exc_info.value.message


@pytest.mark.parametrize("content", ["{ not json", "[1, 2]", ""])
def test_parse_enola_snapshot_refuses_a_receipt_it_cannot_read(tmp_path, content):
    (tmp_path / "facts.jsonl").write_text('{"kind": "module", "name": "app"}\n')
    (tmp_path / "receipt.json").write_text(content)

    with pytest.raises(EnolaSnapshotError) as exc_info:
        parse_enola_snapshot(tmp_path)

    assert str(tmp_path / "receipt.json") in exc_info.value.message
