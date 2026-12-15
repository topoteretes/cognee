"""Drift classification (FR-0032): the A-E fixture and its edge cases."""

from cognee.modules.integrations.local_folder.classify import (
    CLASS_CHANGED,
    CLASS_INCOMPLETE,
    CLASS_MISSING,
    CLASS_NEW,
    CLASS_SKIPPED,
    CLASS_UNCHANGED,
    MemberInfo,
    classify,
)


def _by_path(rows):
    return {row.relative_path: row for row in rows}


def test_fixture_a_e_classifies_exactly():
    # Synced from A, B, C, D. On disk: A edited, B deleted, C renamed to C2
    # (identical bytes), D unchanged, E added.
    members = {
        "A.md": MemberInfo("id-a", "hash-a-old", True),
        "B.md": MemberInfo("id-b", "hash-b", True),
        "C.md": MemberInfo("id-c", "hash-c", True),
        "D.md": MemberInfo("id-d", "hash-d", True),
    }
    listed = {
        "A.md": "hash-a-new",
        "C2.md": "hash-c",  # identical bytes under the new name
        "D.md": "hash-d",
        "E.md": "hash-e",
    }

    rows = _by_path(classify(listed, members))

    assert rows["A.md"].file_class == CLASS_CHANGED
    assert rows["A.md"].data_id == "id-a"
    assert rows["B.md"].file_class == CLASS_MISSING
    assert rows["C.md"].file_class == CLASS_MISSING
    assert rows["C2.md"].file_class == CLASS_NEW
    assert rows["C2.md"].data_id is None
    assert rows["D.md"].file_class == CLASS_UNCHANGED
    assert rows["E.md"].file_class == CLASS_NEW


def test_unchanged_but_unprocessed_member_is_incomplete():
    rows = classify(
        {"A.md": "hash-a"},
        {"A.md": MemberInfo("id-a", "hash-a", processed=False)},
    )
    assert rows[0].file_class == CLASS_INCOMPLETE
    assert rows[0].planned_action == "cognify"


def test_byte_identical_copy_is_a_new_row_not_a_takeover():
    rows = _by_path(
        classify(
            {"A.md": "same", "copy.md": "same"},
            {"A.md": MemberInfo("id-a", "same", True)},
        )
    )
    assert rows["A.md"].file_class == CLASS_UNCHANGED
    assert rows["copy.md"].file_class == CLASS_NEW


def test_newly_excluded_member_file_is_missing():
    # The file is no longer listed (exclude/.cogneeignore now matches it).
    rows = classify(
        {},
        {"gone.md": MemberInfo("id-g", "hash-g", True)},
        skipped=[("gone.md", "inline-exclude")],
    )
    by_path = _by_path(rows)
    assert by_path["gone.md"].file_class == CLASS_MISSING


def test_skipped_files_carry_their_reason():
    rows = classify({}, {}, skipped=[("x.pem", "built-in"), ("y.bin", "no-loader")])
    by_path = _by_path(rows)
    assert by_path["x.pem"].file_class == CLASS_SKIPPED
    assert by_path["x.pem"].skip_reason == "built-in"
    assert by_path["y.bin"].skip_reason == "no-loader"


def test_non_member_rows_are_never_an_input():
    # Classification sees only listed files and members: an upload row with a
    # forged source_uri under the root cannot appear here at all.
    rows = classify({"A.md": "h"}, {"A.md": MemberInfo("id-a", "h", True)})
    assert [row.relative_path for row in rows] == ["A.md"]
