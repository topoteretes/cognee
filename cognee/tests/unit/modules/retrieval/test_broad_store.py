"""BROAD's record store: documents as SQLite tables, queried read-only (SDK-324)."""

import json
import sqlite3

import pytest

from cognee.modules.retrieval.broad_store import (
    BroadQueryError,
    RecordStore,
    _column_type,
    _number,
    norm,
    parse_dlt_row,
    parse_records,
    shape_of,
)


def _csv(rows: int = 12) -> str:
    return "\n".join(["name,team,goals"] + [f"P{i},{'AB'[i % 2]},{i}" for i in range(rows)])


@pytest.fixture
def store():
    records = RecordStore()
    yield records
    records.close()


@pytest.mark.parametrize("provider", ["sqlite", "postgres"])
def test_record_stores_are_private_in_memory_and_discarded_on_close(monkeypatch, provider):
    monkeypatch.setenv("DB_PROVIDER", provider)
    first, second = RecordStore(), RecordStore()
    try:
        assert first.connection.execute("PRAGMA database_list").fetchall() == [(0, "main", "")]
        assert first.connection.execute("PRAGMA temp_store").fetchone() == (2,)
        first.add_document("private.txt", "Only the first search can see this.")
        assert first.run("SELECT COUNT(*) FROM lines")[1] == [(1,)]
        assert second.run("SELECT COUNT(*) FROM lines")[1] == [(0,)]
    finally:
        first.close()
        second.close()

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        first.connection.execute("SELECT 1")


def test_delimited_json_markdown_and_mail_documents_are_records():
    markdown = "| name | goals |\n|---|---|\n" + "\n".join(f"| P{i} | {i} |" for i in range(12))
    mail = "".join(
        f"From a@x {i}\nFrom: Ann <a@x.org>\nSubject: s{i}\n\nbody {i}\n\n" for i in range(3)
    )

    assert parse_records("t", _csv()).columns == ["name", "team", "goals"]
    assert parse_records("m", markdown).columns == ["name", "goals"]
    assert len(parse_records("j", json.dumps([{"a": 1}, {"a": 2, "b": {"c": 3}}])).rows) == 2
    assert parse_records("e", mail).columns[:2] == ["from_name", "from_address"]
    assert parse_records("p", "A story.\nIt has lines, some with commas.\n" * 5) is None


def test_a_dotted_key_and_a_nested_key_do_not_overwrite_each_other(store):
    # {"a.b": ..., "a": {"b": ...}} flattened both to column "a.b", so one
    # value silently replaced the other in every row.
    records = [
        {"a.b": "literal", "a": {"b": "nested"}},
        {"a.b": "literal2", "a": {"b": "nested2"}},
    ]
    table = parse_records("j", json.dumps(records))
    assert table.columns == ["a\\.b", "a.b"]
    assert table.rows == [["literal", "nested"], ["literal2", "nested2"]]

    store.add_document("j.json", json.dumps(records))
    assert store.run('SELECT a_b, a_b_2 FROM "j" ORDER BY a_b')[1] == [
        ("literal", "nested"),
        ("literal2", "nested2"),
    ]


def test_numbers_keep_ids_and_european_decimals_as_text():
    assert (_number("1,234"), _number("7"), _number("2.5")) == (1234, 7, 2.5)
    assert _number("00123") is None and _number("12,34") is None and _number("nan") is None
    assert _number("1234567890123456789") == 1234567890123456789
    assert _number("9007199254740993") == 9007199254740993
    assert _number("-9223372036854775808") == -9223372036854775808
    assert _number("9223372036854775808") is None
    assert _number("9" * 400) is None


def test_sixty_four_bit_ids_stay_distinct_in_sql(store):
    ids = [str(1234567890123456780 + i) for i in range(12)]
    csv_text = "\n".join(["user_id,order_id"] + [f"{uid},9007199254740993" for uid in ids])
    store.add_document("orders.csv", csv_text)

    assert store.run("SELECT COUNT(DISTINCT user_id) FROM orders")[1] == [(12,)]
    assert store.run("SELECT DISTINCT order_id FROM orders")[1] == [(9007199254740993,)]


def test_a_cell_with_thousands_of_digits_loads_as_text(store):
    huge = "9" * 5000
    assert _number(huge) is None

    ids = [str(i) for i in range(60)] + [huge]
    store.add_document("users.csv", "\n".join(["uid,name"] + [f"{uid},Ann" for uid in ids]))

    assert store.run("SELECT COUNT(*), MAX(length(uid)) FROM users")[1] == [(61, 5000)]


def test_integers_beyond_64_bits_make_the_column_text_and_stay_distinct(store):
    ids = [str(i) for i in range(60)] + ["18446744073709551614", "18446744073709551615"]
    store.add_document("users.csv", "\n".join(["uid,name"] + [f"{uid},Ann" for uid in ids]))

    assert store.tables["users"].types[0] == "TEXT"
    assert store.run("SELECT COUNT(DISTINCT uid) FROM users")[1] == [(62,)]


def test_a_dlt_row_gives_its_table_and_fields():
    text = "Table: orders\nRow Data:\n  id: 7\n  customer_id: 3"

    assert parse_dlt_row(text) == ("orders", {"id": "7", "customer_id": "3"})


def test_a_line_shape_masks_names_and_anything_with_a_digit():
    assert shape_of("Ana María scored in the 12th minute.") == (
        "@ scored in the # minute.",
        ["Ana María", "12th"],
    )


def test_tables_are_queried_exactly_and_text_compares_without_case_or_accents(store):
    store.add_document("a.csv", _csv())
    store.add_document("b.csv", _csv())  # same columns: one table
    store.add_document("notes.txt", "Match 1, 7 December\nÉmile scored.\n\nMatch 2\nNobody.")

    assert store.run('SELECT COUNT(*), SUM("goals") FROM "a" WHERE norm("team") = norm(\'a\')')[
        1
    ] == [(12, 60)]
    assert store.run("SELECT COUNT(*) FROM lines WHERE norm(text) LIKE '%emile%'")[1] == [(1,)]
    assert store.run("SELECT block FROM lines WHERE text = 'Nobody.'")[1] == [("Match 2",)]
    assert store.run("SELECT words('The cat, the Cat.', 'cat')")[1] == [(2,)]


def test_the_schema_shows_values_spelled_like_words_of_the_question(store):
    store.add_document(
        "heroes.csv", "\n".join(["hero,publisher"] + [f"H{i},Marvel Comics" for i in range(12)])
    )

    schema = store.describe("How many heroes did marvel publish?")

    assert 'TABLE "heroes" (12 rows' in schema and "'Marvel Comics'" in schema


def test_only_one_read_only_select_runs(store):
    store.add_document("a.csv", _csv())

    for statement in (
        'DROP TABLE "a"',
        "INSERT INTO lines (text) VALUES ('x')",
        "ATTACH 'x.db' AS x",
        "PRAGMA writable_schema = 1",
        "SELECT 1; SELECT 2",
    ):
        with pytest.raises(BroadQueryError):
            store.run(statement)
    assert store.run('SELECT COUNT(*) FROM "a"')[1] == [(12,)]


def test_norm_folds_case_and_accents():
    assert norm("  Ünal  ÖZTÜRK ") == "unal ozturk"


def test_like_and_words_read_the_separators_between_two_words_as_the_same(store):
    store.add_document(
        "notes.txt",
        "A long-term plan.\nA long term plan.\nRead and/or write.\n"
        "Named in snake_case.\nPages 10\u201312.",
    )

    def lines(pattern: str) -> int:
        return store.run(f"SELECT COUNT(*) FROM lines WHERE norm(text) LIKE '{pattern}'")[1][0][0]

    assert lines("%long term plan%") == lines("%long-term plan%") == 2
    assert lines("%and or%") == lines("%snake case%") == lines("%10-12%") == 1
    assert lines("%longterm%") == 0  # the separator may change, not disappear
    assert store.run("SELECT SUM(words(text, 'long term')) FROM lines")[1] == [(2,)]
    assert store.run("SELECT COUNT(*) FROM lines WHERE text NOT LIKE '%long term%'")[1] == [(3,)]


def test_a_separator_that_is_not_between_two_words_stays_itself(store):
    store.add_document(
        "notes.txt",
        "Grade A- in maths.\nGrade A in art.\nDown -5 points.\nUp 5 points.\n"
        "The mayor may stay.\nThe mayor spoke.",
    )

    def found(pattern: str) -> list[tuple]:
        return store.run(f"SELECT text FROM lines WHERE norm(text) LIKE '{pattern}'")[1]

    assert found("grade a-%") == [("Grade A- in maths.",)]
    assert found("%-5%") == [("Down -5 points.",)]
    assert found("% may %") == [("The mayor may stay.",)]  # a space at the edge is a space


def test_like_keeps_its_wildcards_case_folding_and_nulls(store):
    assert store.run(
        "SELECT 'Cat' LIKE 'c_t', 'Cart' LIKE 'c_t', 'CART' LIKE 'c%t', "
        "'a.b' LIKE 'axb', NULL LIKE 'a', 'a' LIKE NULL"
    )[1] == [(1, 0, 1, 0, None, None)]
    # With ESCAPE, SQLite's own LIKE runs: a literal percent sign, compared as written.
    assert store.run("SELECT '50%' LIKE '50!%' ESCAPE '!', '50x' LIKE '50!%' ESCAPE '!'")[1] == [
        (1, 0)
    ]


def test_the_schema_shows_how_a_text_is_laid_out(store):
    book = "CONTENTS\nCHAPTER I\nCHAPTER II\n\nCHAPTER I\nIt was a dark night, the kind that hides everything.\n\nCHAPTER II\nMorning came late."
    store.add_document("book.txt", book)

    schema = store.describe("How many chapters?")

    assert "Start of document 'book.txt':" in schema and "1: CONTENTS" in schema
    assert "Heading-like lines (5 in all" in schema and "line 2 'CHAPTER I'" in schema
    assert "appear more than once (2 different texts): 'CHAPTER I' x2, 'CHAPTER II' x2" in schema


def test_whole_valued_decimals_stay_float_and_real(store):
    value = _number("10.00")
    assert isinstance(value, float) and value == 10.0
    assert _column_type(["10.00", "20.00"]) == "REAL"

    csv_text = "\n".join(
        ["item,price"] + [f"I{i},{'10.00' if i % 2 == 0 else '20.00'}" for i in range(12)]
    )
    store.add_document("prices.csv", csv_text)

    result = store.run("SELECT price / 3 FROM prices WHERE item = 'I0'")[1][0][0]
    assert isinstance(result, float) and result == pytest.approx(10.0 / 3)
