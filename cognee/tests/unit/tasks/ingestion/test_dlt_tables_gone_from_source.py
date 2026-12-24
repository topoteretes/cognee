"""SDK-2165: which stored tables of a table source the source no longer has.

A load may read part of a source, so a stored table it did not read is kept. Only a
source cognee built from a whole database says which tables there are now.
"""

from types import SimpleNamespace

from cognee.tasks.ingestion.dlt_utils import (
    WHOLE_SOURCE_ATTR,
    tables_gone_from_source,
    whole_source_tables,
)


def test_nothing_is_gone_from_a_source_that_may_be_part_of_one():
    assert tables_gone_from_source({"orders", "notes"}, None) == set()


def test_a_stored_table_the_database_no_longer_has_is_gone():
    assert tables_gone_from_source({"orders", "notes"}, frozenset({"orders"})) == {"notes"}


def test_a_stored_name_may_carry_the_staging_schema():
    stored = {"shop.orders", "shop.notes"}
    assert tables_gone_from_source(stored, frozenset({"orders"})) == {"shop.notes"}


def test_a_table_made_of_a_nested_value_stays_while_its_table_does():
    stored = {"orders", "orders__items", "notes__tags"}
    assert tables_gone_from_source(stored, frozenset({"orders"})) == {"notes__tags"}


def _source(resources: list[str], whole: bool):
    naming = SimpleNamespace(normalize_table_identifier=str.lower)
    source = SimpleNamespace(
        resources=dict.fromkeys(resources), schema=SimpleNamespace(naming=naming)
    )
    if whole:
        setattr(source, WHOLE_SOURCE_ATTR, True)
    return source


def test_only_a_source_built_from_a_whole_database_names_its_tables():
    assert whole_source_tables(_source(["Orders", "Notes"], whole=True)) == {"orders", "notes"}
    assert whole_source_tables(_source(["Orders"], whole=False)) is None
