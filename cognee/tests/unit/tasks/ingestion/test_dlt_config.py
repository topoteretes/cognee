"""``dlt_config`` groups the DLT-only options of add()/remember().

The bare keyword spellings stay accepted; the two never merge silently, and
the CSV loader receives the options through its ``preferred_loaders`` entry.
"""

import pytest

pytest.importorskip("dlt")

from cognee.tasks.ingestion.dlt_config import (
    DLT_OPTION_NAMES,
    resolve_dlt_options,
    with_csv_loader_options,
)


def test_nothing_given_is_nothing():
    assert resolve_dlt_options(None, {}) == {}
    assert resolve_dlt_options({}, {"node_set": ["x"]}) == {}


def test_grouped_and_loose_options_combine():
    options = resolve_dlt_options(
        {"temporal_columns": {"orders": ["order_date"]}},
        {"primary_key": "id", "node_set": ["ignored"]},
    )
    assert options == {"temporal_columns": {"orders": ["order_date"]}, "primary_key": "id"}


def test_unknown_key_raises():
    with pytest.raises(ValueError, match="temporal_column"):
        resolve_dlt_options({"temporal_column": {}}, {})


def test_wrong_type_raises():
    with pytest.raises(ValueError, match="max_rows_per_table"):
        resolve_dlt_options({"max_rows_per_table": "many"}, {})


def test_same_option_both_ways_raises():
    with pytest.raises(ValueError, match="primary_key"):
        resolve_dlt_options({"primary_key": "id"}, {"primary_key": "id"})


def test_options_reach_the_csv_loader_entry():
    loaders = with_csv_loader_options(None, {"primary_key": "id"})
    assert loaders == {"dlt_csv_loader": {"primary_key": "id"}}

    loaders = with_csv_loader_options(
        {"dlt_csv_loader": {"write_disposition": "merge"}, "pypdf_loader": {}},
        {"temporal_columns": {}},
    )
    assert loaders == {
        "dlt_csv_loader": {"write_disposition": "merge", "temporal_columns": {}},
        "pypdf_loader": {},
    }


def test_no_options_leave_preferred_loaders_untouched():
    assert with_csv_loader_options(None, {}) is None
    assert with_csv_loader_options({"csv_loader": {}}, {}) == {"csv_loader": {}}


def test_option_also_under_the_loader_entry_raises():
    with pytest.raises(ValueError, match="primary_key"):
        with_csv_loader_options({"dlt_csv_loader": {"primary_key": "a"}}, {"primary_key": "b"})


def test_option_names_are_the_model_fields():
    assert DLT_OPTION_NAMES == {
        "primary_key",
        "write_disposition",
        "query",
        "max_rows_per_table",
        "column_value_columns",
        "temporal_columns",
        "row_text_columns",
        "cursor_columns",
    }


def test_every_column_becomes_value_nodes_by_default(monkeypatch):
    """Rows that share a value meet in one node without any selection being given."""
    from cognee.tasks.ingestion.config import IngestionConfig

    monkeypatch.delenv("DLT_COLUMN_VALUE_COLUMNS", raising=False)
    assert IngestionConfig().dlt_column_value_columns == {"*": ["*"]}


def test_a_rows_text_holds_the_selected_columns_and_none_means_no_text():
    from cognee.tasks.ingestion.dlt_row_data import DltRowData
    from cognee.tasks.ingestion.resolve_dlt_sources import _build_schema_context_text

    row = DltRowData(
        table_name="tickets",
        primary_key_columns=["id"],
        primary_key_value="1",
        row_data={"id": "1", "subject": "Refund", "status": "open"},
        content_hash="h",
        schema_info=[],
        schema_hash="s",
        foreign_keys=[],
        dlt_db_name="db",
        dataset_name="ds",
    )

    everything = "Table: tickets\nRow Data:\n  id: 1\n  subject: Refund\n  status: open"
    assert _build_schema_context_text(row, {"*": ["*"]}) == everything
    assert _build_schema_context_text(row, {"tickets": ["subject"]}) == (
        "Table: tickets\nRow Data:\n  subject: Refund"
    )
    # A table named in the selection gets exactly its list; the wildcard is for the others.
    assert _build_schema_context_text(row, {"tickets": [], "*": ["*"]}) == ""
    assert _build_schema_context_text(row, {}) == ""
