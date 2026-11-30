import pytest
from sqlalchemy.exc import DBAPIError

from cognee.modules.operations.scrub_error import ERROR_MESSAGE_MAX_LENGTH, scrub_error_message


class NotNullViolationError(Exception):
    sqlstate = "23502"


def test_empty_timeout_keeps_its_class():
    assert scrub_error_message(TimeoutError()) == "TimeoutError"


def test_explicit_cause_is_scrubbed():
    error = RuntimeError("Graph edge indexing error")
    error.__cause__ = ConnectionError(
        "postgresql://alice:my-password@db/test password=other-secret"
    )
    message = scrub_error_message(error)
    assert "ConnectionError" in message
    assert "my-password" not in message
    assert "other-secret" not in message


def test_cause_cycle_and_large_message_are_bounded():
    error = RuntimeError("outer")
    cause = RuntimeError("x" * 10000)
    error.__cause__ = cause
    cause.__cause__ = error
    assert len(scrub_error_message(error)) <= ERROR_MESSAGE_MAX_LENGTH


def test_implicit_context_is_not_exposed():
    error = RuntimeError("current failure")
    error.__context__ = RuntimeError("unrelated private data")
    assert scrub_error_message(error) == "current failure"


@pytest.mark.parametrize("wrapped", [False, True])
def test_database_diagnostics_never_include_sql_parameters_or_driver_row_details(wrapped):
    original = NotNullViolationError("DETAIL: Failing row contains Alice Smith and diabetes")
    database_error = DBAPIError(
        "INSERT INTO facts VALUES ('private SQL literal')",
        ("id1", "Alice Smith was diagnosed with diabetes"),
        original,
    )
    database_error.__cause__ = original
    error = database_error
    if wrapped:
        error = RuntimeError("Graph edge indexing error")
        error.__cause__ = database_error
    message = scrub_error_message(error)
    assert "DBAPIError" in message
    assert "NotNullViolationError" in message
    assert "23502" in message
    for private in ("Alice", "diabetes", "id1", "INSERT", "private SQL literal", "DETAIL"):
        assert private not in message


def test_direct_postgres_error_omits_failing_row():
    error = NotNullViolationError("DETAIL: Failing row contains private document text")
    assert scrub_error_message(error) == "NotNullViolationError SQLSTATE 23502"
