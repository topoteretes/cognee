"""agent_memory reads a blank session_id as no session, like recall and search (CLO-1780)."""

from uuid import uuid4

import pytest

from cognee.exceptions import CogneeValidationError
from cognee.modules.agent_memory.runtime import validate_agent_memory_config


def _config(session_id):
    return validate_agent_memory_config(
        with_memory=True,
        with_session_memory=False,
        save_session_traces=False,
        memory_query_fixed=None,
        memory_query_from_method=None,
        memory_system_prompt=None,
        memory_top_k=5,
        memory_only_context=False,
        session_memory_last_n=5,
        session_id=session_id,
        user=None,
        dataset_name=None,
        session_trace_summary=False,
        persist_session_trace_after=None,
        persist_session_trace_raw_content=False,
        persist_session_trace_node_set_name=None,
    )


@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_a_blank_session_id_is_no_session(session_id):
    assert _config(session_id).session_id is None


def test_a_session_id_keeps_its_value_without_the_surrounding_spaces():
    assert _config(" s1 ").session_id == "s1"


@pytest.mark.parametrize("session_id", [123, uuid4()])
def test_a_session_id_that_is_not_a_string_is_refused(session_id):
    with pytest.raises(CogneeValidationError):
        _config(session_id)
