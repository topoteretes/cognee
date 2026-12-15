"""Unit coverage for the feedback-only predicate shared by the sequential and concurrent
session-turn paths. A feedback-only turn is still retrieved and answered (CLO-1807); the
predicate only decides whether its QA row records graph evidence.
"""

from cognee.infrastructure.session.feedback_models import SessionTurnAnalysis
from cognee.infrastructure.session.session_turn import is_feedback_only_turn


def test_a_turn_with_a_query_to_answer_is_not_feedback_only():
    analysis = SessionTurnAnalysis(
        response_to_user="Sure, on it.",
        query_to_answer="What is the capital of France?",
    )

    assert is_feedback_only_turn(analysis, has_previous_qa=True) is False


def test_a_turn_with_no_analysis_signal_is_not_feedback_only():
    assert is_feedback_only_turn(SessionTurnAnalysis(), has_previous_qa=True) is False


def test_a_turn_with_no_previous_qa_is_not_feedback_only():
    analysis = SessionTurnAnalysis(response_to_user="Thanks!")

    assert is_feedback_only_turn(analysis, has_previous_qa=False) is False


def test_an_acknowledged_message_after_a_previous_qa_is_feedback_only():
    analysis = SessionTurnAnalysis(response_to_user="Glad it helped!")

    assert is_feedback_only_turn(analysis, has_previous_qa=True) is True


def test_a_guidance_update_after_a_previous_qa_is_feedback_only():
    analysis = SessionTurnAnalysis(
        candidate_context_updates=[
            {"section": "rules", "content": "Always cite sources.", "confidence": 0.9}
        ]
    )

    assert is_feedback_only_turn(analysis, has_previous_qa=True) is True
