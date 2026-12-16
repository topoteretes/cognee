"""Cognee memory provider plugin for Hermes Agent."""

from .provider import CogneeMemoryProvider

__all__ = ["CogneeMemoryProvider", "register", "transform_llm_output"]


def register(ctx) -> None:
    """Register the memory provider and the hook that draws its memory credit."""
    ctx.register_memory_provider(CogneeMemoryProvider())
    register_hook = getattr(ctx, "register_hook", None)
    if callable(register_hook):
        register_hook("transform_llm_output", transform_llm_output)


def transform_llm_output(response_text="", platform="", session_id="", **_kwargs):
    """Draw the answer's ``> Cognee:`` credit for the chat's platform, and append a
    waiting one-time recall note (recall_notice) and telemetry notice (telemetry).
    None: unchanged."""
    from .memory_credit import render_credit
    from .recall_notice import append_pending
    from .telemetry import append_notice

    rendered = render_credit(response_text, platform)
    current = response_text if rendered is None else rendered
    noted = append_pending(current, session_id)
    current = current if noted is None else noted
    told = append_notice(current, session_id)
    if told is not None:
        return told
    return rendered if noted is None else noted
