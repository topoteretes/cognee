"""Single source of truth for each provider's default Instructor mode.

Replaces the ``default_instructor_mode`` class attributes that were previously
duplicated across the individual adapter modules.
"""

import instructor

# The shared LiteLLM client expects provider-neutral modes. Azure inherits OpenAI's mode.
INSTRUCTOR_MODE_TABLE: dict[str, str | instructor.Mode] = {
    "openai": "json_schema_mode",
    "anthropic": instructor.Mode.TOOLS.value,
    "gemini": "json_mode",
    "bedrock": "json_schema_mode",
    "ollama": "json_schema_mode",
    "mistral": instructor.Mode.TOOLS.value,
    "generic": "json_mode",
    "llama_cpp": instructor.Mode.JSON,
}


def get_instructor_mode(provider: str) -> str | instructor.Mode:
    """Return ``provider``'s default instructor mode.

    Raises ``KeyError`` for a provider not in ``INSTRUCTOR_MODE_TABLE`` so a
    missing entry fails loudly at import rather than silently picking a default.
    """
    return INSTRUCTOR_MODE_TABLE[provider]
