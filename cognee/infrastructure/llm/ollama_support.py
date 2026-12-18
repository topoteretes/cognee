import re

from cognee.shared.logging_utils import get_logger

logger = get_logger("ollama_support")

# Isolated Ollama model support matrix.
# Keep this in step with docs/ollama_models.md.
OLLAMA_MODEL_CLASSIFICATIONS = {
    # Recommended models
    "llama3.1": "recommended",
    "llama3.2": "recommended",
    "llama3.3": "recommended",
    # Problematic models with known limitations
    "mistral": "problematic",
    "phi3": "problematic",
    "phi3.5": "problematic",
    "gemma2": "problematic",
}

# Smallest documented size for each recommended family.
# A smaller explicit tag must not pass as recommended.
RECOMMENDED_MINIMUM_SIZE = {
    "llama3.1": 8.0,
    "llama3.2": 3.0,
    "llama3.3": 70.0,
    "qwen2.5": 14.0,
}

_warned_models = set()


def normalize_model_name(model_name: str) -> str:
    """Normalize provider prefixes and version/parameter tags from the model name."""
    if not model_name:
        return ""
    normalized = model_name.strip().lower()
    # Remove provider prefix (e.g., "ollama/")
    normalized = normalized.removeprefix("ollama/")
    return normalized


def parse_model_size(normalized_name: str) -> float | None:
    """Return the smallest size named in the tag. None when no size is named.

    A mixture tag names total and active sizes. The active size is the
    smaller one and it is the size that matters for extraction quality.
    """
    if ":" not in normalized_name:
        return None
    tag = normalized_name.split(":", 1)[1]
    sizes = [float(value) for value in re.findall(r"(\d+(?:\.\d+)?)\s*b\b", tag)]
    return min(sizes) if sizes else None


def classify_model(normalized_name: str) -> str:
    """Classify normalized model into recommended or problematic or unknown."""
    base_name = normalized_name.split(":")[0]

    minimum = RECOMMENDED_MINIMUM_SIZE.get(base_name)
    if minimum is not None:
        size = parse_model_size(normalized_name)
        if size is not None and size < minimum:
            return "problematic"
        if base_name == "qwen2.5" and size is None:
            return "problematic"
        return "recommended"

    return OLLAMA_MODEL_CLASSIFICATIONS.get(base_name, "unknown")


def emit_warning(classification: str, model_name: str) -> None:
    """Emits an advisory warning once per model name configuration."""
    if model_name in _warned_models:
        return
    _warned_models.add(model_name)

    if classification == "problematic":
        logger.warning(
            f"Model '{model_name}' has known limitations when used for structured graph extraction "
            "(such as schema validation errors or silent drops). Cognee will continue execution, "
            "but we recommend using a validated model (like Llama 3.1 or Llama 3.2). "
            "See docs/ollama_models.md for details."
        )
    elif classification == "unknown":
        logger.warning(
            f"Model '{model_name}' has not been validated for structured graph extraction. "
            "Cognee will continue execution, but extraction quality may vary. "
            "See docs/ollama_models.md for recommended models."
        )


def check_model_support(model_name: str | None) -> None:
    """Check the model name support matrix and emit an advisory warning if necessary."""
    if not model_name:
        return
    normalized = normalize_model_name(model_name)
    classification = classify_model(normalized)
    emit_warning(classification, model_name)
