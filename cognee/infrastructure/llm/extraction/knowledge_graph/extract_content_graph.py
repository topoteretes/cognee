import os
from typing import Any

from pydantic import BaseModel

from cognee.infrastructure.engine import DataPoint
from cognee.infrastructure.llm.config import (
    LLMConfig,
    get_llm_config,
    get_llm_context_config,
    resolve_structured_output_framework,
)
from cognee.infrastructure.llm.exceptions import (
    GraphExtractionReasoningEffortBamlError,
    GraphExtractionReasoningEffortError,
)
from cognee.infrastructure.llm.LLMGateway import LLMGateway
from cognee.infrastructure.llm.prompts import render_prompt
from cognee.modules.engine.utils.temporal_hints import TemporalHints
from cognee.shared.llm_graph_model import (
    content_graph_to_data_point,
    datapoint_model_to_basemodel,
)

# The user message of the default graph prompt: the chunk text, then its temporal hints.
GRAPH_PROMPT_INPUT = "generate_graph_prompt_input.txt"


async def extract_content_graph(
    content: str,
    response_model: type[BaseModel],
    custom_prompt: str | None = None,
    temporal_hints: TemporalHints | None = None,
    **kwargs: Any,
) -> BaseModel:
    """Extract a graph from ``content`` with one structured-output LLM call.

    With the default graph prompt, ``temporal_hints`` (see ``engine/utils/temporal_hints.py``)
    switch on the system prompt's rules for the DATE_HINTS and POSSIBLE_YEAR_CONTEXT blocks,
    and the blocks themselves follow ``content`` in the user message: they are document
    text, which stays out of the system prompt. A ``custom_prompt`` is sent verbatim, and it
    and any other ``GRAPH_PROMPT_PATH`` template get ``content`` alone, with no hints.
    ``GRAPH_EXTRACTION_REASONING_EFFORT`` is sent as ``reasoning_effort`` on this call
    only; a ``reasoning_effort`` kwarg wins. A model litellm will not send it to raises
    ``GraphExtractionReasoningEffortError``, and the ``baml`` framework, which takes no
    per-call arguments, ``GraphExtractionReasoningEffortBamlError``.
    """
    # The context config, as the client uses: it carries LLM_EXTRACTION_MODEL in cognify.
    llm_context_config = get_llm_context_config()
    configured_effort = llm_context_config.graph_extraction_reasoning_effort
    if configured_effort:
        # The global config, as the gateway reads to pick the framework.
        if resolve_structured_output_framework(get_llm_config()) == "baml":
            raise GraphExtractionReasoningEffortBamlError(configured_effort)
        kwargs.setdefault("reasoning_effort", configured_effort)

    text_input = content
    if custom_prompt:
        system_prompt = custom_prompt
    else:
        llm_config = get_llm_config()
        prompt_path = llm_config.graph_prompt_path

        # Check if the prompt path is an absolute path or just a filename
        if os.path.isabs(prompt_path):
            # directory containing the file
            base_directory = os.path.dirname(prompt_path)
            # just the filename itself
            prompt_path = os.path.basename(prompt_path)
        else:
            base_directory = None

        hints = temporal_hints or TemporalHints()
        values = {"date_hints": hints.date_hints, "year_context": hints.year_context}
        system_prompt = render_prompt(prompt_path, values, base_directory=base_directory)
        if _is_default_graph_prompt(llm_config.graph_prompt_path):
            # Document text stays out of the system prompt: the lists follow the chunk.
            text_input = render_prompt(GRAPH_PROMPT_INPUT, {"text": content, **values})

    simplified_response_model = response_model
    if isinstance(response_model, type) and issubclass(response_model, DataPoint):
        simplified_response_model = datapoint_model_to_basemodel(
            response_model, strip_metadata=True
        )

    import litellm  # Lazy, as in llm/utils.py: this module is on the ``import cognee`` path.

    try:
        content_graph = await LLMGateway.acreate_structured_output(
            text_input, system_prompt, simplified_response_model, **kwargs
        )
    except litellm.exceptions.UnsupportedParamsError as error:
        # Only when the setting put it there and it is the parameter refused.
        from_setting = configured_effort and kwargs["reasoning_effort"] == configured_effort
        if not from_setting or "reasoning_effort" not in str(error):
            raise
        raise GraphExtractionReasoningEffortError(
            configured_effort, llm_context_config.llm_model
        ) from error

    if isinstance(response_model, type) and issubclass(response_model, DataPoint):
        return await content_graph_to_data_point(content_graph, response_model)
    return content_graph


def _is_default_graph_prompt(prompt_path: str) -> bool:
    """Whether ``prompt_path`` is cognee's own graph prompt, the only one that uses hints."""
    return prompt_path == LLMConfig.model_fields["graph_prompt_path"].default
