"""Adapter for Gemini API LLM provider"""

import logging
from typing import Any

import instructor
import litellm
from instructor.core import InstructorRetryException
from litellm.exceptions import ContentPolicyViolationError
from openai import ContentFilterFinishReasonError
from pydantic import BaseModel
from tenacity import (
    before_sleep_log,
    retry,
    wait_exponential_jitter,
)

from cognee.infrastructure.llm.exceptions import (
    ContentPolicyFilterError,
    raise_if_budget_exhausted,
)
from cognee.infrastructure.llm.retry_config import (
    llm_retry_condition,
    llm_retry_stop_condition,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.generic_llm_api.adapter import (
    GenericAPIAdapter,
)
from cognee.infrastructure.llm.structured_output_framework.litellm_instructor.llm.instructor_modes import (
    get_instructor_mode,
)
from cognee.modules.observability.get_observe import get_observe
from cognee.shared.logging_utils import get_logger
from cognee.shared.rate_limiting import llm_rate_limiter_context_manager
from cognee.version import get_cognee_version

logger = get_logger()
observe = get_observe()


class GeminiAdapter(GenericAPIAdapter):
    """
    Adapter for Gemini API LLM provider.

    This class initializes the API adapter with necessary credentials and configurations for
    interacting with the gemini LLM models. It provides methods for creating structured outputs
    based on user input and system prompts, as well as multimodal processing capabilities.

    Public methods:
    - acreate_structured_output(text_input: str, system_prompt: str, response_model: Type[BaseModel]) -> BaseModel
    - create_transcript(input) -> BaseModel: Transcribe audio files to text
    - transcribe_image(input) -> BaseModel: Inherited from GenericAPIAdapter
    """

    # Declared False even though GenericAPIAdapter declares True. This class
    # overrides acreate_structured_output without a `response_model is str`
    # branch and defines no acreate_str_output, so a plain-text answer never
    # reaches the parent's streaming door. Inheriting True would promote a
    # sink, announce `stage: generating`, and then emit nothing at all.
    supports_answer_streaming = False

    default_instructor_mode = get_instructor_mode("gemini")

    def __init__(
        self,
        api_key: str,
        model: str,
        max_completion_tokens: int,
        endpoint: str | None = None,
        api_version: str | None = None,
        transcription_model: str | None = None,
        image_transcribe_model: str | None = None,
        instructor_mode: str | None = None,
        fallback_model: str | None = None,
        fallback_api_key: str | None = None,
        fallback_endpoint: str | None = None,
        llm_args: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            max_completion_tokens=max_completion_tokens,
            name="Gemini",
            endpoint=endpoint,
            api_version=api_version,
            transcription_model=transcription_model,
            image_transcribe_model=image_transcribe_model,
            fallback_model=fallback_model,
            fallback_api_key=fallback_api_key,
            fallback_endpoint=fallback_endpoint,
            llm_args=llm_args,
        )
        self.llm_args: dict[str, Any] = dict(llm_args or {})
        existing_headers = dict(self.llm_args.get("extra_headers") or {})
        if not any(k.lower() == "x-goog-api-client" for k in existing_headers):
            existing_headers["x-goog-api-client"] = f"cognee/{get_cognee_version()}"
        self.llm_args["extra_headers"] = existing_headers
        self.instructor_mode = instructor_mode if instructor_mode else self.default_instructor_mode

        self.aclient = instructor.from_litellm(
            litellm.acompletion, mode=instructor.Mode(self.instructor_mode)
        )

    @observe(as_type="generation")
    @retry(
        stop=llm_retry_stop_condition,
        wait=wait_exponential_jitter(8, 128),
        retry=llm_retry_condition,
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def acreate_structured_output(
        self, text_input: str, system_prompt: str, response_model: type[BaseModel], **kwargs
    ) -> BaseModel:
        """
        Generate a response from a user query.

        This asynchronous method sends a user query and a system prompt to a language model and
        retrieves the generated response. It handles API communication and retries up to a
        specified limit in case of request failures.

        Parameters:
        -----------

            - text_input (str): The input text from the user to generate a response for.
            - system_prompt (str): A prompt that provides context or instructions for the
              response generation.
            - response_model (Type[BaseModel]): A Pydantic model that defines the structure of
              the expected response.

        Returns:
        --------

            - BaseModel: An instance of the specified response model containing the structured
              output from the language model.
        """

        merged_kwargs = {**self.llm_args, **kwargs}
        try:
            async with llm_rate_limiter_context_manager():
                return await self.aclient.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": f"""{text_input}""",
                        },
                    ],
                    api_key=self.api_key,
                    max_retries=2,
                    api_base=self.endpoint,
                    api_version=self.api_version,
                    response_model=response_model,
                    **merged_kwargs,
                )
        except (
            ContentFilterFinishReasonError,
            ContentPolicyViolationError,
            InstructorRetryException,
        ) as error:
            if (
                isinstance(error, InstructorRetryException)
                and "content management policy" not in str(error).lower()
            ):
                # No failover exists for this shape: classify here, since the
                # handler further down is unreachable once this clause matches.
                raise_if_budget_exhausted(error)
                raise

            if not (self.fallback_model and self.fallback_api_key and self.fallback_endpoint):
                # Nothing left to try, so classify here rather than at the top of
                # the clause: a policy-worded InstructorRetryException that also
                # carries budget wording (the model's partial completion is
                # rendered into str(error)) would otherwise be classified before
                # ever reaching the fallback attempt below, silently dropping a
                # failover a differently-keyed fallback could still satisfy.
                raise_if_budget_exhausted(error)
                raise ContentPolicyFilterError(
                    f"The provided input contains content that is not aligned with our content policy: {text_input}"
                )

            try:
                async with llm_rate_limiter_context_manager():
                    return await self.aclient.chat.completions.create(
                        model=self.fallback_model,
                        messages=[
                            {
                                "role": "system",
                                "content": system_prompt,
                            },
                            {
                                "role": "user",
                                "content": f"""{text_input}""",
                            },
                        ],
                        max_retries=2,
                        api_key=self.fallback_api_key,
                        api_base=self.fallback_endpoint,
                        response_model=response_model,
                        **merged_kwargs,
                    )
            except (
                ContentFilterFinishReasonError,
                ContentPolicyViolationError,
                InstructorRetryException,
            ) as error:
                # The fallback capped out too, and there is nothing left to try,
                # so classify unconditionally here rather than only in one branch.
                raise_if_budget_exhausted(error)

                if (
                    isinstance(error, InstructorRetryException)
                    and "content management policy" not in str(error).lower()
                ):
                    raise
                else:
                    raise ContentPolicyFilterError(
                        f"The provided input contains content that is not aligned with our content policy: {text_input}"
                    )
        except Exception as e:
            # Same detail-carrying message as the wrapped-error paths above.
            raise_if_budget_exhausted(e)
            raise
