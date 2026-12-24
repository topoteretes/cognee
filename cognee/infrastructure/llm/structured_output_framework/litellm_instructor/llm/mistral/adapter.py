import logging
from typing import Any

import instructor
import litellm
from litellm import JSONSchemaValidationError
from mistralai import Mistral  # ty:ignore[import-not-found]
from pydantic import BaseModel
from tenacity import (
    before_sleep_log,
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
)

from cognee.infrastructure.files.utils.open_data_file import open_data_file
from cognee.infrastructure.llm.config import get_llm_config
from cognee.infrastructure.llm.exceptions import raise_if_budget_exhausted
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

from ..types import TranscriptionReturnType

logger = get_logger()
observe = get_observe()


class MistralAdapter(GenericAPIAdapter):
    """
    Adapter for Mistral AI API, for structured output generation and prompt display.

    Public methods:
    - acreate_structured_output
    - show_prompt
    """

    # Declared False even though GenericAPIAdapter declares True. This class
    # overrides acreate_structured_output without a `response_model is str`
    # branch and defines no acreate_str_output, so a plain-text answer never
    # reaches the parent's streaming door. Inheriting True would promote a
    # sink, announce `stage: generating`, and then emit nothing at all.
    supports_answer_streaming = False

    default_instructor_mode = get_instructor_mode("mistral")

    def __init__(
        self,
        api_key: str,
        model: str,
        max_completion_tokens: int,
        endpoint: str | None = None,
        transcription_model: str | None = None,
        image_transcribe_model: str | None = None,
        instructor_mode: str | None = None,
        llm_args: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            max_completion_tokens=max_completion_tokens,
            name="Mistral",
            endpoint=endpoint,
            transcription_model=transcription_model,
            image_transcribe_model=image_transcribe_model,
            llm_args=llm_args,
        )
        self.llm_args: dict[str, Any] = llm_args or {}

        self.instructor_mode = instructor_mode if instructor_mode else self.default_instructor_mode

        # LiteLLM returns OpenAI-shaped responses. Translate Mistral's legacy modes
        # to the corresponding modes registered for that response format.
        mode = instructor.Mode(self.instructor_mode)
        mode = {
            instructor.Mode.MISTRAL_TOOLS: instructor.Mode.TOOLS,
            instructor.Mode.MISTRAL_STRUCTURED_OUTPUTS: instructor.Mode.JSON_SCHEMA,
        }.get(mode, mode)
        self.aclient = instructor.from_litellm(
            litellm.acompletion,
            async_client=True,
            mode=mode,
            api_key=get_llm_config().llm_api_key,
        )
        self.mistral_client = Mistral(api_key=self.api_key)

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
        Generate a response from the user query.

        Parameters:
        -----------
            - text_input (str): The input text from the user to be processed.
            - system_prompt (str): A prompt that sets the context for the query.
            - response_model (Type[BaseModel]): The model to structure the response according to
              its format.

        Returns:
        --------
            - BaseModel: An instance of BaseModel containing the structured response.
        """
        try:
            merged_kwargs: dict[str, Any] = {**self.llm_args, **kwargs}
            # Send LLM_ENDPOINT to LiteLLM; an api_base from llm_args or kwargs wins.
            endpoint = self.endpoint.strip() if isinstance(self.endpoint, str) else self.endpoint
            if endpoint and merged_kwargs.get("api_base") is None:
                merged_kwargs["api_base"] = endpoint
            try:
                async with llm_rate_limiter_context_manager():
                    # instructor validates the answer against response_model and returns
                    # the parsed model, not the raw completion.
                    return await self.aclient.chat.completions.create(
                        model=self.model,
                        max_retries=2,
                        messages=[
                            {
                                "role": "system",
                                "content": system_prompt,
                            },
                            {
                                "role": "user",
                                "content": f"""Use the given format to extract information
                from the following input: {text_input}""",
                            },
                        ],
                        response_model=response_model,
                        **merged_kwargs,
                    )
            except litellm.exceptions.BadRequestError as e:
                logger.error(f"Bad request error: {e!s}")
                raise ValueError(f"Invalid request: {e!s}")

        except JSONSchemaValidationError as e:
            logger.error(f"Schema validation failed: {e!s}")
            logger.debug(f"Raw response: {e.raw_response}")
            raise ValueError(f"Response failed schema validation: {e!s}")
        except Exception as e:
            # Same detail-carrying message as the other adapters.
            raise_if_budget_exhausted(e)
            raise

    @observe(as_type="transcription")
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(2, 128),
        retry=llm_retry_condition,
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def create_transcript(self, input: str, **kwargs: Any) -> TranscriptionReturnType | None:
        """
        Generate an audio transcript from a user query.

        This method creates a transcript from the specified audio file.
        The audio file is processed and the transcription is retrieved from the API.

        Parameters:
        -----------
            - input: The path to the audio file that needs to be transcribed.

        Returns:
        --------
            The generated transcription of the audio file.
        """
        transcription_model = self.transcription_model
        if self.transcription_model.startswith("mistral"):
            transcription_model = self.transcription_model.split("/")[-1]
        # Normalize Windows ("\") and POSIX ("/") separators before taking the
        # basename; on Windows `input` is a backslash path, so splitting on "/"
        # alone would send the full path as the file name to the API.
        file_name = str(input).replace("\\", "/").split("/")[-1]
        async with open_data_file(input, mode="rb") as f:
            transcription_response = self.mistral_client.audio.transcriptions.complete(
                model=transcription_model,
                file={
                    "content": f,
                    "file_name": file_name,
                },
            )

            return TranscriptionReturnType(transcription_response.text, transcription_response)
