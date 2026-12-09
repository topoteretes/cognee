import asyncio
import logging
import math
import os

import aiohttp
import aiohttp.http_exceptions
import litellm
import numpy as np
from tenacity import (
    before_sleep_log,
    retry,
    wait_exponential_jitter,
)

from cognee.infrastructure.databases.exceptions import (
    EmbeddingException,
    EmbeddingTimeoutError,
)
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import (
    EmbeddingEngine,
    EmbeddingResult,
)
from cognee.infrastructure.databases.vector.embeddings.input_limit import (
    init_input_limit,
    sane_limit,
)
from cognee.infrastructure.databases.vector.embeddings.retry_config import (
    embedding_retry_condition,
    embedding_retry_stop_condition,
)
from cognee.infrastructure.databases.vector.embeddings.token_windows import embed_in_windows
from cognee.infrastructure.databases.vector.embeddings.utils import (
    count_input_tokens,
    handle_embedding_response,
    sanitize_embedding_text_inputs,
)
from cognee.infrastructure.llm.exceptions import raise_if_budget_exhausted
from cognee.infrastructure.llm.tokenizer.resolver import resolve_embedding_tokenizer
from cognee.modules.observability.get_observe import get_observe
from cognee.shared.logging_utils import get_logger
from cognee.shared.rate_limiting import embedding_rate_limiter_context_manager
from cognee.shared.utils import create_secure_ssl_context

logger = get_logger("OllamaEmbeddingEngine")

observe = get_observe()


class OllamaEmbeddingAPIError(RuntimeError):
    """An error body from the Ollama embedding endpoint, with its HTTP status kept.

    ``status_code`` lets overload detection see a 429 or 503 (Ollama's queue-full
    reply).
    """

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class OllamaEmbeddingCountError(ValueError):
    """A reply with a different number of vectors than texts; final, not retried."""


class OllamaEmbeddingEngine(EmbeddingEngine):
    """
    Implements an embedding engine using the Ollama embedding model.

    Public methods:
    - embed_text
    - get_vector_size
    - get_tokenizer

    Instance variables:
    - model
    - dimensions
    - max_completion_tokens
    - endpoint
    - mock
    - huggingface_tokenizer_name
    - tokenizer
    """

    model: str
    dimensions: int
    max_completion_tokens: int
    endpoint: str
    mock: bool
    huggingface_tokenizer_name: str

    def __init__(
        self,
        model: str | None = "avr/sfr-embedding-mistral:latest",
        dimensions: int | None = 1024,
        max_completion_tokens: int | None = None,
        endpoint: str | None = "http://localhost:11434/api/embed",
        huggingface_tokenizer: str = "Salesforce/SFR-Embedding-Mistral",
        batch_size: int = 100,
    ):
        self.model = model
        self.dimensions = dimensions
        self.endpoint = endpoint
        self.huggingface_tokenizer_name = huggingface_tokenizer
        self.batch_size = batch_size
        self.tokenizer = self.get_tokenizer()
        # Ollama embeds up to the model's context length and, by default, cuts
        # the rest without an error. The limit comes from /api/show (see
        # input_limit()), and every embed request below sends truncate=false so
        # an over-length input is rejected (and then embedded in parts) instead
        # of silently shortened.
        init_input_limit(self, max_completion_tokens)

        enable_mocking = os.getenv("MOCK_EMBEDDING", "false")
        if isinstance(enable_mocking, bool):
            enable_mocking = str(enable_mocking).lower()
        self.mock = enable_mocking in ("true", "1", "yes")

    @observe(as_type="embeddings")
    async def embed_text(self, text: list[str]) -> EmbeddingResult:
        """
        Embed a list of text prompts; returns their vectors and the input-token count.

        A text longer than the model's input limit is embedded as consecutive token
        windows, and its vector is their token-weighted mean
        (embeddings/token_windows.py). A window Ollama still rejects, when the
        tokenizer counts fewer tokens than the model does, is recovered by
        :meth:`_embed_request`.
        """
        return await embed_in_windows(self, text, self._embed_request)

    async def _embed_request(self, text: list[str]) -> EmbeddingResult:
        """
        Embed ``text`` (already cut into windows by :meth:`embed_text`) in requests of at
        most ``batch_size`` prompts; a prompt Ollama still rejects as too long is split
        further.

        If mocking is enabled, returns a list of zero vectors instead of actual embeddings.

        Parameters:
        -----------

            - text (List[str]): A list of text prompts for which to generate embeddings.

        Returns:
        --------

            - EmbeddingResult: A vector per text prompt and the input tokens consumed.
        """
        original_texts = text if isinstance(text, list) else [text]
        sanitized_text = sanitize_embedding_text_inputs(original_texts)

        if self.mock:
            embeddings = [[0.0] * self.dimensions for _ in sanitized_text]
            # No provider call, so nothing consumed.
            return EmbeddingResult(
                vectors=handle_embedding_response(original_texts, embeddings, self.dimensions),
                tokens=0,
            )

        try:
            results = await asyncio.gather(
                *[self._get_embeddings(batch) for batch in self._batches(sanitized_text)]
            )
            embeddings = [vector for result in results for vector in result]
            return EmbeddingResult(
                vectors=handle_embedding_response(original_texts, embeddings, self.dimensions),
                tokens=sum(result.tokens for result in results),
            )
        except asyncio.TimeoutError as error:
            logger.error(
                "Embedding endpoint timed out. EMBEDDING_ENDPOINT='%s'.",
                self.endpoint,
            )
            raise EmbeddingTimeoutError(
                "Embedding request timed out. Check EMBEDDING_ENDPOINT connectivity."
            ) from error
        except Exception as error:
            # A spend cap is terminal and is neither a context-window nor a
            # connectivity problem, so it must not fall through to the branches
            # below. Same actionable 402 the other engines raise.
            raise_if_budget_exhausted(error)

            error_str = str(error).lower()
            context_error_patterns = (
                "context length",
                "context window",
                "input length",
                "too long",
                "maximum context",
                "maximum tokens",
                "max tokens",
            )
            if any(pattern in error_str for pattern in context_error_patterns):
                if len(original_texts) > 1:
                    mid = math.ceil(len(original_texts) / 2)
                    left_result, right_result = await asyncio.gather(
                        self.embed_text(original_texts[:mid]),
                        self.embed_text(original_texts[mid:]),
                    )
                    embeddings = left_result + right_result
                    return EmbeddingResult(
                        vectors=handle_embedding_response(
                            original_texts, embeddings, self.dimensions
                        ),
                        tokens=left_result.tokens + right_result.tokens,
                    )

                if len(original_texts) == 1:
                    s = original_texts[0]
                    third = len(s) // 3
                    if third == 0:
                        raise EmbeddingException(
                            "Text is too short to split further but exceeds context window."
                        ) from error
                    left_part, right_part = s[: third * 2], s[third:]
                    left_result, right_result = await asyncio.gather(
                        self.embed_text([left_part]),
                        self.embed_text([right_part]),
                    )
                    (left_vec,), (right_vec,) = left_result, right_result
                    pooled = (np.array(left_vec) + np.array(right_vec)) / 2
                    embeddings = [pooled.tolist()]
                    return EmbeddingResult(
                        vectors=handle_embedding_response(
                            original_texts, embeddings, self.dimensions
                        ),
                        tokens=left_result.tokens + right_result.tokens,
                    )

                return EmbeddingResult(
                    vectors=handle_embedding_response(original_texts, embeddings, self.dimensions),
                    tokens=0,
                )

            logger.error(f"Embedding error in OllamaEmbeddingEngine: {error!s}")
            # Only cognee's own messages reach callers: another library's error text can
            # hold the endpoint URL, credentials in its query string included.
            cause = (
                f": {error}"
                if isinstance(error, (OllamaEmbeddingAPIError, OllamaEmbeddingCountError))
                else ""
            )
            raise EmbeddingException(
                f"Failed to index data points using model {self.model}{cause}"
            ) from error

    @retry(
        stop=embedding_retry_stop_condition,
        wait=wait_exponential_jitter(8, 128),
        # Budget exhaustion is terminal here too: EMBEDDING_ENDPOINT is not
        # validated for provider shape, and a proxy's OpenAI-shaped response
        # body is handled by the "data" branch below, so this engine can be
        # pointed at a LiteLLM proxy and reach its spend cap. The rejection
        # arrives as an OllamaEmbeddingAPIError built from the error body, which
        # no type tuple can match -- see embeddings/retry_config.py.
        #
        # Not fully at parity with the other two engines: the error keeps the
        # HTTP status (a 402 is classified) and the message, but not the parsed
        # body, so a rejection with a non-402 status whose body carries
        # ``type: budget_exceeded`` but no budget sentence, or a reworded or
        # truncated sentence, is not classified here and runs the full ladder.
        retry=embedding_retry_condition(
            litellm.exceptions.NotFoundError, ValueError, asyncio.CancelledError
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _get_embeddings(self, prompts: list[str]) -> EmbeddingResult:
        """
        Call the Ollama embeddings endpoint once for ``prompts``; returns a vector per
        prompt and the input-token count.
        """

        payload = {
            "model": self.model,
            "input": prompts,
            "dimensions": self.dimensions,
        }
        if "/api/" in self.endpoint:
            # Ollama's native API: reject over-length input ("the input length
            # exceeds the context length") instead of embedding only the head.
            # The rejection is classified below and embed_text splits the text.
            # Not sent to an OpenAI-shaped endpoint (a LiteLLM proxy, /v1/...),
            # which rejects unknown fields.
            payload["truncate"] = False

        headers = {}
        api_key = os.getenv("LLM_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        ssl_context = create_secure_ssl_context()
        connector = aiohttp.TCPConnector(ssl=ssl_context)
        async with (
            aiohttp.ClientSession(connector=connector) as session,
            embedding_rate_limiter_context_manager(),
            session.post(self.endpoint, json=payload, headers=headers, timeout=60.0) as response,
        ):
            try:
                data = await response.json()
            except (aiohttp.ContentTypeError, ValueError) as error:
                # An error reply that is not JSON, such as a proxy's plain-text or HTML
                # 429/503: keep its HTTP status, which overload detection reads. A broken
                # success reply stays as it was, so it is not retried.
                if response.status < 400:
                    raise
                raise OllamaEmbeddingAPIError(
                    f"Ollama embedding API error: HTTP {response.status} with a non-JSON body",
                    status_code=response.status,
                ) from error

            if "error" in data:
                # The body shape varies by server: Ollama sends a string,
                # an OpenAI-compatible proxy sends an object, and either
                # can send null. Coerce before the membership tests below,
                # which would otherwise test dict keys (always False) or
                # raise TypeError on None, turning a terminal over-length
                # error into a retryable one that burns the full ladder.
                error_msg = str(data["error"])
                if "context length" in error_msg or "input length" in error_msg:
                    # Expected with truncate=false: embed_text embeds the text in
                    # parts, so this is recovery, not a failure.
                    logger.debug(
                        "Ollama rejected an over-length input for %s (%s); embedding it in parts.",
                        self.model,
                        error_msg,
                    )
                    raise ValueError(f"Text too long for embedding model: {error_msg}")
                logger.error(f"Ollama embedding error: {error_msg}")
                raise OllamaEmbeddingAPIError(
                    f"Ollama embedding API error: {error_msg}",
                    status_code=response.status,
                )

            if "embeddings" in data:
                vectors = data["embeddings"]
            elif "embedding" in data:
                vectors = [data["embedding"]]
            elif "data" in data and len(data["data"]) > 0:
                items = sorted(data["data"], key=lambda item: item.get("index", 0))
                vectors = [item["embedding"] for item in items]
            else:
                raise ValueError(f"Unexpected response format from Ollama: {data}")
            if len(vectors) != len(prompts):
                # A short reply cannot be matched to its texts; refuse it rather than
                # store vectors against the wrong ones.
                raise OllamaEmbeddingCountError(
                    f"The embedding endpoint returned {len(vectors)} vectors for "
                    f"{len(prompts)} texts. Point EMBEDDING_ENDPOINT at Ollama's /api/embed, "
                    "which embeds a list of texts."
                )
            return EmbeddingResult(
                vectors=vectors, tokens=count_input_tokens(data, prompts, self.tokenizer)
            )

    def _batches(self, texts: list[str]) -> list[list[str]]:
        """``texts`` in requests of at most ``batch_size`` texts each."""
        return [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

    def get_vector_size(self) -> int:
        """
        Retrieve the size of the embedding vectors.

        Returns:
        --------

            - int: The dimension of the embedding vectors.
        """
        return self.dimensions

    def get_batch_size(self) -> int:
        """
        Return the desired batch size for embedding calls

        Returns:

        """
        return self.batch_size

    input_limit_source = "Ollama /api/show context_length"

    async def input_limit(self) -> int | None:
        """The model's context length from Ollama's ``/api/show``, or None.

        Ollama embeds up to the model's ``context_length``. Asked asynchronously so
        a slow server holds up only this request, not the whole event loop; httpx's
        default timeout bounds the wait. Anything that stops the lookup, from a
        server that is down to an endpoint that is not Ollama-shaped, gives None:
        the cap then stands, and ``truncate: false`` on every embed request still
        turns an over-length input into an error instead of a silent cut.
        """
        if not self.endpoint or not self.model or "/api/" not in self.endpoint:
            return None
        import httpx

        show_url = f"{self.endpoint.split('/api/', 1)[0]}/api/show"
        api_key = os.getenv("LLM_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(show_url, json={"model": self.model}, headers=headers)
            response.raise_for_status()
            model_info = response.json().get("model_info") or {}
        except Exception:
            logger.debug(
                "Could not read the context length of %r from %s",
                self.model,
                show_url,
                exc_info=True,
            )
            return None
        for key, value in model_info.items():
            if key.endswith(".context_length"):
                # The context length includes the special tokens the model adds
                # (nomic-embed-text: 2048, of which 2 are [CLS] and [SEP]); text is
                # counted without them, so a text of 2048 tokens is rejected.
                limit = sane_limit(value)
                return None if limit is None else sane_limit(limit - self.tokenizer.special_tokens)
        return None

    def get_tokenizer(self):
        """
        Load and return the tokenizer for the embedding engine.

        An Ollama model id is not a HuggingFace repo, so the configured
        HUGGINGFACE_TOKENIZER override selects the tokenizer; resolution warns on
        mismatch and falls back safely to TikToken (issue #3646).

        Returns:
        --------

            The tokenizer used by the embedding engine.
        """
        logger.debug("Loading tokenizer for OllamaEmbeddingEngine...")
        tokenizer = resolve_embedding_tokenizer(
            provider="ollama",
            model=self.model,
            huggingface_tokenizer=self.huggingface_tokenizer_name,
        )
        logger.debug("Tokenizer loaded for OllamaEmbeddingEngine")
        return tokenizer
