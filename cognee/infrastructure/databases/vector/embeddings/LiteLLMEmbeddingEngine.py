import asyncio
import logging
import math
import os
import re
import warnings
from urllib.parse import urlparse

import httpx
import litellm
import numpy as np
from tenacity import (
    before_sleep_log,
    retry,
    wait_exponential_jitter,
)

from cognee.infrastructure.databases.exceptions import (
    EmbeddingContextWindowTooSmallError,
    EmbeddingEncodingError,
    EmbeddingException,
    EmbeddingTimeoutError,
)
from cognee.infrastructure.databases.vector.embeddings.EmbeddingEngine import (
    EmbeddingEngine,
    EmbeddingResult,
)
from cognee.infrastructure.databases.vector.embeddings.encoding import (
    ENCODING_FORMAT_HINT,
    EncodingFormat,
    decode_embedding,
    rejects_encoding_format,
    resolve_encoding_format,
)
from cognee.infrastructure.databases.vector.embeddings.input_limit import (
    init_input_limit,
    litellm_input_limit,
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

litellm.set_verbose = False

# litellm dumps the openai SDK response model, whose embedding field is typed
# list[float], so a base64 reply trips a pydantic serializer warning: one warning per
# dump, one line per vector. Only a warning made entirely of such lines is ignored, so
# any other serializer problem, in the same dump or anywhere else in the process, is
# still shown. Line shapes: pydantic 2.10 ("but got `str`"), 2.11 (no field name) and
# 2.12+ (field_name='embedding'). Before 2.12 no field is named, so there a base64-looking
# string in any list[float] field is ignored too. pydantic shortens long values with "...".
_BASE64_VALUE = r"'[A-Za-z0-9+/=.]+'"
_BASE64_SERIALIZER_LINE = (
    r"Expected `list\[float\]` but got `str` with value `" + _BASE64_VALUE + r"` - "
    r"serialized value may not be as expected"
    r"|PydanticSerializationUnexpectedValue\(Expected `list\[float\]` - serialized value "
    r"may not be as expected \[(?:field_name='embedding', )?input_value="
    + _BASE64_VALUE
    + r", input_type=str\]\)"
)
_BASE64_SERIALIZER_WARNING = (
    r"Pydantic serializer warnings:(?:\n  (?:" + _BASE64_SERIALIZER_LINE + r"))+\Z"
)


def _ignore_base64_serializer_warning() -> None:
    """Put the filter for that warning first among the warning filters, unless it is.

    Called before every base64 request rather than once at import. A filter added inside
    warnings.catch_warnings() is gone when the block exits (pytest runs every test in
    one), and a filter added after it, such as "error", would win and turn the warning
    into a failed embedding call.
    """
    # With context-aware warnings (Python 3.14), catch_warnings() keeps its filters in a
    # context variable while warnings.filters stays the outer list: read the list in effect.
    get_filters = getattr(warnings, "_get_filters", None)
    filters = get_filters() if get_filters is not None else warnings.filters
    first = filters[0] if filters else None
    if (
        first is not None
        and first[0] == "ignore"
        and getattr(first[1], "pattern", None) == _BASE64_SERIALIZER_WARNING
    ):
        return
    warnings.filterwarnings("ignore", message=_BASE64_SERIALIZER_WARNING, category=UserWarning)


logger = get_logger("LiteLLMEmbeddingEngine")

observe = get_observe()

# Over-length embedding input: litellm maps chat "context length" 400s to
# ContextWindowExceededError, but the embeddings API returns a plain
# BadRequestError (e.g. OpenAI 400 "maximum input length is 8192 tokens"). Match
# those by message so the split/pool recovery below can handle them too. Kept
# narrow to length/token-limit phrasings so genuinely-bad requests still fail fast.
# Vertex reports oversized batches two ways depending on which limit is hit:
# the per-prediction instance cap ("2048 instance(s) is allowed per prediction")
# and the per-model batch cap ("a batchSize value of 1234 but the supported
# range is from 1 (inclusive) to 251 (exclusive)" -- "too many instances").
_EMBED_LENGTH_ERROR_RE = re.compile(
    r"maximum\s+input\s+length"
    r"|instance\(s\)\s+is\s+allowed\s+per\s+prediction"
    r"|too\s+many\s+instances"
    r"|batchsize\s+value\s+of",
    re.IGNORECASE,
)

# Providers whose embedding endpoints reject the OpenAI "dimensions" param
# (used to truncate the native output vector size). litellm will happily
# forward "dimensions" for these providers, but the underlying API returns a
# 400 because the actual NIM models don't support arbitrary output resizing.
# Detected from either the configured `provider` or a "<provider>/model"
# style model string, since litellm derives the provider from either.
_PROVIDERS_WITHOUT_DIMENSIONS_SUPPORT = {"nvidia_nim"}


def _uses_nvidia_nim(provider: str | None, model: str | None) -> bool:
    """Whether this engine is actually talking to NVIDIA NIM.

    Note: Cognee's `provider` attribute is metadata used locally (e.g. for
    tokenizer selection) and is never forwarded to litellm.aembedding(), so it
    does not determine which provider litellm actually routes to. litellm
    infers that itself from a "<provider>/model" style prefix on the model
    string (e.g. "nvidia_nim/nv-embedqa-e5-v5"). Both are checked here so the
    dimensions param is omitted whichever one signals NVIDIA NIM.
    """
    if provider and provider.lower() in _PROVIDERS_WITHOUT_DIMENSIONS_SUPPORT:
        return True
    return bool(
        model
        and "/" in model
        and model.split("/", 1)[0].lower() in _PROVIDERS_WITHOUT_DIMENSIONS_SUPPORT
    )


class LiteLLMEmbeddingEngine(EmbeddingEngine):
    """
    Engine for embedding text using a specific LLM model, supporting mock and actual
    embedding calls.

    Public methods:
    - embed_text: Embed a list of strings; returns their vectors and the input-token count.
    - get_vector_size: Retrieve the size of the embedding vectors.
    - get_tokenizer: Load the appropriate tokenizer for the specified model.
    """

    api_key: str
    endpoint: str
    api_version: str
    provider: str
    model: str
    dimensions: int
    mock: bool

    def __init__(
        self,
        model: str | None = "openai/text-embedding-3-large",
        provider: str = "openai",
        dimensions: int | None = 3072,
        api_key: str | None = None,
        endpoint: str | None = None,
        api_version: str | None = None,
        max_completion_tokens: int | None = None,
        batch_size: int = 100,
        input_type: str | None = None,
        encoding_format: EncodingFormat | None = None,
    ):
        self.api_key = api_key
        self.endpoint = endpoint
        self.api_version = api_version
        self.provider = provider
        self.model = model
        self.dimensions = dimensions
        self.tokenizer = self.get_tokenizer()
        init_input_limit(self, max_completion_tokens)
        self.retry_count = 0
        self.batch_size = batch_size
        # Required by some providers (e.g. NVIDIA NIM's nv-embed family) to
        # distinguish query vs. passage/document embeddings. Has no effect on
        # providers that don't recognize the field (e.g. plain OpenAI).
        self.input_type = input_type
        self._uses_nvidia_nim = _uses_nvidia_nim(self.provider, self.model)
        self.encoding_format = resolve_encoding_format(model, endpoint, encoding_format)
        # The hint names a setting, so it only applies when the user set it.
        self._base64_configured = encoding_format == "base64"

        enable_mocking = os.getenv("MOCK_EMBEDDING", "false")
        if isinstance(enable_mocking, bool):
            enable_mocking = str(enable_mocking).lower()
        self.mock = enable_mocking in ("true", "1", "yes")

        # Validate provided custom embedding endpoint early to avoid long hangs later
        if self.endpoint:
            try:
                parsed = urlparse(self.endpoint)
            except Exception:
                logger.debug("Ignoring exception in LiteLLMEmbeddingEngine.__init__", exc_info=True)
                parsed = None
            if not parsed or parsed.scheme not in ("http", "https") or not parsed.netloc:
                logger.error(
                    "Invalid EMBEDDING_ENDPOINT configured: '%s'. Expected a URL starting with http:// or https://",
                    str(self.endpoint),
                )
                raise EmbeddingException(
                    "Invalid EMBEDDING_ENDPOINT. Please set a valid URL (e.g., https://host:port) "
                    "via environment variable EMBEDDING_ENDPOINT."
                )

    @observe(as_type="embeddings")
    async def embed_text(self, text: list[str]) -> EmbeddingResult:
        """
        Embed a list of text strings; returns their vectors and the input-token count.

        A text longer than the model's input limit is embedded as consecutive token
        windows in the same request, and its vector is their token-weighted mean
        (embeddings/token_windows.py). A window the provider still rejects, when the
        tokenizer counts fewer tokens than the provider does, is recovered by
        :meth:`_embed_request`, which also retries: each request by itself, so a
        failure never sends again a request of the same call that already succeeded.

        Parameters:
        -----------

            - text (List[str]): A list of strings to be embedded.

        Returns:
        --------

            - EmbeddingResult: A vector per input text and the input tokens consumed.
        """
        return await embed_in_windows(self, text, self._embed_request)

    @retry(
        stop=embedding_retry_stop_condition,
        wait=wait_exponential_jitter(2, 128),
        # Skip the retry chain for terminal error classes. Authentication /
        # authorization / not-found / bad-request / unprocessable errors will
        # never succeed on a retry, so the previous
        # behaviour of running the full backoff ladder wasted ~2 minutes of
        # user wall clock on a mis-typed API key or EMBEDDING_MODEL. The
        # handlers below re-raise these unwrapped, which is what lets this list
        # match them. BadRequestError is safe to list: the recoverable
        # over-length 400s are recovered in place (split + pool) and never
        # reach tenacity. Superset of the LLM adapter exclusion set; see
        # cognee/infrastructure/llm/structured_output_framework/litellm_instructor/llm/openai/adapter.py.
        # Budget exhaustion and a missing provider SDK are terminal as well, but
        # they are classified by predicate rather than by class, because the
        # wrapping hides the class: see embeddings/retry_config.py.
        retry=embedding_retry_condition(
            EmbeddingContextWindowTooSmallError,
            EmbeddingEncodingError,
            litellm.exceptions.BadRequestError,
            litellm.exceptions.NotFoundError,
            litellm.exceptions.UnprocessableEntityError,
            litellm.exceptions.AuthenticationError,
            litellm.exceptions.PermissionDeniedError,
            asyncio.CancelledError,
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    async def _embed_request(self, text: list[str]) -> EmbeddingResult:
        """
        Send ``text`` (already cut into windows by :meth:`embed_text`) in one request,
        retried on a transient failure.

        If the provider still rejects the input as too long, the method will recursively split
        the input and combine the results. It handles both mock and live embedding scenarios,
        logging errors for any encountered exceptions, and raising specific exceptions for
        context window issues and embedding failures.

        Parameters:
        -----------

            - text (List[str]): A list of strings to be embedded.

        Returns:
        --------

            - EmbeddingResult: A vector per input text and the input tokens consumed.
        """

        sanitized_text_input = sanitize_embedding_text_inputs(text)

        try:
            if self.mock:
                response = {
                    "data": [{"embedding": [0.0] * self.dimensions} for _ in sanitized_text_input]
                }
                # No provider call, so nothing consumed.
                return EmbeddingResult(
                    vectors=[data["embedding"] for data in response["data"]], tokens=0
                )
            else:
                async with embedding_rate_limiter_context_manager():
                    embedding_kwargs = {
                        "model": self.model,
                        "input": sanitized_text_input,
                        "api_key": self.api_key,
                        "api_base": self.endpoint,
                        "api_version": self.api_version,
                    }
                    # Older LiteLLM releases serialize an omitted encoding format as null,
                    # which OpenRouter rejects (it only accepts "float"/"base64"). Unless
                    # this engine requests base64 (see embeddings/encoding.py), make
                    # "float" explicit for every OpenRouter route: the "openrouter/" model prefix, an explicit
                    # provider, or a custom endpoint aimed at openrouter.ai. The last case
                    # (an unprefixed model + endpoint) is driven through litellm's OpenAI
                    # handler -- the branch that historically injected the null -- so it is
                    # the one that still needs the guard on current litellm. We keep this
                    # scoped to OpenRouter because providers such as gemini/bedrock/vertex_ai
                    # reject encoding_format and cognee does not enable litellm.drop_params.
                    routed_to_openrouter = (
                        (self.provider or "").lower() == "openrouter"
                        or (self.model or "").lower().startswith("openrouter/")
                        or "openrouter.ai" in (self.endpoint or "").lower()
                    )
                    if self.encoding_format == "base64":
                        embedding_kwargs["encoding_format"] = "base64"
                        _ignore_base64_serializer_warning()
                    elif routed_to_openrouter:
                        embedding_kwargs["encoding_format"] = "float"

                    # Pass through target embedding dimensions when supported.
                    # Some providers (e.g. NVIDIA NIM) reject this param outright,
                    # so it's omitted for those rather than sent and rejected.
                    if self.dimensions is not None and not self._uses_nvidia_nim:
                        embedding_kwargs["dimensions"] = self.dimensions

                    # NVIDIA NIM (and similar providers) require an input_type
                    # field ("query" / "passage") that OpenAI's API doesn't have.
                    # litellm forwards it via extra_body for providers that
                    # declare support for it (see litellm's NvidiaNimEmbeddingConfig).
                    if self.input_type:
                        embedding_kwargs["input_type"] = self.input_type

                    # Ensure each attempt does not hang indefinitely. The
                    # deadline is TOTAL per attempt and starts before any
                    # network I/O. LiteLLM's HTTP client keeps at most 500
                    # connections per host, so under large loads a request
                    # can spend most of the deadline waiting client-side for
                    # one; 600s absorbs that while still catching a genuinely
                    # hung request (matches the OpenAI-compatible engine's
                    # deadline).
                    response = await asyncio.wait_for(
                        litellm.aembedding(**embedding_kwargs),
                        timeout=600.0,
                    )

                embedding_response = [
                    decode_embedding(data["embedding"], self.encoding_format)
                    for data in response.data
                ]
                return EmbeddingResult(
                    vectors=handle_embedding_response(text, embedding_response, self.dimensions),
                    tokens=count_input_tokens(response, sanitized_text_input, self.tokenizer),
                )

        except litellm.exceptions.BadRequestError as error:
            # A spend cap can arrive as a 400 depending on how the proxy maps it, and this
            # clause catches every BadRequestError before the conversion further down, so
            # without this the same failure surfaces as a raw provider error on one
            # transport status and as the 402 on another. Ahead of the length check because
            # a budget rejection carries no length wording, so it would fall through to the
            # bare re-raise below and never reach any conversion at all.
            raise_if_budget_exhausted(error)

            # ContextWindowExceededError subclasses BadRequestError. litellm raises
            # it for chat context-length errors, but the embeddings API returns a
            # plain BadRequestError for over-length input (OpenAI 400: "maximum input
            # length is 8192 tokens"). Vertex words batch-limit 400s differently
            # depending on which cap is hit: the per-prediction instance cap
            # ("2048 instance(s) is allowed per prediction") or the per-model
            # batch cap ("too many instances" / "batchSize value of 1234 but the
            # supported range is ... to 251 (exclusive)"). Recover (split + pool)
            # for all of these; re-raise any other BadRequest unchanged so
            # genuinely bad requests still fail fast.
            if not (
                isinstance(error, litellm.exceptions.ContextWindowExceededError)
                or _EMBED_LENGTH_ERROR_RE.search(str(error))
            ):
                if self._base64_configured and rejects_encoding_format(error):
                    logger.error(ENCODING_FORMAT_HINT)
                raise
            if isinstance(text, list) and len(text) > 1:
                mid = math.ceil(len(text) / 2)
                left, right = text[:mid], text[mid:]
                left_result, right_result = await asyncio.gather(
                    self.embed_text(left),
                    self.embed_text(right),
                )
                return EmbeddingResult(
                    vectors=left_result + right_result,
                    tokens=left_result.tokens + right_result.tokens,
                )

                # If caller passed ONE oversize string split the string itself into
                # half so we can process it
            if isinstance(text, list) and len(text) == 1:
                logger.debug(f"Pooling embeddings of text string with size: {len(text[0])}")
                s = text[0]
                third = len(s) // 3
                if third == 0:
                    raise EmbeddingContextWindowTooSmallError from error
                # We are using thirds to intentionally have overlap between split parts
                # for better embedding calculation
                left_part, right_part = s[: third * 2], s[third:]

                # Recursively embed the split parts in parallel
                left_result, right_result = await asyncio.gather(
                    self.embed_text([left_part]),
                    self.embed_text([right_part]),
                )
                (left_vec,), (right_vec,) = left_result, right_result

                # POOL the two embeddings into one
                pooled = (np.array(left_vec) + np.array(right_vec)) / 2
                return EmbeddingResult(
                    vectors=[pooled.tolist()],
                    tokens=left_result.tokens + right_result.tokens,
                )

            logger.error("Embedding input exceeds the model's max length: %s", str(error))
            raise

        except asyncio.TimeoutError as e:
            # Per-attempt timeout – likely an unreachable endpoint
            logger.error(
                "Embedding endpoint timed out. EMBEDDING_ENDPOINT='%s'. "
                "Verify that the endpoint is reachable and correct.",
                str(self.endpoint),
            )
            raise EmbeddingTimeoutError(
                "Embedding request timed out. Check EMBEDDING_ENDPOINT connectivity."
            ) from e

        except httpx.TimeoutException as e:
            logger.error(
                "Embedding endpoint timed out. EMBEDDING_ENDPOINT='%s'. "
                "Verify that the endpoint is reachable and correct.",
                str(self.endpoint),
            )
            raise EmbeddingTimeoutError(
                "Embedding request timed out. Check EMBEDDING_ENDPOINT connectivity."
            ) from e

        except litellm.exceptions.Timeout as e:
            # A provider-level timeout (litellm.Timeout) is not an
            # asyncio.TimeoutError; without this branch it would fall through
            # to the generic handler and be reported as a 422 configuration
            # error.
            logger.error(
                "Embedding endpoint timed out. EMBEDDING_ENDPOINT='%s'. "
                "Verify that the endpoint is reachable and correct.",
                str(self.endpoint),
            )
            raise EmbeddingTimeoutError(
                "Embedding request timed out. Check EMBEDDING_ENDPOINT connectivity."
            ) from e

        except httpx.ConnectError as e:
            logger.error(
                "Failed to connect to embedding endpoint. EMBEDDING_ENDPOINT='%s'. "
                "Ensure the URL is correct and the server is running.",
                str(self.endpoint),
            )
            raise EmbeddingException(
                "Cannot connect to embedding endpoint. Check EMBEDDING_ENDPOINT."
            ) from e

        except (
            litellm.exceptions.AuthenticationError,
            litellm.exceptions.PermissionDeniedError,
        ):
            # Terminal auth failures must reach tenacity unwrapped so
            # ``embedding_retry_condition`` can short-circuit the backoff
            # ladder. Deliberately diverges from the EmbeddingException
            # contract of the other branches: keeping the litellm class (and
            # its message) intact lets the CLI's first-run remediation match
            # it. (CancelledError needs no branch here — as a BaseException it
            # already bypasses the handlers below and propagates unwrapped.)
            raise

        except (
            litellm.exceptions.NotFoundError,
            litellm.exceptions.UnprocessableEntityError,
        ) as error:
            # Terminal like the auth branch above: a model or route the
            # provider does not serve (404), or input it rejects (422). Wrapping
            # these in EmbeddingException hid the class from the exclusion list,
            # so a mis-typed EMBEDDING_MODEL ran the full backoff ladder.
            logger.error(
                "Embedding request rejected (model='%s'): %s. "
                "Check EMBEDDING_MODEL and EMBEDDING_ENDPOINT.",
                str(self.model),
                str(error),
            )
            if self._base64_configured and rejects_encoding_format(error):
                logger.error(ENCODING_FORMAT_HINT)
            raise

        except EmbeddingEncodingError:
            # Terminal like the branches above: the route answered in another
            # format, so a retry gets the same answer. Reaches tenacity unwrapped.
            raise

        except Exception as error:
            # A proxy spend cap lands here, either as litellm's own
            # BudgetExceededError or as the plain RateLimitError the client gets
            # for a proxy 429. Raise the same actionable 402 the LLM path does,
            # so the failure is not buried under the endpoint-and-settings
            # message below, which points at the wrong problem entirely.
            raise_if_budget_exhausted(error)

            # Fall back to a clear, actionable message for connectivity/misconfiguration
            # issues. The provider's error is part of the message: the generic text
            # alone, next to the 422 status, read like a provider response.
            logger.error(
                "Error embedding text: %s. EMBEDDING_ENDPOINT='%s'.",
                str(error),
                str(self.endpoint),
            )
            raise EmbeddingException(
                f"Embedding failed ({type(error).__name__}: {error}). "
                "Verify EMBEDDING_ENDPOINT and provider settings."
            ) from error

    def get_vector_size(self) -> int:
        """
        Retrieve the dimensionality of the embedding vectors.

        Returns:
        --------

            - int: The size (dimensionality) of the embedding vectors.
        """
        return self.dimensions

    def get_batch_size(self) -> int:
        """
        Return the desired batch size for embedding calls

        Returns:

        """
        return self.batch_size

    input_limit_source = "litellm model table or the model's tokenizer"

    async def input_limit(self) -> int | None:
        """litellm's model table knows the hosted models; a HuggingFace-repo model
        served elsewhere (vLLM, TEI, ...) at least carries its limit on its tokenizer."""
        return litellm_input_limit(self.model, self.provider) or sane_limit(
            self.tokenizer.model_input_limit
        )

    def get_tokenizer(self):
        """
        Load and return the appropriate tokenizer for the specified model based on the provider.

        Delegates to :func:`resolve_embedding_tokenizer` so the model to tokenizer
        mapping (and mismatch warnings) live in one place (issue #3646).

        Returns:
        --------

            The tokenizer instance compatible with the model.
        """
        logger.debug(f"Loading tokenizer for model {self.model}...")
        # Strip the vLLM routing prefix so the bare HuggingFace repo is resolvable.
        model = self.model.replace("hosted_vllm/", "")
        tokenizer = resolve_embedding_tokenizer(provider=self.provider, model=model)
        logger.debug(f"Tokenizer loaded for model: {self.model}")
        return tokenizer
