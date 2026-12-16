import re

from fastapi import status

from cognee.exceptions.exceptions import (
    CogneeConfigurationError,
    CogneeSystemError,
    CogneeValidationError,
)
from cognee.shared.logging_utils import get_logger

logger = get_logger()


class ContentPolicyFilterError(CogneeValidationError):
    pass


class LLMPaymentRequiredError(CogneeValidationError):
    """Raised when the LLM provider returns HTTP 402 (payment required / budget exhausted)."""

    def __init__(
        self, message: str = "LLM provider requires payment or token budget is exhausted."
    ) -> None:
        super().__init__(message=message, name="LLMPaymentRequiredError", status_code=402)


# Message text is the only signal that reliably survives the wrapper exceptions
# the legacy structured-output adapters raise: by the time a LiteLLM-proxy
# budget rejection reaches us it is a retry-exhausted wrapper whose deepest
# cause is a client-side ``RateLimitError`` — a different class from
# ``litellm.BudgetExceededError``, and one whose response body has already been
# consumed, so the structured ``error.type`` check below cannot fire.
#
# LiteLLM raises ``BudgetExceededError`` with three distinct sentence shapes,
# between them covering every budget scope:
#   1. "Budget has been exceeded! [Scope=...] Current cost: X, Max budget: Y"
#      -- virtual key, team member, team, project, organization, tag
#   2. "ExceededBudget: [End ]User=<id> over budget. Spend=X, Budget=Y"
#      -- internal-user and end-user budgets
#   3. "LiteLLM {Virtual Key|End User}: <id>, exceeded budget for model=<m>"
#      -- per-model budget caps
#
# One regex both detects and extracts, so a positive match always yields a
# detail. Matching the WHOLE sentence — rather than checking for fragments
# anywhere in the text — is what keeps this safe: ``str()`` of the legacy
# retry-exhausted wrapper concatenates the model's own partial completions, so
# loose fragment matching
# fires on any document that merely mentions an exceeded budget and a maximum
# somewhere in several KB of unrelated prose. The bounded ``.{0,200}?`` spans
# only the variable scope segment, keeps the scan linear, and caps the detail.
_BUDGET_SENTENCE_RE = re.compile(
    r"Budget has been exceeded!.{0,200}?Max budget:\s*[\d.]+"
    r"|ExceededBudget:.{0,200}?Budget=[\d.]+"
    r"|LiteLLM (?:Virtual Key|End User):.{0,200}?exceeded budget for model=\S{1,100}",
    re.IGNORECASE | re.DOTALL,
)

# The sentence can carry the virtual-key hash, key alias, and end-user / team /
# organization IDs, and the detail is returned to API callers in the 402 body.
# Spend and budget figures are kept — they are the caller's own, and are the
# actionable part — but identifiers are masked.
_BUDGET_IDENTIFIER_RE = re.compile(
    r"\b(Virtual Key|End User|User|Team|Project|Organization|Tag|key_alias)(\s*[:=]\s*)([^\s,]+)",
    re.IGNORECASE,
)


def _redact_budget_identifiers(sentence: str) -> str:
    return _BUDGET_IDENTIFIER_RE.sub(r"\1\2<redacted>", sentence)


def _has_budget_message(text: str) -> bool:
    return _BUDGET_SENTENCE_RE.search(text) is not None


def _budget_detail_from_text(text: str) -> str | None:
    """The provider's budget sentence inside ``text``, identifiers masked, or None."""
    match = _BUDGET_SENTENCE_RE.search(text)
    if match is None:
        return None
    return _redact_budget_identifiers(match.group(0).strip())


def _is_budget_exhausted_link(e: BaseException) -> bool:
    """Classify a single exception in a ``__cause__`` chain."""
    # Case 1: provider-level payment required
    if getattr(e, "status_code", None) == 402:
        return True

    # Case 2: litellm library budget manager
    try:
        import litellm

        if isinstance(e, litellm.BudgetExceededError):
            return True
    except ImportError:
        pass

    # Case 3: LiteLLM proxy budget_exceeded encoded inside a 429. Only reachable
    # when the error is caught before the response body is consumed.
    if getattr(e, "status_code", None) == 429:
        response = getattr(e, "response", None)
        if response is not None:
            try:
                body = response.json()
                error = body.get("error", body)
                if isinstance(error, dict) and error.get("type") == "budget_exceeded":
                    return True
            except Exception:
                logger.debug("Ignoring exception in _is_budget_exhausted_link", exc_info=True)

    # Case 4: message text, the wrapper-proof fallback. ``str()`` is guarded
    # because this runs inside tenacity's retry predicate, where an exception
    # with a raising ``__str__`` would escape the retry machinery itself.
    try:
        text = str(e)
    except Exception:
        logger.debug(
            "Falling back to False after error in _is_budget_exhausted_link", exc_info=True
        )
        return False
    return _has_budget_message(text)


def is_budget_exhausted_error(e: BaseException) -> bool:
    """Return True if e signals LLM budget or payment exhaustion.

    Walks the ``__cause__`` chain, because the adapters and their frameworks
    wrap the provider error with ``raise ... from``. ``__context__`` is deliberately not
    followed, so an unrelated error merely raised while handling a budget error
    is not misclassified.

    Four signals are checked per link: HTTP 402, ``litellm.BudgetExceededError``,
    the LiteLLM proxy's ``error.type == "budget_exceeded"`` body, and finally the
    message wording (see ``_BUDGET_SENTENCE_RE``).
    """
    seen: set[int] = set()
    current: BaseException | None = e
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _is_budget_exhausted_link(current):
            return True
        current = current.__cause__
    return False


def budget_exhaustion_detail(e: BaseException) -> str | None:
    """Pull the provider's own budget sentence out of a wrapped exception.

    ``str(e)`` on the legacy retry-exhausted wrapper is long and embeds the
    model's partial completions, so the sentence is extracted rather than passed
    whole,
    and identifiers within it are masked before it reaches an API response.

    Walks the ``__cause__`` chain like ``is_budget_exhausted_error``, since a
    positive classification may come from a link below the outermost exception.
    """
    seen: set[int] = set()
    current: BaseException | None = e
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        try:
            text = str(current)
        except Exception:
            logger.debug("Ignoring exception in budget_exhaustion_detail", exc_info=True)
            text = ""
        detail = _budget_detail_from_text(text)
        if detail:
            return detail
        current = current.__cause__
    return None


def raise_if_budget_exhausted(error: BaseException) -> None:
    """Re-raise budget exhaustion as ``LLMPaymentRequiredError`` (HTTP 402).

    The legacy framework reports provider failures inside its retry-exhausted
    wrapper, which the adapters catch in an earlier ``except`` clause than their
    budget handler. The check therefore has to happen at that re-raise site, or the
    budget handler further down is never reached.
    """
    if not is_budget_exhausted_error(error):
        return
    detail = budget_exhaustion_detail(error)
    if detail:
        raise LLMPaymentRequiredError(f"LLM budget exhausted: {detail}") from error
    raise LLMPaymentRequiredError() from error


def is_budget_exhausted_record(error_class: str | None, error_message: str | None) -> bool:
    """Return True if a *recorded* failure signals LLM budget or payment exhaustion.

    The counterpart of ``is_budget_exhausted_error`` for a failure that no
    longer exists as an exception. A pipeline that ends ``PipelineRunErrored``
    without raising hands back only the root error's class name and its
    scrubbed message (``error_class`` / ``error_message``), so there is no
    ``__cause__`` chain, status code or response body left to inspect.

    Two signals, in order: the class name ``LLMPaymentRequiredError``, which is
    what the LLM and embedding paths raise once they have classified a budget
    rejection, and then the same whole-sentence message match
    ``is_budget_exhausted_error`` falls back to (see ``_BUDGET_SENTENCE_RE``),
    for a run that recorded the provider's own error instead.
    """
    if error_class == LLMPaymentRequiredError.__name__:
        return True
    if not error_message:
        return False
    return _has_budget_message(error_message)


def raise_if_budget_exhausted_record(error_class: str | None, error_message: str | None) -> None:
    """Raise ``LLMPaymentRequiredError`` (HTTP 402) for a recorded budget failure.

    ``raise_if_budget_exhausted`` for the recorded shape (see
    ``is_budget_exhausted_record``): a caller that ran a pipeline with
    ``raise_on_error=False`` turns the errored run back into the typed error,
    so everything above it classifies the failure the same way as a raised one.
    The provider's budget sentence is carried over when the recorded message
    still contains it.
    """
    if not is_budget_exhausted_record(error_class, error_message):
        return
    detail = _budget_detail_from_text(error_message or "")
    if detail:
        raise LLMPaymentRequiredError(f"LLM budget exhausted: {detail}")
    raise LLMPaymentRequiredError()


class LLMAPIKeyNotSetError(CogneeValidationError):
    """
    Raised when the LLM API key is not set in the configuration.
    """

    def __init__(self, message: str = "LLM API key is not set.") -> None:
        super().__init__(
            message=message,
            name="LLMAPIKeyNotSetError",
            remediation=(
                "Set LLM_API_KEY in your .env (copy .env.template to start). Cognee defaults "
                "to the OpenAI provider; set LLM_PROVIDER and LLM_MODEL as well to use another "
                "provider, and configure EMBEDDING_* too or embeddings fall back to OpenAI."
            ),
        )


class UnsupportedLLMProviderError(CogneeValidationError):
    """
    Raised when an unsupported LLM provider is specified in the configuration.
    """

    def __init__(self, provider: str) -> None:
        message = f"Unsupported LLM provider: {provider}"
        super().__init__(message=message, name="UnsupportedLLMProviderError")


class LLMQuotaExceededError(CogneeValidationError):
    """Raised when an LLM provider reports non-retryable quota or billing exhaustion."""

    def __init__(self, detail: str | None = None) -> None:
        message = (
            "LLM provider quota or billing limit was reached. This is not retryable. "
            "Check the provider billing/quota dashboard, raise the limit, or switch credentials."
        )
        if detail:
            message = f"{message} Provider error: {detail}"
        super().__init__(message=message, name="LLMQuotaExceededError")


class LLMEmptyResponseError(CogneeSystemError):
    """Raised when a structured-output call comes back with no content to parse.

    Typically the model spent its whole output on hidden reasoning and wrote no
    answer. Retryable: the next call can answer.
    """

    def __init__(
        self,
        model: str,
        finish_reason: str | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        super().__init__(
            message=(
                f"LLM model {model} returned an empty reply (finish_reason={finish_reason}, "
                f"completion_tokens={completion_tokens}, reasoning_tokens={reasoning_tokens})."
            ),
            name="LLMEmptyResponseError",
            status_code=status.HTTP_502_BAD_GATEWAY,
            # Raised once per attempt; the adapter logs each retry as a warning.
            log=False,
            remediation=(
                "If the reasoning tokens used up the output, lower the reasoning effort "
                "or raise LLM_MAX_COMPLETION_TOKENS."
            ),
        )


class ProviderNotDeducibleError(CogneeValidationError):
    """
    Raised when ``llm_provider`` is not set and cannot be inferred from the
    ``llm_model`` prefix because the prefix is not a provider cognee supports.

    The message names the supported providers and points OpenAI-compatible or
    other litellm-routed prefixes (e.g. ``openrouter/``, ``groq/``, ``deepseek/``)
    at ``LLM_PROVIDER="custom"``, so the user is told exactly what to set.
    """

    def __init__(self, model: str) -> None:
        # Imported lazily: config.py is fully loaded by the time this is raised
        # (from its own validator), while importing it at module top is circular.
        from cognee.infrastructure.llm.config import KNOWN_LLM_PROVIDERS

        supported = ", ".join(sorted(KNOWN_LLM_PROVIDERS))
        message = (
            f"Could not infer an LLM provider from LLM_MODEL={model!r}: its prefix "
            f"is not a provider cognee supports. Set LLM_PROVIDER explicitly to one "
            f"of: {supported}. For OpenAI-compatible or other litellm-routed "
            f'endpoints (e.g. openrouter, groq, deepseek), use LLM_PROVIDER="custom".'
        )
        super().__init__(message=message, name="ProviderNotDeducibleError")


class MissingSystemPromptPathError(CogneeValidationError):
    def __init__(
        self,
        name: str = "MissingSystemPromptPathError",
    ) -> None:
        message = "No system prompt path provided."
        super().__init__(message, name)


class PromptPathOutsideBaseDirectoryError(CogneeValidationError):
    """Raised when a prompt file name resolves outside its prompt directory."""

    def __init__(
        self,
        name: str = "PromptPathOutsideBaseDirectoryError",
    ) -> None:
        message = (
            "Prompt file must be a file inside the prompt directory; absolute paths and "
            "'..' segments that leave it are not allowed."
        )
        super().__init__(message, name)


class MCPSamplingUnavailableError(CogneeValidationError):
    """
    Raised when `LLM_PROVIDER=mcp-sampling` is selected but no host MCP sampling
    session is available (cognee is not running inside an MCP server, or the host
    did not grant the `sampling` capability).
    """

    def __init__(
        self,
        message: str = (
            "No MCP sampling session is available. LLM_PROVIDER=mcp-sampling only works while "
            "cognee runs as an MCP server inside a host that grants the `sampling` capability "
            "(support varies by host). Set LLM_PROVIDER to a provider with credentials, or "
            "run inside such a host."
        ),
    ) -> None:
        super().__init__(message=message, name="MCPSamplingUnavailableError")


# Class names of the structured-output validation failures each framework
# raises once its own self-correction attempts are exhausted. litellm_native
# surfaces the last ``pydantic.ValidationError`` / ``json.JSONDecodeError``
# unchanged; the legacy framework raises its own retry-exhausted wrapper. Matched
# by name so this module never imports the optional legacy framework package.
_VALIDATION_FAILURE_CLASS_NAMES = frozenset(
    {"ValidationError", "JSONDecodeError", "InstructorRetryException"}
)


def is_structured_output_validation_error(error: BaseException) -> bool:
    """Whether ``error`` is a structured-output validation failure.

    True when the model answered but no attempt produced output conforming to
    the requested ``response_model`` — as opposed to transport, auth, quota, or
    content-policy errors, which callers must not treat as "bad output".
    Framework-neutral: the ``__cause__`` chain is walked and each link is
    matched by class name, so it works for litellm_native and for the legacy
    framework without importing either.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in _VALIDATION_FAILURE_CLASS_NAMES:
            return True
        current = current.__cause__
    return False


class InstructorNotInstalledError(CogneeConfigurationError):
    """The legacy instructor LLM client is needed, but the ``instructor`` package is missing.

    Raised by ``get_llm_client`` when the legacy client is built for a provider whose
    adapter needs ``instructor``: the ``instructor`` structured-output framework, or any
    provider except MCP sampling. Transcription never needs it.
    """

    def __init__(self) -> None:
        super().__init__(
            "The legacy LLM client (STRUCTURED_OUTPUT_FRAMEWORK=instructor) is needed, "
            "but the instructor package is not installed.",
            "InstructorNotInstalledError",
            remediation=(
                'Install cognee with the instructor extra: pip install "cognee[instructor]", '
                "or use the default STRUCTURED_OUTPUT_FRAMEWORK=litellm_native."
            ),
        )


class GraphExtractionReasoningEffortError(CogneeConfigurationError):
    """``GRAPH_EXTRACTION_REASONING_EFFORT`` holds a value the extraction model does not accept.

    Raised by ``extract_content_graph`` when litellm refuses to send the configured
    ``reasoning_effort`` to the model, before any request is made.
    """

    def __init__(self, reasoning_effort: str, model: str) -> None:
        super().__init__(
            f"GRAPH_EXTRACTION_REASONING_EFFORT={reasoning_effort!r} was rejected: {model} does "
            f"not accept reasoning_effort={reasoning_effort!r}, so graph extraction cannot run.",
            "GraphExtractionReasoningEffortError",
            remediation=(
                "Unset GRAPH_EXTRACTION_REASONING_EFFORT, set a value this model accepts, or "
                "point LLM_EXTRACTION_MODEL at a model that accepts it."
            ),
        )


class GraphExtractionReasoningEffortBamlError(CogneeConfigurationError):
    """``GRAPH_EXTRACTION_REASONING_EFFORT`` is set under the ``baml`` structured-output framework.

    Raised by ``extract_content_graph`` before the call: the BAML framework takes no
    per-call arguments, so the setting could not be applied.
    """

    def __init__(self, reasoning_effort: str) -> None:
        super().__init__(
            f"GRAPH_EXTRACTION_REASONING_EFFORT={reasoning_effort!r} cannot be applied with "
            'STRUCTURED_OUTPUT_FRAMEWORK="baml", which takes no per-call arguments, so graph '
            "extraction cannot run.",
            "GraphExtractionReasoningEffortBamlError",
            remediation=(
                "Unset GRAPH_EXTRACTION_REASONING_EFFORT, or use the default "
                "STRUCTURED_OUTPUT_FRAMEWORK=litellm_native."
            ),
        )
