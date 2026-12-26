"""Shared tenacity retry policy for embedding calls.

The mirror of ``cognee.infrastructure.llm.retry_config`` for the embedding side:
each engine keeps its own terminal error classes at the decorator, while the rules
every engine needs -- a spend cap cannot clear by retrying, and when to stop
retrying -- live here.

Budget exhaustion cannot be recognised by exception class:

* ``litellm.BudgetExceededError`` subclasses plain ``Exception``, so no base
  class in a type tuple can match it;
* against a LiteLLM *proxy* -- the deployment where budgets are configured at
  all -- the client never receives that class. The proxy raises it server-side
  and the client-side litellm maps the status to an ordinary ``RateLimitError``;
* the engines re-raise provider failures as ``EmbeddingException(...) from
  error``, which hides the provider class from ``retry_if_not_exception_type``
  even when the class would have matched.

``is_budget_exhausted_error`` classifies on the signals that survive all three
(a 402 status, litellm's own class, the proxy's ``budget_exceeded`` body, and
the provider's budget sentence) and walks the ``__cause__`` chain, so it is
applied as a predicate rather than as a type tuple.

A missing provider SDK is classified the same way. litellm does not raise the
``ImportError`` itself: ``boto3`` missing for bedrock / sagemaker, or
``google-auth`` for vertex_ai, surfaces as an ``APIConnectionError`` (status 500)
raised *while handling* the ``ImportError``, so the ``ImportError`` is that link's
``__context__``, not its ``__cause__``. The engine then wraps the connection error
in ``EmbeddingException``. ``is_missing_package_error`` walks ``__cause__`` and
looks one ``__context__`` step down at each link, which covers exactly that shape.
"""

import math
import os

import httpx
from tenacity import retry_if_exception, stop_after_attempt, stop_after_delay

from cognee.infrastructure.llm.exceptions import (
    LLMPaymentRequiredError,
    is_budget_exhausted_error,
)

# LiteLLM can queue requests behind 500 connections per host. The wait for a
# connection has its own timeout, so a request that waited long is still sent
# with its full read timeout. Three silent reads plus backoff take about 187 s
# when there is no queue and the connections open promptly.
EMBEDDING_POOL_TIMEOUT_SECONDS = 600.0


def get_embedding_http_timeout() -> httpx.Timeout:
    """Time out the wait for a connection and stalled I/O separately."""
    try:
        timeout = float(os.getenv("EMBEDDING_ATTEMPT_TIMEOUT", "60"))
    except ValueError as error:
        raise ValueError(
            "EMBEDDING_ATTEMPT_TIMEOUT must be a finite positive number of seconds"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("EMBEDDING_ATTEMPT_TIMEOUT must be a finite positive number of seconds")
    return httpx.Timeout(timeout, pool=EMBEDDING_POOL_TIMEOUT_SECONDS)


def embedding_attempt_deadline(timeout: httpx.Timeout) -> float:
    """Total backstop per attempt: the pool wait plus connect, write and read at their limits."""
    return timeout.pool + timeout.connect + timeout.write + timeout.read


def embedding_timeout_message(timeout: httpx.Timeout) -> str:
    """Name the setting a slow endpoint needs, next to the connectivity check."""
    return (
        f"Embedding request timed out (no response within EMBEDDING_ATTEMPT_TIMEOUT="
        f"{timeout.read:g}s, or no free connection within {timeout.pool:g}s). Check "
        "EMBEDDING_ENDPOINT connectivity, or raise EMBEDDING_ATTEMPT_TIMEOUT for a slow endpoint."
    )


def is_missing_package_error(error: BaseException) -> bool:
    """Whether *error* failed on a package that is not installed.

    True for an ``ImportError`` anywhere down the ``__cause__`` chain, or one that a
    link was raised while handling (its direct ``__context__``): litellm's
    ``APIConnectionError`` for a missing provider SDK has that shape. Deeper
    ``__context__`` links are not followed, so an unrelated error raised while
    handling a stray ``ImportError`` is not misclassified.
    """
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ImportError) or isinstance(current.__context__, ImportError):
            return True
        current = current.__cause__
    return False


def embedding_retry_condition(*terminal_types: type[BaseException]) -> retry_if_exception:
    """Retry transient failures, but never *terminal_types*, budget exhaustion or a missing package.

    ``LLMPaymentRequiredError`` is terminal for every engine, so an engine that
    converts a budget rejection into the actionable 402 itself does not then run
    the backoff ladder on its own exception.
    """
    non_retryable: tuple[type[BaseException], ...] = (LLMPaymentRequiredError, *terminal_types)

    def should_retry(error: BaseException) -> bool:
        if isinstance(error, non_retryable):
            return False
        return not (is_budget_exhausted_error(error) or is_missing_package_error(error))

    return retry_if_exception(should_retry)


EMBEDDING_MIN_RETRY_ATTEMPTS = 3
EMBEDDING_MIN_RETRY_SECONDS = 128

# Stop retrying only once BOTH floors are met. The wait for a request slot or a rate
# token happens inside the retried call, so a time floor alone would leave a request
# that queued past it with a single attempt.
embedding_retry_stop_condition = stop_after_attempt(
    EMBEDDING_MIN_RETRY_ATTEMPTS
) & stop_after_delay(EMBEDDING_MIN_RETRY_SECONDS)
