"""Synchronous invocation with bounded retries for transient LLM failures."""

import logging
from time import perf_counter, sleep
from typing import TypeVar

import httpx
import requests
from langchain_core.exceptions import (
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.runnables import Runnable

from observability import count_llm_attempt

try:
    import httpx2
except ImportError:
    httpx2 = None


logger = logging.getLogger(__name__)
Input = TypeVar("Input")
Output = TypeVar("Output")

_TRANSIENT_ERRORS = (
    ConnectionError,
    TimeoutError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
    httpx.NetworkError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
)
if httpx2 is not None:
    _TRANSIENT_ERRORS += (
        httpx2.NetworkError,
        httpx2.TimeoutException,
        httpx2.RemoteProtocolError,
    )


class EmptyResponseError(ValueError):
    """The LLM returned no usable output."""


def require_text(response: object) -> str:
    """Return stripped text from a chat response or a string."""
    text = response if isinstance(response, str) else getattr(response, "text", None)
    if isinstance(text, str) and (stripped := text.strip()):
        return stripped
    raise EmptyResponseError("The LLM returned no usable text.")


def _is_retryable(error: Exception) -> bool:
    # HTTP libraries expose response.status_code, while Gemini exposes code.
    response = getattr(error, "response", None)
    for status in (
        getattr(response, "status_code", None),
        getattr(error, "status_code", None),
        getattr(error, "code", None),
    ):
        if isinstance(status, int) and 100 <= status <= 599:
            return status == 429 or 500 <= status <= 599
    if isinstance(error, requests.exceptions.SSLError):
        return False
    return isinstance(error, _TRANSIENT_ERRORS)


def invoke_with_retry(runnable: Runnable[Input, Output], messages: Input) -> Output:
    """Invoke a chat or structured-output runnable up to three times.

    Configure request timeouts on the client. With langchain-google-genai
    4.5.3 and google-genai 3.6.1, use max_retries=1 for one SDK attempt
    and an explicit timeout in seconds (for example, timeout=30.0).
    Avoid wrapping the runnable with LangChain's with_retry as well.
    """
    for attempt in range(1, 4):
        started = perf_counter()
        counter = count_llm_attempt(is_retry=attempt > 1)
        result = None
        try:
            if counter is None:
                result = runnable.invoke(messages)
            else:
                result = runnable.invoke(messages, config={"callbacks": [counter]})
            if result is None:
                raise EmptyResponseError("The LLM returned no response.")
        except Exception as error:
            latency_ms = (perf_counter() - started) * 1000
            retry = attempt < 3 and _is_retryable(error)
            logger.warning(
                "LLM invocation attempt=%d latency_ms=%.1f error_type=%s outcome=%s",
                attempt,
                latency_ms,
                type(error).__name__,
                "retrying" if retry else "failed",
            )
            if not retry:
                raise
            sleep(2 ** (attempt - 1))
        else:
            logger.info(
                "LLM invocation attempt=%d latency_ms=%.1f error_type=none outcome=success",
                attempt,
                (perf_counter() - started) * 1000,
            )
            return result
        finally:
            if counter is not None:
                try:
                    counter.finish(result)
                except Exception:
                    logger.warning("LLM token metadata could not be collected.")
