"""llm_client.py -- Part D, Task 1: Reliable chat-completion client for mock and live APIs.

Defaults to offline deterministic execution via mock_llm.post(). Supports optional
live mode via environment variables LLM_MODE, LLM_API_KEY, and LLM_API_URL
without hardcoding credentials.
"""

import os
import time
import warnings
import requests
import mock_llm


DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 30.0
MAX_RATE_LIMIT_RETRIES = 3
RETRY_DELAYS_SECONDS = (0.05, 0.10, 0.20)

_last_call_metadata: dict = {
    "mode": None,
    "model": DEFAULT_MODEL,
    "status_code": None,
    "finish_reason": None,
    "truncated": False,
    "attempts": 0,
    "retries_429": 0,
    "usage": {},
}


class LLMAPIError(RuntimeError):
    """Exception raised for non-retryable or exhausted HTTP/API errors."""

    def __init__(self, status_code: int | None, message: str) -> None:
        """Initialize the error with an optional HTTP status code and message."""
        self.status_code = status_code
        self.message = message
        prefix = f"HTTP {status_code}: " if status_code is not None else ""
        super().__init__(f"{prefix}{message}")


def get_last_metadata() -> dict:
    """Return a copy of metadata from the most recent call_llm() invocation."""
    return dict(_last_call_metadata)


def _resolve_runtime_config(
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[str, str, dict[str, str]]:
    """Resolve mode, target endpoint URL, and HTTP headers from environment variables."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode not in ("mock", "live"):
        raise ValueError(f"Unsupported LLM_MODE '{mode}'. Expected 'mock' or 'live'.")

    target_url = url if url is not None else os.getenv("LLM_API_URL", mock_llm.URL)

    if headers is not None:
        resolved_headers = dict(headers)
    else:
        api_key = os.getenv("LLM_API_KEY", "")
        if mode == "live" and not api_key.strip():
            raise LLMAPIError(
                401,
                "LLM_API_KEY environment variable must be set when LLM_MODE='live'.",
            )
        token = api_key if api_key.strip() else "mock-offline-token"
        resolved_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

    return mode, target_url, resolved_headers


def _extract_error_message(response) -> str:
    """Extract a readable error message from an HTTP response object."""
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if err:
                return str(err)
    except Exception:
        pass
    return getattr(response, "text", "") or "Unknown API error"


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    *,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    url: str | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    """Send a chat-completion request with 429 exponential backoff and return generated text.

    Retries ONLY on HTTP 429 up to 3 times with delays of 0.05s, 0.10s, and 0.20s.
    Raises LLMAPIError immediately on HTTP 400, 401, 404, or other client/server errors.
    Detects finish_reason == 'length' (recording truncated=True in get_last_metadata()
    and issuing a warning) while still returning the generated text string.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list of role/content dicts.")
    if timeout <= 0:
        raise ValueError("timeout must be positive.")

    mode, target_url, resolved_headers = _resolve_runtime_config(url=url, headers=headers)
    post_fn = mock_llm.post if mode == "mock" else requests.post

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    retries_429 = 0
    for attempt in range(1, MAX_RATE_LIMIT_RETRIES + 2):
        try:
            response = post_fn(
                target_url,
                headers=resolved_headers,
                json=payload,
                timeout=timeout,
            )
        except requests.Timeout as exc:
            raise LLMAPIError(None, f"Request timed out after {timeout}s.") from exc
        except requests.RequestException as exc:
            raise LLMAPIError(None, f"HTTP transport error: {exc}") from exc

        status = int(response.status_code)

        if status == 200:
            body = response.json()
            choice = body["choices"][0]
            content = str(choice["message"]["content"])
            finish_reason = choice.get("finish_reason")
            truncated = finish_reason == "length"

            _last_call_metadata.update(
                {
                    "mode": mode,
                    "model": body.get("model", model),
                    "status_code": status,
                    "finish_reason": finish_reason,
                    "truncated": truncated,
                    "attempts": attempt,
                    "retries_429": retries_429,
                    "usage": body.get("usage", {}),
                }
            )

            if truncated:
                warnings.warn(
                    f"LLM response truncated (finish_reason='length', max_tokens={max_tokens}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return content

        err_msg = _extract_error_message(response)

        if status == 429:
            if retries_429 < MAX_RATE_LIMIT_RETRIES:
                delay = RETRY_DELAYS_SECONDS[retries_429]
                retries_429 += 1
                time.sleep(delay)
                continue
            _last_call_metadata.update(
                {
                    "mode": mode,
                    "model": model,
                    "status_code": status,
                    "finish_reason": None,
                    "truncated": False,
                    "attempts": attempt,
                    "retries_429": retries_429,
                    "usage": {},
                }
            )
            raise LLMAPIError(429, f"Rate limit persisted after {retries_429} retries: {err_msg}")

        # Immediately fail on 400, 401, 404, or any other unexpected status
        _last_call_metadata.update(
            {
                "mode": mode,
                "model": model,
                "status_code": status,
                "finish_reason": None,
                "truncated": False,
                "attempts": attempt,
                "retries_429": retries_429,
                "usage": {},
            }
        )
        raise LLMAPIError(status, err_msg)

    raise LLMAPIError(None, "Unexpected termination of retry loop.")
