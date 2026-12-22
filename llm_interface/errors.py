from typing import Any, Dict, Mapping, Optional

TIMEOUT = "timeout"
LENGTH = "length"
CONTENT_FILTER = "content_filter"
PROVIDER_SPECIFIC = "provider_specific"
HTTP = "http"
CONNECTION = "connection"
RATE_LIMIT = "rate_limit"
SERVER = "server"  # the provider failed or is overloaded (5xx, 529); retried
REQUEST = "request"  # the provider rejected the request (other 4xx); not retried

# Worth repeating the same request after a delay
RETRYABLE = frozenset({TIMEOUT, CONNECTION, RATE_LIMIT, SERVER})

# Not the model's answer, so asking the model again cannot help
PROVIDER_FAILURES = RETRYABLE | {REQUEST, HTTP}


def error_type_for_status(status: int) -> str:
    """The error type for the HTTP status of a failed request."""
    if status in (408, 504):
        return TIMEOUT
    if status == 429:
        return RATE_LIMIT
    if 400 <= status < 500 and status != 409:
        return REQUEST
    return SERVER


def parse_retry_after(headers: Mapping[str, str]) -> Optional[float]:
    """The seconds a response asks to wait; None if it does not say, or gives a date."""
    for header, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        try:
            return float(headers[header]) * scale
        except (KeyError, ValueError):
            pass
    return None


def error_response(
    message: str,
    error_type: str,
    usage: Optional[Dict[str, int]] = None,
    retry_after: Optional[float] = None,
) -> Dict[str, Any]:
    """What a wrapper returns when there is no usable answer. LLMInterface logs it."""
    response = {
        "error": message,
        "error_type": error_type,
        "content": None,
        "done": False,
        "usage": usage,
    }
    if retry_after is not None:
        response["retry_after"] = retry_after
    return response


def refusal_response(
    refusal: str, usage: Optional[Dict[str, int]] = None
) -> Dict[str, Any]:
    """What a wrapper returns when the model refuses to answer."""
    return {"refusal": refusal, "content": None, "done": False, "usage": usage}
