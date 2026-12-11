"""Maps a non-2xx HTTP status to a retryable or permanent attempt error.

Rule of thumb used throughout:
  * RETRYABLE  = the problem is probably temporary on the receiver / network side.
  * PERMANENT  = the request itself (or our configuration) is wrong; repeating the identical
                 request cannot succeed, so retrying only wastes resources and can hammer
                 the frontend.
"""

from __future__ import annotations

from .exceptions import PermanentDeliveryError, RetryableDeliveryError
from .models import FailureReason
from .retry_policy import parse_retry_after


def classify_http_error(
    status: int,
    retry_after_header: str | None,
    extra_retryable: frozenset[int] = frozenset(),
) -> RetryableDeliveryError | PermanentDeliveryError:
    """Return the error describing a non-2xx response.

    Only the status code and the ``Retry-After`` header are inspected. The response BODY is
    never read here, so it can never leak into logs or results.
    """
    # 429 Too Many Requests: the receiver is healthy but wants us to slow down. Retry later,
    # and honour Retry-After because the server knows its own recovery time.
    if status == 429:
        return RetryableDeliveryError(
            FailureReason.RATE_LIMITED,
            "HTTP 429 rate limited",
            status_code=status,
            retry_after=parse_retry_after(retry_after_header),
        )
    # 408 Request Timeout: the server gave up waiting for us; a fresh attempt may work.
    if status == 408:
        return RetryableDeliveryError(
            FailureReason.REQUEST_TIMEOUT, "HTTP 408 request timeout", status_code=status
        )
    # 5xx (500, 502, 503, 504, ...): the SERVER failed, not our request. Usually temporary
    # (deploy, overload, restarting). 503 commonly carries a Retry-After hint.
    if 500 <= status < 600:
        return RetryableDeliveryError(
            FailureReason.SERVER_ERROR,
            f"HTTP {status} server error",
            status_code=status,
            retry_after=parse_retry_after(retry_after_header) if status == 503 else None,
        )
    # Operator-configured temporary codes (EXTRA_RETRYABLE_STATUS_CODES), e.g. 409 or 425.
    if status in extra_retryable:
        return RetryableDeliveryError(
            FailureReason.RETRYABLE_STATUS,
            f"HTTP {status} (configured as retryable)",
            status_code=status,
            retry_after=parse_retry_after(retry_after_header),
        )
    # 400 Bad Request: the frontend says our payload is malformed. Resending the SAME bytes
    # gives the SAME answer.
    if status == 400:
        return PermanentDeliveryError(
            FailureReason.BAD_REQUEST, "HTTP 400 bad request", status_code=status
        )
    # 401/403: credentials are wrong or not allowed. Retrying with the same credentials
    # cannot help and may trigger account lock-outs, so stop and let an operator fix it.
    if status in (401, 403):
        return PermanentDeliveryError(
            FailureReason.AUTH_REJECTED,
            f"HTTP {status} authentication rejected",
            status_code=status,
        )
    # 404/410: the webhook URL does not exist (or is gone). Almost always a configuration error.
    if status in (404, 410):
        return PermanentDeliveryError(
            FailureReason.NOT_FOUND, f"HTTP {status} webhook endpoint not found", status_code=status
        )
    # 3xx: we never follow redirects (a redirect could send the payload and credentials to a
    # different host), so a redirect is a configuration problem, not something to retry.
    if 300 <= status < 400:
        return PermanentDeliveryError(
            FailureReason.REDIRECT_NOT_ALLOWED,
            f"HTTP {status} redirect (redirects are never followed)",
            status_code=status,
        )
    # Every other 4xx (413, 422, ...): the request is unacceptable as sent.
    if 400 <= status < 500:
        return PermanentDeliveryError(
            FailureReason.CLIENT_ERROR, f"HTTP {status} client error", status_code=status
        )
    # 1xx or anything non-standard: we do not understand it, so do not guess.
    return PermanentDeliveryError(
        FailureReason.UNEXPECTED_STATUS, f"unexpected HTTP status {status}", status_code=status
    )
