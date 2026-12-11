"""Asynchronous HTTP client: performs exactly ONE webhook POST attempt.

Responsibilities:
  * build headers (idempotency key, bearer auth, HMAC signature),
  * send the pre-serialised body with timeouts and WITHOUT following redirects,
  * enforce the acknowledgement deadline (ACK_TIMEOUT_SECONDS),
  * classify the outcome (via ``status_classifier`` / ``ack_validator``) by returning an
    ``AckResult`` or raising ``RetryableDeliveryError`` / ``PermanentDeliveryError``.

Retrying is NOT done here; that is ``delivery_service``'s job.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from .ack_validator import AckResult, invalid_ack, validate_acknowledgement
from .config import WebhookConfig
from .exceptions import DeliveryAttemptError, RetryableDeliveryError
from .logging_config import get_logger, log_event
from .models import FailureReason
from .signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, compute_signature
from .status_classifier import classify_http_error
from .timing import to_ms

USER_AGENT = "recipe-webhook-delivery/1.0"


class WebhookClient:
    """Sends one webhook attempt and reports the classified outcome.

    If you pass your own ``http_client`` the CALLER owns it and must close it; a client that
    this class creates itself is closed by :meth:`aclose`.
    """

    def __init__(
        self,
        config: WebhookConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Store configuration and timeout settings; the httpx client is created lazily."""
        self._config = config
        self._http = http_client
        # Remember whether WE created the httpx client, so aclose() only closes our own.
        self._owns_http = http_client is None
        self._clock = clock  # injectable so tests can control the signature timestamp
        self._log = get_logger()
        # Separate limits: connect (TCP/TLS handshake), read (waiting for response bytes),
        # write (sending the body) and pool (waiting for a free connection).
        self._timeout = httpx.Timeout(
            connect=config.http_connect_timeout,
            read=config.http_read_timeout,
            write=config.http_read_timeout,
            pool=config.http_connect_timeout,
        )
        # Extra codes the operator marked as temporary (e.g. 409), as a set for fast lookup.
        self._extra_retryable = frozenset(config.extra_retryable_status_codes)

    def _client(self) -> httpx.AsyncClient:
        """Return the httpx client, creating it lazily inside the running event loop."""
        if self._http is None:
            self._http = httpx.AsyncClient(follow_redirects=False)
        return self._http

    async def aclose(self) -> None:
        """Release network resources (open sockets / connection pool).

        Without this, connections stay open until garbage collection and Python warns about
        unclosed resources. Only a client created by this class is closed.
        """
        if self._http is not None and self._owns_http:
            await self._http.aclose()
            self._http = None

    # ------------------------------------------------------------------ headers
    def _build_headers(
        self, *, body: bytes, request_id: str, delivery_id: str, event_type: str, attempt: int
    ) -> dict[str, str]:
        """Assemble the request headers for one attempt."""
        cfg = self._config
        # Start from operator-supplied static headers; our own headers are applied AFTER so
        # they always win (reserved names are also rejected at configuration time).
        headers = dict(cfg.extra_headers)
        headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
                # The delivery_id is identical on every retry. Sending it as an idempotency
                # key lets the receiver recognise "this is the same delivery again" and
                # avoid processing the recipe twice.
                "Idempotency-Key": delivery_id,
                "X-Webhook-Delivery-Id": delivery_id,
                "X-Webhook-Request-Id": request_id,
                "X-Webhook-Event-Type": event_type,
                "X-Webhook-Attempt": str(attempt),  # informational only
            }
        )
        if cfg.webhook_auth_token is not None:
            # get_secret_value() is the only place the token is revealed; it goes into a
            # header and nowhere else (never into logs).
            headers["Authorization"] = f"Bearer {cfg.webhook_auth_token.get_secret_value()}"
        if cfg.webhook_signing_secret is not None:
            # A FRESH timestamp per attempt keeps late retries inside the receiver's replay
            # window, while the BODY (and therefore the payload) stays byte-identical.
            timestamp = int(self._clock())
            headers[TIMESTAMP_HEADER] = str(timestamp)
            headers[SIGNATURE_HEADER] = compute_signature(
                cfg.webhook_signing_secret.get_secret_value(), timestamp, body
            )
        return headers

    # --------------------------------------------------------------------- send
    async def send(
        self,
        *,
        url: str,
        body: bytes,
        request_id: str,
        delivery_id: str,
        event_type: str,
        attempt: int,
    ) -> AckResult:
        """Perform ONE POST and wait for a valid acknowledgement.

        Returns an ``AckResult`` on a valid ACK. Raises ``RetryableDeliveryError`` or
        ``PermanentDeliveryError`` otherwise. The whole attempt (connect + send + response +
        ACK body) must finish within ``ACK_TIMEOUT_SECONDS``.
        """
        headers = self._build_headers(
            body=body,
            request_id=request_id,
            delivery_id=delivery_id,
            event_type=event_type,
            attempt=attempt,
        )
        # Context shared by every log line of this attempt (no secrets, no body).
        context: dict[str, Any] = {
            "delivery_id": delivery_id,
            "request_id": request_id,
            "attempt_number": attempt,
        }
        started = time.monotonic()
        try:
            # asyncio.timeout is a WALL-CLOCK deadline for the whole block. It complements the
            # httpx connect/read timeouts, which alone would not stop a server that trickles
            # bytes forever. It is cancellation-safe and does not block the event loop.
            async with asyncio.timeout(self._config.ack_timeout_seconds):
                return await self._post_once(url, body, headers, delivery_id, context, started)
        except TimeoutError:
            # The deadline passed without a valid ACK -> retryable ("ACK timeout").
            raise RetryableDeliveryError(
                FailureReason.ACK_TIMEOUT, "acknowledgement not received within the deadline"
            ) from None

    async def _post_once(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        delivery_id: str,
        context: dict[str, Any],
        started: float,
    ) -> AckResult:
        """Do the HTTP exchange and convert every outcome into AckResult / attempt error."""
        try:
            # stream() lets us read the response body in limited chunks (oversize protection)
            # and skip the body entirely for error statuses.
            async with self._client().stream(
                "POST",
                url,
                content=body,  # the SAME bytes on every attempt (serialised once upstream)
                headers=headers,
                timeout=self._timeout,
                # Explicit per request, so redirects stay disabled even for an injected client
                # that was created with follow_redirects=True. A redirect could forward the
                # payload and Authorization header to another host.
                follow_redirects=False,
            ) as response:
                status = response.status_code
                log_event(
                    self._log, logging.INFO, "webhook_http_response_received",
                    **context, http_status=status, elapsed_ms=_elapsed_ms(started),
                )  # fmt: skip
                if 200 <= status < 300:
                    return await self._accept_2xx(response, status, delivery_id, context, started)
                # Non-2xx: classify by status only. The body is never read, logged or returned
                # because error pages may contain sensitive information.
                raise classify_http_error(
                    status, response.headers.get("Retry-After"), self._extra_retryable
                )
        except httpx.TimeoutException:
            # connect/read/write/pool timeout -> nothing was acknowledged -> retryable.
            raise RetryableDeliveryError(
                FailureReason.TIMEOUT, "HTTP connect/read timeout"
            ) from None
        except httpx.HTTPError as exc:
            # Connection refused/reset, DNS failure, TLS error, protocol error... all
            # "network" problems that are usually temporary. Only the CLASS name is kept: the
            # exception text can contain the URL or other details.
            raise RetryableDeliveryError(
                FailureReason.NETWORK_ERROR, f"network error ({type(exc).__name__})"
            ) from None

    async def _accept_2xx(
        self,
        response: httpx.Response,
        status: int,
        delivery_id: str,
        context: dict[str, Any],
        started: float,
    ) -> AckResult:
        """Validate a 2xx response as an acknowledgement and log the verdict."""
        try:
            if not self._config.ack_require_body:
                # Status-only contract (ACK_REQUIRE_BODY=false): any 2xx is an ACK.
                result = AckResult(status)
            else:
                data = await self._read_limited(response)
                result = validate_acknowledgement(self._config, status, data, delivery_id)
        except DeliveryAttemptError as exc:
            log_event(
                self._log, logging.WARNING, "webhook_ack_rejected",
                **context, http_status=status, error_category=exc.reason,
                elapsed_ms=_elapsed_ms(started),
            )  # fmt: skip
            raise
        log_event(
            self._log, logging.INFO, "webhook_ack_validated",
            **context, http_status=status, receiver_reported_duplicate=result.duplicate,
            elapsed_ms=_elapsed_ms(started),
        )  # fmt: skip
        return result

    async def _read_limited(self, response: httpx.Response) -> bytes:
        """Read the ACK body but refuse anything larger than MAX_ACK_BODY_BYTES."""
        limit = self._config.max_ack_body_bytes
        chunks: list[bytes] = []
        size = 0
        # Reading chunk by chunk (instead of response.read()) stops a malicious or broken
        # receiver from making us buffer gigabytes in memory.
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > limit:
                raise invalid_ack(
                    self._config, "acknowledgement body too large", response.status_code
                )
            chunks.append(chunk)
        return b"".join(chunks)


def _elapsed_ms(started: float) -> int:
    """Milliseconds since ``started`` (a time.monotonic() value)."""
    return to_ms(time.monotonic() - started)
