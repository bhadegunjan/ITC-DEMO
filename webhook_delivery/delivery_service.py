"""Delivery service: public entry points, idempotency and the lifecycle of one delivery.

Flow (see README for the diagram)::

    prepare payload (payload_builder) -> validate URL -> dedup check (idempotency)
        -> run attempts (attempt_runner: send POST -> valid ACK? -> retry / SUCCESS / FAILED)

Key guarantees:
  * ``delivery_id`` and the serialised payload bytes are identical on every attempt.
  * SUCCESS is only ever reported after a VALID acknowledgement.
  * Retries are bounded (MAX_ATTEMPTS, which INCLUDES the first attempt).
  * Delivery problems are RETURNED as a ``DeliveryResult``; only caller bugs raise.

Payload preparation lives in ``payload_builder`` and the retry loop in ``attempt_runner``.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from types import TracebackType
from typing import Any
from urllib.parse import urlsplit

from .attempt_runner import AttemptRunner
from .client import WebhookClient
from .config import WebhookConfig
from .exceptions import ConfigurationError, InvalidWebhookURLError
from .idempotency import IdempotencyStore
from .logging_config import get_logger, log_event, register_secret
from .models import DeliveryResult, DeliveryStatus, FailureReason, WebhookPayload
from .payload_builder import prepare_payload
from .retry_policy import RetryPolicy
from .url_validation import validate_webhook_url

DEFAULT_EVENT_TYPE = "recipe.generated"
# Event type for the "Generate More" button: the external backend has generated ADDITIONAL
# recipes and wants them delivered. It is sent in the JSON body ("event_type") and in the
# X-Webhook-Event-Type header by the existing delivery flow.
GENERATE_MORE_EVENT_TYPE = "recipe.generate_more"


def generate_delivery_id() -> str:
    """Create a new unique delivery id (``dlv_<32 hex chars>``).

    Prefer passing a deterministic id derived from the persisted record (e.g.
    ``recipe-<record id>``): if the caller crashes and re-drives the delivery it can then
    reuse the SAME id, which is what makes receiver-side de-duplication work.
    """
    return f"dlv_{uuid.uuid4().hex}"


def _register_config_secrets(config: WebhookConfig) -> None:
    """Tell the logger which configured values are secret so they are always scrubbed."""
    for secret in (config.webhook_auth_token, config.webhook_signing_secret):
        if secret is not None:
            register_secret(secret.get_secret_value())
    for value in config.extra_headers.values():
        register_secret(value)


class WebhookDeliveryService:
    """At-least-once, acknowledgement-based webhook delivery with in-process dedup.

    Use one instance per process: it owns the connection pool and the idempotency state.
    Close it with ``await service.aclose()`` or ``async with WebhookDeliveryService(...)``.
    """

    def __init__(
        self,
        config: WebhookConfig,
        *,
        client: WebhookClient | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Wire the client, retry policy, attempt runner, idempotency store and redaction."""
        self._config = config
        self._client = client or WebhookClient(config)
        self._policy = retry_policy or RetryPolicy.from_config(config)
        self._now = now
        # asyncio.sleep suspends ONLY this coroutine; the event loop keeps serving others.
        # It is injectable so tests can run without really waiting.
        self._runner = AttemptRunner(
            client=self._client,
            policy=self._policy,
            config=config,
            sleep=sleep,
            now=now,
            monotonic=monotonic,
        )
        self._log: logging.Logger = get_logger()
        self._store = IdempotencyStore(
            max_entries=config.idempotency_cache_max_entries,
            ttl_seconds=config.idempotency_cache_ttl_seconds,
            monotonic=monotonic,
        )
        _register_config_secrets(config)

    # ----------------------------------------------------------- lifecycle
    @property
    def pending_deliveries(self) -> int:
        """Number of deliveries currently in progress."""
        return self._store.in_flight_count

    async def aclose(self) -> None:
        """Cancel running deliveries and release network resources.

        Resources must be closed explicitly: otherwise sockets stay open, background
        retry tasks keep running after shutdown, and Python reports "unclosed" warnings.
        """
        await self._store.cancel_in_flight()
        await self._client.aclose()

    async def __aenter__(self) -> WebhookDeliveryService:
        """Enter the async context manager and return this service."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the service on leaving the async context manager."""
        await self.aclose()  # runs even when the body raised or was cancelled

    # ------------------------------------------------------------ public API
    async def deliver(
        self,
        recipe_response: dict[str, Any],
        request_id: str,
        delivery_id: str | None = None,
        webhook_url: str | None = None,
        *,
        event_type: str = DEFAULT_EVENT_TYPE,
    ) -> DeliveryResult:
        """Deliver one already-persisted recipe response to the frontend.

        ``delivery_id`` is generated when omitted (note: a generated id cannot be reused by
        the caller to re-drive the same delivery later). ``webhook_url`` defaults to
        ``FRONTEND_WEBHOOK_URL`` from the configuration.

        Raises (before any network I/O): ``ConfigurationError`` (no URL anywhere),
        ``InvalidPayloadError``, ``DeliveryConflictError``. An INVALID URL and every
        delivery problem are returned as a ``DeliveryResult`` with ``status=FAILED``.
        Cancelling the awaiting caller does not abort a delivery that is already running;
        use ``aclose()`` to cancel deliveries.
        """
        # 1. Where to send? An explicit argument wins over the configured default.
        target = webhook_url if webhook_url is not None else self._config.frontend_webhook_url
        if target is None:
            raise ConfigurationError("no webhook URL: pass webhook_url or set FRONTEND_WEBHOOK_URL")

        # 2. Generate the delivery id once. It never changes for this delivery.
        generated = delivery_id is None
        delivery_id = delivery_id or generate_delivery_id()

        # 3. Validate and serialise ONCE (payload_builder). Bad ids / empty or non-JSON recipe
        #    are caller bugs. Every retry re-sends exactly these bytes, so the receiver sees
        #    an identical payload each time (no new timestamp, no re-ordered keys).
        prepared = prepare_payload(
            recipe_response=recipe_response,
            request_id=request_id,
            delivery_id=delivery_id,
            event_type=event_type,
            timestamp=self._now(),
            target=target,
        )
        payload, body, fp = prepared.payload, prepared.body, prepared.content_fingerprint

        # 4. Validate the destination. An invalid URL can never work, so it is a PERMANENT
        #    failure: nothing is sent and nothing is retried.
        try:
            url = validate_webhook_url(target, strict=self._config.strict_security)
        except InvalidWebhookURLError:
            return self._invalid_url_result(payload)

        # 5. Idempotency: join a running delivery of the same id, or reuse a recent success.
        cached, running = self._store.lookup(delivery_id, fp)  # may raise DeliveryConflictError
        if cached is not None:
            self._log_duplicate(payload, url, "completed_cache")
            return cached.model_copy(update={"duplicate_suppressed": True})
        if running is not None:
            self._log_duplicate(payload, url, "in_flight")
            # shield(): if THIS caller is cancelled, the shared delivery keeps running for
            # the others instead of being cancelled underneath them.
            shared = await asyncio.shield(running)
            return shared.model_copy(update={"duplicate_suppressed": True})

        # 6. First caller for this id: run the delivery as a task and register it.
        task = asyncio.create_task(self._run(payload, url, body, fp, generated))
        task.add_done_callback(_consume_exception)
        self._store.register(delivery_id, fp, task)
        return await asyncio.shield(task)

    # ------------------------------------------------------------ internals
    def _log_duplicate(self, payload: WebhookPayload, url: str, source: str) -> None:
        """Log that a duplicate delivery was suppressed and where the match came from."""
        log_event(
            self._log, logging.INFO, "webhook_duplicate_suppressed",
            request_id=payload.request_id, delivery_id=payload.delivery_id,
            source=source, webhook_host=urlsplit(url).hostname,
        )  # fmt: skip

    def _invalid_url_result(self, payload: WebhookPayload) -> DeliveryResult:
        """Build the FAILED result for an unusable URL (no attempt was made)."""
        now = self._now()
        # The URL is deliberately NOT logged: an invalid URL may contain credentials.
        log_event(
            self._log, logging.ERROR, "webhook_permanent_failure",
            request_id=payload.request_id, delivery_id=payload.delivery_id,
            attempt_number=0, error_category=FailureReason.INVALID_WEBHOOK_URL,
        )  # fmt: skip
        return DeliveryResult(
            status=DeliveryStatus.FAILED,
            request_id=payload.request_id,
            delivery_id=payload.delivery_id,
            attempts_made=0,
            max_attempts=self._policy.max_attempts,
            attempts=[],
            failure_reason=FailureReason.INVALID_WEBHOOK_URL,
            started_at=now,
            finished_at=now,
            total_duration_seconds=0.0,
        )

    async def _run(
        self, payload: WebhookPayload, url: str, body: bytes, fp: str, generated: bool
    ) -> DeliveryResult:
        """Run the attempts (via AttemptRunner) and keep the idempotency store consistent."""
        try:
            result = await self._runner.run(payload, url, body, generated)
            self._store.complete(payload.delivery_id, fp, result)  # caches successes only
            return result
        finally:
            # Always forget the in-flight entry (success, failure, error OR cancellation),
            # otherwise a later call would wait forever on a dead task.
            self._store.release(payload.delivery_id)


def _consume_exception(task: asyncio.Task[Any]) -> None:
    """Mark a task's exception as retrieved so abandoned tasks do not warn at shutdown."""
    if not task.cancelled():
        task.exception()


# ----------------------------------------------------------- module-level API
_default_service: WebhookDeliveryService | None = None


def get_default_service() -> WebhookDeliveryService:
    """Lazily build the process-wide service from ``.env`` + environment variables.

    Reusing one instance matters: it owns the connection pool and the idempotency state.
    Call it from inside a running event loop (i.e. on the first delivery).
    """
    global _default_service
    if _default_service is None:
        _default_service = WebhookDeliveryService(WebhookConfig.load())
    return _default_service


async def shutdown_default_service() -> None:
    """Close the shared service (call from your application's shutdown hook)."""
    global _default_service
    if _default_service is not None:
        service, _default_service = _default_service, None
        await service.aclose()


async def deliver_recipe_webhook(
    recipe_response: dict[str, Any],
    request_id: str,
    delivery_id: str | None = None,
    webhook_url: str | None = None,
    *,
    event_type: str = DEFAULT_EVENT_TYPE,
    service: WebhookDeliveryService | None = None,
) -> DeliveryResult:
    """Public entry point. Call ONLY after the recipe response has been persisted.

    ``delivery_id`` is generated when omitted; ``webhook_url`` defaults to
    ``FRONTEND_WEBHOOK_URL``. Pass ``service=`` to use your own configured instance.
    """
    return await (service or get_default_service()).deliver(
        recipe_response, request_id, delivery_id, webhook_url, event_type=event_type
    )

async def deliver_generate_more_webhook(
    recipe_response: dict[str, Any],
    request_id: str,
    delivery_id: str | None = None,
    webhook_url: str | None = None,
    *,
    service: WebhookDeliveryService | None = None,
) -> DeliveryResult:
    """Deliver the ADDITIONAL recipes generated after a user clicked "Generate More".

    A thin wrapper around :func:`deliver_recipe_webhook` that fixes the event type to
    ``recipe.generate_more``. It reuses the existing flow unchanged: HTTP POST, ACK
    validation, ACK timeout, retries with backoff, failure classification and logging.

    ``delivery_id`` is generated (unique per delivery) when omitted and stays the same across
    all retries of that delivery. If you pass your own, make it unique per Generate More
    click (e.g. ``f"generate-more-{click_id}"``): reusing one id for a different payload
    raises ``DeliveryConflictError`` and a repeated id for an identical payload is treated
    as the same delivery (duplicate suppression).
    """
    return await deliver_recipe_webhook(
        recipe_response,
        request_id,
        delivery_id,
        webhook_url,
        event_type=GENERATE_MORE_EVENT_TYPE,  # the only difference from the normal delivery
        service=service,
    )
