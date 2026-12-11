"""Attempt runner: the retry loop for ONE delivery and the construction of its final result.

Owns the sequence "send -> classify -> record -> log -> wait -> retry or finish". It does not
know about idempotency, URL validation or the public API (that is ``delivery_service``), and it
delegates HTTP to ``client`` and backoff arithmetic to ``retry_policy``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlsplit

from .ack_validator import AckResult
from .client import WebhookClient
from .config import WebhookConfig
from .exceptions import DeliveryAttemptError, RetryableDeliveryError
from .logging_config import get_logger, log_event
from .models import (
    AttemptOutcome,
    AttemptRecord,
    DeliveryResult,
    DeliveryStatus,
    FailureReason,
    WebhookPayload,
)
from .retry_policy import RetryPolicy
from .timing import to_ms


@dataclass
class _RunState:
    """Mutable bookkeeping of one delivery run: payload, start times and attempt records."""

    payload: WebhookPayload
    started_at: datetime
    started: float
    attempts: list[AttemptRecord] = field(default_factory=list)

    @property
    def ids(self) -> dict[str, str]:
        """The correlation ids attached to every log line of this run."""
        return {
            "request_id": self.payload.request_id,
            "delivery_id": self.payload.delivery_id,
        }


class AttemptRunner:
    """Runs the bounded attempt loop for one delivery and returns its ``DeliveryResult``."""

    def __init__(
        self,
        *,
        client: WebhookClient,
        policy: RetryPolicy,
        config: WebhookConfig,
        sleep: Callable[[float], Awaitable[None]],
        now: Callable[[], datetime],
        monotonic: Callable[[], float],
    ) -> None:
        """Store the collaborators; clocks and sleep are injectable so tests need not wait."""
        self._client = client
        self._policy = policy
        self._config = config
        self._sleep = sleep
        self._now = now
        self._monotonic = monotonic
        self._log: logging.Logger = get_logger()

    async def run(
        self, payload: WebhookPayload, url: str, body: bytes, generated: bool
    ) -> DeliveryResult:
        """Try to deliver, retrying retryable failures until success or the budget is used."""
        policy = self._policy
        state = _RunState(payload, started_at=self._now(), started=self._monotonic())
        log_event(
            self._log, logging.INFO, "webhook_delivery_started",
            **state.ids, max_attempts=policy.max_attempts, webhook_host=urlsplit(url).hostname,
            size_bytes=len(body), delivery_id_generated=generated,
        )  # fmt: skip

        # range(1, max_attempts + 1): attempt 1 is the INITIAL delivery, so max_attempts
        # counts it. The loop can never run more than max_attempts times -> no infinite retries.
        for attempt in range(1, policy.max_attempts + 1):
            attempt_started = self._monotonic()
            log_event(
                self._log, logging.INFO, "webhook_attempt_started",
                **state.ids, attempt_number=attempt, max_attempts=policy.max_attempts,
            )  # fmt: skip
            try:
                ack = await self._client.send(
                    url=url,
                    body=body,  # same bytes every time
                    request_id=payload.request_id,
                    delivery_id=payload.delivery_id,  # same id every time (idempotency key)
                    event_type=payload.event_type,
                    attempt=attempt,
                )
            except DeliveryAttemptError as exc:
                duration = self._monotonic() - attempt_started
                result = await self._handle_attempt_error(state, attempt, exc, duration)
                if result is not None:
                    return result  # permanent failure or retries exhausted
            except Exception as exc:
                duration = self._monotonic() - attempt_started
                return self._handle_unexpected_error(state, attempt, exc, duration)
            else:
                # No exception means a VALID acknowledgement was received: stop immediately.
                duration = self._monotonic() - attempt_started
                return self._handle_ack(state, attempt, ack, duration)
        raise RuntimeError("unreachable: the attempt loop always returns")  # pragma: no cover

    # ------------------------------------------------------------ attempt outcomes
    async def _handle_attempt_error(
        self, state: _RunState, attempt: int, exc: DeliveryAttemptError, duration: float
    ) -> DeliveryResult | None:
        """Record a failed attempt; return the final result, or ``None`` if a retry is scheduled."""
        policy = self._policy
        # Permanent failures stop immediately, unless the operator explicitly opted in to
        # retrying them (RETRY_PERMANENT_FAILURES=true).
        retry_allowed = (
            isinstance(exc, RetryableDeliveryError) or self._config.retry_permanent_failures
        )
        if not retry_allowed:
            self._record(
                state, attempt, AttemptOutcome.PERMANENT_FAILURE, duration,
                reason=exc.reason, status_code=exc.status_code,
            )  # fmt: skip
            log_event(
                self._log, logging.ERROR, "webhook_permanent_failure",
                **state.ids, attempt_number=attempt, http_status=exc.status_code,
                error_category=exc.reason, elapsed_ms=to_ms(duration),
            )  # fmt: skip
            return self._finish(
                state, status=DeliveryStatus.FAILED, reason=exc.reason,
                status_code=exc.status_code, exhausted=False,
            )  # fmt: skip

        # Retryable path. Is there still budget for another attempt?
        delay = (
            policy.compute_delay(attempt, exc.retry_after) if policy.should_retry(attempt) else None
        )
        self._record(
            state, attempt, AttemptOutcome.RETRYABLE_FAILURE, duration,
            reason=exc.reason, status_code=exc.status_code, retry_delay=delay,
        )  # fmt: skip
        if delay is None:
            # Out of attempts: this is the FINAL failure.
            log_event(
                self._log, logging.ERROR, "webhook_retry_exhausted",
                **state.ids, attempt_number=attempt, max_attempts=policy.max_attempts,
                http_status=exc.status_code, error_category=exc.reason,
                elapsed_ms=to_ms(duration),
            )  # fmt: skip
            return self._finish(
                state, status=DeliveryStatus.FAILED, reason=exc.reason,
                status_code=exc.status_code, exhausted=True,
            )  # fmt: skip
        log_event(
            self._log, logging.WARNING, "webhook_retry_scheduled",
            **state.ids, attempt_number=attempt, max_attempts=policy.max_attempts,
            http_status=exc.status_code, error_category=exc.reason,
            next_delay_seconds=round(delay, 3), retry_after_seconds=exc.retry_after,
            elapsed_ms=to_ms(duration),
        )  # fmt: skip
        await self._sleep(delay)  # non-blocking wait, then the caller loops to the next attempt
        return None

    def _handle_unexpected_error(
        self, state: _RunState, attempt: int, exc: Exception, duration: float
    ) -> DeliveryResult:
        """Record an unanticipated exception as a permanent failure (never retried blindly)."""
        # A bug or an exception type we did not anticipate. Do NOT retry blindly (it would
        # repeat the same bug) and do NOT crash the caller. CancelledError is a BaseException,
        # so it is intentionally NOT handled here and propagates normally.
        self._record(
            state, attempt, AttemptOutcome.PERMANENT_FAILURE, duration,
            reason=FailureReason.UNEXPECTED_ERROR,
        )  # fmt: skip
        log_event(
            self._log, logging.ERROR, "webhook_unexpected_error",
            **state.ids, attempt_number=attempt,
            error_category=FailureReason.UNEXPECTED_ERROR,
            error_type=type(exc).__name__, elapsed_ms=to_ms(duration),
        )  # fmt: skip  # class name only: the message may contain sensitive data
        return self._finish(
            state, status=DeliveryStatus.FAILED, reason=FailureReason.UNEXPECTED_ERROR,
            status_code=None, exhausted=False,
        )  # fmt: skip

    def _handle_ack(
        self, state: _RunState, attempt: int, ack: AckResult, duration: float
    ) -> DeliveryResult:
        """Record a valid acknowledgement and build the SUCCESS result."""
        self._record(
            state, attempt, AttemptOutcome.ACKNOWLEDGED, duration, status_code=ack.status_code
        )
        return self._finish(
            state, status=DeliveryStatus.SUCCESS, reason=None,
            status_code=ack.status_code, exhausted=False,
            acknowledged_duplicate=ack.duplicate,
        )  # fmt: skip

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _record(
        state: _RunState,
        attempt: int,
        outcome: AttemptOutcome,
        duration: float,
        *,
        reason: FailureReason | None = None,
        status_code: int | None = None,
        retry_delay: float | None = None,
    ) -> None:
        """Append the record of one finished attempt to the run state."""
        state.attempts.append(
            AttemptRecord(
                attempt_number=attempt,
                outcome=outcome,
                reason=reason,
                status_code=status_code,
                duration_seconds=duration,
                retry_delay_seconds=retry_delay,
            )
        )

    def _finish(
        self,
        state: _RunState,
        *,
        status: DeliveryStatus,
        reason: FailureReason | None,
        status_code: int | None,
        exhausted: bool,
        acknowledged_duplicate: bool = False,
    ) -> DeliveryResult:
        """Build the DeliveryResult and emit the final summary log line."""
        payload = state.payload
        total = self._monotonic() - state.started
        result = DeliveryResult(
            status=status,
            request_id=payload.request_id,
            delivery_id=payload.delivery_id,
            attempts_made=len(state.attempts),
            max_attempts=self._policy.max_attempts,
            attempts=state.attempts,
            failure_reason=reason,
            retries_exhausted=exhausted,
            final_status_code=status_code,
            acknowledged_duplicate=acknowledged_duplicate,
            started_at=state.started_at,
            finished_at=self._now(),
            total_duration_seconds=total,
        )
        succeeded = status is DeliveryStatus.SUCCESS
        log_event(
            self._log,
            logging.INFO if succeeded else logging.ERROR,
            "webhook_delivery_succeeded" if succeeded else "webhook_delivery_failed",
            request_id=payload.request_id, delivery_id=payload.delivery_id,
            status=status, attempt_number=len(state.attempts),
            max_attempts=self._policy.max_attempts,
            http_status=status_code, error_category=reason, retries_exhausted=exhausted,
            receiver_reported_duplicate=acknowledged_duplicate,
            elapsed_ms=to_ms(total),
        )  # fmt: skip
        return result
