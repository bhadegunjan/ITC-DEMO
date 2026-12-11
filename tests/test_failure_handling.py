"""Failure handling: timeouts, network errors, HTTP failure classification, exhaustion."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from webhook_delivery.models import AttemptOutcome, DeliveryStatus, FailureReason

from .conftest import (
    AUTH_TOKEN,
    RECIPE_MARKER,
    SIGNING_SECRET,
    ack,
    fail,
    log_lines,
    make_config,
    reply,
    slow,
)


async def test_connect_timeout_triggers_retry(build_harness):
    h = build_harness(fail(httpx.ConnectTimeout), ack())
    result = await h.deliver()
    assert result.status is DeliveryStatus.SUCCESS
    assert result.attempts_made == 2 and len(h.requests) == 2
    assert result.attempts[0].reason is FailureReason.TIMEOUT
    assert len(h.sleeps) == 1


async def test_read_timeout_triggers_retry(build_harness):
    h = build_harness(fail(httpx.ReadTimeout), ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts[0].reason is FailureReason.TIMEOUT


async def test_missing_ack_within_deadline_triggers_retry(build_harness):
    h = build_harness(slow(0.5), ack(), ack_timeout_seconds=0.05)
    result = await h.deliver()
    assert result.succeeded
    assert result.attempts_made == 2
    assert result.attempts[0].reason is FailureReason.ACK_TIMEOUT
    assert result.attempts[0].status_code is None


async def test_ack_arriving_before_deadline_is_accepted(build_harness):
    h = build_harness(slow(0.01), ack_timeout_seconds=1.0)
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 1


async def test_repeated_timeouts_exhaust_attempts_and_fail(build_harness):
    h = build_harness(fail(httpx.ConnectTimeout), max_attempts=3)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.TIMEOUT
    assert result.retries_exhausted and result.attempts_made == 3 == len(h.requests)


async def test_repeated_ack_deadline_misses_fail_after_max_attempts(build_harness):
    h = build_harness(slow(0.5), ack_timeout_seconds=0.02, max_attempts=2)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.ACK_TIMEOUT
    assert result.attempts_made == 2


async def test_configured_http_timeouts_are_applied_to_every_request(build_harness):
    h = build_harness(ack(), http_connect_timeout=1.25, http_read_timeout=3.5)
    await h.deliver()
    timeout = h.requests[0].extensions["timeout"]
    assert timeout["connect"] == 1.25
    assert timeout["read"] == 3.5


@pytest.mark.parametrize("ack_timeout", [0, -1])
def test_ack_timeout_must_be_positive(ack_timeout):
    with pytest.raises(ValueError):
        make_config(ack_timeout_seconds=ack_timeout)


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_5xx_is_retried(build_harness, status):
    h = build_harness(reply(status), ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2
    assert result.attempts[0].outcome is AttemptOutcome.RETRYABLE_FAILURE
    assert result.attempts[0].reason is FailureReason.SERVER_ERROR
    assert result.attempts[0].status_code == status


async def test_http_408_is_retried(build_harness):
    h = build_harness(reply(408), ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts[0].reason is FailureReason.REQUEST_TIMEOUT


async def test_429_is_retried(build_harness):
    h = build_harness(reply(429), ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts[0].reason is FailureReason.RATE_LIMITED
    assert h.sleeps == pytest.approx([0.375])  # no Retry-After -> normal backoff


async def test_429_retry_after_seconds_is_respected(build_harness):
    h = build_harness(reply(429, headers={"Retry-After": "7"}), ack())
    result = await h.deliver()
    assert result.succeeded
    assert h.sleeps == [7.0]
    assert result.attempts[0].retry_delay_seconds == 7.0


async def test_429_retry_after_http_date_is_respected(build_harness):
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    h = build_harness(reply(429, headers={"Retry-After": when}), ack())
    await h.deliver()
    assert 25 < h.sleeps[0] <= 30.5


async def test_503_retry_after_is_also_respected(build_harness):
    h = build_harness(reply(503, headers={"Retry-After": "4"}), ack())
    await h.deliver()
    assert h.sleeps == [4.0]


async def test_invalid_retry_after_falls_back_to_backoff(build_harness):
    h = build_harness(reply(429, headers={"Retry-After": "soon"}), ack())
    await h.deliver()
    assert h.sleeps == pytest.approx([0.375])


async def test_huge_retry_after_is_clamped(build_harness):
    h = build_harness(
        reply(429, headers={"Retry-After": "86400"}), ack(), retry_after_max_seconds=5
    )
    await h.deliver()
    assert h.sleeps == [5.0]


async def test_http_400_is_permanent(build_harness):
    h = build_harness(reply(400, text="bad"), ack())
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.BAD_REQUEST
    assert len(h.requests) == 1 and h.sleeps == []  # not retried
    assert not result.retries_exhausted
    assert result.attempts[0].outcome is AttemptOutcome.PERMANENT_FAILURE


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_are_permanent_and_logged_safely(build_harness, log_output, status):
    body = f"denied for token {AUTH_TOKEN} and secret {SIGNING_SECRET} {RECIPE_MARKER}"
    h = build_harness(reply(status, text=body), ack())
    result = await h.deliver()

    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.AUTH_REJECTED
    assert len(h.requests) == 1 and h.sleeps == []
    text = log_output.getvalue()
    assert "webhook_permanent_failure" in text
    for forbidden in (AUTH_TOKEN, SIGNING_SECRET, RECIPE_MARKER, "denied for token"):
        assert forbidden not in text
        assert forbidden not in result.model_dump_json()
    failure = next(r for r in log_lines(log_output) if r["event"] == "webhook_permanent_failure")
    assert failure["http_status"] == status and failure["error_category"] == "AUTH_REJECTED"


@pytest.mark.parametrize("status", [413, 422])
async def test_other_4xx_are_permanent(build_harness, status):
    h = build_harness(reply(status), ack())
    result = await h.deliver()
    assert result.failure_reason is FailureReason.CLIENT_ERROR
    assert len(h.requests) == 1


async def test_redirects_are_not_followed_and_are_permanent(build_harness):
    h = build_harness(reply(302, headers={"Location": "https://evil.example.com/steal"}), ack())
    result = await h.deliver()
    assert result.failure_reason is FailureReason.REDIRECT_NOT_ALLOWED
    assert len(h.requests) == 1  # the Location target was never contacted
    assert not result.retries_exhausted


@pytest.mark.parametrize("exc", [httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError])
async def test_network_errors_are_retried(build_harness, exc):
    h = build_harness(fail(exc), ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2
    assert result.attempts[0].reason is FailureReason.NETWORK_ERROR


async def test_retry_limit_exhaustion_marks_delivery_failed(build_harness, log_output):
    h = build_harness(reply(500), max_attempts=3)
    result = await h.deliver()

    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.SERVER_ERROR
    assert result.retries_exhausted is True
    assert result.attempts_made == 3 == len(h.requests) == result.max_attempts
    assert result.final_status_code == 500
    assert result.attempts[-1].retry_delay_seconds is None
    assert [r["event"] for r in log_lines(log_output)][-1] == "webhook_delivery_failed"


async def test_mixed_failures_then_success_stops_immediately(build_harness):
    h = build_harness(
        fail(httpx.ConnectError), reply(503), reply(429), ack(), reply(500), max_attempts=6
    )
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 4
    assert len(h.requests) == 4  # the trailing 500 was never requested
    assert [a.outcome for a in result.attempts][-1] is AttemptOutcome.ACKNOWLEDGED


async def test_error_response_bodies_are_never_read_into_results(build_harness):
    h = build_harness(reply(500, text="internal stack trace with PII"), max_attempts=1)
    result = await h.deliver()
    assert "PII" not in result.model_dump_json()


@pytest.mark.parametrize("status", [404, 410])
async def test_http_404_is_permanent_not_found(build_harness, status):
    h = build_harness(reply(status), ack())
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.NOT_FOUND
    assert len(h.requests) == 1 and h.sleeps == [] and not result.retries_exhausted


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_permanent_failures_are_never_retried_by_default(build_harness, status):
    h = build_harness(reply(status), ack(), max_attempts=5)
    result = await h.deliver()
    assert len(h.requests) == 1 and result.attempts_made == 1
    assert result.attempts[0].outcome is AttemptOutcome.PERMANENT_FAILURE


@pytest.mark.parametrize("status", [409, 425])
async def test_configured_extra_status_codes_are_retryable(build_harness, status):
    h = build_harness(reply(status), ack(), extra_retryable_status_codes=(409, 425))
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2
    assert result.attempts[0].reason is FailureReason.RETRYABLE_STATUS


async def test_unconfigured_extra_status_is_permanent(build_harness):
    h = build_harness(reply(409), ack())
    result = await h.deliver()
    assert result.failure_reason is FailureReason.CLIENT_ERROR and len(h.requests) == 1


async def test_permanent_failures_are_retried_only_when_explicitly_configured(build_harness):
    h = build_harness(reply(401), reply(401), ack(), retry_permanent_failures=True)
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 3
    assert [a.reason for a in result.attempts[:2]] == [FailureReason.AUTH_REJECTED] * 2


async def test_configured_permanent_retries_are_still_bounded(build_harness):
    h = build_harness(reply(400), retry_permanent_failures=True, max_attempts=3)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED and len(h.requests) == 3
    assert result.retries_exhausted is True
