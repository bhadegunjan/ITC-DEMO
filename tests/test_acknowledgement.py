"""The acknowledgement contract: what counts as a valid ack and what to do otherwise."""

from __future__ import annotations

import json

import httpx
import pytest

from webhook_delivery.models import AttemptOutcome, DeliveryStatus, FailureReason

from .conftest import DELIVERY_ID, ack, reply

VALID = {"status": "acknowledged", "delivery_id": DELIVERY_ID}

INVALID_ACKS = {
    "empty-body": reply(200, text=""),
    "plain-text-ok": reply(200, text="OK"),
    "json-array": reply(200, json_body=[VALID]),
    "wrong-status-value": reply(200, json_body={**VALID, "status": "error"}),
    "missing-status": reply(200, json_body={"delivery_id": DELIVERY_ID}),
    "wrong-delivery-id": reply(200, json_body={**VALID, "delivery_id": "someone-else"}),
    "missing-delivery-id": reply(200, json_body={"status": "acknowledged"}),
    "http-202-not-200": reply(202, json_body=VALID),
    "http-204-no-content": reply(204),
}


async def test_valid_ack_succeeds(build_harness):
    h = build_harness(ack())
    result = await h.deliver()
    assert result.succeeded and not result.acknowledged_duplicate


async def test_successful_ack_stops_all_retries_immediately(build_harness):
    h = build_harness(reply(500), ack(), reply(500), max_attempts=5)
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2
    assert len(h.requests) == 2
    assert len(h.sleeps) == 1  # only the pause before attempt 2


async def test_http_200_alone_is_not_an_acknowledgement_by_default(build_harness):
    h = build_harness(reply(200, text="<html>proxy error page</html>"), max_attempts=2)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_ACKNOWLEDGEMENT


@pytest.mark.parametrize("name", INVALID_ACKS)
async def test_invalid_ack_is_retried_then_fails_when_exhausted(build_harness, name):
    h = build_harness(INVALID_ACKS[name], max_attempts=3)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_ACKNOWLEDGEMENT
    assert result.retries_exhausted and len(h.requests) == 3
    assert all(a.outcome is AttemptOutcome.RETRYABLE_FAILURE for a in result.attempts)


async def test_invalid_ack_followed_by_valid_ack_succeeds(build_harness):
    h = build_harness(INVALID_ACKS["plain-text-ok"], ack())
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2


@pytest.mark.parametrize("name", ["empty-body", "wrong-delivery-id", "http-202-not-200"])
async def test_invalid_ack_can_be_configured_as_permanent(build_harness, name):
    h = build_harness(INVALID_ACKS[name], ack(), invalid_ack_retryable=False)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_ACKNOWLEDGEMENT
    assert len(h.requests) == 1 and not result.retries_exhausted
    assert result.attempts[0].outcome is AttemptOutcome.PERMANENT_FAILURE


def padded_ack(size: int):
    """A perfectly VALID acknowledgement, padded with ``size`` extra bytes."""

    def step(request):
        delivery_id = json.loads(request.content)["delivery_id"]
        body = {"status": "acknowledged", "delivery_id": delivery_id, "pad": "x" * size}
        return httpx.Response(200, json=body)

    return step


async def test_oversized_ack_body_is_invalid_even_if_otherwise_valid(build_harness):
    h = build_harness(padded_ack(500), max_ack_body_bytes=64, max_attempts=1)
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_ACKNOWLEDGEMENT


async def test_ack_body_within_the_limit_is_accepted(build_harness):
    h = build_harness(padded_ack(500), max_ack_body_bytes=4096)
    assert (await h.deliver()).succeeded


@pytest.mark.parametrize(
    "step", [reply(200, text=""), reply(202), reply(204), reply(200, text="whatever")]
)
async def test_status_only_contract_accepts_any_2xx(build_harness, step):
    h = build_harness(step, ack_require_body=False)
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 1


async def test_status_only_contract_still_rejects_non_2xx(build_harness):
    h = build_harness(reply(500), reply(200), ack_require_body=False)
    result = await h.deliver()
    assert result.succeeded and result.attempts_made == 2


async def test_custom_ack_status_value(build_harness):
    step = reply(200, json_body={"status": "ok", "delivery_id": DELIVERY_ID})
    h = build_harness(step, ack_success_status="ok")
    assert (await h.deliver()).succeeded


async def test_receiver_reported_duplicate_is_still_success(build_harness):
    h = build_harness(ack(duplicate=True))
    result = await h.deliver()
    assert result.succeeded and result.acknowledged_duplicate is True
