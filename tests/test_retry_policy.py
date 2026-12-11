"""Backoff, jitter, Retry-After parsing and the meaning of MAX_ATTEMPTS."""

from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from webhook_delivery.models import DeliveryStatus
from webhook_delivery.retry_policy import RetryPolicy, parse_retry_after

from .conftest import ack, make_config, reply


def policy(**overrides) -> RetryPolicy:
    random_fn = overrides.pop("random_fn", lambda: 0.5)
    return RetryPolicy.from_config(make_config(**overrides), random_fn=random_fn)


def test_ceiling_grows_exponentially_then_caps():
    p = policy(initial_retry_delay_seconds=1, backoff_multiplier=2, max_retry_delay_seconds=10)
    assert [p.backoff_ceiling(n) for n in range(1, 7)] == [1, 2, 4, 8, 10, 10]


def test_ceiling_is_one_based():
    with pytest.raises(ValueError):
        policy().backoff_ceiling(0)


def test_jitter_bounds_are_half_to_full_ceiling():
    low = policy(initial_retry_delay_seconds=4, random_fn=lambda: 0.0)
    high = policy(initial_retry_delay_seconds=4, random_fn=lambda: 0.999999)
    assert low.compute_delay(1) == pytest.approx(2.0)
    assert high.compute_delay(1) == pytest.approx(4.0, rel=1e-5)
    assert low.compute_delay(2) == pytest.approx(4.0)  # ceiling 8 -> [4, 8]


def test_jitter_actually_varies_and_stays_in_bounds():
    p = RetryPolicy.from_config(  # real random.random
        make_config(initial_retry_delay_seconds=2, max_retry_delay_seconds=60)
    )
    samples = [p.compute_delay(3) for _ in range(500)]  # ceiling 8
    assert all(4.0 <= s <= 8.0 for s in samples)
    assert len({round(s, 6) for s in samples}) > 100
    assert 5.0 < statistics.mean(samples) < 7.0


def test_delay_never_exceeds_configured_maximum():
    p = RetryPolicy.from_config(
        make_config(initial_retry_delay_seconds=5, max_retry_delay_seconds=6)
    )
    assert all(p.compute_delay(n) <= 6 for n in range(1, 20) for _ in range(20))


def test_retry_after_raises_delay_but_never_lowers_it():
    p = policy(initial_retry_delay_seconds=1)  # attempt 1 -> 0.75
    assert p.compute_delay(1) == pytest.approx(0.75)
    assert p.compute_delay(1, retry_after=7) == 7
    assert p.compute_delay(1, retry_after=0.1) == pytest.approx(0.75)
    assert p.compute_delay(1, retry_after=None) == pytest.approx(0.75)


def test_retry_after_is_clamped_to_configured_cap():
    p = policy(retry_after_max_seconds=5)
    assert p.compute_delay(1, retry_after=99999) == 5


def test_parse_retry_after_delta_seconds():
    assert parse_retry_after("120") == 120.0
    assert parse_retry_after(" 3 ") == 3.0
    assert parse_retry_after("0") == 0.0


def test_parse_retry_after_http_date():
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    future = format_datetime(now + timedelta(seconds=45), usegmt=True)
    past = format_datetime(now - timedelta(seconds=45), usegmt=True)
    assert parse_retry_after(future, now=now) == pytest.approx(45)
    assert parse_retry_after(past, now=now) == 0.0


@pytest.mark.parametrize(
    "value", [None, "", "  ", "-5", "abc", "1.5", "99999999999", "Mon, 99 Foo 2026"]
)
def test_parse_retry_after_invalid_values_are_ignored(value):
    assert parse_retry_after(value) is None


def test_should_retry_counts_the_first_attempt():
    p = policy(max_attempts=3)
    assert [p.should_retry(n) for n in (1, 2, 3)] == [True, True, False]
    assert not policy(max_attempts=1).should_retry(1)


@pytest.mark.parametrize("max_attempts", [1, 2, 5])
async def test_max_attempts_includes_initial_attempt(build_harness, max_attempts):
    h = build_harness(reply(500), max_attempts=max_attempts)
    result = await h.deliver()
    assert len(h.requests) == max_attempts == result.attempts_made
    assert len(h.sleeps) == max_attempts - 1  # no sleep after the final attempt
    assert result.status is DeliveryStatus.FAILED and result.retries_exhausted


async def test_service_uses_backoff_schedule(build_harness):
    h = build_harness(reply(503), max_attempts=4)  # jitter fixed at 0.5 -> 0.75 * ceiling
    result = await h.deliver()
    assert h.sleeps == pytest.approx([0.375, 0.75, 1.5])
    assert [a.retry_delay_seconds for a in result.attempts] == pytest.approx(
        [0.375, 0.75, 1.5, None]
    )


async def test_no_retry_scheduled_after_success(build_harness):
    h = build_harness(reply(500), ack())
    await h.deliver()
    assert len(h.sleeps) == 1
