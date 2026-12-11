"""Same payload / ids across retries, byte-identical bodies, and in-process duplicate safety."""

from __future__ import annotations

import asyncio
import itertools
import json

import pytest

from webhook_delivery.exceptions import DeliveryConflictError
from webhook_delivery.models import DeliveryStatus
from webhook_delivery.signing import verify_signature

from .conftest import DELIVERY_ID, REQUEST_ID, SIGNING_SECRET, ack, reply, sample_recipe, slow


async def test_same_ids_and_payload_reused_across_retries(build_harness):
    h = build_harness(reply(500), reply(429), reply(503), ack(), max_attempts=5)
    result = await h.deliver()
    assert result.succeeded and len(h.requests) == 4

    documents = [json.loads(r.content) for r in h.requests]
    assert {d["request_id"] for d in documents} == {REQUEST_ID}
    assert {d["delivery_id"] for d in documents} == {DELIVERY_ID}
    assert {d["timestamp"] for d in documents} == {documents[0]["timestamp"]}
    assert all(d["recipe_response"] == sample_recipe() for d in documents)
    assert {r.headers["idempotency-key"] for r in h.requests} == {DELIVERY_ID}
    assert [r.headers["x-webhook-attempt"] for r in h.requests] == ["1", "2", "3", "4"]


async def test_request_body_is_byte_identical_on_every_attempt(build_harness):
    h = build_harness(reply(500), reply(500), ack())
    await h.deliver()
    assert len({r.content for r in h.requests}) == 1


async def test_signature_timestamp_is_refreshed_per_attempt_while_body_is_unchanged(build_harness):
    ticks = itertools.count(1_700_000_000, 100)
    h = build_harness(reply(500), reply(500), ack(), clock=lambda: float(next(ticks)))
    await h.deliver()

    stamps = [r.headers["x-webhook-timestamp"] for r in h.requests]
    assert len(set(stamps)) == 3
    for request, stamp in zip(h.requests, stamps, strict=True):
        assert verify_signature(
            SIGNING_SECRET,
            request.content,
            stamp,
            request.headers["x-webhook-signature"],
            now=float(stamp),
        )
    assert len({r.content for r in h.requests}) == 1


async def test_concurrent_duplicate_calls_share_one_delivery(build_harness):
    h = build_harness(slow(0.05))
    results = await asyncio.gather(*(h.deliver() for _ in range(20)))

    assert len(h.requests) == 1  # only ONE HTTP request for 20 concurrent callers
    assert all(r.status is DeliveryStatus.SUCCESS for r in results)
    assert sum(r.duplicate_suppressed for r in results) == 19
    assert {r.attempts_made for r in results} == {1}


async def test_concurrent_duplicates_share_retries_too(build_harness):
    h = build_harness(reply(500), ack())
    first, second = await asyncio.gather(h.deliver(), h.deliver())
    assert len(h.requests) == 2  # one retry sequence, not two
    assert first.succeeded and second.succeeded
    assert {first.duplicate_suppressed, second.duplicate_suppressed} == {False, True}


async def test_distinct_delivery_ids_are_independent(build_harness):
    h = build_harness(slow(0.01))
    results = await asyncio.gather(*(h.deliver(delivery_id=f"dlv-{i}") for i in range(5)))
    assert len(h.requests) == 5
    assert not any(r.duplicate_suppressed for r in results)


async def test_recent_success_is_not_resent(build_harness):
    h = build_harness(ack())
    first = await h.deliver()
    second = await h.deliver()
    assert len(h.requests) == 1
    assert not first.duplicate_suppressed and second.duplicate_suppressed
    assert second.status is DeliveryStatus.SUCCESS


async def test_same_delivery_id_with_different_payload_is_a_conflict(build_harness):
    h = build_harness(ack())
    await h.deliver()
    with pytest.raises(DeliveryConflictError):
        await h.deliver(recipe_response={**sample_recipe(), "title": "Something else"})
    with pytest.raises(DeliveryConflictError):
        await h.deliver(request_id="another-request")
    assert len(h.requests) == 1


async def test_conflict_is_also_detected_while_in_flight(build_harness):
    h = build_harness(slow(0.05))
    first = asyncio.create_task(h.deliver())
    await asyncio.sleep(0.01)
    with pytest.raises(DeliveryConflictError):
        await h.deliver(recipe_response={"title": "different"})
    assert (await first).succeeded


async def test_failed_delivery_is_not_cached_so_it_can_be_redriven(build_harness):
    h = build_harness(reply(400), ack())
    first = await h.deliver()
    second = await h.deliver()
    assert first.status is DeliveryStatus.FAILED
    assert second.status is DeliveryStatus.SUCCESS and not second.duplicate_suppressed
    assert len(h.requests) == 2


async def test_idempotency_cache_can_be_disabled(build_harness):
    h = build_harness(ack(), idempotency_cache_max_entries=0)
    await h.deliver()
    await h.deliver()
    assert len(h.requests) == 2


async def test_idempotency_cache_entries_expire(build_harness):
    now = [0.0]
    h = build_harness(ack(), monotonic=lambda: now[0], idempotency_cache_ttl_seconds=60)
    await h.deliver()
    now[0] = 59
    await h.deliver()
    assert len(h.requests) == 1
    now[0] = 61
    await h.deliver()
    assert len(h.requests) == 2


async def test_idempotency_cache_is_bounded(build_harness):
    h = build_harness(ack(), idempotency_cache_max_entries=2)
    for i in range(3):
        await h.deliver(delivery_id=f"dlv-{i}")
    assert len(h.requests) == 3
    await h.deliver(delivery_id="dlv-2")  # still cached
    assert len(h.requests) == 3
    await h.deliver(delivery_id="dlv-0")  # evicted -> sent again
    assert len(h.requests) == 4


async def test_cancelling_one_caller_does_not_abort_the_shared_delivery(build_harness):
    h = build_harness(slow(0.05))
    first = asyncio.create_task(h.deliver())
    second = asyncio.create_task(h.deliver())
    await asyncio.sleep(0.01)
    first.cancel()
    result = await second
    assert result.succeeded and len(h.requests) == 1
