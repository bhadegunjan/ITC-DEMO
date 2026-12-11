"""WebhookClient: one POST attempt - request shape, auth, signing, redirects, resources, logs."""

from __future__ import annotations

import itertools
import json

import httpx
import pytest

from webhook_delivery.client import WebhookClient
from webhook_delivery.exceptions import PermanentDeliveryError, RetryableDeliveryError
from webhook_delivery.models import FailureReason
from webhook_delivery.signing import verify_signature

from .conftest import (
    AUTH_TOKEN,
    DELIVERY_ID,
    REQUEST_ID,
    SIGNING_SECRET,
    WEBHOOK_URL,
    ack,
    fail,
    log_lines,
    make_config,
    reply,
)


async def test_valid_ack_returns_ack_result(build_client):
    h = build_client(ack())
    result = await h.send()
    assert result.status_code == 200 and result.duplicate is False
    assert len(h.requests) == 1


async def test_posts_json_to_configured_url_with_required_headers(build_client):
    h = build_client(ack(), extra_headers={"X-Client-Id": "recipes"})
    await h.send(attempt=3)
    request = h.requests[0]

    assert request.method == "POST" and str(request.url) == WEBHOOK_URL
    assert request.headers["content-type"] == "application/json"
    assert request.headers["authorization"] == f"Bearer {AUTH_TOKEN}"
    # The delivery id is passed both as an idempotency key and as a dedicated header.
    assert request.headers["idempotency-key"] == DELIVERY_ID
    assert request.headers["x-webhook-delivery-id"] == DELIVERY_ID
    assert request.headers["x-webhook-request-id"] == REQUEST_ID
    assert request.headers["x-webhook-event-type"] == "recipe.generated"
    assert request.headers["x-webhook-attempt"] == "3"
    assert request.headers["x-client-id"] == "recipes"


async def test_body_is_sent_exactly_as_given(build_client):
    h = build_client(ack())
    body = '{"delivery_id":"dlv-abc","title":"वेज पनीर"}'.encode()
    await h.send(body=body)
    assert h.requests[0].content == body  # no re-encoding, no re-ordering


async def test_no_auth_headers_when_not_configured(build_client):
    h = build_client(ack(), webhook_auth_token=None, webhook_signing_secret=None)
    await h.send()
    headers = h.requests[0].headers
    assert "authorization" not in headers
    assert "x-webhook-signature" not in headers and "x-webhook-timestamp" not in headers


async def test_signature_is_verifiable_by_receiver(build_client):
    h = build_client(ack())
    await h.send()
    request = h.requests[0]
    stamp = request.headers["x-webhook-timestamp"]
    signature = request.headers["x-webhook-signature"]

    assert verify_signature(SIGNING_SECRET, request.content, stamp, signature)
    assert not verify_signature(SIGNING_SECRET, request.content + b" ", stamp, signature)
    assert not verify_signature("wrong-secret", request.content, stamp, signature)
    assert not verify_signature(SIGNING_SECRET, request.content, "nan", signature)


def test_signature_rejects_stale_timestamps():
    from webhook_delivery.signing import compute_signature

    body = b'{"a":1}'
    signature = compute_signature("s3cret", 1_000, body)
    assert verify_signature("s3cret", body, "1000", signature, now=1_100)
    assert not verify_signature("s3cret", body, "1000", signature, now=1_000 + 301)


async def test_signature_timestamp_changes_per_attempt_but_body_does_not(build_client):
    ticks = itertools.count(1_700_000_000, 100)
    h = build_client(ack(), clock=lambda: float(next(ticks)))
    await h.send(attempt=1)
    await h.send(attempt=2)
    first, second = h.requests
    assert first.headers["x-webhook-timestamp"] != second.headers["x-webhook-timestamp"]
    assert first.headers["x-webhook-signature"] != second.headers["x-webhook-signature"]
    assert first.content == second.content


async def test_redirects_are_never_followed_even_if_http_client_allows_them(build_client):
    # The injected httpx client is configured to follow redirects; the WebhookClient must
    # still refuse, otherwise payload + Authorization could be forwarded to another host.
    h = build_client(
        reply(302, headers={"Location": "https://evil.example.com/steal"}), follow_redirects=True
    )
    with pytest.raises(PermanentDeliveryError) as info:
        await h.send()
    assert info.value.reason is FailureReason.REDIRECT_NOT_ALLOWED
    assert len(h.requests) == 1  # the Location target was never contacted


async def test_configured_http_timeouts_are_applied(build_client):
    h = build_client(ack(), http_connect_timeout=1.25, http_read_timeout=3.5)
    await h.send()
    timeout = h.requests[0].extensions["timeout"]
    assert timeout["connect"] == 1.25 and timeout["read"] == 3.5


async def test_503_with_retry_after_is_retryable_and_carries_the_hint(build_client):
    h = build_client(reply(503, headers={"Retry-After": "12"}))
    with pytest.raises(RetryableDeliveryError) as info:
        await h.send()
    assert info.value.reason is FailureReason.SERVER_ERROR
    assert info.value.status_code == 503 and info.value.retry_after == 12.0


async def test_401_is_permanent(build_client):
    h = build_client(reply(401))
    with pytest.raises(PermanentDeliveryError) as info:
        await h.send()
    assert info.value.reason is FailureReason.AUTH_REJECTED


async def test_network_error_is_retryable_and_message_has_no_details(build_client):
    h = build_client(fail(httpx.ConnectError, f"cannot reach {WEBHOOK_URL} token={AUTH_TOKEN}"))
    with pytest.raises(RetryableDeliveryError) as info:
        await h.send()
    assert info.value.reason is FailureReason.NETWORK_ERROR
    assert AUTH_TOKEN not in str(info.value) and WEBHOOK_URL not in str(info.value)


async def test_client_never_closes_an_http_client_it_does_not_own(build_client):
    h = build_client(ack())
    await h.client.aclose()
    # The injected httpx client still works: its owner (the test) is responsible for closing it.
    assert (await h.send()).status_code == 200


async def test_client_closes_the_http_client_it_created():
    client = WebhookClient(make_config())
    http = client._client()  # created lazily
    assert not http.is_closed
    await client.aclose()
    assert http.is_closed
    await client.aclose()  # closing twice is harmless


async def test_client_logs_response_and_ack_events_safely(build_client, log_output):
    h = build_client(ack())
    await h.send()
    lines = log_lines(log_output)
    assert [line["event"] for line in lines] == [
        "webhook_http_response_received",
        "webhook_ack_validated",
    ]
    for line in lines:
        assert line["delivery_id"] == DELIVERY_ID and line["attempt_number"] == 1
        assert line["http_status"] == 200 and isinstance(line["elapsed_ms"], int)
    text = log_output.getvalue()
    for secret in (AUTH_TOKEN, SIGNING_SECRET, "Bearer"):
        assert secret not in text


async def test_client_logs_rejected_ack_with_error_category(build_client, log_output):
    h = build_client(reply(200, text="<html>proxy</html>"))
    with pytest.raises(RetryableDeliveryError):
        await h.send()
    rejected = next(r for r in log_lines(log_output) if r["event"] == "webhook_ack_rejected")
    assert rejected["error_category"] == "INVALID_ACKNOWLEDGEMENT"
    assert rejected["http_status"] == 200
    assert "proxy" not in log_output.getvalue()  # response body is never logged


async def test_request_body_matches_what_a_receiver_can_parse(build_client):
    h = build_client(ack())
    await h.send()
    assert json.loads(h.requests[0].content)["delivery_id"] == DELIVERY_ID
