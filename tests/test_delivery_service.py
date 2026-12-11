"""WebhookDeliveryService: the whole lifecycle, result structure, lifecycle logs, clean-up."""

from __future__ import annotations

import asyncio
import json

import pytest

from webhook_delivery import delivery_service
from webhook_delivery.client import WebhookClient
from webhook_delivery.delivery_service import (
    WebhookDeliveryService,
    deliver_recipe_webhook,
    generate_delivery_id,
    get_default_service,
    shutdown_default_service,
)
from webhook_delivery.exceptions import (
    ConfigurationError,
    InvalidPayloadError,
)
from webhook_delivery.models import AttemptOutcome, DeliveryStatus, FailureReason

from .conftest import (
    AUTH_TOKEN,
    DELIVERY_ID,
    RECIPE_MARKER,
    REQUEST_ID,
    SIGNING_SECRET,
    WEBHOOK_URL,
    ack,
    log_events,
    log_lines,
    make_config,
    reply,
    sample_recipe,
)

from webhook_delivery.delivery_service import (
    GENERATE_MORE_EVENT_TYPE,
    deliver_generate_more_webhook,
)

from webhook_delivery.exceptions import DeliveryConflictError

# ----------------------------------------------------------------------- success
async def test_successful_delivery_on_first_attempt(build_harness):
    h = build_harness(ack())
    result = await h.deliver()

    assert result.status is DeliveryStatus.SUCCESS and result.succeeded
    assert result.attempts_made == 1 and result.max_attempts == 4
    assert len(h.requests) == 1 and h.sleeps == []
    assert result.failure_reason is None and not result.retries_exhausted
    assert result.final_status_code == 200
    assert result.request_id == REQUEST_ID and result.delivery_id == DELIVERY_ID
    assert result.attempts[0].outcome is AttemptOutcome.ACKNOWLEDGED
    assert result.finished_at >= result.started_at


async def test_delivery_id_in_request_matches_result(build_harness):
    h = build_harness(ack())
    result = await h.deliver(delivery_id="my-delivery-7")
    sent = json.loads(h.requests[0].content)
    assert sent["delivery_id"] == "my-delivery-7" == result.delivery_id


async def test_payload_shape_and_recipe_preserved_exactly(build_harness):
    h = build_harness(ack())
    await h.deliver()
    document = json.loads(h.requests[0].content)
    assert list(document) == [
        "request_id",
        "delivery_id",
        "event_type",
        "timestamp",
        "recipe_response",
    ]
    assert document["event_type"] == "recipe.generated" and document["timestamp"].endswith("Z")
    assert document["recipe_response"] == sample_recipe()  # nothing added, removed or changed
    assert "वेज" in h.requests[0].content.decode("utf-8")  # not \u-escaped


async def test_delivery_id_is_generated_when_omitted(build_harness):
    h = build_harness(ack())
    result = await h.deliver(delivery_id=None)
    assert result.delivery_id.startswith("dlv_") and len(result.delivery_id) == 36
    assert json.loads(h.requests[0].content)["delivery_id"] == result.delivery_id


def test_generated_delivery_ids_are_unique():
    assert len({generate_delivery_id() for _ in range(1000)}) == 1000


async def test_generated_delivery_id_is_stable_across_retries(build_harness):
    h = build_harness(reply(500), reply(500), ack())
    result = await h.deliver(delivery_id=None)
    sent_ids = {json.loads(r.content)["delivery_id"] for r in h.requests}
    assert sent_ids == {result.delivery_id} and len(h.requests) == 3


async def test_never_reports_success_without_a_valid_ack(build_harness):
    h = build_harness(reply(200, text="OK"), max_attempts=2)  # 200 but no ACK body
    result = await h.deliver()
    assert result.status is DeliveryStatus.FAILED and not result.succeeded


# ---------------------------------------------------------------- invalid input
async def test_invalid_url_is_a_permanent_failure_and_nothing_is_sent(build_harness):
    h = build_harness(ack(), environment="production")
    result = await h.deliver(webhook_url="http://frontend.example.com/hook")  # http in production
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_WEBHOOK_URL
    assert result.attempts_made == 0 and result.attempts == [] and not result.retries_exhausted
    assert h.requests == [] and h.sleeps == []


@pytest.mark.parametrize(
    "url", ["ftp://x.example.com/h", "https://u:p@x.example.com/h", "not a url"]
)
async def test_other_invalid_urls_fail_permanently(build_harness, url):
    h = build_harness(ack())
    result = await h.deliver(webhook_url=url)
    assert result.failure_reason is FailureReason.INVALID_WEBHOOK_URL
    assert h.requests == []


async def test_invalid_url_is_not_written_to_logs(build_harness, log_output):
    h = build_harness(ack())
    await h.deliver(webhook_url="https://user:hunter2@x.example.com/h")
    assert "hunter2" not in log_output.getvalue()
    assert "webhook_permanent_failure" in log_events(log_output)


@pytest.mark.parametrize(
    "overrides",
    [
        {"recipe_response": {}},
        {"request_id": ""},
        {"delivery_id": "has space"},
        {"delivery_id": "x" * 129},
    ],
)
async def test_invalid_payload_inputs_raise_before_sending(build_harness, overrides):
    h = build_harness(ack())
    with pytest.raises(InvalidPayloadError):
        await h.deliver(**overrides)
    assert h.requests == []


async def test_non_json_serialisable_recipe_is_rejected(build_harness):
    h = build_harness(ack())
    with pytest.raises(InvalidPayloadError):
        await h.deliver(recipe_response={"tags": {"a", "b"}})
    with pytest.raises(InvalidPayloadError):
        await h.deliver(recipe_response={"calories": float("nan")})
    assert h.requests == []


# ---------------------------------------------------------------- public function
async def test_public_function_delivers_with_an_explicit_service(build_harness):
    h = build_harness(ack())
    result = await deliver_recipe_webhook(
        sample_recipe(), REQUEST_ID, DELIVERY_ID, WEBHOOK_URL, service=h.service
    )
    assert result.succeeded and str(h.requests[0].url) == WEBHOOK_URL


async def test_public_function_defaults_delivery_id_and_url(build_harness):
    h = build_harness(ack(), frontend_webhook_url=WEBHOOK_URL)
    result = await deliver_recipe_webhook(sample_recipe(), REQUEST_ID, service=h.service)
    assert result.succeeded and result.delivery_id.startswith("dlv_")
    assert str(h.requests[0].url) == WEBHOOK_URL


async def test_default_service_is_built_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # make sure no stray .env is picked up
    monkeypatch.delenv("WEBHOOK_ENV_FILE", raising=False)
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("FRONTEND_WEBHOOK_URL", "http://localhost:9999/hook")
    try:
        first = get_default_service()
        assert get_default_service() is first  # one shared instance
    finally:
        await shutdown_default_service()
    assert delivery_service._default_service is None


# ------------------------------------------------------------------------ logging
async def test_success_lifecycle_log_events_in_order(build_harness, log_output):
    h = build_harness(ack())
    await h.deliver()
    assert log_events(log_output) == [
        "webhook_delivery_started",
        "webhook_attempt_started",
        "webhook_http_response_received",
        "webhook_ack_validated",
        "webhook_delivery_succeeded",
    ]


async def test_retry_lifecycle_log_events(build_harness, log_output):
    h = build_harness(reply(503), ack())
    await h.deliver()
    assert log_events(log_output) == [
        "webhook_delivery_started",
        "webhook_attempt_started",
        "webhook_http_response_received",
        "webhook_retry_scheduled",
        "webhook_attempt_started",
        "webhook_http_response_received",
        "webhook_ack_validated",
        "webhook_delivery_succeeded",
    ]


async def test_exhaustion_and_permanent_failure_log_events(build_harness, log_output):
    h = build_harness(reply(500), max_attempts=2)
    await h.deliver()
    events = log_events(log_output)
    assert events.count("webhook_retry_scheduled") == 1
    assert events[-2:] == ["webhook_retry_exhausted", "webhook_delivery_failed"]

    log_output.truncate(0)
    log_output.seek(0)
    h2 = build_harness(reply(403))
    await h2.deliver()
    assert "webhook_permanent_failure" in log_events(log_output)


async def test_log_lines_carry_the_standard_fields(build_harness, log_output):
    h = build_harness(reply(503), ack())
    await h.deliver()
    lines = log_lines(log_output)
    scheduled = next(r for r in lines if r["event"] == "webhook_retry_scheduled")
    assert scheduled["delivery_id"] == DELIVERY_ID and scheduled["attempt_number"] == 1
    assert scheduled["http_status"] == 503 and scheduled["error_category"] == "SERVER_ERROR"
    assert isinstance(scheduled["elapsed_ms"], int) and scheduled["next_delay_seconds"] > 0
    assert all(r["delivery_id"] == DELIVERY_ID for r in lines)


async def test_logs_never_contain_secrets_or_recipe_content(build_harness, log_output):
    h = build_harness(reply(500, text=f"echo {AUTH_TOKEN} {RECIPE_MARKER}"), ack())
    await h.deliver()
    text = log_output.getvalue()
    for forbidden in (
        AUTH_TOKEN,
        SIGNING_SECRET,
        RECIPE_MARKER,
        "Paneer",
        "paneer",
        "sig=abc123",
        "echo",
    ):
        assert forbidden not in text


# --------------------------------------------------- unexpected errors, clean-up
class ExplodingClient(WebhookClient):
    async def send(self, **kwargs):
        raise RuntimeError(f"boom with {AUTH_TOKEN} and {RECIPE_MARKER}")


async def test_unexpected_exception_becomes_a_safe_failed_result(log_output):
    config = make_config()
    service = WebhookDeliveryService(config, client=ExplodingClient(config))
    try:
        result = await service.deliver(sample_recipe(), REQUEST_ID, DELIVERY_ID, WEBHOOK_URL)
    finally:
        await service.aclose()
    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.UNEXPECTED_ERROR
    assert result.attempts_made == 1 and not result.retries_exhausted  # not retried
    text = log_output.getvalue() + result.model_dump_json()
    assert "webhook_unexpected_error" in text and "RuntimeError" in text
    assert AUTH_TOKEN not in text and RECIPE_MARKER not in text and "boom" not in text


async def test_aclose_cancels_running_delivery_and_cleans_up(build_harness):
    release = asyncio.Event()

    async def blocking_sleep(delay: float) -> None:
        await release.wait()  # parks the retry back-off until the test says otherwise

    h = build_harness(reply(500), sleep=blocking_sleep)
    caller = asyncio.create_task(h.deliver())
    await asyncio.sleep(0.05)  # let attempt 1 fail and the delivery enter its back-off
    assert h.service.pending_deliveries == 1

    await h.service.aclose()
    assert h.service.pending_deliveries == 0
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert len(h.requests) == 1  # no further attempts after cancellation


async def test_cancellation_of_a_caller_leaves_no_stale_state(build_harness):
    h = build_harness(reply(500), ack(), max_attempts=3)
    caller = asyncio.create_task(h.deliver())
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    await asyncio.sleep(0.05)  # the shielded delivery finishes by itself ...
    assert h.service.pending_deliveries == 0  # ... and releases its in-flight entry


class TrackingClient(WebhookClient):
    closed = False

    async def aclose(self) -> None:
        self.closed = True
        await super().aclose()


async def test_async_context_manager_closes_the_client_even_on_error():
    config = make_config()
    tracking = TrackingClient(config)
    with pytest.raises(ValueError, match="body failed"):
        async with WebhookDeliveryService(config, client=tracking):
            raise ValueError("body failed")
    assert tracking.closed


async def test_missing_url_everywhere_raises_configuration_error(build_harness):
    h = build_harness(ack())
    with pytest.raises(ConfigurationError):
        await h.deliver(webhook_url=None)
    assert h.requests == []


# ---------------------------------------------------- logging helpers (redaction)
@pytest.mark.parametrize(
    "part",
    [
        "secret", "token", "authorization", "password", "signature", "api_key",
        "apikey", "cookie", "header", "recipe", "body", "payload", "content",
    ],
)  # fmt: skip
def test_every_sensitive_field_name_is_redacted(part, log_output):
    import logging

    from webhook_delivery.logging_config import log_event

    log_event(
        logging.getLogger("webhook_delivery"),
        logging.INFO,
        "probe",
        **{f"my_{part}_field": "VALUE-123"},
    )
    line = json.loads(log_output.getvalue().splitlines()[0])
    assert line[f"my_{part}_field"] == "[REDACTED]" and "VALUE-123" not in log_output.getvalue()


def test_registered_secret_values_are_scrubbed_everywhere(log_output):
    import logging

    from webhook_delivery.logging_config import log_event, register_secret

    register_secret("registered-secret-value-42")
    logger = logging.getLogger("webhook_delivery")
    log_event(
        logger, logging.INFO, "probe", note="x registered-secret-value-42 y", delivery_id="dlv-1"
    )
    logger.info("plain message with registered-secret-value-42")
    text = log_output.getvalue()
    assert "registered-secret-value-42" not in text
    assert json.loads(text.splitlines()[0])["delivery_id"] == "dlv-1"  # normal fields survive


def test_json_formatter_never_emits_tracebacks():
    import logging
    import sys

    from webhook_delivery.logging_config import JsonFormatter

    record = logging.LogRecord("webhook_delivery", logging.ERROR, __file__, 1, "oops", None, None)
    try:
        raise ValueError(f"secret {AUTH_TOKEN}")
    except ValueError:
        record.exc_info = sys.exc_info()
    output = JsonFormatter().format(record)
    assert json.loads(output)["error_type"] == "ValueError"
    assert AUTH_TOKEN not in output and "Traceback" not in output


def test_configure_logging_is_idempotent_and_writes_json():
    import io
    import logging

    from webhook_delivery.logging_config import configure_logging, log_event

    stream = io.StringIO()
    logger = configure_logging("INFO", stream=stream)
    count = len(logger.handlers)
    configure_logging("INFO", stream=io.StringIO())
    try:
        assert len(logger.handlers) == count  # no duplicate handler
        log_event(logger, logging.INFO, "hello", delivery_id="dlv-9")
        assert json.loads(stream.getvalue().splitlines()[0])["delivery_id"] == "dlv-9"
    finally:
        for handler in [h for h in logger.handlers if getattr(h, "_webhook_json", False)]:
            logger.removeHandler(handler)
        logger.propagate = True

# ===================== GENERATE MORE TEST CASES =====================

def more_recipes():
    return {
        "recipes": [
            {
                "title": "Palak Paneer",
                "servings": 2,
                "tags": ["वेज"],
                "notes": None,
            },
            {
                "title": "Dal Tadka",
                "servings": 4,
                "nutrition": {"calories": 310.5},
            },
        ],
        "batch": 2,
    }


async def send_more(h, **overrides):
    kwargs = {
        "recipe_response": more_recipes(),
        "request_id": REQUEST_ID,
        "delivery_id": "gm-1",
        "webhook_url": WEBHOOK_URL,
        "service": h.service,
    }
    kwargs.update(overrides)
    return await deliver_generate_more_webhook(**kwargs)


def test_generate_more_event_type_constant():
    assert GENERATE_MORE_EVENT_TYPE == "recipe.generate_more"


async def test_generate_more_success(build_harness):
    h = build_harness(ack())

    result = await send_more(h)

    assert result.succeeded
    assert result.status is DeliveryStatus.SUCCESS
    assert result.attempts_made == 1
    assert len(h.requests) == 1


async def test_generate_more_http_post(build_harness):
    h = build_harness(ack())

    await send_more(h)

    assert h.requests[0].method == "POST"
    assert str(h.requests[0].url) == WEBHOOK_URL


async def test_generate_more_event_header_and_body(build_harness):
    h = build_harness(ack())

    await send_more(h)

    request = h.requests[0]
    body = json.loads(request.content)

    assert request.headers["x-webhook-event-type"] == "recipe.generate_more"
    assert body["event_type"] == "recipe.generate_more"


async def test_generate_more_payload_unchanged(build_harness):
    h = build_harness(ack())

    await send_more(h)

    body = json.loads(h.requests[0].content)

    assert body["recipe_response"] == more_recipes()
    assert body["request_id"] == REQUEST_ID
    assert body["delivery_id"] == "gm-1"


async def test_generate_more_valid_ack(build_harness):
    h = build_harness(ack())

    result = await send_more(h)

    assert result.status is DeliveryStatus.SUCCESS
    assert result.final_status_code == 200
    assert result.failure_reason is None
    assert result.attempts[0].outcome is AttemptOutcome.ACKNOWLEDGED


async def test_generate_more_invalid_ack(build_harness):
    h = build_harness(
        reply(200, text="OK"),
        max_attempts=2,
    )

    result = await send_more(h)

    assert result.status is DeliveryStatus.FAILED
    assert result.failure_reason is FailureReason.INVALID_ACKNOWLEDGEMENT


async def test_generate_more_retry_success(build_harness):
    h = build_harness(
        reply(503),
        reply(429, headers={"Retry-After": "3"}),
        ack(),
    )

    result = await send_more(h)

    assert result.succeeded
    assert result.attempts_made == 3
    assert len(h.requests) == 3
    assert h.sleeps == pytest.approx([0.375, 3.0])


async def test_generate_more_retry_exhaustion(build_harness):
    h = build_harness(
        reply(503),
        max_attempts=3,
    )

    result = await send_more(h)

    assert result.status is DeliveryStatus.FAILED
    assert result.retries_exhausted is True
    assert result.attempts_made == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_generate_more_permanent_failure(build_harness, status):
    h = build_harness(
        reply(status),
        ack(),
        max_attempts=5,
    )

    result = await send_more(h)

    assert result.status is DeliveryStatus.FAILED
    assert result.attempts_made == 1
    assert len(h.requests) == 1
    assert h.sleeps == []


async def test_generate_more_unique_delivery_id(build_harness):
    h = build_harness(
        reply(500),
        ack(),
        reply(500),
        ack(),
    )

    first = await send_more(h, delivery_id=None)
    second = await send_more(h, delivery_id=None)

    assert first.delivery_id != second.delivery_id
    assert first.delivery_id.startswith("dlv_")
    assert second.delivery_id.startswith("dlv_")

    ids = [
        json.loads(request.content)["delivery_id"]
        for request in h.requests
    ]

    assert ids == [
        first.delivery_id,
        first.delivery_id,
        second.delivery_id,
        second.delivery_id,
    ]


async def test_generate_more_default_url(build_harness):
    h = build_harness(
        ack(),
        frontend_webhook_url=WEBHOOK_URL,
    )

    result = await send_more(h, webhook_url=None)

    assert result.succeeded
    assert str(h.requests[0].url) == WEBHOOK_URL


async def test_generate_more_event_cannot_be_overridden(build_harness):
    h = build_harness(ack())

    with pytest.raises(TypeError):
        await send_more(h, event_type="recipe.generated")

    assert h.requests == []


async def test_generate_more_existing_delivery_function(build_harness):
    h = build_harness(ack())

    result = await h.service.deliver(
        more_recipes(),
        REQUEST_ID,
        "gm-direct",
        WEBHOOK_URL,
        event_type="recipe.generate_more",
    )

    assert result.succeeded
    assert h.requests[0].headers["x-webhook-event-type"] == "recipe.generate_more"


async def test_generate_more_delivery_id_conflict(build_harness):
    h = build_harness(ack())

    await h.service.deliver(
        more_recipes(),
        REQUEST_ID,
        "shared-id",
        WEBHOOK_URL,
    )

    with pytest.raises(DeliveryConflictError):
        await send_more(h, delivery_id="shared-id")

    assert len(h.requests) == 1


def test_generate_more_package_import():
    import webhook_delivery

    assert (
        webhook_delivery.deliver_generate_more_webhook
        is deliver_generate_more_webhook
    )

    assert (
        webhook_delivery.GENERATE_MORE_EVENT_TYPE
        == "recipe.generate_more"
    )