"""Shared fixtures and scripted HTTP responses.

No test touches the real network: every request is answered by ``httpx.MockTransport``,
so the suite does not depend on a real frontend.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import logging
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from io import StringIO
from typing import Any

import httpx
import pytest
import pytest_asyncio

from webhook_delivery.client import WebhookClient
from webhook_delivery.config import WebhookConfig
from webhook_delivery.delivery_service import WebhookDeliveryService
from webhook_delivery.logging_config import LOGGER_NAME, JsonFormatter
from webhook_delivery.models import DeliveryResult
from webhook_delivery.retry_policy import RetryPolicy

AUTH_TOKEN = "test-bearer-token-SECRET-111"
SIGNING_SECRET = "test-signing-secret-SECRET-222"
RECIPE_MARKER = "ZAFRAN-MARKER-9137"  # unique text that must never appear in logs
WEBHOOK_URL = "https://frontend.example.com/hooks/recipe"
REQUEST_ID = "req-123"
DELIVERY_ID = "dlv-abc"

# A "step" turns one incoming request into a response (or raises a network error).
Step = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


def sample_recipe() -> dict[str, Any]:
    """A realistic recipe with nested data, unicode and None - must be delivered untouched."""
    return {
        "title": f"Paneer Tikka Masala {RECIPE_MARKER}",
        "servings": 4,
        "ingredients": [{"name": "paneer", "quantity": 250, "unit": "g"}],
        "steps": ["Marinate the paneer.", "Grill, then simmer in gravy."],
        "nutrition": {"calories": 410.5, "protein_g": 18},
        "tags": ["वेज", "dinner"],
        "notes": None,
        "image_url": "https://signed.example.com/img.jpg?sig=abc123",
    }


# ------------------------------------------------------------ scripted responses
def ack(*, duplicate: bool = False) -> Step:
    """A valid acknowledgement that echoes the delivery_id found in the request."""

    def step(request: httpx.Request) -> httpx.Response:
        delivery_id = json.loads(request.content)["delivery_id"]
        body: dict[str, Any] = {"status": "acknowledged", "delivery_id": delivery_id}
        if duplicate:
            body["duplicate"] = True
        return httpx.Response(200, json=body)

    return step


def reply(
    status: int,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    text: str | None = None,
) -> Step:
    """Answer with a fixed status (and optional headers / body)."""

    def step(request: httpx.Request) -> httpx.Response:
        if json_body is not None:
            return httpx.Response(status, headers=headers, json=json_body)
        return httpx.Response(status, headers=headers, text=text or "")

    return step


def fail(exc_type: type[httpx.RequestError], message: str = "boom") -> Step:
    """Simulate a network-level failure (ConnectError, ReadTimeout, ...)."""

    def step(request: httpx.Request) -> httpx.Response:
        raise exc_type(message, request=request)

    return step


def slow(seconds: float) -> Step:
    """Respond with a valid ACK, but only after ``seconds`` of REAL time."""

    async def step(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(seconds)
        result = ack()(request)
        assert isinstance(result, httpx.Response)
        return result

    return step


def make_config(**overrides: Any) -> WebhookConfig:
    """A fast, test-friendly configuration (non-strict environment, both auth methods)."""
    values: dict[str, Any] = {
        "environment": "test",
        "ack_timeout_seconds": 1.0,
        "max_attempts": 4,
        "initial_retry_delay_seconds": 0.5,
        "max_retry_delay_seconds": 8.0,
        "backoff_multiplier": 2.0,
        "http_connect_timeout": 1.0,
        "http_read_timeout": 2.0,
        "webhook_auth_token": AUTH_TOKEN,
        "webhook_signing_secret": SIGNING_SECRET,
    }
    values.update(overrides)
    return WebhookConfig(**values)


def _script(steps: tuple[Step, ...], requests: list[httpx.Request]) -> Callable[..., Any]:
    """Build an httpx handler that records requests and plays ``steps`` in order."""
    counter = itertools.count()

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        step = steps[min(next(counter), len(steps) - 1)]  # the last step repeats forever
        outcome = step(request)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return outcome

    return handler


# ------------------------------------------------------------------ client harness
@dataclass
class ClientHarness:
    client: WebhookClient
    config: WebhookConfig
    requests: list[httpx.Request]

    async def send(self, **overrides: Any) -> Any:
        kwargs: dict[str, Any] = {
            "url": WEBHOOK_URL,
            "body": b'{"delivery_id":"dlv-abc","k":"v"}',
            "request_id": REQUEST_ID,
            "delivery_id": DELIVERY_ID,
            "event_type": "recipe.generated",
            "attempt": 1,
        }
        kwargs.update(overrides)
        return await self.client.send(**kwargs)


@pytest_asyncio.fixture
async def build_client() -> Any:
    """``build(*steps, clock=None, follow_redirects=False, **config)`` -> ClientHarness."""
    http_clients: list[httpx.AsyncClient] = []

    def build(
        *steps: Step,
        clock: Callable[[], float] | None = None,
        follow_redirects: bool = False,
        **config_overrides: Any,
    ) -> ClientHarness:
        config = make_config(**config_overrides)
        requests: list[httpx.Request] = []
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(_script(steps, requests)),
            follow_redirects=follow_redirects,
        )
        http_clients.append(http)
        kwargs: dict[str, Any] = {"http_client": http}
        if clock is not None:
            kwargs["clock"] = clock
        return ClientHarness(WebhookClient(config, **kwargs), config, requests)

    yield build
    for http in http_clients:  # the test owns injected clients, so the test closes them
        await http.aclose()


# ---------------------------------------------------------------- service harness
@dataclass
class Harness:
    service: WebhookDeliveryService
    config: WebhookConfig
    requests: list[httpx.Request]
    sleeps: list[float]

    async def deliver(self, **overrides: Any) -> DeliveryResult:
        kwargs: dict[str, Any] = {
            "recipe_response": sample_recipe(),
            "request_id": REQUEST_ID,
            "delivery_id": DELIVERY_ID,
            "webhook_url": WEBHOOK_URL,
        }
        kwargs.update(overrides)
        return await self.service.deliver(**kwargs)


@pytest_asyncio.fixture
async def build_harness() -> Any:
    """``build(*steps, sleep=None, clock=None, monotonic=None, **config)`` -> Harness.

    ``steps`` are consumed one per HTTP request; the last step repeats forever. Backoff sleeps
    are recorded instead of performed, and jitter is fixed at 0.5 (delay = 0.75 x ceiling).
    """
    created: list[tuple[Harness, httpx.AsyncClient]] = []

    def build(
        *steps: Step,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        clock: Callable[[], float] | None = None,
        monotonic: Callable[[], float] | None = None,
        **config_overrides: Any,
    ) -> Harness:
        assert steps, "provide at least one scripted step"
        config = make_config(**config_overrides)
        requests: list[httpx.Request] = []
        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)
            if sleep is not None:
                await sleep(delay)

        http = httpx.AsyncClient(
            transport=httpx.MockTransport(_script(steps, requests)), follow_redirects=False
        )
        client_kwargs: dict[str, Any] = {"http_client": http}
        if clock is not None:
            client_kwargs["clock"] = clock
        service_kwargs: dict[str, Any] = {}
        if monotonic is not None:
            service_kwargs["monotonic"] = monotonic
        service = WebhookDeliveryService(
            config,
            client=WebhookClient(config, **client_kwargs),
            retry_policy=RetryPolicy.from_config(config, random_fn=lambda: 0.5),
            sleep=fake_sleep,
            **service_kwargs,
        )
        harness = Harness(service, config, requests, sleeps)
        created.append((harness, http))
        return harness

    yield build
    for harness, http in created:
        await harness.service.aclose()
        await http.aclose()


# --------------------------------------------------------------------- logging
@pytest.fixture
def log_output() -> Iterator[StringIO]:
    """Capture everything the package logger emits, formatted as production JSON lines."""
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger(LOGGER_NAME)
    previous = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    yield stream
    logger.removeHandler(handler)
    logger.setLevel(previous)


def log_lines(stream: StringIO) -> list[dict[str, Any]]:
    """Parse captured JSON log lines."""
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


def log_events(stream: StringIO) -> list[str]:
    """Just the event names, in order."""
    return [line["event"] for line in log_lines(stream)]
