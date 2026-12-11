# webhook_delivery

Outbound webhook delivery and failure handling for the Recipe Generation System.

An external backend hands this module an **already-generated, already-persisted** recipe JSON.
The module delivers it to the frontend's webhook URL, waits for the frontend's
**acknowledgement (ACK)**, and retries safely until it gets one or gives up.

**Scope.** Only: outbound HTTP POST, ACK validation, ACK timeout, retries (exponential backoff +
jitter + `Retry-After`), failure classification, delivery-id idempotency, structured logging and
tests. **Not** in scope: recipe generation/search/comparison, any API, any frontend or frontend
endpoint, any database.

**Guarantee level: at-least-once delivery.** Exactly-once is impossible over HTTP alone; duplicate
safety needs the receiver to de-duplicate on `delivery_id` (see [Idempotency](#7-idempotency)).

---

## 1. Project layout

```
webhook_delivery_updated/
├── webhook_delivery/            # the package
│   ├── __init__.py              # public exports (no side effects on import)
│   ├── config.py                # WebhookConfig: env-driven, validated settings
│   ├── client.py                # ONE HTTP POST attempt: headers, auth, signing, ACK deadline
│   ├── delivery_service.py      # public entry points, idempotency lookup, per-delivery lifecycle
│   ├── payload_builder.py       # validate input, build WebhookPayload, serialise ONCE
│   ├── attempt_runner.py        # the retry loop for one delivery + final DeliveryResult
│   ├── retry_policy.py          # attempt budget, exponential backoff + jitter, Retry-After
│   ├── models.py                # WebhookPayload, AttemptRecord, DeliveryResult, enums
│   ├── exceptions.py            # input errors (raised) + attempt errors (internal)
│   ├── logging_config.py        # JSON logs + redaction of secrets / recipe content
│   │   # small single-purpose helpers split out of the modules above:
│   ├── ack_validator.py         # ACK contract validation
│   ├── status_classifier.py     # HTTP status -> retryable / permanent
│   ├── signing.py               # HMAC-SHA256 sign + constant-time verify
│   ├── timing.py                # seconds -> whole milliseconds (the elapsed_ms unit)
│   ├── url_validation.py        # URL / SSRF rules
│   ├── idempotency.py           # in-process single-flight + success cache
│   └── env_loader.py            # dependency-free .env reader
├── tests/                       # 245 mocked tests (no real network, no real frontend)
│   ├── conftest.py              # scripted httpx.MockTransport harness + log capture
│   ├── test_client.py           test_delivery_service.py   test_retry_policy.py
│   ├── test_config.py           test_acknowledgement.py    test_failure_handling.py
│   └── test_idempotency.py
├── .env.example                 # template, NO secrets
├── requirements.txt             # httpx, pydantic
├── requirements-dev.txt         # + pytest, pytest-asyncio, ruff, mypy
├── pyproject.toml               # pytest / ruff / mypy settings
└── README.md
```

### Module responsibilities

| Module | One responsibility | Talks to |
|---|---|---|
| `config.py` | Parse + validate settings; fail at startup on bad values | `env_loader`, `url_validation` |
| `client.py` | Perform exactly one POST and classify the outcome | `ack_validator`, `status_classifier`, `signing` |
| `delivery_service.py` | Public entry points (incl. Generate More), URL choice, duplicate lookup, one task per delivery, shutdown | `payload_builder`, `attempt_runner`, `idempotency`, `url_validation` |
| `payload_builder.py` | Validate caller input, build the payload, serialise it once, fingerprint it | `models`, `idempotency`, `exceptions` |
| `attempt_runner.py` | Run the bounded attempt loop (send, record, log, back off, retry) and build the `DeliveryResult` | `client`, `retry_policy`, `timing` |
| `idempotency.py` | In-process single-flight + success cache keyed by `delivery_id` | `models`, `exceptions` |
| `ack_validator.py` | Check a 2xx reply against the ACK contract | `config` |
| `status_classifier.py` | Map a non-2xx status to retryable / permanent | `retry_policy` |
| `signing.py` | HMAC-SHA256 signing and verification | - |
| `url_validation.py` | Webhook URL / SSRF rules | - |
| `timing.py` | One rounding rule for `elapsed_ms` | - |
| `retry_policy.py` | Decide *whether* and *when* to retry (pure logic, no I/O) | `config` |
| `models.py` | Payload and result data + validation | - |
| `exceptions.py` | Error types | `models` |
| `logging_config.py` | Structured, redacted logging | - |

## 2. Request flow

```
external backend  (recipe already generated AND persisted)
      |
      v
deliver_recipe_webhook(recipe_response, request_id, delivery_id=None, webhook_url=None)
      |
      v
1. URL: argument, else FRONTEND_WEBHOOK_URL (missing -> ConfigurationError)
2. delivery_id: given, else generated  (never changes for this delivery)
3. validate payload; serialise ONCE (same bytes on every attempt)      [payload_builder]
4. validate URL (invalid -> FAILED immediately, nothing sent)
5. idempotency: running/recent success for this delivery_id? -> reuse it
6. attempt loop below runs inside attempt_runner.AttemptRunner
      |
      v
 +--> POST (bearer + HMAC + Idempotency-Key), deadline = ACK_TIMEOUT_SECONDS
 |        |
 |        +- valid ACK ---------------------------------> SUCCESS (stop immediately)
 |        +- permanent error (400/401/403/404/...) -----> FAILED  (no retry)
 |        +- retryable error / invalid ACK / timeout
 |               |
 |               +- attempts left? -> backoff + jitter (+Retry-After) -> asyncio.sleep -+
 |               +- no attempts left ------------------> FAILED (retries_exhausted=True)
 +-------------------------------------------------------------------------------------+
```

Waiting uses `asyncio.sleep`, so a retrying delivery never blocks the event loop.

### Webhook request

`POST <url>`, `Content-Type: application/json`:

```json
{
  "request_id": "req-123",
  "delivery_id": "dlv-abc",
  "event_type": "recipe.generated",
  "timestamp": "2026-12-07T10:15:30.123456Z",
  "recipe_response": { "...": "the original recipe JSON, untouched" }
}
```

`request_id`, `delivery_id`, `timestamp` and the serialised bytes are **identical on every retry**.
`recipe_response` must be JSON-native (no sets/custom objects/NaN), otherwise `InvalidPayloadError`
is raised instead of silently altering the recipe.

| Header | Value |
|---|---|
| `Idempotency-Key`, `X-Webhook-Delivery-Id` | `delivery_id` |
| `X-Webhook-Request-Id` / `X-Webhook-Event-Type` | `request_id` / `event_type` |
| `X-Webhook-Attempt` | 1, 2, 3... (informational) |
| `Authorization` | `Bearer <WEBHOOK_AUTH_TOKEN>` if configured |
| `X-Webhook-Timestamp`, `X-Webhook-Signature` | if `WEBHOOK_SIGNING_SECRET` is set |

Signature: `sha256=` + hex `HMAC_SHA256(secret, "<timestamp>." + raw_body)`. The timestamp is
refreshed per attempt (late retries stay inside the replay window); the body is unchanged. Redirects
are **never** followed (they could forward the payload and token to another host).

## 3. Acknowledgement contract  (ASSUMPTION - confirm with the frontend team)

The frontend must answer **HTTP 200** with a JSON object:

```json
{ "status": "acknowledged", "delivery_id": "dlv-abc" }
```

Optional: `"duplicate": true` when it had already processed this `delivery_id` (still HTTP 200).

A response is a **valid ACK** only if all hold: status is exactly 200; body is valid JSON; body is
an object; `status == ACK_SUCCESS_STATUS`; `delivery_id` equals the one sent; body is at most
`MAX_ACK_BODY_BYTES`. Otherwise it is an **invalid ACK** (e.g. empty body, HTML error page, malformed
JSON, wrong/mismatched id, 202/204, oversized): retryable by default (`INVALID_ACK_RETRYABLE=true`),
permanent when set to `false`. A bare HTTP 200 is **not** success unless `ACK_REQUIRE_BODY=false`.
"Acknowledged" must mean *durably accepted* - the frontend should ACK after storing the delivery.

## 4. Retry mechanism

`MAX_ATTEMPTS` is the **total** number of attempts **including the first**. `5` = 1 initial + up to 4
retries. The loop is bounded (config maximum is 20), so there are no infinite retries.

```
ceiling = min(MAX_RETRY_DELAY_SECONDS, INITIAL_RETRY_DELAY_SECONDS * BACKOFF_MULTIPLIER ** (n-1))
delay   = ceiling/2 + random() * ceiling/2        # "equal jitter"
```

With the defaults (5 attempts, 1 s, x2, 60 s cap):

| After attempt | Ceiling | Actual wait |
|---|---|---|
| 1 | 1 s | 0.5-1 s |
| 2 | 2 s | 1-2 s |
| 3 | 4 s | 2-4 s |
| 4 | 8 s | 4-8 s |
| 5 | - | none: delivery is `FAILED` (`retries_exhausted=True`) |

A valid `Retry-After` (429, 503, and configured extra codes; seconds or HTTP-date) can only
**lengthen** the wait and is clamped to `RETRY_AFTER_MAX_SECONDS`; an invalid one is ignored. Exponential
growth gives the receiver time to recover; jitter stops many clients retrying in lock-step.
Worst case total time is about `MAX_ATTEMPTS x ACK_TIMEOUT_SECONDS` plus the backoff waits.

## 5. Failure classification

| Situation | `FailureReason` (log field `error_category`) | Behaviour |
|---|---|---|
| Valid ACK | - | **SUCCESS**, stop immediately |
| Connection / DNS / TLS / protocol error | `NETWORK_ERROR` | retry |
| httpx connect/read timeout | `TIMEOUT` | retry |
| No ACK within `ACK_TIMEOUT_SECONDS` | `ACK_TIMEOUT` | retry |
| HTTP 408 | `REQUEST_TIMEOUT` | retry |
| HTTP 429 | `RATE_LIMITED` | retry, honour `Retry-After` |
| HTTP 500 / 502 / 503 / 504 / any 5xx | `SERVER_ERROR` | retry (503 honours `Retry-After`) |
| Codes in `EXTRA_RETRYABLE_STATUS_CODES` | `RETRYABLE_STATUS` | retry |
| Invalid / missing ACK | `INVALID_ACKNOWLEDGEMENT` | retry (configurable to permanent) |
| HTTP 400 | `BAD_REQUEST` | **permanent** |
| HTTP 401 / 403 | `AUTH_REJECTED` | **permanent** (logged by status only) |
| HTTP 404 / 410 | `NOT_FOUND` | **permanent** |
| Other 4xx | `CLIENT_ERROR` | **permanent** |
| HTTP 3xx | `REDIRECT_NOT_ALLOWED` | **permanent** (redirects never followed) |
| Invalid webhook URL | `INVALID_WEBHOOK_URL` | **permanent**, nothing is sent |
| Unexpected exception (bug) | `UNEXPECTED_ERROR` | **permanent**, safe result, never crashes the caller |
| Attempts used up | last reason | **FAILED**, `retries_exhausted=True` |

Permanent failures are retried **only** if `RETRY_PERMANENT_FAILURES=true` (still bounded by
`MAX_ATTEMPTS`; invalid URL and unexpected errors are never retried). Error response **bodies are never
read, logged or returned**.

`deliver()` returns a `DeliveryResult` (status, attempts with per-attempt reason/status/duration,
`failure_reason`, `retries_exhausted`, `acknowledged_duplicate`, `duplicate_suppressed`, timings). It
**raises** only for caller/deployment bugs before any I/O: `ConfigurationError` (no URL anywhere),
`InvalidPayloadError`, `DeliveryConflictError`. Cancellation (`CancelledError`) is never swallowed.

## 6. Logging

One JSON object per line via `configure_logging()`. Events: `webhook_delivery_started`,
`webhook_attempt_started`, `webhook_http_response_received`, `webhook_ack_validated`,
`webhook_ack_rejected`, `webhook_retry_scheduled`, `webhook_retry_exhausted`,
`webhook_permanent_failure`, `webhook_unexpected_error`, `webhook_delivery_succeeded`,
`webhook_delivery_failed`, `webhook_duplicate_suppressed`.
Standard fields: `delivery_id`, `request_id`, `attempt_number`, `http_status`, `error_category`,
`elapsed_ms`. Never logged: recipe content, request/response bodies, headers, tokens, secrets,
tracebacks, rejected URLs. Redaction is enforced centrally by field name and by registered secret value.

## 7. Idempotency

* `delivery_id` is stable across retries and also sent as `Idempotency-Key`.
* The serialised body is byte-identical on every attempt.
* **In-process, best effort:** concurrent calls with the same `delivery_id` share one delivery
  (single-flight); a recent **success** is not re-sent (bounded size + TTL cache); reusing a
  `delivery_id` for a *different* payload/destination raises `DeliveryConflictError`. Failures are not
  cached, so they can be re-driven with the same id.
* **Limitations (important):** the state is in memory only: lost on restart, not shared between
  workers/servers, and nothing is persisted. It therefore **cannot guarantee** no duplicates or durable
  delivery. Exactly-once is impossible over HTTP: if the receiver processed a request but the ACK was lost,
  the sender must retry and the receiver sees it twice.
* **The frontend must:** store processed `delivery_id`s atomically with applying the recipe; on a
  repeated id not apply it again but return the same 200 ACK (optionally `"duplicate": true`); handle
  concurrent same-id deliveries safely; and keep ids at least as long as the retry window.

## 8. Environment setup

Requires Python 3.12+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # runtime
pip install -r requirements-dev.txt        # + tests and linters
cp .env.example .env                       # then edit; .env is git-ignored
```

Settings come from the process environment and/or a `.env` file (`WebhookConfig.load()`; the real
environment wins; lookup: `WEBHOOK_ENV_FILE`, `./.env`, then next to the package). See `.env.example`
for every variable with comments.

| Variable | Default | Meaning |
|---|---|---|
| `APP_ENV` | `production` | `development`/`test` relaxed; `staging`/`production` enforce HTTPS, no local/private hosts, and auth |
| `FRONTEND_WEBHOOK_URL` | unset | Frontend webhook URL (legacy alias `WEBHOOK_FRONTEND_URL` still works) |
| `ACK_TIMEOUT_SECONDS` | `10` | Wall-clock deadline for one attempt to be acknowledged |
| `MAX_ATTEMPTS` | `5` | Total attempts **including the first** |
| `INITIAL_RETRY_DELAY_SECONDS` / `MAX_RETRY_DELAY_SECONDS` / `BACKOFF_MULTIPLIER` | `1` / `60` / `2` | Backoff |
| `RETRY_AFTER_MAX_SECONDS` | `300` | Clamp for a server `Retry-After` |
| `EXTRA_RETRYABLE_STATUS_CODES` | empty | Extra temporary HTTP codes, e.g. `409,425` |
| `RETRY_PERMANENT_FAILURES` | `false` | Also retry permanent failures (not recommended) |
| `HTTP_CONNECT_TIMEOUT` / `HTTP_READ_TIMEOUT` | `3` / `10` | httpx timeouts |
| `ACK_REQUIRE_BODY` | `true` | `false`: any HTTP 2xx is an ACK |
| `ACK_SUCCESS_STATUS` | `acknowledged` | Expected `status` value |
| `INVALID_ACK_RETRYABLE` | `true` | `false`: invalid ACK is permanent |
| `MAX_ACK_BODY_BYTES` | `16384` | Larger ACK bodies are invalid |
| `WEBHOOK_AUTH_TOKEN` / `WEBHOOK_SIGNING_SECRET` | unset | Bearer token / HMAC key |
| `WEBHOOK_EXTRA_HEADERS` | unset | JSON object of extra static headers (reserved ones rejected) |
| `ALLOW_UNAUTHENTICATED_WEBHOOKS` | `false` | Allow staging/production without auth (not recommended) |
| `IDEMPOTENCY_CACHE_MAX_ENTRIES` / `..._TTL_SECONDS` | `1000` / `3600` | In-process success cache (`0` disables) |
| `LOG_LEVEL` | `INFO` | Used by `configure_logging()` |

### Authentication and production configuration

* Use `APP_ENV=production` with an `https://` `FRONTEND_WEBHOOK_URL` and **at least one** of
  `WEBHOOK_AUTH_TOKEN` / `WEBHOOK_SIGNING_SECRET` (both recommended). Startup fails otherwise.
* Inject secrets from a secret manager into the environment; never commit `.env` and never put
  real secrets in `.env.example`. Secrets are held as `SecretStr` and scrubbed from logs.
* Agree the scheme (bearer, HMAC, or both) and the header names with the frontend team.

## 9. Running the tests

```bash
pytest                                     # 245 tests, all network calls are mocked
ruff check . && mypy webhook_delivery tests
```

## 10. Integration example (external backend)

```python
from webhook_delivery import (
    DeliveryStatus,
    configure_logging,
    deliver_recipe_webhook,
    shutdown_default_service,
)

configure_logging("INFO")  # once at startup: JSON lines on stderr


async def after_recipe_persisted(recipe: dict, request_id: str, record_id: str) -> None:
    # The recipe was ALREADY generated and saved by the external backend.
    result = await deliver_recipe_webhook(
        recipe_response=recipe,
        request_id=request_id,
        delivery_id=f"recipe-{record_id}",  # deterministic: a re-drive reuses the same id
        # webhook_url omitted -> FRONTEND_WEBHOOK_URL from .env / environment
    )
    if result.status is DeliveryStatus.FAILED:
        # Record for alerting / manual re-drive (same delivery_id may be reused).
        print(result.failure_reason, result.attempts_made, result.retries_exhausted)


# Shutdown hook:  await shutdown_default_service()
```

* The call awaits the whole retry sequence. To avoid blocking your own request, run it as a background
  task (`asyncio.create_task`) and keep a reference.
* For custom wiring: `async with WebhookDeliveryService(WebhookConfig.load()) as service:` then
  `deliver_recipe_webhook(..., service=service)`. Use one instance per process.

## 11. Known limitations

* **Not durable.** Retries run inside the process. A crash or restart mid-retry loses that delivery
  unless the caller re-drives it with the same `delivery_id` (e.g. from its own persisted state or a job queue).
* **In-memory idempotency** (section 7): per process, not shared, lost on restart.
* URL validation does not resolve DNS: a public name resolving to a private address is not detected;
  also restrict egress at the network layer.
* Cancelling the awaiting caller does not abort a delivery already running (so other callers sharing it
  are not harmed); `aclose()` cancels running deliveries.
* An `httpx.AsyncClient` is tied to the event loop it first runs in.

## 12. Assumptions to confirm with the frontend team

1. ACK format (section 3), and whether `ACK_REQUIRE_BODY=false` is preferred.
2. Authentication scheme, header names, and the signed string (`"<timestamp>." + body`).
3. Receiver-side de-duplication on `delivery_id` and the same ACK for duplicates.
4. Whether invalid ACKs, 409 or other 4xx should be retryable.
5. Their ACK latency, rate limits and maximum request size, to size timeouts and attempts.
6. `event_type` value and payload versioning.
