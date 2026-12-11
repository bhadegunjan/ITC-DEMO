"""Configuration: defaults, validation, .env loading, URLs and production safety rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from webhook_delivery.config import _ENV_FIELDS, WebhookConfig
from webhook_delivery.env_loader import find_env_file, parse_env_text
from webhook_delivery.exceptions import ConfigurationError, InvalidWebhookURLError
from webhook_delivery.url_validation import validate_webhook_url

from .conftest import AUTH_TOKEN, SIGNING_SECRET, WEBHOOK_URL, ack, make_config

ROOT = Path(__file__).resolve().parents[1]  # project root (holds .env.example)


# ---------------------------------------------------------------- defaults & env
def test_defaults_are_safe_and_match_the_documented_values():
    config = WebhookConfig(
        environment="development", frontend_webhook_url=None
    )  # no env, nothing else set
    assert config.ack_timeout_seconds == 10 and config.max_attempts == 5
    assert config.initial_retry_delay_seconds == 1 and config.max_retry_delay_seconds == 60
    assert config.backoff_multiplier == 2 and config.retry_after_max_seconds == 300
    assert config.http_connect_timeout == 3 and config.http_read_timeout == 10
    assert config.ack_require_body is True and config.ack_success_status == "acknowledged"
    assert config.max_ack_body_bytes == 16384 and config.log_level == "INFO"
    assert config.retry_permanent_failures is False


def test_unset_app_env_defaults_to_production_and_fails_closed():
    with pytest.raises(ConfigurationError):  # production needs authentication
        WebhookConfig.from_env({})


def test_from_env_parses_every_documented_setting():
    env = {
        "APP_ENV": "development",
        "FRONTEND_WEBHOOK_URL": "http://localhost:8080/hook",
        "ACK_TIMEOUT_SECONDS": "7.5",
        "MAX_ATTEMPTS": "3",
        "INITIAL_RETRY_DELAY_SECONDS": "2",
        "MAX_RETRY_DELAY_SECONDS": "30",
        "BACKOFF_MULTIPLIER": "3",
        "RETRY_AFTER_MAX_SECONDS": "120",
        "HTTP_CONNECT_TIMEOUT": "1.5",
        "HTTP_READ_TIMEOUT": "4",
        "ACK_REQUIRE_BODY": "false",
        "ACK_SUCCESS_STATUS": "ok",
        "MAX_ACK_BODY_BYTES": "2048",
        "EXTRA_RETRYABLE_STATUS_CODES": "409, 425",
        "RETRY_PERMANENT_FAILURES": "true",
        "WEBHOOK_AUTH_TOKEN": "",  # blank = unset
        "LOG_LEVEL": "DEBUG",
        "WEBHOOK_EXTRA_HEADERS": '{"X-Client-Id": "recipes"}',
    }
    c = WebhookConfig.from_env(env)
    assert c.frontend_webhook_url == "http://localhost:8080/hook"
    assert (c.ack_timeout_seconds, c.max_attempts) == (7.5, 3)
    assert (c.initial_retry_delay_seconds, c.max_retry_delay_seconds) == (2, 30)
    assert (c.backoff_multiplier, c.retry_after_max_seconds) == (3, 120)
    assert (c.http_connect_timeout, c.http_read_timeout) == (1.5, 4)
    assert c.ack_require_body is False and c.ack_success_status == "ok"
    assert c.max_ack_body_bytes == 2048 and c.log_level == "DEBUG"
    assert c.extra_retryable_status_codes == (409, 425) and c.retry_permanent_failures is True
    assert c.webhook_auth_token is None and c.extra_headers == {"X-Client-Id": "recipes"}


def test_legacy_url_variable_still_works_and_new_name_wins():
    base = {"APP_ENV": "development"}
    legacy = WebhookConfig.from_env({**base, "WEBHOOK_FRONTEND_URL": "http://localhost:1/old"})
    assert legacy.frontend_webhook_url == "http://localhost:1/old"
    assert legacy.webhook_frontend_url == "http://localhost:1/old"  # backward-compatible alias
    both = WebhookConfig.from_env(
        {**base, "WEBHOOK_FRONTEND_URL": "http://localhost:1/old",
         "FRONTEND_WEBHOOK_URL": "http://localhost:2/new"}
    )  # fmt: skip
    assert both.frontend_webhook_url == "http://localhost:2/new"


def test_secrets_are_not_exposed_by_repr_or_dump():
    config = make_config()
    assert AUTH_TOKEN not in repr(config) and SIGNING_SECRET not in repr(config)
    assert AUTH_TOKEN not in config.model_dump_json()


# ------------------------------------------------------------------ invalid values
@pytest.mark.parametrize(
    "env",
    [
        {"MAX_ATTEMPTS": "0"},
        {"MAX_ATTEMPTS": "999"},  # no near-infinite retries
        {"MAX_ATTEMPTS": "five"},
        {"ACK_TIMEOUT_SECONDS": "-1"},
        {"ACK_TIMEOUT_SECONDS": "0"},
        {"HTTP_CONNECT_TIMEOUT": "0"},
        {"HTTP_READ_TIMEOUT": "-3"},
        {"BACKOFF_MULTIPLIER": "0.5"},
        {"RETRY_AFTER_MAX_SECONDS": "-1"},
        {"INITIAL_RETRY_DELAY_SECONDS": "10", "MAX_RETRY_DELAY_SECONDS": "5"},
        {"EXTRA_RETRYABLE_STATUS_CODES": "abc"},
        {"EXTRA_RETRYABLE_STATUS_CODES": "200"},  # a success status can never be "retryable"
        {"WEBHOOK_EXTRA_HEADERS": "not json"},
        {"WEBHOOK_EXTRA_HEADERS": '{"Authorization": "x"}'},  # reserved header
        {"ACK_REQUIRE_BODY": "maybe"},
    ],
)
def test_invalid_configuration_is_rejected(env):
    with pytest.raises(ConfigurationError):
        WebhookConfig.from_env({"APP_ENV": "development", **env})


def test_direct_construction_with_invalid_timeout_raises():
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            make_config(ack_timeout_seconds=bad)


def test_config_error_does_not_leak_secret_values():
    env = {"APP_ENV": "development", "WEBHOOK_AUTH_TOKEN": AUTH_TOKEN, "MAX_ATTEMPTS": "zero"}
    with pytest.raises(ConfigurationError) as info:
        WebhookConfig.from_env(env)
    assert AUTH_TOKEN not in str(info.value)


# ---------------------------------------------------------- production auth rules
def test_production_without_authentication_is_rejected():
    with pytest.raises(ConfigurationError, match="WEBHOOK_AUTH_TOKEN"):
        WebhookConfig.from_env({"APP_ENV": "production", "FRONTEND_WEBHOOK_URL": WEBHOOK_URL})
    with pytest.raises(ConfigurationError):
        WebhookConfig.from_env({"APP_ENV": "staging"})


@pytest.mark.parametrize("variable", ["WEBHOOK_AUTH_TOKEN", "WEBHOOK_SIGNING_SECRET"])
def test_production_with_either_auth_method_is_accepted(variable):
    config = WebhookConfig.from_env({"APP_ENV": "production", variable: "abcdefgh"})
    assert config.strict_security


def test_unauthenticated_production_requires_an_explicit_opt_in():
    config = WebhookConfig.from_env(
        {"APP_ENV": "production", "ALLOW_UNAUTHENTICATED_WEBHOOKS": "true"}
    )
    assert config.webhook_auth_token is None


def test_development_does_not_require_authentication():
    assert WebhookConfig.from_env({"APP_ENV": "development"}).webhook_auth_token is None


# ----------------------------------------------------------------- webhook URLs
@pytest.mark.parametrize(
    "url",
    [
        "http://frontend.example.com/hook",  # not https
        "https://user:pw@frontend.example.com/hook",  # credentials in URL
        "https://localhost/hook",
        "https://127.0.0.1/hook",
        "https://10.0.0.5/hook",
        "https://169.254.169.254/latest",  # cloud metadata address
        "ftp://frontend.example.com/hook",
        "https:///nohost",
        "https://frontend.example.com:notaport/hook",
        " https://frontend.example.com/hook",
        "https://frontend.example.com/ho ok",
        "",
    ],
)
def test_strict_url_validation_rejects_unsafe_urls(url):
    with pytest.raises(InvalidWebhookURLError):
        validate_webhook_url(url, strict=True)


def test_non_strict_mode_allows_http_localhost_but_still_checks_basics():
    assert validate_webhook_url("http://localhost:8080/hook", strict=False)
    with pytest.raises(InvalidWebhookURLError):
        validate_webhook_url("ftp://localhost/hook", strict=False)
    with pytest.raises(InvalidWebhookURLError):
        validate_webhook_url("https://u:p@localhost/hook", strict=False)


def test_valid_https_url_is_accepted_in_strict_mode():
    assert validate_webhook_url("https://frontend.example.com/hook?x=1", strict=True)


@pytest.mark.parametrize(
    "url", ["http://frontend.example.com/h", "https://localhost/h", "https://u:p@x.example.com/h"]
)
def test_unsafe_configured_url_fails_at_load_time(url):
    env = {"APP_ENV": "production", "WEBHOOK_AUTH_TOKEN": "tok-123456", "FRONTEND_WEBHOOK_URL": url}
    with pytest.raises(ConfigurationError) as info:
        WebhookConfig.from_env(env)
    assert "FRONTEND_WEBHOOK_URL" in str(info.value)


def test_invalid_url_in_development_also_fails_at_load_time():
    with pytest.raises(ConfigurationError):
        WebhookConfig.from_env({"APP_ENV": "development", "FRONTEND_WEBHOOK_URL": "not a url"})


async def test_missing_webhook_url_is_reported_when_delivering(build_harness):
    from webhook_delivery.exceptions import ConfigurationError as CE

    h = build_harness(ack())  # no FRONTEND_WEBHOOK_URL configured
    with pytest.raises(CE, match="FRONTEND_WEBHOOK_URL"):
        await h.deliver(webhook_url=None)


async def test_configured_url_is_used_and_explicit_url_overrides_it(build_harness):
    h = build_harness(ack(), frontend_webhook_url=WEBHOOK_URL)
    await h.deliver(webhook_url=None)
    await h.deliver(delivery_id="other-1", webhook_url="https://other.example.com/hook")
    assert [str(r.url) for r in h.requests] == [WEBHOOK_URL, "https://other.example.com/hook"]


# ------------------------------------------------------------- .env file handling
def test_parse_env_text_handles_common_syntax():
    values = parse_env_text(
        '# comment\nPLAIN=value\nexport EXPORTED=yes\nQUOTED="has # hash and = sign"\n'
        "SINGLE='single quoted'\nINLINE=5   # trailing comment\n"
        "URL=https://example.com/path#fragment\nEMPTY=\nnot a valid line\n=novalue\n"
    )
    assert values["PLAIN"] == "value" and values["EXPORTED"] == "yes"
    assert values["QUOTED"] == "has # hash and = sign" and values["SINGLE"] == "single quoted"
    assert values["INLINE"] == "5" and values["URL"] == "https://example.com/path#fragment"
    assert values["EMPTY"] == "" and "" not in values


def test_real_environment_wins_over_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "APP_ENV=development\nMAX_ATTEMPTS=2\nFRONTEND_WEBHOOK_URL=http://localhost:9/h\n"
    )
    config = WebhookConfig.load(env_file, environ={"MAX_ATTEMPTS": "7"})
    assert config.max_attempts == 7 and config.frontend_webhook_url == "http://localhost:9/h"


def test_explicit_missing_env_file_is_an_error(tmp_path):
    with pytest.raises(ConfigurationError):
        WebhookConfig.load(tmp_path / "nope.env", environ={})
    with pytest.raises(ConfigurationError):
        find_env_file(environ={"WEBHOOK_ENV_FILE": str(tmp_path / "nope.env")})


def test_load_does_not_mutate_os_environ(tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("MAX_ATTEMPTS", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("APP_ENV=test\nMAX_ATTEMPTS=3\n")
    WebhookConfig.load(env_file)
    assert "MAX_ATTEMPTS" not in os.environ


def test_env_example_documents_every_variable_and_contains_no_secrets():
    example = parse_env_text((ROOT / ".env.example").read_text())
    expected = set(_ENV_FIELDS) | {"WEBHOOK_EXTRA_HEADERS", "EXTRA_RETRYABLE_STATUS_CODES"}
    expected.discard("WEBHOOK_FRONTEND_URL")  # legacy alias, intentionally undocumented
    assert expected <= set(example)
    assert example["WEBHOOK_AUTH_TOKEN"] == "" and example["WEBHOOK_SIGNING_SECRET"] == ""
    assert example["FRONTEND_WEBHOOK_URL"] == ""


def test_env_example_is_loadable_as_is_in_development():
    config = WebhookConfig.load(ROOT / ".env.example", environ={})
    assert config.environment == "development" and config.max_attempts == 5
    assert config.frontend_webhook_url is None  # blank = unset
