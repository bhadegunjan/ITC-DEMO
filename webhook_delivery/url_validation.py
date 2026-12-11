"""Webhook URL validation (transport security and SSRF protection)."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from .exceptions import InvalidWebhookURLError


def validate_webhook_url(url: str, *, strict: bool) -> str:
    """Validate a destination URL and return it unchanged.

    Always checked: http(s) scheme, a host, no embedded credentials, no whitespace or
    control characters.
    When ``strict`` (staging / production): HTTPS only, and no ``localhost`` or literal
    private / loopback / link-local / reserved IP addresses.

    Limitation: host names are NOT resolved, so a DNS name that points at a private address
    is not detected here. Restrict outbound traffic at the network layer as well.
    """
    # Leading/trailing whitespace usually means a copy-paste mistake in the .env file.
    if not isinstance(url, str) or not url or url != url.strip():
        raise InvalidWebhookURLError("webhook URL must be a non-empty string without whitespace")
    # Control characters (CR/LF) could be used for header injection in some stacks.
    if any(ord(ch) < 33 or ord(ch) == 127 for ch in url):
        raise InvalidWebhookURLError("webhook URL contains whitespace or control characters")
    try:
        parts = urlsplit(url)
        _ = parts.port  # accessing .port raises ValueError for a malformed port like ':abc'
    except ValueError:
        raise InvalidWebhookURLError("webhook URL is malformed") from None
    # Only HTTP(S): refuse file://, ftp://, gopher:// and similar.
    if parts.scheme not in ("http", "https"):
        raise InvalidWebhookURLError("webhook URL must use http or https")
    host = parts.hostname
    if not host:
        raise InvalidWebhookURLError("webhook URL must include a host")
    # Credentials in a URL end up in logs and proxies; use the Authorization header instead.
    if parts.username is not None or parts.password is not None:
        raise InvalidWebhookURLError("credentials in the webhook URL are not allowed")
    if strict:
        # Plain HTTP would expose the recipe payload and the bearer token on the network.
        if parts.scheme != "https":
            raise InvalidWebhookURLError("webhook URL must use https in staging/production")
        # Never let a misconfiguration point the sender at the machine it runs on.
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise InvalidWebhookURLError("webhook URL must not target a local host")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            pass  # not an IP literal: it is a DNS name, which we cannot judge without resolving
        else:
            # Block internal ranges (e.g. cloud metadata 169.254.169.254, 10.x, 127.x).
            if (
                address.is_private
                or address.is_loopback
                or address.is_link_local
                or address.is_reserved
                or address.is_unspecified
                or address.is_multicast
            ):
                raise InvalidWebhookURLError("webhook URL must not target a private address")
    return url
