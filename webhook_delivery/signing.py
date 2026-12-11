"""HMAC-SHA256 request signing, shared by the sender (client.py) and any receiver.

Why sign? A bearer token proves WHO is calling; a signature additionally proves the body was
not modified in transit and (with the timestamp) limits replay of captured requests.
"""

from __future__ import annotations

import hashlib
import hmac
import time

SIGNATURE_HEADER = "X-Webhook-Signature"
TIMESTAMP_HEADER = "X-Webhook-Timestamp"
SIGNATURE_PREFIX = "sha256="  # tells the receiver which algorithm was used


def compute_signature(secret: str, timestamp: int | str, body: bytes) -> str:
    """Return ``sha256=<hex>`` = HMAC-SHA256(secret, "<timestamp>." + body)."""
    # The timestamp is part of the signed message, so changing it invalidates the signature.
    message = f"{timestamp}.".encode() + body
    digest = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return SIGNATURE_PREFIX + digest


def verify_signature(
    secret: str,
    body: bytes,
    timestamp: str,
    signature: str,
    *,
    tolerance_seconds: float = 300.0,
    now: float | None = None,
) -> bool:
    """Receiver-side check (shipped so the frontend team can reuse it, and for our tests).

    Returns False if the timestamp is not an integer, is outside ``tolerance_seconds`` of
    now (replay protection), or the signature does not match.
    """
    try:
        sent_at = int(timestamp)
    except (TypeError, ValueError):
        return False
    reference = time.time() if now is None else now
    # Old (or far-future) timestamps are rejected so a captured request cannot be replayed later.
    if abs(reference - sent_at) > tolerance_seconds:
        return False
    expected = compute_signature(secret, sent_at, body)
    # compare_digest takes the same time whether 1 or 60 characters match, which defeats
    # timing attacks. A plain == would leak how many leading characters were correct.
    return hmac.compare_digest(expected.encode("utf-8"), signature.encode("utf-8"))
