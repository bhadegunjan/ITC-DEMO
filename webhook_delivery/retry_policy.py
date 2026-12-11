"""Retry policy: attempt budget, exponential backoff with jitter, Retry-After parsing.

Pure logic with no I/O and no sleeping, so every rule can be unit-tested instantly.
(The actual waiting is done by ``delivery_service`` with ``asyncio.sleep``, which does not
block the event loop.)
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from .config import WebhookConfig

# "Retry-After: 120" - 1 to 9 digits only (rejects negatives, decimals and absurdly long numbers).
_DELTA_SECONDS = re.compile(r"^\d{1,9}$")


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Parse a ``Retry-After`` header (RFC 9110): delta-seconds OR an HTTP-date.

    Returns the number of seconds to wait, or ``None`` if the header is absent/invalid
    (an invalid header is ignored and normal backoff is used instead).
    A date in the past yields ``0.0``.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    # Form 1: a plain number of seconds, e.g. "120".
    if _DELTA_SECONDS.fullmatch(text):
        return float(int(text))
    # Form 2: an HTTP-date, e.g. "Wed, 21 Oct 2026 07:28:00 GMT".
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None  # garbage header: ignore it
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)  # HTTP dates are always GMT/UTC
    reference = now or datetime.now(UTC)
    return max(0.0, (when - reference).total_seconds())  # never negative


class RetryPolicy:
    """Decides WHETHER and WHEN to retry.

    ``max_attempts`` is the TOTAL number of HTTP attempts INCLUDING the first one.
    ``max_attempts=5`` means 1 initial attempt + at most 4 retries.

    Backoff for the retry that follows failed attempt ``n`` (1-based)::

        ceiling = min(max_delay, initial_delay * multiplier ** (n - 1))   # exponential growth
        delay   = ceiling / 2 + random() * ceiling / 2                    # "equal jitter"

    * Exponential growth gives a struggling receiver progressively more time to recover.
    * The cap (``max_delay``) keeps waits bounded.
    * Jitter spreads clients out so they do not all retry at the same instant (a
      "thundering herd"). "Equal jitter" keeps at least half of the exponential delay, so
      retries still genuinely back off.
    * If the server sent a valid ``Retry-After`` the delay is never shorter than it
      (clamped to ``retry_after_max`` so a hostile/buggy header cannot stall us for days).
    """

    def __init__(
        self,
        *,
        max_attempts: int,
        initial_delay: float,
        max_delay: float,
        multiplier: float,
        retry_after_max: float,
        random_fn: Callable[[], float] = random.random,
    ) -> None:
        """Store the attempt budget, backoff parameters and the injectable jitter source."""
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.multiplier = multiplier
        self.retry_after_max = retry_after_max
        # Injectable so tests can make jitter deterministic (random_fn=lambda: 0.5).
        self._random = random_fn

    @classmethod
    def from_config(
        cls, config: WebhookConfig, *, random_fn: Callable[[], float] = random.random
    ) -> RetryPolicy:
        """Build a policy from validated configuration."""
        return cls(
            max_attempts=config.max_attempts,
            initial_delay=config.initial_retry_delay_seconds,
            max_delay=config.max_retry_delay_seconds,
            multiplier=config.backoff_multiplier,
            retry_after_max=config.retry_after_max_seconds,
            random_fn=random_fn,
        )

    def should_retry(self, attempts_made: int) -> bool:
        """True if another attempt is allowed after ``attempts_made`` attempts have been made."""
        return attempts_made < self.max_attempts

    def backoff_ceiling(self, failed_attempt: int) -> float:
        """Upper bound of the delay after attempt ``failed_attempt`` (before jitter)."""
        if failed_attempt < 1:
            raise ValueError("failed_attempt is 1-based")
        # Attempt 1 -> initial; attempt 2 -> initial*mult; attempt 3 -> initial*mult^2; ...
        return min(self.max_delay, self.initial_delay * self.multiplier ** (failed_attempt - 1))

    def compute_delay(self, failed_attempt: int, retry_after: float | None = None) -> float:
        """Seconds to sleep before the next attempt (jittered, honouring Retry-After)."""
        ceiling = self.backoff_ceiling(failed_attempt)
        # Equal jitter: somewhere between ceiling/2 and ceiling.
        delay = ceiling / 2 + self._random() * ceiling / 2
        if retry_after is not None and retry_after > 0:
            # Respect the server's request, but only up to our own safety cap, and never
            # wait LESS than the normal backoff would have.
            delay = max(delay, min(retry_after, self.retry_after_max))
        return delay
