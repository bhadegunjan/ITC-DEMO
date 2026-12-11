"""In-process idempotency: single-flight for running deliveries + a bounded success cache.

IMPORTANT LIMITATIONS (also stated in the README):
  * State lives in this process's memory only. It is lost on restart and is NOT shared
    between worker processes or servers.
  * Therefore it can only reduce duplicates, never guarantee exactly-once delivery.
  * True duplicate protection requires the RECEIVER to de-duplicate on ``delivery_id``
    (and durable sender-side storage if deliveries must survive crashes).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable

from .exceptions import DeliveryConflictError
from .models import DeliveryResult, DeliveryStatus, WebhookPayload


def fingerprint(payload: WebhookPayload, url: str) -> str:
    """Stable hash of what makes two deliveries "the same" (the timestamp is excluded)."""
    canonical = json.dumps(
        {
            "request_id": payload.request_id,
            "event_type": payload.event_type,
            "url": url,
            "recipe_response": payload.recipe_response,
        },
        sort_keys=True,  # key order must not change the hash
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class IdempotencyStore:
    """Remembers running and recently-successful deliveries by ``delivery_id``."""

    def __init__(
        self,
        *,
        max_entries: int,
        ttl_seconds: float,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Set cache limits, the injectable clock and the empty in-flight/completed maps."""
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._monotonic = monotonic  # injectable clock so tests can fast-forward time
        # delivery_id -> (fingerprint, running task). Lets concurrent duplicates share one task.
        self._in_flight: dict[str, tuple[str, asyncio.Task[DeliveryResult]]] = {}
        # delivery_id -> (fingerprint, result, expiry). OrderedDict gives cheap LRU eviction.
        self._completed: OrderedDict[str, tuple[str, DeliveryResult, float]] = OrderedDict()

    @property
    def in_flight_count(self) -> int:
        """Number of deliveries currently running (useful for health checks and tests)."""
        return len(self._in_flight)

    def lookup(
        self, delivery_id: str, fp: str
    ) -> tuple[DeliveryResult | None, asyncio.Task[DeliveryResult] | None]:
        """Return ``(cached_success, running_task)``; at most one of them is not ``None``.

        Raises ``DeliveryConflictError`` if the id is known but with a different fingerprint.
        """
        entry = self._completed.get(delivery_id)
        if entry is not None and self._monotonic() >= entry[2]:
            del self._completed[delivery_id]  # expired: forget it
            entry = None
        if entry is not None:
            self._check(entry[0], fp, delivery_id)
            return entry[1], None
        running = self._in_flight.get(delivery_id)
        if running is not None:
            self._check(running[0], fp, delivery_id)
            return None, running[1]
        return None, None

    @staticmethod
    def _check(known: str, new: str, delivery_id: str) -> None:
        """Reusing one delivery_id for DIFFERENT content would corrupt idempotency: refuse."""
        if known != new:
            raise DeliveryConflictError(
                f"delivery_id {delivery_id!r} was already used with a different payload "
                "or destination; delivery_id must identify exactly one delivery"
            )

    def register(self, delivery_id: str, fp: str, task: asyncio.Task[DeliveryResult]) -> None:
        """Record a newly started delivery so concurrent duplicates can join it."""
        self._in_flight[delivery_id] = (fp, task)

    def complete(self, delivery_id: str, fp: str, result: DeliveryResult) -> None:
        """Remember a SUCCESS. Failures are never cached so they can be re-driven later."""
        if result.status is not DeliveryStatus.SUCCESS or self._max_entries <= 0:
            return
        self._completed[delivery_id] = (fp, result, self._monotonic() + self._ttl)
        self._completed.move_to_end(delivery_id)  # most recently used goes last
        while len(self._completed) > self._max_entries:
            self._completed.popitem(last=False)  # evict the oldest to keep memory bounded

    def release(self, delivery_id: str) -> None:
        """Forget a running delivery (called when it finishes, fails or is cancelled)."""
        self._in_flight.pop(delivery_id, None)

    async def cancel_in_flight(self) -> None:
        """Cancel every running delivery and wait for them to unwind (used by shutdown)."""
        tasks = [task for _, task in self._in_flight.values()]
        for task in tasks:
            task.cancel()
        # return_exceptions=True: collect CancelledError instead of raising it here.
        await asyncio.gather(*tasks, return_exceptions=True)
