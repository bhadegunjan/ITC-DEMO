"""Timing helper shared by the client and the delivery runner (one rounding rule for logs)."""

from __future__ import annotations


def to_ms(seconds: float) -> int:
    """Convert a duration in seconds to whole milliseconds (the ``elapsed_ms`` log unit)."""
    return round(seconds * 1000)
