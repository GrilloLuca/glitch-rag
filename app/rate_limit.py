"""In-memory request limits for the public deployment.

Counters live in the process: they are exact only with a single instance
(Cloud Run --max-instances=1) and they reset when the instance restarts.
The prepaid Gemini credits, with auto-reload off, stay the hard spending cap.
"""

import time
from collections import deque
from collections.abc import Callable

from fastapi import Request

MINUTE = 60.0
DAY = 24 * 60 * 60.0
GLOBAL_KEY = "*"


class SlidingWindow:
    """At most `max_requests` per key in any `window_seconds` interval."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def retry_after(self, key: str, now: float) -> float | None:
        """Seconds to wait before `key` may make a request, or None if it may now."""
        hits = self._hits.get(key)
        if hits is None:
            return None
        while hits and hits[0] <= now - self.window_seconds:
            hits.popleft()
        if not hits:
            del self._hits[key]  # forget idle clients, so memory stays bounded
            return None
        if len(hits) < self.max_requests:
            return None
        return hits[0] + self.window_seconds - now

    def record(self, key: str, now: float) -> None:
        self._hits.setdefault(key, deque()).append(now)


class RateLimiter:
    """Per-client limits per minute and per day, plus a daily cap for all clients together.

    Only allowed requests are counted: a client that keeps retrying while
    blocked does not push its own wait further.
    """

    def __init__(
        self,
        per_client_per_minute: int,
        per_client_per_day: int,
        global_per_day: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._windows: list[tuple[SlidingWindow, bool]] = [
            (SlidingWindow(per_client_per_minute, MINUTE), True),
            (SlidingWindow(per_client_per_day, DAY), True),
            (SlidingWindow(global_per_day, DAY), False),
        ]

    def check(self, client: str) -> float | None:
        """Records the request and returns None, or returns the seconds to wait."""
        now = self._clock()
        keys = [(window, client if per_client else GLOBAL_KEY) for window, per_client in self._windows]
        waits = [wait for window, key in keys if (wait := window.retry_after(key, now)) is not None]
        if waits:
            return max(waits)
        for window, key in keys:
            window.record(key, now)
        return None


def client_address(request: Request) -> str:
    """The rightmost X-Forwarded-For entry, which Google's front end appends.

    Entries further left come from the client and can be forged. If the
    rightmost entry were a proxy instead, all clients would share one
    counter: stricter, never looser.
    """
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"
