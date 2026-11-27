import time
from collections import deque

from fastapi import Request


class SlidingWindowRateLimiter:
    """In-memory dual-window (per-minute + per-day) limiter for single-worker FastAPI."""

    def __init__(
        self, per_minute: int = 15, per_day: int = 50, max_tracked_ips: int = 10_000
    ):
        self.per_minute = per_minute
        self.per_day = per_day
        self.max_tracked_ips = max_tracked_ips
        self._minute_hits: dict[str, deque[float]] = {}
        self._day_hits: dict[str, deque[float]] = {}

    def _evict_if_needed(self, now: float) -> None:
        if len(self._day_hits) <= self.max_tracked_ips:
            return
        cutoff = now - 86_400.0
        stale = [ip for ip, dq in self._day_hits.items() if not dq or dq[-1] < cutoff]
        for ip in stale:
            self._day_hits.pop(ip, None)
            self._minute_hits.pop(ip, None)

    def check(self, client_ip: str) -> tuple[bool, int]:
        now = time.monotonic()
        self._evict_if_needed(now)

        min_dq = self._minute_hits.setdefault(client_ip, deque())
        day_dq = self._day_hits.setdefault(client_ip, deque())

        while min_dq and now - min_dq[0] >= 60.0:
            min_dq.popleft()
        while day_dq and now - day_dq[0] >= 86_400.0:
            day_dq.popleft()

        if len(min_dq) >= self.per_minute:
            retry_after = max(1, int(60.0 - (now - min_dq[0])) + 1)
            return False, retry_after

        if len(day_dq) >= self.per_day:
            retry_after = max(1, int(86_400.0 - (now - day_dq[0])) + 1)
            return False, retry_after

        min_dq.append(now)
        day_dq.append(now)
        return True, 0


def extract_client_ip(request: Request) -> str:
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
