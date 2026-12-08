"""Reference answers and per-client request limits for the demo."""
from __future__ import annotations

import time
from typing import Callable, Mapping

DEMO_BLOCKED_PREFIXES = ("/api/cookie", "/api/me", "/api/pairs", "/api/prompts")
RATE_LIMITED_PREFIXES = ("/api/stage", "/api/discover", "/api/plan")

# Reference primary asset for each metric in the three published examples.
# These labels describe the demo catalog and never participate in selection.
DEMO_CASE_ANSWERS = {
    "last 7 days dau and ctr by platform": {"DAU": "app.user_active_d", "CTR": "app.ad_perf_board_d"},
    "last 30 days ctr by platform": {"CTR": "app.ad_perf_board_d"},
    "last 7 days dau and gmv by channel": {"DAU": "app.user_active_d", "GMV": "app.trade_overview_d"},
}


class RateLimiter:
    """Per-client token bucket with bounded key storage and least-recently-used eviction."""

    def __init__(self, per_minute: float, burst: int, clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000) -> None:
        self.rate, self.burst, self.clock, self.max_keys = max(per_minute, 0.001) / 60.0, max(1, burst), clock, max_keys
        self._buckets: dict[str, tuple[float, float]] = {}      # key → (tokens, last)

    def allow(self, key: str) -> tuple[bool, int]:
        """Return the admission decision and the suggested retry delay in seconds."""
        now = self.clock()
        tokens, last = self._buckets.pop(key, (float(self.burst), now))
        tokens = min(float(self.burst), tokens + (now - last) * self.rate)
        ok = tokens >= 1.0
        if ok:
            tokens -= 1.0
        self._buckets[key] = (tokens, now)                        # Reinsertion updates recency.
        while len(self._buckets) > self.max_keys:
            self._buckets.pop(next(iter(self._buckets)))
        return ok, 0 if ok else max(1, int((1.0 - tokens) / self.rate + 0.999))


def client_ip(headers: Mapping[str, str], peer: str | None, trust_proxy: bool = True) -> str:
    """Use the immediate peer unless a trusted proxy supplies the client address."""
    if not trust_proxy:
        return peer or "unknown"
    h = {k.lower(): v for k, v in headers.items()}
    xff = [p.strip() for p in (h.get("x-forwarded-for") or "").split(",") if p.strip()]
    return xff[-1] if xff else (peer or "unknown")
