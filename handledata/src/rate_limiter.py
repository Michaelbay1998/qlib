# -*- coding: utf-8 -*-
"""
Token bucket rate limiter for Tushare API.

Tushare free tier limit: ~800 requests per minute.
We default to 200 req/min for safe margin.
"""

import time
import threading


class TokenBucketRateLimiter:
    """
    Thread-safe token bucket rate limiter.

    Usage:
        limiter = TokenBucketRateLimiter(rate=200/60.0)
        with limiter:
            api_call()
    """

    def __init__(self, rate: float, burst: int = 10):
        """
        Args:
            rate: Max sustained requests per second.
            burst: Max instantaneous burst size.
        """
        self._rate = rate
        self._burst = float(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available, then consume it."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            self._last_refill = now
            if self._tokens < 1.0:
                sleep_time = (1.0 - self._tokens) / self._rate
                if sleep_time > 0:
                    time.sleep(sleep_time)
                self._tokens = 0.0
            else:
                self._tokens -= 1.0

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        pass
