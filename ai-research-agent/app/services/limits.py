"""Thread-safe in-memory sliding-window rate limiter (per process)."""
import threading
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow_many(
        self,
        checks: list[tuple[str, str, int, int]],
    ) -> tuple[bool, int]:
        """
        Atomically check and record multiple rate limits.

        Each check contains:
        (bucket, key, limit, window_seconds)

        If any limit is reached, no new hits are recorded.
        Returns (allowed, retry_after_seconds).
        """
        now = time.monotonic()

        with self._lock:
            active_checks = []

            for bucket, key, limit, window_s in checks:
                if limit <= 0:
                    continue

                hits = self._hits[(bucket, key)]

                while hits and now - hits[0] >= window_s:
                    hits.popleft()

                active_checks.append(
                    (hits, limit, window_s)
                )

            blocked_retries = []

            for hits, limit, window_s in active_checks:
                if len(hits) >= limit:
                    retry = int(
                        window_s - (now - hits[0])
                    ) + 1
                    blocked_retries.append(retry)

            if blocked_retries:
                return False, max(blocked_retries)

            for hits, _, _ in active_checks:
                hits.append(now)

            return True, 0

    def allow(
        self,
        bucket: str,
        key: str,
        limit: int,
        window_s: int,
    ) -> tuple[bool, int]:
        """Record a single hit. limit <= 0 disables the check."""
        return self.allow_many([
            (bucket, key, limit, window_s)
        ])

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindowLimiter()