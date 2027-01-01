"""Token-Aware Per-Client Rate Limiter (RPM / TPM) & Hard Budget Guard.

Inspired by Kong AI Gateway & LiteLLM: enforces optional per-client sliding-window
requests-per-minute (RPM) and tokens-per-minute (TPM) limits plus daily USD cutoff
to prevent runaway coding-agent loops from draining API credits.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RateLimitDecision:
    allowed: bool
    reason: str = ""
    retry_after_sec: int = 0
    remaining_rpm: int | None = None
    remaining_tpm: int | None = None


class ClientRateLimiter:
    """Thread-safe 60-second sliding-window RPM & TPM rate limiter per client."""

    def __init__(self, rpm_limit: int = 0, tpm_limit: int = 0, window_sec: float = 60.0) -> None:
        self.rpm_limit = max(0, int(rpm_limit))
        self.tpm_limit = max(0, int(tpm_limit))
        self.window_sec = max(1.0, float(window_sec))
        self._lock = threading.RLock()
        # client_id -> deque[(monotonic_ts, tokens)]
        self._buckets: dict[str, deque[tuple[float, int]]] = {}

    def check_and_consume(
        self,
        client_id: str,
        estimated_tokens: int = 0,
        *,
        now: float | None = None,
    ) -> RateLimitDecision:
        if self.rpm_limit <= 0 and self.tpm_limit <= 0:
            return RateLimitDecision(allowed=True)

        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_sec
        key = (client_id or "default").strip().lower()
        req_tokens = max(0, int(estimated_tokens))

        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0][0] <= cutoff:
                dq.popleft()

            cur_rpm = len(dq)
            cur_tpm = sum(tok for _, tok in dq)

            if self.rpm_limit > 0 and cur_rpm + 1 > self.rpm_limit:
                retry_after = max(1, int(self.window_sec - (ts - dq[0][0])) + 1) if dq else 1
                return RateLimitDecision(
                    allowed=False,
                    reason=f"Client '{key}' exceeded RPM limit ({self.rpm_limit} req/min).",
                    retry_after_sec=retry_after,
                    remaining_rpm=0,
                    remaining_tpm=max(0, self.tpm_limit - cur_tpm) if self.tpm_limit > 0 else None,
                )

            if self.tpm_limit > 0 and cur_tpm + req_tokens > self.tpm_limit:
                retry_after = max(1, int(self.window_sec - (ts - dq[0][0])) + 1) if dq else 1
                return RateLimitDecision(
                    allowed=False,
                    reason=f"Client '{key}' exceeded TPM limit ({self.tpm_limit} tok/min).",
                    retry_after_sec=retry_after,
                    remaining_rpm=max(0, self.rpm_limit - cur_rpm) if self.rpm_limit > 0 else None,
                    remaining_tpm=0,
                )

            dq.append((ts, req_tokens))
            return RateLimitDecision(
                allowed=True,
                remaining_rpm=max(0, self.rpm_limit - (cur_rpm + 1)) if self.rpm_limit > 0 else None,
                remaining_tpm=max(0, self.tpm_limit - (cur_tpm + req_tokens)) if self.tpm_limit > 0 else None,
            )

    def record_additional_tokens(self, client_id: str, extra_tokens: int, *, now: float | None = None) -> None:
        """Account for actual completion tokens after upstream finishes."""
        if self.tpm_limit <= 0 or extra_tokens <= 0:
            return
        ts = time.monotonic() if now is None else now
        key = (client_id or "default").strip().lower()
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            if dq:
                last_ts, last_tok = dq.pop()
                dq.append((last_ts, last_tok + int(extra_tokens)))
            else:
                dq.append((ts, int(extra_tokens)))
