"""Station 4b — Thompson Sampling Multi-Armed Bandit + Per-Provider Circuit Breaker.

Provides adaptive, self-healing provider selection for NeuroGate:
  - Maintains a discounted Beta(alpha, beta) posterior per provider arm so recent
    rate-limit storms (HTTP 429) or 5xx outages dominate stale historical successes.
  - Tracks EWMA latency and rolling empirical p95 tail latency per provider,
    penalizing lagging providers (e.g., 10s-100s stalls) smoothly.
  - Enforces a 3-state CircuitBreaker (CLOSED -> OPEN -> HALF_OPEN) per provider
    to immediately skip unhealthy endpoints and probe them after cooldown.
  - Thread-safe for concurrent FastAPI / async gateway workloads.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


@dataclass
class CircuitBreaker:
    """Per-provider 3-state circuit breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    half_open_max_probes: int = 1
    state: CircuitState = "CLOSED"
    consecutive_failures: int = 0
    opened_at: float = 0.0
    total_trips: int = 0
    half_open_probes_in_flight: int = 0

    def peek_state(self, now: float | None = None) -> CircuitState:
        """Inspect effective circuit state without consuming a HALF_OPEN probe."""
        ts = time.monotonic() if now is None else now
        if self.state == "OPEN" and (ts - self.opened_at) >= self.cooldown_seconds:
            return "HALF_OPEN"
        return self.state

    def can_execute(self, now: float | None = None) -> bool:
        """Return True if a request is permitted to execute against this provider."""
        ts = time.monotonic() if now is None else now
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            if (ts - self.opened_at) >= self.cooldown_seconds:
                self.state = "HALF_OPEN"
                self.half_open_probes_in_flight = 1
                return True
            return False
        # HALF_OPEN
        if self.half_open_probes_in_flight < self.half_open_max_probes:
            self.half_open_probes_in_flight += 1
            return True
        return False

    def record_success(self) -> None:
        """Reset failure streak and close the circuit."""
        self.consecutive_failures = 0
        self.half_open_probes_in_flight = 0
        self.state = "CLOSED"

    def record_failure(self, now: float | None = None) -> None:
        """Record a failure and trip the circuit if threshold reached or probe failed."""
        ts = time.monotonic() if now is None else now
        self.consecutive_failures += 1
        if self.state == "HALF_OPEN" or self.consecutive_failures >= self.failure_threshold:
            if self.state != "OPEN":
                self.total_trips += 1
            self.state = "OPEN"
            self.opened_at = ts
            self.half_open_probes_in_flight = 0


@dataclass
class ProviderArm:
    """Bandit arm statistics and health state for a single upstream provider."""

    provider: str
    tier: str = "frontier_cloud"
    alpha: float = 2.0
    beta: float = 1.0
    ewma_latency_ms: float = 350.0
    ewma_p95_ms: float = 500.0
    recent_latencies: deque[float] = field(default_factory=lambda: deque(maxlen=64))
    total_calls: int = 0
    success_count: int = 0
    error_count: int = 0
    rate_limit_count: int = 0
    last_status_code: int | None = None
    last_error: str | None = None
    last_updated: float = field(default_factory=time.time)
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)

    @property
    def success_rate(self) -> float:
        if self.total_calls == 0:
            return self.alpha / (self.alpha + self.beta)
        return self.success_count / self.total_calls

    @property
    def posterior_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def p95_latency_ms(self) -> float:
        if len(self.recent_latencies) >= 4:
            emp_p95 = float(np.percentile(list(self.recent_latencies), 95))
            return 0.65 * emp_p95 + 0.35 * self.ewma_p95_ms
        return self.ewma_p95_ms


class ThompsonSamplingBandit:
    """Non-stationary Thompson Sampling provider router with Circuit Breakers.

    Each arm samples ``p ~ Beta(alpha, beta)`` and applies a smooth tail-latency
    discount factor ``1 / (1 + w * (p95_ms / ref_ms))``. Providers whose circuit
    breaker is ``OPEN`` are skipped automatically until their cooldown elapses.
    """

    DEFAULT_TIER_LATENCY_MS: dict[str, float] = {
        "local": 140.0,
        "cheap_cloud": 420.0,
        "frontier_cloud": 950.0,
        "mock": 25.0,
    }

    def __init__(
        self,
        providers: dict[str, str] | None = None,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        latency_penalty_weight: float = 0.45,
        latency_reference_ms: float = 1500.0,
        ewma_alpha: float = 0.25,
        max_effective_n: float = 36.0,
        seed: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._rng = np.random.default_rng(seed)
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.01, float(cooldown_seconds))
        self.latency_penalty_weight = max(0.0, float(latency_penalty_weight))
        self.latency_reference_ms = max(50.0, float(latency_reference_ms))
        self.ewma_alpha = float(np.clip(ewma_alpha, 0.05, 0.95))
        self.max_effective_n = max(6.0, float(max_effective_n))
        self._arms: dict[str, ProviderArm] = {}

        default_providers = providers or {
            "local_specserve": "local",
            "gemini_flash_lite": "cheap_cloud",
            "openai_mini": "cheap_cloud",
            "openrouter_frontier": "frontier_cloud",
            "gemini_pro": "frontier_cloud",
            "openai_frontier": "frontier_cloud",
            "mock_local": "mock",
            "mock_frontier": "mock",
        }
        for name, tier in default_providers.items():
            self.register_provider(name, tier=tier)

    def register_provider(
        self,
        provider: str,
        tier: str = "frontier_cloud",
        initial_latency_ms: float | None = None,
    ) -> ProviderArm:
        """Register a provider arm if not already tracked."""
        with self._lock:
            if provider in self._arms:
                if tier:
                    self._arms[provider].tier = tier
                return self._arms[provider]
            base_lat = (
                float(initial_latency_ms)
                if initial_latency_ms is not None
                else self.DEFAULT_TIER_LATENCY_MS.get(tier, 500.0)
            )
            arm = ProviderArm(
                provider=provider,
                tier=tier,
                ewma_latency_ms=base_lat,
                ewma_p95_ms=base_lat * 1.25,
                breaker=CircuitBreaker(
                    failure_threshold=self.failure_threshold,
                    cooldown_seconds=self.cooldown_seconds,
                ),
            )
            self._arms[provider] = arm
            return arm

    def unregister_provider(self, provider: str) -> bool:
        """Remove a custom provider arm from the bandit registry."""
        with self._lock:
            return self._arms.pop(provider, None) is not None

    def _latency_factor(self, p95_ms: float) -> float:
        ratio = max(0.0, p95_ms) / self.latency_reference_ms
        return 1.0 / (1.0 + self.latency_penalty_weight * ratio)

    def _expected_utility(self, arm: ProviderArm) -> float:
        return arm.posterior_mean * self._latency_factor(arm.p95_latency_ms)

    def select_provider_with_details(
        self,
        candidates: Sequence[str],
        *,
        deterministic: bool = False,
        now: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Select the best available provider from ``candidates`` with score metadata."""
        if not candidates:
            raise ValueError("candidates must contain at least one provider name.")

        ts = time.monotonic() if now is None else now
        with self._lock:
            eligible: list[ProviderArm] = []
            skipped_open: list[str] = []

            for name in candidates:
                arm = self._arms.get(name) or self.register_provider(name)
                if arm.breaker.can_execute(now=ts):
                    eligible.append(arm)
                else:
                    skipped_open.append(name)

            all_circuits_open = False
            if not eligible:
                # Emergency fallback: choose the provider closest to cooldown recovery
                all_circuits_open = True
                eligible = [self._arms[name] for name in candidates]
                eligible.sort(
                    key=lambda a: (a.breaker.opened_at, -self._expected_utility(a))
                )
                chosen = eligible[0]
                return chosen.provider, {
                    "selected": chosen.provider,
                    "all_circuits_open": True,
                    "skipped_open": skipped_open,
                    "sampled_scores": {
                        a.provider: round(self._expected_utility(a), 4) for a in eligible
                    },
                }

            sampled_scores: dict[str, float] = {}
            best_arm = eligible[0]
            best_score = -math.inf

            for arm in eligible:
                if deterministic:
                    theta = arm.posterior_mean
                else:
                    theta = float(self._rng.beta(max(arm.alpha, 1e-3), max(arm.beta, 1e-3)))
                score = theta * self._latency_factor(arm.p95_latency_ms)
                sampled_scores[arm.provider] = round(score, 4)
                if score > best_score:
                    best_score = score
                    best_arm = arm

            return best_arm.provider, {
                "selected": best_arm.provider,
                "all_circuits_open": all_circuits_open,
                "skipped_open": skipped_open,
                "sampled_scores": sampled_scores,
                "selected_circuit_state": best_arm.breaker.peek_state(now=ts),
                "selected_p95_ms": round(best_arm.p95_latency_ms, 2),
            }

    def select_provider(
        self,
        candidates: Sequence[str],
        *,
        deterministic: bool = False,
        now: float | None = None,
    ) -> str:
        """Select a provider via latency-aware Thompson Sampling, skipping OPEN circuits."""
        provider, _ = self.select_provider_with_details(
            candidates, deterministic=deterministic, now=now
        )
        return provider

    def record_outcome(
        self,
        provider: str,
        success: bool,
        latency_ms: float,
        status_code: int = 200,
        *,
        error: str | None = None,
        now: float | None = None,
    ) -> None:
        """Update Beta posterior, EWMA latency, and CircuitBreaker after a call."""
        ts = time.monotonic() if now is None else now
        lat = max(0.0, float(latency_ms))
        is_rate_limit = status_code == 429
        is_server_error = status_code >= 500 or status_code == 408
        effective_success = bool(success) and not is_rate_limit and not is_server_error

        with self._lock:
            arm = self._arms.get(provider) or self.register_provider(provider)
            arm.total_calls += 1
            arm.last_status_code = int(status_code)
            arm.last_updated = time.time()

            # Update latency metrics (also track slow failures/timeouts so lagging arms get penalized)
            arm.recent_latencies.append(lat)
            arm.ewma_latency_ms = (
                self.ewma_alpha * lat + (1.0 - self.ewma_alpha) * arm.ewma_latency_ms
            )
            tail_obs = max(lat, arm.ewma_latency_ms)
            arm.ewma_p95_ms = (
                0.30 * tail_obs + 0.70 * arm.ewma_p95_ms
            )

            if effective_success:
                arm.success_count += 1
                arm.alpha += 1.0
                arm.last_error = None
                arm.breaker.record_success()
            else:
                arm.error_count += 1
                arm.last_error = error or f"HTTP {status_code}"
                if is_rate_limit:
                    arm.rate_limit_count += 1
                    arm.beta += 2.0
                else:
                    arm.beta += 1.5
                arm.breaker.record_failure(now=ts)

            # Discounted non-stationary window so bandit adapts quickly to regime shifts
            total_mass = arm.alpha + arm.beta
            if total_mass > self.max_effective_n:
                scale = self.max_effective_n / total_mass
                arm.alpha = max(1.0, arm.alpha * scale)
                arm.beta = max(1.0, arm.beta * scale)

    def get_circuit_state(self, provider: str, now: float | None = None) -> CircuitState:
        with self._lock:
            arm = self._arms.get(provider)
            if arm is None:
                return "CLOSED"
            return arm.breaker.peek_state(now=now)

    def get_health_snapshot(self, now: float | None = None) -> list[dict[str, Any]]:
        """Return live provider health metrics formatted for the Control Plane Dashboard."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            raw_utilities: dict[str, float] = {}
            for name, arm in self._arms.items():
                state = arm.breaker.peek_state(now=ts)
                util = 0.0 if state == "OPEN" else self._expected_utility(arm)
                raw_utilities[name] = util

            util_sum = sum(raw_utilities.values()) or 1.0
            tier_order = {"local": 0, "cheap_cloud": 1, "frontier_cloud": 2, "mock": 3}

            snapshot: list[dict[str, Any]] = []
            for arm in sorted(
                self._arms.values(),
                key=lambda a: (tier_order.get(a.tier, 9), a.provider),
            ):
                state = arm.breaker.peek_state(now=ts)
                snapshot.append(
                    {
                        "provider": arm.provider,
                        "tier": arm.tier,
                        "circuit_state": state,
                        "success_rate": round(arm.success_rate, 4),
                        "posterior_mean": round(arm.posterior_mean, 4),
                        "ewma_latency_ms": round(arm.ewma_latency_ms, 2),
                        "p95_latency_ms": round(arm.p95_latency_ms, 2),
                        "arm_weight": round(raw_utilities[arm.provider] / util_sum, 4),
                        "alpha": round(arm.alpha, 2),
                        "beta": round(arm.beta, 2),
                        "total_calls": arm.total_calls,
                        "success_count": arm.success_count,
                        "error_count": arm.error_count,
                        "rate_limit_count": arm.rate_limit_count,
                        "consecutive_failures": arm.breaker.consecutive_failures,
                        "total_trips": arm.breaker.total_trips,
                        "last_status_code": arm.last_status_code,
                        "last_error": arm.last_error,
                    }
                )
            return snapshot
