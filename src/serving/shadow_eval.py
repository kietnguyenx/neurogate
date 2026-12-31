"""Station 6 — Async Shadow Traffic Evaluator (Zero-Impact Background Canary).

Samples a configurable fraction (default 5-10%) of completed gateway responses via
non-blocking `asyncio.create_task`, replays the cloned request against a shadow
candidate model, computes semantic drift (token-Jaccard + length ratio + JSON
validity check) & latency delta, flags potential Silent Regressions, and records
telemetry into `TelemetryStore`.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


_WORD_RE = re.compile(r"[\w\u00C0-\u1EF9]+", re.UNICODE)


@dataclass
class ShadowEvalResult:
    request_id: str
    primary_model: str
    shadow_model: str
    shadow_provider: str
    token_jaccard: float
    length_ratio: float
    drift_score: float
    latency_delta_ms: float
    primary_json_valid: bool | None
    shadow_json_valid: bool | None
    silent_regression: bool
    timestamp: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tokenize_set(text: str) -> set[str]:
    return {tok.lower() for tok in _WORD_RE.findall(text or "")}


def compute_semantic_drift(
    primary_text: str,
    shadow_text: str,
    require_json: bool = False,
    drift_threshold: float = 0.45,
) -> dict[str, Any]:
    """Compute token-Jaccard, length ratio, JSON validity & semantic drift in [0, 1]."""
    a_tokens = _tokenize_set(primary_text)
    b_tokens = _tokenize_set(shadow_text)

    if not a_tokens and not b_tokens:
        jaccard = 1.0
    elif not a_tokens or not b_tokens:
        jaccard = 0.0
    else:
        jaccard = len(a_tokens & b_tokens) / len(a_tokens | b_tokens)

    len_a = len((primary_text or "").strip())
    len_b = len((shadow_text or "").strip())
    if len_a == 0 and len_b == 0:
        length_ratio = 1.0
    elif max(len_a, len_b) == 0:
        length_ratio = 0.0
    else:
        length_ratio = min(len_a, len_b) / max(len_a, len_b)

    primary_json_valid: bool | None = None
    shadow_json_valid: bool | None = None
    json_regression = False

    if require_json:
        try:
            json.loads(primary_text)
            primary_json_valid = True
        except Exception:
            primary_json_valid = False
        try:
            json.loads(shadow_text)
            shadow_json_valid = True
        except Exception:
            shadow_json_valid = False
        if primary_json_valid and not shadow_json_valid:
            json_regression = True

    similarity = 0.7 * jaccard + 0.3 * length_ratio
    drift = max(0.0, min(1.0, 1.0 - similarity))
    if json_regression:
        drift = max(drift, 0.85)

    silent_regression = bool(json_regression or drift >= drift_threshold)

    return {
        "token_jaccard": round(jaccard, 4),
        "length_ratio": round(length_ratio, 4),
        "drift_score": round(drift, 4),
        "primary_json_valid": primary_json_valid,
        "shadow_json_valid": shadow_json_valid,
        "silent_regression": silent_regression,
    }


def _extract_assistant_text(completion_payload: dict[str, Any]) -> str:
    choices = completion_payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        return json.dumps(tool_calls, ensure_ascii=False)
    return ""


class AsyncShadowEvaluator:
    """Non-blocking shadow traffic evaluator backed by asyncio background tasks."""

    def __init__(
        self,
        dispatcher: Any,
        telemetry_store: Any | None = None,
        sample_rate: float = 0.05,
        shadow_provider: str = "mock_frontier",
        shadow_model: str = "mock/neurogate-shadow-candidate",
        drift_threshold: float = 0.45,
        rng: random.Random | None = None,
        on_result: Callable[[ShadowEvalResult], None] | None = None,
    ) -> None:
        self._dispatcher = dispatcher
        self._telemetry = telemetry_store
        self.sample_rate = max(0.0, min(1.0, float(sample_rate)))
        self.shadow_provider = shadow_provider
        self.shadow_model = shadow_model
        self.drift_threshold = drift_threshold
        self._rng = rng or random.Random()
        self._on_result = on_result
        self._tasks: set[asyncio.Task[Any]] = set()
        self._recent_results: list[ShadowEvalResult] = []
        self._max_history = 100
        self.total_evaluated = 0
        self.regression_count = 0

    def set_telemetry_store(self, store: Any) -> None:
        self._telemetry = store

    def should_sample(self, force: bool = False) -> bool:
        if force:
            return True
        if self.sample_rate <= 0.0:
            return False
        if self.sample_rate >= 1.0:
            return True
        return self._rng.random() < self.sample_rate

    def schedule(
        self,
        request_id: str,
        request_payload: dict[str, Any],
        primary_text: str,
        primary_model: str,
        primary_latency_ms: float,
        force: bool = False,
    ) -> asyncio.Task[ShadowEvalResult] | None:
        """Fire-and-forget shadow evaluation task with zero user-latency impact."""
        if not self.should_sample(force=force):
            return None

        # Clone payload without mutating caller state; always run shadow non-streaming
        cloned = dict(request_payload)
        cloned["stream"] = False

        task = asyncio.create_task(
            self._run_eval(
                request_id=request_id,
                cloned_payload=cloned,
                primary_text=primary_text,
                primary_model=primary_model,
                primary_latency_ms=primary_latency_ms,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _run_eval(
        self,
        request_id: str,
        cloned_payload: dict[str, Any],
        primary_text: str,
        primary_model: str,
        primary_latency_ms: float,
    ) -> ShadowEvalResult:
        rf = cloned_payload.get("response_format")
        require_json = isinstance(rf, dict) and str(rf.get("type", "")).lower() in {
            "json_object",
            "json_schema",
        }
        try:
            t_shadow = time.perf_counter()
            res = await self._dispatcher.chat_completion(
                request_payload=cloned_payload,
                provider=self.shadow_provider,
                model=self.shadow_model,
            )
            shadow_elapsed_ms = (time.perf_counter() - t_shadow) * 1000.0
            shadow_text = _extract_assistant_text(res.payload)
            metrics = compute_semantic_drift(
                primary_text=primary_text,
                shadow_text=shadow_text,
                require_json=require_json,
                drift_threshold=self.drift_threshold,
            )
            result = ShadowEvalResult(
                request_id=request_id,
                primary_model=primary_model,
                shadow_model=res.model,
                shadow_provider=res.provider,
                token_jaccard=metrics["token_jaccard"],
                length_ratio=metrics["length_ratio"],
                drift_score=metrics["drift_score"],
                latency_delta_ms=round(res.latency_ms - primary_latency_ms, 2),
                primary_json_valid=metrics["primary_json_valid"],
                shadow_json_valid=metrics["shadow_json_valid"],
                silent_regression=metrics["silent_regression"],
                timestamp=time.time(),
            )
            self._last_shadow_latency_ms = round(shadow_elapsed_ms, 3)
        except Exception as exc:
            self._last_shadow_latency_ms = 0.0
            result = ShadowEvalResult(
                request_id=request_id,
                primary_model=primary_model,
                shadow_model=self.shadow_model,
                shadow_provider=self.shadow_provider,
                token_jaccard=0.0,
                length_ratio=0.0,
                drift_score=1.0,
                latency_delta_ms=0.0,
                primary_json_valid=None,
                shadow_json_valid=False if require_json else None,
                silent_regression=True,
                timestamp=time.time(),
                error=str(exc),
            )

        self.total_evaluated += 1
        if result.silent_regression:
            self.regression_count += 1
        self._recent_results.append(result)
        if len(self._recent_results) > self._max_history:
            self._recent_results.pop(0)

        self._record_to_telemetry(result)
        if self._on_result is not None:
            self._on_result(result)
        return result

    def _record_to_telemetry(self, result: ShadowEvalResult) -> None:
        store = self._telemetry
        if store is None:
            return
        # Gracefully support whichever recording hook TelemetryStore exposes
        if hasattr(store, "record_shadow_result") and callable(store.record_shadow_result):
            store.record_shadow_result(
                request_id=result.request_id,
                drift_score=result.drift_score,
                silent_regression=result.silent_regression,
                details=result.to_dict(),
            )
        elif hasattr(store, "update_shadow_drift") and callable(store.update_shadow_drift):
            store.update_shadow_drift(result.request_id, result.drift_score)
        elif hasattr(store, "record_shadow_drift") and callable(store.record_shadow_drift):
            try:
                store.record_shadow_drift(
                    result.request_id,
                    result.drift_score,
                    regression_detected=result.silent_regression,
                    latency_ms=getattr(self, "_last_shadow_latency_ms", None),
                )
            except TypeError:
                store.record_shadow_drift(result.request_id, result.drift_score)

    async def drain(self, timeout: float = 5.0) -> None:
        """Await all currently scheduled shadow tasks (useful for shutdown & tests)."""
        if not self._tasks:
            return
        pending = list(self._tasks)
        await asyncio.wait(pending, timeout=timeout)

    def get_summary(self) -> dict[str, Any]:
        avg_drift = (
            round(
                sum(r.drift_score for r in self._recent_results) / len(self._recent_results),
                4,
            )
            if self._recent_results
            else 0.0
        )
        return {
            "sample_rate": self.sample_rate,
            "shadow_model": self.shadow_model,
            "total_evaluated": self.total_evaluated,
            "regression_count": self.regression_count,
            "avg_drift_score": avg_drift,
            "in_flight_tasks": len(self._tasks),
        }
