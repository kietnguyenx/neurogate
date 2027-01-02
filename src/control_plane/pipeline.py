"""Unified Control Plane Middleware Pipeline (Stations 1-4) & Live TelemetryStore.

Orchestrates every incoming LLM request through the CPU Control Plane (<30 ms p95):
  - Station 1: Dual-Surface Guardrail (Direct + Indirect) + OOD + PII Vault
  - Station 2: CacheAligner (KV Prefix Alignment) + SemanticCache + TokenWasteAuditor
  - Station 3: Context & Output Optimizer (SmartCrusher + BM25 Tool Pruner + Ponytail + ML Compressor)
  - Station 4: Cost-Aware ML Router + Split-Conformal 3-Way Triage + Thompson Sampling Bandit

Also provides ``TelemetryStore`` — a thread-safe 500-entry ring buffer of ``AuditRecord``
objects, aggregated KPI & budget counters, per-station average latency trackers, and
non-blocking live WebSocket fan-out queues for ``WS /ws/telemetry``.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

import numpy as np

from src.config import Settings, get_settings
from src.control_plane.bandit import ThompsonSamplingBandit
from src.control_plane.cache_aligner import CacheAligner
from src.control_plane.context_optimizer import ContextOptimizer
from src.control_plane.guardrail import DualSurfaceGuardrail
from src.control_plane.router import CostAwareRouter
from src.control_plane.schemas import (
    AuditRecord,
    ChatCompletionRequest,
    OptimizationResult,
    PipelineResult,
    RouteDecision,
    RuntimeConfigUpdate,
    StationTrace,
)
from src.control_plane.semantic_cache import SemanticCache
from src.control_plane.storage import StateStore
from src.control_plane.token_auditor import TokenWasteAuditor

PreHook = Callable[[dict[str, Any]], dict[str, Any] | None]
PostHook = Callable[[PipelineResult], PipelineResult | None]


class TelemetryStore:
    """Thread-safe ring buffer of AuditRecords + live KPI aggregation + optional StateStore + WS broadcast."""

    def __init__(self, max_records: int = 500, store: StateStore | None = None) -> None:
        self.max_records = max(10, int(max_records))
        self._store = store
        self._lock = threading.RLock()
        self._records: deque[AuditRecord] = deque(maxlen=self.max_records)
        self._control_latencies: deque[float] = deque(maxlen=self.max_records)
        self._ttft_latencies: deque[float] = deque(maxlen=self.max_records)
        self._station_latencies: dict[str, deque[float]] = {
            "guardrail": deque(maxlen=200),
            "cache_aligner": deque(maxlen=200),
            "context_optimizer": deque(maxlen=200),
            "ml_router_conformal": deque(maxlen=200),
            "specserve_local": deque(maxlen=200),
            "shadow_eval": deque(maxlen=200),
        }

        # Cumulative counters (hydrated from persistent daily rollup when StateStore is attached)
        self._total_requests: int = 0
        self._non_blocked_requests: int = 0
        self._blocked_count: int = 0
        self._cache_hits: int = 0
        self._prefix_aligned_count: int = 0
        self._local_or_fast_routes: int = 0
        self._shadow_drift_events: int = 0

        self._total_tokens_raw: int = 0
        self._total_tokens_opt: int = 0
        self._total_tokens_saved: int = 0
        self._total_tokens_out: int = 0
        self._total_cost_usd: float = 0.0
        self._total_baseline_cost_usd: float = 0.0
        self._total_cost_saved_usd: float = 0.0

        # Active WebSocket subscriber queues: (queue, event_loop)
        self._subscribers: list[tuple[asyncio.Queue[dict[str, Any]], asyncio.AbstractEventLoop | None]] = []

        if self._store is not None:
            self._hydrate_from_store()

    def _hydrate_from_store(self) -> None:
        if self._store is None:
            return
        with self._lock:
            totals = self._store.load_cumulative_totals()
            self._total_requests = int(totals.get("total_requests", 0) or 0)
            self._non_blocked_requests = int(totals.get("non_blocked_requests", 0) or 0)
            self._blocked_count = int(totals.get("blocked_count", 0) or 0)
            self._cache_hits = int(totals.get("cache_hits", 0) or 0)
            self._prefix_aligned_count = int(totals.get("prefix_aligned_count", 0) or 0)
            self._local_or_fast_routes = int(totals.get("local_or_fast_routes", 0) or 0)
            self._shadow_drift_events = int(totals.get("shadow_drift_events", 0) or 0)
            self._total_tokens_raw = int(totals.get("total_tokens_raw", 0) or 0)
            self._total_tokens_opt = int(totals.get("total_tokens_opt", 0) or 0)
            self._total_tokens_saved = int(totals.get("total_tokens_saved", 0) or 0)
            self._total_tokens_out = int(totals.get("total_tokens_out", 0) or 0)
            self._total_cost_usd = float(totals.get("total_cost_usd", 0.0) or 0.0)
            self._total_baseline_cost_usd = float(totals.get("total_baseline_cost_usd", 0.0) or 0.0)
            self._total_cost_saved_usd = float(totals.get("total_cost_saved_usd", 0.0) or 0.0)

            for rec in self._store.load_recent_audits(limit=self.max_records):
                self._records.append(rec)
                self._control_latencies.append(max(0.0, float(rec.control_ms)))
                if float(rec.ttft_ms) > 0.0:
                    self._ttft_latencies.append(float(rec.ttft_ms))

    def subscribe(self, maxsize: int = 128) -> asyncio.Queue[dict[str, Any]]:
        """Register an async subscriber queue for live telemetry events."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._subscribers.append((q, loop))
        return q

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a WebSocket subscriber queue."""
        with self._lock:
            self._subscribers = [(q, lp) for (q, lp) in self._subscribers if q is not queue]

    @staticmethod
    def _enqueue_nowait(q: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]) -> None:
        try:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(payload)
        except Exception:
            pass

    def _broadcast(self, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q, loop in subs:
            if loop is not None and loop.is_running():
                try:
                    loop.call_soon_threadsafe(self._enqueue_nowait, q, payload)
                    continue
                except RuntimeError:
                    pass
            self._enqueue_nowait(q, payload)

    def record_station_latency(self, station: str, latency_ms: float) -> None:
        with self._lock:
            bucket = self._station_latencies.setdefault(station, deque(maxlen=200))
            bucket.append(max(0.0, float(latency_ms)))

    def get_station_avg_latencies(self) -> dict[str, float]:
        with self._lock:
            return {
                name: (round(float(np.mean(vals)), 3) if vals else 0.0)
                for name, vals in self._station_latencies.items()
            }

    def record(
        self,
        audit: AuditRecord,
        *,
        bandit_providers: list[dict[str, Any]] | None = None,
    ) -> None:
        """Persist an ``AuditRecord``, update KPIs, and broadcast to WebSocket clients."""
        with self._lock:
            self._records.append(audit)
            self._control_latencies.append(max(0.0, float(audit.control_ms)))
            if float(audit.ttft_ms) > 0.0:
                self._ttft_latencies.append(float(audit.ttft_ms))

            self._total_requests += 1
            if audit.guardrail_action == "BLOCK":
                self._blocked_count += 1
            else:
                self._non_blocked_requests += 1
                if audit.cache_hit:
                    self._cache_hits += 1
                if audit.prefix_aligned:
                    self._prefix_aligned_count += 1
                if audit.tier in {"local", "cheap_cloud", "cache"}:
                    self._local_or_fast_routes += 1

            self._total_tokens_raw += max(0, int(audit.tokens_in_raw))
            self._total_tokens_opt += max(0, int(audit.tokens_in_opt))
            self._total_tokens_saved += max(0, int(audit.tokens_saved))
            self._total_tokens_out += max(0, int(audit.tokens_out))

            self._total_cost_usd += max(0.0, float(audit.cost_usd))
            self._total_baseline_cost_usd += max(0.0, float(audit.baseline_cost_usd))
            self._total_cost_saved_usd += max(0.0, float(audit.cost_saved_usd))

            if audit.shadow_drift is not None and audit.shadow_drift > 0.35:
                self._shadow_drift_events += 1

            if self._store is not None:
                self._store.append_audit(audit)

            kpis = self.get_kpis()

        self._broadcast(
            {
                "type": "audit_event",
                "record": audit.model_dump(),
                "kpis": kpis,
                "bandit_providers": bandit_providers or [],
            }
        )

    def record_shadow_drift(
        self,
        request_id: str,
        drift_score: float,
        *,
        regression_detected: bool = False,
        latency_ms: float | None = None,
    ) -> None:
        """Annotate an existing audit record with async shadow evaluation drift."""
        with self._lock:
            if latency_ms is not None:
                self._station_latencies["shadow_eval"].append(max(0.0, float(latency_ms)))
            if regression_detected or drift_score > 0.35:
                self._shadow_drift_events += 1
            for rec in reversed(self._records):
                if rec.request_id == request_id:
                    rec.shadow_drift = round(float(drift_score), 4)
                    break
            if self._store is not None:
                self._store.update_shadow_drift(
                    request_id,
                    float(drift_score),
                    regression_detected=regression_detected,
                )

    def get_kpis(self) -> dict[str, Any]:
        """Return aggregated KPI dictionary aligned with Dashboard `/api/metrics`."""
        with self._lock:
            non_blocked = max(self._non_blocked_requests, 1)
            lats = list(self._control_latencies)
            p50 = round(float(np.percentile(lats, 50)), 3) if lats else 0.0
            p95 = round(float(np.percentile(lats, 95)), 3) if lats else 0.0
            ttfts = list(self._ttft_latencies)
            avg_ttft = round(float(np.mean(ttfts)), 3) if ttfts else 0.0
            p95_ttft = round(float(np.percentile(ttfts, 95)), 3) if ttfts else 0.0

            avg_comp_pct = (
                round((self._total_tokens_saved / self._total_tokens_raw) * 100.0, 2)
                if self._total_tokens_raw > 0
                else 0.0
            )
            cost_saved_pct = (
                round((self._total_cost_saved_usd / self._total_baseline_cost_usd) * 100.0, 2)
                if self._total_baseline_cost_usd > 0
                else 0.0
            )
            prefix_hit_rate = (
                round(self._prefix_aligned_count / non_blocked, 4)
                if self._non_blocked_requests > 0
                else 0.0
            )
            cache_hit_rate = (
                round(self._cache_hits / non_blocked, 4)
                if self._non_blocked_requests > 0
                else 0.0
            )
            local_route_pct = (
                round((self._local_or_fast_routes / non_blocked) * 100.0, 2)
                if self._non_blocked_requests > 0
                else 0.0
            )

            return {
                "total_requests": self._total_requests,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "total_baseline_cost_usd": round(self._total_baseline_cost_usd, 6),
                "total_cost_saved_usd": round(self._total_cost_saved_usd, 6),
                "cost_saved_pct": cost_saved_pct,
                "total_tokens_raw": self._total_tokens_raw,
                "total_tokens_opt": self._total_tokens_opt,
                "total_tokens_saved": self._total_tokens_saved,
                "total_tokens_out": self._total_tokens_out,
                "avg_compression_pct": avg_comp_pct,
                "prefix_hit_rate": prefix_hit_rate,
                "control_p50_ms": p50,
                "control_p95_ms": p95,
                "avg_ttft_ms": avg_ttft,
                "p95_ttft_ms": p95_ttft,
                "local_route_pct": local_route_pct,
                "blocked_count": self._blocked_count,
                "cache_hit_rate": cache_hit_rate,
                "shadow_drift_events": self._shadow_drift_events,
            }

    def get_budget_status(self, daily_budget_usd: float) -> dict[str, Any]:
        with self._lock:
            spent = (
                self._store.get_today_spend_usd()
                if self._store is not None
                else round(self._total_cost_usd, 6)
            )
        budget = max(0.0, float(daily_budget_usd))
        remaining = round(max(0.0, budget - spent), 6)
        util_pct = round((spent / budget) * 100.0, 2) if budget > 0 else 0.0
        return {
            "daily_budget_usd": round(budget, 4),
            "spent_today_usd": spent,
            "remaining_usd": remaining,
            "utilization_pct": min(100.0, util_pct),
        }

    def get_recent_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent audit records (newest first)."""
        n = max(1, min(int(limit), self.max_records))
        with self._lock:
            items = list(reversed(self._records))[:n]
        return [rec.model_dump() for rec in items]


class ControlPlanePipeline:
    """Unified 4-Station CPU Control Plane Middleware Pipeline."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        guardrail: DualSurfaceGuardrail | None = None,
        cache_aligner: CacheAligner | None = None,
        semantic_cache: SemanticCache | None = None,
        auditor: TokenWasteAuditor | None = None,
        optimizer: ContextOptimizer | None = None,
        bandit: ThompsonSamplingBandit | None = None,
        router: CostAwareRouter | None = None,
        telemetry: TelemetryStore | None = None,
        state_store: StateStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.state_store = state_store
        self.guardrail = guardrail or DualSurfaceGuardrail(settings=self.settings)
        self.cache_aligner = cache_aligner or CacheAligner()
        self.semantic_cache = semantic_cache or SemanticCache(
            threshold=self.settings.semantic_cache_threshold,
            max_entries=self.settings.semantic_cache_max_entries,
            ttl_sec=self.settings.semantic_cache_ttl_sec,
        )
        self.auditor = auditor or TokenWasteAuditor(settings=self.settings)
        self.optimizer = optimizer or ContextOptimizer(
            settings=self.settings,
            cache_aligner=self.cache_aligner,
            auditor=self.auditor,
        )
        self.bandit = bandit or ThompsonSamplingBandit()
        self.router = router or CostAwareRouter(settings=self.settings, bandit=self.bandit)
        self.telemetry = telemetry or TelemetryStore(max_records=500, store=self.state_store)

        self._pre_hooks: list[PreHook] = []
        self._post_hooks: list[PostHook] = []

    def register_pre_hook(self, hook: PreHook) -> None:
        """Register middleware hook invoked on canonical request dict before Station 1."""
        self._pre_hooks.append(hook)

    def register_post_hook(self, hook: PostHook) -> None:
        """Register middleware hook invoked on ``PipelineResult`` after Station 4."""
        self._post_hooks.append(hook)

    @staticmethod
    def _normalize_request(request: ChatCompletionRequest | dict[str, Any]) -> dict[str, Any]:
        if isinstance(request, ChatCompletionRequest):
            payload = request.model_dump(exclude_none=True)
        else:
            payload = copy.deepcopy(dict(request))
        raw_msgs = payload.get("messages") or []
        norm_msgs: list[dict[str, Any]] = []
        for m in raw_msgs:
            norm_msgs.append(m.model_dump(exclude_none=True) if hasattr(m, "model_dump") else dict(m))
        payload["messages"] = norm_msgs
        payload.setdefault("model", "neurogate-auto")
        return payload

    def process(
        self,
        request: ChatCompletionRequest | dict[str, Any],
        *,
        endpoint: str = "/v1/chat/completions",
        dry_run: bool = False,
        extra_context: str = "",
        bypass_cache: bool = False,
        headers: dict[str, str] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """Run Stations 1-4 on an incoming request and return a full ``PipelineResult``."""
        t_total = time.perf_counter()
        request_id = f"ng-{uuid4().hex[:12]}"
        req_dict = self._normalize_request(request)
        ov = overrides or {}

        for hook in self._pre_hooks:
            updated = hook(req_dict)
            if isinstance(updated, dict):
                req_dict = updated

        messages: list[dict[str, Any]] = req_dict.get("messages", [])
        tools: list[dict[str, Any]] | None = req_dict.get("tools")
        requested_model: str = str(req_dict.get("model", "neurogate-auto"))
        response_format: dict[str, Any] | None = req_dict.get("response_format")
        temperature: float | None = req_dict.get("temperature")

        pii_enabled = bool(ov.get("pii_redaction_enabled", self.settings.pii_redaction_enabled))
        output_policy = ov.get("output_policy", self.settings.output_policy)
        cost_quality_bias = float(ov.get("cost_quality_bias", self.settings.cost_quality_bias))

        traces: list[StationTrace] = []

        # ------------------------------------------------------------------
        # Station 1: Dual-Surface Guardrail (Direct + Indirect) + OOD + PII
        # ------------------------------------------------------------------
        guardrail_res, redacted_messages = self.guardrail.scan(
            messages,
            external_context=extra_context,
            redact_pii=pii_enabled,
        )
        traces.append(
            StationTrace(
                station="guardrail",
                latency_ms=guardrail_res.latency_ms,
                status=guardrail_res.action.lower(),
                details={
                    "risk_score": guardrail_res.risk_score,
                    "direct_score": guardrail_res.direct_score,
                    "indirect_score": guardrail_res.indirect_score,
                    "ood_score": guardrail_res.ood_score,
                    "flags": guardrail_res.flags,
                    "pii_count": len(guardrail_res.pii_map),
                    "backend": self.guardrail.backend_name,
                },
            )
        )
        if not dry_run:
            self.telemetry.record_station_latency("guardrail", guardrail_res.latency_ms)

        if guardrail_res.action == "BLOCK":
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            flag_str = ", ".join(guardrail_res.flags) if guardrail_res.flags else "high_threat_score"
            result = PipelineResult(
                blocked=True,
                block_reason=(
                    f"Blocked by NeuroGate Dual-Surface Guardrail "
                    f"(risk={guardrail_res.risk_score:.3f}, flags=[{flag_str}])"
                ),
                cache_hit=False,
                cached_response=None,
                guardrail=guardrail_res,
                optimization=None,
                route=None,
                modified_request=req_dict,
                traces=traces,
                total_control_ms=total_ms,
                request_id=request_id,
            )
            return self._apply_post_hooks(result)

        # Count raw tokens once for accurate auditing & baseline cost
        raw_tokens = self.auditor.count_messages_tokens(redacted_messages, tools=tools)

        # ------------------------------------------------------------------
        # Station 2: CacheAligner (KV Prefix) + SemanticCache + Waste Audit
        # ------------------------------------------------------------------
        t_s2 = time.perf_counter()
        align_res = self.cache_aligner.align(
            redacted_messages,
            tools=tools,
            record_hit=not dry_run,
        )
        aligned_messages = align_res.messages

        cache_lookup = None
        if not dry_run:
            cache_lookup = self.semantic_cache.get(
                aligned_messages,
                model=requested_model,
                tools=tools,
                response_format=response_format,
                pii_map=guardrail_res.pii_map,
                bypass=bypass_cache,
                headers=headers,
                temperature=temperature,
            )
        s2_ms = round((time.perf_counter() - t_s2) * 1000.0, 3)
        traces.append(
            StationTrace(
                station="cache_aligner",
                latency_ms=s2_ms,
                status="cache_hit" if (cache_lookup and cache_lookup.hit) else "aligned",
                details={
                    "prefix_hash": align_res.prefix_hash[:16],
                    "prefix_aligned": align_res.prefix_aligned,
                    "prefix_cache_hit": align_res.prefix_cache_hit,
                    "relocated_count": align_res.relocated_count,
                    "static_prefix_ratio": align_res.static_prefix_ratio,
                    "semantic_cache_hit": bool(cache_lookup and cache_lookup.hit),
                    "semantic_cache_level": cache_lookup.level if cache_lookup else "skipped_dry_run",
                    "semantic_similarity": cache_lookup.similarity if cache_lookup else 0.0,
                },
            )
        )
        if not dry_run:
            self.telemetry.record_station_latency("cache_aligner", s2_ms)

        if cache_lookup is not None and cache_lookup.hit and cache_lookup.response is not None:
            baseline_cost = self.settings.estimate_cost_usd(
                input_tokens=raw_tokens,
                output_tokens=256,
                model_or_tier=self.settings.baseline_model,
            )
            cache_route = RouteDecision(
                tier="cache",
                action="LOCAL_ALLOW",
                difficulty_score=0.0,
                selected_provider="semantic_cache",
                selected_model=f"semantic-cache-{cache_lookup.level}",
                estimated_cost_usd=0.0,
                baseline_cost_usd=baseline_cost,
                latency_ms=cache_lookup.latency_ms,
                reason=f"Semantic cache {cache_lookup.level} hit (sim={cache_lookup.similarity:.3f}, $0)",
            )
            cache_opt = OptimizationResult(
                messages=aligned_messages,
                tools=tools,
                original_tokens=raw_tokens,
                optimized_tokens=0,
                tokens_saved=raw_tokens,
                compression_ratio=1.0,
                prefix_hash=align_res.prefix_hash,
                prefix_aligned=align_res.prefix_aligned,
                protected_preserved=True,
                output_policy=str(output_policy),
                latency_ms=s2_ms,
                details={"cache_hit": True, "cache_level": cache_lookup.level},
            )
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            result = PipelineResult(
                blocked=False,
                block_reason=None,
                cache_hit=True,
                cached_response=cache_lookup.response,
                guardrail=guardrail_res,
                optimization=cache_opt,
                route=cache_route,
                modified_request={**req_dict, "messages": aligned_messages},
                traces=traces,
                total_control_ms=total_ms,
                request_id=request_id,
            )
            return self._apply_post_hooks(result)

        # ------------------------------------------------------------------
        # Station 3: Context & Output Optimizer (SmartCrusher + Tools + Policy)
        # ------------------------------------------------------------------
        opt_res = self.optimizer.optimize(
            aligned_messages,
            tools=tools,
            output_policy=output_policy,  # type: ignore[arg-type]
            enable_cache_alignment=False,  # Already aligned in Station 2!
            enable_smart_crusher=True,
            enable_tool_pruning=True,
            enable_ml_compression=True,
        )
        # Reconcile raw baseline tokens & propagate Station 2 alignment metadata
        effective_orig = max(raw_tokens, opt_res.original_tokens)
        effective_saved = max(0, effective_orig - opt_res.optimized_tokens)
        opt_res.original_tokens = effective_orig
        opt_res.tokens_saved = effective_saved
        opt_res.compression_ratio = round(effective_saved / max(effective_orig, 1), 4)
        opt_res.prefix_hash = align_res.prefix_hash
        opt_res.prefix_aligned = align_res.prefix_aligned
        opt_res.details["prefix_cache_hit"] = align_res.prefix_cache_hit
        opt_res.details["cache_alignment"] = {
            "prefix_cache_hit": align_res.prefix_cache_hit,
            "relocated_count": align_res.relocated_count,
            "static_prefix_ratio": align_res.static_prefix_ratio,
            "estimated_kv_discount_pct": align_res.estimated_kv_discount_pct,
        }

        traces.append(
            StationTrace(
                station="context_optimizer",
                latency_ms=opt_res.latency_ms,
                status="optimized" if opt_res.tokens_saved > 0 else "passthrough",
                details={
                    "original_tokens": opt_res.original_tokens,
                    "optimized_tokens": opt_res.optimized_tokens,
                    "tokens_saved": opt_res.tokens_saved,
                    "compression_pct": round(opt_res.compression_ratio * 100.0, 2),
                    "protected_preserved": opt_res.protected_preserved,
                    "output_policy": opt_res.output_policy,
                    "ponytail_coding_ladder": bool(opt_res.details.get("ponytail_coding_ladder")),
                    "cli_log_crushed": bool((opt_res.details.get("cli_log_crusher") or {}).get("activated")),
                    "cli_lines_collapsed": int((opt_res.details.get("cli_log_crusher") or {}).get("lines_collapsed", 0)),
                    "tools_kept": len(opt_res.tools) if opt_res.tools is not None else 0,
                },
            )
        )
        if not dry_run:
            self.telemetry.record_station_latency("context_optimizer", opt_res.latency_ms)

        # ------------------------------------------------------------------
        # Station 4: Cost-Aware ML Router + Conformal 3-Way + Bandit
        # ------------------------------------------------------------------
        cached_prefix_ratio = align_res.static_prefix_ratio if align_res.prefix_aligned else 0.0
        route_res = self.router.route(
            messages=opt_res.messages,
            tools=opt_res.tools,
            raw_tokens=opt_res.original_tokens,
            opt_tokens=opt_res.optimized_tokens,
            response_format=response_format,
            requested_model=requested_model,
            cost_quality_bias=cost_quality_bias,
            cached_prefix_ratio=cached_prefix_ratio,
            estimated_output_tokens=int(req_dict.get("max_tokens") or 256),
        )
        traces.append(
            StationTrace(
                station="ml_router_conformal",
                latency_ms=route_res.latency_ms,
                status=route_res.action.lower(),
                details={
                    "tier": route_res.tier,
                    "action": route_res.action,
                    "difficulty_score": route_res.difficulty_score,
                    "selected_provider": route_res.selected_provider,
                    "selected_model": route_res.selected_model,
                    "backend": self.router.backend_name,
                    "estimated_cost_usd": route_res.estimated_cost_usd,
                    "baseline_cost_usd": route_res.baseline_cost_usd,
                },
            )
        )
        if not dry_run:
            self.telemetry.record_station_latency("ml_router_conformal", route_res.latency_ms)

        modified_request = dict(req_dict)
        modified_request["messages"] = opt_res.messages
        if opt_res.tools is not None:
            modified_request["tools"] = opt_res.tools
        modified_request["model"] = route_res.selected_model

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
        result = PipelineResult(
            blocked=False,
            block_reason=None,
            cache_hit=False,
            cached_response=None,
            guardrail=guardrail_res,
            optimization=opt_res,
            route=route_res,
            modified_request=modified_request,
            traces=traces,
            total_control_ms=total_ms,
            request_id=request_id,
        )
        return self._apply_post_hooks(result)

    def _apply_post_hooks(self, result: PipelineResult) -> PipelineResult:
        out = result
        for hook in self._post_hooks:
            maybe = hook(out)
            if isinstance(maybe, PipelineResult):
                out = maybe
        return out

    # ------------------------------------------------------------------
    # Helpers for Gateway Serving, Caching, PII Rehydration & Telemetry
    # ------------------------------------------------------------------

    def cache_response(
        self,
        messages: list[dict[str, Any]],
        response: dict[str, Any],
        *,
        model: str = "neurogate-auto",
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        pii_map: dict[str, str] | None = None,
        temperature: float | None = None,
        headers: dict[str, str] | None = None,
    ) -> bool:
        """Persist a completed upstream response into SemanticCache."""
        align_res = self.cache_aligner.align(messages, tools=tools, record_hit=False)
        return self.semantic_cache.set(
            align_res.messages,
            response,
            model=model,
            tools=tools,
            response_format=response_format,
            pii_map=pii_map,
            headers=headers,
            temperature=temperature,
        )

    def rehydrate_text(self, text: str, pii_map: dict[str, str]) -> str:
        """Restore redacted PII placeholders in upstream LLM output."""
        return self.guardrail.rehydrate(text, pii_map)

    def record_upstream_outcome(
        self,
        provider: str,
        success: bool,
        latency_ms: float,
        status_code: int = 200,
        *,
        error: str | None = None,
    ) -> None:
        """Update Station 4b Thompson Sampling Bandit & Circuit Breaker."""
        self.bandit.record_outcome(
            provider=provider,
            success=success,
            latency_ms=latency_ms,
            status_code=status_code,
            error=error,
        )
        if provider == "local_specserve" and success:
            self.telemetry.record_station_latency("specserve_local", latency_ms)

    def record_audit(
        self,
        result: PipelineResult,
        *,
        endpoint: str = "/v1/chat/completions",
        client_name: str = "",
        model_requested: str = "neurogate-auto",
        provider_override: str | None = None,
        model_override: str | None = None,
        upstream_ms: float = 0.0,
        ttft_ms: float = 0.0,
        tokens_out: int = 0,
        tokens_in_actual: int | None = None,
        actual_cost_usd: float | None = None,
        shadow_drift: float | None = None,
    ) -> AuditRecord:
        """Build an ``AuditRecord`` from ``PipelineResult`` and push to ``TelemetryStore``."""
        opt = result.optimization
        route = result.route

        effective_provider = provider_override or (route.selected_provider if route else "guardrail")
        effective_model = model_override or (route.selected_model if route else "blocked")

        tokens_raw = opt.original_tokens if opt else 0
        tokens_opt = opt.optimized_tokens if opt else 0
        if tokens_in_actual is not None and tokens_in_actual > 0:
            tokens_opt = int(tokens_in_actual)
            if tokens_raw < tokens_opt:
                tokens_raw = tokens_opt
        tokens_saved = max(0, tokens_raw - tokens_opt) if opt else 0
        out_tok = max(0, int(tokens_out))
        prefix_aligned = bool(opt.prefix_aligned) if opt else False

        baseline_usd = route.baseline_cost_usd if route else 0.0
        if actual_cost_usd is not None:
            cost_usd = float(actual_cost_usd)
        elif route is not None and out_tok > 0 and not result.cache_hit:
            pricing_key = effective_model
            if pricing_key.startswith("mock/"):
                pricing_key = "local_specserve" if route.tier == "local" else route.tier
            cached_ratio = 0.45 if prefix_aligned else 0.0
            cost_usd = self.settings.estimate_cost_usd(
                input_tokens=max(tokens_opt, 1),
                output_tokens=out_tok,
                model_or_tier=pricing_key,
                cached_prefix_ratio=cached_ratio,
            )
            baseline_usd = self.settings.estimate_cost_usd(
                input_tokens=max(tokens_raw, tokens_opt, 1),
                output_tokens=out_tok,
                model_or_tier=self.settings.baseline_model,
                cached_prefix_ratio=0.0,
            )
        else:
            cost_usd = route.estimated_cost_usd if route else 0.0

        cost_saved = max(0.0, baseline_usd - cost_usd)

        record = AuditRecord(
            request_id=result.request_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            endpoint=endpoint,
            client_name=client_name,
            model_requested=model_requested,
            model_routed=effective_model,
            provider=effective_provider,
            tier=(route.tier if route else "blocked"),
            guardrail_action=result.guardrail.action,
            tokens_in_raw=tokens_raw,
            tokens_in_opt=tokens_opt,
            tokens_saved=tokens_saved,
            tokens_out=out_tok,
            cache_hit=result.cache_hit,
            prefix_aligned=prefix_aligned,
            control_ms=result.total_control_ms,
            upstream_ms=round(float(upstream_ms), 3),
            ttft_ms=round(max(0.0, float(ttft_ms)), 3),
            cost_usd=round(cost_usd, 8),
            baseline_cost_usd=round(baseline_usd, 8),
            cost_saved_usd=round(cost_saved, 8),
            shadow_drift=shadow_drift,
        )
        self.telemetry.record(record, bandit_providers=self.bandit.get_health_snapshot())
        return record

    def update_config(self, update: RuntimeConfigUpdate | dict[str, Any]) -> dict[str, Any]:
        """Apply live Control Plane knob updates from ``POST /api/config``."""
        data = update.model_dump(exclude_none=True) if isinstance(update, RuntimeConfigUpdate) else dict(update)
        if "cost_quality_bias" in data and data["cost_quality_bias"] is not None:
            self.settings.cost_quality_bias = float(np.clip(data["cost_quality_bias"], 0.0, 1.0))
        if "output_policy" in data and data["output_policy"] in {"off", "lite", "balanced", "strict"}:
            self.settings.output_policy = data["output_policy"]
        if "pii_redaction_enabled" in data and data["pii_redaction_enabled"] is not None:
            self.settings.pii_redaction_enabled = bool(data["pii_redaction_enabled"])
        if "shadow_sample_rate" in data and data["shadow_sample_rate"] is not None:
            self.settings.shadow_sample_rate = float(np.clip(data["shadow_sample_rate"], 0.0, 1.0))
        return self.get_config_state()

    def get_config_state(self) -> dict[str, Any]:
        """Return live configuration fields for `/api/metrics` and `/api/config`."""
        return {
            "cost_quality_bias": self.settings.cost_quality_bias,
            "output_policy": self.settings.output_policy,
            "pii_redaction_enabled": self.settings.pii_redaction_enabled,
            "shadow_sample_rate": self.settings.shadow_sample_rate,
            "deployment_profile": self.settings.deployment_profile,
            "specserve_enabled": self.settings.specserve_enabled,
            "has_live_cloud_keys": self.settings.has_live_cloud_keys(),
        }

    def get_conformal_bounds(self, cost_quality_bias: float | None = None) -> dict[str, float]:
        """Return active router conformal band ``{t_low, t_high}`` for Playground gauge."""
        bias = self.settings.cost_quality_bias if cost_quality_bias is None else float(cost_quality_bias)
        t_low, t_high = self.router.effective_thresholds(bias)
        return {"t_low": t_low, "t_high": t_high}

    def get_station_details(self, *, specserve_available: bool = False) -> list[dict[str, Any]]:
        """Return 6-station architecture status array for `/health` and `/api/metrics`."""
        avgs = self.telemetry.get_station_avg_latencies()
        spec_status = (
            "active"
            if (self.settings.specserve_enabled and specserve_available)
            else "fallback_cpu_only"
        )
        return [
            {
                "id": 1,
                "key": "guardrail",
                "name": "Dual-Surface Guardrail + PII",
                "status": "active",
                "avg_latency_ms": avgs.get("guardrail", 0.0),
            },
            {
                "id": 2,
                "key": "cache_aligner",
                "name": "CacheAligner + Semantic Cache",
                "status": "active",
                "avg_latency_ms": avgs.get("cache_aligner", 0.0),
            },
            {
                "id": 3,
                "key": "context_optimizer",
                "name": "SmartCrusher + Tool Pruner + Policy",
                "status": "active",
                "avg_latency_ms": avgs.get("context_optimizer", 0.0),
            },
            {
                "id": 4,
                "key": "ml_router_conformal",
                "name": "ML Router + Conformal + Bandit",
                "status": "active",
                "avg_latency_ms": avgs.get("ml_router_conformal", 0.0),
            },
            {
                "id": 5,
                "key": "specserve_local",
                "name": "Local SpecServe Engine",
                "status": spec_status,
                "avg_latency_ms": avgs.get("specserve_local", 0.0),
            },
            {
                "id": 6,
                "key": "shadow_eval",
                "name": "Async Shadow Evaluator",
                "status": "active" if self.settings.shadow_sample_rate > 0 else "standby",
                "avg_latency_ms": avgs.get("shadow_eval", 0.0),
            },
        ]
