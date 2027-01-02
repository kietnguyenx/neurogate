"""FastAPI Entrypoint for NeuroGate — ML-Routed, Token-Optimized & Speculative AI Gateway.

Universal Compatibility:
  - OpenAI API:     GET /v1/models, POST /v1/chat/completions (sync + SSE streaming + tools + JSON)
  - Anthropic API:  POST /v1/messages (sync + SSE streaming for drop-in Claude Code compatibility)
  - Control Plane:  GET /health, GET /api/metrics, GET /api/audit, GET /api/benchmarks,
                    POST /api/config, POST /api/playground/analyze, WS /ws/telemetry
"""

from __future__ import annotations

import asyncio
import copy
import hmac
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.config import Settings, get_settings
from src.control_plane.guardrail import OutputGuardrail
from src.control_plane.pipeline import ControlPlanePipeline
from src.control_plane.rate_limiter import ClientRateLimiter
from src.control_plane.schemas import (
    ChatCompletionRequest,
    CustomModelCreate,
    PipelineResult,
    PlaygroundAnalyzeRequest,
    RuntimeConfigUpdate,
)
from src.control_plane.storage import SQLiteStateStore, StateStore
from src.gateway.anthropic_adapter import (
    anthropic_to_openai_request,
    openai_sse_to_anthropic_sse,
    openai_to_anthropic_response,
)
from src.serving.providers import MockProvider, UpstreamDispatcher
from src.serving.shadow_eval import AsyncShadowEvaluator
from src.serving.specserve import SpecServeClient

STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Runtime Container & Lifecycle Management
# ---------------------------------------------------------------------------


@dataclass
class GatewayRuntime:
    settings: Settings
    state_store: StateStore
    pipeline: ControlPlanePipeline
    rate_limiter: ClientRateLimiter
    output_guardrail: OutputGuardrail
    specserve: SpecServeClient
    dispatcher: UpstreamDispatcher
    shadow_eval: AsyncShadowEvaluator


def _resolve_db_path(cfg: Settings) -> str:
    raw = str(cfg.db_path or "").strip()
    if not raw or raw == ":memory:":
        return ":memory:"
    p = Path(raw)
    if not p.is_absolute():
        p = cfg.project_root / p
    return str(p)


def _build_runtime(settings: Settings | None = None) -> GatewayRuntime:
    cfg = settings or get_settings()
    state_store = SQLiteStateStore(
        db_path=_resolve_db_path(cfg),
        retention_days=cfg.retention_days,
        max_audit_rows=cfg.max_audit_rows,
    )
    pipeline = ControlPlanePipeline(settings=cfg, state_store=state_store)

    # Restore persisted non-secret runtime knobs (routing bias, output policy, PII, shadow rate)
    saved_cfg = state_store.load_runtime_config()
    if saved_cfg:
        pipeline.update_config(saved_cfg)

    specserve = SpecServeClient(
        base_url=cfg.specserve_url,
        enabled=cfg.specserve_enabled,
    )
    dispatcher = UpstreamDispatcher(
        settings=cfg,
        specserve_client=specserve,
        hedge_timeout_sec=cfg.hedge_timeout_sec,
    )

    # Restore user-registered custom OpenAI-compatible models (metadata only; API keys stay in RAM/.env)
    for cm in state_store.list_custom_models():
        tier_val = cm["tier"] if cm["tier"] in {"local", "cheap_cloud", "frontier_cloud"} else "cheap_cloud"
        dispatcher.register_custom_provider(
            provider_id=cm["provider_id"],
            model_name=cm["model_name"],
            tier=tier_val,
            base_url=cm.get("base_url", ""),
            api_key="",
        )
        pipeline.router.register_custom_model(cm["provider_id"], cm["model_name"], tier_val)  # type: ignore[arg-type]
        pipeline.bandit.register_provider(cm["provider_id"], tier=tier_val)

    shadow_eval = AsyncShadowEvaluator(
        dispatcher=dispatcher,
        telemetry_store=pipeline.telemetry,
        sample_rate=cfg.shadow_sample_rate,
        shadow_provider="mock_frontier",
        shadow_model=cfg.shadow_candidate_model,
    )
    rate_limiter = ClientRateLimiter(
        rpm_limit=cfg.client_rpm_limit,
        tpm_limit=cfg.client_tpm_limit,
    )
    output_guardrail = OutputGuardrail()
    return GatewayRuntime(
        settings=cfg,
        state_store=state_store,
        pipeline=pipeline,
        rate_limiter=rate_limiter,
        output_guardrail=output_guardrail,
        specserve=specserve,
        dispatcher=dispatcher,
        shadow_eval=shadow_eval,
    )


def get_runtime(app_instance: FastAPI | None = None) -> GatewayRuntime:
    target = app_instance or app
    rt = getattr(target.state, "runtime", None)
    if rt is None:
        rt = _build_runtime()
        target.state.runtime = rt
    return rt


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    rt = get_runtime(app_instance)
    if rt.settings.specserve_enabled:
        await rt.specserve.is_available(force_refresh=True)
    try:
        yield
    finally:
        await rt.shadow_eval.drain(timeout=3.0)
        await rt.dispatcher.aclose()
        await rt.specserve.aclose()
        rt.state_store.close()


app = FastAPI(
    title="NeuroGate AI Gateway",
    description=(
        "Self-hosted OpenAI/Anthropic-compatible AI Gateway & MCP Context Optimizer combining "
        "ML cost routing, prompt/output token compression, dual-surface guardrails, "
        "split-conformal triage, and speculative local inference."
    ),
    version=__version__,
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Optional Production Access Control (Bearer / x-api-key + Demo Read-Only)
# ---------------------------------------------------------------------------


def _extract_request_key(headers: Any, query_params: Any = None) -> str:
    """Extract gateway API key from Authorization Bearer, x-api-key, or WS query param."""
    auth = (headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    xkey = (headers.get("x-api-key") or "").strip()
    if xkey:
        return xkey
    if query_params is not None:
        return (query_params.get("api_key") or "").strip()
    return ""


def _verify_gateway_key(expected: str, provided: str) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


@app.middleware("http")
async def gateway_security_middleware(request: Request, call_next: Any) -> Any:
    """Enforce optional Master Bearer Key and Public Demo Read-Only guard."""
    path = request.url.path
    if not (path.startswith("/v1/") or path.startswith("/api/") or path == "/metrics"):
        return await call_next(request)

    rt = get_runtime()
    expected_key = rt.settings.gateway_api_key
    if expected_key:
        provided = _extract_request_key(request.headers)
        if not _verify_gateway_key(expected_key, provided):
            if path.startswith("/v1/messages"):
                body: dict[str, Any] = {
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid or missing NeuroGate API key.",
                    },
                }
            else:
                body = {
                    "error": {
                        "message": "Invalid or missing NeuroGate API key. Supply Authorization: Bearer <NEUROGATE_API_KEY>.",
                        "type": "authentication_error",
                        "code": "invalid_api_key",
                    }
                }
            return JSONResponse(
                status_code=401,
                content=body,
                headers={"WWW-Authenticate": "Bearer"},
            )

    if rt.settings.demo_readonly:
        is_admin_mutation = (
            (request.method == "POST" and path in {"/api/config", "/api/models"})
            or (request.method == "DELETE" and path.startswith("/api/models/"))
        )
        if is_admin_mutation:
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "message": "Public demo is read-only: configuration and model mutations are disabled.",
                        "type": "demo_readonly",
                        "code": "readonly_demo",
                    }
                },
            )

    return await call_next(request)


# ---------------------------------------------------------------------------
# PII Rehydration & Telemetry Header Helpers
# ---------------------------------------------------------------------------


class _StreamPIIRehydrator:
    """Zero-overhead streaming post-processor handling split PII placeholders & split leaked secrets."""

    _SECRET_PREFIXES = ("sk-", "AIza", "AKIA", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "-----BEGIN")

    def __init__(
        self,
        pipeline: ControlPlanePipeline,
        pii_map: dict[str, str],
        output_guardrail: OutputGuardrail | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._pii_map = pii_map
        self._output_guardrail = output_guardrail
        self._allowed = list(pii_map.values()) if pii_map else None
        self._buf = ""

    def _holdback_index(self, text: str) -> int:
        # 1. Hold back trailing partial "[PII..." bracket if not yet closed
        last_open = text.rfind("[")
        if last_open != -1 and "]" not in text[last_open:]:
            tail = text[last_open:]
            if len(tail) <= 24 and ("[PII".startswith(tail) or tail.startswith("[PII")):
                return last_open

        # 2. Hold back trailing partial secret token until whitespace/delimiter arrives (max 96 chars)
        if self._output_guardrail is not None and text and not text[-1].isspace():
            if "-----BEGIN " in text and "-----END " not in text[text.rfind("-----BEGIN ") :]:
                begin_idx = text.rfind("-----BEGIN ")
                if len(text) - begin_idx <= 4096:
                    return begin_idx
            last_ws = max(text.rfind(" "), text.rfind("\n"), text.rfind("\t"), text.rfind('"'), text.rfind("'"))
            token_start = last_ws + 1
            tail_tok = text[token_start:]
            if 0 < len(tail_tok) <= 96:
                for pfx in self._SECRET_PREFIXES:
                    if tail_tok.startswith(pfx) or (len(tail_tok) < len(pfx) and pfx.startswith(tail_tok)):
                        return token_start
        return len(text)

    def _transform(self, text: str) -> str:
        if not text:
            return ""
        out = self._pipeline.rehydrate_text(text, self._pii_map) if self._pii_map else text
        if self._output_guardrail is not None:
            out, _ = self._output_guardrail.scan_and_sanitize(
                out, allowed_user_secrets=self._allowed
            )
        return out

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self._pii_map and self._output_guardrail is None:
            return chunk
        text = self._buf + chunk
        self._buf = ""
        cut = self._holdback_index(text)
        if cut < len(text):
            self._buf = text[cut:]
            text = text[:cut]
        return self._transform(text)

    def flush(self) -> str:
        if not self._buf:
            return ""
        rem = self._transform(self._buf)
        self._buf = ""
        return rem


def _rehydrate_completion_payload(
    payload: dict[str, Any],
    pipeline: ControlPlanePipeline,
    pii_map: dict[str, str],
) -> dict[str, Any]:
    if not pii_map:
        return payload
    out = copy.deepcopy(payload)
    for choice in out.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        if isinstance(msg.get("content"), str):
            msg["content"] = pipeline.rehydrate_text(msg["content"], pii_map)
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = pipeline.rehydrate_text(fn["arguments"], pii_map)
    return out


def _apply_pii_placeholders_for_cache(
    messages: list[dict[str, Any]],
    pii_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Mirror Station 1 placeholder substitution so cache keys match redacted lookup keys."""
    if not pii_map:
        return messages
    cloned = copy.deepcopy(messages)
    for msg in cloned:
        content = msg.get("content")
        if isinstance(content, str):
            for placeholder, original in pii_map.items():
                if original:
                    content = content.replace(original, placeholder)
            msg["content"] = content
    return cloned


def _extract_assistant_text(completion: dict[str, Any]) -> str:
    choices = completion.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if msg.get("tool_calls"):
        return json.dumps(msg["tool_calls"], ensure_ascii=False)
    return ""


def _detect_client_name(headers: dict[str, str], endpoint: str) -> str:
    """Auto-detect calling coding agent / SDK from HTTP headers and endpoint."""
    norm = {k.lower(): str(v).strip() for k, v in headers.items() if v}
    explicit = norm.get("x-neurogate-client") or norm.get("x-title") or ""
    if explicit:
        return explicit[:32]
    ua = norm.get("user-agent", "").lower()
    ref = norm.get("http-referer", "").lower()
    combined = f"{ua} {ref}"
    if "claude-code" in combined or "claude-cli" in combined or "anthropic" in combined:
        return "Claude Code"
    if "codex" in combined:
        return "Codex CLI"
    if "antigravity" in combined:
        return "Antigravity"
    if "cursor" in combined:
        return "Cursor"
    if "opencode" in combined:
        return "OpenCode"
    if "cline" in combined or "roo-code" in combined:
        return "Cline"
    if "aider" in combined:
        return "Aider"
    if "querylens" in combined:
        return "QueryLens"
    if "securedoc" in combined:
        return "SecureDoc-AI"
    if endpoint == "/v1/messages" or "anthropic-version" in norm:
        return "Claude Code"
    if "openai" in combined:
        return "OpenAI SDK"
    if "mozilla" in combined:
        return "Web UI"
    return "API Client"


def _extract_usage_tokens(
    payload: dict[str, Any] | None,
    pipeline: ControlPlanePipeline,
    fallback_text: str = "",
) -> tuple[int | None, int]:
    """Extract exact (prompt_tokens, completion_tokens) from provider usage or count via tiktoken."""
    in_tok: int | None = None
    out_tok = 0
    if isinstance(payload, dict):
        usage = payload.get("usage")
        if isinstance(usage, dict):
            raw_in = usage.get("prompt_tokens") or usage.get("input_tokens")
            raw_out = usage.get("completion_tokens") or usage.get("output_tokens")
            if isinstance(raw_in, (int, float)) and raw_in > 0:
                in_tok = int(raw_in)
            if isinstance(raw_out, (int, float)) and raw_out > 0:
                out_tok = int(raw_out)
    if out_tok <= 0:
        text = fallback_text or (_extract_assistant_text(payload) if isinstance(payload, dict) else "")
        if text:
            out_tok = pipeline.auditor.count_tokens(text)
    return in_tok, max(0, out_tok)


def _build_neurogate_headers(
    result: PipelineResult,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, str]:
    route = result.route
    opt = result.optimization
    return {
        "X-NeuroGate-Request-Id": result.request_id,
        "X-NeuroGate-Route": route.tier if route else "blocked",
        "X-NeuroGate-Provider": provider_override or (route.selected_provider if route else "guardrail"),
        "X-NeuroGate-Model": model_override or (route.selected_model if route else "blocked"),
        "X-NeuroGate-Tokens-Saved": str(opt.tokens_saved if opt else 0),
        "X-NeuroGate-Control-Ms": f"{result.total_control_ms:.3f}",
        "X-NeuroGate-Cache-Hit": "true" if result.cache_hit else "false",
        "X-NeuroGate-Prefix-Aligned": "true" if (opt and opt.prefix_aligned) else "false",
        "X-NeuroGate-Guardrail": result.guardrail.action,
    }


def _enforce_budget_and_rate_limit(
    rt: GatewayRuntime,
    client_name: str,
    raw_messages: list[dict[str, Any]],
    *,
    is_anthropic: bool = False,
) -> tuple[JSONResponse | None, dict[str, str]]:
    """Enforce optional hard daily USD budget cutoff and per-client RPM/TPM limits."""
    if rt.settings.hard_budget_enforce and rt.settings.daily_budget_usd > 0:
        budget_status = rt.pipeline.telemetry.get_budget_status(rt.settings.daily_budget_usd)
        if budget_status["spent_today_usd"] >= budget_status["daily_budget_usd"]:
            msg = (
                f"Daily USD budget reached (${budget_status['spent_today_usd']:.4f} / "
                f"${budget_status['daily_budget_usd']:.2f}). "
                "Raise NEUROGATE_DAILY_BUDGET_USD or disable NEUROGATE_HARD_BUDGET_ENFORCE."
            )
            body: dict[str, Any] = (
                {"type": "error", "error": {"type": "rate_limit_error", "message": msg}}
                if is_anthropic
                else {"error": {"message": msg, "type": "budget_exceeded", "code": "daily_budget_exceeded"}}
            )
            return JSONResponse(status_code=429, content=body, headers={"Retry-After": "3600"}), {}

    est_in_tokens = (
        rt.pipeline.auditor.count_messages_tokens(raw_messages)
        if rt.rate_limiter.tpm_limit > 0
        else 0
    )
    rl_dec = rt.rate_limiter.check_and_consume(client_name, est_in_tokens)
    rl_headers: dict[str, str] = {}
    if rl_dec.remaining_rpm is not None:
        rl_headers["X-NeuroGate-RateLimit-Remaining-RPM"] = str(rl_dec.remaining_rpm)
    if rl_dec.remaining_tpm is not None:
        rl_headers["X-NeuroGate-RateLimit-Remaining-TPM"] = str(rl_dec.remaining_tpm)

    if not rl_dec.allowed:
        body = (
            {"type": "error", "error": {"type": "rate_limit_error", "message": rl_dec.reason}}
            if is_anthropic
            else {"error": {"message": rl_dec.reason, "type": "rate_limit_exceeded", "code": "rate_limit_exceeded"}}
        )
        return (
            JSONResponse(
                status_code=429,
                content=body,
                headers={"Retry-After": str(rl_dec.retry_after_sec), **rl_headers},
            ),
            rl_headers,
        )

    return None, rl_headers


def _sanitize_completion_output(
    payload: dict[str, Any],
    output_guardrail: OutputGuardrail,
    pii_map: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run bidirectional OutputGuardrail across assistant content & tool arguments."""
    allowed = list(pii_map.values()) if pii_map else None
    out = copy.deepcopy(payload)
    total_redacted = 0
    flags: list[str] = []
    worst_status = "PASS"

    for choice in out.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        if isinstance(msg.get("content"), str):
            clean, info = output_guardrail.scan_and_sanitize(
                msg["content"], allowed_user_secrets=allowed
            )
            msg["content"] = clean
            total_redacted += int(info["redacted_count"])
            for f in info["flags"]:
                if f not in flags:
                    flags.append(f)
            if info["status"] == "REDACTED":
                worst_status = "REDACTED"
            elif info["status"] == "WARN_DESTRUCTIVE" and worst_status == "PASS":
                worst_status = "WARN_DESTRUCTIVE"
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    clean_args, info = output_guardrail.scan_and_sanitize(
                        fn["arguments"], allowed_user_secrets=allowed
                    )
                    fn["arguments"] = clean_args
                    total_redacted += int(info["redacted_count"])
                    for f in info["flags"]:
                        if f not in flags:
                            flags.append(f)
                    if info["status"] == "REDACTED":
                        worst_status = "REDACTED"
                    elif info["status"] == "WARN_DESTRUCTIVE" and worst_status == "PASS":
                        worst_status = "WARN_DESTRUCTIVE"

    return out, {"status": worst_status, "redacted_count": total_redacted, "flags": flags}


async def _stream_cached_openai_completion(
    completion: dict[str, Any],
) -> AsyncIterator[str]:
    """Emit a cached OpenAI completion as a valid OpenAI SSE stream."""
    cid = completion.get("id", "chatcmpl-cache")
    created = completion.get("created", int(time.time()))
    model = completion.get("model", "semantic-cache")
    choice = (completion.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    finish_reason = choice.get("finish_reason") or "stop"

    role_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

    content = msg.get("content")
    if isinstance(content, str) and content:
        delta_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(delta_chunk, ensure_ascii=False)}\n\n"

    stop_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _load_json_report(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Dashboard UI & Health
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="NeuroGate Control Plane UI not found.")
    return FileResponse(str(index_path))


@app.get("/health")
async def health() -> dict[str, Any]:
    rt = get_runtime()
    spec_ok = await rt.specserve.is_available() if rt.settings.specserve_enabled else False
    station_details = rt.pipeline.get_station_details(specserve_available=spec_ok)
    stations_map = {item["key"]: item["status"] for item in station_details}
    return {
        "status": "ready",
        "service": "neurogate-gateway",
        "version": __version__,
        "deployment_profile": rt.settings.deployment_profile,
        "specserve_available": spec_ok,
        "has_live_cloud_keys": rt.settings.has_live_cloud_keys(),
        "auth_required": bool(rt.settings.gateway_api_key),
        "demo_readonly": bool(rt.settings.demo_readonly),
        "stations": stations_map,
        "station_details": station_details,
    }


# ---------------------------------------------------------------------------
# Universal OpenAI-Compatible Endpoints
# ---------------------------------------------------------------------------


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    rt = get_runtime()
    created = int(time.time())
    model_specs = [
        ("neurogate-auto", "neurogate", "auto_router"),
        ("local-specserve", "neurogate-local", "local"),
        (rt.settings.specserve_model, "neurogate-local", "local"),
        (rt.settings.cheap_cloud_model, "neurogate-cheap", "cheap_cloud"),
        ("gpt-4o-mini", "openai", "cheap_cloud"),
        (rt.settings.frontier_cloud_model, "neurogate-frontier", "frontier_cloud"),
        ("gemini-2.5-pro", "google", "frontier_cloud"),
        ("claude-sonnet-4-5", "anthropic", "frontier_cloud"),
        ("mock/demo", "neurogate-demo", "mock"),
        ("mock/neurogate-local", "neurogate-demo", "mock"),
        ("mock/neurogate-frontier", "neurogate-demo", "mock"),
    ]
    for cm in rt.dispatcher.list_custom_providers():
        model_specs.append((cm["model_name"], cm["provider_id"], cm["tier"]))
    for alias_name, alias_target in (rt.settings.model_aliases or {}).items():
        model_specs.append((alias_name, f"alias:{alias_target}", "alias"))
    seen: set[str] = set()
    data: list[dict[str, Any]] = []
    for mid, owner, tier in model_specs:
        if mid in seen:
            continue
        seen.add(mid)
        data.append(
            {
                "id": mid,
                "object": "model",
                "created": created,
                "owned_by": owner,
                "tier": tier,
            }
        )
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    raw_request: Request,
) -> Any:
    rt = get_runtime()
    headers_dict = dict(raw_request.headers)
    client_name = _detect_client_name(headers_dict, "/v1/chat/completions")
    raw_messages = [m.model_dump(exclude_none=True) for m in req.messages]

    limit_resp, rl_headers = _enforce_budget_and_rate_limit(
        rt, client_name, raw_messages, is_anthropic=False
    )
    if limit_resp is not None:
        return limit_resp

    pipeline_res = rt.pipeline.process(
        req,
        endpoint="/v1/chat/completions",
        dry_run=False,
        headers=headers_dict,
    )
    ng_headers = {**_build_neurogate_headers(pipeline_res), **rl_headers}

    # 1. Station 1 Block
    if pipeline_res.blocked:
        rt.pipeline.record_audit(
            pipeline_res,
            endpoint="/v1/chat/completions",
            client_name=client_name,
            model_requested=req.model,
            upstream_ms=0.0,
            tokens_out=0,
        )
        return JSONResponse(
            status_code=403,
            content={
                "error": {
                    "message": pipeline_res.block_reason or "Request blocked by NeuroGate Guardrail.",
                    "type": "neurogate_guardrail_blocked",
                    "code": "prompt_injection_blocked",
                    "details": pipeline_res.guardrail.model_dump(),
                }
            },
            headers=ng_headers,
        )

    # 2. Station 2 Semantic Cache Hit
    if pipeline_res.cache_hit and pipeline_res.cached_response is not None:
        rehydrated = _rehydrate_completion_payload(
            pipeline_res.cached_response, rt.pipeline, pipeline_res.guardrail.pii_map
        )
        _, cache_out_tok = _extract_usage_tokens(rehydrated, rt.pipeline)
        rt.pipeline.record_audit(
            pipeline_res,
            endpoint="/v1/chat/completions",
            client_name=client_name,
            model_requested=req.model,
            upstream_ms=0.0,
            tokens_out=cache_out_tok,
            actual_cost_usd=0.0,
        )
        if req.stream:
            return StreamingResponse(
                _stream_cached_openai_completion(rehydrated),
                media_type="text/event-stream",
                headers={**ng_headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(content=rehydrated, headers=ng_headers)

    assert pipeline_res.route is not None
    selected_provider = pipeline_res.route.selected_provider
    selected_model = pipeline_res.route.selected_model
    pii_map = pipeline_res.guardrail.pii_map

    # 3. Streaming Dispatch (SSE)
    if req.stream:
        t_up = time.perf_counter()
        try:
            meta, sse_iter = await rt.dispatcher.chat_completion_stream(
                request_payload=pipeline_res.modified_request,
                provider=selected_provider,
                model=selected_model,
            )
        except Exception as exc:
            err_ms = (time.perf_counter() - t_up) * 1000.0
            rt.pipeline.record_upstream_outcome(
                selected_provider,
                success=False,
                latency_ms=err_ms,
                status_code=502,
                error=str(exc),
            )
            # Graceful fallback to deterministic mock so local demos never crash on bad keys
            meta, sse_iter = await rt.dispatcher.chat_completion_stream(
                request_payload=pipeline_res.modified_request,
                provider="mock_local",
                model="mock/neurogate-local",
            )

        stream_headers = {
            **_build_neurogate_headers(
                pipeline_res,
                provider_override=meta.provider,
                model_override=meta.model,
            ),
            **rl_headers,
        }
        stream_headers["Cache-Control"] = "no-cache"
        stream_headers["X-Accel-Buffering"] = "no"

        async def _stream_with_telemetry() -> AsyncIterator[str]:
            rehydrator = _StreamPIIRehydrator(rt.pipeline, pii_map, rt.output_guardrail)
            collected_raw_text: list[str] = []
            collected_text: list[str] = []
            saw_tool_calls = False
            stream_usage: dict[str, Any] = {}
            first_token_ms: float | None = None
            success = True
            err_msg: str | None = None
            try:
                async for sse_line in sse_iter:
                    if sse_line.strip() == "data: [DONE]":
                        flushed = rehydrator.flush()
                        if flushed:
                            collected_text.append(flushed)
                            flush_chunk = {
                                "id": f"chatcmpl-{pipeline_res.request_id}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": meta.model,
                                "choices": [{"index": 0, "delta": {"content": flushed}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(flush_chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        continue

                    if sse_line.startswith("data:"):
                        raw_json = sse_line[5:].strip()
                        try:
                            chunk_obj = json.loads(raw_json)
                            if isinstance(chunk_obj.get("usage"), dict):
                                stream_usage = chunk_obj["usage"]
                            choices = chunk_obj.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                delta = choices[0].get("delta") or {}
                                content_delta = delta.get("content")
                                if isinstance(content_delta, str) and content_delta:
                                    if first_token_ms is None:
                                        first_token_ms = max(0.001, (time.perf_counter() - t_up) * 1000.0)
                                    collected_raw_text.append(content_delta)
                                    processed_delta = rehydrator.feed(content_delta)
                                    if processed_delta:
                                        delta["content"] = processed_delta
                                        collected_text.append(processed_delta)
                                        sse_line = f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n"
                                    else:
                                        continue
                                elif delta.get("tool_calls"):
                                    saw_tool_calls = True
                                    if first_token_ms is None:
                                        first_token_ms = max(0.001, (time.perf_counter() - t_up) * 1000.0)
                        except json.JSONDecodeError:
                            pass
                    yield sse_line
            except Exception as exc:
                success = False
                err_msg = str(exc)
                raise
            finally:
                up_ms = (time.perf_counter() - t_up) * 1000.0
                full_text = "".join(collected_text)
                raw_text_for_cache = "".join(collected_raw_text)
                in_actual, out_tok = _extract_usage_tokens(
                    {"usage": stream_usage} if stream_usage else None,
                    rt.pipeline,
                    fallback_text=full_text,
                )
                rt.rate_limiter.record_additional_tokens(client_name, out_tok)
                if success and raw_text_for_cache and not saw_tool_calls:
                    sanitized_cache_text, _ = rt.output_guardrail.scan_and_sanitize(
                        raw_text_for_cache, allowed_user_secrets=list(pii_map.values()) if pii_map else None
                    )
                    cache_payload = {
                        "id": f"chatcmpl-{pipeline_res.request_id}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": meta.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": sanitized_cache_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": in_actual or (pipeline_res.optimization.optimized_tokens if pipeline_res.optimization else 0),
                            "completion_tokens": out_tok,
                            "total_tokens": (in_actual or 0) + out_tok,
                        },
                    }
                    cache_messages = _apply_pii_placeholders_for_cache(raw_messages, pii_map)
                    rt.pipeline.cache_response(
                        messages=cache_messages,
                        response=cache_payload,
                        model=req.model,
                        tools=req.tools,
                        response_format=req.response_format,
                        pii_map=pii_map,
                        temperature=req.temperature,
                        headers=headers_dict,
                    )
                rt.pipeline.record_upstream_outcome(
                    meta.provider,
                    success=success,
                    latency_ms=up_ms,
                    status_code=200 if success else 502,
                    error=err_msg,
                )
                rt.pipeline.record_audit(
                    pipeline_res,
                    endpoint="/v1/chat/completions",
                    client_name=client_name,
                    model_requested=req.model,
                    provider_override=meta.provider,
                    model_override=meta.model,
                    upstream_ms=up_ms,
                    ttft_ms=first_token_ms if first_token_ms is not None else up_ms,
                    tokens_out=out_tok,
                    tokens_in_actual=in_actual,
                )
                if success:
                    rt.shadow_eval.schedule(
                        request_id=pipeline_res.request_id,
                        request_payload=pipeline_res.modified_request,
                        primary_text=full_text,
                        primary_model=meta.model,
                        primary_latency_ms=up_ms,
                    )

        return StreamingResponse(
            _stream_with_telemetry(),
            media_type="text/event-stream",
            headers=stream_headers,
        )

    # 4. Non-Streaming Dispatch
    t_up = time.perf_counter()
    try:
        dispatch_res = await rt.dispatcher.chat_completion(
            request_payload=pipeline_res.modified_request,
            provider=selected_provider,
            model=selected_model,
        )
        rt.pipeline.record_upstream_outcome(
            dispatch_res.provider,
            success=True,
            latency_ms=dispatch_res.latency_ms,
            status_code=dispatch_res.status_code,
        )
    except Exception as exc:
        err_ms = (time.perf_counter() - t_up) * 1000.0
        status_code = getattr(getattr(exc, "response", None), "status_code", 502)
        rt.pipeline.record_upstream_outcome(
            selected_provider,
            success=False,
            latency_ms=err_ms,
            status_code=int(status_code),
            error=str(exc),
        )
        # Fallback to backup mock tier so gateway stays resilient on upstream outages
        dispatch_res = await rt.dispatcher.chat_completion(
            request_payload=pipeline_res.modified_request,
            provider="mock_local",
            model="mock/neurogate-local",
        )

    # Cache pre-rehydration payload (zero raw PII stored in SemanticCache)
    cache_messages = _apply_pii_placeholders_for_cache(raw_messages, pii_map)
    rt.pipeline.cache_response(
        messages=cache_messages,
        response=dispatch_res.payload,
        model=req.model,
        tools=req.tools,
        response_format=req.response_format,
        pii_map=pii_map,
        temperature=req.temperature,
        headers=headers_dict,
    )

    rehydrated_payload = _rehydrate_completion_payload(
        dispatch_res.payload, rt.pipeline, pii_map
    )
    rehydrated_payload, out_guard = _sanitize_completion_output(
        rehydrated_payload, rt.output_guardrail, pii_map
    )

    in_actual, out_tok = _extract_usage_tokens(rehydrated_payload, rt.pipeline)
    rt.rate_limiter.record_additional_tokens(client_name, out_tok)
    rt.pipeline.record_audit(
        pipeline_res,
        endpoint="/v1/chat/completions",
        client_name=client_name,
        model_requested=req.model,
        provider_override=dispatch_res.provider,
        model_override=dispatch_res.model,
        upstream_ms=dispatch_res.latency_ms,
        ttft_ms=max(0.001, dispatch_res.latency_ms),
        tokens_out=out_tok,
        tokens_in_actual=in_actual,
    )

    rt.shadow_eval.schedule(
        request_id=pipeline_res.request_id,
        request_payload=pipeline_res.modified_request,
        primary_text=_extract_assistant_text(dispatch_res.payload),
        primary_model=dispatch_res.model,
        primary_latency_ms=dispatch_res.latency_ms,
    )

    final_headers = {
        **_build_neurogate_headers(
            pipeline_res,
            provider_override=dispatch_res.provider,
            model_override=dispatch_res.model,
        ),
        **rl_headers,
        "X-NeuroGate-Output-Guardrail": out_guard["status"],
    }
    return JSONResponse(content=rehydrated_payload, headers=final_headers)


# ---------------------------------------------------------------------------
# Universal Anthropic Messages Adapter (`/v1/messages`)
# ---------------------------------------------------------------------------


@app.post("/v1/messages")
async def anthropic_messages(raw_request: Request) -> Any:
    rt = get_runtime()
    try:
        anth_payload = await raw_request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

    if not isinstance(anth_payload, dict) or not anth_payload.get("messages"):
        raise HTTPException(status_code=422, detail="Anthropic payload requires non-empty 'messages'.")

    requested_model = str(anth_payload.get("model") or "claude-sonnet-4-5")
    is_stream = bool(anth_payload.get("stream", False))
    headers_dict = dict(raw_request.headers)
    client_name = _detect_client_name(headers_dict, "/v1/messages")

    openai_req = anthropic_to_openai_request(anth_payload)
    raw_messages = copy.deepcopy(openai_req["messages"])

    limit_resp, rl_headers = _enforce_budget_and_rate_limit(
        rt, client_name, raw_messages, is_anthropic=True
    )
    if limit_resp is not None:
        return limit_resp

    pipeline_res = rt.pipeline.process(
        openai_req,
        endpoint="/v1/messages",
        dry_run=False,
        headers=headers_dict,
    )
    ng_headers = {**_build_neurogate_headers(pipeline_res), **rl_headers}

    if pipeline_res.blocked:
        rt.pipeline.record_audit(
            pipeline_res,
            endpoint="/v1/messages",
            client_name=client_name,
            model_requested=requested_model,
            upstream_ms=0.0,
            tokens_out=0,
        )
        return JSONResponse(
            status_code=403,
            content={
                "type": "error",
                "error": {
                    "type": "permission_error",
                    "message": pipeline_res.block_reason or "Request blocked by NeuroGate Guardrail.",
                    "code": "prompt_injection_blocked",
                    "details": pipeline_res.guardrail.model_dump(),
                },
            },
            headers=ng_headers,
        )

    pii_map = pipeline_res.guardrail.pii_map

    if pipeline_res.cache_hit and pipeline_res.cached_response is not None:
        rehydrated = _rehydrate_completion_payload(
            pipeline_res.cached_response, rt.pipeline, pii_map
        )
        _, cache_out_tok = _extract_usage_tokens(rehydrated, rt.pipeline)
        rt.pipeline.record_audit(
            pipeline_res,
            endpoint="/v1/messages",
            client_name=client_name,
            model_requested=requested_model,
            upstream_ms=0.0,
            tokens_out=cache_out_tok,
            actual_cost_usd=0.0,
        )
        if is_stream:
            anth_sse = openai_sse_to_anthropic_sse(
                _stream_cached_openai_completion(rehydrated),
                model=requested_model,
                input_tokens=pipeline_res.optimization.original_tokens if pipeline_res.optimization else 0,
            )
            return StreamingResponse(
                anth_sse,
                media_type="text/event-stream",
                headers={**ng_headers, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return JSONResponse(
            content=openai_to_anthropic_response(rehydrated, requested_model=requested_model),
            headers=ng_headers,
        )

    assert pipeline_res.route is not None
    selected_provider = pipeline_res.route.selected_provider
    selected_model = pipeline_res.route.selected_model
    input_tokens = pipeline_res.optimization.optimized_tokens if pipeline_res.optimization else 0

    if is_stream:
        t_up = time.perf_counter()
        try:
            meta, openai_sse = await rt.dispatcher.chat_completion_stream(
                request_payload=pipeline_res.modified_request,
                provider=selected_provider,
                model=selected_model,
            )
        except Exception as exc:
            err_ms = (time.perf_counter() - t_up) * 1000.0
            rt.pipeline.record_upstream_outcome(
                selected_provider, success=False, latency_ms=err_ms, status_code=502, error=str(exc)
            )
            meta, openai_sse = await rt.dispatcher.chat_completion_stream(
                request_payload=pipeline_res.modified_request,
                provider="mock_local",
                model="mock/neurogate-local",
            )

        anth_rehydrator = _StreamPIIRehydrator(rt.pipeline, pii_map, rt.output_guardrail)
        anth_raw_text: list[str] = []

        def _anth_post_chunk(chunk: str) -> str:
            anth_raw_text.append(chunk)
            return anth_rehydrator.feed(chunk)

        def _anth_post_flush() -> str:
            return anth_rehydrator.flush()

        anth_stream = openai_sse_to_anthropic_sse(
            openai_sse,
            model=requested_model,
            input_tokens=input_tokens,
            rehydrate_fn=_anth_post_chunk,
            rehydrate_flush_fn=_anth_post_flush,
        )

        async def _anth_stream_with_telemetry() -> AsyncIterator[str]:
            collected: list[str] = []
            saw_tool_delta = False
            first_token_ms: float | None = None
            success = True
            err_msg: str | None = None
            try:
                async for ev in anth_stream:
                    for line in ev.splitlines():
                        if line.startswith("data:"):
                            try:
                                payload = json.loads(line[5:].strip())
                                if payload.get("type") == "content_block_delta":
                                    if first_token_ms is None:
                                        first_token_ms = max(0.001, (time.perf_counter() - t_up) * 1000.0)
                                    delta = payload.get("delta") or {}
                                    if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                                        collected.append(delta["text"])
                                    elif delta.get("type") == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                                        saw_tool_delta = True
                                        collected.append(delta["partial_json"])
                            except json.JSONDecodeError:
                                pass
                    yield ev
            except Exception as exc:
                success = False
                err_msg = str(exc)
                raise
            finally:
                up_ms = (time.perf_counter() - t_up) * 1000.0
                full_text = "".join(collected)
                raw_cache_text = "".join(anth_raw_text)
                out_tok = rt.pipeline.auditor.count_tokens(full_text)
                rt.rate_limiter.record_additional_tokens(client_name, out_tok)
                if success and raw_cache_text and not saw_tool_delta:
                    sanitized_cache_text, _ = rt.output_guardrail.scan_and_sanitize(
                        raw_cache_text, allowed_user_secrets=list(pii_map.values()) if pii_map else None
                    )
                    cache_payload = {
                        "id": f"chatcmpl-{pipeline_res.request_id}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": meta.model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": sanitized_cache_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": input_tokens,
                            "completion_tokens": out_tok,
                            "total_tokens": input_tokens + out_tok,
                        },
                    }
                    cache_messages = _apply_pii_placeholders_for_cache(raw_messages, pii_map)
                    rt.pipeline.cache_response(
                        messages=cache_messages,
                        response=cache_payload,
                        model=requested_model,
                        tools=openai_req.get("tools"),
                        pii_map=pii_map,
                        temperature=openai_req.get("temperature"),
                        headers=headers_dict,
                    )
                rt.pipeline.record_upstream_outcome(
                    meta.provider,
                    success=success,
                    latency_ms=up_ms,
                    status_code=200 if success else 502,
                    error=err_msg,
                )
                rt.pipeline.record_audit(
                    pipeline_res,
                    endpoint="/v1/messages",
                    client_name=client_name,
                    model_requested=requested_model,
                    provider_override=meta.provider,
                    model_override=meta.model,
                    upstream_ms=up_ms,
                    ttft_ms=first_token_ms if first_token_ms is not None else up_ms,
                    tokens_out=out_tok,
                )
                if success:
                    rt.shadow_eval.schedule(
                        request_id=pipeline_res.request_id,
                        request_payload=pipeline_res.modified_request,
                        primary_text=full_text,
                        primary_model=meta.model,
                        primary_latency_ms=up_ms,
                    )

        stream_headers = {
            **_build_neurogate_headers(
                pipeline_res,
                provider_override=meta.provider,
                model_override=meta.model,
            ),
            **rl_headers,
        }
        stream_headers["Cache-Control"] = "no-cache"
        stream_headers["X-Accel-Buffering"] = "no"
        return StreamingResponse(
            _anth_stream_with_telemetry(),
            media_type="text/event-stream",
            headers=stream_headers,
        )

    t_up = time.perf_counter()
    try:
        dispatch_res = await rt.dispatcher.chat_completion(
            request_payload=pipeline_res.modified_request,
            provider=selected_provider,
            model=selected_model,
        )
        rt.pipeline.record_upstream_outcome(
            dispatch_res.provider,
            success=True,
            latency_ms=dispatch_res.latency_ms,
            status_code=dispatch_res.status_code,
        )
    except Exception as exc:
        err_ms = (time.perf_counter() - t_up) * 1000.0
        rt.pipeline.record_upstream_outcome(
            selected_provider, success=False, latency_ms=err_ms, status_code=502, error=str(exc)
        )
        dispatch_res = await rt.dispatcher.chat_completion(
            request_payload=pipeline_res.modified_request,
            provider="mock_local",
            model="mock/neurogate-local",
        )

    cache_messages = _apply_pii_placeholders_for_cache(raw_messages, pii_map)
    rt.pipeline.cache_response(
        messages=cache_messages,
        response=dispatch_res.payload,
        model=requested_model,
        tools=openai_req.get("tools"),
        pii_map=pii_map,
        temperature=openai_req.get("temperature"),
        headers=headers_dict,
    )

    rehydrated = _rehydrate_completion_payload(dispatch_res.payload, rt.pipeline, pii_map)
    rehydrated, out_guard = _sanitize_completion_output(
        rehydrated, rt.output_guardrail, pii_map
    )
    anth_response = openai_to_anthropic_response(rehydrated, requested_model=requested_model)

    in_actual, out_tok = _extract_usage_tokens(rehydrated, rt.pipeline)
    rt.rate_limiter.record_additional_tokens(client_name, out_tok)
    rt.pipeline.record_audit(
        pipeline_res,
        endpoint="/v1/messages",
        client_name=client_name,
        model_requested=requested_model,
        provider_override=dispatch_res.provider,
        model_override=dispatch_res.model,
        upstream_ms=dispatch_res.latency_ms,
        ttft_ms=max(0.001, dispatch_res.latency_ms),
        tokens_out=out_tok,
        tokens_in_actual=in_actual,
    )
    rt.shadow_eval.schedule(
        request_id=pipeline_res.request_id,
        request_payload=pipeline_res.modified_request,
        primary_text=_extract_assistant_text(dispatch_res.payload),
        primary_model=dispatch_res.model,
        primary_latency_ms=dispatch_res.latency_ms,
    )

    final_headers = {
        **_build_neurogate_headers(
            pipeline_res,
            provider_override=dispatch_res.provider,
            model_override=dispatch_res.model,
        ),
        **rl_headers,
        "X-NeuroGate-Output-Guardrail": out_guard["status"],
    }
    return JSONResponse(content=anth_response, headers=final_headers)


# ---------------------------------------------------------------------------
# Control Plane Dashboard API (`/api/*` + `WS /ws/telemetry`)
# ---------------------------------------------------------------------------


def _get_configured_providers(rt: GatewayRuntime, spec_ok: bool = False) -> list[str]:
    """Return ONLY upstream provider IDs that are genuinely configured on this machine."""
    s = rt.settings
    active: list[str] = []
    if s.specserve_enabled or spec_ok:
        active.append("local_specserve")
    if s.gemini_api_key:
        active.extend(["gemini_flash_lite", "gemini_pro"])
    if s.openai_api_key:
        active.extend(["openai_mini", "openai_frontier"])
    if s.openrouter_api_key:
        active.append("openrouter_frontier")
    if s.anthropic_api_key:
        active.append("anthropic_frontier")
    for cm in rt.dispatcher.list_custom_providers():
        pid = cm["provider_id"]
        if pid not in active:
            active.append(pid)
    return active


@app.get("/metrics", include_in_schema=True)
def prometheus_metrics() -> PlainTextResponse:
    """Prometheus text exposition endpoint (`text/plain; version=0.0.4`) for Grafana / scrapers."""
    rt = get_runtime()
    kpis = rt.pipeline.telemetry.get_kpis()
    budget = rt.pipeline.telemetry.get_budget_status(rt.settings.daily_budget_usd)
    providers = rt.pipeline.bandit.get_health_snapshot()

    def _esc(val: str) -> str:
        return str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    lines = [
        "# HELP neurogate_requests_total Total LLM gateway requests processed.",
        "# TYPE neurogate_requests_total counter",
        f"neurogate_requests_total {int(kpis.get('total_requests', 0))}",
        "# HELP neurogate_blocked_total Total requests blocked by Dual-Surface Guardrail.",
        "# TYPE neurogate_blocked_total counter",
        f"neurogate_blocked_total {int(kpis.get('blocked_count', 0))}",
        "# HELP neurogate_tokens_in_raw_total Total unoptimized input tokens received.",
        "# TYPE neurogate_tokens_in_raw_total counter",
        f"neurogate_tokens_in_raw_total {int(kpis.get('total_tokens_raw', 0))}",
        "# HELP neurogate_tokens_in_opt_total Total optimized input tokens sent upstream.",
        "# TYPE neurogate_tokens_in_opt_total counter",
        f"neurogate_tokens_in_opt_total {int(kpis.get('total_tokens_opt', 0))}",
        "# HELP neurogate_tokens_saved_total Total input tokens saved by compression and caching.",
        "# TYPE neurogate_tokens_saved_total counter",
        f"neurogate_tokens_saved_total {int(kpis.get('total_tokens_saved', 0))}",
        "# HELP neurogate_tokens_out_total Total completion output tokens generated.",
        "# TYPE neurogate_tokens_out_total counter",
        f"neurogate_tokens_out_total {int(kpis.get('total_tokens_out', 0))}",
        "# HELP neurogate_cost_usd_total Cumulative estimated upstream LLM spend in USD.",
        "# TYPE neurogate_cost_usd_total counter",
        f"neurogate_cost_usd_total {float(kpis.get('total_cost_usd', 0.0)):.8f}",
        "# HELP neurogate_cost_saved_usd_total Cumulative USD saved versus frontier baseline.",
        "# TYPE neurogate_cost_saved_usd_total counter",
        f"neurogate_cost_saved_usd_total {float(kpis.get('total_cost_saved_usd', 0.0)):.8f}",
        "# HELP neurogate_budget_spent_today_usd Current UTC day spend in USD.",
        "# TYPE neurogate_budget_spent_today_usd gauge",
        f"neurogate_budget_spent_today_usd {float(budget.get('spent_today_usd', 0.0)):.6f}",
        "# HELP neurogate_control_p50_ms Control plane median latency in milliseconds.",
        "# TYPE neurogate_control_p50_ms gauge",
        f"neurogate_control_p50_ms {float(kpis.get('control_p50_ms', 0.0)):.3f}",
        "# HELP neurogate_control_p95_ms Control plane p95 latency in milliseconds.",
        "# TYPE neurogate_control_p95_ms gauge",
        f"neurogate_control_p95_ms {float(kpis.get('control_p95_ms', 0.0)):.3f}",
        "# HELP neurogate_ttft_avg_ms Average upstream time-to-first-token in milliseconds.",
        "# TYPE neurogate_ttft_avg_ms gauge",
        f"neurogate_ttft_avg_ms {float(kpis.get('avg_ttft_ms', 0.0)):.3f}",
        "# HELP neurogate_ttft_p95_ms Upstream time-to-first-token p95 in milliseconds.",
        "# TYPE neurogate_ttft_p95_ms gauge",
        f"neurogate_ttft_p95_ms {float(kpis.get('p95_ttft_ms', 0.0)):.3f}",
        "# HELP neurogate_cache_hit_rate Fraction of non-blocked requests served from semantic cache.",
        "# TYPE neurogate_cache_hit_rate gauge",
        f"neurogate_cache_hit_rate {float(kpis.get('cache_hit_rate', 0.0)):.4f}",
        "# HELP neurogate_prefix_hit_rate Fraction of non-blocked requests with aligned KV prefix.",
        "# TYPE neurogate_prefix_hit_rate gauge",
        f"neurogate_prefix_hit_rate {float(kpis.get('prefix_hit_rate', 0.0)):.4f}",
        "# HELP neurogate_provider_ewma_latency_ms Provider EWMA upstream latency in milliseconds.",
        "# TYPE neurogate_provider_ewma_latency_ms gauge",
        "# HELP neurogate_provider_circuit_open 1 if provider circuit breaker is OPEN else 0.",
        "# TYPE neurogate_provider_circuit_open gauge",
        "# HELP neurogate_provider_success_rate Provider Thompson Sampling empirical success rate.",
        "# TYPE neurogate_provider_success_rate gauge",
    ]
    for p in providers:
        pname = _esc(p.get("provider", "unknown"))
        tier = _esc(p.get("tier", "unknown"))
        labels = f'provider="{pname}",tier="{tier}"'
        ewma = float(p.get("ewma_latency_ms", 0.0))
        is_open = 1 if str(p.get("circuit_state", "CLOSED")).upper() == "OPEN" else 0
        sr = float(p.get("success_rate", 1.0))
        lines.append(f"neurogate_provider_ewma_latency_ms{{{labels}}} {ewma:.3f}")
        lines.append(f"neurogate_provider_circuit_open{{{labels}}} {is_open}")
        lines.append(f"neurogate_provider_success_rate{{{labels}}} {sr:.4f}")

    return PlainTextResponse(
        "\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/api/metrics")
async def get_metrics() -> dict[str, Any]:
    rt = get_runtime()
    spec_ok = await rt.specserve.is_available() if rt.settings.specserve_enabled else False
    return {
        "kpis": rt.pipeline.telemetry.get_kpis(),
        "budget": rt.pipeline.telemetry.get_budget_status(rt.settings.daily_budget_usd),
        "config": rt.pipeline.get_config_state(),
        "limits": {
            "hard_budget_enforce": bool(rt.settings.hard_budget_enforce),
            "client_rpm_limit": int(rt.settings.client_rpm_limit),
            "client_tpm_limit": int(rt.settings.client_tpm_limit),
        },
        "stations": rt.pipeline.get_station_details(specserve_available=spec_ok),
        "bandit_providers": rt.pipeline.bandit.get_health_snapshot(),
        "configured_providers": _get_configured_providers(rt, spec_ok=spec_ok),
        "custom_models": rt.dispatcher.list_custom_providers(),
        "storage": rt.state_store.get_storage_stats(),
        "security": {
            "auth_required": bool(rt.settings.gateway_api_key),
            "demo_readonly": bool(rt.settings.demo_readonly),
        },
        "shadow_eval": rt.shadow_eval.get_summary(),
        "specserve": rt.specserve.get_status(),
    }


@app.get("/api/usage/daily")
def get_daily_usage(days: int = Query(default=30, ge=1, le=365)) -> dict[str, Any]:
    rt = get_runtime()
    summaries = rt.state_store.get_daily_summaries(days=days)
    return {
        "days": len(summaries),
        "summaries": summaries,
        "storage": rt.state_store.get_storage_stats(),
    }


@app.post("/api/models")
def register_custom_model(payload: CustomModelCreate) -> dict[str, Any]:
    rt = get_runtime()
    raw_id = payload.provider_id.strip() or payload.model_name.strip()
    pid = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in raw_id.lower()).strip("_-")[:42]
    if not pid or pid in {"block_403", "semantic_cache", "neurogate-auto"}:
        raise HTTPException(status_code=422, detail="Invalid provider_id / model_name.")

    entry = rt.dispatcher.register_custom_provider(
        provider_id=pid,
        model_name=payload.model_name.strip(),
        tier=payload.tier,
        base_url=payload.base_url.strip(),
        api_key=payload.api_key.strip(),
    )
    rt.pipeline.router.register_custom_model(pid, payload.model_name.strip(), payload.tier)
    rt.pipeline.bandit.register_provider(pid, tier=payload.tier)
    rt.state_store.save_custom_model(
        provider_id=pid,
        model_name=payload.model_name.strip(),
        tier=payload.tier,
        base_url=payload.base_url.strip(),
    )
    return {
        "status": "registered",
        "model": entry,
        "custom_models": rt.dispatcher.list_custom_providers(),
        "configured_providers": _get_configured_providers(rt),
        "bandit_providers": rt.pipeline.bandit.get_health_snapshot(),
    }


@app.delete("/api/models/{provider_id}")
def delete_custom_model(provider_id: str) -> dict[str, Any]:
    rt = get_runtime()
    removed = rt.dispatcher.unregister_custom_provider(provider_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Custom provider '{provider_id}' not found.")
    rt.pipeline.router.unregister_custom_model(provider_id)
    rt.pipeline.bandit.unregister_provider(provider_id)
    rt.state_store.delete_custom_model(provider_id)
    return {
        "status": "deleted",
        "provider_id": provider_id,
        "custom_models": rt.dispatcher.list_custom_providers(),
        "configured_providers": _get_configured_providers(rt),
        "bandit_providers": rt.pipeline.bandit.get_health_snapshot(),
    }


@app.get("/api/audit")
def get_audit(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
    rt = get_runtime()
    records = rt.pipeline.telemetry.get_recent_audit(limit=limit)
    return {
        "count": len(records),
        "records": records,
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    rt = get_runtime()
    reports_dir = rt.settings.reports_dir
    spike_a = _load_json_report(reports_dir / "spike_a_report.json")
    ml_bench = _load_json_report(reports_dir / "ml_control_plane_benchmark.json")
    spike_b = _load_json_report(reports_dir / "spike_b_report.json")
    return {
        "available": {
            "spike_a": spike_a is not None,
            "ml_control_plane": ml_bench is not None,
            "spike_b": spike_b is not None,
        },
        "spike_a": spike_a,
        "ml_control_plane": ml_bench,
        "spike_b": spike_b,
    }


@app.post("/api/config")
def update_config(patch: RuntimeConfigUpdate) -> dict[str, Any]:
    rt = get_runtime()
    updated = rt.pipeline.update_config(patch)
    rt.state_store.save_runtime_config(updated)
    if patch.shadow_sample_rate is not None:
        rt.shadow_eval.sample_rate = float(updated["shadow_sample_rate"])
    return {
        "status": "updated",
        "config": updated,
    }


@app.post("/api/playground/analyze")
def playground_analyze(req: PlaygroundAnalyzeRequest) -> dict[str, Any]:
    rt = get_runtime()
    messages: list[dict[str, Any]] = []
    if req.system_prompt and req.system_prompt.strip():
        messages.append({"role": "system", "content": req.system_prompt})
    if req.context and req.context.strip():
        messages.append({"role": "tool", "tool_call_id": "playground_context", "content": req.context})
    messages.append({"role": "user", "content": req.user_prompt})

    overrides: dict[str, Any] = {}
    if req.output_policy is not None:
        overrides["output_policy"] = req.output_policy
    if req.cost_quality_bias is not None:
        overrides["cost_quality_bias"] = req.cost_quality_bias
    if req.pii_redaction_enabled is not None:
        overrides["pii_redaction_enabled"] = req.pii_redaction_enabled

    openai_payload: dict[str, Any] = {
        "model": (req.model or "neurogate-auto").strip() or "neurogate-auto",
        "messages": messages,
    }
    if req.tools:
        openai_payload["tools"] = req.tools

    result = rt.pipeline.process(
        openai_payload,
        endpoint="/api/playground/analyze",
        dry_run=True,
        extra_context="",
        overrides=overrides,
    )

    opt = result.optimization
    route = result.route
    cost_usd = route.estimated_cost_usd if route else 0.0
    baseline_usd = route.baseline_cost_usd if route else 0.0
    cost_saved_usd = max(0.0, baseline_usd - cost_usd)
    cost_saved_pct = round((cost_saved_usd / baseline_usd) * 100.0, 2) if baseline_usd > 0 else 0.0

    conformal_bounds = rt.pipeline.get_conformal_bounds(
        cost_quality_bias=req.cost_quality_bias
    )

    return {
        "request_id": result.request_id,
        "blocked": result.blocked,
        "block_reason": result.block_reason,
        "cache_hit": result.cache_hit,
        "total_control_ms": result.total_control_ms,
        "guardrail": result.guardrail.model_dump(),
        "route": route.model_dump() if route else None,
        "conformal_bounds": conformal_bounds,
        "optimization": opt.model_dump() if opt else None,
        "original_messages": messages,
        "optimized_messages": opt.messages if opt else messages,
        "modified_request": result.modified_request,
        "traces": [t.model_dump() for t in result.traces],
        "estimated_savings": {
            "tokens_saved": opt.tokens_saved if opt else 0,
            "compression_pct": round(opt.compression_ratio * 100.0, 2) if opt else 0.0,
            "cost_usd": round(cost_usd, 8),
            "baseline_cost_usd": round(baseline_usd, 8),
            "cost_saved_usd": round(cost_saved_usd, 8),
            "cost_saved_pct": cost_saved_pct,
        },
    }


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket) -> None:
    rt = get_runtime()
    expected_key = rt.settings.gateway_api_key
    if expected_key:
        provided = _extract_request_key(websocket.headers, websocket.query_params)
        if not _verify_gateway_key(expected_key, provided):
            await websocket.close(code=4401, reason="Unauthorized")
            return
    await websocket.accept()
    queue = rt.pipeline.telemetry.subscribe()
    try:
        # Initial snapshot frame
        await websocket.send_json(
            {
                "type": "snapshot",
                "kpis": rt.pipeline.telemetry.get_kpis(),
                "bandit_providers": rt.pipeline.bandit.get_health_snapshot(),
                "recent_audit": rt.pipeline.telemetry.get_recent_audit(limit=50),
            }
        )

        async def _forward_events() -> None:
            while True:
                event = await queue.get()
                await websocket.send_json(event)

        async def _listen_client() -> None:
            while True:
                msg = await websocket.receive_text()
                if msg.strip().lower() == "ping":
                    await websocket.send_json({"type": "pong"})

        forward_task = asyncio.create_task(_forward_events())
        listen_task = asyncio.create_task(_listen_client())
        done, pending = await asyncio.wait(
            {forward_task, listen_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            exc = task.exception()
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                raise exc
    except WebSocketDisconnect:
        pass
    finally:
        rt.pipeline.telemetry.unsubscribe(queue)
