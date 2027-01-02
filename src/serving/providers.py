"""Upstream LLM Providers, Deterministic Mock Engine, TTFT Hedging & JSON Auto-Repair.

Provides zero-blocking async HTTP dispatch (httpx.AsyncClient with connection pooling)
for OpenAI-compatible providers (OpenAI, OpenRouter, Gemini OpenAI-compat, Local SpecServe)
plus a deterministic offline Mock/Demo provider so NeuroGate runs 100% end-to-end without
requiring paid API keys.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

import httpx


# ---------------------------------------------------------------------------
# Deterministic JSON / Tool-Call Auto-Repair (<1ms)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```", re.MULTILINE)
_PII_PLACEHOLDER_RE = re.compile(r"\[PII_[A-Z0-9_]+_\d+\]")


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before '}' or ']' outside of double-quoted strings."""
    out: list[str] = []
    in_string = False
    escape = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            # Look ahead past whitespace to see if next non-ws char closes a container
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _balance_json_delimiters(text: str) -> str:
    """Close any unclosed string quote, braces, or brackets at end of truncated JSON."""
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()

    repaired = text
    if in_string:
        repaired += '"'
    if stack:
        repaired = _strip_trailing_commas(repaired).rstrip()
        if repaired.endswith(","):
            repaired = repaired[:-1]
        repaired += "".join(reversed(stack))
    return repaired


def _extract_json_region(text: str) -> str:
    """Strip markdown fences or surrounding prose to locate the JSON object/array."""
    stripped = text.strip()
    fence_match = _FENCE_RE.search(stripped)
    if fence_match:
        stripped = fence_match.group(1).strip()

    first_obj = stripped.find("{")
    first_arr = stripped.find("[")
    starts = [idx for idx in (first_obj, first_arr) if idx != -1]
    if not starts:
        return stripped

    start = min(starts)
    open_ch = stripped[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = stripped.rfind(close_ch)
    if end > start:
        return stripped[start : end + 1]
    return stripped[start:]


def repair_json_string(raw: str) -> tuple[str, bool]:
    """Deterministically repair common LLM JSON formatting glitches in <1ms.

    Handles:
      - Markdown ```json ... ``` fences and leading/trailing prose
      - Trailing commas before '}' or ']'
      - Truncated / unbalanced braces, brackets, or trailing string quotes
      - Single-quoted JSON keys/values fallback

    Returns:
      (json_string, was_repaired) — if valid as-is, returns (raw, False).
      If unrecoverable, returns (raw, False).
    """
    if not isinstance(raw, str) or not raw.strip():
        return raw, False

    try:
        json.loads(raw)
        return raw, False
    except json.JSONDecodeError:
        pass

    candidate = _extract_json_region(raw)
    attempts = [
        candidate,
        _strip_trailing_commas(candidate),
        _balance_json_delimiters(_strip_trailing_commas(candidate)),
    ]

    # Single-quote fallback only when standard candidates fail
    if "'" in candidate:
        sq_fixed = re.sub(r"(?<=[{\[,\s:])'([^']*?)'(?=\s*[:,\]}])", r'"\1"', candidate)
        attempts.append(_balance_json_delimiters(_strip_trailing_commas(sq_fixed)))

    for cand in attempts:
        try:
            parsed = json.loads(cand)
            return json.dumps(parsed, ensure_ascii=False), True
        except json.JSONDecodeError:
            continue

    return raw, False


def repair_chat_completion_payload(
    response_payload: dict[str, Any],
    response_format: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Auto-repair structured JSON content and/or tool_call arguments in-place copy."""
    repaired_any = False
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return response_payload, False

    wants_json = False
    if isinstance(response_format, dict):
        rf_type = str(response_format.get("type", "")).lower()
        wants_json = rf_type in {"json_object", "json_schema"}

    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if not isinstance(message, dict):
            continue

        if wants_json and isinstance(message.get("content"), str):
            fixed, did_repair = repair_json_string(message["content"])
            if did_repair:
                message["content"] = fixed
                repaired_any = True

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fixed_args, did_repair = repair_json_string(fn["arguments"])
                    if did_repair:
                        fn["arguments"] = fixed_args
                        repaired_any = True

    return response_payload, repaired_any


# ---------------------------------------------------------------------------
# Provider Configuration & Dispatch Result Types
# ---------------------------------------------------------------------------

@dataclass
class ProviderConfig:
    name: str
    base_url: str
    api_key: str | None = None
    default_model: str = "mock/neurogate-local"
    tier: str = "local"
    extra_headers: dict[str, str] = field(default_factory=dict)
    is_mock: bool = False
    protocol: str = "openai"


@dataclass
class DispatchResult:
    payload: dict[str, Any]
    provider: str
    model: str
    latency_ms: float
    status_code: int = 200
    used_mock: bool = False
    hedged: bool = False
    json_repaired: bool = False
    specserve_timings: dict[str, Any] | None = None


@dataclass
class StreamDispatchMeta:
    provider: str
    model: str
    used_mock: bool = False
    hedged: bool = False
    ttft_ms: float = 0.0


# ---------------------------------------------------------------------------
# Deterministic Mock / Demo Provider (Offline / Zero-Key Ready)
# ---------------------------------------------------------------------------

def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                return "\n".join(p for p in parts if p)
    return ""


def _estimate_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.35))


def _synthesize_schema_json(schema: dict[str, Any], prompt: str, tier: str) -> dict[str, Any]:
    """Generate a deterministic JSON object conforming to a provided JSON Schema."""
    props = schema.get("properties")
    if not isinstance(props, dict) or not props:
        return {
            "status": "ok",
            "tier": tier,
            "summary": prompt[:140].strip() or "Processed request",
        }

    result: dict[str, Any] = {}
    for key, spec in props.items():
        if not isinstance(spec, dict):
            result[key] = "ok"
            continue
        if "enum" in spec and isinstance(spec["enum"], list) and spec["enum"]:
            result[key] = spec["enum"][0]
            continue
        jtype = spec.get("type", "string")
        if isinstance(jtype, list):
            jtype = next((t for t in jtype if t != "null"), "string")
        if jtype == "integer":
            result[key] = 1
        elif jtype == "number":
            result[key] = 0.95
        elif jtype == "boolean":
            result[key] = True
        elif jtype == "array":
            result[key] = ["item_1"]
        elif jtype == "object":
            result[key] = _synthesize_schema_json(spec, prompt, tier)
        else:
            key_l = key.lower()
            if "sql" in key_l:
                result[key] = "SELECT ROUND(SUM(net_revenue), 2) AS net_revenue FROM gold_daily_sales"
            elif "article" in key_l or "citation" in key_l:
                result[key] = "Điều 117 Bộ luật Dân sự 2015"
            elif "status" in key_l:
                result[key] = "ok"
            else:
                result[key] = f"NeuroGate ({tier}) processed: {prompt[:80].strip() or key}"
    return result


class MockProvider:
    """Deterministic local/frontier mock provider for offline testing & live demo."""

    def build_completion(
        self,
        request_payload: dict[str, Any],
        provider: str = "mock_local",
        model: str = "mock/neurogate-local",
    ) -> dict[str, Any]:
        messages = request_payload.get("messages") or []
        user_text = _extract_last_user_text(messages)
        all_text = " ".join(
            str(m.get("content", "")) for m in messages if isinstance(m, dict)
        )
        response_format = request_payload.get("response_format")
        tools = request_payload.get("tools") or []
        tool_choice = request_payload.get("tool_choice")
        tier = "frontier" if "frontier" in provider or "frontier" in model else "local"

        # Detect PII placeholders so end-to-end PII rehydration can be verified cleanly
        pii_tokens = list(dict.fromkeys(_PII_PLACEHOLDER_RE.findall(all_text)))

        message_obj: dict[str, Any] = {"role": "assistant"}
        finish_reason = "stop"

        # 1) Explicit forced tool call
        forced_tool_name: str | None = None
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            forced_tool_name = (tool_choice.get("function") or {}).get("name")
        elif tool_choice == "required" and tools:
            first_fn = (tools[0].get("function") or {}) if isinstance(tools[0], dict) else {}
            forced_tool_name = first_fn.get("name")

        if forced_tool_name:
            target_tool = next(
                (
                    t
                    for t in tools
                    if isinstance(t, dict)
                    and (t.get("function") or {}).get("name") == forced_tool_name
                ),
                tools[0] if tools else None,
            )
            params_schema = (
                (target_tool.get("function") or {}).get("parameters", {})
                if isinstance(target_tool, dict)
                else {}
            )
            args_obj = _synthesize_schema_json(params_schema, user_text, tier)
            message_obj["content"] = None
            message_obj["tool_calls"] = [
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": forced_tool_name,
                        "arguments": json.dumps(args_obj, ensure_ascii=False),
                    },
                }
            ]
            finish_reason = "tool_calls"
            content_for_tokens = message_obj["tool_calls"][0]["function"]["arguments"]

        # 2) Structured JSON response_format
        elif isinstance(response_format, dict) and response_format.get("type") in {
            "json_object",
            "json_schema",
        }:
            schema_spec: dict[str, Any] = {}
            if response_format.get("type") == "json_schema":
                js = response_format.get("json_schema") or {}
                schema_spec = js.get("schema") or {}
            json_obj = _synthesize_schema_json(schema_spec, user_text, tier)
            if pii_tokens and "contact" not in json_obj:
                json_obj["redacted_refs"] = pii_tokens
            content_str = json.dumps(json_obj, ensure_ascii=False)
            message_obj["content"] = content_str
            content_for_tokens = content_str

        # 3) Natural language deterministic domain-aware response
        else:
            lower_u = user_text.lower()
            if pii_tokens:
                refs = ", ".join(pii_tokens)
                content_str = (
                    f"[NeuroGate {tier}] Confirmed request safely processed. "
                    f"Reference identifiers preserved for re-hydration: {refs}."
                )
            elif any(k in lower_u for k in ("sql", "gold_daily_sales", "doanh thu", "querylens", "select ")):
                content_str = (
                    "SELECT ROUND(SUM(net_revenue), 2) AS net_revenue "
                    "FROM gold_daily_sales WHERE order_status = 'delivered';"
                )
            elif any(k in lower_u for k in ("điều ", "bộ luật", "hợp đồng", "luật", "pháp luật")):
                content_str = (
                    "Căn cứ Điều 117 Bộ luật Dân sự 2015, giao dịch dân sự có hiệu lực khi "
                    "chủ thể có năng lực hành vi, hoàn toàn tự nguyện và nội dung không vi phạm điều cấm của luật."
                )
            elif tier == "frontier":
                content_str = (
                    f"[NeuroGate Frontier Analysis] Deep reasoning complete for: "
                    f"{user_text[:120].strip() or 'request'}. "
                    "Key constraints verified with calibrated conformal safety bounds."
                )
            else:
                content_str = (
                    f"[NeuroGate Local Fast] {user_text[:120].strip() or 'Request processed'}. "
                    "Executed via low-latency deterministic local tier ($0)."
                )
            message_obj["content"] = content_str
            content_for_tokens = content_str

        prompt_tokens = _estimate_tokens_fast(all_text)
        completion_tokens = _estimate_tokens_fast(content_for_tokens)

        return {
            "id": f"chatcmpl-ng-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message_obj,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def stream_completion(
        self,
        request_payload: dict[str, Any],
        provider: str = "mock_local",
        model: str = "mock/neurogate-local",
        chunk_delay_sec: float = 0.0,
    ) -> AsyncIterator[str]:
        """Yield valid OpenAI SSE `data: {...}\\n\\n` chunks ending in `data: [DONE]\\n\\n`."""
        full = self.build_completion(request_payload, provider=provider, model=model)
        completion_id = full["id"]
        created = full["created"]
        choice = full["choices"][0]
        message = choice["message"]
        finish_reason = choice["finish_reason"]

        # Role chunk
        role_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

        if message.get("tool_calls"):
            for idx, tc in enumerate(message["tool_calls"]):
                tc_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": idx,
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": {
                                            "name": tc["function"]["name"],
                                            "arguments": tc["function"]["arguments"],
                                        },
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"
                if chunk_delay_sec > 0:
                    await asyncio.sleep(chunk_delay_sec)
        else:
            text = str(message.get("content") or "")
            # Split preserving spaces so joined deltas reconstruct text identically
            tokens = re.findall(r"\S+\s*|\s+", text) or [text]
            for tok in tokens:
                delta_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(delta_chunk, ensure_ascii=False)}\n\n"
                if chunk_delay_sec > 0:
                    await asyncio.sleep(chunk_delay_sec)

        # Final finish_reason chunk
        stop_chunk: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        stream_opts = request_payload.get("stream_options") or {}
        if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
            stop_chunk["usage"] = full["usage"]

        yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Multi-Key Pool Rotation (9router-inspired 429 Quota Cooldown & Rotation)
# ---------------------------------------------------------------------------

class KeyPool:
    """Thread-safe round-robin API key pool with per-key 429 cooldown tracking."""

    def __init__(self, default_cooldown_sec: float = 60.0) -> None:
        self.default_cooldown_sec = max(1.0, float(default_cooldown_sec))
        self._cooldowns: dict[str, float] = {}
        self._cursors: dict[str, int] = {}

    @staticmethod
    def split_keys(raw: str | None) -> list[str]:
        if not raw:
            return []
        return [k.strip() for k in str(raw).split(",") if k.strip()]

    def acquire(self, namespace: str, raw_keys: str | None, *, now: float | None = None) -> str | None:
        keys = self.split_keys(raw_keys)
        if not keys:
            return None
        ts = time.monotonic() if now is None else now
        n = len(keys)
        start = self._cursors.get(namespace, 0) % n
        for offset in range(n):
            idx = (start + offset) % n
            key = keys[idx]
            if self._cooldowns.get(f"{namespace}:{key}", 0.0) <= ts:
                self._cursors[namespace] = (idx + 1) % n
                return key
        # All keys cooling -> pick the one whose cooldown expires soonest
        best = min(keys, key=lambda k: self._cooldowns.get(f"{namespace}:{k}", 0.0))
        return best

    def mark_rate_limited(
        self,
        namespace: str,
        api_key: str,
        retry_after_sec: float | None = None,
        *,
        now: float | None = None,
    ) -> None:
        if not api_key:
            return
        ts = time.monotonic() if now is None else now
        wait = self.default_cooldown_sec if retry_after_sec is None else max(1.0, float(retry_after_sec))
        self._cooldowns[f"{namespace}:{api_key}"] = ts + wait

    def count_available(self, namespace: str, raw_keys: str | None, *, now: float | None = None) -> int:
        keys = self.split_keys(raw_keys)
        ts = time.monotonic() if now is None else now
        return sum(1 for k in keys if self._cooldowns.get(f"{namespace}:{k}", 0.0) <= ts)


# ---------------------------------------------------------------------------
# Upstream Dispatcher with Pooling, SSE Streaming & TTFT Hedging
# ---------------------------------------------------------------------------

class UpstreamDispatcher:
    """Async multi-provider dispatcher with pooled HTTPX, KeyPool 429 rotation, fallback chain & mock fallback."""

    def __init__(
        self,
        settings: Any | None = None,
        specserve_client: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        hedge_timeout_sec: float | None = None,
    ) -> None:
        self._settings = settings
        self._specserve = specserve_client
        self._hedge_timeout_sec = (
            float(hedge_timeout_sec)
            if hedge_timeout_sec is not None
            else float(self._get_attr("hedge_timeout_sec", 3.0))
        )
        upstream_read_timeout = float(self._get_attr("upstream_timeout_sec", 60.0))
        self._mock = MockProvider()
        self._key_pool = KeyPool(default_cooldown_sec=60.0)
        self._custom_providers: dict[str, ProviderConfig] = {}
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=upstream_read_timeout, write=15.0, pool=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
            follow_redirects=True,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _get_attr(self, name: str, default: Any = None) -> Any:
        if self._settings is None:
            return default
        if isinstance(self._settings, dict):
            return self._settings.get(name, default)
        return getattr(self._settings, name, default)

    def register_custom_provider(
        self,
        provider_id: str,
        model_name: str,
        tier: str = "cheap_cloud",
        base_url: str = "",
        api_key: str = "",
    ) -> dict[str, Any]:
        clean_url = base_url.strip().rstrip("/")
        clean_key = api_key.strip() or ("local-no-key" if clean_url else "")
        cfg = ProviderConfig(
            name=provider_id,
            base_url=clean_url or "mock://local",
            api_key=clean_key or None,
            default_model=model_name.strip(),
            tier=tier,
            is_mock=not bool(clean_url),
        )
        self._custom_providers[provider_id] = cfg
        return {
            "provider_id": cfg.name,
            "model_name": cfg.default_model,
            "tier": cfg.tier,
            "base_url": "" if cfg.is_mock else cfg.base_url,
            "has_api_key": bool(api_key.strip()),
            "live_upstream": not cfg.is_mock,
        }

    def unregister_custom_provider(self, provider_id: str) -> bool:
        return self._custom_providers.pop(provider_id, None) is not None

    def list_custom_providers(self) -> list[dict[str, Any]]:
        return [
            {
                "provider_id": cfg.name,
                "model_name": cfg.default_model,
                "tier": cfg.tier,
                "base_url": "" if cfg.is_mock else cfg.base_url,
                "has_api_key": bool(cfg.api_key and cfg.api_key != "local-no-key"),
                "live_upstream": not cfg.is_mock,
            }
            for cfg in self._custom_providers.values()
        ]

    def resolve_provider(self, provider_name: str, model: str) -> ProviderConfig:
        """Resolve upstream endpoint & API key; auto-select mock when no key is present."""
        pname = (provider_name or "mock_local").lower().strip()
        mname = (model or "").strip()

        # Check live runtime-registered custom models/providers first
        for cid, cfg in self._custom_providers.items():
            if pname == cid.lower() or (mname and mname.lower() == cfg.default_model.lower()):
                return cfg

        if mname.startswith("mock/") or mname.startswith("neurogate-demo") or pname in {
            "mock",
            "mock_local",
            "mock_frontier",
            "mock_provider",
        }:
            is_frontier = "frontier" in pname or "frontier" in mname
            return ProviderConfig(
                name="mock_frontier" if is_frontier else "mock_local",
                base_url="mock://local",
                api_key=None,
                default_model=mname or ("mock/neurogate-frontier" if is_frontier else "mock/neurogate-local"),
                tier="frontier_cloud" if is_frontier else "local",
                is_mock=True,
            )

        if pname in {"local_specserve", "specserve", "local"}:
            url = str(self._get_attr("specserve_url", "http://127.0.0.1:8081/v1")).rstrip("/")
            enabled = bool(self._get_attr("specserve_enabled", False))
            if not enabled:
                return ProviderConfig(
                    name="mock_local",
                    base_url="mock://local",
                    default_model=mname or "mock/neurogate-local",
                    tier="local",
                    is_mock=True,
                )
            return ProviderConfig(
                name="local_specserve",
                base_url=url,
                api_key="local-no-key",
                default_model=mname or "local-specserve",
                tier="local",
                is_mock=False,
            )

        openai_key_raw = self._get_attr("openai_api_key", None)
        openai_key = self._key_pool.acquire("openai", openai_key_raw)
        openai_url = str(
            self._get_attr("openai_upstream_url", "https://api.openai.com/v1")
        ).rstrip("/")
        gemini_key_raw = self._get_attr("gemini_api_key", None)
        gemini_key = self._key_pool.acquire("gemini", gemini_key_raw)
        gemini_url = str(
            self._get_attr(
                "gemini_upstream_url",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            )
        ).rstrip("/")
        openrouter_key_raw = self._get_attr("openrouter_api_key", None)
        openrouter_key = self._key_pool.acquire("openrouter", openrouter_key_raw)
        openrouter_url = str(
            self._get_attr("openrouter_upstream_url", "https://openrouter.ai/api/v1")
        ).rstrip("/")
        anthropic_key_raw = self._get_attr("anthropic_api_key", None)
        anthropic_key = self._key_pool.acquire("anthropic", anthropic_key_raw)
        anthropic_url = str(
            self._get_attr("anthropic_upstream_url", "https://api.anthropic.com")
        ).rstrip("/")

        if (
            pname in {"anthropic", "anthropic_frontier", "claude"}
            or (mname.startswith("claude") and "/" not in mname)
        ):
            if anthropic_key:
                return ProviderConfig(
                    name="anthropic_frontier",
                    base_url=anthropic_url,
                    api_key=str(anthropic_key),
                    default_model=mname or "claude-sonnet-4-5",
                    tier="frontier_cloud",
                    extra_headers={"anthropic-version": "2023-06-01"},
                    is_mock=False,
                    protocol="anthropic",
                )

        if pname in {"gemini", "gemini_flash", "gemini_flash_lite", "gemini_pro", "google"} or mname.startswith("gemini"):
            if gemini_key:
                return ProviderConfig(
                    name=pname if pname.startswith("gemini") else "gemini",
                    base_url=gemini_url,
                    api_key=str(gemini_key),
                    default_model=mname or ("gemini-2.5-pro" if "pro" in pname else "gemini-2.5-flash-lite"),
                    tier="cheap_cloud" if ("flash" in mname or "flash" in pname) else "frontier_cloud",
                    is_mock=False,
                )

        if pname in {"openrouter", "openrouter_cheap", "openrouter_frontier"} or "/" in mname:
            if openrouter_key:
                return ProviderConfig(
                    name=pname if pname.startswith("openrouter") else "openrouter",
                    base_url=openrouter_url,
                    api_key=str(openrouter_key),
                    default_model=mname or "google/gemini-2.5-flash-lite",
                    tier="frontier_cloud",
                    extra_headers={
                        "HTTP-Referer": "https://github.com/neurogate-ai/neurogate",
                        "X-Title": "NeuroGate AI Gateway",
                    },
                    is_mock=False,
                )

        if pname in {"openai", "openai_mini", "openai_frontier", "cheap_cloud", "frontier_cloud"}:
            if openai_key:
                return ProviderConfig(
                    name=pname if pname.startswith("openai") else "openai",
                    base_url=openai_url,
                    api_key=str(openai_key),
                    default_model=mname or ("gpt-4o" if "frontier" in pname else "gpt-4o-mini"),
                    tier="frontier_cloud" if "frontier" in pname else "cheap_cloud",
                    is_mock=False,
                )
            if gemini_key:
                return ProviderConfig(
                    name="gemini_pro" if "frontier" in pname else "gemini_flash_lite",
                    base_url=gemini_url,
                    api_key=str(gemini_key),
                    default_model=mname if mname.startswith("gemini") else (
                        "gemini-2.5-pro" if "frontier" in pname else "gemini-2.5-flash-lite"
                    ),
                    tier="frontier_cloud" if "frontier" in pname else "cheap_cloud",
                    is_mock=False,
                )
            if openrouter_key:
                return ProviderConfig(
                    name="openrouter_frontier",
                    base_url=openrouter_url,
                    api_key=str(openrouter_key),
                    default_model=mname or "openai/gpt-4o-mini",
                    tier="frontier_cloud",
                    extra_headers={"X-Title": "NeuroGate AI Gateway"},
                    is_mock=False,
                )
            if anthropic_key:
                return ProviderConfig(
                    name="anthropic_frontier",
                    base_url=anthropic_url,
                    api_key=str(anthropic_key),
                    default_model=mname if mname.startswith("claude") else "claude-sonnet-4-5",
                    tier="frontier_cloud",
                    extra_headers={"anthropic-version": "2023-06-01"},
                    is_mock=False,
                    protocol="anthropic",
                )

        # Graceful deterministic mock fallback when no cloud API key is configured
        is_frontier = (
            "frontier" in pname
            or "pro" in pname
            or "pro" in mname
            or "sonnet" in mname
            or mname.endswith("4o")
        )
        return ProviderConfig(
            name="mock_frontier" if is_frontier else "mock_local",
            base_url="mock://local",
            default_model=mname or ("mock/neurogate-frontier" if is_frontier else "mock/neurogate-local"),
            tier="frontier_cloud" if is_frontier else "local",
            is_mock=True,
        )

    def _prepare_openai_body(self, request_payload: dict[str, Any], model: str, stream: bool) -> dict[str, Any]:
        allowed_keys = {
            "messages",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "presence_penalty",
            "frequency_penalty",
            "seed",
            "tools",
            "tool_choice",
            "response_format",
            "user",
            "stream_options",
        }
        body: dict[str, Any] = {k: v for k, v in request_payload.items() if k in allowed_keys and v is not None}
        body["model"] = model
        body["stream"] = stream
        return body

    def _key_namespace_and_pool(self, cfg: ProviderConfig) -> tuple[str, str | None]:
        key_ns = (
            "anthropic"
            if cfg.protocol == "anthropic" or "anthropic" in cfg.name
            else (
                "gemini"
                if "gemini" in cfg.name
                else (
                    "openrouter"
                    if "openrouter" in cfg.name
                    else ("openai" if "openai" in cfg.name else cfg.name)
                )
            )
        )
        raw_pool_str = (
            self._get_attr(f"{key_ns}_api_key", None)
            if key_ns in {"gemini", "openai", "openrouter", "anthropic"}
            else cfg.api_key
        )
        return key_ns, raw_pool_str

    def _build_upstream_request(
        self,
        cfg: ProviderConfig,
        request_payload: dict[str, Any],
        *,
        stream: bool,
        api_key: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, str]]:
        headers = {"Content-Type": "application/json", **cfg.extra_headers}
        if stream:
            headers["Accept"] = "text/event-stream"

        if cfg.protocol == "anthropic":
            from src.gateway.anthropic_adapter import openai_to_anthropic_request

            if api_key:
                headers["x-api-key"] = api_key
            headers.setdefault("anthropic-version", "2023-06-01")
            endpoint = f"{cfg.base_url}/messages" if cfg.base_url.endswith("/v1") else f"{cfg.base_url}/v1/messages"
            body = openai_to_anthropic_request(request_payload, cfg.default_model, stream=stream)
            return endpoint, body, headers

        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        endpoint = f"{cfg.base_url}/chat/completions"
        body = self._prepare_openai_body(request_payload, cfg.default_model, stream=stream)
        return endpoint, body, headers

    async def chat_completion(
        self,
        request_payload: dict[str, Any],
        provider: str,
        model: str,
        *,
        _allow_fallback: bool = True,
    ) -> DispatchResult:
        """Execute a non-streaming OpenAI-compatible or native Anthropic completion with JSON auto-repair."""
        t0 = time.perf_counter()
        cfg = self.resolve_provider(provider, model)
        response_format = request_payload.get("response_format")

        if cfg.name == "local_specserve" and self._specserve is not None:
            if await self._specserve.is_available():
                try:
                    spec_res = await self._specserve.complete(
                        request_payload=request_payload,
                        model=cfg.default_model,
                    )
                    repaired_payload, was_repaired = repair_chat_completion_payload(
                        spec_res.payload, response_format=response_format
                    )
                    return DispatchResult(
                        payload=repaired_payload,
                        provider="local_specserve",
                        model=cfg.default_model,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        status_code=200,
                        used_mock=False,
                        json_repaired=was_repaired,
                        specserve_timings=spec_res.timings,
                    )
                except Exception:
                    # Seamless fallback to mock/cheap tier if local server drops mid-request
                    cfg = ProviderConfig(
                        name="mock_local",
                        base_url="mock://local",
                        default_model=cfg.default_model,
                        tier="local",
                        is_mock=True,
                    )
            else:
                cfg = ProviderConfig(
                    name="mock_local",
                    base_url="mock://local",
                    default_model=cfg.default_model,
                    tier="local",
                    is_mock=True,
                )

        if cfg.is_mock:
            raw_payload = self._mock.build_completion(
                request_payload, provider=cfg.name, model=cfg.default_model
            )
            repaired_payload, was_repaired = repair_chat_completion_payload(
                raw_payload, response_format=response_format
            )
            return DispatchResult(
                payload=repaired_payload,
                provider=cfg.name,
                model=cfg.default_model,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status_code=200,
                used_mock=True,
                json_repaired=was_repaired,
            )

        key_ns, raw_pool_str = self._key_namespace_and_pool(cfg)
        max_attempts = max(1, min(4, len(self._key_pool.split_keys(raw_pool_str))))
        active_key = cfg.api_key
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            endpoint, body, headers = self._build_upstream_request(
                cfg, request_payload, stream=False, api_key=active_key
            )
            try:
                resp = await self._client.post(endpoint, json=body, headers=headers)
            except Exception as exc:
                last_exc = exc
                break

            if resp.status_code == 429 and active_key and attempt + 1 < max_attempts:
                retry_hdr = resp.headers.get("Retry-After")
                retry_sec = float(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else 60.0
                self._key_pool.mark_rate_limited(key_ns, active_key, retry_after_sec=retry_sec)
                active_key = self._key_pool.acquire(key_ns, raw_pool_str)
                continue
            try:
                resp.raise_for_status()
            except Exception as exc:
                last_exc = exc
                if resp.status_code == 429 and active_key:
                    self._key_pool.mark_rate_limited(key_ns, active_key)
                break
            latency_ms = (time.perf_counter() - t0) * 1000.0
            data = resp.json()
            if cfg.protocol == "anthropic":
                from src.gateway.anthropic_adapter import anthropic_to_openai_response

                data = anthropic_to_openai_response(data, model=cfg.default_model)
            repaired_payload, was_repaired = repair_chat_completion_payload(
                data, response_format=response_format
            )
            return DispatchResult(
                payload=repaired_payload,
                provider=cfg.name,
                model=cfg.default_model,
                latency_ms=latency_ms,
                status_code=resp.status_code,
                used_mock=False,
                json_repaired=was_repaired,
            )

        # Fallback Chain (9router-style): try alternate configured providers before propagating error
        if _allow_fallback:
            fb_chain = list(self._get_attr("fallback_chain", []) or [])
            for fb_provider in fb_chain:
                if not fb_provider or fb_provider == cfg.name:
                    continue
                fb_cfg = self.resolve_provider(fb_provider, "")
                if fb_cfg.is_mock:
                    continue
                try:
                    return await self.chat_completion(
                        request_payload=request_payload,
                        provider=fb_cfg.name,
                        model=fb_cfg.default_model,
                        _allow_fallback=False,
                    )
                except Exception:
                    continue

        assert last_exc is not None
        raise last_exc

    async def chat_completion_stream(
        self,
        request_payload: dict[str, Any],
        provider: str,
        model: str,
        on_chunk_transform: Callable[[str], str] | None = None,
        *,
        _allow_fallback: bool = True,
    ) -> tuple[StreamDispatchMeta, AsyncIterator[str]]:
        """Return stream metadata and an async SSE line iterator with 429 key rotation & fallback chain."""
        t0 = time.perf_counter()
        cfg = self.resolve_provider(provider, model)

        if cfg.name == "local_specserve" and self._specserve is not None:
            if await self._specserve.is_available():
                meta = StreamDispatchMeta(
                    provider="local_specserve",
                    model=cfg.default_model,
                    used_mock=False,
                )
                return meta, self._wrap_stream(
                    self._specserve.stream(request_payload, model=cfg.default_model),
                    on_chunk_transform=on_chunk_transform,
                )
            cfg = ProviderConfig(
                name="mock_local",
                base_url="mock://local",
                default_model=cfg.default_model,
                tier="local",
                is_mock=True,
            )

        if cfg.is_mock:
            meta = StreamDispatchMeta(
                provider=cfg.name,
                model=cfg.default_model,
                used_mock=True,
                ttft_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return meta, self._wrap_stream(
                self._mock.stream_completion(
                    request_payload, provider=cfg.name, model=cfg.default_model
                ),
                on_chunk_transform=on_chunk_transform,
            )

        key_ns, raw_pool_str = self._key_namespace_and_pool(cfg)
        max_attempts = max(1, min(4, len(self._key_pool.split_keys(raw_pool_str))))
        active_key = cfg.api_key
        last_exc: Exception | None = None

        for attempt in range(max_attempts):
            endpoint, body, headers = self._build_upstream_request(
                cfg, request_payload, stream=True, api_key=active_key
            )
            req = self._client.build_request("POST", endpoint, json=body, headers=headers)
            try:
                resp = await self._client.send(req, stream=True)
            except Exception as exc:
                last_exc = exc
                break

            if resp.status_code == 429 and active_key and attempt + 1 < max_attempts:
                retry_hdr = resp.headers.get("Retry-After")
                retry_sec = float(retry_hdr) if (retry_hdr and retry_hdr.isdigit()) else 60.0
                await resp.aclose()
                self._key_pool.mark_rate_limited(key_ns, active_key, retry_after_sec=retry_sec)
                active_key = self._key_pool.acquire(key_ns, raw_pool_str)
                continue

            if resp.status_code >= 400:
                try:
                    resp.raise_for_status()
                except Exception as exc:
                    last_exc = exc
                    if resp.status_code == 429 and active_key:
                        self._key_pool.mark_rate_limited(key_ns, active_key)
                finally:
                    await resp.aclose()
                break

            async def _upstream_sse(
                _resp: httpx.Response = resp,
                _protocol: str = cfg.protocol,
                _model: str = cfg.default_model,
            ) -> AsyncIterator[str]:
                try:
                    if _protocol == "anthropic":
                        from src.gateway.anthropic_adapter import anthropic_sse_to_openai_sse

                        async for chunk in anthropic_sse_to_openai_sse(_resp.aiter_lines(), model=_model):
                            yield chunk
                    else:
                        saw_done = False
                        async for line in _resp.aiter_lines():
                            if not line:
                                continue
                            if line.startswith("data:"):
                                if line.strip() == "data: [DONE]":
                                    saw_done = True
                                yield f"{line}\n\n"
                        if not saw_done:
                            yield "data: [DONE]\n\n"
                finally:
                    await _resp.aclose()

            meta = StreamDispatchMeta(
                provider=cfg.name,
                model=cfg.default_model,
                used_mock=False,
                ttft_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return meta, self._wrap_stream(_upstream_sse(), on_chunk_transform=on_chunk_transform)

        if _allow_fallback:
            fb_chain = list(self._get_attr("fallback_chain", []) or [])
            for fb_provider in fb_chain:
                if not fb_provider or fb_provider == cfg.name:
                    continue
                fb_cfg = self.resolve_provider(fb_provider, "")
                if fb_cfg.is_mock:
                    continue
                try:
                    return await self.chat_completion_stream(
                        request_payload=request_payload,
                        provider=fb_cfg.name,
                        model=fb_cfg.default_model,
                        on_chunk_transform=on_chunk_transform,
                        _allow_fallback=False,
                    )
                except Exception:
                    continue

        assert last_exc is not None
        raise last_exc

    async def _wrap_stream(
        self,
        source: AsyncIterator[str],
        on_chunk_transform: Callable[[str], str] | None = None,
    ) -> AsyncIterator[str]:
        async for sse_event in source:
            if on_chunk_transform is not None:
                yield on_chunk_transform(sse_event)
            else:
                yield sse_event

    async def hedged_chat_completion(
        self,
        request_payload: dict[str, Any],
        primary_provider: str,
        primary_model: str,
        backup_provider: str,
        backup_model: str,
        hedge_timeout_sec: float | None = None,
        primary_coro_factory: Callable[[], Any] | None = None,
        backup_coro_factory: Callable[[], Any] | None = None,
    ) -> DispatchResult:
        """TTFT-style Hedged Request: fire backup concurrently if primary stalls past timeout.

        Returns the first successful result and cancels the slower in-flight task cleanly.
        """
        timeout = self._hedge_timeout_sec if hedge_timeout_sec is None else hedge_timeout_sec

        def _make_primary():
            if primary_coro_factory is not None:
                return primary_coro_factory()
            return self.chat_completion(request_payload, primary_provider, primary_model)

        def _make_backup():
            if backup_coro_factory is not None:
                return backup_coro_factory()
            return self.chat_completion(request_payload, backup_provider, backup_model)

        primary_task = asyncio.create_task(_make_primary())
        try:
            done, _ = await asyncio.wait({primary_task}, timeout=timeout)
            if done:
                try:
                    return primary_task.result()
                except Exception:
                    # Primary failed fast — immediately fall back to backup
                    backup_res = await _make_backup()
                    backup_res.hedged = True
                    return backup_res

            # Primary stalled past hedge_timeout_sec: fire backup concurrently
            backup_task = asyncio.create_task(_make_backup())
            pending = {primary_task, backup_task}
            last_exc: Exception | None = None

            while pending:
                finished, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for task in finished:
                    exc = task.exception()
                    if exc is None:
                        res = task.result()
                        if task is backup_task:
                            res.hedged = True
                        for other in pending:
                            other.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        return res
                    last_exc = exc if isinstance(exc, Exception) else Exception(str(exc))

            assert last_exc is not None
            raise last_exc
        except asyncio.CancelledError:
            primary_task.cancel()
            raise

    async def hedged_stream_first_chunk(
        self,
        primary_stream: AsyncIterator[str],
        backup_stream_factory: Callable[[], AsyncIterator[str]],
        hedge_timeout_sec: float | None = None,
    ) -> tuple[bool, AsyncIterator[str]]:
        """True TTFT Hedging for SSE streams: race first chunk if primary stalls."""
        timeout = self._hedge_timeout_sec if hedge_timeout_sec is None else hedge_timeout_sec
        p_iter = primary_stream.__aiter__()
        p_next = asyncio.create_task(p_iter.__anext__())

        done, _ = await asyncio.wait({p_next}, timeout=timeout)
        if done and p_next.exception() is None:
            first_chunk = p_next.result()

            async def _continue_primary() -> AsyncIterator[str]:
                yield first_chunk
                async for item in p_iter:
                    yield item

            return False, _continue_primary()

        b_iter = backup_stream_factory().__aiter__()
        b_next = asyncio.create_task(b_iter.__anext__())
        pending: set[asyncio.Task[str]] = {b_next} if done else {p_next, b_next}

        winner_iter: AsyncIterator[str] | None = None
        first_chunk_val: str | None = None
        hedged = False
        last_exc: Exception | None = None

        while pending:
            finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for t in finished:
                exc = t.exception()
                if exc is None:
                    first_chunk_val = t.result()
                    if t is b_next:
                        winner_iter = b_iter
                        hedged = True
                    else:
                        winner_iter = p_iter
                        hedged = False
                    for other in pending:
                        other.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    break
                last_exc = exc if isinstance(exc, Exception) else Exception(str(exc))
            if winner_iter is not None:
                break

        if winner_iter is None or first_chunk_val is None:
            raise last_exc or RuntimeError("Both primary and hedged backup streams failed.")

        async def _continue_winner() -> AsyncIterator[str]:
            assert first_chunk_val is not None
            assert winner_iter is not None
            yield first_chunk_val
            async for item in winner_iter:
                yield item

        return hedged, _continue_winner()
