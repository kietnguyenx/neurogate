"""Station 5 — Local SpecServe Client (llama.cpp / vLLM Speculative Decoding).

Connects NeuroGate to a local OpenAI-compatible inference engine running speculative
decoding (e.g., llama-server with `--model-draft Qwen3-0.6B` -> `Qwen3-4B/8B` target),
injecting:
  - `cache_prompt: true` for Prefix KV-Cache reuse
  - Grammar-constrained JSON (`json_schema`) derived from OpenAI `response_format`
  - Speculative decoding telemetry extraction (`predicted_per_second`, `draft_acceptance_rate`)
  - Cached non-blocking availability probe so CPU-only machines seamlessly fall back
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx


@dataclass
class SpecServeResult:
    payload: dict[str, Any]
    timings: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0


def extract_speculative_timings(response_json: dict[str, Any]) -> dict[str, Any]:
    """Extract llama.cpp / vLLM speculative decoding & KV-cache telemetry safely."""
    raw = response_json.get("timings") or response_json.get("x_speculative") or {}
    if not isinstance(raw, dict):
        return {}

    predicted_n = raw.get("predicted_n")
    predicted_ms = raw.get("predicted_ms")
    predicted_per_sec = raw.get("predicted_per_second")
    if predicted_per_sec is None and predicted_n and predicted_ms and predicted_ms > 0:
        predicted_per_sec = (float(predicted_n) / float(predicted_ms)) * 1000.0

    prompt_n = raw.get("prompt_n")
    prompt_ms = raw.get("prompt_ms")
    prompt_per_sec = raw.get("prompt_per_second")
    if prompt_per_sec is None and prompt_n and prompt_ms and prompt_ms > 0:
        prompt_per_sec = (float(prompt_n) / float(prompt_ms)) * 1000.0

    draft_n = raw.get("draft_n") or raw.get("speculative_draft_tokens")
    draft_accepted = raw.get("draft_n_accepted") or raw.get("speculative_accepted_tokens")
    acceptance_rate = raw.get("draft_acceptance_rate")
    if acceptance_rate is None and draft_n and float(draft_n) > 0 and draft_accepted is not None:
        acceptance_rate = float(draft_accepted) / float(draft_n)

    out: dict[str, Any] = {}
    if predicted_per_sec is not None:
        out["predicted_per_second"] = round(float(predicted_per_sec), 2)
    if prompt_per_sec is not None:
        out["prompt_per_second"] = round(float(prompt_per_sec), 2)
    if predicted_ms is not None:
        out["predicted_ms"] = round(float(predicted_ms), 2)
    if prompt_ms is not None:
        out["prompt_ms"] = round(float(prompt_ms), 2)
    if draft_n is not None:
        out["draft_n"] = int(draft_n)
    if draft_accepted is not None:
        out["draft_n_accepted"] = int(draft_accepted)
    if acceptance_rate is not None:
        out["draft_acceptance_rate"] = round(float(acceptance_rate), 4)
    if raw.get("cache_n") is not None:
        out["cache_n"] = int(raw["cache_n"])
    return out


def build_specserve_payload(
    request_payload: dict[str, Any],
    model: str | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """Convert canonical OpenAI request into llama.cpp/vLLM SpecServe payload.

    Injects:
      - `cache_prompt: true` (Prefix KV-Cache reuse across turns)
      - Grammar-constrained `json_schema` extracted from `response_format`
    """
    allowed = {
        "messages",
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "seed",
        "tools",
        "tool_choice",
        "response_format",
    }
    body: dict[str, Any] = {
        k: v for k, v in request_payload.items() if k in allowed and v is not None
    }
    body["model"] = model or request_payload.get("model") or "local-specserve"
    body["stream"] = stream
    body["cache_prompt"] = True

    response_format = request_payload.get("response_format")
    if isinstance(response_format, dict):
        rf_type = str(response_format.get("type", "")).lower()
        if rf_type == "json_schema":
            js = response_format.get("json_schema") or {}
            schema = js.get("schema")
            if isinstance(schema, dict):
                # llama.cpp server natively enforces GBNF grammar from top-level json_schema
                body["json_schema"] = schema
        elif rf_type == "json_object":
            body["json_schema"] = {"type": "object"}

    return body


class SpecServeClient:
    """Async client for local llama.cpp (--model-draft) or vLLM Speculative Serving."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        enabled: bool = False,
        health_ttl_sec: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.enabled = enabled
        self.health_ttl_sec = health_ttl_sec
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(connect=1.5, read=60.0, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._last_check_ts: float = 0.0
        self._available: bool = False
        self._last_timings: dict[str, Any] = {}
        self._total_requests: int = 0

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def last_known_available(self) -> bool:
        return self.enabled and self._available

    def _root_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    async def is_available(self, force_refresh: bool = False) -> bool:
        """Cached non-blocking health probe; returns False cleanly on CPU-only machines."""
        if not self.enabled:
            self._available = False
            return False

        now = time.monotonic()
        if not force_refresh and (now - self._last_check_ts) < self.health_ttl_sec:
            return self._available

        self._last_check_ts = now
        root = self._root_url()
        probe_urls = (f"{root}/health", f"{self.base_url}/models")

        for url in probe_urls:
            try:
                resp = await self._client.get(url, timeout=0.8)
                if resp.status_code == 200:
                    self._available = True
                    return True
            except Exception:
                continue

        self._available = False
        return False

    async def complete(
        self,
        request_payload: dict[str, Any],
        model: str | None = None,
    ) -> SpecServeResult:
        """Send non-streaming request with KV-cache reuse and grammar-constrained JSON."""
        t0 = time.perf_counter()
        body = build_specserve_payload(request_payload, model=model, stream=False)
        resp = await self._client.post(f"{self.base_url}/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        timings = extract_speculative_timings(data)
        self._last_timings = timings
        self._total_requests += 1
        return SpecServeResult(
            payload=data,
            timings=timings,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    async def stream(
        self,
        request_payload: dict[str, Any],
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream SSE chunks from local llama.cpp/vLLM while capturing final timings."""
        body = build_specserve_payload(request_payload, model=model, stream=True)
        self._total_requests += 1
        async with self._client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=body,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            resp.raise_for_status()
            saw_done = False
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if line.startswith("data:"):
                    raw_data = line[5:].strip()
                    if raw_data == "[DONE]":
                        saw_done = True
                    else:
                        try:
                            chunk = json.loads(raw_data)
                            if isinstance(chunk, dict) and "timings" in chunk:
                                self._last_timings = extract_speculative_timings(chunk)
                        except json.JSONDecodeError:
                            pass
                    yield f"{line}\n\n"
            if not saw_done:
                yield "data: [DONE]\n\n"

    def get_status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "available": self.last_known_available,
            "base_url": self.base_url,
            "total_requests": self._total_requests,
            "last_timings": dict(self._last_timings),
        }
