"""Canonical Pydantic v2 schemas shared across NeuroGate Control Plane & Gateway."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message supporting text, multimodal blocks, and tool calls."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible `/v1/chat/completions` request schema."""

    model_config = ConfigDict(extra="allow")

    model: str = "neurogate-auto"
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None
    extra_body: dict[str, Any] | None = None
    user: str | None = None
    metadata: dict[str, Any] | None = None


class StationTrace(BaseModel):
    """Per-station execution trace recorded by the Control Plane pipeline."""

    station: str
    latency_ms: float
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class GuardrailResult(BaseModel):
    """Output of Station 1 (Dual-Surface Guardrail + OOD + PII Vault)."""

    action: Literal["ALLOW", "UNCERTAIN_ESCALATE", "BLOCK"]
    risk_score: float = Field(ge=0.0, le=1.0)
    direct_score: float = Field(ge=0.0, le=1.0)
    indirect_score: float = Field(ge=0.0, le=1.0)
    ood_score: float = Field(ge=0.0, le=1.0)
    flags: list[str] = Field(default_factory=list)
    pii_map: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0


class OptimizationResult(BaseModel):
    """Output of Stations 2 & 3 (CacheAligner + Context & Output Optimizer)."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    original_tokens: int = Field(ge=0)
    optimized_tokens: int = Field(ge=0)
    tokens_saved: int = 0
    compression_ratio: float = 0.0
    prefix_hash: str = ""
    prefix_aligned: bool = False
    protected_preserved: bool = True
    output_policy: str = "balanced"
    latency_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class RouteDecision(BaseModel):
    """Output of Station 4 (Cost-Aware ML Router + Conformal + Bandit)."""

    tier: Literal["local", "cheap_cloud", "frontier_cloud", "cache"]
    action: Literal["LOCAL_ALLOW", "UNCERTAIN_ESCALATE", "CLOUD_ROUTE"]
    difficulty_score: float = Field(ge=0.0, le=1.0)
    selected_provider: str
    selected_model: str
    estimated_cost_usd: float = Field(ge=0.0)
    baseline_cost_usd: float = Field(ge=0.0)
    latency_ms: float = 0.0
    reason: str = ""


class PipelineResult(BaseModel):
    """Unified output of ControlPlanePipeline across Stations 1-4."""

    blocked: bool = False
    block_reason: str | None = None
    cache_hit: bool = False
    cached_response: dict[str, Any] | None = None
    guardrail: GuardrailResult
    optimization: OptimizationResult | None = None
    route: RouteDecision | None = None
    modified_request: dict[str, Any] = Field(default_factory=dict)
    traces: list[StationTrace] = Field(default_factory=list)
    total_control_ms: float = 0.0
    request_id: str


class AuditRecord(BaseModel):
    """Telemetry record persisted to TelemetryStore and streamed over WebSocket."""

    request_id: str
    timestamp: str
    endpoint: str
    client_name: str = ""
    model_requested: str
    model_routed: str
    provider: str
    tier: str
    guardrail_action: str
    tokens_in_raw: int = 0
    tokens_in_opt: int = 0
    tokens_saved: int = 0
    tokens_out: int = 0
    cache_hit: bool = False
    prefix_aligned: bool = False
    control_ms: float = 0.0
    upstream_ms: float = 0.0
    ttft_ms: float = 0.0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0
    cost_saved_usd: float = 0.0
    shadow_drift: float | None = None


class RuntimeConfigUpdate(BaseModel):
    """Live Control Plane configuration patch accepted by `POST /api/config`."""

    cost_quality_bias: float | None = Field(default=None, ge=0.0, le=1.0)
    output_policy: Literal["off", "lite", "balanced", "strict"] | None = None
    pii_redaction_enabled: bool | None = None
    shadow_sample_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class PlaygroundAnalyzeRequest(BaseModel):
    """Dry-run analysis payload accepted by `POST /api/playground/analyze`."""

    model: str = "neurogate-auto"
    user_prompt: str
    context: str | None = ""
    system_prompt: str | None = ""
    tools: list[dict[str, Any]] | None = None
    output_policy: Literal["off", "lite", "balanced", "strict"] | None = None
    cost_quality_bias: float | None = Field(default=None, ge=0.0, le=1.0)
    pii_redaction_enabled: bool | None = None


class CustomModelCreate(BaseModel):
    """Runtime registration payload for `POST /api/models`."""

    model_name: str = Field(min_length=1, max_length=120)
    provider_id: str = Field(default="", max_length=48)
    tier: Literal["local", "cheap_cloud", "frontier_cloud"] = "cheap_cloud"
    base_url: str = Field(default="", max_length=256)
    api_key: str = Field(default="", max_length=256)

