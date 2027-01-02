"""Configuration management for NeuroGate AI Gateway & Control Plane.

Loads environment variables (and optional `.env` file via python-dotenv) into a
validated Pydantic v2 Settings model without requiring extra optional packages.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional runtime guard
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProviderTierConfig(BaseModel):
    """Pricing and routing metadata for a serving provider tier."""

    model_config = ConfigDict(extra="allow")

    name: str
    tier: Literal["local", "cheap_cloud", "frontier_cloud", "cache"]
    provider: str
    model: str
    input_cost_per_1m: float = Field(ge=0.0)
    output_cost_per_1m: float = Field(ge=0.0)
    cached_input_discount: float = Field(default=0.75, ge=0.0, le=1.0)
    base_url: str = ""
    enabled: bool = True


def _default_provider_tiers(specserve_url: str = "http://127.0.0.1:8081/v1") -> dict[str, ProviderTierConfig]:
    return {
        "local_specserve": ProviderTierConfig(
            name="local_specserve",
            tier="local",
            provider="local_specserve",
            model="qwen3-4b-speculative",
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            cached_input_discount=1.0,
            base_url=specserve_url,
        ),
        "cheap_cloud": ProviderTierConfig(
            name="cheap_cloud",
            tier="cheap_cloud",
            provider="gemini",
            model="gemini-2.5-flash-lite",
            input_cost_per_1m=0.10,
            output_cost_per_1m=0.40,
            cached_input_discount=0.75,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        "cheap_cloud_openai": ProviderTierConfig(
            name="cheap_cloud_openai",
            tier="cheap_cloud",
            provider="openai",
            model="gpt-4o-mini",
            input_cost_per_1m=0.15,
            output_cost_per_1m=0.60,
            cached_input_discount=0.50,
            base_url="https://api.openai.com/v1",
        ),
        "frontier_cloud": ProviderTierConfig(
            name="frontier_cloud",
            tier="frontier_cloud",
            provider="gemini",
            model="gemini-2.5-pro",
            input_cost_per_1m=1.25,
            output_cost_per_1m=10.00,
            cached_input_discount=0.75,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        ),
        "frontier_cloud_openai": ProviderTierConfig(
            name="frontier_cloud_openai",
            tier="frontier_cloud",
            provider="openai",
            model="gpt-4o",
            input_cost_per_1m=2.50,
            output_cost_per_1m=10.00,
            cached_input_discount=0.50,
            base_url="https://api.openai.com/v1",
        ),
        "frontier_cloud_anthropic": ProviderTierConfig(
            name="frontier_cloud_anthropic",
            tier="frontier_cloud",
            provider="anthropic",
            model="claude-sonnet-4-5",
            input_cost_per_1m=3.00,
            output_cost_per_1m=15.00,
            cached_input_discount=0.90,
            base_url="https://api.anthropic.com",
        ),
        "mock_provider": ProviderTierConfig(
            name="mock_provider",
            tier="local",
            provider="mock_provider",
            model="mock/neurogate-demo",
            input_cost_per_1m=0.0,
            output_cost_per_1m=0.0,
            cached_input_discount=1.0,
            base_url="mock://local",
        ),
    }


MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Local / Mock
    "qwen3-4b-speculative": (0.0, 0.0),
    "qwen3-8b-speculative": (0.0, 0.0),
    "local-specserve": (0.0, 0.0),
    "local_specserve": (0.0, 0.0),
    "mock/neurogate-demo": (0.0, 0.0),
    "mock/local": (0.0, 0.0),
    "mock/cheap": (0.10, 0.40),
    "mock/frontier": (2.50, 10.00),
    "mock_provider": (0.0, 0.0),
    # Cheap cloud
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash": (0.30, 2.50),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "cheap_cloud": (0.10, 0.40),
    # Frontier cloud
    "gemini-2.5-pro": (1.25, 10.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "frontier_cloud": (2.50, 10.00),
}


def _env_str(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val is None:
        val = os.getenv(f"NEUROGATE_{key}")
    return default if val is None else val.strip()


def _env_bool(key: str, default: bool = False) -> bool:
    raw = _env_str(key, "")
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on", "y"}


def _env_int(key: str, default: int) -> int:
    raw = _env_str(key, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = _env_str(key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_csv_list(key: str) -> list[str]:
    raw = _env_str(key, "")
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_aliases(key: str) -> dict[str, str]:
    raw = _env_str(key, "")
    if not raw:
        return {}
    out: dict[str, str] = {}
    for pair in raw.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        k, v = k.strip(), v.strip()
        if k and v:
            out[k.lower()] = v
    return out


class Settings(BaseModel):
    """Runtime settings for the NeuroGate Gateway and 6-Station Control Plane."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    # Server & Deployment Profile
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    deployment_profile: Literal["cpu_only", "hybrid_gpu"] = "cpu_only"
    log_level: str = "INFO"

    # Upstream endpoints & credentials
    openai_api_key: str = ""
    openai_upstream_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""
    gemini_upstream_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    openrouter_api_key: str = ""
    openrouter_upstream_url: str = "https://openrouter.ai/api/v1"
    anthropic_api_key: str = ""
    anthropic_upstream_url: str = "https://api.anthropic.com"
    specserve_url: str = "http://127.0.0.1:8081/v1"
    specserve_enabled: bool = False
    specserve_model: str = "qwen3-4b-speculative"

    # Default tier models
    cheap_cloud_provider: str = "gemini"
    cheap_cloud_model: str = "gemini-2.5-flash-lite"
    frontier_cloud_provider: str = "openai"
    frontier_cloud_model: str = "gpt-4o"
    baseline_model: str = "gpt-4o"

    # Provider tiers & pricing
    provider_tiers: dict[str, ProviderTierConfig] = Field(default_factory=_default_provider_tiers)

    # Control Plane tuning knobs
    cost_quality_bias: float = Field(default=0.5, ge=0.0, le=1.0)
    output_policy: Literal["off", "lite", "balanced", "strict"] = "balanced"
    semantic_cache_threshold: float = Field(default=0.92, ge=0.5, le=1.0)
    semantic_cache_ttl_sec: int = Field(default=600, ge=1)
    semantic_cache_max_entries: int = Field(default=512, ge=16)
    ml_compression_min_tokens: int = Field(default=500, ge=64)
    dynamic_tool_pruning_threshold: int = Field(default=5, ge=1)
    dynamic_tool_pruning_top_k: int = Field(default=5, ge=1)
    shadow_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    shadow_candidate_model: str = "mock/neurogate-shadow"
    pii_redaction_enabled: bool = True
    daily_budget_usd: float = Field(default=10.0, ge=0.0)
    hard_budget_enforce: bool = False
    client_rpm_limit: int = Field(default=0, ge=0)
    client_tpm_limit: int = Field(default=0, ge=0)
    model_aliases: dict[str, str] = Field(default_factory=dict)
    fallback_chain: list[str] = Field(default_factory=list)

    # Serving resilience settings
    hedge_timeout_sec: float = Field(default=3.0, ge=0.1)
    upstream_timeout_sec: float = Field(default=60.0, ge=1.0)

    # Bounded Persistent State Store (SQLite WAL + Auto-Retention)
    db_path: str = "data/neurogate.db"
    retention_days: int = Field(default=30, ge=1, le=3650)
    max_audit_rows: int = Field(default=50_000, ge=100, le=2_000_000)

    # Optional Gateway Access Security (Bearer Auth & Public Demo Read-Only Guard)
    gateway_api_key: str = ""
    demo_readonly: bool = False

    # Paths
    project_root: Path = Field(default=PROJECT_ROOT)
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")
    calibration_dir: Path = Field(default=PROJECT_ROOT / "artifacts" / "calibration")
    onnx_dir: Path = Field(default=PROJECT_ROOT / "artifacts" / "onnx_int8")
    reports_dir: Path = Field(default=PROJECT_ROOT / "artifacts" / "reports")

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load Settings from environment variables (and optional .env file)."""
        if load_dotenv is not None:
            candidate = Path(env_file) if env_file else (PROJECT_ROOT / ".env")
            if candidate.exists():
                load_dotenv(candidate, override=False)

        specserve_url = _env_str("SPECSERVE_URL", "http://127.0.0.1:8081/v1")
        specserve_enabled = _env_bool("SPECSERVE_ENABLED", False)
        profile_raw = _env_str(
            "DEPLOYMENT_PROFILE",
            "hybrid_gpu" if specserve_enabled else "cpu_only",
        )
        deployment_profile: Literal["cpu_only", "hybrid_gpu"] = (
            "hybrid_gpu" if profile_raw == "hybrid_gpu" else "cpu_only"
        )

        output_policy_raw = _env_str("OUTPUT_POLICY", "balanced").lower()
        if output_policy_raw not in {"off", "lite", "balanced", "strict"}:
            output_policy_raw = "balanced"

        tiers = _default_provider_tiers(specserve_url=specserve_url)
        tiers["local_specserve"].enabled = specserve_enabled

        openai_url = _env_str("OPENAI_UPSTREAM_URL", "https://api.openai.com/v1")
        gemini_url = _env_str(
            "GEMINI_UPSTREAM_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        openrouter_url = _env_str("OPENROUTER_UPSTREAM_URL", "https://openrouter.ai/api/v1")
        anthropic_url = _env_str("ANTHROPIC_UPSTREAM_URL", "https://api.anthropic.com")

        tiers["cheap_cloud"].base_url = gemini_url
        tiers["cheap_cloud_openai"].base_url = openai_url
        tiers["frontier_cloud"].base_url = gemini_url
        tiers["frontier_cloud_openai"].base_url = openai_url
        tiers["frontier_cloud_anthropic"].base_url = anthropic_url

        artifacts_dir = Path(_env_str("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))

        return cls(
            host=_env_str("HOST", "127.0.0.1"),
            port=_env_int("PORT", 8000),
            deployment_profile=deployment_profile,
            log_level=_env_str("LOG_LEVEL", "INFO"),
            openai_api_key=_env_str("OPENAI_API_KEY", ""),
            openai_upstream_url=openai_url,
            gemini_api_key=_env_str("GEMINI_API_KEY", ""),
            gemini_upstream_url=gemini_url,
            openrouter_api_key=_env_str("OPENROUTER_API_KEY", ""),
            openrouter_upstream_url=openrouter_url,
            anthropic_api_key=_env_str("ANTHROPIC_API_KEY", ""),
            anthropic_upstream_url=anthropic_url,
            specserve_url=specserve_url,
            specserve_enabled=specserve_enabled,
            specserve_model=_env_str("SPECSERVE_MODEL", "qwen3-4b-speculative"),
            cheap_cloud_provider=_env_str("CHEAP_CLOUD_PROVIDER", "gemini"),
            cheap_cloud_model=_env_str("CHEAP_CLOUD_MODEL", "gemini-2.5-flash-lite"),
            frontier_cloud_provider=_env_str("FRONTIER_CLOUD_PROVIDER", "openai"),
            frontier_cloud_model=_env_str("FRONTIER_CLOUD_MODEL", "gpt-4o"),
            baseline_model=_env_str("BASELINE_MODEL", "gpt-4o"),
            provider_tiers=tiers,
            cost_quality_bias=min(1.0, max(0.0, _env_float("COST_QUALITY_BIAS", 0.5))),
            output_policy=output_policy_raw,  # type: ignore[arg-type]
            semantic_cache_threshold=min(1.0, max(0.5, _env_float("SEMANTIC_CACHE_THRESHOLD", 0.92))),
            semantic_cache_ttl_sec=max(1, _env_int("SEMANTIC_CACHE_TTL_SEC", 600)),
            semantic_cache_max_entries=max(16, _env_int("SEMANTIC_CACHE_MAX_ENTRIES", 512)),
            ml_compression_min_tokens=max(64, _env_int("ML_COMPRESSION_MIN_TOKENS", 500)),
            dynamic_tool_pruning_threshold=max(1, _env_int("DYNAMIC_TOOL_PRUNING_THRESHOLD", 5)),
            dynamic_tool_pruning_top_k=max(1, _env_int("DYNAMIC_TOOL_PRUNING_TOP_K", 5)),
            shadow_sample_rate=min(1.0, max(0.0, _env_float("SHADOW_SAMPLE_RATE", 0.05))),
            shadow_candidate_model=_env_str("SHADOW_CANDIDATE_MODEL", "mock/neurogate-shadow"),
            pii_redaction_enabled=_env_bool("PII_REDACTION_ENABLED", True),
            daily_budget_usd=max(0.0, _env_float("DAILY_BUDGET_USD", 10.0)),
            hard_budget_enforce=_env_bool("HARD_BUDGET_ENFORCE", False),
            client_rpm_limit=max(0, _env_int("CLIENT_RPM_LIMIT", 0)),
            client_tpm_limit=max(0, _env_int("CLIENT_TPM_LIMIT", 0)),
            model_aliases=_env_aliases("MODEL_ALIASES"),
            fallback_chain=_env_csv_list("FALLBACK_CHAIN"),
            hedge_timeout_sec=max(0.1, _env_float("HEDGE_TIMEOUT_SEC", 3.0)),
            upstream_timeout_sec=max(1.0, _env_float("UPSTREAM_TIMEOUT_SEC", 60.0)),
            db_path=_env_str("DB_PATH", "data/neurogate.db"),
            retention_days=max(1, _env_int("RETENTION_DAYS", 30)),
            max_audit_rows=max(100, _env_int("MAX_AUDIT_ROWS", 50_000)),
            gateway_api_key=(
                _env_str("GATEWAY_API_KEY", "")
                or (os.getenv("NEUROGATE_API_KEY") or "").strip()
            ),
            demo_readonly=_env_bool("DEMO_READONLY", False),
            project_root=PROJECT_ROOT,
            artifacts_dir=artifacts_dir,
            calibration_dir=artifacts_dir / "calibration",
            onnx_dir=artifacts_dir / "onnx_int8",
            reports_dir=artifacts_dir / "reports",
        )

    def has_live_cloud_keys(self) -> bool:
        """Return True if at least one cloud LLM provider API key is configured."""
        return bool(
            self.openai_api_key
            or self.gemini_api_key
            or self.openrouter_api_key
            or self.anthropic_api_key
        )

    def get_model_pricing(self, model_or_tier: str) -> tuple[float, float]:
        """Return (input_cost_per_1m, output_cost_per_1m) in USD for a model or tier."""
        key = (model_or_tier or "").strip()
        if key in self.provider_tiers:
            tier_cfg = self.provider_tiers[key]
            return tier_cfg.input_cost_per_1m, tier_cfg.output_cost_per_1m
        if key in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[key]
        lowered = key.lower()
        for known_key, price in MODEL_PRICING_PER_1M.items():
            if known_key.lower() in lowered:
                return price
        if lowered.startswith(("local", "qwen", "llama", "mock")):
            return (0.0, 0.0)
        return MODEL_PRICING_PER_1M["frontier_cloud"]

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        model_or_tier: str,
        cached_prefix_ratio: float = 0.0,
        cached_input_discount: float = 0.75,
    ) -> float:
        """Estimate request cost in USD accounting for optional KV prefix cache discount."""
        in_per_1m, out_per_1m = self.get_model_pricing(model_or_tier)
        ratio = min(1.0, max(0.0, cached_prefix_ratio))
        effective_input_tokens = input_tokens * (1.0 - ratio * cached_input_discount)
        cost = (effective_input_tokens * in_per_1m + max(0, output_tokens) * out_per_1m) / 1_000_000.0
        return round(float(max(0.0, cost)), 8)

    def runtime_summary(self) -> dict[str, Any]:
        """Safe non-secret snapshot of live settings for /api/metrics & /health."""
        return {
            "host": self.host,
            "port": self.port,
            "deployment_profile": self.deployment_profile,
            "specserve_enabled": self.specserve_enabled,
            "specserve_url": self.specserve_url,
            "cost_quality_bias": self.cost_quality_bias,
            "output_policy": self.output_policy,
            "semantic_cache_threshold": self.semantic_cache_threshold,
            "ml_compression_min_tokens": self.ml_compression_min_tokens,
            "shadow_sample_rate": self.shadow_sample_rate,
            "pii_redaction_enabled": self.pii_redaction_enabled,
            "daily_budget_usd": self.daily_budget_usd,
            "hard_budget_enforce": self.hard_budget_enforce,
            "client_rpm_limit": self.client_rpm_limit,
            "client_tpm_limit": self.client_tpm_limit,
            "model_aliases": dict(self.model_aliases),
            "fallback_chain": list(self.fallback_chain),
            "has_live_cloud_keys": self.has_live_cloud_keys(),
            "auth_required": bool(self.gateway_api_key),
            "demo_readonly": bool(self.demo_readonly),
        }


_SETTINGS_SINGLETON: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """Return cached Settings singleton; pass reload=True to re-read environment."""
    global _SETTINGS_SINGLETON
    if _SETTINGS_SINGLETON is None or reload:
        _SETTINGS_SINGLETON = Settings.from_env()
    return _SETTINGS_SINGLETON
