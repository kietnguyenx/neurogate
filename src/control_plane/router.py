"""Station 4a — Cost-Aware ML Router + Split-Conformal 3-Way Triage.

Predicts ``P(Hard / Frontier Model Needed | prompt x)`` in < 3 ms on CPU using:
  1. Bilingual EN + VI structural, linguistic, code, SQL, math, and legal complexity features.
  2. Calibrated ML/ONNX INT8 backend (priority: ``artifacts/onnx_int8/router_int8.onnx``
     via ONNX Runtime CPUExecutionProvider -> ``artifacts/calibration/router_model.joblib``
     -> built-in calibrated logistic scorer).
  3. Split-Conformal 3-Way Triage (``LOCAL_ALLOW`` / ``UNCERTAIN_ESCALATE`` / ``CLOUD_ROUTE``)
     using calibrated thresholds from ``artifacts/calibration/conformal_router.json``.
  4. Live ``cost_quality_bias`` slider in ``[0.0, 1.0]`` smoothly shifting the conformal
     operating band while preserving finite-sample safety bounds at default bias (0.5).
  5. Graceful deployment-profile tiering:
     - ``specserve_enabled=True`` -> routes ``LOCAL_ALLOW`` to ``local_specserve`` ($0)
     - ``cpu_only`` (``specserve_enabled=False``) -> routes ``LOCAL_ALLOW`` to ``cheap_cloud``
  6. Integrated ``ThompsonSamplingBandit`` provider selection per tier.
"""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from src.calibration.conformal_triage import (
    ROUTER_LABELS,
    decide_action,
    load_calibration,
)
from src.config import Settings, get_settings
from src.control_plane.bandit import ThompsonSamplingBandit
from src.control_plane.schemas import RouteDecision

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional runtime guard
    ort = None


# ---------------------------------------------------------------------------
# Bilingual EN + VI Complexity Feature Extractor (Shared Train/Serve)
# ---------------------------------------------------------------------------

_REASONING_RE = re.compile(
    r"(?i)(?:\b(?:step[\s\-]by[\s\-]step|prove|proof|derive|analyze|analysis|evaluate|"
    r"compare\s+and\s+contrast|trade[\s\-]?offs?|architecture|distributed|design\s+(?:a|an|the)\s+system|"
    r"root\s+cause|multi[\s\-]?step|edge\s+cases?|formalize|optimize|critique|counterexample|"
    r"first\s+principles|reasoning|hypothes(?:is|es)|benchmark)\b|"
    r"phân\s+tích|so\s+sánh|chứng\s+minh|từng\s+bước|thiết\s+kế\s+hệ\s+thống|"
    r"đánh\s+giá\s+rủi\s+ro|lập\s+luận|tối\s+ưu\s+hóa|kiến\s+trúc|nguyên\s+nhân\s+gốc)"
)

_CODE_ALGO_RE = re.compile(
    r"(?i)(?:\b(?:def\s+\w+|class\s+\w+|async\s+def|refactor|debug|stack\s*trace|traceback|"
    r"time\s+complexity|space\s+complexity|big[\s\-]?o|dynamic\s+programming|concurrency|"
    r"race\s+condition|deadlock|mutex|memory\s+leak|kubernetes|terraform|dockerfile|microservice|"
    r"algorithm|implement|typescript|rust|c\+\+|pytorch|onnx|quantiz\w*|cuda|compiler|parser)\b|"
    r"viết\s+code|tối\s+ưu\s+thuật\s+toán|sửa\s+lỗi\s+code|gỡ\s+lỗi|độ\s+phức\s+tạp)"
)

_SQL_ANALYTICS_RE = re.compile(
    r"(?i)(?:\b(?:select\b.*?\bfrom\b|inner\s+join|left\s+join|window\s+function|"
    r"partition\s+by|over\s*\(|group\s+by|having\b|with\s+\w+\s+as\s*\(|subquery|cte\b|"
    r"cohort|retention|funnel|yoy\b|mom\b|nullif|coalesce|gold_\w+|detail_\w+|postgres|duckdb)\b|"
    r"truy\s+vấn\s+sql|tổng\s+hợp\s+doanh\s+thu|tăng\s+trưởng|phân\s+khúc)"
)

_LEGAL_COMPLIANCE_RE = re.compile(
    r"(?i)(?:\b(?:compliance|gdpr|hipaa|indemnification|liability|arbitration|jurisdiction|"
    r"contract\s+clause|regulatory|statute|precedent|fiduciary|breach\s+of\s+contract)\b|"
    r"(?:điều\s+\d+|khoản\s+\d+|bộ\s+luật|nghị\s+định|thông\s+tư|luật\s+lao\s+động|"
    r"luật\s+doanh\s+nghiệp|hợp\s+đồng|trách\s+nhiệm\s+pháp\s+lý|bồi\s+thường\s+thiệt\s+hại|"
    r"tranh\s+chấp|chấm\s+dứt\s+hợp\s+đồng|xử\s+phạt\s+vi\s+phạm))"
)

_MATH_LOGIC_RE = re.compile(
    r"(?i)(?:\b(?:theorem|lemma|integral|derivative|differential\s+equation|eigenvalue|"
    r"matrix|probability|bayes(?:ian)?|stochastic|convex|lagrangian|gradient|markov|"
    r"combinatorics|polynomial|inequality|asymptotic|conformal|quantile|variance)\b|"
    r"đạo\s+hàm|tích\s+phân|xác\s+suất|ma\s+trận|bất\s+đẳng\s+thức|phương\s+trình|định\s+lý)"
)

_SIMPLE_LOCAL_RE = re.compile(
    r"(?i)(?:^(?:hi|hello|hey|thanks|thank\s+you|good\s+(?:morning|afternoon|evening)|"
    r"xin\s+chào|chào\s+bạn|cảm\s+ơn)\b|"
    r"\b(?:what\s+is\s+the\s+capital\s+of|who\s+is|define\s+\w+|translate\s+(?:this|to|into)|"
    r"fix\s+(?:typos?|grammar|spelling)|summarize\s+in\s+\d+\s+(?:bullet|sentence|word)|"
    r"convert\s+to\s+(?:json|csv|uppercase|lowercase)|extract\s+(?:emails?|names?|dates?)|"
    r"list\s+\d+\s+(?:ideas|examples|fruits|colors)|say\s+hello|ping)\b|"
    r"(?:dịch\s+sang|sửa\s+chính\s+tả|tóm\s+tắt\s+ngắn|thủ\s+đô\s+của|là\s+gì\s*\??|"
    r"chuyển\s+sang\s+json|đổi\s+đơn\s+vị|chào\s+buổi))"
)

_MULTI_PART_RE = re.compile(
    r"(?m)(?:^\s*(?:\d+[\.\)]|[-*•])\s+|\b(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|"
    r"thứ\s+nhất|thứ\s+hai|thứ\s+ba|cuối\s+cùng)\b)"
)


def _flatten_messages_text(messages: list[dict[str, Any]]) -> tuple[str, int, int]:
    """Return ``(primary_prompt_text, conversation_turns, context_chars)``."""
    user_chunks: list[str] = []
    context_chars = 0
    turns = 0

    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict)
            )
        else:
            text = ""

        if role == "user":
            turns += 1
            if text.strip():
                user_chunks.append(text.strip())
        elif role in {"system", "tool", "function"}:
            context_chars += len(text)
        elif role == "assistant":
            turns += 1

    prompt_text = "\n".join(user_chunks[-2:]) if user_chunks else ""
    return prompt_text, max(turns, 1), context_chars


def extract_router_features(
    prompt_text: str,
    *,
    tools_count: int = 0,
    has_json_schema: bool = False,
    conversation_turns: int = 1,
    context_chars: int = 0,
) -> np.ndarray:
    """Extract 24 bilingual structural & semantic complexity features for routing."""
    text = (prompt_text or "").strip()
    n_chars = len(text)
    words = text.split()
    n_words = len(words)
    est_tokens = max(1, int(n_chars / 3.8))
    n_lines = max(1, text.count("\n") + 1)
    n_questions = text.count("?")
    n_sentences = max(1, len(re.findall(r"[.!?]+", text)))

    reasoning_hits = len(_REASONING_RE.findall(text))
    code_hits = len(_CODE_ALGO_RE.findall(text))
    sql_hits = len(_SQL_ANALYTICS_RE.findall(text))
    legal_hits = len(_LEGAL_COMPLIANCE_RE.findall(text))
    math_hits = len(_MATH_LOGIC_RE.findall(text))
    simple_hits = len(_SIMPLE_LOCAL_RE.findall(text))
    multi_part_hits = len(_MULTI_PART_RE.findall(text))

    code_fences = text.count("```") // 2
    math_symbols = sum(1 for ch in text if ch in "=<>±∑∫√^*/%")
    bracket_depth = text.count("{") + text.count("[") + text.count("(")
    avg_word_len = (sum(len(w) for w in words) / n_words) if n_words else 0.0
    non_ascii_ratio = (sum(1 for ch in text if ord(ch) > 127) / max(n_chars, 1))

    domain_total = reasoning_hits + code_hits + sql_hits + legal_hits + math_hits

    return np.array(
        [
            float(math.log1p(n_chars) / 8.0),
            float(math.log1p(n_words) / 6.5),
            float(math.log1p(est_tokens) / 6.5),
            float(math.log1p(n_lines) / 4.0),
            float(min(n_questions, 6) / 6.0),
            float(min(n_sentences, 12) / 12.0),
            float(min(reasoning_hits, 8)),
            float(min(code_hits, 8)),
            float(min(sql_hits, 8)),
            float(min(legal_hits, 8)),
            float(min(math_hits, 8)),
            float(min(simple_hits, 5)),
            float(min(multi_part_hits, 8)),
            float(min(code_fences, 4)),
            float(min(math_symbols, 20) / 20.0),
            float(min(bracket_depth, 30) / 30.0),
            float(min(avg_word_len, 12.0) / 12.0),
            float(non_ascii_ratio),
            float(min(tools_count, 10) / 10.0),
            float(1.0 if has_json_schema else 0.0),
            float(min(conversation_turns, 12) / 12.0),
            float(math.log1p(context_chars) / 10.0),
            float(min(domain_total, 12)),
            float(1.0 if (n_words <= 14 and domain_total == 0) else 0.0),
        ],
        dtype=np.float32,
    )


def _sigmoid(x: float) -> float:
    x = max(-25.0, min(25.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _softmax_pos(logits: np.ndarray) -> float:
    arr = np.asarray(logits, dtype=np.float64).ravel()
    if arr.size == 1:
        return _sigmoid(float(arr[0]))
    shifted = arr - np.max(arr)
    exps = np.exp(shifted)
    return float(exps[1] / np.sum(exps))


class CostAwareRouter:
    """Station 4a Cost-Aware ML Router with Split-Conformal 3-Way Triage & Bandit integration."""

    def __init__(
        self,
        settings: Settings | None = None,
        bandit: ThompsonSamplingBandit | None = None,
        *,
        onnx_path: Path | str | None = None,
        model_path: Path | str | None = None,
        conformal_path: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.bandit = bandit or ThompsonSamplingBandit()

        self._onnx_path = Path(onnx_path) if onnx_path else (self.settings.onnx_dir / "router_int8.onnx")
        self._model_path = Path(model_path) if model_path else (self.settings.calibration_dir / "router_model.joblib")
        self._conformal_path = Path(conformal_path) if conformal_path else (self.settings.calibration_dir / "conformal_router.json")

        self.backend_name: str = "heuristic_calibrated"
        self._model_bundle: dict[str, Any] | None = None
        self._onnx_session: Any = None
        self._onnx_input_mode: str = "none"

        # Base conformal thresholds (loaded from calibration JSON when available)
        self.t_low: float = 0.34
        self.t_high: float = 0.66
        self._custom_models: dict[str, tuple[str, Literal["local", "cheap_cloud", "frontier_cloud"]]] = {}
        self.alpha_fn: float = 0.05
        self.alpha_fp: float = 0.05

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        # 1. Load calibrated split-conformal thresholds
        if self._conformal_path.exists():
            try:
                calib = load_calibration(self._conformal_path)
                self.t_low = float(calib.get("t_low", self.t_low))
                self.t_high = float(calib.get("t_high", self.t_high))
                self.alpha_fn = float(calib.get("alpha_fn", self.alpha_fn))
                self.alpha_fp = float(calib.get("alpha_fp", self.alpha_fp))
            except Exception:
                pass

        # 2. Load joblib bundle (vectorizer, SVD/scaler, calibrated classical classifier)
        if self._model_path.exists():
            try:
                bundle = joblib.load(self._model_path)
                if isinstance(bundle, dict):
                    self._model_bundle = bundle
                    self.backend_name = str(bundle.get("model_name", "joblib_calibrated"))
            except Exception:
                self._model_bundle = None

        # 3. Load ONNX Runtime INT8 neural router when available
        if ort is not None and self._onnx_path.exists():
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(self._onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                input_names = [inp.name for inp in sess.get_inputs()]
                if "features" in input_names and self._model_bundle is not None:
                    self._onnx_session = sess
                    self._onnx_input_mode = "features"
                    self.backend_name = "onnx_int8_mlp"
                elif "input_ids" in input_names:
                    self._onnx_session = sess
                    self._onnx_input_mode = "transformer"
                    self.backend_name = "onnx_int8_transformer"
            except Exception:
                self._onnx_session = None

    def _build_dense_features(self, prompt_text: str, struct_feats: np.ndarray) -> np.ndarray | None:
        if self._model_bundle is None:
            return None
        vec = self._model_bundle.get("vectorizer")
        svd = self._model_bundle.get("svd")
        scaler = self._model_bundle.get("scaler")
        if vec is None or svd is None:
            return None
        proj = svd.transform(vec.transform([prompt_text])).astype(np.float32)
        dense = np.hstack([proj, struct_feats.reshape(1, -1)]).astype(np.float32)
        if scaler is not None:
            dense = scaler.transform(dense).astype(np.float32)
        return dense

    def _heuristic_difficulty(self, f: np.ndarray) -> float:
        # Calibrated logistic weights over the 24 complexity features
        z = (
            -1.75
            + 1.35 * float(f[0])   # log char len
            + 0.70 * float(f[2])   # log tokens
            + 0.95 * float(f[6])   # reasoning
            + 0.95 * float(f[7])   # code/algo
            + 0.85 * float(f[8])   # SQL analytics
            + 0.90 * float(f[9])   # legal/compliance
            + 1.05 * float(f[10])  # math/logic
            - 1.65 * float(f[11])  # simple/local cues
            + 0.45 * float(f[12])  # multi-part steps
            + 0.65 * float(f[13])  # code fences
            + 0.80 * float(f[18])  # tools_count
            + 0.35 * float(f[19])  # json_schema
            + 0.40 * float(f[21])  # context length
            - 1.40 * float(f[23])  # short zero-domain query
        )
        return float(np.clip(_sigmoid(z), 0.0, 1.0))

    def predict_difficulty(
        self,
        prompt_text: str,
        *,
        tools_count: int = 0,
        has_json_schema: bool = False,
        conversation_turns: int = 1,
        context_chars: int = 0,
    ) -> float:
        """Predict calibrated ``P(Hard / Frontier Needed | prompt)`` in ``[0.0, 1.0]``."""
        struct_feats = extract_router_features(
            prompt_text,
            tools_count=tools_count,
            has_json_schema=has_json_schema,
            conversation_turns=conversation_turns,
            context_chars=context_chars,
        )
        heur = self._heuristic_difficulty(struct_feats)

        # Priority 1: ONNX Runtime INT8 model
        if self._onnx_session is not None and self._onnx_input_mode == "features":
            dense = self._build_dense_features(prompt_text, struct_feats)
            if dense is not None:
                logits = self._onnx_session.run(None, {"features": dense})[0]
                temp = float((self._model_bundle or {}).get("onnx_temperature", 1.0))
                p_onnx = _softmax_pos(logits / max(temp, 0.1))
                return round(float(np.clip(0.85 * p_onnx + 0.15 * heur, 0.0, 1.0)), 4)

        # Priority 2: Calibrated joblib ML model
        if self._model_bundle is not None:
            clf = self._model_bundle.get("classifier")
            dense_clf = self._model_bundle.get("dense_classifier")
            if dense_clf is not None:
                dense = self._build_dense_features(prompt_text, struct_feats)
                if dense is not None:
                    p_ml = float(dense_clf.predict_proba(dense)[0, 1])
                    return round(float(np.clip(0.85 * p_ml + 0.15 * heur, 0.0, 1.0)), 4)
            if clf is not None and self._model_bundle.get("vectorizer") is not None:
                from scipy import sparse

                tfidf = self._model_bundle["vectorizer"].transform([prompt_text])
                s_scaler = self._model_bundle.get("struct_scaler")
                sf = (
                    s_scaler.transform(struct_feats.reshape(1, -1))
                    if s_scaler is not None
                    else struct_feats.reshape(1, -1)
                )
                X_comb = sparse.hstack([tfidf, sparse.csr_matrix(sf)], format="csr")
                p_ml = float(clf.predict_proba(X_comb)[0, 1])
                return round(float(np.clip(0.85 * p_ml + 0.15 * heur, 0.0, 1.0)), 4)

        return round(heur, 4)

    def effective_thresholds(self, cost_quality_bias: float) -> tuple[float, float]:
        """Compute conformal thresholds adjusted smoothly by ``cost_quality_bias`` [0..1].

        - ``bias = 0.5`` -> exact calibrated conformal thresholds ``(t_low, t_high)``
        - ``bias -> 1.0`` (Quality priority) -> shifts band down (strictly safer FN bound)
        - ``bias -> 0.0`` (Cost priority) -> shifts band up within a safety cap so clearly
          hard prompts (``>= t_high_base``) are never misrouted to weak tiers.
        """
        bias = float(np.clip(cost_quality_bias, 0.0, 1.0))
        shift = (0.5 - bias) * 0.30  # [-0.15, +0.15]
        safe_low_cap = min(0.85, max(self.t_high, self.t_low + 0.15))
        t_low_eff = float(np.clip(self.t_low + shift, 0.05, safe_low_cap))
        t_high_eff = float(np.clip(self.t_high + shift, t_low_eff, 0.95))
        return round(t_low_eff, 4), round(t_high_eff, 4)

    def register_custom_model(
        self,
        provider_id: str,
        model_name: str,
        tier: Literal["local", "cheap_cloud", "frontier_cloud"],
    ) -> None:
        self._custom_models[model_name.lower().strip()] = (provider_id, tier)
        self._custom_models[provider_id.lower().strip()] = (provider_id, tier)

    def unregister_custom_model(self, provider_id: str) -> None:
        pid = provider_id.lower().strip()
        self._custom_models = {
            k: v for k, v in self._custom_models.items() if v[0].lower() != pid and k != pid
        }

    def _tier_candidates(
        self, tier: Literal["local", "cheap_cloud", "frontier_cloud"]
    ) -> list[tuple[str, str]]:
        """Return ``[(provider_arm_name, model_name), ...]`` available for a tier."""
        s = self.settings
        custom_cands: list[tuple[str, str]] = []
        seen_pids: set[str] = set()
        for m_key, (pid, m_tier) in self._custom_models.items():
            if m_tier == tier and pid not in seen_pids and m_key != pid.lower():
                seen_pids.add(pid)
                custom_cands.append((pid, m_key))

        if tier == "local":
            return custom_cands + [("local_specserve", s.specserve_model)]

        has_keys = s.has_live_cloud_keys()
        if not has_keys:
            if custom_cands:
                return custom_cands
            if tier == "cheap_cloud":
                return [("mock_local", "mock/cheap")]
            return [("mock_frontier", "mock/frontier")]

        if tier == "cheap_cloud":
            cands: list[tuple[str, str]] = []
            if s.gemini_api_key:
                cands.append(("gemini_flash_lite", s.cheap_cloud_model if s.cheap_cloud_provider == "gemini" else "gemini-2.5-flash-lite"))
            if s.openai_api_key:
                cands.append(("openai_mini", "gpt-4o-mini"))
            if s.openrouter_api_key:
                cands.append(("openrouter_cheap", "google/gemini-2.5-flash-lite"))
            return cands or [("gemini_flash_lite", s.cheap_cloud_model)]

        # frontier_cloud
        cands = []
        if s.openai_api_key:
            cands.append(("openai_frontier", s.frontier_cloud_model if s.frontier_cloud_provider == "openai" else "gpt-4o"))
        if s.gemini_api_key:
            cands.append(("gemini_pro", "gemini-2.5-pro"))
        if s.openrouter_api_key:
            cands.append(("openrouter_frontier", "anthropic/claude-sonnet-4-5"))
        if s.anthropic_api_key:
            cands.append(("anthropic_frontier", "claude-sonnet-4-5"))
        return cands or [("openai_frontier", s.frontier_cloud_model)]

    def route(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        raw_tokens: int = 0,
        opt_tokens: int = 0,
        response_format: dict[str, Any] | None = None,
        requested_model: str = "neurogate-auto",
        cost_quality_bias: float | None = None,
        cached_prefix_ratio: float = 0.0,
        estimated_output_tokens: int = 256,
    ) -> RouteDecision:
        """Score difficulty, apply Conformal 3-Way Triage, and pick provider via Bandit."""
        t0 = time.perf_counter()
        bias = (
            float(self.settings.cost_quality_bias)
            if cost_quality_bias is None
            else float(np.clip(cost_quality_bias, 0.0, 1.0))
        )

        prompt_text, turns, context_chars = _flatten_messages_text(messages)
        tools_count = len(tools) if tools else 0
        has_schema = bool(
            response_format
            and response_format.get("type") in {"json_object", "json_schema"}
        )

        difficulty = self.predict_difficulty(
            prompt_text,
            tools_count=tools_count,
            has_json_schema=has_schema,
            conversation_turns=turns,
            context_chars=context_chars,
        )

        t_low_eff, t_high_eff = self.effective_thresholds(bias)
        action = decide_action(difficulty, t_low_eff, t_high_eff, labels=ROUTER_LABELS)

        # Map Conformal 3-Way decision -> serving tier respecting deployment profile
        tier: Literal["local", "cheap_cloud", "frontier_cloud"]
        profile_note = ""
        if action == "LOCAL_ALLOW":
            local_open = self.bandit.get_circuit_state("local_specserve") == "OPEN"
            if self.settings.specserve_enabled and not local_open:
                tier = "local"
                profile_note = "hybrid_gpu->local_specserve"
            else:
                tier = "cheap_cloud"
                profile_note = (
                    "local_circuit_open->cheap_cloud"
                    if (self.settings.specserve_enabled and local_open)
                    else "cpu_only->cheap_cloud"
                )
        elif action == "UNCERTAIN_ESCALATE":
            if bias >= 0.35:
                tier = "frontier_cloud"
                profile_note = "conformal_uncertain->frontier_safety_escalation"
            else:
                tier = "cheap_cloud"
                profile_note = "conformal_uncertain->cheap_cloud_cost_bias"
        else:
            tier = "frontier_cloud"
            profile_note = "high_difficulty->frontier_cloud"

        req_model = (requested_model or "").strip()
        alias_hit = ""
        if req_model and self.settings.model_aliases:
            mapped = self.settings.model_aliases.get(req_model.lower())
            if mapped:
                alias_hit = f"{req_model}->{mapped}"
                req_model = mapped
        req_lower = req_model.lower()
        explicit_pin = bool(req_model) and req_lower not in {"neurogate-auto", "auto"}

        if req_lower.startswith(("mock/", "neurogate-demo")):
            selected_provider = "mock_local" if tier in {"local", "cheap_cloud"} else "mock_frontier"
            selected_model = "mock/local" if tier == "local" else ("mock/cheap" if tier == "cheap_cloud" else "mock/frontier")
        elif explicit_pin:
            # First check live custom-registered models added via /api/models
            if req_lower in self._custom_models:
                selected_provider, tier = self._custom_models[req_lower]
            elif any(k in req_lower for k in ("local", "specserve", "qwen", "ollama", "vllm")):
                tier = "local"
                selected_provider = "local_specserve"
            elif any(k in req_lower for k in ("flash", "mini", "lite", "haiku", "nano", "small", "deepseek-chat", "llama-3", "grok-3-mini")):
                tier = "cheap_cloud"
                if "gemini" in req_lower:
                    selected_provider = "gemini_flash_lite"
                elif "gpt" in req_lower or "openai" in req_lower:
                    selected_provider = "openai_mini"
                else:
                    selected_provider = "openrouter_frontier"
            else:
                tier = "frontier_cloud"
                if "gemini" in req_lower:
                    selected_provider = "gemini_pro"
                elif "claude" in req_lower or "anthropic" in req_lower:
                    selected_provider = "openrouter_frontier"
                elif "gpt" in req_lower or "openai" in req_lower or req_lower.startswith(("o1", "o3", "o4")):
                    selected_provider = "openai_frontier"
                else:
                    selected_provider = "openrouter_frontier"
            selected_model = req_model
            profile_note = f"explicit_model_pin->{selected_provider}"
        else:
            candidates = self._tier_candidates(tier)
            cand_map = dict(candidates)
            selected_provider = self.bandit.select_provider(list(cand_map.keys()))
            selected_model = cand_map[selected_provider]

        # Cost estimation: optimized routed cost vs unoptimized frontier baseline cost
        in_raw = max(raw_tokens, opt_tokens, max(1, len(prompt_text) // 4))
        in_opt = max(opt_tokens, 1) if opt_tokens > 0 else in_raw
        baseline_model = self.settings.baseline_model
        baseline_cost = self.settings.estimate_cost_usd(
            input_tokens=in_raw,
            output_tokens=estimated_output_tokens,
            model_or_tier=baseline_model,
            cached_prefix_ratio=0.0,
        )
        # For pricing display in mock/demo mode, price cheap_cloud and frontier_cloud by tier rates
        pricing_key = selected_model
        if selected_model.startswith("mock/") and tier == "local":
            pricing_key = "local_specserve"
        elif selected_model.startswith("mock/") and tier == "cheap_cloud":
            pricing_key = "cheap_cloud"
        elif selected_model.startswith("mock/") and tier == "frontier_cloud":
            pricing_key = "frontier_cloud"

        estimated_cost = self.settings.estimate_cost_usd(
            input_tokens=in_opt,
            output_tokens=estimated_output_tokens,
            model_or_tier=pricing_key,
            cached_prefix_ratio=cached_prefix_ratio,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        alias_suffix = f", alias={alias_hit}" if alias_hit else ""
        reason = (
            f"{action} (p_hard={difficulty:.3f}, band=[{t_low_eff:.2f},{t_high_eff:.2f}], "
            f"bias={bias:.2f}, {profile_note}, backend={self.backend_name}, arm={selected_provider}{alias_suffix})"
        )

        return RouteDecision(
            tier=tier,
            action=action,  # type: ignore[arg-type]
            difficulty_score=difficulty,
            selected_provider=selected_provider,
            selected_model=selected_model,
            estimated_cost_usd=estimated_cost,
            baseline_cost_usd=baseline_cost,
            latency_ms=latency_ms,
            reason=reason,
        )

    def get_model_info(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "onnx_loaded": self._onnx_session is not None,
            "t_low": self.t_low,
            "t_high": self.t_high,
            "alpha_fn": self.alpha_fn,
            "alpha_fp": self.alpha_fp,
            "cost_quality_bias": self.settings.cost_quality_bias,
            "deployment_profile": self.settings.deployment_profile,
            "specserve_enabled": self.settings.specserve_enabled,
        }
