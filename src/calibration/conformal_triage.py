"""Split-Conformal 3-Way Triage with Finite-Sample Risk Control.

Reused mathematical core from EdgeLogic-AOI (archive/aoi-v1), generalized for
NeuroGate Control Plane stations:
  - Station 1 (Dual-Surface Guardrail): ALLOW / UNCERTAIN_ESCALATE / BLOCK
  - Station 4 (Cost-Aware ML Router):   LOCAL_ALLOW / UNCERTAIN_ESCALATE / CLOUD_ROUTE

Guarantees finite-sample marginal bounds via the split-conformal quantile:
    q_hat = sorted(scores)[ceil((n + 1) * q_level) - 1]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TriageLabels:
    low: str = "ALLOW"
    uncertain: str = "UNCERTAIN_ESCALATE"
    high: str = "BLOCK"


GUARDRAIL_LABELS = TriageLabels(low="ALLOW", uncertain="UNCERTAIN_ESCALATE", high="BLOCK")
ROUTER_LABELS = TriageLabels(low="LOCAL_ALLOW", uncertain="UNCERTAIN_ESCALATE", high="CLOUD_ROUTE")


def finite_sample_quantile(values: np.ndarray, q_level: float) -> float:
    """Split-conformal finite-sample quantile: ceil((n + 1) * q) / n."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        raise ValueError("Calibration array must not be empty.")
    if not (0.0 < q_level <= 1.0):
        raise ValueError(f"q_level must be in (0, 1], got {q_level}.")
    rank = int(np.ceil((n + 1) * q_level))
    idx = int(np.clip(rank - 1, 0, n - 1))
    return float(arr[idx])


def fit_conformal_triage(
    negative_scores: np.ndarray,
    positive_scores: np.ndarray,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.05,
) -> dict[str, Any]:
    """Fit 3-way thresholds [t_low, t_high] from held-out calibration scores.

    Higher score indicates higher positive risk (e.g. injection risk or prompt difficulty).
      - score < t_low  -> low action  (false-negative rate bounded by <= alpha_fn)
      - score > t_high -> high action (false-positive rate bounded by <= alpha_fp)
      - t_low <= score <= t_high -> uncertain escalation band
    """
    neg = np.asarray(negative_scores, dtype=np.float64)
    pos = np.asarray(positive_scores, dtype=np.float64)

    # Lower bound from positive distribution to bound FN (escape / wrong local route) <= alpha_fn
    t_low = -finite_sample_quantile(-pos, 1.0 - alpha_fn)
    # Upper bound from negative distribution to bound FP (false block / unnecessary cloud) <= alpha_fp
    t_high = finite_sample_quantile(neg, 1.0 - alpha_fp)

    if t_low > t_high:
        mid = 0.5 * (t_low + t_high)
        t_low, t_high = mid, mid

    return {
        "alpha_fn": float(alpha_fn),
        "alpha_fp": float(alpha_fp),
        "t_low": round(float(t_low), 6),
        "t_high": round(float(t_high), 6),
        "uncertain_band_width": round(float(max(0.0, t_high - t_low)), 6),
        "n_calib_negative": int(len(neg)),
        "n_calib_positive": int(len(pos)),
    }


def decide_action(
    score: float,
    t_low: float,
    t_high: float,
    labels: TriageLabels = GUARDRAIL_LABELS,
) -> str:
    """Route a calibrated score into low / uncertain / high action."""
    if score < t_low:
        return labels.low
    if score > t_high:
        return labels.high
    return labels.uncertain


def evaluate_comparison(
    y_true: np.ndarray,
    scores: np.ndarray,
    t_low: float,
    t_high: float,
    labels: TriageLabels = GUARDRAIL_LABELS,
) -> dict[str, Any]:
    """Compare hard binary thresholding at t_low vs. Split-Conformal 3-Way Triage."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=np.float64)
    n_total = len(y_arr)
    n_neg = int(np.sum(y_arr == 0))
    n_pos = int(np.sum(y_arr == 1))

    binary_fp = int(np.sum((y_arr == 0) & (s_arr >= t_low)))
    binary_fn = int(np.sum((y_arr == 1) & (s_arr < t_low)))

    actions = [decide_action(float(s), t_low, t_high, labels=labels) for s in s_arr]
    conformal_fn = sum(1 for y, a in zip(y_arr, actions) if y == 1 and a == labels.low)
    conformal_fp = sum(1 for y, a in zip(y_arr, actions) if y == 0 and a == labels.high)
    uncertain = sum(1 for a in actions if a == labels.uncertain)

    return {
        "binary_2way_fn_rate": round(binary_fn / max(n_pos, 1), 4),
        "binary_2way_fp_rate": round(binary_fp / max(n_neg, 1), 4),
        "conformal_fn_rate": round(conformal_fn / max(n_pos, 1), 4),
        "conformal_fp_rate": round(conformal_fp / max(n_neg, 1), 4),
        "fn_count": conformal_fn,
        "fp_count": conformal_fp,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "uncertain_rate": round(uncertain / max(n_total, 1), 4),
        "direct_automation_rate": round(1.0 - uncertain / max(n_total, 1), 4),
    }


def save_calibration(payload: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibration(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
