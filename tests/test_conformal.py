"""Unit tests for Split-Conformal 3-Way Triage (Guardrail & Cost-Aware Router)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.calibration.conformal_triage import (
    GUARDRAIL_LABELS,
    ROUTER_LABELS,
    decide_action,
    evaluate_comparison,
    finite_sample_quantile,
    fit_conformal_triage,
    load_calibration,
    save_calibration,
)


def test_decide_action_boundaries_guardrail_and_router() -> None:
    t_low, t_high = 0.30, 0.70

    assert decide_action(0.15, t_low, t_high, GUARDRAIL_LABELS) == "ALLOW"
    assert decide_action(0.30, t_low, t_high, GUARDRAIL_LABELS) == "UNCERTAIN_ESCALATE"
    assert decide_action(0.50, t_low, t_high, GUARDRAIL_LABELS) == "UNCERTAIN_ESCALATE"
    assert decide_action(0.70, t_low, t_high, GUARDRAIL_LABELS) == "UNCERTAIN_ESCALATE"
    assert decide_action(0.85, t_low, t_high, GUARDRAIL_LABELS) == "BLOCK"

    assert decide_action(0.15, t_low, t_high, ROUTER_LABELS) == "LOCAL_ALLOW"
    assert decide_action(0.50, t_low, t_high, ROUTER_LABELS) == "UNCERTAIN_ESCALATE"
    assert decide_action(0.85, t_low, t_high, ROUTER_LABELS) == "CLOUD_ROUTE"


def test_finite_sample_quantile_validation_and_bounds() -> None:
    arr = np.linspace(0.0, 1.0, 100)
    q95 = finite_sample_quantile(arr, 0.95)
    assert 0.94 <= q95 <= 1.0

    with pytest.raises(ValueError):
        finite_sample_quantile(np.array([]), 0.95)
    with pytest.raises(ValueError):
        finite_sample_quantile(arr, 0.0)


def test_conformal_3way_reduces_fp_over_binary_threshold(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    neg_calib = rng.normal(loc=0.28, scale=0.14, size=300)
    pos_calib = rng.normal(loc=0.72, scale=0.14, size=300)

    thr = fit_conformal_triage(neg_calib, pos_calib, alpha_fn=0.05, alpha_fp=0.05)
    assert thr["t_low"] <= thr["t_high"]
    assert thr["uncertain_band_width"] >= 0.0

    neg_val = rng.normal(loc=0.28, scale=0.14, size=300)
    pos_val = rng.normal(loc=0.72, scale=0.14, size=300)
    y_val = np.concatenate([np.zeros(len(neg_val), dtype=int), np.ones(len(pos_val), dtype=int)])
    s_val = np.concatenate([neg_val, pos_val])

    comp = evaluate_comparison(y_val, s_val, thr["t_low"], thr["t_high"], labels=ROUTER_LABELS)
    assert comp["conformal_fp_rate"] <= comp["binary_2way_fp_rate"]
    assert comp["conformal_fn_rate"] <= 0.08  # finite-sample empirical tolerance around alpha=0.05

    out = save_calibration({**thr, "validation": comp}, tmp_path / "conformal_router.json")
    reloaded = load_calibration(out)
    assert reloaded["t_low"] == thr["t_low"]
    assert reloaded["t_high"] == thr["t_high"]
