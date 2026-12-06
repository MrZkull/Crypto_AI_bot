"""Unit tests for Phase 3 (Conformal & Drift), Phase 4 (Trajectory R&D & DSR), and Phase 5 (FinAbstain Gate)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from breakout_contradiction_gate import evaluate_breakout_contradiction
from conformal_drift_monitor import (
    PageHinkleyDriftDetector,
    SplitConformalBinaryGate,
    check_feature_exchangeability,
)
from scripts.ai_mutation_search import (
    compute_deflated_sharpe_ratio,
    evaluate_purged_walk_forward_dsr,
    register_trial,
    validate_constitution_compliance,
)


def test_split_conformal_binary_gate_admits_high_confidence_and_abstains_uncertain():
    rng = np.random.default_rng(42)
    # Overlapping calibration probabilities around 0.50 so ambiguous scores produce {0, 1}
    y_cal = np.array([1] * 40 + [0] * 40)
    p_cal = np.concatenate([rng.uniform(0.35, 0.96, size=40), rng.uniform(0.05, 0.65, size=40)])

    gate = SplitConformalBinaryGate(alpha=0.10).fit(p_cal, y_cal)

    high = gate.evaluate(0.90)
    assert high.admit is True
    assert high.abstain is False
    assert high.prediction_set == (1,)

    low = gate.evaluate(0.10)
    assert low.admit is False
    assert low.abstain is False
    assert low.prediction_set == (0,)

    ambiguous = gate.evaluate(0.50)
    assert ambiguous.admit is False
    assert ambiguous.abstain is True
    assert ambiguous.prediction_set == (0, 1)

    # Separated calibration probabilities produce empty OOD set () for 0.50, still abstaining
    p_sep = np.concatenate([rng.uniform(0.72, 0.96, size=40), rng.uniform(0.05, 0.30, size=40)])
    sep_gate = SplitConformalBinaryGate(alpha=0.10).fit(p_sep, y_cal)
    ood = sep_gate.evaluate(0.50)
    assert ood.admit is False
    assert ood.abstain is True
    assert ood.prediction_set == ()


def test_page_hinkley_and_ks_feature_shift_detect_degradation():
    ph = PageHinkleyDriftDetector(delta=0.01, threshold=0.25, min_instances=15, direction="down")
    for _ in range(25):
        assert ph.update(0.35) is False
    # Alpha decays into negative R-multiples
    tripped = False
    for _ in range(20):
        if ph.update(-0.45):
            tripped = True
            break
    assert tripped is True

    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=100)
    same = rng.normal(0.0, 1.0, size=100)
    shifted = rng.normal(2.5, 1.0, size=100)
    assert check_feature_exchangeability(ref, same)["drift_alert"] is False
    assert check_feature_exchangeability(ref, shifted)["drift_alert"] is True


def test_purged_walk_forward_dsr_and_constitution_guard(tmp_path: Path):
    # Constitution rejects unsafe risk per trade
    bad_violations = validate_constitution_compliance({"risk_per_trade_fraction": 0.05})
    assert bad_violations

    # Strong consistent OOS folds pass purged DSR gate
    rng = np.random.default_rng(123)
    good_folds = [
        rng.normal(0.004, 0.015, size=25).tolist(),
        rng.normal(0.005, 0.015, size=25).tolist(),
        rng.normal(0.004, 0.015, size=25).tolist(),
    ]
    verdict_good = evaluate_purged_walk_forward_dsr(good_folds, num_trials=5, embargo_bars=4)
    assert verdict_good["promoted"] is True
    assert verdict_good["dsr_prob"] >= 0.90

    # Noisy zero-edge returns across many trials fail DSR gate
    noisy_folds = [
        rng.normal(0.0002, 0.02, size=25).tolist(),
        rng.normal(-0.0001, 0.02, size=25).tolist(),
    ]
    verdict_noisy = evaluate_purged_walk_forward_dsr(noisy_folds, num_trials=50, embargo_bars=4)
    assert verdict_noisy["promoted"] is False

    # Trajectory lineage registration
    reg_file = tmp_path / "trial_registry.json"
    t1 = register_trial(
        reg_file,
        hypothesis="Base DVOL filter",
        candidate_params={"dvol_zscore_max": 1.8},
        source="unit_test",
    )
    t2 = register_trial(
        reg_file,
        hypothesis="Mutated skew + term structure filter",
        candidate_params={"rr25_min": -4.0, "term_slope_max": 3.5},
        source="unit_test",
        parent_trial_id=t1["trial_id"],
        mutation_op="mutate",
        symbolic_expression="(btc_rr25_7d >= -4.0)",
    )
    assert t2["parent_trial_id"] == "TRIAL-0001"
    assert t2["generation"] == 2


def test_breakout_contradiction_gate_scales_and_abstains():
    clean = evaluate_breakout_contradiction(
        side="BUY",
        breakout_strength_atr=1.6,
        alt_features={"btc_rr25_7d": 1.5, "btc_iv_term_slope_7d_30d": -1.0, "hl_btc_funding": 0.0001},
    )
    assert clean.action == "FULL_SIZE"
    assert clean.size_multiplier == 1.0

    moderate = evaluate_breakout_contradiction(
        side="BUY",
        breakout_strength_atr=1.0,
        alt_features={"btc_rr25_7d": -6.5, "btc_iv_term_slope_7d_30d": 5.0},
    )
    assert moderate.action == "SCALE_SIZE"
    assert 0.10 <= moderate.size_multiplier < 1.0

    extreme = evaluate_breakout_contradiction(
        side="BUY",
        breakout_strength_atr=0.6,
        alt_features={
            "btc_rr25_7d": -9.0,
            "btc_iv_term_slope_7d_30d": 8.0,
            "hl_btc_funding": 0.0012,
            "polymarket_macro_conviction": 0.92,
        },
        basis_drift_pct=0.012,
    )
    assert extreme.action == "ABSTAIN"
    assert extreme.size_multiplier == 0.0


def test_f09_conformal_probability_gating_and_page_hinkley_helpers():
    import scripts.run_f09_testnet_live as f09_live

    gate = f09_live._build_default_conformal_gate()
    high_dec = gate.evaluate(0.95)
    mid_dec = gate.evaluate(0.52)
    low_dec = gate.evaluate(0.20)

    assert high_dec.admit is True
    assert high_dec.abstain is False
    assert mid_dec.abstain is True
    assert mid_dec.admit is False
    assert low_dec.admit is False
    assert low_dec.abstain is False

    ph = PageHinkleyDriftDetector(delta=0.5, threshold=5.0, min_instances=5, direction="up")
    for s in [1.0, 1.2, 0.8, 1.1, 0.9, 15.0, 18.0, 20.0, 22.0]:
        ph.update(s)
    assert ph.drift_detected is True


def test_f09_cycle_exposes_slippage_drift_detector_summary(tmp_path):
    import scripts.run_f09_testnet_live as f09_live

    ph = PageHinkleyDriftDetector(delta=0.5, threshold=2.0, min_instances=2, direction="up")
    for val in [0.5, 0.4, 8.0, 10.0]:
        ph.update(val)

    summary = {
        "n": int(ph.n),
        "drift_detected": bool(ph.drift_detected),
        "cum_sum": round(float(ph.cum_sum), 4),
        "mean": round(float(ph.mean), 4),
    }
    telem_file = tmp_path / "telemetry.jsonl"
    f09_live.append_forward_telemetry(telem_file, {"slippage_drift_detector": summary})
    lines = telem_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert summary["n"] == 4
    assert summary["drift_detected"] is True
