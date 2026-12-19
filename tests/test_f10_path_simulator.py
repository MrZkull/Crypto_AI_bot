"""Unit & contract tests for the drift-removed block-bootstrap simulator & scheduled event calendar."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from event_calendar import evaluate_scheduled_event_window
from f09_run_contract import compute_exec_code_hash
from f10_path_simulator import (
    block_bootstrap_path_risk,
    brier_calibration_score,
    extract_de_drifted_candle_templates,
)


def _synthetic_history(n: int = 120, trend: float = 0.008) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    c = 100.0
    t0 = int(datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    for i in range(n):
        ret = trend + float(rng.normal(0.0, 0.015))
        o = c * (1.0 + float(rng.normal(0.0, 0.002)))
        c = max(1.0, c * float(np.exp(ret)))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.004, 0.002))))
        l = min(o, c) * (1.0 - abs(float(rng.normal(0.004, 0.002))))
        rows.append({"timestamp_ms": t0 + i * 4 * 3600 * 1000, "open": o, "high": h, "low": l, "close": c})
    return pd.DataFrame(rows)


def test_path_simulator_does_not_change_exec_code_hash() -> None:
    assert compute_exec_code_hash(".") == "5cc3e0a9ab514e03d0a2a375405c1e7b8964a8777cd0559a8a1bf2900d6a28fe"


def test_extract_de_drifted_templates_centers_log_returns() -> None:
    df = _synthetic_history(80, trend=0.02)
    tpl_nodrift = extract_de_drifted_candle_templates(df, remove_drift=True)
    tpl_raw = extract_de_drifted_candle_templates(df, remove_drift=False)
    assert abs(sum(t["log_ret"] for t in tpl_nodrift) / len(tpl_nodrift)) < 1e-10
    assert sum(t["log_ret"] for t in tpl_raw) / len(tpl_raw) > 0.01


def test_block_bootstrap_path_risk_deterministic_and_drift_neutral() -> None:
    df = _synthetic_history(120, trend=0.015)
    r1 = block_bootstrap_path_risk(side="BUY", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, block_size=6, seed=99)
    r2 = block_bootstrap_path_risk(side="BUY", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, block_size=6, seed=99)
    assert r1 == r2
    assert 0.0 <= r1["p_tp1r_before_sl"] <= 1.0
    assert 0.0 <= r1["p_stop"] <= 1.0
    assert r1["p10_r"] <= r1["p50_r"] <= r1["p90_r"]
    assert r1["drift_removed"] is True

    r_sell = block_bootstrap_path_risk(side="SELL", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, block_size=6, seed=99)
    # With bull drift subtracted, BUY and SELL stay near symmetric risk probabilities rather than inflated by historical trend
    assert abs(r1["p_tp1r_before_sl"] - r_sell["p_tp1r_before_sl"]) < 0.25


def test_brier_calibration_score_bounds() -> None:
    assert brier_calibration_score([1.0, 0.0], [1, 0]) == 0.0
    assert brier_calibration_score([0.5, 0.5], [1, 0]) == 0.25
    with pytest.raises(ValueError):
        brier_calibration_score([], [])


def test_scheduled_event_calendar_flags_fomc_window() -> None:
    fomc_near = int(datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc).timestamp() * 1000)
    res_in = evaluate_scheduled_event_window(fomc_near)
    assert res_in["mode"] == "COUNTERFACTUAL_FLAG_ONLY"
    assert res_in["event_caution"] is True
    assert res_in["suggested_size_mult"] == 0.5
    assert res_in["active_events"][0]["id"] == "FOMC_2026_12"

    quiet_ts = int(datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    res_out = evaluate_scheduled_event_window(quiet_ts)
    assert res_out["event_caution"] is False
    assert res_out["suggested_size_mult"] == 1.0
    assert res_out["active_events"] == []
