"""Unit & contract tests for Politis-White stationary bootstrap simulator & scheduled event calendar."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from event_calendar import evaluate_scheduled_event_window
from f09_run_contract import compute_exec_code_hash
from f10_path_simulator import (
    block_bootstrap_path_risk,
    block_bootstrap_sensitivity,
    brier_vs_null_baseline,
    estimate_politis_white_block_len,
    extract_vol_standardized_templates,
    stationary_bootstrap_path_risk,
)


def _synthetic_history(n: int = 240, trend: float = 0.008) -> pd.DataFrame:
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


def test_vol_standardized_templates_use_full_history_and_center_drift() -> None:
    df = _synthetic_history(240, trend=0.02)
    tpl_nodrift, sig_now = extract_vol_standardized_templates(df, remove_drift=True)
    tpl_raw, _ = extract_vol_standardized_templates(df, remove_drift=False)
    assert len(tpl_nodrift) == 239
    assert sig_now > 0.0
    assert abs(sum(t["z_ret"] for t in tpl_nodrift) / len(tpl_nodrift)) < 1e-10
    assert sum(t["z_ret"] for t in tpl_raw) / len(tpl_raw) > 0.5
    pw = estimate_politis_white_block_len([t["z_ret"] for t in tpl_nodrift])
    assert pw >= 2


def test_stationary_bootstrap_null_baseline_and_sensitivity() -> None:
    df = _synthetic_history(240, trend=0.015)
    r1 = stationary_bootstrap_path_risk(side="BUY", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, seed=99)
    r2 = block_bootstrap_path_risk(side="BUY", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, seed=99)
    assert r1 == r2
    assert r1["model_role"] == "NO_EDGE_NULL_BASELINE"
    assert r1["bootstrap_method"] == "POLITIS_WHITE_STATIONARY_VOL_SCALED"
    assert r1["sigma_series_trailing_only"] is True
    assert r1["history_bars_used"] == 240
    assert 0.0 <= r1["p_tp1r_before_sl"] <= 1.0
    assert r1["p10_r"] <= r1["p50_r"] <= r1["p90_r"]

    r_sell = stationary_bootstrap_path_risk(side="SELL", entry=150.0, atr=3.0, history_df=df, n_paths=120, horizon_bars=30, seed=99)
    assert abs(r1["p_tp1r_before_sl"] - r_sell["p_tp1r_before_sl"]) < 0.25

    sens = block_bootstrap_sensitivity(side="BUY", entry=150.0, atr=3.0, history_df=df, n_paths=40, horizon_bars=20, seed=7)
    assert set(sens["sensitivity"].keys()) == {"L_5", "L_10", "L_20", "L_40"}
    assert sens["sensitivity_band"]["selected_best_l"] is None
    assert sens["sensitivity_band"]["mean_r_band"][0] <= sens["sensitivity_band"]["mean_r_band"][1]


def test_trailing_vol_has_zero_future_lookahead() -> None:
    df = _synthetic_history(120, trend=0.0)
    df_shock = df.copy()
    # Inject massive future volatility only after bar 80
    for i in range(85, 120):
        df_shock.loc[i, "close"] = float(df_shock.loc[i - 1, "close"]) * (1.25 if i % 2 == 0 else 0.78)
        df_shock.loc[i, "high"] = float(df_shock.loc[i, "close"]) * 1.15
        df_shock.loc[i, "low"] = float(df_shock.loc[i, "close"]) * 0.85
    tpl_a, _ = extract_vol_standardized_templates(df.iloc[:80].copy(), vol_window=20, remove_drift=False)
    tpl_b, _ = extract_vol_standardized_templates(df_shock, vol_window=20, remove_drift=False)
    assert [t["sigma_t"] for t in tpl_a[:75]] == pytest.approx([t["sigma_t"] for t in tpl_b[:75]])


def test_brier_vs_null_baseline_bounds() -> None:
    assert brier_vs_null_baseline([1.0, 0.0], [1, 0]) == 0.0
    assert brier_vs_null_baseline([0.5, 0.5], [1, 0]) == 0.25
    with pytest.raises(ValueError):
        brier_vs_null_baseline([], [])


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
