"""Unit tests for Gate O, Gate E (Bayesian sequential), per-symbol cost table, and correlation overlay."""
from __future__ import annotations

import numpy as np
import pandas as pd

from f09_graduation_gates import (
    apply_mainnet_correlation_overlay,
    build_per_symbol_cost_table_bps,
    evaluate_gate_e_bayesian_sequential,
    evaluate_gate_o_operations,
)
from f09_paper_shadow import simulate_mainnet_paper_shadow


def test_gate_o_blocks_when_any_operational_check_fails():
    res_fail = evaluate_gate_o_operations({"x01_clean_days": 10, "f09_forward_days": 30})
    assert res_fail["passed"] is False
    assert "x01_clean_days_gte_14" in res_fail["missing"]

    res_ok = evaluate_gate_o_operations({
        "x01_clean_days": 14,
        "f09_forward_days": 28,
        "unprotected_positions": 0,
        "unreconciled_positions": 0,
        "slot_realization_pct": 99.4,
        "shadow_costs_within_budget": True,
        "kill_switch_drills_passed": True,
        "legal_and_tax_checks_done": True,
    })
    assert res_ok["passed"] is True
    assert res_ok["verdict"] == "UNLOCK_LOSS_CAPPED_CANARY"


def test_gate_e_bayesian_sequential_unlocks_tiers_with_positive_prospective_r():
    zero_res = evaluate_gate_e_bayesian_sequential([])
    assert zero_res["unlocked_tier"] == 0

    rng = np.random.default_rng(42)
    strong_r = rng.normal(0.35, 1.1, size=90)
    res = evaluate_gate_e_bayesian_sequential(strong_r)
    assert res["prospective_trades"] == 90
    assert res["prob_positive_expectancy"] > 0.90
    assert res["unlocked_tier"] >= 2


def test_per_symbol_cost_table_and_prospective_clock_filter():
    costs = build_per_symbol_cost_table_bps([
        {"instrument_name": "BTC_USDC-PERPETUAL", "spread_bps": 0.02, "depth_10bps_usdc": 980000},
        {"instrument_name": "ADA_USDC-PERPETUAL", "spread_bps": 8.19, "depth_10bps_usdc": 160000},
    ])
    assert costs["BTC_USDC-PERPETUAL"] < costs["ADA_USDC-PERPETUAL"]

    ts = np.arange(10, dtype=np.int64) * 14_400_000 + 1_790_000_000_000
    c4 = pd.DataFrame({
        "instrument_name": ["BTC_USDC-PERPETUAL"] * 10,
        "timestamp_ms": ts,
        "open": np.linspace(60000.0, 61000.0, 10),
        "high": np.linspace(60500.0, 61500.0, 10),
        "low": np.linspace(59500.0, 60500.0, 10),
        "close": np.linspace(60200.0, 61200.0, 10),
        "volume": np.full(10, 100.0),
    })
    sigs = [
        {"signal_key": f"s_{i}", "instrument_name": "BTC_USDC-PERPETUAL", "timestamp_ms": int(ts[i]), "side": "BUY", "stop_price": 55000.0}
        for i in range(6)
    ]
    # Prospective clock starts at bar 3 -> bars 0, 1, 2 excluded as pre-clock/in-sample
    out = simulate_mainnet_paper_shadow(c4, sigs, cost_bps_by_instrument=costs, prospective_clock_start_ms=int(ts[3]))
    assert out["trade_count"] == 3


def test_mainnet_correlation_overlay_enforces_cluster_cap_and_drawdown_halt():
    entries = [
        {"symbol": "BTC", "side": "BUY"},
        {"symbol": "ETH", "side": "BUY"},
        {"symbol": "SOL", "side": "BUY"},
    ]
    res = apply_mainnet_correlation_overlay(entries, open_positions=[], max_same_dir_cluster=2)
    assert res["halted"] is False
    assert len(res["approved_entries"]) == 2
    assert len(res["blocked_entries"]) == 1

    halted = apply_mainnet_correlation_overlay(entries, open_positions=[], current_daily_dd_pct=1.6)
    assert halted["halted"] is True
    assert halted["approved_entries"] == []
