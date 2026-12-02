"""Edge-case tests for Trailing-Stop Simulator (zero intra-bar lookahead) & Promotion Gate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategy_promotion_gate import evaluate_strategy_promotion_gate
from trailing_exit_simulator import simulate_trailing_non_overlapping_trades


def test_trailing_stop_never_uses_same_bar_high_to_protect_same_bar_low():
    # Bar 0: signal BUY, atr=2.0
    # Bar 1: entry at open=100, initial SL = 100 - 2*2 = 96.
    # Bar 1 spikes high=106 (would trigger BE at +1.5 ATR=103) AND crashes low=95 on the SAME bar.
    # Zero intra-bar lookahead requires initial SL=96 to trigger (NOT break-even)!
    df = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 3,
        "timestamp_ms": [1000, 2000, 3000],
        "open": [100.0, 100.0, 100.0],
        "high": [100.0, 106.0, 100.0],
        "low": [100.0, 95.0, 100.0],
        "close": [100.0, 97.0, 100.0],
        "atr": [2.0, 2.0, 2.0],
        "atr_pct": [0.02, 0.02, 0.02],
        "funding_1h": [0.0, 0.0, 0.0],
    })
    sigs = np.array([1, 0, 0])
    out = simulate_trailing_non_overlapping_trades(
        df, sigs, horizon_bars=5, sl_atr_mult=2.0, breakeven_trigger_atr=1.5, trail_atr_mult=2.0, round_trip_cost_bps=20.0,
    )
    assert len(out) == 1
    assert out.loc[0, "exit_reason"] == "SL"
    assert out.loc[0, "net_ret"] < -0.04


def test_trailing_stop_ratchets_monotonically_on_subsequent_bars_and_locks_profit():
    # Bar 1: entry=100, rises cleanly to high=110 (low=99 > SL=96) -> arms BE & trail=110-4=106 for bar 2+
    # Bar 2: dips to low=105 -> stops out at trailed 106 for a locked-in profit!
    df = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 4,
        "timestamp_ms": [1000, 2000, 3000, 4000],
        "open": [100.0, 100.0, 109.0, 105.0],
        "high": [100.0, 110.0, 109.5, 106.0],
        "low": [100.0, 99.0, 105.0, 104.0],
        "close": [100.0, 109.0, 105.5, 105.0],
        "atr": [2.0, 2.0, 2.0, 2.0],
        "atr_pct": [0.02, 0.02, 0.02, 0.02],
        "funding_1h": [0.0, 0.0, 0.0, 0.0],
    })
    sigs = np.array([1, 0, 0, 0])
    out = simulate_trailing_non_overlapping_trades(
        df, sigs, horizon_bars=5, sl_atr_mult=2.0, breakeven_trigger_atr=1.5, trail_atr_mult=2.0, round_trip_cost_bps=20.0,
    )
    assert len(out) == 1
    assert out.loc[0, "exit_reason"] == "TRAIL_OR_BE_SL"
    assert out.loc[0, "net_ret"] > 0.05  # ~+6% gross - 0.2% cost = +5.8%


def test_promotion_gate_enforces_all_thresholds_fail_closed():
    weak = evaluate_strategy_promotion_gate(
        {"trades_taken": 377, "profit_factor": 1.05, "sharpe_annualized": 0.26, "deflated_sharpe_ratio": 0.08, "max_drawdown_pct": 11.3},
        positive_fold_fraction=0.60,
    )
    assert weak.promoted is False
    assert any("LOW_PROFIT_FACTOR" in c for c in weak.failed_checks)
    assert any("LOW_SHARPE" in c for c in weak.failed_checks)
    assert any("LOW_DSR" in c for c in weak.failed_checks)

    strong = evaluate_strategy_promotion_gate(
        {"trades_taken": 140, "profit_factor": 1.32, "sharpe_annualized": 1.25, "deflated_sharpe_ratio": 0.78, "max_drawdown_pct": 14.5},
        positive_fold_fraction=0.80,
    )
    assert strong.promoted is True
    assert strong.verdict == "PROMOTE_TO_STAGE7D_SHADOW"
