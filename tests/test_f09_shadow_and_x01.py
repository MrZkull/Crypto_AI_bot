"""Tests for Mainnet paper shadow simulator, X01 exercise planner, and RWA filter."""
from __future__ import annotations

import numpy as np
import pandas as pd

from f09_paper_shadow import compute_probabilistic_sharpe_ratio, simulate_mainnet_paper_shadow
from scripts.run_x01_testnet_exercise import plan_x01_exercise_actions
from scripts.screen_mainnet_coins import _is_rwa_or_non_crypto


def test_paper_shadow_insufficient_evidence_under_80_trades():
    ts = np.arange(20, dtype=np.int64) * 14_400_000 + 1_790_000_000_000
    c4 = pd.DataFrame({
        "instrument_name": ["BTC_USDC-PERPETUAL"] * 20,
        "timestamp_ms": ts,
        "open": np.linspace(60000.0, 62000.0, 20),
        "high": np.linspace(60500.0, 62500.0, 20),
        "low": np.linspace(59500.0, 61500.0, 20),
        "close": np.linspace(60200.0, 62200.0, 20),
        "volume": np.full(20, 100.0),
    })
    sigs = [
        {"signal_key": f"s_{i}", "instrument_name": "BTC_USDC-PERPETUAL", "timestamp_ms": int(ts[i]), "side": "BUY", "stop_price": 55000.0}
        for i in range(5)
    ]
    res = simulate_mainnet_paper_shadow(c4, sigs, cost_bps=21.0, min_trades_for_gate=80)
    assert res["trade_count"] == 4
    assert res["promotion_verdict"] == "INSUFFICIENT_EVIDENCE"
    assert 0.0 <= res["psr"] <= 1.0


def test_psr_monotonic_with_positive_edge():
    rng = np.random.default_rng(7)
    pos_rets = rng.normal(0.004, 0.01, size=120)
    neg_rets = rng.normal(-0.004, 0.01, size=120)
    assert compute_probabilistic_sharpe_ratio(pos_rets) > compute_probabilistic_sharpe_ratio(neg_rets)


def test_x01_planner_respects_prefix_and_caps():
    actions = plan_x01_exercise_actions(seed=123, cycle_index=2, open_positions_count=0)
    assert len(actions) == 1
    assert actions[0]["client_order_id"].startswith("x01_")
    assert 0.3 <= actions[0]["stop_atr_mult"] <= 1.0
    assert 0.5 <= actions[0]["tp_atr_mult"] <= 2.0
    assert plan_x01_exercise_actions(seed=123, cycle_index=2, open_positions_count=6) == []


def test_rwa_filter_blocks_rwa_and_allows_crypto():
    assert _is_rwa_or_non_crypto({"underlying_type": "crypto", "product_group": "TIER_2"}) is False
    assert _is_rwa_or_non_crypto({"underlying_type": "equity", "product_group": "RWA"}) is True
