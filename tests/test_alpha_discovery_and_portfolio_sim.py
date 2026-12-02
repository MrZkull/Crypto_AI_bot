"""Edge-case tests for Multi-Archetype Alpha Discovery & Non-Overlapping Portfolio Simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_archetypes import (
    ARCHETYPE_REGISTRY,
    add_archetype_auxiliary_columns,
    signal_funding_extreme_fade,
)
from deribit_alpha_engine import build_deribit_derivatives_features
from portfolio_risk_simulator import (
    evaluate_risk_sized_portfolio,
    generate_timestamp_purged_walk_forward_splits,
    simulate_non_overlapping_instrument_trades,
)


def _make_df(n: int = 120) -> pd.DataFrame:
    ts = np.arange(n, dtype=np.int64) * 3600_000 + 1_700_000_000_000
    close = 100.0 + np.cumsum(np.sin(np.linspace(0, 10, n)) * 1.5)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 1.0
    low = np.minimum(open_, close) - 1.0
    return pd.DataFrame({
        "instrument_name": "ETH_USDC-PERPETUAL",
        "timestamp_ms": ts,
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 200.0),
    })


def test_non_overlapping_simulator_suppresses_stacked_signals_until_exit_and_cooldown():
    df = build_deribit_derivatives_features(_make_df(60))
    # Fire BUY signal on EVERY bar -> non-overlapping simulator must jump past exit + cooldown
    all_ones = np.ones(len(df), dtype=int)
    trades = simulate_non_overlapping_instrument_trades(
        df, all_ones, horizon_bars=6, tp_atr_mult=10.0, sl_atr_mult=10.0, cooldown_bars=2,
    )
    assert len(trades) < 10
    for k in range(1, len(trades)):
        assert trades.loc[k, "entry_timestamp_ms"] > trades.loc[k - 1, "exit_timestamp_ms"]


def test_calendar_timestamp_purged_splits_have_zero_cross_coin_overlap():
    # 200 trades across multiple coins sharing timestamps
    entry_ts = np.repeat(np.arange(100, dtype=np.int64) * 3600_000, 2)
    exit_ts = entry_ts + 12 * 3600_000
    splits = generate_timestamp_purged_walk_forward_splits(
        entry_ts, exit_ts, n_splits=4, embargo_ms=6 * 3600_000,
    )
    assert len(splits) >= 3
    for sp in splits:
        max_train_exit = int(exit_ts[sp.train_indices].max())
        min_test_entry = int(entry_ts[sp.test_indices].min())
        assert max_train_exit + 6 * 3600_000 < min_test_entry


def test_portfolio_capacity_cap_respects_max_concurrent_positions():
    # 6 simultaneous trades with identical entry/exit timestamps; cap=2 -> 2 taken, 4 skipped
    df = pd.DataFrame({
        "instrument_name": [f"COIN{i}" for i in range(6)],
        "entry_timestamp_ms": [1000] * 6,
        "exit_timestamp_ms": [5000] * 6,
        "sl_dist_frac": [0.02] * 6,
        "cost_drag": [0.002] * 6,
        "net_ret": [0.04] * 6,
        "r_multiple": [1.8] * 6,
    })
    res = evaluate_risk_sized_portfolio(df, risk_per_trade=0.01, max_concurrent_positions=2)
    assert res["trades_taken"] == 2
    assert res["trades_skipped_capacity"] == 4


def test_all_four_archetypes_run_cleanly_and_funding_fade_fades_positive_crowding():
    df = build_deribit_derivatives_features(_make_df(120))
    df = add_archetype_auxiliary_columns(df)
    for name, fn in ARCHETYPE_REGISTRY.items():
        sigs = fn(df)
        assert sigs.shape == (len(df),)
        assert set(np.unique(sigs)).issubset({-1, 0, 1})

    # Inject explicit crowded long extreme -> FUNDING_EXTREME_FADE must emit -1 (SHORT)
    df.loc[80, "funding_zscore_72h"] = 3.0
    df.loc[80, "funding_8h"] = 0.0006
    df.loc[80, "rsi_14"] = 72.0
    df.loc[80, "bb_pos_20"] = 0.95
    df.loc[80, "atr_pct"] = 0.01
    df.loc[80, "is_zero_volume"] = 0
    assert signal_funding_extreme_fade(df)[80] == -1
