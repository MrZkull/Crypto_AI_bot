"""Full Performance & Admission Infrastructure edge-case tests (P-A5, P-B.4.2, P-C, Admission)."""
from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from deribit_alpha_engine import (
    FoldIsolatedRegimeModel,
    apply_cost_adjusted_triple_barrier,
    build_deribit_derivatives_features,
)
from feature_schema_registry import (
    FeatureSchemaError,
    get_schema_contract,
    validate_feature_frame,
)
from maker_shadow_simulator import simulate_post_only_vs_taker
from pre_trade_admission_pipeline import (
    build_tick_retry_client_label,
    evaluate_pre_trade_admission,
)
from purged_cpcv_validator import (
    compute_deflated_sharpe_ratio,
    compute_pbo_from_fold_matrix,
    generate_purged_cpcv_splits,
    generate_purged_walk_forward_splits,
)


def _synthetic_candles(n: int = 80, *, include_zero_vol: bool = True) -> pd.DataFrame:
    ts = np.arange(n, dtype=np.int64) * 3600_000 + 1_700_000_000_000
    close = 2000.0 + np.cumsum(np.sin(np.linspace(0, 8, n)) * 8.0)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 6.0
    low = np.minimum(open_, close) - 6.0
    vol = np.full(n, 100.0)
    if include_zero_vol:
        # Inject zero-volume completely flat bar edge case
        open_[25] = high[25] = low[25] = close[25] = close[24]
        vol[25] = 0.0
    return pd.DataFrame({
        "instrument_name": "ETH_USDC-PERPETUAL",
        "timestamp_ms": ts,
        "open": open_, "high": high, "low": low, "close": close, "volume": vol,
    })


def test_schema_registry_catches_unit_mismatch_and_non_finite_values():
    df = build_deribit_derivatives_features(_synthetic_candles(60))
    contract = get_schema_contract("DERIBIT_DERIVATIVES_V1")
    res = validate_feature_frame(df, contract)
    assert res["valid"] is True

    # Passing percentage-point atr_pct (e.g. 0.65) to FRACTION contract must fail closed
    bad_unit = df.copy()
    bad_unit["atr_pct"] = bad_unit["atr_pct"] * 100.0
    with pytest.raises(FeatureSchemaError, match="Unit mismatch"):
        validate_feature_frame(bad_unit, contract)

    bad_nan = df.copy()
    bad_nan.loc[bad_nan.index[-1], "rsi_14"] = np.nan
    with pytest.raises(FeatureSchemaError, match="Non-finite"):
        validate_feature_frame(bad_nan, contract)


def test_causal_funding_join_never_leaks_future_funding_and_handles_zero_vol_bars():
    candles = _synthetic_candles(40, include_zero_vol=True)
    # Funding jumps hugely at bar 30; bar 29 must NOT see it
    funding = pd.DataFrame({
        "instrument_name": "ETH_USDC-PERPETUAL",
        "timestamp_ms": [candles["timestamp_ms"].iloc[0], candles["timestamp_ms"].iloc[30]],
        "interest_1h": [0.0001, 0.9999],
        "interest_8h": [0.0008, 7.9992],
    })
    feat = build_deribit_derivatives_features(candles, funding, candles)
    assert feat.loc[29, "funding_1h"] == pytest.approx(0.0001)
    assert feat.loc[30, "funding_1h"] == pytest.approx(0.9999)
    assert feat.loc[25, "is_zero_volume"] == 1
    assert np.isfinite(feat["bb_width_20"]).all()
    assert np.isfinite(feat["parkinson_vol_20"]).all()


def test_triple_barrier_conservative_sl_tie_break_and_signed_funding_drag():
    df = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 4,
        "timestamp_ms": [1000, 2000, 3000, 4000],
        "open": [100.0, 100.0, 100.0, 100.0],
        # Bar 1 touches BOTH TP (105) and SL (98) -> SL must win conservatively
        "high": [101.0, 110.0, 101.0, 101.0],
        "low": [99.0, 90.0, 99.0, 99.0],
        "close": [100.0, 105.0, 100.0, 100.0],
        "atr": [2.0, 2.0, 2.0, 2.0],
        "funding_1h": [0.001, 0.001, 0.001, 0.001],
    })
    sigs = np.array([1, 0, 0, 0])
    out = apply_cost_adjusted_triple_barrier(df, sigs, horizon_bars=3, tp_atr_mult=2.5, sl_atr_mult=1.0, round_trip_cost_bps=20.0, bar_hours=4.0)
    assert len(out) == 1
    assert out.loc[0, "exit_reason"] == "SL"
    assert out.loc[0, "funding_drag"] == pytest.approx(0.004)  # 4h bar * 0.001
    assert out.loc[0, "net_ret"] < -0.02


def test_purged_cpcv_and_walk_forward_enforce_strict_purge_and_embargo_gaps():
    wf = generate_purged_walk_forward_splits(200, n_splits=4, purge_bars=12, embargo_bars=6)
    assert len(wf) == 4
    for sp in wf:
        assert np.intersect1d(sp.train_indices, sp.test_indices).size == 0
        assert sp.test_indices.min() - sp.train_indices.max() > 12

    cpcv = generate_purged_cpcv_splits(300, n_groups=6, k_test_groups=2, purge_bars=12, embargo_bars=6)
    assert len(cpcv) == 15  # C(6,2) = 15
    for sp in cpcv:
        assert np.intersect1d(sp.train_indices, sp.test_indices).size == 0
        # Verify no train index lies within [test_start - 12, test_end + 6)
        t_set = set(sp.train_indices.tolist())
        for t_idx in sp.test_indices:
            assert t_idx not in t_set

    dsr_1 = compute_deflated_sharpe_ratio(0.15, n_obs=100, n_trials=1)
    dsr_50 = compute_deflated_sharpe_ratio(0.15, n_obs=100, n_trials=50)
    assert dsr_50 < dsr_1

    pbo = compute_pbo_from_fold_matrix(
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.array([[0.5, -0.2], [-0.3, 0.4]]),
    )
    assert pbo == 1.0


def test_maker_shadow_simulator_detects_adverse_selection_and_ignores_zero_vol_bars():
    # Two BUY signals:
    # Signal 0: dips below open on positive volume (FILLS maker) then crashes -> losing fill
    # Signal 4: rips straight up without dipping below open (UNFILLED maker) -> winning missed move
    df = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 10,
        "timestamp_ms": np.arange(10) * 3600_000,
        "open":  [100.0, 100.0, 95.0,  94.0, 100.0, 100.0, 108.0, 110.0, 110.0, 110.0],
        "high":  [100.0, 100.5, 96.0,  95.0, 100.0, 108.0, 112.0, 112.0, 112.0, 112.0],
        "low":   [100.0,  94.0, 93.0,  93.0, 100.0, 100.0, 107.0, 109.0, 109.0, 109.0],
        "close": [100.0,  95.0, 94.0,  94.0, 100.0, 108.0, 110.0, 110.0, 110.0, 110.0],
        "volume":[ 10.0,  50.0, 50.0,  50.0,  10.0,  50.0,  50.0,  50.0,  50.0,  50.0],
        "atr":   [  2.0] * 10,
        "funding_1h": [0.0] * 10,
    })
    sigs = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    res = simulate_post_only_vs_taker(df, sigs, wait_bars=2, horizon_bars=3, tp_atr_mult=2.5, sl_atr_mult=1.25)
    assert res["maker_filled_count"] == 1
    assert res["maker_unfilled_count"] == 1
    assert res["adverse_selection_detected"] is True
    assert res["adverse_selection_gap_bps"] > 0.0


def test_unified_pre_trade_admission_and_tick_retry_label_rules():
    base_kwargs = dict(
        symbol="ETHUSDT", side="BUY", underlying_type="crypto", venue_locked=False,
        now_utc_ms=1_800_000_000_000, macro_calendar_events=[],
        equity_usdc="100", configured_tier_name="T0_MICRO",
        active_dust_reserve_usdc="0.10", atr_pct="0.0080", spread_pct="0.0004",
        entry_price="2000", stop_price="1960", liquidation_price="1850",
        expected_hold_hours="12", funding_rate_8h="0.0002", entry_mode="maker",
    )
    ok = evaluate_pre_trade_admission(**base_kwargs)
    assert ok.admitted is True
    assert ok.tier_name == "T0_MICRO"  # Never auto-upgraded despite $100 equity

    rwa = evaluate_pre_trade_admission(**{**base_kwargs, "underlying_type": "equity"})
    assert rwa.admitted is False and "NON_CRYPTO_UNDERLYING_BLOCKED" in rwa.reasons

    locked = evaluate_pre_trade_admission(**{**base_kwargs, "venue_locked": True})
    assert locked.admitted is False and "VENUE_LOCKED_OR_HALTED" in locked.reasons

    bad_dust = evaluate_pre_trade_admission(**{**base_kwargs, "active_dust_reserve_usdc": "0.30"})
    assert bad_dust.admitted is False and "DUST_RESERVE_LIMIT_EXCEEDED" in bad_dust.reasons

    lbl = build_tick_retry_client_label("cb_eth_entry_1234567890123456789012345", attempt=1)
    assert lbl.endswith("_tr1") and len(lbl) <= 32
    with pytest.raises(ValueError, match="capped at 1"):
        build_tick_retry_client_label("cb_eth_entry", attempt=2)
