"""Funding Z-score parity, fail-closed completeness, and basis drift tests for F09."""
from __future__ import annotations

import numpy as np
import pandas as pd

from deribit_alpha_engine import build_deribit_derivatives_features
from f09_mainnet_market_data import (
    FOUR_HOURS_MS,
    ONE_HOUR_MS,
    check_mainnet_testnet_basis_drift,
    normalize_deribit_funding_rows,
    validate_funding_completeness,
)


def _make_sample_candles(inst: str, n_bars: int = 80, start_ms: int = 1_790_000_000_000) -> pd.DataFrame:
    ts = np.arange(n_bars, dtype=np.int64) * FOUR_HOURS_MS + start_ms
    close = np.linspace(100.0, 120.0, n_bars)
    return pd.DataFrame({
        "instrument_name": [inst] * n_bars,
        "timestamp_ms": ts,
        "open": close * 0.999,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": np.full(n_bars, 500.0),
    })


def test_funding_zscore_live_fetch_matches_archive_exact_parity():
    """Z-score from live /public/get_funding_rate_history rows must match archive exactly."""
    inst = "ETH_USDC-PERPETUAL"
    start_ms = 1_790_000_000_000
    candles = _make_sample_candles(inst, n_bars=60, start_ms=start_ms)
    rng = np.random.default_rng(42)

    n_hours = 260
    hour_ts = np.arange(n_hours, dtype=np.int64) * ONE_HOUR_MS + start_ms
    i1 = rng.normal(1e-5, 3e-5, size=n_hours)
    i8 = i1 * 8.0 + rng.normal(0.0, 5e-6, size=n_hours)

    # Archive-shaped DataFrame
    archive_funding = pd.DataFrame({
        "instrument_name": [inst] * n_hours,
        "timestamp_ms": hour_ts,
        "interest_1h": i1,
        "interest_8h": i8,
    })

    # Live Deribit RPC-shaped payload
    live_rpc_rows = [
        {
            "timestamp": int(hour_ts[k]),
            "interest_1h": float(i1[k]),
            "interest_8h": float(i8[k]),
            "index_price": 2500.0,
            "prev_index_price": 2498.0,
        }
        for k in range(n_hours)
    ]
    live_funding = normalize_deribit_funding_rows(inst, live_rpc_rows)

    feat_archive = build_deribit_derivatives_features(candles, archive_funding, candles)
    feat_live = build_deribit_derivatives_features(candles, live_funding, candles)

    np.testing.assert_allclose(
        feat_live["funding_zscore_72h"].to_numpy(),
        feat_archive["funding_zscore_72h"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        feat_live["funding_sum_24h"].to_numpy(),
        feat_archive["funding_sum_24h"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_validate_funding_completeness_fails_closed_on_missing_short_and_stale():
    """Missing, <72h, or >2h stale funding must return HOLD, never silently default to 0.0."""
    bar_open_ms = 1_795_000_000_000
    # 1. Complete & fresh (80h ending at bar_open_ms)
    fresh_ts = np.arange(80, dtype=np.int64) * ONE_HOUR_MS + (bar_open_ms - 79 * ONE_HOUR_MS)
    # 2. Too short (40h)
    short_ts = np.arange(40, dtype=np.int64) * ONE_HOUR_MS + (bar_open_ms - 39 * ONE_HOUR_MS)
    # 3. Stale (80h ending 5h before bar_open_ms)
    stale_ts = np.arange(80, dtype=np.int64) * ONE_HOUR_MS + (bar_open_ms - 84 * ONE_HOUR_MS)

    funding_df = pd.concat([
        pd.DataFrame({"instrument_name": "BTC_USDC-PERPETUAL", "timestamp_ms": fresh_ts, "interest_1h": 1e-5, "interest_8h": 8e-5}),
        pd.DataFrame({"instrument_name": "ETH_USDC-PERPETUAL", "timestamp_ms": short_ts, "interest_1h": 1e-5, "interest_8h": 8e-5}),
        pd.DataFrame({"instrument_name": "SOL_USDC-PERPETUAL", "timestamp_ms": stale_ts, "interest_1h": 1e-5, "interest_8h": 8e-5}),
    ], ignore_index=True)

    valid, rej = validate_funding_completeness(
        funding_df,
        {
            "BTC_USDC-PERPETUAL": bar_open_ms,
            "ETH_USDC-PERPETUAL": bar_open_ms,
            "SOL_USDC-PERPETUAL": bar_open_ms,
            "XRP_USDC-PERPETUAL": bar_open_ms,
        },
        min_hours=72,
        max_staleness_hours=2,
    )
    assert valid == {"BTC_USDC-PERPETUAL"}
    assert rej["ETH_USDC-PERPETUAL"].startswith("HOLD_FUNDING_TOO_SHORT")
    assert rej["SOL_USDC-PERPETUAL"].startswith("HOLD_FUNDING_STALE")
    assert rej["XRP_USDC-PERPETUAL"] == "HOLD_FUNDING_MISSING"


def test_mainnet_testnet_basis_drift_gate():
    ok, drift, reason = check_mainnet_testnet_basis_drift(3000.0, 3010.0, max_drift_pct=0.015)
    assert ok is True and reason is None and drift < 0.005

    ok2, drift2, reason2 = check_mainnet_testnet_basis_drift(3000.0, 3120.0, max_drift_pct=0.015)
    assert ok2 is False and reason2 is not None and reason2.startswith("TESTNET_PRICE_DRIFT_EXCEEDED")
