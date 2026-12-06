"""Unit tests for Deribit 25-delta skew, IV term structure, and alt-data feature extraction."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from scripts.archive_alt_data import (
    black76_delta,
    extract_alt_data_features,
    summarize_options_chain,
)


def test_black76_delta_symmetry_and_atm():
    fwd = 100_000.0
    t = 7.0 / 365.0
    iv = 60.0
    # At-the-money forward call delta is slightly above 0.50 due to +0.5*sigma^2*t
    dc = black76_delta(fwd, fwd, t, iv, "call")
    dp = black76_delta(fwd, fwd, t, iv, "put")
    assert dc is not None and dp is not None
    assert 0.50 < dc < 0.53
    assert pytest.approx(dc - dp, abs=1e-9) == 1.0


def test_summarize_options_chain_extracts_skew_butterfly_and_term_slope():
    now_ms = int(datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    exp_7d = now_ms + 7 * 86_400_000
    exp_30d = now_ms + 30 * 86_400_000
    fwd = 100_000.0

    # Construct synthetic smiles where 7d IV > 30d IV (backwardation) and puts have higher IV than calls (negative RR25)
    instruments = []
    summaries = []
    for label, exp_ms, base_iv, put_premium in (("7D", exp_7d, 64.0, 5.0), ("30D", exp_30d, 56.0, 2.0)):
        for strike, opt_type, iv in (
            (88_000.0, "put", base_iv + put_premium + 1.5),
            (93_000.0, "put", base_iv + put_premium),
            (100_000.0, "put", base_iv),
            (100_000.0, "call", base_iv),
            (107_000.0, "call", base_iv - 1.0),
            (114_000.0, "call", base_iv + 0.5),
        ):
            name = f"BTC-{label}-{int(strike)}-{opt_type[0].upper()}"
            instruments.append(
                {
                    "instrument_name": name,
                    "strike": strike,
                    "expiration_timestamp": exp_ms,
                    "option_type": opt_type,
                    "is_active": True,
                }
            )
            summaries.append(
                {
                    "instrument_name": name,
                    "mark_iv": iv,
                    "underlying_price": fwd,
                    "open_interest": 250.0,
                }
            )

    res = summarize_options_chain(instruments, summaries, now_ms)
    assert res["status"] == "OK"
    assert res["bucket_7d"] is not None
    assert res["bucket_30d"] is not None
    # 7d ATM ~ 64, 30d ATM ~ 56 -> positive term slope (backwardation)
    assert res["iv_term_slope_7d_30d"] == pytest.approx(8.0, abs=0.5)
    # Puts richer than calls -> negative 25-delta risk reversal
    assert res["bucket_7d"]["rr25"] < -3.0
    assert res["bucket_30d"]["rr25"] < -1.0


def test_extract_alt_data_features_flattens_snapshot():
    snap = {
        "schema_version": "2.0.0",
        "sources": {
            "deribit_dvol": {"BTC": {"close": 58.2}, "ETH": {"close": 68.5}},
            "deribit_options_surface": {
                "BTC": {
                    "iv_term_slope_7d_30d": 4.2,
                    "bucket_7d": {"atm_iv": 61.0, "rr25": -3.5, "bf25": 2.1},
                    "bucket_30d": {"atm_iv": 56.8, "rr25": -1.8, "bf25": 1.6},
                }
            },
            "hyperliquid_perps": {"coins": {"BTC": {"funding": "0.00012", "open_interest": "12500.5"}}},
            "polymarket_crypto": {"markets": [{"volume24hr": 150000, "outcomePrices": ["0.78", "0.22"]}]},
            "polymarket_macro": {"markets": [{"volume24hr": 420000, "outcomePrices": ["0.65", "0.35"]}]},
        },
    }
    feats = extract_alt_data_features(snap)
    assert feats["btc_dvol"] == 58.2
    assert feats["btc_iv_term_slope_7d_30d"] == 4.2
    assert feats["btc_rr25_7d"] == -3.5
    assert feats["hl_btc_funding"] == pytest.approx(0.00012)
    assert feats["polymarket_macro_vlm24h"] == 420000.0
    assert feats["polymarket_macro_conviction"] == pytest.approx(0.30)
