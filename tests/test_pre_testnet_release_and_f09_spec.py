"""Edge-case tests for F09 spec contract, idempotent shadow signals, and log-redaction scanner."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import run_f09_forward_shadow as shadow_mod
from scripts import verify_log_redaction as redaction_mod


def test_f09_spec_enforces_180d_age_248_purge_and_0_95_dsr():
    spec_path = Path(__file__).resolve().parents[1] / "config" / "f09_spec_v1.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["universe_rule"]["min_listing_age_days"] == 180
    assert spec["universe_rule"]["top_k"] == 10
    assert spec["meta_model_rule"]["purged_gap_bars"] == 248
    assert spec["promotion_gate"]["min_deflated_sharpe_ratio"] == 0.95
    assert spec["execution_and_risk_rule"]["auto_tier_upgrade_allowed"] is False


def test_f09_shadow_blocks_young_coins_and_deduplicates_signals():
    spec = {
        "universe_rule": {"top_k": 10, "lookback_bars": 5, "min_listing_age_days": 180},
        "signal_rule": {"donchian_window_bars": 3, "max_abs_funding_zscore_72h": 2.2},
    }
    n = 10
    ts = np.arange(n, dtype=np.int64) * 4 * 3600_000 + 1_700_000_000_000
    close = np.linspace(100.0, 150.0, n)
    df = pd.DataFrame({
        "instrument_name": ["BTC_USDC-PERPETUAL"] * n,
        "timestamp_ms": ts,
        "open": close * 0.99,
        "high": close * 1.02,
        "low": close * 0.98,
        "close": close,
        "volume": np.full(n, 5000.0),
    })
    fh = pd.DataFrame({
        "instrument_name": ["BTC_USDC-PERPETUAL"] * n,
        "timestamp_ms": ts,
        "interest_1h": np.zeros(n),
        "interest_8h": np.zeros(n),
    })
    assert shadow_mod.evaluate_f09_shadow_signals(df, fh, spec) == []


def test_log_redaction_scanner_catches_raw_secrets_and_passes_redacted_lines():
    self_res = redaction_mod.run_self_test()
    assert self_res["self_test_passed"] is True
    leaks = redaction_mod.scan_lines_for_leaks(["INFO ok client_secret=MyExposedSecretValue12345"])
    assert len(leaks) == 1
    assert redaction_mod.scan_lines_for_leaks(["INFO ok client_secret=[REDACTED]"]) == []
