"""Full 26-instrument, 4-year Deribit Alpha Discovery Suite (1h & 4h).

Evaluates 4 distinct, non-overlapping alpha archetypes under realistic 1%-risk
portfolio sizing, 21 bps taker cost, strict calendar-timestamp purged walk-forward
EV meta-labeling, and Deflated Sharpe Ratio (DSR) corrected for multiple testing.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from alpha_archetypes import ARCHETYPE_REGISTRY, add_archetype_auxiliary_columns
from deribit_alpha_engine import build_deribit_derivatives_features
from feature_schema_registry import DERIBIT_DERIVATIVES_V1_FEATURES
from portfolio_risk_simulator import (
    evaluate_risk_sized_portfolio,
    run_calendar_purged_ev_meta_filter,
    simulate_non_overlapping_instrument_trades,
)

_env_arch = (os.getenv("DERIBIT_ARCHIVE_PARQUET_DIR") or os.getenv("F09_ARCHIVE_PARQUET_DIR") or "").strip()
ARCHIVE_PARQUET = next(
    (
        p
        for p in (
            Path(_env_arch) if _env_arch else None,
            REPO / "data" / "archive_parquet",
            REPO / "research_outputs" / "parquet",
            Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Deribit_Research_Archive_v1\parquet"),
        )
        if p is not None and p.exists()
    ),
    REPO / "data" / "archive_parquet",
)
OUT_DIR = Path(os.getenv("RESEARCH_OUTPUT_DIR", "").strip() or (REPO / "artifacts" / "research_outputs"))


def run_horizon(tf: str, *, bar_hours: float, horizon_bars: int, cost_bps: float) -> dict:
    candles = pd.read_parquet(
        ARCHIVE_PARQUET / f"candles_{tf}.parquet",
        columns=["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"],
    )
    funding = pd.read_parquet(ARCHIVE_PARQUET / "funding_hourly.parquet")
    btc_df = candles[candles["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()

    feat_df = build_deribit_derivatives_features(candles, funding, btc_df)
    feat_df = add_archetype_auxiliary_columns(feat_df)

    # Pre-group by instrument once for speed
    inst_groups = [
        grp.sort_values("timestamp_ms").reset_index(drop=True)
        for _, grp in feat_df.groupby("instrument_name", sort=False)
    ]

    n_trials_total = len(ARCHETYPE_REGISTRY) * 2 * 2  # 4 archetypes x 2 horizons x (raw + meta)
    embargo_ms = int(horizon_bars * bar_hours * 3600 * 1000)
    results = {}

    for arch_name, sig_fn in ARCHETYPE_REGISTRY.items():
        all_trades = []
        for g in inst_groups:
            sigs = sig_fn(g)
            if not sigs.any():
                continue
            tr = simulate_non_overlapping_instrument_trades(
                g, sigs,
                horizon_bars=horizon_bars, tp_atr_mult=2.5, sl_atr_mult=1.25,
                round_trip_cost_bps=cost_bps, bar_hours=bar_hours, cooldown_bars=1,
                feature_cols=DERIBIT_DERIVATIVES_V1_FEATURES,
            )
            if not tr.empty:
                all_trades.append(tr)

        trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
        raw_port = evaluate_risk_sized_portfolio(trades_df, n_trials=n_trials_total)
        meta_wf = run_calendar_purged_ev_meta_filter(
            trades_df, DERIBIT_DERIVATIVES_V1_FEATURES,
            n_splits=5, embargo_ms=embargo_ms, n_trials=n_trials_total,
        )
        results[arch_name] = {
            "raw_non_overlapping_portfolio": raw_port,
            "calendar_purged_ev_meta_oos": meta_wf,
        }

    return {
        "timeframe": tf,
        "instruments_scanned": len(inst_groups),
        "total_bars": len(feat_df),
        "archetypes": results,
    }


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "cost_model_bps": 21.0,
        "risk_per_trade_pct": 1.0,
        "max_concurrent_positions": 4,
        "horizons": {
            "1h": run_horizon("1h", bar_hours=1.0, horizon_bars=12, cost_bps=21.0),
            "4h": run_horizon("4h", bar_hours=4.0, horizon_bars=8, cost_bps=21.0),
        },
    }
    out_path = OUT_DIR / f"CryptoBot_Deribit_AlphaDiscovery_Report_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"ALPHA_DISCOVERY_REPORT: {out_path}")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
