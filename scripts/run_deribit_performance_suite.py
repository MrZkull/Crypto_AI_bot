"""End-to-end offline performance benchmark on Deribit_Research_Archive_v1.

Evaluates 1h and 4h horizons across liquid Deribit USDC perpetuals using:
  - Strictly causal derivatives features + schema validation (P-A5)
  - Conservative triple-barrier meta-labeling (SL wins ties, t+1 open entry)
  - Purged Walk-Forward & Purged CPCV (fold-isolated regime & Logistic meta-model)
  - Deflated Sharpe Ratio (DSR) and Cost-to-ATR% threshold sweep
  - Post-Only Maker vs. Taker adverse-selection shadow simulation
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from deribit_alpha_engine import (
    FoldIsolatedRegimeModel,
    apply_cost_adjusted_triple_barrier,
    build_deribit_derivatives_features,
    generate_baseline_directional_signals,
)
from feature_schema_registry import DERIBIT_DERIVATIVES_V1_FEATURES, get_schema_contract, validate_feature_frame
from maker_shadow_simulator import simulate_post_only_vs_taker
from purged_cpcv_validator import (
    compute_performance_metrics,
    generate_purged_cpcv_splits,
    generate_purged_walk_forward_splits,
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
BENCHMARK_INSTRUMENTS = [
    "BTC_USDC-PERPETUAL",
    "ETH_USDC-PERPETUAL",
    "SOL_USDC-PERPETUAL",
    "XRP_USDC-PERPETUAL",
    "LINK_USDC-PERPETUAL",
    "AVAX_USDC-PERPETUAL",
]


def evaluate_timeframe(tf: str, *, bar_hours: float, horizon_bars: int, cost_bps: float) -> dict:
    candles_path = ARCHIVE_PARQUET / f"candles_{tf}.parquet"
    funding_path = ARCHIVE_PARQUET / "funding_hourly.parquet"
    candles = pd.read_parquet(
        candles_path,
        columns=["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"],
    )
    candles = candles[candles["instrument_name"].isin(BENCHMARK_INSTRUMENTS)].copy()
    funding = pd.read_parquet(funding_path)
    funding = funding[funding["instrument_name"].isin(BENCHMARK_INSTRUMENTS)].copy()
    btc_df = candles[candles["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()

    feat_df = build_deribit_derivatives_features(candles, funding, btc_df)
    contract = get_schema_contract("DERIBIT_DERIVATIVES_V1")
    schema_check = validate_feature_frame(feat_df, contract, check_tail_rows=10)

    # Sort globally by timestamp_ms for strictly chronological purging/embargoing
    feat_df = feat_df.sort_values(["timestamp_ms", "instrument_name"]).reset_index(drop=True)
    # Build signals & labels per instrument to preserve contiguous bar indexing
    all_trades = []
    maker_agg = {"total_signals": 0, "maker_filled_count": 0, "maker_unfilled_count": 0}
    maker_weighted_gap = 0.0
    maker_weighted_taker_all = 0.0
    maker_weighted_filled = 0.0

    for inst, grp in feat_df.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").reset_index(drop=True)
        sigs = generate_baseline_directional_signals(g)
        tb = apply_cost_adjusted_triple_barrier(
            g, sigs, horizon_bars=horizon_bars, tp_atr_mult=2.5, sl_atr_mult=1.25,
            round_trip_cost_bps=cost_bps, bar_hours=bar_hours,
        )
        if not tb.empty:
            # Attach exact causal feature row for meta-labeling
            f_slice = g.iloc[tb["signal_idx"].to_numpy()][list(DERIBIT_DERIVATIVES_V1_FEATURES)].reset_index(drop=True)
            tb = pd.concat([tb.reset_index(drop=True), f_slice], axis=1)
            all_trades.append(tb)

        ms = simulate_post_only_vs_taker(
            g, sigs, wait_bars=2, horizon_bars=horizon_bars,
            tp_atr_mult=2.5, sl_atr_mult=1.25, bar_hours=bar_hours,
        )
        n_sig = ms["total_signals"]
        if n_sig > 0:
            maker_agg["total_signals"] += n_sig
            maker_agg["maker_filled_count"] += ms["maker_filled_count"]
            maker_agg["maker_unfilled_count"] += ms["maker_unfilled_count"]
            maker_weighted_gap += ms["adverse_selection_gap_bps"] * n_sig
            maker_weighted_taker_all += ms["taker_all_expectancy_bps"] * n_sig
            maker_weighted_filled += ms["maker_filled_expectancy_bps"] * ms["maker_filled_count"]

    trades_df = pd.concat(all_trades, ignore_index=True).sort_values("timestamp_ms").reset_index(drop=True)

    # 1. Baseline (unfiltered) performance
    baseline_metrics = compute_performance_metrics(trades_df["net_ret"].to_numpy(), n_trials=4)

    # 2. Cost-to-ATR% gate sweep (on realized trades)
    cost_gate_sweep = {}
    for max_ratio in (0.15, 0.20, 0.25, 1.00):
        atr_bps = trades_df["atr_pct"].to_numpy() * 10000.0
        keep = (cost_bps / np.where(atr_bps > 0, atr_bps, 1e-9)) <= max_ratio
        label = f"max_ratio_{int(max_ratio * 100)}pct"
        m = compute_performance_metrics(trades_df.loc[keep, "net_ret"].to_numpy(), n_trials=4)
        m["pass_rate_pct"] = round(float(np.mean(keep) * 100.0), 2)
        cost_gate_sweep[label] = m

    # 3. Purged Walk-Forward & Purged CPCV Meta-Labeling (fold-isolated regime + LogisticRegression)
    X = trades_df[list(DERIBIT_DERIVATIVES_V1_FEATURES)].to_numpy(dtype=float)
    y = trades_df["meta_label"].to_numpy(dtype=int)
    rets = trades_df["net_ret"].to_numpy(dtype=float)

    wf_splits = generate_purged_walk_forward_splits(len(trades_df), n_splits=5, purge_bars=horizon_bars, embargo_bars=6)
    wf_oos_rets = []
    for sp in wf_splits:
        if len(np.unique(y[sp.train_indices])) < 2:
            continue
        reg = FoldIsolatedRegimeModel().fit(trades_df.iloc[sp.train_indices])
        test_reg = reg.predict(trades_df.iloc[sp.test_indices]).to_numpy()
        clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.2, max_iter=300))])
        clf.fit(X[sp.train_indices], y[sp.train_indices])
        probs = clf.predict_proba(X[sp.test_indices])[:, 1]
        take = (probs >= 0.52) & (test_reg != "EXTREME_WHIPSAW")
        wf_oos_rets.extend(rets[sp.test_indices][take].tolist())

    cpcv_splits = generate_purged_cpcv_splits(len(trades_df), n_groups=6, k_test_groups=2, purge_bars=horizon_bars, embargo_bars=6)
    cpcv_fold_expectancies = []
    for sp in cpcv_splits:
        if len(np.unique(y[sp.train_indices])) < 2:
            continue
        clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=0.2, max_iter=300))])
        clf.fit(X[sp.train_indices], y[sp.train_indices])
        probs = clf.predict_proba(X[sp.test_indices])[:, 1]
        sel = rets[sp.test_indices][probs >= 0.52]
        if sel.size > 0:
            cpcv_fold_expectancies.append(float(np.mean(sel) * 10000.0))

    tot_sig = max(1, maker_agg["total_signals"])
    tot_fill = max(1, maker_agg["maker_filled_count"])
    maker_summary = {
        "total_signals": maker_agg["total_signals"],
        "maker_fill_rate_pct": round((maker_agg["maker_filled_count"] / float(tot_sig)) * 100.0, 2),
        "taker_all_expectancy_bps": round(maker_weighted_taker_all / float(tot_sig), 2),
        "maker_filled_expectancy_bps": round(maker_weighted_filled / float(tot_fill), 2),
        "weighted_adverse_selection_gap_bps": round(maker_weighted_gap / float(tot_sig), 2),
    }

    return {
        "timeframe": tf,
        "instruments_count": len(BENCHMARK_INSTRUMENTS),
        "schema_validation": schema_check,
        "baseline_unfiltered": baseline_metrics,
        "cost_gate_sweep": cost_gate_sweep,
        "purged_walk_forward_meta_oos": compute_performance_metrics(wf_oos_rets, n_trials=12),
        "purged_cpcv_summary": {
            "splits_evaluated": len(cpcv_fold_expectancies),
            "median_oos_expectancy_bps": round(float(np.median(cpcv_fold_expectancies)), 2) if cpcv_fold_expectancies else 0.0,
            "positive_fold_fraction": round(float(np.mean(np.asarray(cpcv_fold_expectancies) > 0.0)), 4) if cpcv_fold_expectancies else 0.0,
        },
        "maker_vs_taker_shadow": maker_summary,
    }


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(ARCHIVE_PARQUET),
        "cost_model_bps": 21.0,
        "horizons": {
            "1h": evaluate_timeframe("1h", bar_hours=1.0, horizon_bars=12, cost_bps=21.0),
            "4h": evaluate_timeframe("4h", bar_hours=4.0, horizon_bars=8, cost_bps=21.0),
        },
    }
    out_path = OUT_DIR / f"CryptoBot_Deribit_PerfSuite_Report_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"PERF_SUITE_REPORT: {out_path}")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
