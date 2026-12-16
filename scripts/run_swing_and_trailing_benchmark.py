"""Batch 6 Bulk Swing & Trailing-Stop Benchmark on Deribit_Research_Archive_v1 (4h).

Tests 4 multi-day swing/trailing archetypes across Core-10 liquid perpetuals and
Full-26 perpetuals, reporting Combined / Long-Only / Short-Only attribution,
Calendar-Purged Walk-Forward fold stability, and formal Promotion Gate verdicts.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from alpha_archetypes import add_archetype_auxiliary_columns
from deribit_alpha_engine import build_deribit_derivatives_features
from feature_schema_registry import DERIBIT_DERIVATIVES_V1_FEATURES
from portfolio_risk_simulator import (
    evaluate_risk_sized_portfolio,
    generate_timestamp_purged_walk_forward_splits,
    run_calendar_purged_ev_meta_filter,
)
from strategy_promotion_gate import evaluate_strategy_promotion_gate
from trailing_exit_simulator import simulate_trailing_non_overlapping_trades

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

CORE_10_INSTRUMENTS = {
    "BTC_USDC-PERPETUAL",
    "ETH_USDC-PERPETUAL",
    "SOL_USDC-PERPETUAL",
    "XRP_USDC-PERPETUAL",
    "BNB_USDC-PERPETUAL",
    "LINK_USDC-PERPETUAL",
    "AVAX_USDC-PERPETUAL",
    "ADA_USDC-PERPETUAL",
    "LTC_USDC-PERPETUAL",
    "DOT_USDC-PERPETUAL",
}


def add_swing_columns(df: pd.DataFrame) -> pd.DataFrame:
    out_frames = []
    for _, grp in df.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").reset_index(drop=True).copy()
        h = g["high"].astype(float)
        l = g["low"].astype(float)
        c = g["close"].astype(float)
        g["donchian_high_40"] = h.rolling(40, min_periods=40).max().shift(1)
        g["donchian_low_40"] = l.rolling(40, min_periods=40).min().shift(1)
        g["ret_24_swing"] = c.pct_change(24).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        out_frames.append(g)
    full = pd.concat(out_frames, ignore_index=True)

    # BTC 200-EMA macro trend flag joined backward-only
    btc = full[full["instrument_name"] == "BTC_USDC-PERPETUAL"][["timestamp_ms", "price_vs_ema200"]].sort_values("timestamp_ms").drop_duplicates("timestamp_ms").rename(columns={"price_vs_ema200": "btc_vs_ema200"})
    full = full.sort_values("timestamp_ms").reset_index(drop=True)
    full = pd.merge_asof(full, btc, on="timestamp_ms", direction="backward")
    full["btc_vs_ema200"] = full["btc_vs_ema200"].fillna(0.0)

    full["cs_ret24_rank"] = full.groupby("timestamp_ms")["ret_24_swing"].rank(pct=True, method="average").fillna(0.5)
    return full


def sig_swing_donchian_trail(g: pd.DataFrame) -> np.ndarray:
    c = g["close"].to_numpy(dtype=float)
    dh = g["donchian_high_40"].to_numpy(dtype=float)
    dl = g["donchian_low_40"].to_numpy(dtype=float)
    p200 = g["price_vs_ema200"].to_numpy(dtype=float)
    btc200 = g["btc_vs_ema200"].to_numpy(dtype=float)
    fz = g["funding_zscore_72h"].to_numpy(dtype=float)
    zv = g["is_zero_volume"].to_numpy(dtype=int)
    valid = np.isfinite(dh) & np.isfinite(dl) & (zv == 0)
    long_c = valid & (c > dh) & (p200 > 0.0) & (btc200 > 0.0) & (fz < 2.2)
    short_c = valid & (c < dl) & (p200 < 0.0) & (btc200 < 0.0) & (fz > -2.2)
    return np.where(long_c, 1, np.where(short_c, -1, 0))


def sig_swing_pullback_trail(g: pd.DataFrame) -> np.ndarray:
    p50 = g["price_vs_ema50"].to_numpy(dtype=float)
    p200 = g["price_vs_ema200"].to_numpy(dtype=float)
    btc200 = g["btc_vs_ema200"].to_numpy(dtype=float)
    rsi = g["rsi_14"].to_numpy(dtype=float)
    bb = g["bb_pos_20"].to_numpy(dtype=float)
    fz = g["funding_zscore_72h"].to_numpy(dtype=float)
    zv = g["is_zero_volume"].to_numpy(dtype=int)
    valid = (zv == 0)
    long_c = valid & (p200 > 0.02) & (btc200 > 0.0) & (p50 <= 0.005) & (rsi <= 44.0) & (bb <= 0.30) & (fz < 1.8)
    short_c = valid & (p200 < -0.02) & (btc200 < 0.0) & (p50 >= -0.005) & (rsi >= 56.0) & (bb >= 0.70) & (fz > -1.8)
    return np.where(long_c, 1, np.where(short_c, -1, 0))


def sig_swing_funding_carry_reversion(g: pd.DataFrame) -> np.ndarray:
    fz = g["funding_zscore_72h"].to_numpy(dtype=float)
    f8 = g["funding_8h"].to_numpy(dtype=float)
    rsi = g["rsi_14"].to_numpy(dtype=float)
    bb = g["bb_pos_20"].to_numpy(dtype=float)
    zv = g["is_zero_volume"].to_numpy(dtype=int)
    valid = (zv == 0)
    short_c = valid & (fz >= 2.0) & (f8 >= 0.00025) & (rsi >= 64.0) & (bb >= 0.85)
    long_c = valid & (fz <= -2.0) & (f8 <= -0.00025) & (rsi <= 36.0) & (bb <= 0.15)
    return np.where(long_c, 1, np.where(short_c, -1, 0))


def sig_swing_cs_leader_trail(g: pd.DataFrame) -> np.ndarray:
    rk = g["cs_ret24_rank"].to_numpy(dtype=float)
    cnt = g["cs_active_count"].to_numpy(dtype=int)
    p200 = g["price_vs_ema200"].to_numpy(dtype=float)
    btc200 = g["btc_vs_ema200"].to_numpy(dtype=float)
    fz = g["funding_zscore_72h"].to_numpy(dtype=float)
    zv = g["is_zero_volume"].to_numpy(dtype=int)
    valid = (cnt >= 6) & (zv == 0)
    long_c = valid & (rk >= 0.85) & (p200 > 0.0) & (btc200 > 0.0) & (fz < 2.0)
    short_c = valid & (rk <= 0.15) & (p200 < 0.0) & (btc200 < 0.0) & (fz > -2.0)
    return np.where(long_c, 1, np.where(short_c, -1, 0))


SWING_SPECS = {
    "SWING_4H_DONCHIAN_TRAIL": (sig_swing_donchian_trail, dict(horizon_bars=48, sl_atr_mult=2.0, tp_atr_mult=None, breakeven_trigger_atr=1.5, trail_atr_mult=2.5)),
    "SWING_4H_PULLBACK_TRAIL": (sig_swing_pullback_trail, dict(horizon_bars=48, sl_atr_mult=2.0, tp_atr_mult=None, breakeven_trigger_atr=1.5, trail_atr_mult=2.5)),
    "SWING_4H_FUNDING_CARRY_REVERSION": (sig_swing_funding_carry_reversion, dict(horizon_bars=36, sl_atr_mult=2.0, tp_atr_mult=3.5, breakeven_trigger_atr=1.5, trail_atr_mult=2.0)),
    "SWING_4H_CS_LEADER_TRAIL": (sig_swing_cs_leader_trail, dict(horizon_bars=36, sl_atr_mult=2.0, tp_atr_mult=None, breakeven_trigger_atr=1.5, trail_atr_mult=2.5)),
}


def compute_calendar_fold_stability(trades_df: pd.DataFrame, *, embargo_ms: int) -> float:
    if trades_df.empty or len(trades_df) < 40:
        return 0.0
    df = trades_df.sort_values(["entry_timestamp_ms", "instrument_name"]).reset_index(drop=True)
    splits = generate_timestamp_purged_walk_forward_splits(
        df["entry_timestamp_ms"].to_numpy(dtype=np.int64),
        df["exit_timestamp_ms"].to_numpy(dtype=np.int64),
        n_splits=5, embargo_ms=embargo_ms,
    )
    if not splits:
        return 0.0
    pos = 0
    for sp in splits:
        fold_df = df.iloc[sp.test_indices]
        m = evaluate_risk_sized_portfolio(fold_df, risk_per_trade=0.01, max_concurrent_positions=4)
        if m["total_return_pct"] > 0.0:
            pos += 1
    return pos / float(len(splits))


def main() -> int:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candles = pd.read_parquet(
        ARCHIVE_PARQUET / "candles_4h.parquet",
        columns=["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"],
    )
    funding = pd.read_parquet(ARCHIVE_PARQUET / "funding_hourly.parquet")
    btc_df = candles[candles["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()

    feat_df = build_deribit_derivatives_features(candles, funding, btc_df)
    feat_df = add_archetype_auxiliary_columns(feat_df)
    feat_df = add_swing_columns(feat_df)

    all_groups = {
        str(inst): grp.sort_values("timestamp_ms").reset_index(drop=True)
        for inst, grp in feat_df.groupby("instrument_name", sort=False)
    }

    n_trials = len(SWING_SPECS) * 2 * 3  # 4 archetypes x 2 universes x (combined/long/meta)
    embargo_ms = 48 * 4 * 3600 * 1000
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": "4h",
        "cost_model_bps": 21.0,
        "risk_per_trade_pct": 1.0,
        "max_concurrent_positions": 4,
        "universes": {},
    }

    for univ_name, inst_filter in [("CORE_10_LIQUID", CORE_10_INSTRUMENTS), ("FULL_26_ALL", set(all_groups.keys()))]:
        univ_res = {}
        for name, (sig_fn, sim_kw) in SWING_SPECS.items():
            frames = []
            for inst, g in all_groups.items():
                if inst not in inst_filter:
                    continue
                sigs = sig_fn(g)
                if not sigs.any():
                    continue
                tr = simulate_trailing_non_overlapping_trades(
                    g, sigs, round_trip_cost_bps=21.0, bar_hours=4.0, cooldown_bars=1,
                    feature_cols=DERIBIT_DERIVATIVES_V1_FEATURES, **sim_kw,
                )
                if not tr.empty:
                    frames.append(tr)
            trades_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            comb = evaluate_risk_sized_portfolio(trades_df, n_trials=n_trials)
            long_only = evaluate_risk_sized_portfolio(trades_df[trades_df["side"] == 1] if not trades_df.empty else trades_df, n_trials=n_trials)
            short_only = evaluate_risk_sized_portfolio(trades_df[trades_df["side"] == -1] if not trades_df.empty else trades_df, n_trials=n_trials)
            meta_oos = run_calendar_purged_ev_meta_filter(
                trades_df, DERIBIT_DERIVATIVES_V1_FEATURES, n_splits=5, embargo_ms=embargo_ms, n_trials=n_trials,
            )
            fold_stab = compute_calendar_fold_stability(trades_df, embargo_ms=embargo_ms)
            gate = evaluate_strategy_promotion_gate(comb, positive_fold_fraction=fold_stab)
            univ_res[name] = {
                "combined_portfolio": comb,
                "long_only_portfolio": long_only,
                "short_only_portfolio": short_only,
                "calendar_purged_ev_meta_oos": meta_oos,
                "positive_fold_fraction": round(fold_stab, 4),
                "promotion_gate": {
                    "promoted": gate.promoted,
                    "verdict": gate.verdict,
                    "failed_checks": list(gate.failed_checks),
                },
            }
        report["universes"][univ_name] = univ_res

    out_path = OUT_DIR / f"CryptoBot_Deribit_SwingTrailing_Report_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SWING_TRAILING_REPORT: {out_path}")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
