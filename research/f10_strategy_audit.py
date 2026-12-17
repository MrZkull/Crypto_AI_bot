#!/usr/bin/env python3
"""
research/f10_strategy_audit.py — Reproducible Multi-Horizon Donchian Audit for F10 Proposal.

Evaluates 10 variants (4H and 1D, single-horizon and multi-horizon ensembles, aligned vs
0.5x counter-BTC, 3x ATR trailing vs vote exit) over:
  1. Full 3.65-year verified local parquet archive (data/historical/*_4h.parquet).
  2. Year-by-year (2023, 2024, 2025, 2026) breakdown.
  3. Last 180 days of the archive AND live Deribit Mainnet recent ~195d window (if --include-live-mainnet).
  4. Portfolio-level daily return matrix across ALL 10 trials for:
     - Daily-clustered Effective N (exit-day clustering + cluster-robust SE & t-stat)
     - Deflated Sharpe Ratio (DSR via stat_validation.deflated_sharpe_ratio)
     - Probability of Backtest Overfitting (CSCV PBO via stat_validation.probability_of_backtest_overfitting)
     - Deployable risk-capped sizing (0.5% risk/trade, max 6 concurrent positions, 4% portfolio heat cap).

No lookahead: signal evaluated at closed bar i close; entry assumed at bar i+1 open;
stops checked intrabar on low/high from bar i+1 onward with 21 bps round-trip cost.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import SYMBOLS
from stat_validation import (
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    sharpe_ratio,
)

FOUR_HOURS_MS = 4 * 3600 * 1000
FEE_BPS_ROUND_TRIP = 21.0


@dataclass(frozen=True)
class VariantSpec:
    name: str
    timeframe: str  # "4H" or "1D"
    lookbacks: tuple[int, ...]
    ema_len: int
    atr_mult: float
    only_trailing: bool
    counter_btc_weight: float  # 0.0 = strictly BTC-aligned only; 0.5 = half size counter-BTC
    min_age_days: float = 90.0


ALL_VARIANTS: tuple[VariantSpec, ...] = (
    VariantSpec("4H_DC20_ALIGNED", "4H", (20,), 200, 3.0, True, 0.0),
    VariantSpec("4H_DC40_ALIGNED", "4H", (40,), 200, 3.0, True, 0.0),
    VariantSpec("4H_ENS_10_20_40_VOTE", "4H", (10, 20, 40), 200, 2.5, False, 0.0),
    VariantSpec("4H_ENS_20_40_80_VOTE", "4H", (20, 40, 80), 200, 2.5, False, 0.0),
    VariantSpec("4H_ENS_40_60_80_TRAIL", "4H", (40, 60, 80), 200, 3.0, True, 0.0),
    VariantSpec("1D_DC20_ALIGNED", "1D", (20,), 50, 3.0, True, 0.0),
    VariantSpec("1D_ENS_10_20_40_ALIGNED", "1D", (10, 20, 40), 50, 3.0, True, 0.0),
    VariantSpec("1D_ENS_10_20_40_COUNTER05", "1D", (10, 20, 40), 50, 3.0, True, 0.5),
    VariantSpec("1D_ENS_20_40_60_ALIGNED", "1D", (20, 40, 60), 50, 3.0, True, 0.0),
    VariantSpec("1D_ENS_20_40_60_COUNTER05", "1D", (20, 40, 60), 50, 3.0, True, 0.5),
)


def load_local_parquet_maps(hist_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    df_4h: dict[str, pd.DataFrame] = {}
    df_1d: dict[str, pd.DataFrame] = {}
    for p in sorted(hist_dir.glob("*_4h.parquet")):
        sym = p.name.replace("_4h.parquet", "")
        d = pd.read_parquet(p).copy()
        ts_c = "open_time" if "open_time" in d.columns else "timestamp_ms" if "timestamp_ms" in d.columns else "timestamp"
        d[ts_c] = pd.to_datetime(d[ts_c], unit="ms", utc=True)
        d = d.set_index(ts_c).sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
        df_4h[sym] = d
        df_1d[sym] = (
            d.resample("1D")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
        )
    return df_4h, df_1d


def fetch_deribit_mainnet_maps(symbols: list[str], lookback_days: int = 195) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(lookback_days * 86400 * 1000)
    df_4h: dict[str, pd.DataFrame] = {}
    df_1d: dict[str, pd.DataFrame] = {}
    sess = requests.Session()
    for idx_i, sym in enumerate(symbols):
        inst = sym[:-4] + "_USDC-PERPETUAL" if sym.endswith("USDT") else sym
        if idx_i > 0:
            time.sleep(0.06)
        try:
            r = sess.get(
                "https://www.deribit.com/api/v2/public/get_tradingview_chart_data",
                params={"instrument_name": inst, "start_timestamp": start_ms, "end_timestamp": now_ms, "resolution": "60"},
                timeout=15,
            )
            payload = r.json().get("result") or {}
            if payload.get("status") != "ok" or not payload.get("ticks"):
                continue
            d1h = pd.DataFrame({
                "ts_ms": [int(t) for t in payload["ticks"]],
                "open": [float(x) for x in payload["open"]],
                "high": [float(x) for x in payload["high"]],
                "low": [float(x) for x in payload["low"]],
                "close": [float(x) for x in payload["close"]],
                "volume": [float(x) for x in payload["volume"]],
            }).sort_values("ts_ms").drop_duplicates("ts_ms", keep="last")
            d1h["bar_4h_ms"] = (d1h["ts_ms"] // FOUR_HOURS_MS) * FOUR_HOURS_MS
            g = d1h.groupby("bar_4h_ms", sort=True).agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                cnt=("ts_ms", "count"),
            )
            now_cutoff = int(time.time() * 1000)
            g = g[(g["cnt"] == 4) & ((g.index + FOUR_HOURS_MS) <= now_cutoff)].drop(columns=["cnt"])
            if g.empty:
                continue
            g.index = pd.to_datetime(g.index, unit="ms", utc=True)
            df_4h[sym] = g
            df_1d[sym] = (
                g.resample("1D")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna()
            )
        except Exception:
            continue
    return df_4h, df_1d


def simulate_variant_trades(bars_map: dict[str, pd.DataFrame], spec: VariantSpec) -> list[dict[str, Any]]:
    btc_key = next((k for k in bars_map if k.startswith("BTC")), None)
    if btc_key is None:
        return []
    btc_df = bars_map[btc_key]
    btc_ema = btc_df["close"].ewm(span=spec.ema_len, adjust=False).mean()
    btc_bull_map = (btc_df["close"] > btc_ema).to_dict()

    all_trades: list[dict[str, Any]] = []
    warmup = max(spec.lookbacks) + 15
    for sym, d in sorted(bars_map.items()):
        if len(d) < warmup + 5:
            continue
        first_ts = d.index[0]
        o = d["open"].values
        h = d["high"].values
        l = d["low"].values
        c = d["close"].values
        idx = d.index
        c_ser = d["close"]
        h_ser = d["high"]
        l_ser = d["low"]
        tr = pd.concat([h_ser - l_ser, (h_ser - c_ser.shift(1)).abs(), (l_ser - c_ser.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().values
        ema = c_ser.ewm(span=spec.ema_len, adjust=False).mean().values

        states = []
        for lb in spec.lookbacks:
            dh = h_ser.rolling(lb).max().shift(1).values
            dl = l_ser.rolling(lb).min().shift(1).values
            st = np.zeros(len(d))
            cur = 0
            for i in range(len(d)):
                if np.isnan(dh[i]) or np.isnan(dl[i]):
                    continue
                if c[i] > dh[i]:
                    cur = 1
                elif c[i] < dl[i]:
                    cur = -1
                st[i] = cur
            states.append(st)
        vote = np.mean(states, axis=0)

        in_pos = 0
        entry_px = 0.0
        stop_px = 0.0
        risk = 0.0
        wt = 1.0
        entry_ts = None

        for i in range(warmup, len(d) - 1):
            ts_next = idx[i + 1]
            a_i = float(atr[i])
            if not math.isfinite(a_i) or a_i <= 0:
                continue

            if in_pos != 0:
                # Check stop intrabar on i+1
                if in_pos == 1:
                    if l[i + 1] <= stop_px:
                        raw_r = (stop_px - entry_px) / risk
                        fee_r = (FEE_BPS_ROUND_TRIP / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "LONG", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                    stop_px = max(stop_px, c[i + 1] - spec.atr_mult * a_i)
                    if (not spec.only_trailing) and vote[i + 1] <= 0:
                        exit_px = c[i + 1]
                        raw_r = (exit_px - entry_px) / risk
                        fee_r = (FEE_BPS_ROUND_TRIP / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "LONG", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                else:
                    if h[i + 1] >= stop_px:
                        raw_r = (entry_px - stop_px) / risk
                        fee_r = (FEE_BPS_ROUND_TRIP / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "SHORT", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                    stop_px = min(stop_px, c[i + 1] + spec.atr_mult * a_i)
                    if (not spec.only_trailing) and vote[i + 1] >= 0:
                        exit_px = c[i + 1]
                        raw_r = (entry_px - exit_px) / risk
                        fee_r = (FEE_BPS_ROUND_TRIP / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "SHORT", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue

            if in_pos == 0:
                ts_sig = idx[i]
                age_d = (ts_sig - first_ts).total_seconds() / 86400.0
                if age_d < spec.min_age_days:
                    continue
                btc_bull = bool(btc_bull_map.get(ts_sig, False))
                next_open = float(o[i + 1])
                if not math.isfinite(next_open) or next_open <= 0:
                    continue
                if vote[i] >= 0.34 and c[i] > ema[i] and (btc_bull or spec.counter_btc_weight > 0):
                    in_pos = 1
                    entry_px = next_open
                    risk = spec.atr_mult * a_i
                    stop_px = entry_px - risk
                    wt = 1.0 if btc_bull else spec.counter_btc_weight
                    entry_ts = ts_next
                elif vote[i] <= -0.34 and c[i] < ema[i] and ((not btc_bull) or spec.counter_btc_weight > 0):
                    in_pos = -1
                    entry_px = next_open
                    risk = spec.atr_mult * a_i
                    stop_px = entry_px + risk
                    wt = 1.0 if (not btc_bull) else spec.counter_btc_weight
                    entry_ts = ts_next

    return sorted(all_trades, key=lambda t: (t["exit_ts"], t["symbol"]))


def portfolio_capped_filter(trades: list[dict[str, Any]], *, max_open: int = 6, max_heat_units: float = 4.0) -> list[dict[str, Any]]:
    """Enforce realistic concurrency & portfolio heat cap chronologically."""
    active: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    for t in sorted(trades, key=lambda x: (x["entry_ts"], x["symbol"])):
        active = [a for a in active if a["exit_ts"] > t["entry_ts"]]
        used_heat = sum(a["weight"] for a in active)
        if len(active) < max_open and (used_heat + t["weight"]) <= max_heat_units + 1e-9:
            active.append(t)
            accepted.append(t)
    return sorted(accepted, key=lambda x: (x["exit_ts"], x["symbol"]))


def summarize_trades(trades: list[dict[str, Any]], *, risk_per_unit: float = 0.01) -> dict[str, Any]:
    if not trades:
        return {"trades": 0}
    rs = np.array([t["weighted_r"] for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = np.abs(rs[rs <= 0])
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    for r in rs:
        eq *= (1.0 + risk_per_unit * float(r))
        peak = max(peak, eq)
        mdd = max(mdd, (peak - eq) / peak)

    # Exit-day clustering (effective N + cluster-robust SE)
    day_groups: dict[str, list[float]] = {}
    for t in trades:
        dkey = t["exit_ts"].strftime("%Y-%m-%d")
        day_groups.setdefault(dkey, []).append(float(t["weighted_r"]))
    mean_r = float(np.mean(rs))
    # Cluster-robust SE for the mean
    cluster_sums = np.array([sum(v - mean_r for v in vals) for vals in day_groups.values()], dtype=float)
    n_tot = len(rs)
    n_clust = len(day_groups)
    se_cluster = math.sqrt(float(np.sum(cluster_sums ** 2))) / n_tot if n_tot > 0 else float("nan")
    t_cluster = (mean_r / se_cluster) if se_cluster > 0 else 0.0

    # Kish effective sample size from day cluster sizes: (sum m_c)^2 / sum m_c^2
    sizes = np.array([len(v) for v in day_groups.values()], dtype=float)
    n_eff_kish = float((np.sum(sizes) ** 2) / np.sum(sizes ** 2)) if len(sizes) else 0.0

    return {
        "trades": int(n_tot),
        "exit_days": int(n_clust),
        "eff_n_kish": round(n_eff_kish, 1),
        "wr_pct": round(100.0 * len(wins) / n_tot, 1),
        "mean_r": round(mean_r, 3),
        "total_r": round(float(np.sum(rs)), 2),
        "pf": round(float(np.sum(wins) / np.sum(losses)), 2) if np.sum(losses) > 0 else 999.0,
        "t_cluster": round(t_cluster, 2),
        "max_dd_pct": round(100.0 * mdd, 2),
        "final_eq_mult": round(eq, 3),
    }


def daily_return_series(trades: list[dict[str, Any]], cal_days: pd.DatetimeIndex, risk_per_unit: float = 0.01) -> pd.Series:
    s = pd.Series(0.0, index=cal_days, dtype=float)
    for t in trades:
        day = pd.Timestamp(t["exit_ts"]).normalize()
        if day in s.index:
            s.loc[day] += risk_per_unit * float(t["weighted_r"])
    return s


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-live-mainnet", action="store_true")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    df_4h, df_1d = load_local_parquet_maps(REPO_ROOT / "data" / "historical")
    cal_days = pd.date_range(
        df_1d["BTCUSDT"].index.min().normalize(),
        df_1d["BTCUSDT"].index.max().normalize(),
        freq="1D",
        tz="UTC",
    )

    trial_daily_cols: dict[str, pd.Series] = {}
    trial_trades: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec in ALL_VARIANTS:
        bmap = df_4h if spec.timeframe == "4H" else df_1d
        trades_raw = simulate_variant_trades(bmap, spec)
        trades_cap = portfolio_capped_filter(trades_raw, max_open=6, max_heat_units=4.0)
        trial_trades[spec.name] = trades_raw
        s_raw = summarize_trades(trades_raw, risk_per_unit=0.01)
        s_cap05 = summarize_trades(trades_cap, risk_per_unit=0.005)
        daily_s = daily_return_series(trades_raw, cal_days, risk_per_unit=0.01)
        trial_daily_cols[spec.name] = daily_s
        summary_rows.append({
            "variant": spec.name,
            "uncapped_1pct": s_raw,
            "capped_05pct_max6_heat4": s_cap05,
            "daily_sharpe": round(sharpe_ratio(daily_s.values, periods_per_year=365.25), 3),
        })

    ret_df = pd.DataFrame(trial_daily_cols)
    trial_sharpes = [sharpe_ratio(ret_df[c].values, periods_per_year=365.25) for c in ret_df.columns]
    pbo_res = probability_of_backtest_overfitting(ret_df, n_splits=8, purge_bars=5)

    dsr_results = {}
    for target in ("1D_ENS_10_20_40_ALIGNED", "1D_ENS_10_20_40_COUNTER05", "1D_ENS_20_40_60_ALIGNED", "1D_ENS_20_40_60_COUNTER05"):
        dsr_results[target] = deflated_sharpe_ratio(
            ret_df[target].values,
            trial_sharpes,
            periods_per_year=365.25,
            confidence=0.95,
        )

    # Per-year & archive last-180d breakdown for the two focal 1D candidates
    focal_names = ("1D_ENS_10_20_40_COUNTER05", "1D_ENS_10_20_40_ALIGNED", "1D_ENS_20_40_60_ALIGNED")
    archive_end = df_1d["BTCUSDT"].index.max()
    archive_180_cutoff = archive_end - pd.Timedelta(days=180)
    per_year_and_180d: dict[str, Any] = {}
    for fname in focal_names:
        tr = trial_trades[fname]
        by_year = {}
        for yr in (2023, 2024, 2025, 2026):
            by_year[str(yr)] = summarize_trades([t for t in tr if t["exit_ts"].year == yr], risk_per_unit=0.01)
        last180_uncapped = summarize_trades([t for t in tr if t["exit_ts"] >= archive_180_cutoff], risk_per_unit=0.01)
        tr_cap = portfolio_capped_filter(tr, max_open=6, max_heat_units=4.0)
        last180_capped05 = summarize_trades([t for t in tr_cap if t["exit_ts"] >= archive_180_cutoff], risk_per_unit=0.005)
        per_year_and_180d[fname] = {
            "by_year_1pct": by_year,
            "archive_last_180d_1pct": last180_uncapped,
            "archive_last_180d_capped_05pct": last180_capped05,
        }

    live_mainnet_180d: dict[str, Any] = {}
    if args.include_live_mainnet:
        live_4h, live_1d = fetch_deribit_mainnet_maps(list(SYMBOLS), lookback_days=230)
        if live_1d:
            btc_k = next((k for k in live_1d if k.startswith("BTC")), None)
            if btc_k:
                live_end = live_1d[btc_k].index.max()
                live_cut = live_end - pd.Timedelta(days=180)
                live_cut_20 = live_end - pd.Timedelta(days=20)
                for spec in ALL_VARIANTS:
                    if spec.timeframe != "1D":
                        continue
                    bmap = live_1d
                    # min_age_days=0 on 230d live fetch to observe all liquid Mainnet symbols after 60d warmup
                    spec_live = VariantSpec(
                        spec.name, spec.timeframe, spec.lookbacks, spec.ema_len,
                        spec.atr_mult, spec.only_trailing, spec.counter_btc_weight, min_age_days=60.0,
                    )
                    tr = simulate_variant_trades(bmap, spec_live)
                    live_mainnet_180d[spec.name] = {
                        "all_fetched_gt60d": summarize_trades(tr, risk_per_unit=0.01),
                        "last_20d": summarize_trades([t for t in tr if t["exit_ts"] >= live_cut_20], risk_per_unit=0.01),
                    }

    report = {
        "n_trials_evaluated": len(ALL_VARIANTS),
        "archive_range": {
            "start": str(df_1d["BTCUSDT"].index.min().date()),
            "end": str(df_1d["BTCUSDT"].index.max().date()),
            "n_symbols": len(df_1d),
            "fee_bps_round_trip": FEE_BPS_ROUND_TRIP,
        },
        "variants_summary": summary_rows,
        "pbo_cscv_8splits_purge5": pbo_res,
        "dsr_daily_365_25": dsr_results,
        "per_year_and_archive_180d": per_year_and_180d,
        "live_deribit_mainnet_recent": live_mainnet_180d,
    }
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
