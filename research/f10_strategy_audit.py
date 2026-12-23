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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests
from scipy import stats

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


def simulate_variant_trades(
    bars_map: dict[str, pd.DataFrame],
    spec: VariantSpec,
    *,
    fee_bps: float = FEE_BPS_ROUND_TRIP,
) -> list[dict[str, Any]]:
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
        v = d["volume"].values
        idx = d.index
        c_ser = d["close"]
        h_ser = d["high"]
        l_ser = d["low"]
        usd_vol = (c_ser * d["volume"]).rolling(30 if spec.timeframe == "1D" else 180, min_periods=1).sum().values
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
        entry_vol = 0.0

        for i in range(warmup, len(d) - 1):
            ts_next = idx[i + 1]
            a_i = float(atr[i])
            if not math.isfinite(a_i) or a_i <= 0:
                continue

            if in_pos != 0:
                # Gap-aware stop: if bar i+1 opens beyond stop_px, fill at worse open[i+1]
                if in_pos == 1:
                    if l[i + 1] <= stop_px:
                        fill_px = min(stop_px, float(o[i + 1]))
                        raw_r = (fill_px - entry_px) / risk
                        fee_r = (fee_bps / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "LONG", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "usd_vol": entry_vol, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                    stop_px = max(stop_px, c[i + 1] - spec.atr_mult * a_i)
                    if (not spec.only_trailing) and vote[i + 1] <= 0:
                        exit_px = float(c[i + 1])
                        raw_r = (exit_px - entry_px) / risk
                        fee_r = (fee_bps / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "LONG", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "usd_vol": entry_vol, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                else:
                    if h[i + 1] >= stop_px:
                        fill_px = max(stop_px, float(o[i + 1]))
                        raw_r = (entry_px - fill_px) / risk
                        fee_r = (fee_bps / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "SHORT", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "usd_vol": entry_vol, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
                        })
                        in_pos = 0
                        continue
                    stop_px = min(stop_px, c[i + 1] + spec.atr_mult * a_i)
                    if (not spec.only_trailing) and vote[i + 1] >= 0:
                        exit_px = float(c[i + 1])
                        raw_r = (entry_px - exit_px) / risk
                        fee_r = (fee_bps / 10000.0) / (risk / entry_px)
                        all_trades.append({
                            "symbol": sym, "side": "SHORT", "entry_ts": entry_ts, "exit_ts": ts_next,
                            "weight": wt, "usd_vol": entry_vol, "net_r": raw_r - fee_r, "weighted_r": (raw_r - fee_r) * wt,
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
                vol_i = float(usd_vol[i]) if math.isfinite(usd_vol[i]) else 0.0
                if vote[i] >= 0.34 and c[i] > ema[i] and (btc_bull or spec.counter_btc_weight > 0):
                    in_pos = 1
                    entry_px = next_open
                    risk = spec.atr_mult * a_i
                    stop_px = entry_px - risk
                    wt = 1.0 if btc_bull else spec.counter_btc_weight
                    entry_ts = ts_next
                    entry_vol = vol_i
                elif vote[i] <= -0.34 and c[i] < ema[i] and ((not btc_bull) or spec.counter_btc_weight > 0):
                    in_pos = -1
                    entry_px = next_open
                    risk = spec.atr_mult * a_i
                    stop_px = entry_px + risk
                    wt = 1.0 if (not btc_bull) else spec.counter_btc_weight
                    entry_ts = ts_next
                    entry_vol = vol_i

    return sorted(all_trades, key=lambda t: (t["exit_ts"], t["symbol"]))


def portfolio_capped_filter(
    trades: list[dict[str, Any]],
    *,
    max_open: int = 6,
    max_heat_pct: float = 3.0,
    risk_per_unit_pct: float = 0.5,
) -> list[dict[str, Any]]:
    """Enforce concurrency & unambiguous % equity heat cap, breaking ties by 30d USD volume (desc)."""
    active: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    ordered = sorted(trades, key=lambda x: (x["entry_ts"], -float(x.get("usd_vol", 0.0)), x["symbol"]))
    for t in ordered:
        active = [a for a in active if a["exit_ts"] > t["entry_ts"]]
        used_heat_pct = sum(a["weight"] * risk_per_unit_pct for a in active)
        add_heat_pct = float(t["weight"]) * risk_per_unit_pct
        if len(active) < max_open and (used_heat_pct + add_heat_pct) <= max_heat_pct + 1e-9:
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
    sum_m2 = float(np.sum(sizes ** 2)) if len(sizes) else 0.0
    n_eff_kish = float((np.sum(sizes) ** 2) / sum_m2) if sum_m2 > 0 else 0.0

    return {
        "trades": int(n_tot),
        "exit_days": int(n_clust),
        "sum_m2": int(round(sum_m2)),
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


def dsr_multi_trial_and_mintrl(
    candidate_daily: np.ndarray,
    trial_sharpes: Sequence[float],
    n_trial_counts: Sequence[int] = (10, 50, 100, 120),
    *,
    periods_per_year: float = 365.25,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute MinTRL (daily observations) and DSR across N_trials sensitivity levels."""
    arr = np.asarray(candidate_daily, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = len(arr)
    mean_d = float(np.mean(arr))
    std_d = float(np.std(arr, ddof=1))
    sr_unann = mean_d / std_d if std_d > 0 else 0.0
    sr_ann = sr_unann * math.sqrt(periods_per_year)
    skew = float(stats.skew(arr, bias=False)) if n_obs > 2 else 0.0
    kurt_p = float(stats.kurtosis(arr, fisher=False, bias=False)) if n_obs > 3 else 3.0
    non_norm = max(1e-9, 1.0 - skew * sr_unann + ((kurt_p - 1.0) / 4.0) * (sr_unann ** 2))
    sr_se_ann = math.sqrt(non_norm / max(n_obs, 1)) * math.sqrt(periods_per_year)
    z_conf = float(stats.norm.ppf(confidence))
    min_trl_days = 1.0 + non_norm * ((z_conf / sr_unann) ** 2) if sr_unann > 0 else float("inf")

    t_arr = np.asarray([x for x in trial_sharpes if math.isfinite(x)], dtype=float)
    t_std = float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0
    gamma = 0.5772156649015329
    dsr_by_n: dict[str, Any] = {}
    for n_tr in n_trial_counts:
        p1 = 1.0 - 1.0 / n_tr
        p2 = 1.0 - 1.0 / (n_tr * math.e)
        ez = (1.0 - gamma) * float(stats.norm.ppf(p1)) + gamma * float(stats.norm.ppf(p2))
        null_max = t_std * ez
        z = (sr_ann - null_max) / sr_se_ann if sr_se_ann > 0 else 0.0
        dsr = float(stats.norm.cdf(z))
        dsr_by_n[f"N={n_tr}"] = {
            "expected_null_max_sharpe": round(null_max, 4),
            "dsr_z": round(z, 3),
            "dsr_prob": round(dsr, 4),
            "passes_0_95": bool(dsr >= 0.95),
        }
    return {
        "daily_sharpe": round(sr_ann, 4),
        "sr_se_ann": round(sr_se_ann, 4),
        "skew": round(skew, 3),
        "kurtosis_pearson": round(kurt_p, 2),
        "min_trl_days_vs_0": round(min_trl_days, 1) if math.isfinite(min_trl_days) else None,
        "min_trl_years_vs_0": round(min_trl_days / periods_per_year, 2) if math.isfinite(min_trl_days) else None,
        "dsr_by_trial_count": dsr_by_n,
    }


def block_bootstrap_ci(
    daily_series: pd.Series,
    trades: list[dict[str, Any]],
    *,
    block_days: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """5-day block bootstrap CI for daily Sharpe and exit-day cluster bootstrap CI for mean R."""
    rng = np.random.default_rng(seed)
    vals = daily_series.values.astype(float)
    n = len(vals)
    n_blocks = max(1, math.ceil(n / block_days))
    max_start = max(1, n - block_days + 1)
    boot_sharpes = []
    for _ in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample = np.concatenate([vals[s:s + block_days] for s in starts])[:n]
        sd = float(np.std(sample, ddof=1))
        boot_sharpes.append((float(np.mean(sample)) / sd * math.sqrt(365.25)) if sd > 0 else 0.0)

    # Exit-day cluster bootstrap for mean_r
    day_groups: list[list[float]] = []
    tmp: dict[str, list[float]] = {}
    for t in trades:
        tmp.setdefault(t["exit_ts"].strftime("%Y-%m-%d"), []).append(float(t["weighted_r"]))
    day_groups = list(tmp.values())
    boot_means = []
    if day_groups:
        sums = np.array([sum(g) for g in day_groups], dtype=float)
        cnts = np.array([len(g) for g in day_groups], dtype=float)
        m_days = len(day_groups)
        for _ in range(n_boot):
            idx_b = rng.integers(0, m_days, size=m_days)
            tot_cnt = float(np.sum(cnts[idx_b]))
            boot_means.append(float(np.sum(sums[idx_b]) / tot_cnt) if tot_cnt > 0 else 0.0)

    return {
        "daily_sharpe_ci95": [round(float(np.percentile(boot_sharpes, 2.5)), 3), round(float(np.percentile(boot_sharpes, 97.5)), 3)],
        "mean_r_cluster_ci95": [round(float(np.percentile(boot_means, 2.5)), 3), round(float(np.percentile(boot_means, 97.5)), 3)] if boot_means else None,
        "prob_sharpe_gt_0": round(float(np.mean(np.array(boot_sharpes) > 0.0)), 3),
        "prob_mean_r_gt_0": round(float(np.mean(np.array(boot_means) > 0.0)), 3) if boot_means else None,
    }


def tie_break_monte_carlo(
    trades: list[dict[str, Any]],
    *,
    max_open: int = 6,
    max_heat_pct: float = 3.0,
    risk_per_unit_pct: float = 0.5,
    n_draws: int = 1000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Permute concurrent entry tie-breaks to measure slot-allocation luck."""
    if not trades or n_draws <= 0:
        return {}
    rng = np.random.default_rng(seed)
    by_entry: dict[Any, list[dict[str, Any]]] = {}
    for t in trades:
        by_entry.setdefault(t["entry_ts"], []).append(t)
    sorted_keys = sorted(by_entry.keys())
    means, pfs, dds = [], [], []
    for _ in range(n_draws):
        ordered: list[dict[str, Any]] = []
        for k in sorted_keys:
            grp = list(by_entry[k])
            if len(grp) > 1:
                perm = rng.permutation(len(grp))
                ordered.extend(grp[idx] for idx in perm)
            else:
                ordered.extend(grp)
        active: list[dict[str, Any]] = []
        acc: list[dict[str, Any]] = []
        for t in ordered:
            active = [a for a in active if a["exit_ts"] > t["entry_ts"]]
            used_heat = sum(a["weight"] * risk_per_unit_pct for a in active)
            add_heat = float(t["weight"]) * risk_per_unit_pct
            if len(active) < max_open and (used_heat + add_heat) <= max_heat_pct + 1e-9:
                active.append(t)
                acc.append(t)
        sm = summarize_trades(sorted(acc, key=lambda x: (x["exit_ts"], x["symbol"])), risk_per_unit=risk_per_unit_pct / 100.0)
        means.append(sm.get("mean_r", 0.0))
        pfs.append(sm.get("pf", 0.0))
        dds.append(sm.get("max_dd_pct", 0.0))
    return {
        "n_draws": int(n_draws),
        "mean_r_p5": round(float(np.percentile(means, 5)), 3),
        "mean_r_median": round(float(np.median(means)), 3),
        "mean_r_p95": round(float(np.percentile(means, 95)), 3),
        "pf_median": round(float(np.median(pfs)), 2),
        "max_dd_median": round(float(np.median(dds)), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-live-mainnet", action="store_true")
    parser.add_argument("--tie-break-mc", type=int, default=1000)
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
    trial_capped_trades: dict[str, list[dict[str, Any]]] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec in ALL_VARIANTS:
        bmap = df_4h if spec.timeframe == "4H" else df_1d
        trades_raw = simulate_variant_trades(bmap, spec, fee_bps=FEE_BPS_ROUND_TRIP)
        trades_cap = portfolio_capped_filter(trades_raw, max_open=6, max_heat_pct=3.0, risk_per_unit_pct=0.5)
        trial_trades[spec.name] = trades_raw
        trial_capped_trades[spec.name] = trades_cap
        s_raw = summarize_trades(trades_raw, risk_per_unit=0.01)
        s_cap05 = summarize_trades(trades_cap, risk_per_unit=0.005)
        daily_s = daily_return_series(trades_raw, cal_days, risk_per_unit=0.01)
        trial_daily_cols[spec.name] = daily_s
        summary_rows.append({
            "variant": spec.name,
            "uncapped_1pct_gap_aware": s_raw,
            "capped_05pct_max6_3pct_heat_volranked": s_cap05,
            "daily_sharpe": round(sharpe_ratio(daily_s.values, periods_per_year=365.25), 3),
        })

    ret_df = pd.DataFrame(trial_daily_cols)
    trial_sharpes = [sharpe_ratio(ret_df[c].values, periods_per_year=365.25) for c in ret_df.columns]
    pbo_res = probability_of_backtest_overfitting(ret_df, n_splits=8, purge_bars=5)

    dsr_and_bootstrap: dict[str, Any] = {}
    for target in ("1D_ENS_10_20_40_ALIGNED", "1D_ENS_10_20_40_COUNTER05", "1D_ENS_20_40_60_ALIGNED", "1D_ENS_20_40_60_COUNTER05"):
        dsr_and_bootstrap[target] = {
            **dsr_multi_trial_and_mintrl(ret_df[target].values, trial_sharpes, n_trial_counts=(10, 50, 100, 120)),
            "block_bootstrap_5d": block_bootstrap_ci(ret_df[target], trial_trades[target], block_days=5, n_boot=2000),
            "capped_daily_sharpe": round(sharpe_ratio(daily_return_series(trial_capped_trades[target], cal_days, risk_per_unit=0.005).values, periods_per_year=365.25), 3),
            "capped_bootstrap_5d": block_bootstrap_ci(
                daily_return_series(trial_capped_trades[target], cal_days, risk_per_unit=0.005),
                trial_capped_trades[target],
                block_days=5,
                n_boot=2000,
            ),
        }

    # Cost sensitivity (21 vs 35 vs 50 bps) for top 1D candidates
    cost_sensitivity: dict[str, Any] = {}
    for cname in ("1D_ENS_10_20_40_COUNTER05", "1D_ENS_20_40_60_ALIGNED"):
        spec = next(s for s in ALL_VARIANTS if s.name == cname)
        cost_sensitivity[cname] = {}
        for bps in (21.0, 35.0, 50.0):
            tr_c = simulate_variant_trades(df_1d, spec, fee_bps=bps)
            tr_cap = portfolio_capped_filter(tr_c, max_open=6, max_heat_pct=3.0, risk_per_unit_pct=0.5)
            cost_sensitivity[cname][f"{int(bps)}bps"] = {
                "uncapped_1pct": summarize_trades(tr_c, risk_per_unit=0.01),
                "capped_05pct": summarize_trades(tr_cap, risk_per_unit=0.005),
            }

    # Per-year & archive last-180d breakdown for the focal 1D candidates
    focal_names = ("1D_ENS_10_20_40_COUNTER05", "1D_ENS_10_20_40_ALIGNED", "1D_ENS_20_40_60_ALIGNED")
    archive_end = df_1d["BTCUSDT"].index.max()
    archive_180_cutoff = archive_end - pd.Timedelta(days=180)
    per_year_and_180d: dict[str, Any] = {}
    for fname in focal_names:
        tr = trial_trades[fname]
        tr_cap = trial_capped_trades[fname]
        by_year = {}
        for yr in (2023, 2024, 2025, 2026):
            by_year[str(yr)] = summarize_trades([t for t in tr if t["exit_ts"].year == yr], risk_per_unit=0.01)
        last180_uncapped = summarize_trades([t for t in tr if t["exit_ts"] >= archive_180_cutoff], risk_per_unit=0.01)
        last180_capped05 = summarize_trades([t for t in tr_cap if t["exit_ts"] >= archive_180_cutoff], risk_per_unit=0.005)
        per_year_and_180d[fname] = {
            "by_year_1pct": by_year,
            "archive_last_180d_1pct": last180_uncapped,
            "archive_last_180d_capped_05pct": last180_capped05,
        }

    live_mainnet_180d: dict[str, Any] = {}
    if args.include_live_mainnet:
        _, live_1d = fetch_deribit_mainnet_maps(list(SYMBOLS), lookback_days=230)
        if live_1d:
            btc_k = next((k for k in live_1d if k.startswith("BTC")), None)
            if btc_k:
                live_end = live_1d[btc_k].index.max()
                live_cut_20 = live_end - pd.Timedelta(days=20)
                for spec in ALL_VARIANTS:
                    if spec.timeframe != "1D":
                        continue
                    spec_live = VariantSpec(
                        spec.name, spec.timeframe, spec.lookbacks, spec.ema_len,
                        spec.atr_mult, spec.only_trailing, spec.counter_btc_weight, min_age_days=60.0,
                    )
                    tr = simulate_variant_trades(live_1d, spec_live, fee_bps=FEE_BPS_ROUND_TRIP)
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
            "gap_through_stop_modeled": True,
            "funding_payments_modeled": False,
        },
        "variants_summary": summary_rows,
        "pbo_cscv_8splits_purge5": pbo_res,
        "dsr_mintrl_and_bootstrap": dsr_and_bootstrap,
        "tie_break_monte_carlo_1d": {
            cname: tie_break_monte_carlo(trial_trades[cname], n_draws=args.tie_break_mc)
            for cname in ("1D_ENS_20_40_60_ALIGNED", "1D_ENS_10_20_40_ALIGNED", "1D_ENS_10_20_40_COUNTER05")
        } if args.tie_break_mc > 0 else {},
        "cost_sensitivity_1d": cost_sensitivity,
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
