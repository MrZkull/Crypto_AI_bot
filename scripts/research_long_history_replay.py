"""Quarantined Long-History Live-Sized Replay, Dry-Spell Survival, SPRT Forecast & Sizing Sensitivity.

PRE-REGISTERED DECISION RULES (LOCKED BEFORE MULTI-YEAR REPLAY)
===============================================================
1. Do NOT modify F09_v1_FROZEN parameters based on this replay; any change requires F09_v2 with a new clock.
2. Report pre-2022-02-25 BTC/ETH inverse-perp history separately as PROXY_INVERSE_PERP.
3. Define 1R from actual realized equity at risk after calculate_position_size (including notional & tier caps).
4. If 95th-percentile portfolio dry spell > 14 days, treat a 6-7 day drought as normal regime silence.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exchange_reliability import InstrumentSpec, RiskCapital, RiskLimits, calculate_position_size
from f09_mainnet_market_data import FOUR_HOURS_MS, MainnetPublicClient

USDC_PERP_LAUNCH_MS = 1645747200000  # 2022-02-25T00:00:00Z


def compute_near_miss_telemetry(
    candles_4h: pd.DataFrame,
    *,
    donchian_window: int = 40,
    btc_instrument: str = "BTC_USDC-PERPETUAL",
) -> pd.DataFrame:
    """Measure per-bar distance to Donchian breakout and EMA200 in ATR multiples."""
    if candles_4h is None or candles_4h.empty or "instrument_name" not in candles_4h.columns:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for inst, grp in candles_4h.groupby("instrument_name", sort=False):
        df = grp.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True).copy()
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        prev_c = c.shift(1)
        tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=14).mean().replace(0.0, np.nan)
        ema200 = c.ewm(span=200, adjust=False).mean()
        dh = h.shift(1).rolling(donchian_window, min_periods=donchian_window).max()
        dl = l.shift(1).rolling(donchian_window, min_periods=donchian_window).min()

        df["atr"] = atr
        df["ema200"] = ema200
        df["dc_high"] = dh
        df["dc_low"] = dl
        df["dist_to_dc_high_atr"] = ((dh - c) / atr).replace([np.inf, -np.inf], np.nan)
        df["dist_to_dc_low_atr"] = ((c - dl) / atr).replace([np.inf, -np.inf], np.nan)
        df["asset_dist_ema200_atr"] = ((c - ema200) / atr).replace([np.inf, -np.inf], np.nan)
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True).sort_values("timestamp_ms").reset_index(drop=True)
    btc = full[full["instrument_name"] == btc_instrument][["timestamp_ms", "asset_dist_ema200_atr"]].rename(
        columns={"asset_dist_ema200_atr": "btc_dist_ema200_atr"}
    )
    if not btc.empty:
        full = pd.merge_asof(full, btc.sort_values("timestamp_ms"), on="timestamp_ms", direction="backward")
    else:
        full["btc_dist_ema200_atr"] = np.nan
    return full


def run_live_sized_exit_variant_replay(
    candles_4h: pd.DataFrame,
    signals: Sequence[Mapping[str, Any]],
    *,
    initial_equity_usdc: float = 10_000.0,
    risk_fraction: float = 0.01,
    max_notional_fraction: float = 0.25,
    tier_cap_usdc: float | None = None,
    max_portfolio_heat: float = 0.06,
    daily_loss_halt_pct: float = 0.02,
    cost_bps: float = 21.0,
    exit_variant: str = "baseline",
    time_stop_bars: int = 12,
    max_hold_bars: int = 48,
) -> dict[str, Any]:
    """Replay signals using live calculate_position_size, realized notional-capped 1R, and gap-through-stop fills."""
    equity = float(initial_equity_usdc)
    peak_equity = equity
    max_dd_pct = 0.0
    cost_frac = float(cost_bps) / 10_000.0
    limits = RiskLimits(
        risk_fraction=Decimal(str(risk_fraction)),
        max_notional_fraction=Decimal(str(max_notional_fraction)),
        tier_cap=Decimal(str(tier_cap_usdc)) if tier_cap_usdc is not None else None,
        taker_fee_rate=Decimal("0.00035"),
    )
    by_inst = {
        str(inst): grp.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)
        for inst, grp in candles_4h.groupby("instrument_name", sort=False)
    }

    trades: list[dict[str, Any]] = []
    open_heat_end_ms: list[tuple[int, float]] = []
    daily_pnl: dict[str, float] = {}
    daily_start_eq: dict[str, float] = {}
    skipped_heat = 0
    skipped_daily_halt = 0
    skipped_sizing = 0
    notional_cap_bound = 0
    gap_through_stops = 0

    for sig in sorted(signals, key=lambda x: int(x.get("timestamp_ms", 0))):
        inst = str(sig.get("instrument_name") or "")
        side = str(sig.get("side") or "").upper()
        sig_ts = int(sig.get("timestamp_ms") or 0)
        stop_px = float(sig.get("stop_price") or 0.0)
        df = by_inst.get(inst)
        if df is None or side not in {"BUY", "SELL"} or stop_px <= 0.0:
            continue

        open_heat_end_ms = [(end_ms, h) for end_ms, h in open_heat_end_ms if end_ms > sig_ts]
        current_heat = sum(h for _, h in open_heat_end_ms)
        if current_heat + risk_fraction > max_portfolio_heat + 1e-9:
            skipped_heat += 1
            continue

        day_key = pd.to_datetime(sig_ts, unit="ms", utc=True).strftime("%Y-%m-%d")
        if day_key not in daily_start_eq:
            daily_start_eq[day_key] = equity
            daily_pnl[day_key] = 0.0
        if daily_start_eq[day_key] > 0 and (-daily_pnl[day_key] / daily_start_eq[day_key]) >= daily_loss_halt_pct:
            skipped_daily_halt += 1
            continue

        ts_arr = df["timestamp_ms"].to_numpy(dtype=np.int64)
        matches = np.where(ts_arr == sig_ts)[0]
        if matches.size == 0 or int(matches[0]) + 1 >= len(df):
            continue
        entry_idx = int(matches[0]) + 1
        entry_open = float(df["open"].iloc[entry_idx])
        if entry_open <= 0.0 or abs(entry_open - stop_px) <= 1e-12:
            continue

        entry_fill = entry_open * (1.0 + cost_frac * 0.5) if side == "BUY" else entry_open * (1.0 - cost_frac * 0.5)
        spec = InstrumentSpec(
            exchange="DERIBIT",
            symbol=inst,
            instrument_id=inst,
            settlement_currency="USDC",
            quantity_unit="BASE",
            contract_value_base=Decimal("1"),
            qty_step=Decimal("0.0001"),
            min_qty=Decimal("0.0001"),
            max_qty=None,
            tick_size=Decimal("0.01"),
            min_notional=Decimal("1"),
            linear=True,
        )
        cap = RiskCapital(
            currency="USDC",
            equity=Decimal(str(round(equity, 6))),
            available_funds=Decimal(str(round(equity, 6))),
            margin_mode="cross_collateral",
            source="offline_long_history_replay",
        )
        sized = calculate_position_size(cap, spec, entry_price=entry_fill, stop_price=stop_px, limits=limits)
        if not sized.accepted or sized.quantity <= 0:
            skipped_sizing += 1
            continue

        qty = float(sized.quantity)
        risk_dist = abs(entry_fill - stop_px)
        realized_risk_usd = qty * risk_dist
        realized_risk_pct = (realized_risk_usd / equity) if equity > 0 else 0.0
        if realized_risk_pct < (risk_fraction * 0.90):
            notional_cap_bound += 1

        end_idx = min(len(df) - 1, entry_idx + int(max_hold_bars))
        exit_idx = end_idx
        exit_px = float(df["close"].iloc[end_idx])
        exit_reason = "MAX_HOLD_BARS"
        partial_1r_taken = False
        realized_pnl_usd = 0.0
        rem_qty = qty
        trail_stop = stop_px
        worst_adverse = 0.0
        best_favorable = 0.0

        for j in range(entry_idx, end_idx + 1):
            open_j = float(df["open"].iloc[j])
            low_j = float(df["low"].iloc[j])
            high_j = float(df["high"].iloc[j])
            close_j = float(df["close"].iloc[j])
            bars_held = j - entry_idx + 1

            if side == "BUY":
                worst_adverse = max(worst_adverse, max(0.0, entry_fill - low_j))
                best_favorable = max(best_favorable, max(0.0, high_j - entry_fill))
                # Worst-case: stop check runs before target; gap through stop fills at open_j
                if open_j <= trail_stop and j > entry_idx:
                    exit_px = open_j
                    exit_idx = j
                    exit_reason = "STOP_GAP_FILL"
                    gap_through_stops += 1
                    break
                if low_j <= trail_stop:
                    exit_px = trail_stop
                    exit_idx = j
                    exit_reason = "STOP_LOSS"
                    break
                if exit_variant == "partial_1r_plus_trail" and not partial_1r_taken and high_j >= entry_fill + risk_dist:
                    take_qty = rem_qty * 0.5
                    realized_pnl_usd += take_qty * risk_dist
                    rem_qty -= take_qty
                    partial_1r_taken = True
                    trail_stop = max(trail_stop, entry_fill)
                if partial_1r_taken:
                    trail_stop = max(trail_stop, high_j - 1.5 * risk_dist)
                if exit_variant == "time_stop_n_bars" and bars_held >= int(time_stop_bars) and close_j <= entry_fill:
                    exit_px = close_j
                    exit_idx = j
                    exit_reason = "TIME_STOP_NO_FOLLOWTHROUGH"
                    break
            else:
                worst_adverse = max(worst_adverse, max(0.0, high_j - entry_fill))
                best_favorable = max(best_favorable, max(0.0, entry_fill - low_j))
                if open_j >= trail_stop and j > entry_idx:
                    exit_px = open_j
                    exit_idx = j
                    exit_reason = "STOP_GAP_FILL"
                    gap_through_stops += 1
                    break
                if high_j >= trail_stop:
                    exit_px = trail_stop
                    exit_idx = j
                    exit_reason = "STOP_LOSS"
                    break
                if exit_variant == "partial_1r_plus_trail" and not partial_1r_taken and low_j <= entry_fill - risk_dist:
                    take_qty = rem_qty * 0.5
                    realized_pnl_usd += take_qty * risk_dist
                    rem_qty -= take_qty
                    partial_1r_taken = True
                    trail_stop = min(trail_stop, entry_fill)
                if partial_1r_taken:
                    trail_stop = min(trail_stop, low_j + 1.5 * risk_dist)
                if exit_variant == "time_stop_n_bars" and bars_held >= int(time_stop_bars) and close_j >= entry_fill:
                    exit_px = close_j
                    exit_idx = j
                    exit_reason = "TIME_STOP_NO_FOLLOWTHROUGH"
                    break

        rem_pnl = ((exit_px - entry_fill) * rem_qty) if side == "BUY" else ((entry_fill - exit_px) * rem_qty)
        exit_fee_usd = (qty * exit_px) * (cost_frac * 0.5)
        net_pnl_usd = realized_pnl_usd + rem_pnl - exit_fee_usd
        # 1R defined from actual realized risk after notional/tier cap
        r_mult = (net_pnl_usd / realized_risk_usd) if realized_risk_usd > 1e-9 else 0.0

        equity += net_pnl_usd
        daily_pnl[day_key] = daily_pnl.get(day_key, 0.0) + net_pnl_usd
        if equity > peak_equity:
            peak_equity = equity
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        open_heat_end_ms.append((int(df["timestamp_ms"].iloc[exit_idx]), float(realized_risk_pct)))
        trades.append({
            "timestamp_ms": sig_ts,
            "instrument_name": inst,
            "side": side,
            "exit_variant": exit_variant,
            "exit_reason": exit_reason,
            "qty": round(qty, 6),
            "realized_risk_pct": round(realized_risk_pct * 100.0, 4),
            "net_pnl_usd": round(net_pnl_usd, 2),
            "r_multiple": round(r_mult, 4),
            "mae_r": round(worst_adverse / risk_dist, 4),
            "mfe_r": round(best_favorable / risk_dist, 4),
            "btc_dist_ema200_atr": sig.get("btc_dist_ema200_atr"),
        })

    r_vals = [t["r_multiple"] for t in trades]
    win_rs = [r for r in r_vals if r > 0.0]
    loss_rs = [abs(r) for r in r_vals if r <= 0.0]
    avg_win_r = round(float(np.mean(win_rs)), 4) if win_rs else 0.0
    avg_loss_r = round(float(np.mean(loss_rs)), 4) if loss_rs else 0.0
    payoff = round(avg_win_r / avg_loss_r, 4) if avg_loss_r > 1e-9 else 0.0
    breakeven_wr = round((1.0 / (1.0 + payoff)) * 100.0, 2) if payoff > 0 else 100.0
    gross_wins = sum(t["net_pnl_usd"] for t in trades if t["net_pnl_usd"] > 0)
    gross_losses = abs(sum(t["net_pnl_usd"] for t in trades if t["net_pnl_usd"] < 0))
    pf = round(gross_wins / gross_losses, 4) if gross_losses > 0 else (999.0 if gross_wins > 0 else 0.0)

    return {
        "exit_variant": exit_variant,
        "trade_count": len(trades),
        "skipped_heat_cap": skipped_heat,
        "skipped_daily_halt": skipped_daily_halt,
        "skipped_sizing": skipped_sizing,
        "notional_cap_bound_count": notional_cap_bound,
        "notional_cap_bound_pct": round((notional_cap_bound / len(trades)) * 100.0, 2) if trades else 0.0,
        "avg_realized_risk_pct": round(float(np.mean([t["realized_risk_pct"] for t in trades])), 4) if trades else 0.0,
        "gap_through_stop_count": gap_through_stops,
        "win_rate_pct": round((len(win_rs) / len(r_vals)) * 100.0, 2) if r_vals else 0.0,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "payoff_ratio": payoff,
        "break_even_win_rate_pct": breakeven_wr,
        "expectancy_r": round(float(np.mean(r_vals)), 4) if r_vals else 0.0,
        "profit_factor": pf,
        "ending_equity_usdc": round(equity, 2),
        "live_sized_max_drawdown_pct": round(max_dd_pct, 2),
        "trades": trades,
    }


def compute_dry_spell_survival_curve(signal_timestamps_ms: Sequence[int]) -> dict[str, Any]:
    """Compute portfolio dry-spell distribution (median, P75, P90, P95, max days between signals)."""
    ts = sorted({int(t) for t in signal_timestamps_ms})
    if len(ts) < 2:
        return {"gap_count": 0, "median_days": 0.0, "p75_days": 0.0, "p90_days": 0.0, "p95_days": 0.0, "max_days": 0.0}
    gaps_days = np.diff(ts) / (86400.0 * 1000.0)
    return {
        "gap_count": int(gaps_days.size),
        "median_days": round(float(np.quantile(gaps_days, 0.50)), 2),
        "p75_days": round(float(np.quantile(gaps_days, 0.75)), 2),
        "p90_days": round(float(np.quantile(gaps_days, 0.90)), 2),
        "p95_days": round(float(np.quantile(gaps_days, 0.95)), 2),
        "max_days": round(float(np.max(gaps_days)), 2),
        "prob_gap_gt_7d_pct": round(float(np.mean(gaps_days > 7.0)) * 100.0, 2),
    }


def forecast_sprt_time_to_decision(
    r_multiples: Sequence[float],
    *,
    trades_per_month: float,
    alpha: float = 0.05,
    beta: float = 0.10,
    draws: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap trade sequences to estimate months needed for SPRT to reach a decision."""
    arr = np.asarray([float(x) for x in r_multiples if math.isfinite(float(x))], dtype=np.float64)
    if arr.size < 10 or trades_per_month <= 0:
        return {"median_trades": 0, "median_months": 0.0, "p90_months": 0.0}
    mu = float(np.mean(arr))
    sd = max(float(np.std(arr, ddof=1)), 1e-6)
    h1_mu = max(0.15, abs(mu))
    upper = math.log((1.0 - beta) / alpha)
    lower = math.log(beta / (1.0 - alpha))
    rng = np.random.default_rng(seed)
    counts = []
    for _ in range(int(draws)):
        llr = 0.0
        for step in range(1, 601):
            r = float(rng.choice(arr))
            llr += (h1_mu / (sd ** 2)) * (r - 0.5 * h1_mu)
            if llr >= upper or llr <= lower:
                counts.append(step)
                break
        else:
            counts.append(600)
    med_tr = float(np.quantile(counts, 0.50))
    p90_tr = float(np.quantile(counts, 0.90))
    return {
        "median_trades": int(med_tr),
        "p90_trades": int(p90_tr),
        "median_months": round(med_tr / float(trades_per_month), 2),
        "p90_months": round(p90_tr / float(trades_per_month), 2),
    }


def compute_sizing_sensitivity_table(
    candles_4h: pd.DataFrame,
    signals: Sequence[Mapping[str, Any]],
    *,
    grid: Sequence[tuple[float, float, float | None]] = (
        (0.01, 0.05, 500.0),
        (0.01, 0.25, 500.0),
        (0.01, 0.25, None),
        (0.015, 0.25, None),
    ),
) -> list[dict[str, Any]]:
    """Compare realized risk, expectancy, and drawdown across risk/notional/tier-cap settings."""
    rows = []
    for rf, mnf, tcap in grid:
        res = run_live_sized_exit_variant_replay(
            candles_4h, signals, risk_fraction=rf, max_notional_fraction=mnf, tier_cap_usdc=tcap
        )
        rows.append({
            "risk_fraction": rf,
            "max_notional_fraction": mnf,
            "tier_cap_usdc": tcap,
            "trade_count": res["trade_count"],
            "avg_realized_risk_pct": res["avg_realized_risk_pct"],
            "notional_cap_bound_pct": res["notional_cap_bound_pct"],
            "expectancy_r": res["expectancy_r"],
            "profit_factor": res["profit_factor"],
            "live_sized_max_drawdown_pct": res["live_sized_max_drawdown_pct"],
            "ending_equity_usdc": res["ending_equity_usdc"],
        })
    return rows


def compute_cscv_pbo(
    strategy_returns_matrix: np.ndarray,
    *,
    num_slices: int = 8,
) -> dict[str, Any]:
    """Compute Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting."""
    mat = np.asarray(strategy_returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < num_slices * 2 or mat.shape[1] < 2:
        return {"pbo": 1.0, "combinations": 0, "verdict": "INSUFFICIENT_DATA"}
    if num_slices % 2 != 0:
        num_slices -= 1

    slices = np.array_split(mat, num_slices, axis=0)
    half = num_slices // 2
    logits: list[float] = []
    overfit_count = 0
    total_combos = 0

    for is_idx in itertools.combinations(range(num_slices), half):
        oos_idx = [i for i in range(num_slices) if i not in is_idx]
        is_mat = np.vstack([slices[i] for i in is_idx])
        oos_mat = np.vstack([slices[i] for i in oos_idx])

        is_sr = np.mean(is_mat, axis=0) / np.clip(np.std(is_mat, axis=0, ddof=1), 1e-9, None)
        oos_sr = np.mean(oos_mat, axis=0) / np.clip(np.std(oos_mat, axis=0, ddof=1), 1e-9, None)
        best_col = int(np.argmax(is_sr))
        rank = float(np.sum(oos_sr <= oos_sr[best_col])) / float(mat.shape[1] + 1)
        if rank <= 0.5:
            overfit_count += 1
        logits.append(math.log(max(rank, 1e-6) / max(1.0 - rank, 1e-6)))
        total_combos += 1

    pbo = overfit_count / max(1, total_combos)
    return {
        "pbo": round(float(pbo), 4),
        "combinations": total_combos,
        "median_logit": round(float(np.median(logits)), 4) if logits else 0.0,
        "verdict": "LOW_OVERFIT_RISK" if pbo < 0.30 else ("MODERATE_OVERFIT_RISK" if pbo < 0.50 else "HIGH_OVERFIT_RISK"),
    }


def _aggregate_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    if df_1h.empty:
        return pd.DataFrame()
    g = df_1h.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").copy()
    g["bucket_4h_ms"] = (g["timestamp_ms"] // FOUR_HOURS_MS) * FOUR_HOURS_MS
    agg = (
        g.groupby("bucket_4h_ms", as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .rename(columns={"bucket_4h_ms": "timestamp_ms"})
    )
    return agg


def fetch_paginated_4h_mainnet_cache(
    instruments: Sequence[str],
    *,
    start_ms: int,
    end_ms: int,
    cache_path: Path = ROOT / "data" / "offline_replay_cache" / "deribit_4h_multiyear.parquet",
) -> pd.DataFrame:
    """Fetch paginated unauthenticated Deribit Mainnet 1H/4H candles, aggregate to 4H, and cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    client = MainnetPublicClient()
    frames: list[pd.DataFrame] = []
    chunk_ms = 30 * 86_400_000  # 30-day chunks (~720 1H bars per call)

    for inst in instruments:
        rows_1h = []
        cur = int(start_ms)
        while cur < end_ms:
            nxt = min(end_ms, cur + chunk_ms)
            try:
                res = client.public_get(
                    "/public/get_tradingview_chart_data",
                    {
                        "instrument_name": inst,
                        "start_timestamp": cur,
                        "end_timestamp": nxt,
                        "resolution": "60",
                    },
                )
            except Exception:
                cur = nxt
                continue
            ticks = list((res or {}).get("ticks") or [])
            opens = list((res or {}).get("open") or [])
            highs = list((res or {}).get("high") or [])
            lows = list((res or {}).get("low") or [])
            closes = list((res or {}).get("close") or [])
            vols = list((res or {}).get("volume") or [])
            for t, o, h, l, c, v in zip(ticks, opens, highs, lows, closes, vols):
                rows_1h.append({
                    "timestamp_ms": int(t),
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": float(v),
                })
            cur = nxt
            time.sleep(0.05)
        if rows_1h:
            df_4h = _aggregate_1h_to_4h(pd.DataFrame(rows_1h))
            if not df_4h.empty:
                df_4h["instrument_name"] = inst
                df_4h["is_proxy_inverse"] = bool(inst.endswith("-PERPETUAL") and "_USDC-" not in inst)
                df_4h["is_pre_usdc_launch"] = df_4h["timestamp_ms"] < USDC_PERP_LAUNCH_MS
                frames.append(df_4h)

    full = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not full.empty:
        full.to_parquet(cache_path, index=False)
    return full


def generate_symmetric_f09_signals_from_cache(
    candles_4h: pd.DataFrame,
    *,
    donchian_window: int = 40,
    stop_atr_mult: float = 2.0,
    btc_instrument: str = "BTC_USDC-PERPETUAL",
) -> list[dict[str, Any]]:
    """Generate strictly causal symmetric F09 Donchian+EMA200 signals from cached 4H bars."""
    nm = compute_near_miss_telemetry(candles_4h, donchian_window=donchian_window, btc_instrument=btc_instrument)
    if nm.empty:
        return []
    sigs: list[dict[str, Any]] = []
    for row in nm.itertuples(index=False):
        if not (np.isfinite(row.atr) and row.atr > 0 and np.isfinite(row.dc_high) and np.isfinite(row.dc_low)):
            continue
        if not np.isfinite(row.btc_dist_ema200_atr):
            continue
        if row.close > row.dc_high and row.asset_dist_ema200_atr > 0 and row.btc_dist_ema200_atr > 0:
            sigs.append({
                "instrument_name": row.instrument_name,
                "side": "BUY",
                "timestamp_ms": int(row.timestamp_ms),
                "stop_price": float(row.close) - stop_atr_mult * float(row.atr),
                "btc_dist_ema200_atr": round(float(row.btc_dist_ema200_atr), 3),
            })
        elif row.close < row.dc_low and row.asset_dist_ema200_atr < 0 and row.btc_dist_ema200_atr < 0:
            sigs.append({
                "instrument_name": row.instrument_name,
                "side": "SELL",
                "timestamp_ms": int(row.timestamp_ms),
                "stop_price": float(row.close) + stop_atr_mult * float(row.atr),
                "btc_dist_ema200_atr": round(float(row.btc_dist_ema200_atr), 3),
            })
    return sigs


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-and-run", action="store_true", help="Fetch multi-year Deribit 4H history and run replay report")
    ap.add_argument("--years", type=float, default=2.5, help="Years of 4H history to fetch")
    args = ap.parse_args()
    if not args.fetch_and_run:
        print(json.dumps({"status": "READY_OFFLINE_REPLAY"}, indent=2))
        return 0

    now_ms = int(time.time() * 1000)
    start_ms = now_ms - int(args.years * 365.25 * 86400 * 1000)
    usdc_insts = [
        "BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL",
        "XRP_USDC-PERPETUAL", "DOGE_USDC-PERPETUAL", "AVAX_USDC-PERPETUAL",
        "LINK_USDC-PERPETUAL", "ADA_USDC-PERPETUAL", "NEAR_USDC-PERPETUAL",
        "SUI_USDC-PERPETUAL", "BTC-PERPETUAL", "ETH-PERPETUAL",
    ]
    df = fetch_paginated_4h_mainnet_cache(usdc_insts, start_ms=start_ms, end_ms=now_ms)
    sigs = generate_symmetric_f09_signals_from_cache(df, donchian_window=40, stop_atr_mult=2.0)
    base_live_cap = run_live_sized_exit_variant_replay(df, sigs, risk_fraction=0.01, max_notional_fraction=0.25, tier_cap_usdc=500.0)
    base_uncapped = run_live_sized_exit_variant_replay(df, sigs, risk_fraction=0.01, max_notional_fraction=0.25, tier_cap_usdc=None)
    part_1r = run_live_sized_exit_variant_replay(df, sigs, risk_fraction=0.01, max_notional_fraction=0.25, tier_cap_usdc=None, exit_variant="partial_1r_plus_trail")
    time_stop = run_live_sized_exit_variant_replay(df, sigs, risk_fraction=0.01, max_notional_fraction=0.25, tier_cap_usdc=None, exit_variant="time_stop_n_bars")

    span_months = max(1.0, (df["timestamp_ms"].max() - df["timestamp_ms"].min()) / (30.4375 * 86400 * 1000)) if not df.empty else 1.0
    tpm = base_uncapped["trade_count"] / span_months
    dry_curve = compute_dry_spell_survival_curve([s["timestamp_ms"] for s in sigs])
    sprt_fc = forecast_sprt_time_to_decision([t["r_multiple"] for t in base_uncapped["trades"]], trades_per_month=tpm)
    sens = compute_sizing_sensitivity_table(df, sigs)

    summary = {
        "bars_cached": len(df),
        "instruments_cached": int(df["instrument_name"].nunique()) if not df.empty else 0,
        "span_months": round(span_months, 2),
        "signals_generated": len(sigs),
        "trades_per_month": round(tpm, 2),
        "dry_spell_survival_curve": dry_curve,
        "sprt_time_to_decision": sprt_fc,
        "baseline_tier_cap_500": {k: v for k, v in base_live_cap.items() if k != "trades"},
        "baseline_uncapped_25pct": {k: v for k, v in base_uncapped.items() if k != "trades"},
        "exit_partial_1r_trail": {k: v for k, v in part_1r.items() if k != "trades"},
        "exit_time_stop_12bars": {k: v for k, v in time_stop.items() if k != "trades"},
        "sizing_sensitivity_table": sens,
    }
    out_path = ROOT / "research" / "f09_long_history_replay_report.json"
    out_path.write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
