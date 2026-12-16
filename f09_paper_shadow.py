"""Deterministic Mainnet-data paper shadow simulator & PSR promotion evaluator for F09."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def compute_probabilistic_sharpe_ratio(
    returns: Sequence[float],
    *,
    benchmark_sr: float = 0.0,
    periods_per_year: float = 2190.0,
) -> float:
    """Compute Probabilistic Sharpe Ratio (PSR) in [0, 1] using sample skew & kurtosis."""
    arr = np.asarray([float(x) for x in returns if math.isfinite(float(x))], dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr_per_bar = float(np.mean(arr)) / std
    sr_ann = sr_per_bar * math.sqrt(float(periods_per_year))
    sr_bench_per_bar = float(benchmark_sr) / math.sqrt(float(periods_per_year))

    centered = arr - float(np.mean(arr))
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skew = m3 / (m2 ** 1.5) if m2 > 0 else 0.0
    kurt = m4 / (m2 ** 2) if m2 > 0 else 3.0

    denom_sq = 1.0 - skew * sr_per_bar + ((kurt - 1.0) / 4.0) * (sr_per_bar ** 2)
    if denom_sq <= 1e-12:
        return 0.0
    z = ((sr_per_bar - sr_bench_per_bar) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
    psr = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return round(max(0.0, min(1.0, float(psr))), 6)


def simulate_mainnet_paper_shadow(
    candles_4h: pd.DataFrame,
    signals: Sequence[Mapping[str, Any]],
    *,
    cost_bps: float = 21.0,
    cost_bps_by_instrument: Mapping[str, float] | None = None,
    prospective_clock_start_ms: int | None = None,
    max_hold_bars: int = 48,
    min_trades_for_gate: int = 80,
) -> dict[str, Any]:
    """Simulate next-bar-open fills on Mainnet 4H bars with taker cost + slippage."""
    trades: list[dict[str, Any]] = []
    if candles_4h is None or candles_4h.empty or not signals:
        return {
            "source": "DETERMINISTIC_MAINNET_PAPER_SHADOW",
            "fill_model": "next_bar_open",
            "cost_bps": float(cost_bps),
            "trade_count": 0,
            "promotion_verdict": "INSUFFICIENT_EVIDENCE",
            "psr": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "trades": trades,
        }

    by_inst: dict[str, pd.DataFrame] = {}
    for inst, grp in candles_4h.groupby("instrument_name", sort=False):
        by_inst[str(inst)] = grp.sort_values("timestamp_ms").reset_index(drop=True)

    for sig in signals:
        inst = str(sig.get("instrument_name", ""))
        side = str(sig.get("side", "")).upper()
        sig_ts = int(sig.get("timestamp_ms", 0))
        if prospective_clock_start_ms is not None and sig_ts < int(prospective_clock_start_ms):
            continue
        inst_cost_bps = float((cost_bps_by_instrument or {}).get(inst, cost_bps))
        cost_frac = inst_cost_bps / 10000.0
        stop_px = float(sig.get("stop_price", 0.0) or 0.0)
        df = by_inst.get(inst)
        if df is None or side not in ("BUY", "SELL") or stop_px <= 0.0:
            continue
        ts_arr = df["timestamp_ms"].to_numpy(dtype=np.int64)
        idx_matches = np.where(ts_arr == sig_ts)[0]
        if idx_matches.size == 0:
            continue
        entry_idx = int(idx_matches[0]) + 1
        if entry_idx >= len(df):
            continue

        entry_open = float(df["open"].iloc[entry_idx])
        if entry_open <= 0.0:
            continue
        # Adverse slippage + taker fee applied on entry and exit
        entry_fill = entry_open * (1.0 + cost_frac * 0.5) if side == "BUY" else entry_open * (1.0 - cost_frac * 0.5)
        exit_idx = min(len(df) - 1, entry_idx + int(max_hold_bars))
        exit_px = float(df["close"].iloc[exit_idx])
        exit_reason = "MAX_HOLD_BARS"

        risk_dist = abs(entry_fill - stop_px)
        atr_val = float(sig.get("atr") or 0.0)
        if atr_val <= 0.0 and len(df) >= 15 and entry_idx >= 14:
            sub_df = df.iloc[max(0, entry_idx - 14):entry_idx + 1]
            pc = sub_df["close"].shift(1)
            tr = pd.concat([
                (sub_df["high"] - sub_df["low"]).abs(),
                (sub_df["high"] - pc).abs(),
                (sub_df["low"] - pc).abs(),
            ], axis=1).max(axis=1)
            atr_val = float(tr.dropna().tail(14).mean() or 0.0)
        cur_stop = stop_px
        be_armed = False
        peak_high = entry_fill
        trough_low = entry_fill
        worst_adverse = 0.0
        best_favorable = 0.0
        for j in range(entry_idx, exit_idx + 1):
            low_j = float(df["low"].iloc[j])
            high_j = float(df["high"].iloc[j])
            if side == "BUY":
                worst_adverse = max(worst_adverse, max(0.0, entry_fill - low_j))
                best_favorable = max(best_favorable, max(0.0, high_j - entry_fill))
                if low_j <= cur_stop:
                    exit_px = cur_stop
                    exit_reason = "TRAILING_STOP" if be_armed else "STOP_LOSS"
                    break
                if atr_val > 0.0:
                    peak_high = max(peak_high, high_j)
                    if not be_armed and high_j >= entry_fill + 1.5 * atr_val:
                        cur_stop = max(cur_stop, entry_fill)
                        be_armed = True
                    if be_armed:
                        cur_stop = max(cur_stop, peak_high - 2.5 * atr_val)
            else:
                worst_adverse = max(worst_adverse, max(0.0, high_j - entry_fill))
                best_favorable = max(best_favorable, max(0.0, entry_fill - low_j))
                if high_j >= cur_stop:
                    exit_px = cur_stop
                    exit_reason = "TRAILING_STOP" if be_armed else "STOP_LOSS"
                    break
                if atr_val > 0.0:
                    trough_low = min(trough_low, low_j)
                    if not be_armed and low_j <= entry_fill - 1.5 * atr_val:
                        cur_stop = min(cur_stop, entry_fill)
                        be_armed = True
                    if be_armed:
                        cur_stop = min(cur_stop, trough_low + 2.5 * atr_val)

        gross_ret = ((exit_px - entry_fill) / entry_fill) if side == "BUY" else ((entry_fill - exit_px) / entry_fill)
        net_ret = gross_ret - (cost_frac * 0.5)
        risk_frac = (risk_dist / entry_fill) if entry_fill > 0 and risk_dist > 0 else 0.0
        r_mult = (net_ret / risk_frac) if risk_frac > 1e-9 else 0.0
        mae_r = (worst_adverse / risk_dist) if risk_dist > 1e-9 else 0.0
        mfe_r = (best_favorable / risk_dist) if risk_dist > 1e-9 else 0.0
        trades.append({
            "signal_key": sig.get("signal_key", ""),
            "instrument_name": inst,
            "side": side,
            "entry_fill": round(entry_fill, 6),
            "stop_price": round(stop_px, 6),
            "exit_price": round(exit_px, 6),
            "exit_reason": exit_reason,
            "net_return": round(float(net_ret), 6),
            "r_multiple": round(float(r_mult), 4),
            "mae_r": round(float(mae_r), 4),
            "mfe_r": round(float(mfe_r), 4),
        })

    rets = [t["net_return"] for t in trades]
    wins = sum(r for r in rets if r > 0)
    losses = abs(sum(r for r in rets if r < 0))
    pf = round(wins / losses, 4) if losses > 0 else (999.0 if wins > 0 else 0.0)
    eq_curve = np.cumprod(1.0 + np.asarray(rets, dtype=np.float64)) if rets else np.array([1.0])
    peaks = np.maximum.accumulate(eq_curve)
    mdd_pct = round(float(np.max((peaks - eq_curve) / peaks)) * 100.0, 2) if rets else 0.0
    psr = compute_probabilistic_sharpe_ratio(rets)
    verdict = "INSUFFICIENT_EVIDENCE" if len(trades) < int(min_trades_for_gate) else "READY_FOR_GATE_CHECK"

    r_vals = [float(t["r_multiple"]) for t in trades]
    win_rs = [r for r in r_vals if r > 0.0]
    loss_rs = [abs(r) for r in r_vals if r <= 0.0]
    win_rate_pct = round((len(win_rs) / len(r_vals)) * 100.0, 2) if r_vals else 0.0
    avg_win_r = round(float(np.mean(win_rs)), 4) if win_rs else 0.0
    avg_loss_r = round(float(np.mean(loss_rs)), 4) if loss_rs else 0.0
    payoff_ratio = round(avg_win_r / avg_loss_r, 4) if avg_loss_r > 1e-9 else 0.0
    expectancy_r = round(float(np.mean(r_vals)), 4) if r_vals else 0.0
    # Risk-sized equity curve (1% risk per trade, matching live constitution bounds)
    sized_rets = [max(-0.02, r * 0.01) for r in r_vals]
    sized_eq = np.cumprod(1.0 + np.asarray(sized_rets, dtype=np.float64)) if sized_rets else np.array([1.0])
    sized_peaks = np.maximum.accumulate(sized_eq)
    sized_mdd_pct = round(float(np.max((sized_peaks - sized_eq) / sized_peaks)) * 100.0, 2) if sized_rets else 0.0

    return {
        "source": "DETERMINISTIC_MAINNET_PAPER_SHADOW",
        "fill_model": "next_bar_open",
        "cost_bps": float(cost_bps),
        "trade_count": len(trades),
        "win_rate_pct": win_rate_pct,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "payoff_ratio": payoff_ratio,
        "expectancy_r": expectancy_r,
        "promotion_verdict": verdict,
        "psr": psr,
        "profit_factor": pf,
        "max_drawdown_pct": mdd_pct,
        "risk_sized_max_drawdown_pct": sized_mdd_pct,
        "trades": trades,
    }
