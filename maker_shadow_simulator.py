"""Stage P-C: Passive post-only maker fill & adverse-selection shadow simulator.

Compares Taker+Taker execution against Post-Only Maker Entry + Taker Exit on
identical signals, measuring fill rate, missed-move opportunity cost, and the
adverse-selection gap between filled vs. unfilled signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_post_only_vs_taker(
    df: pd.DataFrame,
    side_signals: np.ndarray,
    *,
    wait_bars: int = 2,
    horizon_bars: int = 12,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.25,
    maker_fee_bps: float = 1.5,
    taker_fee_bps: float = 3.5,
    taker_slip_bps: float = 5.0,
    spread_bps: float = 4.0,
    bar_hours: float = 1.0,
) -> dict:
    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    fund1h = df["funding_1h"].to_numpy(dtype=float) if "funding_1h" in df.columns else np.zeros(n, dtype=float)
    inst_arr = df["instrument_name"].astype(str).to_numpy()

    # Taker+Taker: 2*(taker_fee + half_spread + taker_slip)
    taker_rt_frac = (2.0 * (taker_fee_bps + 0.5 * spread_bps + taker_slip_bps)) / 10000.0
    # Maker entry + Taker exit: maker_fee + (taker_fee + half_spread + taker_slip)
    maker_rt_frac = (maker_fee_bps + taker_fee_bps + 0.5 * spread_bps + taker_slip_bps) / 10000.0

    taker_all: list[float] = []
    maker_filled_rets: list[float] = []
    taker_on_filled: list[float] = []
    taker_on_unfilled: list[float] = []

    def _run_barrier(start_idx: int, side: int, entry_px: float, atr_val: float, cost_frac: float) -> float:
        tp_px = entry_px + tp_atr_mult * atr_val if side == 1 else entry_px - tp_atr_mult * atr_val
        sl_px = entry_px - sl_atr_mult * atr_val if side == 1 else entry_px + sl_atr_mult * atr_val
        end_k = min(n - 1, start_idx + horizon_bars - 1)
        exit_px = closes[start_idx]
        cum_fund = 0.0
        for k in range(start_idx, end_k + 1):
            if inst_arr[k] != inst_arr[start_idx]:
                break
            cum_fund += float(fund1h[k]) * bar_hours * (1.0 if side == 1 else -1.0)
            sl_hit = (lows[k] <= sl_px) if side == 1 else (highs[k] >= sl_px)
            tp_hit = (highs[k] >= tp_px) if side == 1 else (lows[k] <= tp_px)
            if sl_hit:
                exit_px = sl_px
                break
            if tp_hit:
                exit_px = tp_px
                break
            exit_px = closes[k]
        gross = ((exit_px - entry_px) / entry_px) * (1.0 if side == 1 else -1.0)
        return gross - cost_frac - cum_fund

    for i in range(n - 1):
        side = int(side_signals[i])
        if side == 0 or inst_arr[i] != inst_arr[i + 1]:
            continue
        atr_val = atrs[i]
        entry_open = opens[i + 1]
        if not np.isfinite(atr_val) or atr_val <= 0.0 or not np.isfinite(entry_open) or entry_open <= 0.0:
            continue

        # 1. Counterfactual Taker+Taker return
        t_ret = _run_barrier(i + 1, side, entry_open, atr_val, taker_rt_frac)
        taker_all.append(t_ret)

        # 2. Passive Post-Only Maker limit resting at entry_open for up to wait_bars.
        # Strict penetration + positive volume required (prevents optimistic touch-only fills).
        fill_bar = None
        for k in range(i + 1, min(n, i + 1 + max(1, wait_bars))):
            if inst_arr[k] != inst_arr[i]:
                break
            if vols[k] <= 0.0:
                continue
            if (side == 1 and lows[k] < entry_open) or (side == -1 and highs[k] > entry_open):
                fill_bar = k
                break

        if fill_bar is not None:
            m_ret = _run_barrier(fill_bar, side, entry_open, atr_val, maker_rt_frac)
            maker_filled_rets.append(m_ret)
            taker_on_filled.append(t_ret)
        else:
            taker_on_unfilled.append(t_ret)

    total = len(taker_all)
    filled_n = len(maker_filled_rets)
    unfilled_n = len(taker_on_unfilled)
    fill_rate = (filled_n / float(total)) if total else 0.0
    mean_taker_all_bps = float(np.mean(taker_all) * 10000.0) if total else 0.0
    mean_maker_filled_bps = float(np.mean(maker_filled_rets) * 10000.0) if filled_n else 0.0
    mean_taker_filled_bps = float(np.mean(taker_on_filled) * 10000.0) if filled_n else 0.0
    mean_taker_unfilled_bps = float(np.mean(taker_on_unfilled) * 10000.0) if unfilled_n else 0.0
    # Positive gap means missed signals performed BETTER than filled signals (adverse selection)
    adverse_selection_gap_bps = mean_taker_unfilled_bps - mean_taker_filled_bps

    return {
        "total_signals": total,
        "maker_filled_count": filled_n,
        "maker_unfilled_count": unfilled_n,
        "maker_fill_rate_pct": round(fill_rate * 100.0, 2),
        "taker_all_expectancy_bps": round(mean_taker_all_bps, 2),
        "maker_filled_expectancy_bps": round(mean_maker_filled_bps, 2),
        "taker_on_filled_expectancy_bps": round(mean_taker_filled_bps, 2),
        "taker_on_unfilled_expectancy_bps": round(mean_taker_unfilled_bps, 2),
        "adverse_selection_gap_bps": round(adverse_selection_gap_bps, 2),
        "adverse_selection_detected": bool(unfilled_n > 0 and filled_n > 0 and adverse_selection_gap_bps > 0.0),
    }
