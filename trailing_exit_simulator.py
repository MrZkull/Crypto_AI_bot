"""Strictly causal non-overlapping simulator with break-even & ATR trailing stops.

Edge-case guarantees:
  - Entries fill at bar `i+1` open (never bar `i` close).
  - Stop-loss checks on bar `k` ALWAYS use the stop price active entering bar `k`.
  - Break-even and trailing ratchets updated from bar `k` take effect strictly
    on bar `k+1` onward (zero intra-bar path lookahead).
  - Stop prices only move monotonically in favor of the trade (never widen risk).
  - Signed hourly funding is accrued over every bar held.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


def simulate_trailing_non_overlapping_trades(
    df_inst: pd.DataFrame,
    side_signals: np.ndarray,
    *,
    horizon_bars: int = 48,
    sl_atr_mult: float = 2.0,
    tp_atr_mult: Optional[float] = None,
    breakeven_trigger_atr: Optional[float] = 1.5,
    trail_atr_mult: Optional[float] = 2.5,
    round_trip_cost_bps: float = 21.0,
    bar_hours: float = 4.0,
    cooldown_bars: int = 1,
    feature_cols: Sequence[str] = (),
) -> pd.DataFrame:
    n = len(df_inst)
    opens = df_inst["open"].to_numpy(dtype=float)
    highs = df_inst["high"].to_numpy(dtype=float)
    lows = df_inst["low"].to_numpy(dtype=float)
    closes = df_inst["close"].to_numpy(dtype=float)
    atrs = df_inst["atr"].to_numpy(dtype=float)
    atr_pcts = df_inst["atr_pct"].to_numpy(dtype=float)
    fund1h = df_inst["funding_1h"].to_numpy(dtype=float) if "funding_1h" in df_inst.columns else np.zeros(n, dtype=float)
    ts_arr = df_inst["timestamp_ms"].to_numpy(dtype=np.int64)
    inst_name = str(df_inst["instrument_name"].iloc[0]) if n else ""

    rt_cost_frac = float(round_trip_cost_bps) / 10000.0
    feat_matrix = df_inst[list(feature_cols)].to_numpy(dtype=float) if feature_cols else None

    rows = []
    i = 0
    while i < n - 1:
        side = int(side_signals[i])
        if side == 0:
            i += 1
            continue
        atr_val = atrs[i]
        atr_pct_val = atr_pcts[i]
        entry = opens[i + 1]
        if (
            not np.isfinite(atr_val) or atr_val <= 0.0
            or not np.isfinite(atr_pct_val) or atr_pct_val <= 0.0
            or not np.isfinite(entry) or entry <= 0.0
        ):
            i += 1
            continue

        init_sl_dist = sl_atr_mult * atr_val
        active_sl = (entry - init_sl_dist) if side == 1 else (entry + init_sl_dist)
        tp_px = None
        if tp_atr_mult is not None:
            tp_px = (entry + tp_atr_mult * atr_val) if side == 1 else (entry - tp_atr_mult * atr_val)

        sl_dist_frac = init_sl_dist / entry
        be_price = entry * (1.0 + rt_cost_frac) if side == 1 else entry * (1.0 - rt_cost_frac)
        best_extreme = entry
        be_armed = False

        end_k = min(n - 1, i + horizon_bars)
        exit_px = closes[i + 1]
        exit_k = i + 1
        exit_reason = "TIME"
        cum_fund = 0.0

        for k in range(i + 1, end_k + 1):
            exit_k = k
            cum_fund += float(fund1h[k]) * bar_hours * (1.0 if side == 1 else -1.0)

            # 1. Check stop-loss using ONLY the stop active BEFORE bar k
            sl_hit = (lows[k] <= active_sl) if side == 1 else (highs[k] >= active_sl)
            tp_hit = False
            if tp_px is not None:
                tp_hit = (highs[k] >= tp_px) if side == 1 else (lows[k] <= tp_px)

            if sl_hit:
                # Gap-through protection: if bar k opens worse than active_sl, fill at open[k]
                if side == 1:
                    exit_px = min(active_sl, opens[k])
                else:
                    exit_px = max(active_sl, opens[k])
                exit_reason = "TRAIL_OR_BE_SL" if be_armed else "SL"
                break
            if tp_hit:
                exit_px = tp_px
                exit_reason = "TP"
                break

            exit_px = closes[k]

            # 2. Update break-even & trailing stop AFTER bar k completes (applies to bar k+1+)
            bar_atr = atrs[k] if (np.isfinite(atrs[k]) and atrs[k] > 0.0) else atr_val
            if side == 1:
                if highs[k] > best_extreme:
                    best_extreme = highs[k]
                if breakeven_trigger_atr is not None and (best_extreme - entry) >= breakeven_trigger_atr * atr_val:
                    be_armed = True
                    active_sl = max(active_sl, be_price)
                if trail_atr_mult is not None and (best_extreme - entry) >= atr_val:
                    cand_sl = best_extreme - trail_atr_mult * bar_atr
                    if cand_sl > active_sl:
                        active_sl = cand_sl
                        if active_sl >= entry:
                            be_armed = True
            else:
                if lows[k] < best_extreme:
                    best_extreme = lows[k]
                if breakeven_trigger_atr is not None and (entry - best_extreme) >= breakeven_trigger_atr * atr_val:
                    be_armed = True
                    active_sl = min(active_sl, be_price)
                if trail_atr_mult is not None and (entry - best_extreme) >= atr_val:
                    cand_sl = best_extreme + trail_atr_mult * bar_atr
                    if cand_sl < active_sl:
                        active_sl = cand_sl
                        if active_sl <= entry:
                            be_armed = True

        gross_ret = ((exit_px - entry) / entry) * (1.0 if side == 1 else -1.0)
        net_ret = gross_ret - rt_cost_frac - cum_fund
        r_multiple = net_ret / max(1e-6, sl_dist_frac + rt_cost_frac)

        row = {
            "instrument_name": inst_name,
            "entry_timestamp_ms": int(ts_arr[i + 1]),
            "exit_timestamp_ms": int(ts_arr[exit_k]),
            "signal_timestamp_ms": int(ts_arr[i]),
            "side": side,
            "sl_dist_frac": sl_dist_frac,
            "gross_ret": gross_ret,
            "funding_drag": cum_fund,
            "cost_drag": rt_cost_frac,
            "net_ret": net_ret,
            "r_multiple": r_multiple,
            "exit_reason": exit_reason,
            "bars_held": int(exit_k - i),
            "meta_label": 1 if net_ret > 0.0 else 0,
        }
        if feat_matrix is not None:
            for j, col in enumerate(feature_cols):
                row[col] = float(feat_matrix[i, j])
        rows.append(row)

        i = exit_k + max(0, int(cooldown_bars))

    return pd.DataFrame(rows)
