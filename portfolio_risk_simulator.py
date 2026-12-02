"""Non-overlapping per-instrument simulator, 1%-risk portfolio sizer, and
strict calendar-timestamp purged walk-forward + EV-calibrated meta-filter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from purged_cpcv_validator import compute_deflated_sharpe_ratio


@dataclass(frozen=True)
class TimestampPurgedSplit:
    split_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    test_start_ms: int
    test_end_ms: int


def simulate_non_overlapping_instrument_trades(
    df_inst: pd.DataFrame,
    side_signals: np.ndarray,
    *,
    horizon_bars: int = 12,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.25,
    round_trip_cost_bps: float = 21.0,
    bar_hours: float = 1.0,
    cooldown_bars: int = 1,
    feature_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Strictly non-overlapping causal simulator for a single sorted instrument.

    Enters at bar i+1 open, resolves SL before TP on intra-bar ties, deducts
    round-trip cost + signed funding, and suppresses new entries until exit_k + cooldown.
    """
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

        tp_px = entry + tp_atr_mult * atr_val if side == 1 else entry - tp_atr_mult * atr_val
        sl_px = entry - sl_atr_mult * atr_val if side == 1 else entry + sl_atr_mult * atr_val
        sl_dist_frac = abs(entry - sl_px) / entry

        end_k = min(n - 1, i + horizon_bars)
        exit_px = closes[i + 1]
        exit_k = i + 1
        exit_reason = "TIME"
        cum_fund = 0.0

        for k in range(i + 1, end_k + 1):
            exit_k = k
            cum_fund += float(fund1h[k]) * bar_hours * (1.0 if side == 1 else -1.0)
            sl_hit = (lows[k] <= sl_px) if side == 1 else (highs[k] >= sl_px)
            tp_hit = (highs[k] >= tp_px) if side == 1 else (lows[k] <= tp_px)
            if sl_hit:
                exit_px = sl_px
                exit_reason = "SL"
                break
            if tp_hit:
                exit_px = tp_px
                exit_reason = "TP"
                break
            exit_px = closes[k]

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

        # Jump past exit bar + cooldown (strict non-overlapping execution)
        i = exit_k + max(0, int(cooldown_bars))

    return pd.DataFrame(rows)


def evaluate_risk_sized_portfolio(
    trades_df: pd.DataFrame,
    *,
    risk_per_trade: float = 0.01,
    max_notional_weight: float = 0.25,
    max_concurrent_positions: int = 4,
    n_trials: int = 1,
) -> dict:
    """Simulate a realistic 1%-risk-per-trade portfolio respecting max_concurrent_positions."""
    if trades_df is None or trades_df.empty:
        return {
            "trades_taken": 0, "trades_skipped_capacity": 0, "win_rate": 0.0,
            "avg_r_multiple": 0.0, "expectancy_bps_raw": 0.0, "profit_factor": 0.0,
            "total_return_pct": 0.0, "max_drawdown_pct": 0.0, "cagr_pct": 0.0,
            "sharpe_annualized": 0.0, "deflated_sharpe_ratio": 0.0,
        }

    df = trades_df.sort_values(["entry_timestamp_ms", "instrument_name"]).reset_index(drop=True)
    active_exits: list[int] = []
    port_rets: list[float] = []
    raw_rets: list[float] = []
    r_mults: list[float] = []
    skipped_cap = 0

    for row in df.itertuples(index=False):
        entry_ts = int(row.entry_timestamp_ms)
        exit_ts = int(row.exit_timestamp_ms)
        active_exits = [ts for ts in active_exits if ts > entry_ts]
        if len(active_exits) >= max_concurrent_positions:
            skipped_cap += 1
            continue
        active_exits.append(exit_ts)
        denom = max(1e-6, float(row.sl_dist_frac) + float(row.cost_drag))
        weight = min(float(max_notional_weight), float(risk_per_trade) / denom)
        p_ret = max(-0.20, min(0.50, weight * float(row.net_ret)))
        port_rets.append(p_ret)
        raw_rets.append(float(row.net_ret))
        r_mults.append(float(row.r_multiple))

    n = len(port_rets)
    if n == 0:
        return {
            "trades_taken": 0, "trades_skipped_capacity": skipped_cap, "win_rate": 0.0,
            "avg_r_multiple": 0.0, "expectancy_bps_raw": 0.0, "profit_factor": 0.0,
            "total_return_pct": 0.0, "max_drawdown_pct": 0.0, "cagr_pct": 0.0,
            "sharpe_annualized": 0.0, "deflated_sharpe_ratio": 0.0,
        }

    arr = np.asarray(port_rets, dtype=float)
    raw_arr = np.asarray(raw_rets, dtype=float)
    r_arr = np.asarray(r_mults, dtype=float)

    equity = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0.0, peak, 1.0)
    max_dd = float(np.max(dd)) if dd.size else 0.0
    final_eq = float(equity[-1])

    span_ms = max(1, int(df["exit_timestamp_ms"].max()) - int(df["entry_timestamp_ms"].min()))
    years = max(0.05, span_ms / (365.25 * 24.0 * 3600.0 * 1000.0))
    cagr = (final_eq ** (1.0 / years) - 1.0) if final_eq > 0.0 else -1.0
    trades_per_year = max(1.0, n / years)

    mean_p = float(np.mean(arr))
    std_p = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sr_trade = (mean_p / std_p) if std_p > 1e-12 else 0.0
    sr_ann = sr_trade * math.sqrt(trades_per_year)

    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    gross_w = float(np.sum(wins))
    gross_l = float(abs(np.sum(losses)))
    pf = (gross_w / gross_l) if gross_l > 1e-12 else (99.0 if gross_w > 0 else 0.0)

    skew = float(np.mean(((arr - mean_p) / std_p) ** 3)) if (n > 2 and std_p > 1e-12) else 0.0
    kurt = float(np.mean(((arr - mean_p) / std_p) ** 4)) if (n > 3 and std_p > 1e-12) else 3.0
    dsr = compute_deflated_sharpe_ratio(sr_trade, n_obs=n, skewness=skew, kurtosis=kurt, n_trials=n_trials)

    return {
        "trades_taken": n,
        "trades_skipped_capacity": skipped_cap,
        "win_rate": round(float(np.mean(arr > 0.0)), 4),
        "avg_r_multiple": round(float(np.mean(r_arr)), 4),
        "expectancy_bps_raw": round(float(np.mean(raw_arr) * 10000.0), 2),
        "profit_factor": round(pf, 4),
        "total_return_pct": round((final_eq - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe_annualized": round(sr_ann, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
    }


def generate_timestamp_purged_walk_forward_splits(
    entry_timestamps_ms: np.ndarray,
    exit_timestamps_ms: np.ndarray,
    *,
    n_splits: int = 5,
    embargo_ms: int = 6 * 3600 * 1000,
    min_train_fraction: float = 0.35,
) -> list[TimestampPurgedSplit]:
    """Calendar-time purged walk-forward: zero cross-instrument label overlap.

    Every training trade satisfies `exit_timestamp_ms + embargo_ms < test_start_ms`.
    """
    n = len(entry_timestamps_ms)
    if n < 30 or n_splits < 2:
        return []
    uniq_ts = np.sort(np.unique(entry_timestamps_ms))
    if len(uniq_ts) < n_splits + 5:
        return []
    first_idx = max(5, int(len(uniq_ts) * min_train_fraction))
    edges = np.linspace(first_idx, len(uniq_ts) - 1, n_splits + 1, dtype=int)

    splits: list[TimestampPurgedSplit] = []
    for s in range(n_splits):
        t_start = int(uniq_ts[edges[s]])
        t_end = int(uniq_ts[edges[s + 1]]) if s < n_splits - 1 else int(uniq_ts[-1]) + 1
        train_mask = (exit_timestamps_ms + int(embargo_ms)) < t_start
        test_mask = (entry_timestamps_ms >= t_start) & (entry_timestamps_ms < t_end)
        tr = np.flatnonzero(train_mask)
        te = np.flatnonzero(test_mask)
        if tr.size >= 20 and te.size >= 5:
            splits.append(TimestampPurgedSplit(s, tr, te, t_start, t_end))
    return splits


def run_calendar_purged_ev_meta_filter(
    trades_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    n_splits: int = 5,
    embargo_ms: int = 6 * 3600 * 1000,
    n_trials: int = 8,
) -> dict:
    """Fold-isolated HistGradientBoosting meta-filter using Expected-Value (EV) gating."""
    if trades_df is None or len(trades_df) < 60:
        return {"splits_evaluated": 0, "oos_portfolio": evaluate_risk_sized_portfolio(pd.DataFrame(), n_trials=n_trials)}

    df = trades_df.sort_values(["entry_timestamp_ms", "instrument_name"]).reset_index(drop=True)
    splits = generate_timestamp_purged_walk_forward_splits(
        df["entry_timestamp_ms"].to_numpy(dtype=np.int64),
        df["exit_timestamp_ms"].to_numpy(dtype=np.int64),
        n_splits=n_splits,
        embargo_ms=embargo_ms,
    )
    X = df[list(feature_cols)].to_numpy(dtype=float)
    y = df["meta_label"].to_numpy(dtype=int)
    r_vals = df["r_multiple"].to_numpy(dtype=float)

    oos_selected_idx: list[int] = []
    splits_eval = 0
    for sp in splits:
        y_tr = y[sp.train_indices]
        if len(np.unique(y_tr)) < 2:
            continue
        r_tr = r_vals[sp.train_indices]
        pos_r = r_tr[r_tr > 0.0]
        neg_r = np.abs(r_tr[r_tr < 0.0])
        if pos_r.size == 0 or neg_r.size == 0:
            continue
        avg_win_r = float(np.mean(pos_r))
        avg_loss_r = float(np.mean(neg_r))
        # Breakeven probability for positive expected R-multiple + 3% safety margin
        p_thresh = min(0.75, max(0.35, (avg_loss_r / (avg_win_r + avg_loss_r)) + 0.03))

        clf = HistGradientBoostingClassifier(
            max_iter=60, max_depth=3, min_samples_leaf=25, l2_regularization=2.0, random_state=42,
        )
        clf.fit(X[sp.train_indices], y_tr)
        probs = clf.predict_proba(X[sp.test_indices])[:, 1]
        take = sp.test_indices[probs >= p_thresh]
        oos_selected_idx.extend(take.tolist())
        splits_eval += 1

    oos_df = df.iloc[oos_selected_idx].copy() if oos_selected_idx else pd.DataFrame()
    return {
        "splits_evaluated": splits_eval,
        "oos_portfolio": evaluate_risk_sized_portfolio(oos_df, n_trials=n_trials),
    }
