"""Quarantined Long-History Live-Sized Replay, Near-Miss Tracker, Exit Variants, Multi-Speed Blend & PBO."""
from __future__ import annotations

import itertools
import json
import math
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exchange_reliability import InstrumentSpec, RiskCapital, RiskLimits, calculate_position_size


def compute_near_miss_telemetry(
    candles_4h: pd.DataFrame,
    *,
    donchian_window: int = 40,
    btc_instrument: str = "BTC_USDC-PERPETUAL",
) -> pd.DataFrame:
    """Measure per-bar distance to Donchian breakout and EMA200 in ATR multiples to diagnose droughts."""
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
    max_portfolio_heat: float = 0.06,
    daily_loss_halt_pct: float = 0.02,
    cost_bps: float = 21.0,
    exit_variant: str = "baseline",
    time_stop_bars: int = 12,
    max_hold_bars: int = 48,
) -> dict[str, Any]:
    """Replay signals using live calculate_position_size, portfolio heat cap, and 2% daily loss halt."""
    equity = float(initial_equity_usdc)
    peak_equity = equity
    max_dd_pct = 0.0
    cost_frac = float(cost_bps) / 10_000.0
    limits = RiskLimits(
        risk_fraction=Decimal(str(risk_fraction)),
        max_notional_fraction=Decimal("0.25"),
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

    for sig in sorted(signals, key=lambda x: int(x.get("timestamp_ms", 0))):
        inst = str(sig.get("instrument_name") or "")
        side = str(sig.get("side") or "").upper()
        sig_ts = int(sig.get("timestamp_ms") or 0)
        stop_px = float(sig.get("stop_price") or 0.0)
        df = by_inst.get(inst)
        if df is None or side not in {"BUY", "SELL"} or stop_px <= 0.0:
            continue

        # Release heat from expired trades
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
            continue

        qty = float(sized.quantity)
        risk_dist = abs(entry_fill - stop_px)
        risk_usd = qty * risk_dist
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
            low_j = float(df["low"].iloc[j])
            high_j = float(df["high"].iloc[j])
            close_j = float(df["close"].iloc[j])
            bars_held = j - entry_idx + 1

            if side == "BUY":
                worst_adverse = max(worst_adverse, max(0.0, entry_fill - low_j))
                best_favorable = max(best_favorable, max(0.0, high_j - entry_fill))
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
        r_mult = (net_pnl_usd / risk_usd) if risk_usd > 1e-9 else 0.0

        equity += net_pnl_usd
        daily_pnl[day_key] = daily_pnl.get(day_key, 0.0) + net_pnl_usd
        if equity > peak_equity:
            peak_equity = equity
        dd_pct = ((peak_equity - equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

        open_heat_end_ms.append((int(df["timestamp_ms"].iloc[exit_idx]), float(risk_fraction)))
        trades.append({
            "instrument_name": inst,
            "side": side,
            "exit_variant": exit_variant,
            "exit_reason": exit_reason,
            "qty": round(qty, 6),
            "net_pnl_usd": round(net_pnl_usd, 2),
            "r_multiple": round(r_mult, 4),
            "mae_r": round(worst_adverse / risk_dist, 4),
            "mfe_r": round(best_favorable / risk_dist, 4),
        })

    r_vals = [t["r_multiple"] for t in trades]
    win_rs = [r for r in r_vals if r > 0.0]
    loss_rs = [abs(r) for r in r_vals if r <= 0.0]
    avg_win_r = round(float(np.mean(win_rs)), 4) if win_rs else 0.0
    avg_loss_r = round(float(np.mean(loss_rs)), 4) if loss_rs else 0.0
    payoff = round(avg_win_r / avg_loss_r, 4) if avg_loss_r > 1e-9 else 0.0
    breakeven_wr = round((1.0 / (1.0 + payoff)) * 100.0, 2) if payoff > 0 else 100.0

    return {
        "exit_variant": exit_variant,
        "trade_count": len(trades),
        "skipped_heat_cap": skipped_heat,
        "skipped_daily_halt": skipped_daily_halt,
        "win_rate_pct": round((len(win_rs) / len(r_vals)) * 100.0, 2) if r_vals else 0.0,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "payoff_ratio": payoff,
        "break_even_win_rate_pct": breakeven_wr,
        "expectancy_r": round(float(np.mean(r_vals)), 4) if r_vals else 0.0,
        "ending_equity_usdc": round(equity, 2),
        "live_sized_max_drawdown_pct": round(max_dd_pct, 2),
        "trades": trades,
    }


def compute_cscv_pbo(
    strategy_returns_matrix: np.ndarray,
    *,
    num_slices: int = 8,
) -> dict[str, Any]:
    """Compute Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (Bailey et al.)."""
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
        # Relative OOS rank in (0, 1)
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


def main() -> int:
    print(json.dumps({"status": "READY_OFFLINE_REPLAY"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
