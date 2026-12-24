"""Isolated F10 Daily Zarattini State-Ensemble, Mainnet Shadow Book & Risk Guard.

Designed strictly as an independent parallel lane (`deribit_testnet_f10` / `f10db`) so
F09 (`deribit_testnet_f09`), X01 (`deribit_testnet_x01`), and `exec_code_hash` remain untouched.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_F10_SPEC_PATH = REPO_ROOT / "config" / "f10_spec_v1.json"
PINNED_F10_SPEC_HASH = "4c0d92f77c856946d20f0876b39f5a07b03462d9d22dc3ffd64acecee99bea92"

DAY_MS = 86_400_000
FOUR_HOURS_MS = 4 * 3_600_000


def load_f10_spec(spec_path: Path | None = None) -> dict[str, Any]:
    path = spec_path or DEFAULT_F10_SPEC_PATH
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compute_f10_spec_hash(spec: Mapping[str, Any]) -> str:
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_f10_spec_freeze(
    spec: Mapping[str, Any] | None = None,
    *,
    expected_hash: str = PINNED_F10_SPEC_HASH,
) -> str:
    """Fail closed if config/f10_spec_v1.json diverges from the pre-registered SHA-256 hash."""
    cfg = load_f10_spec() if spec is None else spec
    actual = compute_f10_spec_hash(cfg)
    if actual != expected_hash:
        raise RuntimeError(
            f"F10_SPEC_FREEZE_VIOLATION: expected pinned spec_hash={expected_hash}, "
            f"got {actual}. No parameter edits are permitted during the pre-registered F10 study."
        )
    return actual


def resample_closed_4h_to_1d(
    candles_4h: pd.DataFrame,
    *,
    now_utc_ms: int,
) -> dict[str, pd.DataFrame]:
    """Resample strictly closed 4H Mainnet bars into complete closed UTC 1D DataFrames."""
    out: dict[str, pd.DataFrame] = {}
    if candles_4h.empty:
        return out
    req = {"instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"}
    if not req.issubset(candles_4h.columns):
        return out
    for inst, grp in candles_4h.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last").copy()
        g = g[(g["timestamp_ms"].astype("int64") + FOUR_HOURS_MS) <= int(now_utc_ms)]
        if g.empty:
            continue
        g["day_ms"] = (g["timestamp_ms"].astype("int64") // DAY_MS) * DAY_MS
        d1 = (
            g.groupby("day_ms", sort=True)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                bar_count=("timestamp_ms", "count"),
            )
            .reset_index()
        )
        # Strict complete UTC day: 6 closed 4H bars AND day close <= now_utc_ms
        d1 = d1[(d1["bar_count"] == 6) & ((d1["day_ms"] + DAY_MS) <= int(now_utc_ms))].copy()
        if not d1.empty:
            d1 = d1.sort_values("day_ms").reset_index(drop=True)
            out[str(inst)] = d1
    return out


def _compute_donchian_ensemble_state(
    df: pd.DataFrame,
    *,
    lookbacks: Sequence[int],
    ema_days: int,
    atr_period: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (vote, ema, atr, usd_vol_30d, dh_ref, dl_ref) aligned row-for-row with df."""
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(int(atr_period)).mean().values
    ema = c.ewm(span=int(ema_days), adjust=False).mean().values
    usd_vol_30d = (c * v).rolling(30, min_periods=1).sum().values

    states = []
    dh_ref = h.rolling(int(lookbacks[0])).max().shift(1).values
    dl_ref = l.rolling(int(lookbacks[0])).min().shift(1).values
    c_arr = c.values
    for lb in lookbacks:
        dh = h.rolling(int(lb)).max().shift(1).values
        dl = l.rolling(int(lb)).min().shift(1).values
        st = np.zeros(len(df), dtype=float)
        cur = 0.0
        for idx_i in range(len(df)):
            if np.isnan(dh[idx_i]) or np.isnan(dl[idx_i]):
                continue
            if c_arr[idx_i] > dh[idx_i]:
                cur = 1.0
            elif c_arr[idx_i] < dl[idx_i]:
                cur = -1.0
            st[idx_i] = cur
        states.append(st)
    vote = np.mean(states, axis=0)
    return vote, ema, atr, usd_vol_30d, dh_ref, dl_ref


@dataclass(frozen=True)
class F10SignalCandidate:
    variant_id: str
    symbol: str
    instrument_name: str
    side: str  # BUY or SELL
    day_bar_ms: int
    entry_ref_price: float
    initial_stop_price: float
    atr: float
    risk_distance: float
    weight: float
    usd_vol_30d: float
    vote: float
    is_catchup: bool = False
    catchup_bars_late: int = 0


def evaluate_variant_latest_signals(
    bars_1d_by_inst: Mapping[str, pd.DataFrame],
    variant_cfg: Mapping[str, Any],
    *,
    btc_instrument: str = "BTC_USDC-PERPETUAL",
    allow_catchup: bool = False,
    max_catchup_bars: int = 2,
    max_catchup_drift_atr: float = 0.5,
) -> tuple[list[F10SignalCandidate], list[dict[str, Any]]]:
    """Evaluate latest closed 1D signal candidates & reasons deterministically without lookahead."""
    variant_id = str(variant_cfg["variant_id"])
    lookbacks = [int(x) for x in variant_cfg["lookbacks_days"]]
    ema_days = int(variant_cfg["ema_days"])
    atr_period = int(variant_cfg.get("atr_period", 14))
    atr_mult = float(variant_cfg.get("trailing_atr_mult", 3.0))
    counter_btc_wt = float(variant_cfg.get("counter_btc_weight", 0.0))
    min_age_days = float(variant_cfg.get("min_listing_age_days", 90.0))
    min_warmup = max(lookbacks) + max(atr_period, 14) + 2

    btc_df = bars_1d_by_inst.get(btc_instrument)
    if btc_df is None or len(btc_df) < ema_days:
        return [], [{"variant_id": variant_id, "symbol": "BTC", "action": "HOLD", "reason_code": "BTC_SERIES_INSUFFICIENT"}]

    btc_close = btc_df["close"].astype(float)
    btc_ema = btc_close.ewm(span=ema_days, adjust=False).mean()
    btc_bull_by_day = {int(d): bool(c > e) for d, c, e in zip(btc_df["day_ms"], btc_close, btc_ema)}
    target_day_ms = int(btc_df["day_ms"].iloc[-1])

    candidates: list[F10SignalCandidate] = []
    diagnostics: list[dict[str, Any]] = []

    for inst in sorted(bars_1d_by_inst.keys()):
        df = bars_1d_by_inst[inst]
        sym = inst.split("_USDC-PERPETUAL")[0] + "USDT" if "_USDC-PERPETUAL" in inst else inst
        if df.empty or int(df["day_ms"].iloc[-1]) != target_day_ms:
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "SKIP", "reason_code": "STALE_DAILY_BAR"})
            continue
        if len(df) < min_warmup:
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "SKIP", "reason_code": "WARMUP_INSUFFICIENT"})
            continue
        age_days = (int(df["day_ms"].iloc[-1]) - int(df["day_ms"].iloc[0])) / float(DAY_MS)
        if age_days < min_age_days:
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "SKIP", "reason_code": "SKIP_YOUNG_COIN"})
            continue

        vote, ema, atr, usd_vol_30d, dh_ref, dl_ref = _compute_donchian_ensemble_state(
            df, lookbacks=lookbacks, ema_days=ema_days, atr_period=atr_period,
        )
        i = len(df) - 1
        a_i = float(atr[i])
        c_i = float(df["close"].iloc[i])
        ema_i = float(ema[i])
        vol_i = float(usd_vol_30d[i]) if math.isfinite(usd_vol_30d[i]) else 0.0
        if not math.isfinite(a_i) or a_i <= 0 or not math.isfinite(c_i) or c_i <= 0:
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "SKIP", "reason_code": "INVALID_ATR_OR_CLOSE"})
            continue

        btc_bull = bool(btc_bull_by_day.get(target_day_ms, False))
        # Determine fresh vote trigger on bar i (or catchup bars within [i-max_catchup_bars, i-1])
        side: str | None = None
        wt = 0.0
        if vote[i] >= 0.34 and c_i > ema_i and (btc_bull or counter_btc_wt > 0.0):
            side = "BUY"
            wt = 1.0 if btc_bull else counter_btc_wt
        elif vote[i] <= -0.34 and c_i < ema_i and ((not btc_bull) or counter_btc_wt > 0.0):
            side = "SELL"
            wt = 1.0 if (not btc_bull) else counter_btc_wt
        else:
            reason = "VOTE_NEUTRAL_OR_EMA_REJECT"
            if (vote[i] >= 0.34 and not btc_bull) or (vote[i] <= -0.34 and btc_bull):
                reason = "BTC_REGIME_VETO"
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "HOLD", "reason_code": reason, "usd_vol_30d": vol_i})
            continue

        is_fresh = False
        bars_late = 0
        if side == "BUY":
            was_active_prev = vote[i - 1] >= 0.34 and float(df["close"].iloc[i - 1]) > float(ema[i - 1])
            if not was_active_prev:
                is_fresh = True
            elif allow_catchup:
                # Look back up to max_catchup_bars for start of active wave
                for k in range(1, min(max_catchup_bars, i) + 1):
                    idx_k = i - k
                    prev_ok = vote[idx_k - 1] >= 0.34 and float(df["close"].iloc[idx_k - 1]) > float(ema[idx_k - 1])
                    cur_ok = vote[idx_k] >= 0.34 and float(df["close"].iloc[idx_k]) > float(ema[idx_k])
                    if cur_ok and not prev_ok:
                        anchor_px = float(df["close"].iloc[idx_k])
                        if abs(c_i - anchor_px) <= float(max_catchup_drift_atr) * a_i:
                            is_fresh = True
                            bars_late = k
                        break
        else:
            was_active_prev = vote[i - 1] <= -0.34 and float(df["close"].iloc[i - 1]) < float(ema[i - 1])
            if not was_active_prev:
                is_fresh = True
            elif allow_catchup:
                for k in range(1, min(max_catchup_bars, i) + 1):
                    idx_k = i - k
                    prev_ok = vote[idx_k - 1] <= -0.34 and float(df["close"].iloc[idx_k - 1]) < float(ema[idx_k - 1])
                    cur_ok = vote[idx_k] <= -0.34 and float(df["close"].iloc[idx_k]) < float(ema[idx_k])
                    if cur_ok and not prev_ok:
                        anchor_px = float(df["close"].iloc[idx_k])
                        if abs(c_i - anchor_px) <= float(max_catchup_drift_atr) * a_i:
                            is_fresh = True
                            bars_late = k
                        break

        if not is_fresh:
            diagnostics.append({"variant_id": variant_id, "symbol": sym, "action": "HOLD", "reason_code": "ALREADY_IN_SIGNAL_WAVE", "usd_vol_30d": vol_i})
            continue

        risk_dist = atr_mult * a_i
        init_stop = (c_i - risk_dist) if side == "BUY" else (c_i + risk_dist)
        candidates.append(
            F10SignalCandidate(
                variant_id=variant_id,
                symbol=sym,
                instrument_name=inst,
                side=side,
                day_bar_ms=target_day_ms,
                entry_ref_price=c_i,
                initial_stop_price=init_stop,
                atr=a_i,
                risk_distance=risk_dist,
                weight=wt,
                usd_vol_30d=vol_i,
                vote=float(vote[i]),
                is_catchup=bars_late > 0,
                catchup_bars_late=bars_late,
            )
        )
        diagnostics.append({
            "variant_id": variant_id,
            "symbol": sym,
            "action": "CANDIDATE",
            "reason_code": "SIGNAL_CATCHUP" if bars_late > 0 else "SIGNAL_FRESH",
            "usd_vol_30d": vol_i,
        })

    # Volume-ranked tie-breaking descending (strictly from closed bars up to target_day_ms)
    candidates.sort(key=lambda cand: (-cand.usd_vol_30d, cand.symbol))
    return candidates, diagnostics


def compute_f10_wave_heartbeat(
    bars_1d_by_inst: Mapping[str, pd.DataFrame],
    variant_cfg: Mapping[str, Any],
    *,
    btc_instrument: str = "BTC_USDC-PERPETUAL",
    now_utc_ms: int | None = None,
) -> dict[str, Any]:
    """Compute read-only daily wave counts, per-symbol days_since_flip, and pipeline heartbeat."""
    lookbacks = [int(x) for x in (variant_cfg.get("lookbacks_days") or variant_cfg["lookbacks"])]
    ema_days = int(variant_cfg["ema_days"])
    atr_period = int(variant_cfg.get("atr_period", 14))
    min_warmup = max(lookbacks) + max(atr_period, 14) + 2

    btc_df = bars_1d_by_inst.get(btc_instrument)
    last_bar_ms = int(btc_df["day_ms"].iloc[-1]) if btc_df is not None and not btc_df.empty else 0
    last_bar_utc = (
        datetime.fromtimestamp(last_bar_ms / 1000.0, tz=timezone.utc).isoformat()
        if last_bar_ms > 0 else None
    )
    now_ms = int(now_utc_ms if now_utc_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    data_age_hours = round(max(0.0, (now_ms - last_bar_ms) / 3_600_000.0), 2) if last_bar_ms > 0 else None

    wave_counts = {"BUY_WAVE": 0, "SELL_WAVE": 0, "NEUTRAL": 0}
    days_since_flip: dict[str, dict[str, Any]] = {}
    symbols_evaluated = 0

    for inst in sorted(bars_1d_by_inst.keys()):
        df = bars_1d_by_inst[inst]
        if df.empty or len(df) < min_warmup:
            continue
        sym = inst.split("_USDC-PERPETUAL")[0] + "USDT" if "_USDC-PERPETUAL" in inst else inst
        symbols_evaluated += 1
        vote, ema, _atr, _vol, _dh, _dl = _compute_donchian_ensemble_state(
            df, lookbacks=lookbacks, ema_days=ema_days, atr_period=atr_period,
        )
        closes = df["close"].astype(float).to_numpy()
        states: list[str] = []
        for idx in range(len(df)):
            if vote[idx] >= 0.34 and closes[idx] > float(ema[idx]):
                states.append("BUY_WAVE")
            elif vote[idx] <= -0.34 and closes[idx] < float(ema[idx]):
                states.append("SELL_WAVE")
            else:
                states.append("NEUTRAL")
        cur_wave = states[-1]
        wave_counts[cur_wave] += 1
        days_flip = 0
        for idx in range(len(states) - 1, -1, -1):
            if states[idx] == cur_wave:
                days_flip += 1
            else:
                break
        days_since_flip[sym] = {"wave": cur_wave, "days_since_flip": max(0, days_flip - 1)}

    return {
        "variant_id": str(variant_cfg.get("variant_id") or ""),
        "last_bar_ts_ms": last_bar_ms,
        "last_bar_utc": last_bar_utc,
        "symbols_evaluated": symbols_evaluated,
        "data_age_hours": data_age_hours,
        "wave_counts": wave_counts,
        "days_since_flip_by_symbol": days_since_flip,
    }


def size_testnet_order_without_clipping(
    *,
    equity_usdc: Decimal,
    risk_fraction: Decimal,
    weight: Decimal,
    entry_price: Decimal,
    stop_price: Decimal,
    min_qty: Decimal,
    qty_step: Decimal,
    tick_size: Decimal,
    max_qty: Decimal | None = None,
    max_notional_fraction: Decimal = Decimal("0.25"),
) -> dict[str, Any]:
    """Size order strictly from equity * risk_fraction * weight / stop_dist without silent clipping."""
    risk_budget = equity_usdc * risk_fraction * weight
    stop_dist = abs(entry_price - stop_price)
    if equity_usdc <= 0 or risk_budget <= 0 or stop_dist <= 0 or entry_price <= 0:
        return {"ok": False, "reason_code": "INVALID_SIZING_INPUTS"}

    raw_qty = risk_budget / stop_dist
    max_notional_qty = (equity_usdc * max_notional_fraction) / entry_price
    capped_qty = min(raw_qty, max_notional_qty)
    if max_qty is not None:
        capped_qty = min(capped_qty, max_qty)

    # Quantize down to qty_step multiple
    steps = (capped_qty / qty_step).to_integral_value(rounding=ROUND_DOWN)
    qty = steps * qty_step
    if qty < min_qty or qty <= 0:
        min_lot_risk = min_qty * stop_dist
        return {
            "ok": False,
            "reason_code": "MIN_LOT_EXCEEDS_RISK_BUDGET",
            "raw_qty": str(raw_qty),
            "min_qty": str(min_qty),
            "risk_budget_usdc": str(risk_budget),
            "min_lot_risk_usdc": str(min_lot_risk),
        }

    # Quantize stop price safely to tick_size multiple (widen stop conservatively by at most 1 tick)
    tick_steps = (stop_price / tick_size).to_integral_value(rounding=ROUND_DOWN)
    stop_aligned = tick_steps * tick_size
    if stop_price > entry_price and stop_aligned < stop_price:
        stop_aligned += tick_size

    return {
        "ok": True,
        "quantity": qty,
        "stop_price": stop_aligned,
        "risk_budget_usdc": risk_budget,
        "notional_usdc": qty * entry_price,
    }


def compute_funding_r_between(
    funding_rows: Sequence[Mapping[str, Any]],
    *,
    last_funding_ms: int,
    up_to_ms: int,
    side: str,
    entry_price: float,
    risk_distance: float,
) -> tuple[float, int]:
    """Compute incremental signed funding R from Deribit Mainnet `interest_1h` rows."""
    if not funding_rows or entry_price <= 0 or risk_distance <= 0:
        return 0.0, last_funding_ms
    risk_pct = risk_distance / entry_price
    if risk_pct <= 0:
        return 0.0, last_funding_ms

    rate_sum = 0.0
    max_ts = last_funding_ms
    seen_ts: set[int] = set()
    for row in funding_rows:
        ts = int(row.get("timestamp") or 0)
        if ts <= last_funding_ms or ts > up_to_ms or ts in seen_ts:
            continue
        seen_ts.add(ts)
        r1h = row.get("interest_1h")
        if r1h is None:
            continue
        try:
            rate = float(r1h)
        except (TypeError, ValueError):
            continue
        if math.isfinite(rate):
            rate_sum += rate
            if ts > max_ts:
                max_ts = ts

    # Long pays positive funding (-rate_sum); Short receives positive funding (+rate_sum)
    signed_rate = -rate_sum if side.upper() == "BUY" else rate_sum
    return signed_rate / risk_pct, max_ts


def compute_drawdown_r_and_pct(
    closed_weighted_rs: Sequence[float],
    open_unrealized_weighted_rs: Sequence[float] = (),
    *,
    risk_per_unit: float = 0.005,
) -> tuple[float, float]:
    """Return (current_drawdown_r, current_drawdown_equity_fraction)."""
    eq = 1.0
    peak = 1.0
    cum_r = 0.0
    peak_r = 0.0
    for r in closed_weighted_rs:
        val = float(r)
        cum_r += val
        peak_r = max(peak_r, cum_r)
        eq *= max(0.0, 1.0 + float(risk_per_unit) * val)
        peak = max(peak, eq)

    open_r = sum(float(x) for x in open_unrealized_weighted_rs)
    cur_r = cum_r + open_r
    cur_eq = eq * max(0.0, 1.0 + float(risk_per_unit) * open_r)
    dd_r = max(0.0, peak_r - cur_r)
    dd_pct = max(0.0, (peak - cur_eq) / peak) if peak > 0 else 0.0
    return dd_r, dd_pct


def check_manual_halt_required(
    *,
    persisted_halt_row: Mapping[str, Any] | None,
    drawdown_r: float,
    drawdown_pct: float,
    max_drawdown_r: float = 10.0,
    max_drawdown_pct: float = 0.05,
    protection_breach: bool = False,
) -> tuple[bool, str | None]:
    """Enforce sticky manual-restart-only halt once tripped."""
    if persisted_halt_row and bool(persisted_halt_row.get("halted")):
        return True, str(persisted_halt_row.get("halt_reason") or "PERSISTED_MANUAL_HALT_ACTIVE")
    if protection_breach:
        return True, "PROTECTION_INVARIANT_BREACH"
    if drawdown_r >= float(max_drawdown_r):
        return True, f"DRAWDOWN_R_LIMIT_BREACHED:{drawdown_r:.2f}>={max_drawdown_r:.2f}"
    if drawdown_pct >= float(max_drawdown_pct):
        return True, f"DRAWDOWN_PCT_LIMIT_BREACHED:{drawdown_pct:.4f}>={max_drawdown_pct:.4f}"
    return False, None
