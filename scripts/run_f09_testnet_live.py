"""Live Deribit Testnet USDC execution adapter for F09 (4H Donchian Trail + EV Meta).

Stage 8 complete runtime:
  1. Live 4H candle & hourly funding refresher with forming-candle and gap guards.
  2. Active-position trailing-stop ratchet loop (1.5 ATR BE -> 2.5 ATR trail) via
     in-place stop edits + post-edit reverification.
  3. Pre-trade admission + risk sizing + verified reduce-only stop_market entries.
  4. Shared PostgreSQL (execution_runtime) or local SQLite fenced ledger backend.
  5. Sanitized forward Performance Plan telemetry ledger (JSONL) + summary gate.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
_MAIN_REPO = Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot")
if _MAIN_REPO.is_dir() and str(_MAIN_REPO) not in sys.path:
    sys.path.append(str(_MAIN_REPO))

import adaptive_capital_and_cost_gate as accg
from deribit_alpha_engine import build_deribit_derivatives_features
from deribit_client import DeribitClient, DeribitRPCError, OrderOutcomeUnknown, SYMBOL_MAP
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_environment_guard import validate_deribit_testnet_mutation_environment
from exchange_reliability import (
    ExecutionLedger,
    InstrumentSpec,
    RiskCapital,
    RiskLimits,
    calculate_position_size,
)
from execution_runtime import bind_durable_testnet_gateway
from feature_schema_registry import get_schema_contract, validate_feature_frame
from pre_trade_admission_pipeline import evaluate_pre_trade_admission

FOUR_HOURS_MS = 4 * 3600 * 1000


def load_f09_spec(spec_path: Optional[Path] = None) -> dict[str, Any]:
    path = spec_path or (REPO / "config" / "f09_spec_v1.json")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if int(spec["universe_rule"]["min_listing_age_days"]) < 180:
        raise ValueError("F09 spec requires min_listing_age_days >= 180")
    if bool(spec["execution_and_risk_rule"]["auto_tier_upgrade_allowed"]):
        raise ValueError("F09 spec forbids automatic capital tier upgrades")
    return spec


def load_macro_calendar_events(calendar_path: Optional[Path] = None) -> list[dict[str, Any]]:
    path = calendar_path or (REPO / "config" / "macro_calendar_2026_2027.json")
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [dict(item) for item in raw if isinstance(item, Mapping)]
    if isinstance(raw, Mapping) and isinstance(raw.get("events"), list):
        return [dict(item) for item in raw["events"] if isinstance(item, Mapping)]
    return []


def resolve_default_tier_name(equity_usdc: Decimal, spec: Mapping[str, Any]) -> str:
    explicit = str(spec.get("execution_and_risk_rule", {}).get("configured_tier_name") or "").strip()
    if explicit:
        return explicit
    candidates = []
    for val in vars(accg).values():
        items = list(val.values()) if isinstance(val, Mapping) else (list(val) if isinstance(val, (list, tuple)) else [])
        for item in items:
            if hasattr(item, "name") and (hasattr(item, "min_equity_usdc") or hasattr(item, "min_equity")):
                candidates.append(item)
    for item in candidates:
        try:
            tier = accg.resolve_configured_tier(equity_usdc, configured_tier_name=str(item.name))
            return str(tier.name)
        except ValueError:
            continue
    if candidates:
        return str(candidates[0].name)
    raise ValueError("No configured capital tier found for F09 live runner")


def build_instrument_spec(client: Any, symbol: str) -> InstrumentSpec:
    info = client.get_instrument_info(symbol)
    inst_name = client.get_instrument_name(symbol)
    min_qty = Decimal(str(client.get_min_trade_amount(symbol)))
    max_raw = info.get("max_trade_amount") or info.get("max_amount")
    max_qty = Decimal(str(max_raw)) if max_raw is not None else None
    tick = Decimal(str(client.get_tick_size(symbol)))
    return InstrumentSpec(
        exchange="DERIBIT",
        symbol=symbol,
        instrument_id=inst_name,
        settlement_currency="USDC",
        quantity_unit="BASE",
        contract_value_base=Decimal("1"),
        qty_step=min_qty,
        min_qty=min_qty,
        max_qty=max_qty,
        tick_size=tick,
        linear=True,
    )


def sanitize_closed_4h_candles(
    candles_4h: pd.DataFrame,
    *,
    now_utc_ms: int,
    max_gap_bars: int = 1,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Drop forming 4h bars and fail-close any instrument with recent candle gaps."""
    rejected: dict[str, str] = {}
    clean_parts: list[pd.DataFrame] = []
    for inst, grp in candles_4h.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last").reset_index(drop=True)
        # Keep only bars whose 4h window has fully closed (open_ts + 4h <= now_utc_ms)
        closed = g[g["timestamp_ms"].astype("int64") + FOUR_HOURS_MS <= int(now_utc_ms)].reset_index(drop=True)
        if len(closed) < 2:
            rejected[str(inst)] = "INSUFFICIENT_CLOSED_BARS"
            continue
        tail_ts = closed["timestamp_ms"].astype("int64").tail(10).to_numpy()
        diffs = np.diff(tail_ts)
        if np.any(diffs <= 0):
            rejected[str(inst)] = "NON_MONOTONIC_TIMESTAMPS"
            continue
        if np.any(diffs > FOUR_HOURS_MS * max(1, int(max_gap_bars))):
            rejected[str(inst)] = "CANDLE_GAP_DETECTED"
            continue
        clean_parts.append(closed)
    if not clean_parts:
        return candles_4h.iloc[0:0].copy(), rejected
    return pd.concat(clean_parts, ignore_index=True), rejected


def refresh_live_4h_candles(
    client: Any,
    base_candles_4h: pd.DataFrame,
    *,
    instruments: Sequence[str],
    now_utc_ms: int,
    lookback_bars: int = 120,
) -> pd.DataFrame:
    """Fetch 1h bars from Deribit public API, resample to 4h UTC bars, and merge."""
    import time as _time
    effective_4h_bars = max(int(lookback_bars), 1160) if base_candles_4h.empty else int(lookback_bars)
    start_ms = int(now_utc_ms) - (effective_4h_bars * FOUR_HOURS_MS)
    fetched_frames: list[pd.DataFrame] = []
    for idx_i, inst in enumerate(instruments):
        if idx_i > 0:
            _time.sleep(0.08)
        try:
            res = client._get(
                "/public/get_tradingview_chart_data",
                {
                    "instrument_name": inst,
                    "start_timestamp": start_ms,
                    "end_timestamp": int(now_utc_ms),
                    "resolution": "60",
                },
            )
            if not isinstance(res, Mapping) or res.get("status") != "ok":
                continue
            ticks = res.get("ticks") or []
            if not ticks:
                continue
            df_1h = pd.DataFrame({
                "timestamp_ms": [int(t) for t in ticks],
                "open": [float(x) for x in res["open"]],
                "high": [float(x) for x in res["high"]],
                "low": [float(x) for x in res["low"]],
                "close": [float(x) for x in res["close"]],
                "volume": [float(x) for x in res["volume"]],
            }).sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last")
            df_1h["bar_4h_ms"] = (df_1h["timestamp_ms"] // FOUR_HOURS_MS) * FOUR_HOURS_MS
            df_4h = (
                df_1h.groupby("bar_4h_ms", as_index=False, sort=True)
                .agg(
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    volume=("volume", "sum"),
                    bar_count=("timestamp_ms", "count"),
                )
            )
            # Drop incomplete 4h buckets except the currently forming bar
            latest_bucket = int(df_4h["bar_4h_ms"].max())
            df_4h = df_4h[(df_4h["bar_count"] == 4) | (df_4h["bar_4h_ms"] == latest_bucket)].copy()
            if df_4h.empty:
                continue
            df_4h["instrument_name"] = inst
            df_4h = df_4h.rename(columns={"bar_4h_ms": "timestamp_ms"})[
                ["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"]
            ]
            fetched_frames.append(df_4h)
        except Exception:
            continue
    if not fetched_frames:
        return base_candles_4h
    merged = pd.concat([base_candles_4h, *fetched_frames], ignore_index=True)
    out = (
        merged.sort_values(["instrument_name", "timestamp_ms"])
        .drop_duplicates(["instrument_name", "timestamp_ms"], keep="last")
        .reset_index(drop=True)
    )
    out["timestamp_ms"] = out["timestamp_ms"].astype("int64")
    return out


def evaluate_latest_f09_candidates(
    candles_4h: pd.DataFrame,
    funding_hourly: pd.DataFrame,
    spec: Mapping[str, Any],
    *,
    supported_symbols: Optional[set[str]] = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Evaluate only the latest closed 4h bar per symbol; also return latest bar metrics for trailing."""
    u_cfg = spec["universe_rule"]
    s_cfg = spec["signal_rule"]
    e_cfg = spec["exit_rule"]
    top_k = int(u_cfg["top_k"])
    lookback = max(1, int(u_cfg["lookback_bars"]))
    min_age_days = float(u_cfg["min_listing_age_days"])
    d_win = int(s_cfg["donchian_window_bars"])
    max_fz = float(s_cfg["max_abs_funding_zscore_72h"])
    stop_atr_mult = float(e_cfg["initial_stop_atr_mult"])

    inst_to_sym = {v["instrument"]: k for k, v in SYMBOL_MAP.items()}
    if supported_symbols is not None:
        inst_to_sym = {inst: sym for inst, sym in inst_to_sym.items() if sym in supported_symbols}

    c_df = candles_4h.copy()
    c_df["timestamp_ms"] = c_df["timestamp_ms"].astype("int64")
    f_df = funding_hourly.copy()
    if f_df.empty:
        f_df = pd.DataFrame({
            "instrument_name": pd.Series(dtype="str"),
            "timestamp_ms": pd.Series(dtype="int64"),
            "interest_1h": pd.Series(dtype="float64"),
            "interest_8h": pd.Series(dtype="float64"),
        })
    else:
        f_df["timestamp_ms"] = f_df["timestamp_ms"].astype("int64")
        for col in ("funding_rate", "interest_1h", "interest_8h"):
            if col in f_df.columns:
                f_df[col] = f_df[col].astype("float64")
    btc_df = c_df[c_df["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()
    feat = build_deribit_derivatives_features(c_df, f_df, btc_df)
    validate_feature_frame(feat, get_schema_contract("DERIBIT_DERIVATIVES_V1"), check_tail_rows=1)

    per_inst = []
    min_p = min(30, lookback)
    for _, grp in feat.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").reset_index(drop=True).copy()
        first_ts = int(g["timestamp_ms"].iloc[0])
        g["coin_age_days"] = (g["timestamp_ms"] - first_ts) / (86400.0 * 1000.0)
        g["dollar_vol_30d"] = (
            (g["close"].astype(float) * g["volume"].astype(float))
            .rolling(lookback, min_periods=min_p)
            .sum()
            .fillna(0.0)
        )
        g["dh"] = g["high"].astype(float).rolling(d_win, min_periods=d_win).max().shift(1)
        g["dl"] = g["low"].astype(float).rolling(d_win, min_periods=d_win).min().shift(1)
        per_inst.append(g)

    full = pd.concat(per_inst, ignore_index=True).sort_values("timestamp_ms").reset_index(drop=True)
    btc_ema = (
        full[full["instrument_name"] == "BTC_USDC-PERPETUAL"][["timestamp_ms", "price_vs_ema200"]]
        .sort_values("timestamp_ms")
        .drop_duplicates("timestamp_ms")
        .rename(columns={"price_vs_ema200": "btc_ema200"})
    )
    full = pd.merge_asof(full, btc_ema, on="timestamp_ms", direction="backward")
    full["btc_ema200"] = full["btc_ema200"].fillna(0.0)
    full["liq_rank"] = full.groupby("timestamp_ms")["dollar_vol_30d"].rank(ascending=False, method="first")

    latest_rows = (
        full.sort_values("timestamp_ms")
        .groupby("instrument_name", as_index=False)
        .tail(1)
        .sort_values("liq_rank")
    )

    latest_bar_by_inst: dict[str, dict[str, float]] = {}
    candidates: list[dict[str, Any]] = []
    for row in latest_rows.itertuples(index=False):
        inst = str(row.instrument_name)
        if np.isfinite(row.atr) and float(row.atr) > 0.0:
            latest_bar_by_inst[inst] = {
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "atr": float(row.atr),
            }
        sym = inst_to_sym.get(inst)
        if not sym:
            continue
        if int(row.is_zero_volume) != 0:
            continue
        if float(row.coin_age_days) < min_age_days:
            continue
        if float(row.liq_rank) > top_k or float(row.dollar_vol_30d) <= 0.0:
            continue
        if not np.isfinite(row.dh) or not np.isfinite(row.dl) or not np.isfinite(row.atr) or float(row.atr) <= 0.0:
            continue
        if abs(float(row.funding_zscore_72h)) >= max_fz:
            continue

        close_px = float(row.close)
        atr_val = float(row.atr)
        p200 = float(row.price_vs_ema200)
        btc200 = float(row.btc_ema200)

        side = None
        stop_px = None
        if close_px > float(row.dh) and p200 > 0.0 and btc200 > 0.0:
            side = "BUY"
            stop_px = close_px - (stop_atr_mult * atr_val)
        elif close_px < float(row.dl) and p200 < 0.0 and btc200 < 0.0:
            side = "SELL"
            stop_px = close_px + (stop_atr_mult * atr_val)

        if side is not None and stop_px is not None and stop_px > 0.0:
            candidates.append({
                "signal_key": f"f09_{sym}_{int(row.timestamp_ms)}_{side}",
                "symbol": sym,
                "instrument_name": inst,
                "timestamp_ms": int(row.timestamp_ms),
                "side": side,
                "reference_price": close_px,
                "stop_price": stop_px,
                "atr": atr_val,
                "coin_age_days": round(float(row.coin_age_days), 1),
                "liq_rank": int(row.liq_rank),
            })
    return candidates, latest_bar_by_inst


def compute_f09_trailing_stop_update(
    *,
    side: str,
    entry_price: float,
    current_stop_price: float,
    bar_high: float,
    bar_low: float,
    atr: float,
    spec: Mapping[str, Any],
) -> Optional[float]:
    """Compute monotonic next-bar trailing stop update (1.5 ATR BE -> 2.5 ATR trail)."""
    e_cfg = spec["exit_rule"]
    be_trigger = float(e_cfg["breakeven_trigger_atr"]) * atr
    trail_dist = float(e_cfg["trailing_stop_atr_mult"]) * atr
    norm_side = str(side).upper()

    if norm_side == "BUY":
        candidate = current_stop_price
        if (bar_high - entry_price) >= be_trigger:
            candidate = max(candidate, entry_price)
        candidate = max(candidate, bar_high - trail_dist)
        return candidate if candidate > current_stop_price + 1e-12 else None
    elif norm_side == "SELL":
        candidate = current_stop_price
        if (entry_price - bar_low) >= be_trigger:
            candidate = min(candidate, entry_price)
        candidate = min(candidate, bar_low + trail_dist)
        return candidate if candidate < current_stop_price - 1e-12 else None
    raise ValueError(f"Unsupported side: {side}")


def ratchet_open_position_stops(
    *,
    client: Any,
    gateway: Any,
    positions: Sequence[Mapping[str, Any]],
    latest_bar_by_inst: Mapping[str, Mapping[str, float]],
    spec: Mapping[str, Any],
    allow_live_orders: bool,
) -> list[dict[str, Any]]:
    """Ratchet resting reduce-only stops in-place on closed 4h bars and reverify protection."""
    inst_to_sym = {v["instrument"]: k for k, v in SYMBOL_MAP.items()}
    updates: list[dict[str, Any]] = []
    open_orders_getter = getattr(client, "get_all_open_orders", None)
    open_orders = open_orders_getter() if callable(open_orders_getter) else []

    for pos in positions:
        size = abs(float(pos.get("size", 0) or 0))
        if size <= 0:
            continue
        inst = str(pos.get("instrument_name") or "")
        sym = inst_to_sym.get(inst)
        bar = latest_bar_by_inst.get(inst)
        if not sym or not bar:
            continue

        direction = str(pos.get("direction") or "").lower()
        side = "BUY" if direction == "buy" else ("SELL" if direction == "sell" else "")
        if not side:
            continue
        close_side = "SELL" if side == "BUY" else "BUY"
        entry_px = float(pos.get("average_price") or 0.0)
        if entry_px <= 0.0:
            continue

        stops = [
            o for o in open_orders
            if str(o.get("instrument_name") or "") == inst
            and str(o.get("order_type") or "").lower() == "stop_market"
            and o.get("reduce_only") is True
            and str(o.get("direction") or "").upper() == close_side
        ]
        if len(stops) != 1:
            continue
        stop_order = stops[0]
        cur_trigger = float(stop_order.get("trigger_price") or 0.0)
        if cur_trigger <= 0.0:
            continue

        raw_next = compute_f09_trailing_stop_update(
            side=side,
            entry_price=entry_px,
            current_stop_price=cur_trigger,
            bar_high=float(bar["high"]),
            bar_low=float(bar["low"]),
            atr=float(bar["atr"]),
            spec=spec,
        )
        if raw_next is None:
            continue
        rounded_next = float(client.round_price(sym, raw_next))
        if (side == "BUY" and rounded_next <= cur_trigger) or (side == "SELL" and rounded_next >= cur_trigger):
            continue

        record = {
            "symbol": sym,
            "order_id": str(stop_order.get("order_id") or ""),
            "previous_stop": cur_trigger,
            "target_stop": rounded_next,
            "status": "PLANNED_DRY_RUN",
        }
        if allow_live_orders:
            try:
                edit_res = client.edit_stop_loss_trigger(
                    sym,
                    record["order_id"],
                    close_side,
                    rounded_next,
                    client_label=str(stop_order.get("label") or ""),
                    expected_current_stop_price=cur_trigger,
                )
                updated_order = edit_res.get("order", edit_res) if isinstance(edit_res, Mapping) else {}
                if hasattr(gateway, "reverify_protective_stop_after_edit"):
                    gateway.reverify_protective_stop_after_edit(client, updated_order)
                record["status"] = "EDITED_AND_REVERIFIED"
            except Exception as exc:
                if "locked" in str(exc).lower() or "book_closed" in str(exc).lower():
                    record["status"] = "BOOK_LOCKED_KEEP_EXISTING_STOP"
                else:
                    raise
        updates.append(record)
    return updates


def append_forward_telemetry(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")


def summarize_f09_forward_telemetry(path: Path) -> dict[str, Any]:
    """Summarize live Testnet forward performance metrics for Stage 8 -> Stage 9 promotion."""
    if not path.is_file():
        return {"cycles": 0, "executed_entries": 0, "trailing_updates": 0, "mean_entry_slippage_bps": None}
    cycles = 0
    executed = 0
    trails = 0
    slippages: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cycles += 1
        trails += len(row.get("trailing_updates") or [])
        for entry in row.get("executed_entries") or []:
            if entry.get("execution_status") == "PROTECTED_LIVE_TESTNET":
                executed += 1
                if entry.get("entry_slippage_bps") is not None:
                    slippages.append(float(entry["entry_slippage_bps"]))
    return {
        "cycles": cycles,
        "executed_entries": executed,
        "trailing_updates": trails,
        "mean_entry_slippage_bps": round(sum(slippages) / len(slippages), 3) if slippages else None,
    }


def execute_f09_testnet_cycle(
    *,
    client: Any,
    gateway: Any,
    candles_4h: pd.DataFrame,
    funding_hourly: pd.DataFrame,
    spec: Mapping[str, Any],
    tier_cap_usdc: Decimal = Decimal("500"),
    configured_tier_name: Optional[str] = None,
    macro_calendar_events: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_live_orders: bool = False,
    now_utc: Optional[datetime] = None,
    telemetry_path: Optional[Path] = None,
    quarantined_instruments: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Run one deterministic F09 4h cycle: candle guard -> trail stops -> new entries -> telemetry."""
    now = now_utc or datetime.now(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    r_cfg = spec["execution_and_risk_rule"]
    max_positions = int(r_cfg["max_concurrent_positions"])
    risk_limits = RiskLimits(
        risk_fraction=Decimal(str(r_cfg["risk_per_trade_fraction"])),
        max_notional_fraction=Decimal(str(r_cfg["max_notional_weight"])),
        tier_cap=tier_cap_usdc,
        taker_fee_rate=Decimal("0.00035"),
    )

    quarantined = {str(x).strip() for x in (quarantined_instruments or ()) if str(x).strip()}
    try:
        venue_locked = bool(client.is_venue_locked("USDC", instrument_name="BTC_USDC-PERPETUAL"))
    except TypeError:
        venue_locked = bool(client.is_venue_locked("USDC"))
    if venue_locked:
        lock_diag = "VENUE_OR_BTC_INDEX_LOCKED"
        try:
            st_diag = client.get_platform_status()
            lock_diag = f"status={st_diag.get('locked')}:btc_locked={'btc_usdc' in st_diag.get('locked_indices', [])}"
        except Exception as exc:
            lock_diag = f"STATUS_UNREADABLE_FAIL_CLOSED:{type(exc).__name__}"
        result = {
            "status": "HOLD_VENUE_LOCKED",
            "venue_lock_reason": lock_diag,
            "timestamp_utc": now.isoformat(),
            "allow_live_orders": allow_live_orders,
            "trailing_updates": [],
            "planned_orders": [],
            "executed_entries": [],
        }
        if telemetry_path is not None:
            append_forward_telemetry(telemetry_path, result)
        return result

    snap = client.get_risk_capital_snapshot()
    if not snap.get("entry_enabled"):
        result = {
            "status": "HOLD_ENTRY_DISABLED",
            "timestamp_utc": now.isoformat(),
            "reason": snap.get("risk_block_reason"),
            "allow_live_orders": allow_live_orders,
            "trailing_updates": [],
            "planned_orders": [],
            "executed_entries": [],
        }
        if telemetry_path is not None:
            append_forward_telemetry(telemetry_path, result)
        return result

    clean_candles, candle_rejections = sanitize_closed_4h_candles(candles_4h, now_utc_ms=now_ms)
    if clean_candles.empty or "BTC_USDC-PERPETUAL" in candle_rejections:
        result = {
            "status": "HOLD_MARKET_DATA_INVALID",
            "timestamp_utc": now.isoformat(),
            "candle_rejections": candle_rejections,
            "allow_live_orders": allow_live_orders,
            "trailing_updates": [],
            "planned_orders": [],
            "executed_entries": [],
        }
        if telemetry_path is not None:
            append_forward_telemetry(telemetry_path, result)
        return result

    equity_dec = Decimal(str(snap["risk_equity"]))
    tier_name = configured_tier_name or resolve_default_tier_name(equity_dec, spec)
    events = list(macro_calendar_events) if macro_calendar_events is not None else load_macro_calendar_events()

    capital = RiskCapital(
        equity=equity_dec,
        currency="USDC",
        available_funds=Decimal(str(snap["available_funds"])),
        margin_mode=str(snap["margin_mode"]),
        source="deribit_testnet_account_summaries",
    )

    positions = [
        p for p in client.get_positions()
        if str(p.get("instrument_name") or "") not in quarantined
    ]
    open_instruments = {
        str(p.get("instrument_name"))
        for p in positions
        if abs(float(p.get("size", 0) or 0)) > 0
    }
    supported = set(client.get_tradeable())
    candidates, latest_bar_by_inst = evaluate_latest_f09_candidates(
        clean_candles, funding_hourly, spec, supported_symbols=supported
    )

    # 1. Ratchet trailing stops on existing open positions BEFORE new entries
    trailing_updates = ratchet_open_position_stops(
        client=client,
        gateway=gateway,
        positions=positions,
        latest_bar_by_inst=latest_bar_by_inst,
        spec=spec,
        allow_live_orders=allow_live_orders,
    )

    # 2. Evaluate & execute new entries
    planned: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []

    for cand in candidates:
        if len(open_instruments) + len(executed) >= max_positions:
            break
        if cand["instrument_name"] in open_instruments:
            planned.append({
                "symbol": cand["symbol"],
                "side": cand["side"],
                "admitted": False,
                "reasons": ["POSITION_ALREADY_OPEN_AUTO_SKIP"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue

        sym = cand["symbol"]
        inst = cand["instrument_name"]
        if inst in quarantined:
            continue
        try:
            inst_locked = bool(client.is_venue_locked("USDC", instrument_name=inst))
        except TypeError:
            inst_locked = False
        if inst_locked:
            planned.append({
                "symbol": sym,
                "side": cand["side"],
                "admitted": False,
                "reasons": ["INSTRUMENT_INDEX_LOCKED"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        inst_spec = build_instrument_spec(client, sym)
        live_px = float(client.get_live_price(sym) or cand["reference_price"])
        stop_px = float(client.round_price(sym, cand["stop_price"]))
        spread_info = client.get_order_book_spread(sym)
        spread_pct = Decimal(str(spread_info.get("spread_pct", 999.0)))
        atr_pct = Decimal(str(cand["atr"])) / Decimal(str(live_px))
        liq_px = Decimal(str(live_px)) * (Decimal("0.55") if cand["side"] == "BUY" else Decimal("1.45"))
        funding_getter = getattr(client, "get_funding_rate", None)
        raw_funding = funding_getter(sym) if callable(funding_getter) else 0.0
        funding_rate = Decimal(str(raw_funding if raw_funding is not None else 0.0))

        decision = evaluate_pre_trade_admission(
            symbol=sym,
            side=cand["side"],
            underlying_type="crypto",
            venue_locked=venue_locked,
            now_utc_ms=now_ms,
            macro_calendar_events=events,
            equity_usdc=equity_dec,
            configured_tier_name=tier_name,
            atr_pct=atr_pct,
            spread_pct=spread_pct,
            entry_price=Decimal(str(live_px)),
            stop_price=Decimal(str(stop_px)),
            liquidation_price=liq_px,
            expected_hold_hours=Decimal("48"),
            funding_rate_8h=funding_rate,
            entry_mode="taker",
        )

        size_res = None
        admitted = decision.admitted
        reasons = list(decision.reasons)
        if admitted:
            size_res = calculate_position_size(
                capital,
                inst_spec,
                entry_price=Decimal(str(live_px)),
                stop_price=Decimal(str(stop_px)),
                limits=risk_limits,
                risk_multiplier=decision.effective_risk_multiplier,
            )
            if not size_res.accepted:
                admitted = False
                reasons.append(f"SIZING_REJECTED:{size_res.reason}")

        item_summary = {
            "symbol": sym,
            "side": cand["side"],
            "entry_price": live_px,
            "stop_price": stop_px,
            "spread_bps": round(float(spread_pct) * 10000.0, 3),
            "admitted": admitted,
            "reasons": reasons,
            "tier_name": decision.tier_name,
            "quantity": str(size_res.quantity) if (size_res and size_res.accepted) else "0",
            "notional_usdc": str(size_res.notional) if (size_res and size_res.accepted) else "0",
        }
        planned.append(item_summary)

        if not allow_live_orders or not admitted or size_res is None:
            continue

        qty = float(size_res.quantity)
        entry_label = f"f09e_{sym.lower()}_{uuid.uuid4().hex[:14]}"
        stop_label = f"f09s_{sym.lower()}_{uuid.uuid4().hex[:14]}"
        close_side = "SELL" if cand["side"] == "BUY" else "BUY"

        try:
            entry_res = client.place_market_order(
                sym, cand["side"], qty, reduce_only=False, client_label=entry_label
            )
        except OrderOutcomeUnknown:
            raise
        except DeribitRPCError as exc:
            executed.append({
                **item_summary,
                "execution_status": f"SKIPPED_EXCHANGE_RPC_{exc.code or 'REJECTED'}",
            })
            continue
        entry_order = entry_res.get("order", entry_res) if isinstance(entry_res, dict) else {}
        filled_qty = float(entry_order.get("filled_amount", 0) or 0)
        if filled_qty <= 0:
            executed.append({**item_summary, "execution_status": "ENTRY_UNFILLED_IOC"})
            continue

        avg_fill = float(entry_order.get("average_price") or live_px)
        slip_bps = ((avg_fill - live_px) / live_px) * 10000.0 * (1.0 if cand["side"] == "BUY" else -1.0)

        stop_res = client.place_stop_loss(
            sym, close_side, filled_qty, stop_px, client_label=stop_label
        )
        stop_order = stop_res.get("order", stop_res) if isinstance(stop_res, dict) else {}
        stop_oid = str(stop_order.get("order_id") or "")

        client.confirm_execution_protection(
            symbol=sym,
            entry_client_order_id=entry_label,
            stop_client_order_id=stop_label,
            protective_order_id=stop_oid,
            protected_quantity=str(Decimal(str(filled_qty))),
            evidence={"strategy": spec["spec_id"], "signal_key": cand["signal_key"]},
        )
        open_instruments.add(cand["instrument_name"])
        executed.append({
            **item_summary,
            "execution_status": "PROTECTED_LIVE_TESTNET",
            "entry_label": entry_label,
            "stop_label": stop_label,
            "protective_order_id": stop_oid,
            "filled_quantity": filled_qty,
            "average_fill_price": avg_fill,
            "entry_slippage_bps": round(slip_bps, 3),
        })

    result = {
        "status": "COMPLETED",
        "timestamp_utc": now.isoformat(),
        "spec_id": spec["spec_id"],
        "allow_live_orders": allow_live_orders,
        "candle_rejections": candle_rejections,
        "trailing_updates": trailing_updates,
        "candidates_evaluated": len(candidates),
        "planned_orders": planned,
        "executed_entries": executed,
    }
    if telemetry_path is not None:
        append_forward_telemetry(telemetry_path, result)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "live-testnet"], default="dry-run")
    parser.add_argument("--ledger-backend", choices=["sqlite", "postgres"], default="sqlite")
    parser.add_argument("--refresh-live-candles", action="store_true")
    parser.add_argument("--tier-cap-usdc", default="500")
    parser.add_argument("--quarantined-instruments", default="HBAR_USDC-PERPETUAL")
    parser.add_argument(
        "--ledger-db",
        default=str(Path(os.getenv("LOCALAPPDATA", ".")) / "CryptoBot" / "F09TestnetLive" / "f09_testnet_ledger.sqlite"),
    )
    parser.add_argument(
        "--telemetry-file",
        default=str(Path(os.getenv("LOCALAPPDATA", ".")) / "CryptoBot" / "F09TestnetLive" / "f09_forward_telemetry.jsonl"),
    )
    args = parser.parse_args(argv)

    spec = load_f09_spec()
    _env_arch = (os.getenv("F09_ARCHIVE_PARQUET_DIR") or os.getenv("DERIBIT_ARCHIVE_DIR") or "").strip()
    _candidates = [
        Path(_env_arch) if _env_arch else None,
        Path.cwd() / "research_outputs" / "parquet",
        Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Deribit_Research_Archive_v1\parquet"),
    ]
    arch = next((c for c in _candidates if c is not None and (c / "candles_4h.parquet").exists()), None)
    if arch is None:
        arch = Path.cwd() / ".tmp_f09_parquet"
        arch.mkdir(parents=True, exist_ok=True)
    _c4_path = arch / "candles_4h.parquet"
    _c4_cols = ["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"]
    if _c4_path.exists():
        c4 = pd.read_parquet(_c4_path, columns=_c4_cols)
    else:
        c4 = pd.DataFrame(columns=_c4_cols)
    _fh_path = arch / "funding_hourly.parquet"
    if _fh_path.exists():
        fh = pd.read_parquet(_fh_path)
    else:
        fh = pd.DataFrame(columns=["instrument_name", "timestamp_ms", "funding_rate"])

    allow_live = args.mode == "live-testnet"
    if allow_live:
        creds = validate_deribit_testnet_mutation_environment()
        client = DeribitClient(
            creds.client_id,
            creds.client_secret,
            testnet=True,
            auth_scope="trade:read_write account:read",
            allow_mutations=True,
        )
        if args.ledger_backend == "postgres":
            gateway = bind_durable_testnet_gateway(client)
        else:
            ledger = ExecutionLedger(args.ledger_db, require_writer_fence=True)
            gateway = create_deribit_execution_gateway(
                ledger,
                client._get_order_breaker(),
                account_id=os.getenv("DERIBIT_EXECUTION_ACCOUNT_ID", "deribit_testnet_f09"),
                owner_id=f"f09_live_{uuid.uuid4().hex[:12]}",
                close_ledger=True,
            )
            gateway.bind_exchange_client(client)
            client.bind_execution_gateway(gateway)
    else:
        ro_id = os.environ["DERIBIT_TESTNET_READONLY_CLIENT_ID"]
        ro_sec = os.environ["DERIBIT_TESTNET_READONLY_CLIENT_SECRET"]
        client = DeribitClient(ro_id, ro_sec, testnet=True, auth_scope="trade:read account:read", allow_mutations=False)
        ledger = ExecutionLedger(":memory:", require_writer_fence=True)
        gateway = create_deribit_execution_gateway(
            ledger,
            client._get_order_breaker(),
            account_id="deribit_testnet_readonly_preview",
            owner_id=f"f09_dry_{uuid.uuid4().hex[:12]}",
            close_ledger=True,
        )

    try:
        now = datetime.now(timezone.utc)
        q_set = {x.strip() for x in args.quarantined_instruments.split(",") if x.strip()}
        if args.refresh_live_candles:
            insts = sorted(
                i for i in {"BTC_USDC-PERPETUAL", *[client.get_instrument_name(s) for s in client.get_tradeable()]}
                if i not in q_set
            )
            c4 = refresh_live_4h_candles(client, c4, instruments=insts, now_utc_ms=int(now.timestamp() * 1000))
        res = execute_f09_testnet_cycle(
            client=client,
            gateway=gateway,
            candles_4h=c4,
            funding_hourly=fh,
            spec=spec,
            tier_cap_usdc=Decimal(str(args.tier_cap_usdc)),
            allow_live_orders=allow_live,
            now_utc=now,
            telemetry_path=Path(args.telemetry_file),
            quarantined_instruments=[x.strip() for x in args.quarantined_instruments.split(",") if x.strip()],
        )
        print(json.dumps(res, indent=2, sort_keys=True))
    finally:
        gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
