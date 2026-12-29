#!/usr/bin/env python3
"""Isolated F10 Mainnet-Shadow + Deribit Testnet Live Runner.

Role split:
  1. Mainnet Shadow Book (26+ symbols, all 3 Zarattini 1D variants) accrues live
     Deribit Mainnet 8h/hourly funding (`interest_1h`), 21 bps fee, gap-through stops,
     and 30d USD volume tie-breaking under identical `max_open=6 / 3.0% heat` caps.
     Edge evidence & promotion (MinTRL + forward DSR at N=120) come strictly from here.
  2. Deribit Testnet Live Lane (`deribit_testnet_f10`, `1D_ENS_20_40_60_ALIGNED` only)
     validates real order placement, native stop-market protection, 4H ATR stop
     ratchets, and reconciliation using a dedicated F10 subaccount & isolated `f10db`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import SYMBOLS
from daily_risk_control import evaluate_daily_risk_guard
from deribit_client import DeribitClient, DeribitRPCError, SYMBOL_MAP


def usdt_to_deribit_instrument(symbol: str) -> str:
    entry = SYMBOL_MAP.get(symbol)
    if isinstance(entry, Mapping) and entry.get("instrument"):
        return str(entry["instrument"])
    return symbol[:-4] + "_USDC-PERPETUAL" if symbol.endswith("USDT") else symbol
from deribit_execution_gateway import (
    DeribitExecutionGateway,
    ExecutionGatewayOutcomeUnknown,
    create_deribit_execution_gateway,
)
from exchange_environment_guard import validate_deribit_testnet_mutation_environment
from exchange_reliability import CircuitBreaker, ExecutionLedger, InstrumentSpec
from f10_daily_ensemble import (
    DAY_MS,
    FOUR_HOURS_MS,
    PINNED_F10_SPEC_HASH,
    check_manual_halt_required,
    compute_drawdown_r_and_pct,
    compute_f10_spec_hash,
    compute_f10_wave_heartbeat,
    compute_funding_r_between,
    evaluate_variant_latest_signals,
    load_f10_spec,
    resample_closed_4h_to_1d,
    size_testnet_order_without_clipping,
    verify_f10_spec_freeze,
)
from postgres_execution_ledger import PostgresExecutionLedger

F10_ACCOUNT_ID = "deribit_testnet_f10"
MANUAL_RESET_ACK = "I_ACKNOWLEDGE_F10_MANUAL_RESTART"


def _is_postgres(ledger: Any) -> bool:
    return isinstance(ledger, PostgresExecutionLedger) or hasattr(ledger, "_connect") and hasattr(ledger, "_dsn")


def _q(query: str, is_pg: bool) -> str:
    return query.replace("?", "%s") if is_pg else query


def _exec_fetchall(ledger: Any, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    is_pg = _is_postgres(ledger)
    q = _q(query, is_pg)
    if is_pg:
        with ledger._connect() as conn:
            rows = conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]
    cur = ledger._conn.execute(q, params)
    return [dict(r) for r in cur.fetchall()]


def _exec_write(ledger: Any, query: str, params: tuple[Any, ...] = ()) -> None:
    is_pg = _is_postgres(ledger)
    q = _q(query, is_pg)
    if is_pg:
        with ledger._connect() as conn:
            conn.execute(q, params)
            conn.commit()
        return
    ledger._conn.execute(q, params)
    ledger._conn.commit()


def ensure_sqlite_f10_tables(ledger: ExecutionLedger) -> None:
    """Initialize F10 shadow & halt tables in local/pytest SQLite only (never Postgres)."""
    if _is_postgres(ledger):
        return
    ledger._conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS f10_forward_cycles (
            cycle_id TEXT PRIMARY KEY,
            exchange TEXT NOT NULL,
            environment TEXT NOT NULL,
            account_id TEXT NOT NULL,
            spec_id TEXT NOT NULL,
            spec_hash TEXT NOT NULL,
            mode TEXT NOT NULL,
            day_bar_ms INTEGER NOT NULL,
            bar_4h_ms INTEGER NOT NULL,
            halted INTEGER NOT NULL DEFAULT 0,
            halt_reason TEXT,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS f10_shadow_positions (
            shadow_id TEXT PRIMARY KEY,
            variant_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_day_ms INTEGER NOT NULL,
            entry_price TEXT NOT NULL,
            initial_stop_price TEXT NOT NULL,
            current_stop_price TEXT NOT NULL,
            risk_distance TEXT NOT NULL,
            weight TEXT NOT NULL DEFAULT '1.0',
            state TEXT NOT NULL,
            accrued_funding_r TEXT NOT NULL DEFAULT '0',
            last_funding_ms INTEGER NOT NULL DEFAULT 0,
            exit_ts_ms INTEGER,
            exit_price TEXT,
            exit_reason TEXT,
            gross_r TEXT,
            fee_r TEXT,
            net_r TEXT,
            weighted_r TEXT,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            UNIQUE (variant_id, symbol, entry_day_ms)
        );
        CREATE TABLE IF NOT EXISTS f10_shadow_decisions (
            decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
            cycle_id TEXT NOT NULL,
            variant_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            day_bar_ms INTEGER NOT NULL,
            action TEXT NOT NULL,
            reason_code TEXT NOT NULL,
            counterfactual_eligible INTEGER NOT NULL DEFAULT 0,
            usd_vol_30d REAL NOT NULL DEFAULT 0.0,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS f10_halt_state (
            account_id TEXT PRIMARY KEY,
            halted INTEGER NOT NULL DEFAULT 0,
            halt_reason TEXT,
            drawdown_r TEXT NOT NULL DEFAULT '0',
            drawdown_pct TEXT NOT NULL DEFAULT '0',
            halted_at REAL,
            cleared_by TEXT,
            cleared_at REAL,
            updated_at REAL NOT NULL
        );
        """
    )
    ledger._conn.commit()


def fetch_mainnet_4h_candles_with_errors(
    instruments: Sequence[str],
    *,
    now_utc_ms: int,
    lookback_days: int = 120,
    mainnet_client: Any = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Fetch closed 1H candles from Deribit Mainnet with strict (connect, read) timeouts and error reporting."""
    start_ms = int(now_utc_ms) - int(lookback_days) * DAY_MS
    frames: list[pd.DataFrame] = []
    fetch_errors: dict[str, str] = {}
    sess = requests.Session()
    for idx_i, inst in enumerate(instruments):
        if idx_i > 0 and mainnet_client is None:
            time.sleep(0.05)
        try:
            if mainnet_client is not None and hasattr(mainnet_client, "get_tradingview_chart_data"):
                res = mainnet_client.get_tradingview_chart_data(inst, start_ms, int(now_utc_ms), "60")
            else:
                res = None
                last_err: Exception | None = None
                for attempt in range(2):
                    try:
                        resp = sess.get(
                            "https://www.deribit.com/api/v2/public/get_tradingview_chart_data",
                            params={
                                "instrument_name": inst,
                                "start_timestamp": start_ms,
                                "end_timestamp": int(now_utc_ms),
                                "resolution": "60",
                            },
                            timeout=(5.0, 10.0),
                        )
                        resp.raise_for_status()
                        res = (resp.json() or {}).get("result") or {}
                        last_err = None
                        break
                    except Exception as exc:
                        last_err = exc
                        if attempt == 0:
                            time.sleep(0.3)
                if last_err is not None:
                    raise last_err
            if not isinstance(res, Mapping) or res.get("status") != "ok" or not res.get("ticks"):
                fetch_errors[str(inst)] = "CHART_STATUS_NOT_OK_OR_EMPTY"
                continue
            d1h = pd.DataFrame({
                "timestamp_ms": [int(t) for t in res["ticks"]],
                "open": [float(x) for x in res["open"]],
                "high": [float(x) for x in res["high"]],
                "low": [float(x) for x in res["low"]],
                "close": [float(x) for x in res["close"]],
                "volume": [float(x) for x in res["volume"]],
            }).sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last")
            d1h["bar_4h_ms"] = (d1h["timestamp_ms"] // FOUR_HOURS_MS) * FOUR_HOURS_MS
            g = (
                d1h.groupby("bar_4h_ms", sort=True)
                .agg(
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    volume=("volume", "sum"),
                    cnt=("timestamp_ms", "count"),
                )
                .reset_index()
            )
            g = g[(g["cnt"] == 4) & ((g["bar_4h_ms"] + FOUR_HOURS_MS) <= int(now_utc_ms))].copy()
            if g.empty:
                fetch_errors[str(inst)] = "NO_COMPLETE_4H_BUCKETS"
                continue
            g["instrument_name"] = inst
            g = g.rename(columns={"bar_4h_ms": "timestamp_ms"})[
                ["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"]
            ]
            frames.append(g)
        except Exception as exc:
            fetch_errors[str(inst)] = f"FETCH_ERROR:{type(exc).__name__}"
            continue
    if not frames:
        return pd.DataFrame(columns=["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"]), fetch_errors
    return pd.concat(frames, ignore_index=True).sort_values(["instrument_name", "timestamp_ms"]).reset_index(drop=True), fetch_errors


def fetch_mainnet_4h_candles(
    instruments: Sequence[str],
    *,
    now_utc_ms: int,
    lookback_days: int = 120,
    mainnet_client: Any = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper returning the 4H DataFrame."""
    df, _ = fetch_mainnet_4h_candles_with_errors(
        instruments,
        now_utc_ms=now_utc_ms,
        lookback_days=lookback_days,
        mainnet_client=mainnet_client,
    )
    return df


def fetch_mainnet_funding_history(
    instrument: str,
    *,
    start_ms: int,
    end_ms: int,
    funding_fetcher: Any = None,
) -> list[dict[str, Any]]:
    if end_ms <= start_ms:
        return []
    if funding_fetcher is not None:
        return list(funding_fetcher(instrument, start_ms, end_ms) or [])
    try:
        resp = requests.get(
            "https://www.deribit.com/api/v2/public/get_funding_rate_history",
            params={"instrument_name": instrument, "start_timestamp": int(start_ms), "end_timestamp": int(end_ms)},
            timeout=(5.0, 10.0),
        )
        res = (resp.json() or {}).get("result") or []
        return list(res) if isinstance(res, list) else []
    except Exception:
        return []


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


def update_shadow_book(
    ledger: Any,
    *,
    cycle_id: str,
    spec: Mapping[str, Any],
    bars_1d_by_inst: Mapping[str, pd.DataFrame],
    now_utc: datetime,
    funding_fetcher: Any = None,
) -> dict[str, Any]:
    """Advance Mainnet shadow positions (including 8h/hourly funding & trailing stops) for all 3 variants."""
    now_ts = now_utc.timestamp()
    fee_bps = float(spec["execution_and_risk_rule"]["cost_model_bps"])
    max_open = int(spec["execution_and_risk_rule"]["max_concurrent_positions"])
    risk_frac = float(spec["execution_and_risk_rule"]["risk_per_trade_fraction"])
    max_heat_frac = float(spec["execution_and_risk_rule"]["max_portfolio_heat_fraction"])
    catchup = spec["signal_rule"]["catchup_rule"]
    allow_catchup = bool(catchup.get("enabled_in_shadow", True))
    max_cbars = int(catchup.get("max_bars_stale", 2))
    max_catr = float(catchup.get("max_drift_atr", 0.5))

    # Passive options-surface telemetry (TRIAL-0001/TRIAL-0005 observation only; zero gating/filtering)
    passive_surface: dict[str, float] = {}
    try:
        import gzip
        from scripts.archive_alt_data import extract_alt_data_features
        arch_dir = REPO_ROOT / "data" / "archives"
        if arch_dir.exists():
            for arch_p in sorted(arch_dir.glob("*.json.gz"), reverse=True)[:2]:
                with gzip.open(arch_p, "rt", encoding="utf-8") as gz:
                    feats = extract_alt_data_features(json.load(gz))
                passive_surface = {
                    k: round(float(feats[k]), 4)
                    for k in ("btc_dvol", "btc_rr25_7d", "btc_iv_term_slope_7d_30d")
                    if k in feats
                }
                if passive_surface:
                    break
    except Exception:
        passive_surface = {}

    variant_reports: dict[str, Any] = {}
    for vcfg in spec["shadow_variants"]:
        vid = str(vcfg["variant_id"])
        atr_mult = float(vcfg.get("trailing_atr_mult", 3.0))
        open_rows = _exec_fetchall(
            ledger,
            "SELECT * FROM f10_shadow_positions WHERE variant_id = ? AND state = 'OPEN' ORDER BY created_at ASC",
            (vid,),
        )
        closed_this_cycle = 0
        opened_this_cycle = 0
        kept_open: list[dict[str, Any]] = []

        # 1. Update open positions: accrue funding + check gap-aware stops + ratchet ATR trail
        for pos in open_rows:
            sym = str(pos["symbol"])
            inst = usdt_to_deribit_instrument(sym)
            df = bars_1d_by_inst.get(inst)
            if df is None or df.empty:
                kept_open.append(pos)
                continue
            latest_bar = df.iloc[-1]
            bar_day_ms = int(latest_bar["day_ms"])
            bar_end_ms = bar_day_ms + DAY_MS
            entry_day_ms = int(pos["entry_day_ms"])
            entry_px = float(pos["entry_price"])
            cur_stop = float(pos["current_stop_price"])
            risk_dist = float(pos["risk_distance"])
            wt = float(pos["weight"])
            side = str(pos["side"]).upper()
            accrued_f_r = float(pos.get("accrued_funding_r") or 0.0)
            last_f_ms = int(pos.get("last_funding_ms") or entry_day_ms + DAY_MS)

            # Accrue real Deribit funding strictly up to latest closed day end
            if bar_end_ms > last_f_ms:
                f_rows = fetch_mainnet_funding_history(inst, start_ms=last_f_ms, end_ms=bar_end_ms, funding_fetcher=funding_fetcher)
                inc_f_r, new_f_ms = compute_funding_r_between(
                    f_rows,
                    last_funding_ms=last_f_ms,
                    up_to_ms=bar_end_ms,
                    side=side,
                    entry_price=entry_px,
                    risk_distance=risk_dist,
                )
                accrued_f_r += inc_f_r
                last_f_ms = max(last_f_ms, new_f_ms, bar_end_ms)

            # Only check stops on bars strictly AFTER entry day
            stopped = False
            exit_px = None
            if bar_day_ms > entry_day_ms:
                o_px = float(latest_bar["open"])
                h_px = float(latest_bar["high"])
                l_px = float(latest_bar["low"])
                c_px = float(latest_bar["close"])
                if side == "BUY" and l_px <= cur_stop:
                    exit_px = min(cur_stop, o_px)
                    stopped = True
                elif side == "SELL" and h_px >= cur_stop:
                    exit_px = max(cur_stop, o_px)
                    stopped = True
                else:
                    # Compute 14-day ATR on df to trail stop strictly upward/downward
                    h_s = df["high"].astype(float)
                    l_s = df["low"].astype(float)
                    c_s = df["close"].astype(float)
                    tr = pd.concat([h_s - l_s, (h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()], axis=1).max(axis=1)
                    atr_val = float(tr.rolling(int(vcfg.get("atr_period", 14))).mean().iloc[-1])
                    if math.isfinite(atr_val) and atr_val > 0:
                        if side == "BUY":
                            cur_stop = max(cur_stop, c_px - atr_mult * atr_val)
                        else:
                            cur_stop = min(cur_stop, c_px + atr_mult * atr_val)

            if stopped and exit_px is not None:
                raw_r = ((exit_px - entry_px) / risk_dist) if side == "BUY" else ((entry_px - exit_px) / risk_dist)
                fee_r = (fee_bps / 10000.0) / (risk_dist / entry_px)
                net_r = raw_r - fee_r + accrued_f_r
                weighted_r = net_r * wt
                _exec_write(
                    ledger,
                    """
                    UPDATE f10_shadow_positions
                    SET state = 'CLOSED', current_stop_price = ?, accrued_funding_r = ?, last_funding_ms = ?,
                        exit_ts_ms = ?, exit_price = ?, exit_reason = ?, gross_r = ?, fee_r = ?,
                        net_r = ?, weighted_r = ?, updated_at = ?
                    WHERE shadow_id = ?
                    """,
                    (
                        f"{cur_stop:.8f}",
                        f"{accrued_f_r:.8f}",
                        bar_end_ms,
                        bar_end_ms,
                        f"{exit_px:.8f}",
                        "GAP_AWARE_ATR_STOP",
                        f"{raw_r:.8f}",
                        f"{fee_r:.8f}",
                        f"{net_r:.8f}",
                        f"{weighted_r:.8f}",
                        now_ts,
                        pos["shadow_id"],
                    ),
                )
                closed_this_cycle += 1
            else:
                _exec_write(
                    ledger,
                    """
                    UPDATE f10_shadow_positions
                    SET current_stop_price = ?, accrued_funding_r = ?, last_funding_ms = ?, updated_at = ?
                    WHERE shadow_id = ?
                    """,
                    (f"{cur_stop:.8f}", f"{accrued_f_r:.8f}", last_f_ms, now_ts, pos["shadow_id"]),
                )
                kept_open.append(pos)

        # 2. Evaluate new candidates on latest closed 1D bar (volume-ranked descending)
        cands, _diags = evaluate_variant_latest_signals(
            bars_1d_by_inst,
            vcfg,
            allow_catchup=allow_catchup,
            max_catchup_bars=max_cbars,
            max_catchup_drift_atr=max_catr,
        )
        reason_counts: dict[str, int] = {}
        for _d in _diags:
            rc = str(_d.get("reason_code") or "UNKNOWN")
            reason_counts[rc] = reason_counts.get(rc, 0) + 1
        open_syms = {str(p["symbol"]) for p in kept_open}
        used_heat = sum(float(p["weight"]) * risk_frac for p in kept_open)
        for cand in cands:
            if cand.symbol in open_syms:
                _exec_write(
                    ledger,
                    """
                    INSERT INTO f10_shadow_decisions
                    (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                    VALUES (?, ?, ?, ?, 'SKIP', 'ALREADY_OPEN_SHADOW', ?, ?, ?, ?)
                    """,
                    (cycle_id, vid, cand.symbol, cand.day_bar_ms, False, cand.usd_vol_30d, json.dumps({"side": cand.side}), now_ts),
                )
                continue
            add_heat = float(cand.weight) * risk_frac
            if len(open_syms) >= max_open or (used_heat + add_heat) > (max_heat_frac + 1e-12):
                _exec_write(
                    ledger,
                    """
                    INSERT INTO f10_shadow_decisions
                    (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                    VALUES (?, ?, ?, ?, 'SKIP_COUNTERFACTUAL', 'PORTFOLIO_CAP_FULL', ?, ?, ?, ?)
                    """,
                    (
                        cycle_id, vid, cand.symbol, cand.day_bar_ms, True, cand.usd_vol_30d,
                        json.dumps({"side": cand.side, "open_count": len(open_syms), "used_heat": used_heat, "passive_options_surface": passive_surface}),
                        now_ts,
                    ),
                )
                continue

            existing_same_day = _exec_fetchall(
                ledger,
                "SELECT shadow_id FROM f10_shadow_positions WHERE variant_id = ? AND symbol = ? AND entry_day_ms = ?",
                (vid, cand.symbol, cand.day_bar_ms),
            )
            if existing_same_day:
                continue

            shadow_id = f"{vid}_{cand.symbol}_{cand.day_bar_ms}"
            _exec_write(
                ledger,
                """
                INSERT INTO f10_shadow_positions
                (shadow_id, variant_id, symbol, side, entry_day_ms, entry_price, initial_stop_price,
                 current_stop_price, risk_distance, weight, state, accrued_funding_r, last_funding_ms,
                 payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', '0', ?, ?, ?, ?)
                """,
                (
                    shadow_id,
                    vid,
                    cand.symbol,
                    cand.side,
                    cand.day_bar_ms,
                    f"{cand.entry_ref_price:.8f}",
                    f"{cand.initial_stop_price:.8f}",
                    f"{cand.initial_stop_price:.8f}",
                    f"{cand.risk_distance:.8f}",
                    f"{cand.weight:.4f}",
                    cand.day_bar_ms + DAY_MS,
                    json.dumps({"is_catchup": cand.is_catchup, "catchup_bars_late": cand.catchup_bars_late, "usd_vol_30d": cand.usd_vol_30d}),
                    now_ts,
                    now_ts,
                ),
            )
            _exec_write(
                ledger,
                """
                INSERT INTO f10_shadow_decisions
                (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                VALUES (?, ?, ?, ?, 'OPEN_SHADOW', ?, ?, ?, ?, ?)
                """,
                (
                    cycle_id, vid, cand.symbol, cand.day_bar_ms,
                    "SHADOW_CATCHUP_ENTRY" if cand.is_catchup else "SHADOW_ENTRY",
                    False, cand.usd_vol_30d,
                    json.dumps({"side": cand.side, "entry_ref_price": cand.entry_ref_price, "passive_options_surface": passive_surface}),
                    now_ts,
                ),
            )
            open_syms.add(cand.symbol)
            used_heat += add_heat
            opened_this_cycle += 1

        variant_reports[vid] = {
            "open_after": len(open_syms),
            "opened_this_cycle": opened_this_cycle,
            "closed_this_cycle": closed_this_cycle,
            "symbols_evaluated": len(_diags),
            "candidates_found": len(cands),
            "reason_counts": reason_counts,
        }
    return variant_reports


def _set_halt_row(ledger: Any, *, reason: str, drawdown_r: float, drawdown_pct: float, now_ts: float) -> None:
    rows = _exec_fetchall(ledger, "SELECT account_id FROM f10_halt_state WHERE account_id = ?", (F10_ACCOUNT_ID,))
    if rows:
        _exec_write(
            ledger,
            """
            UPDATE f10_halt_state
            SET halted = ?, halt_reason = ?, drawdown_r = ?, drawdown_pct = ?, halted_at = COALESCE(halted_at, ?), updated_at = ?
            WHERE account_id = ?
            """,
            (True, reason, f"{drawdown_r:.4f}", f"{drawdown_pct:.6f}", now_ts, now_ts, F10_ACCOUNT_ID),
        )
    else:
        _exec_write(
            ledger,
            """
            INSERT INTO f10_halt_state (account_id, halted, halt_reason, drawdown_r, drawdown_pct, halted_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (F10_ACCOUNT_ID, True, reason, f"{drawdown_r:.4f}", f"{drawdown_pct:.6f}", now_ts, now_ts),
        )


def clear_f10_manual_halt(ledger: Any, *, ack: str, actor: str, now_ts: float | None = None) -> dict[str, Any]:
    if str(ack or "").strip() != MANUAL_RESET_ACK:
        raise ValueError(f"Manual reset requires --ack {MANUAL_RESET_ACK}")
    if not str(actor or "").strip():
        raise ValueError("--actor is required to clear a manual F10 halt")
    ts = now_ts or time.time()
    _exec_write(
        ledger,
        """
        UPDATE f10_halt_state
        SET halted = ?, cleared_by = ?, cleared_at = ?, updated_at = ?
        WHERE account_id = ?
        """,
        (False, str(actor).strip(), ts, ts, F10_ACCOUNT_ID),
    )
    return {"account_id": F10_ACCOUNT_ID, "halted": False, "cleared_by": str(actor).strip()}


def is_instrument_open_on_testnet(client: Any, symbol: str) -> tuple[bool, str]:
    inst = client.get_instrument_name(symbol) if hasattr(client, "get_instrument_name") else usdt_to_deribit_instrument(symbol)
    try:
        info = client.get_instrument_info(symbol) if hasattr(client, "get_instrument_info") else {}
        if isinstance(info, Mapping) and info.get("is_active") is False:
            return False, "TESTNET_INACTIVE"
        if hasattr(client, "_get"):
            tick = client._get("/public/ticker", {"instrument_name": inst})
            if isinstance(tick, Mapping) and str(tick.get("state") or "").lower() != "open":
                return False, f"TESTNET_STATE_{str(tick.get('state') or 'unknown').upper()}"
        elif hasattr(client, "get_ticker"):
            tick = client.get_ticker(inst)
            if isinstance(tick, Mapping) and str(tick.get("state") or "").lower() != "open":
                return False, f"TESTNET_STATE_{str(tick.get('state') or 'unknown').upper()}"
    except Exception as exc:
        return False, f"TESTNET_CHECK_ERROR:{type(exc).__name__}"
    return True, "OPEN"


def ratchet_live_f10_stops(
    client: Any,
    gateway: DeribitExecutionGateway,
    *,
    bars_1d_by_inst: Mapping[str, pd.DataFrame],
    atr_period: int = 14,
    atr_mult: float = 3.0,
    allow_live_orders: bool = False,
) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    positions = list(client.get_positions() or []) if hasattr(client, "get_positions") else []
    open_orders = list(client.get_all_open_orders() or []) if hasattr(client, "get_all_open_orders") else []

    for pos in positions:
        inst = str(pos.get("instrument_name") or "")
        size = float(client.position_size_from_record(pos)) if hasattr(client, "position_size_from_record") else float(pos.get("size") or 0.0)
        if not inst or size == 0.0:
            continue
        sym = inst.split("_USDC-PERPETUAL")[0] + "USDT" if "_USDC-PERPETUAL" in inst else inst
        side = "BUY" if size > 0 else "SELL"
        close_side = "SELL" if side == "BUY" else "BUY"
        df = bars_1d_by_inst.get(inst)
        if df is None or len(df) < atr_period + 2:
            continue
        h_s = df["high"].astype(float)
        l_s = df["low"].astype(float)
        c_s = df["close"].astype(float)
        tr = pd.concat([h_s - l_s, (h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()], axis=1).max(axis=1)
        atr_val = float(tr.rolling(atr_period).mean().iloc[-1])
        last_close = float(c_s.iloc[-1])
        if not math.isfinite(atr_val) or atr_val <= 0:
            continue

        stops = [
            o for o in open_orders
            if str(o.get("instrument_name") or "") == inst
            and str(o.get("order_type") or "").lower() == "stop_market"
            and o.get("reduce_only") is True
            and str(o.get("direction") or "").upper() == close_side
        ]
        if len(stops) != 1:
            updates.append({"symbol": sym, "instrument": inst, "status": f"UNEXPECTED_STOP_COUNT_{len(stops)}"})
            continue
        stop_ord = stops[0]
        cur_trigger = float(stop_ord.get("trigger_price") or 0.0)
        raw_next = (last_close - atr_mult * atr_val) if side == "BUY" else (last_close + atr_mult * atr_val)
        rounded_next = float(client.round_price(sym, raw_next)) if hasattr(client, "round_price") else round(raw_next, 4)
        if cur_trigger <= 0.0 or ((side == "BUY" and rounded_next <= cur_trigger) or (side == "SELL" and rounded_next >= cur_trigger)):
            continue
        rec: dict[str, Any] = {
            "symbol": sym,
            "order_id": str(stop_ord.get("order_id") or ""),
            "previous_stop": cur_trigger,
            "target_stop": rounded_next,
            "status": "PLANNED_DRY_RUN",
        }
        if allow_live_orders:
            edit_res = client.edit_stop_loss_trigger(
                sym,
                rec["order_id"],
                close_side,
                rounded_next,
                client_label=str(stop_ord.get("label") or ""),
                expected_current_stop_price=cur_trigger,
            )
            updated_order = edit_res.get("order", edit_res) if isinstance(edit_res, Mapping) else {}
            if hasattr(gateway, "reverify_protective_stop_after_edit"):
                gateway.reverify_protective_stop_after_edit(client, updated_order)
            rec["status"] = "EDITED_AND_REVERIFIED"
        updates.append(rec)
    return updates


def _read_testnet_equity_usdc(client: Any) -> float:
    """Read verified USDC equity across supported DeribitClient and stub interfaces."""
    if hasattr(client, "get_risk_capital_snapshot"):
        try:
            snap = client.get_risk_capital_snapshot()
            if isinstance(snap, Mapping):
                eq = float(snap.get("risk_equity") or 0.0)
                if math.isfinite(eq) and eq > 0.0:
                    return eq
        except Exception:
            pass
    if hasattr(client, "get_account_summary"):
        try:
            summ = client.get_account_summary("USDC")
            if isinstance(summ, Mapping):
                for key in ("equity", "margin_balance", "balance"):
                    val = float(summ.get(key) or 0.0)
                    if math.isfinite(val) and val > 0.0:
                        return val
        except Exception:
            pass
    if hasattr(client, "get_account_balance"):
        try:
            bal = float(client.get_account_balance() or 0.0)
            if math.isfinite(bal) and bal > 0.0:
                return bal
        except Exception:
            pass
    return 0.0


def execute_f10_cycle(
    *,
    ledger: Any,
    gateway: DeribitExecutionGateway | None,
    client: Any,
    mode: str,
    spec: Mapping[str, Any] | None = None,
    bars_1d_by_inst: Mapping[str, pd.DataFrame] | None = None,
    now_utc: datetime | None = None,
    funding_fetcher: Any = None,
    enforce_spec_freeze: bool = True,
) -> dict[str, Any]:
    """Run one full F10 cycle: 3-variant Mainnet shadow book + isolated Testnet live lane."""
    cfg = dict(spec or load_f10_spec())
    spec_hash = verify_f10_spec_freeze(cfg) if enforce_spec_freeze else compute_f10_spec_hash(cfg)
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    now_ts = now_dt.timestamp()
    bar_4h_ms = (now_ms // FOUR_HOURS_MS) * FOUR_HOURS_MS
    cycle_id = f"f10_{bar_4h_ms}_{uuid.uuid4().hex[:8]}"
    allow_live = str(mode).strip().lower() == "live-testnet"

    ensure_sqlite_f10_tables(ledger)

    candle_fetch_errors: dict[str, str] = {}
    if bars_1d_by_inst is None:
        insts = [usdt_to_deribit_instrument(s) for s in SYMBOLS]
        c4h, candle_fetch_errors = fetch_mainnet_4h_candles_with_errors(insts, now_utc_ms=now_ms, lookback_days=120)
        bars_1d_by_inst = resample_closed_4h_to_1d(c4h, now_utc_ms=now_ms)

    btc_df = bars_1d_by_inst.get("BTC_USDC-PERPETUAL")
    day_bar_ms = int(btc_df["day_ms"].iloc[-1]) if btc_df is not None and not btc_df.empty else 0

    # Insert provisional cycle row first so foreign keys on f10_shadow_decisions always resolve
    _exec_write(
        ledger,
        """
        INSERT INTO f10_forward_cycles
        (cycle_id, exchange, environment, account_id, spec_id, spec_hash, mode, day_bar_ms, bar_4h_ms, halted, payload_json, created_at)
        VALUES (?, 'DERIBIT', 'testnet', ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (cycle_id, F10_ACCOUNT_ID, cfg["spec_id"], spec_hash, mode, day_bar_ms, bar_4h_ms, False, "{}", now_ts),
    )

    # 1. Always advance Mainnet 3-variant Shadow Book (real edge tracking + funding)
    shadow_report = update_shadow_book(
        ledger,
        cycle_id=cycle_id,
        spec=cfg,
        bars_1d_by_inst=bars_1d_by_inst,
        now_utc=now_dt,
        funding_fetcher=funding_fetcher,
    )

    # 2. Live Testnet Execution & Reconciliation Check
    live_variant_id = str(cfg["live_variant_id"])
    live_vcfg = next(v for v in cfg["shadow_variants"] if v["variant_id"] == live_variant_id)
    halt_cfg = cfg["execution_and_risk_rule"]["halt_rule"]
    persisted_halt_rows = _exec_fetchall(ledger, "SELECT * FROM f10_halt_state WHERE account_id = ?", (F10_ACCOUNT_ID,))
    persisted_halt = persisted_halt_rows[0] if persisted_halt_rows else None

    closed_live_shadow = _exec_fetchall(
        ledger,
        "SELECT weighted_r FROM f10_shadow_positions WHERE variant_id = ? AND state = 'CLOSED' ORDER BY exit_ts_ms ASC",
        (live_variant_id,),
    )
    dd_r, dd_pct = compute_drawdown_r_and_pct(
        [float(r["weighted_r"] or 0.0) for r in closed_live_shadow],
        risk_per_unit=float(cfg["execution_and_risk_rule"]["risk_per_trade_fraction"]),
    )

    protection_breach = False
    recovery_report: dict[str, Any] = {"skipped": True}
    daily_risk_status: dict[str, Any] = {"allowed": False, "reason": "SHADOW_ONLY_MODE"}
    ratchets: list[dict[str, Any]] = []
    live_actions: list[dict[str, Any]] = []

    if gateway is not None and client is not None:
        if hasattr(gateway, "reconcile_unresolved_intents"):
            gateway.reconcile_unresolved_intents(client, lane="F10", dry_run=not allow_live)
        recovery_report = gateway.recover_account_state(client)
        if not recovery_report.get("ready", False) or recovery_report.get("blockers"):
            protection_breach = True

    halted, halt_reason = check_manual_halt_required(
        persisted_halt_row=persisted_halt,
        drawdown_r=dd_r,
        drawdown_pct=dd_pct,
        max_drawdown_r=float(halt_cfg["max_drawdown_r"]),
        max_drawdown_pct=float(halt_cfg["max_drawdown_equity_fraction"]),
        protection_breach=protection_breach and bool(halt_cfg.get("halt_on_protection_breach", True)),
    )
    if halted and halt_reason:
        _set_halt_row(ledger, reason=halt_reason, drawdown_r=dd_r, drawdown_pct=dd_pct, now_ts=now_ts)

    # Always allow trailing stop ratchets on existing protected open Testnet positions
    if gateway is not None and client is not None and not protection_breach:
        ratchets = ratchet_live_f10_stops(
            client,
            gateway,
            bars_1d_by_inst=bars_1d_by_inst,
            atr_period=int(live_vcfg.get("atr_period", 14)),
            atr_mult=float(live_vcfg.get("trailing_atr_mult", 3.0)),
            allow_live_orders=allow_live,
        )

    # Always record a read-only equity checkpoint (even if halted) so daily baseline never drifts stale.
    if allow_live and gateway is not None and client is not None:
        summary_eq = _read_testnet_equity_usdc(client)
        if summary_eq > 0:
            snap_err: str | None = None
            if hasattr(ledger, "record_account_risk_snapshot"):
                try:
                    ledger.record_account_risk_snapshot(
                        exchange="DERIBIT",
                        environment="testnet",
                        account_id=F10_ACCOUNT_ID,
                        currency="USDC",
                        observed_at=float(now_ts),
                        equity=str(Decimal(str(summary_eq))),
                        source="f10_cycle_snapshot",
                    )
                except Exception as snap_exc:
                    snap_err = f"{type(snap_exc).__name__}: {snap_exc}"
            dr = evaluate_daily_risk_guard(
                client,
                current_equity=Decimal(str(summary_eq)),
                max_daily_loss_fraction=Decimal("0.02"),
                now=now_dt,
            )
            daily_risk_status = {
                "allowed": bool(dr.allowed),
                "reason": dr.reason,
                "utc_day": dr.utc_day,
                "equity_usdc": round(summary_eq, 4),
                "snapshot_error": snap_err,
            }
        else:
            daily_risk_status = {"allowed": False, "reason": "ZERO_OR_UNREADABLE_EQUITY"}

    # Admit new Testnet entries ONLY if live-testnet, not halted, BTC data present, and daily risk passes
    btc_data_missing = "BTC_USDC-PERPETUAL" in candle_fetch_errors or "BTC_USDC-PERPETUAL" not in bars_1d_by_inst
    if allow_live and not halted and gateway is not None and client is not None:
        if btc_data_missing:
            live_actions.append({"symbol": "BTCUSDT", "status": "SKIP_MARKET_DATA_INCOMPLETE"})
        elif daily_risk_status["allowed"]:
            allow_live_catchup = bool(cfg["signal_rule"]["catchup_rule"].get("enabled_in_live", False))
            live_cands, _ = evaluate_variant_latest_signals(
                bars_1d_by_inst,
                live_vcfg,
                allow_catchup=allow_live_catchup,
            )
            live_positions = list(client.get_positions() or []) if hasattr(client, "get_positions") else []
            open_insts = {
                str(p.get("instrument_name"))
                for p in live_positions
                if abs(float(p.get("size") or 0.0)) > 0
            }
            max_open = int(cfg["execution_and_risk_rule"]["max_concurrent_positions"])
            risk_frac = Decimal(str(cfg["execution_and_risk_rule"]["risk_per_trade_fraction"]))
            max_heat_frac = Decimal(str(cfg["execution_and_risk_rule"]["max_portfolio_heat_fraction"]))
            used_heat = Decimal(str(len(open_insts))) * risk_frac

            for cand in live_cands:
                if cand.instrument_name in open_insts:
                    continue
                is_open, open_reason = is_instrument_open_on_testnet(client, cand.symbol)
                if not is_open:
                    _exec_write(
                        ledger,
                        """
                        INSERT INTO f10_shadow_decisions
                        (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                        VALUES (?, ?, ?, ?, 'SKIP_LIVE_COUNTERFACTUAL', ?, ?, ?, ?, ?)
                        """,
                        (cycle_id, f"{live_variant_id}_LIVE", cand.symbol, cand.day_bar_ms, open_reason, True, cand.usd_vol_30d, json.dumps({"side": cand.side}), now_ts),
                    )
                    live_actions.append({"symbol": cand.symbol, "status": open_reason})
                    continue

                if len(open_insts) >= max_open or (used_heat + risk_frac * Decimal(str(cand.weight))) > max_heat_frac:
                    _exec_write(
                        ledger,
                        """
                        INSERT INTO f10_shadow_decisions
                        (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                        VALUES (?, ?, ?, ?, 'SKIP_LIVE_COUNTERFACTUAL', 'PORTFOLIO_CAP_FULL', ?, ?, ?, ?)
                        """,
                        (cycle_id, f"{live_variant_id}_LIVE", cand.symbol, cand.day_bar_ms, True, cand.usd_vol_30d, json.dumps({"side": cand.side}), now_ts),
                    )
                    live_actions.append({"symbol": cand.symbol, "status": "PORTFOLIO_CAP_FULL"})
                    continue

                inst_spec = build_instrument_spec(client, cand.symbol)
                sizing = size_testnet_order_without_clipping(
                    equity_usdc=Decimal(str(summary_eq)),
                    risk_fraction=risk_frac,
                    weight=Decimal(str(cand.weight)),
                    entry_price=Decimal(str(cand.entry_ref_price)),
                    stop_price=Decimal(str(cand.initial_stop_price)),
                    min_qty=inst_spec.min_qty,
                    qty_step=inst_spec.qty_step,
                    tick_size=inst_spec.tick_size,
                    max_qty=inst_spec.max_qty,
                )
                if not sizing["ok"]:
                    _exec_write(
                        ledger,
                        """
                        INSERT INTO f10_shadow_decisions
                        (cycle_id, variant_id, symbol, day_bar_ms, action, reason_code, counterfactual_eligible, usd_vol_30d, payload_json, created_at)
                        VALUES (?, ?, ?, ?, 'SKIP_LIVE_COUNTERFACTUAL', ?, ?, ?, ?, ?)
                        """,
                        (cycle_id, f"{live_variant_id}_LIVE", cand.symbol, cand.day_bar_ms, sizing["reason_code"], True, cand.usd_vol_30d, json.dumps(sizing, default=str), now_ts),
                    )
                    live_actions.append({"symbol": cand.symbol, "status": sizing["reason_code"]})
                    continue

                qty_f = float(sizing["quantity"])
                stop_px_f = float(sizing["stop_price"])
                short_sym = cand.symbol.replace("USDT", "").lower()
                uid_tag = uuid.uuid4().hex[:6]
                entry_label = f"f10_{short_sym}_{cand.day_bar_ms}_{uid_tag}"[:64]
                stop_label = f"f10s_{short_sym}_{cand.day_bar_ms}_{uid_tag}"[:64]
                close_side = "SELL" if cand.side == "BUY" else "BUY"

                try:
                    entry_res = client.place_market_order(
                        cand.symbol, cand.side, qty_f, reduce_only=False, client_label=entry_label
                    )
                except DeribitRPCError as exc:
                    live_actions.append({"symbol": cand.symbol, "status": f"EXCHANGE_RPC_{exc.code}"})
                    continue

                entry_order = entry_res.get("order", entry_res) if isinstance(entry_res, Mapping) else {}
                filled_qty = float(entry_order.get("filled_amount") or 0.0)
                if filled_qty <= 0.0:
                    live_actions.append({"symbol": cand.symbol, "status": "ENTRY_UNFILLED_IOC"})
                    continue

                avg_fill = float(entry_order.get("average_price") or cand.entry_ref_price)
                raw_stop = (avg_fill - cand.risk_distance) if cand.side == "BUY" else (avg_fill + cand.risk_distance)
                stop_aligned = float(client.round_price(cand.symbol, raw_stop)) if hasattr(client, "round_price") else stop_px_f

                try:
                    stop_res = client.place_stop_loss(
                        cand.symbol, close_side, filled_qty, stop_aligned, client_label=stop_label
                    )
                    stop_order = stop_res.get("order", stop_res) if isinstance(stop_res, Mapping) else {}
                    stop_oid = str(stop_order.get("order_id") or "")
                    client.confirm_execution_protection(
                        symbol=cand.symbol,
                        entry_client_order_id=entry_label,
                        stop_client_order_id=stop_label,
                        protective_order_id=stop_oid,
                        protected_quantity=str(Decimal(str(filled_qty))),
                        evidence={"strategy": cfg["spec_id"], "variant": live_variant_id},
                    )
                except Exception as exc:
                    # Emergency flatten on unprotected fill using gateway-recognized emg_flat_f10_ prefix
                    flat_lbl = f"emg_flat_f10_{short_sym}_{uid_tag}"[:64]
                    _set_halt_row(
                        ledger,
                        reason=f"UNPROTECTED_FILL_EMERGENCY_FLATTEN:{type(exc).__name__}",
                        drawdown_r=dd_r,
                        drawdown_pct=dd_pct,
                        now_ts=now_ts,
                    )
                    halted = True
                    halt_reason = f"UNPROTECTED_FILL_EMERGENCY_FLATTEN:{type(exc).__name__}"
                    try:
                        if hasattr(client, "place_reduce_only_market_order"):
                            client.place_reduce_only_market_order(cand.symbol, close_side, filled_qty, client_label=flat_lbl)
                        else:
                            client.place_market_order(cand.symbol, close_side, filled_qty, reduce_only=True, client_label=flat_lbl)
                    except Exception:
                        if hasattr(client, "place_market_order"):
                            try:
                                client.place_market_order(cand.symbol, close_side, filled_qty, reduce_only=True, client_label=f"{flat_lbl[:59]}_ioc")
                            except Exception:
                                pass
                    live_actions.append({"symbol": cand.symbol, "status": "EMERGENCY_FLATTENED_AND_HALTED"})
                    break

                open_insts.add(cand.instrument_name)
                used_heat += risk_frac * Decimal(str(cand.weight))
                live_actions.append({
                    "symbol": cand.symbol,
                    "status": "PROTECTED_LIVE_TESTNET",
                    "entry_label": entry_label,
                    "stop_label": stop_label,
                    "filled_qty": filled_qty,
                    "avg_fill": avg_fill,
                    "stop_price": stop_aligned,
                })

    wave_heartbeat = compute_f10_wave_heartbeat(bars_1d_by_inst, live_vcfg, now_utc_ms=now_ms)
    result = {
        "cycle_id": cycle_id,
        "account_id": F10_ACCOUNT_ID,
        "spec_id": cfg["spec_id"],
        "spec_hash": spec_hash,
        "mode": mode,
        "day_bar_ms": day_bar_ms,
        "halted": halted,
        "halt_reason": halt_reason,
        "shadow_drawdown_r": round(dd_r, 3),
        "shadow_drawdown_pct": round(dd_pct, 5),
        "candle_fetch_errors": candle_fetch_errors,
        "wave_heartbeat": wave_heartbeat,
        "shadow_variants": shadow_report,
        "recovery": recovery_report,
        "daily_risk": daily_risk_status,
        "ratchets": ratchets,
        "live_actions": live_actions,
    }
    _exec_write(
        ledger,
        "UPDATE f10_forward_cycles SET halted = ?, halt_reason = ?, payload_json = ? WHERE cycle_id = ?",
        (halted, halt_reason, json.dumps(result, default=str), cycle_id),
    )
    return result


def verify_f10_postgres_isolation(ledger: Any) -> dict[str, Any]:
    """Fail closed if F10_NEON_DSN points to `neondb`, lacks F10 tables, or has excess DELETE/UPDATE privileges."""
    if not _is_postgres(ledger):
        return {"isolated": True, "backend": "sqlite"}
    with ledger._connect() as conn:
        row = conn.execute(
            """
            SELECT current_database() AS db_name,
                   current_user AS db_user,
                   has_table_privilege(current_user, 'public.order_intents', 'DELETE') AS can_delete_intents,
                   has_table_privilege(current_user, 'public.order_events', 'UPDATE') AS can_update_events
            """
        ).fetchone()
        tbl_rows = conn.execute(
            """
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_name IN ('f10_forward_cycles', 'f10_shadow_positions', 'f10_shadow_decisions', 'f10_halt_state')
            """
        ).fetchall()
    db_name = str((row or {}).get("db_name") or "")
    if db_name == "neondb":
        raise RuntimeError(
            "F10_ISOLATION_PREFLIGHT_FAILED: F10_NEON_DSN points to 'neondb'; point it to isolated '/f10db' with role 'f10_app_writer'."
        )
    if (row or {}).get("can_delete_intents") or (row or {}).get("can_update_events"):
        raise RuntimeError(
            "F10_ISOLATION_PREFLIGHT_FAILED: writer role has DELETE on order_intents or UPDATE on order_events; use non-owner 'f10_app_writer'."
        )
    req_tables = {"f10_forward_cycles", "f10_shadow_positions", "f10_shadow_decisions", "f10_halt_state"}
    present = {str(r["table_name"]) for r in tbl_rows}
    missing = req_tables - present
    if missing:
        raise RuntimeError(f"F10_ISOLATION_PREFLIGHT_FAILED: Missing F10 tables in '{db_name}': {sorted(missing)}")
    return {"isolated": True, "db_name": db_name, "db_user": str((row or {}).get("db_user") or "")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated F10 Mainnet Shadow + Testnet Live lane.")
    parser.add_argument("--mode", choices=["shadow-only", "live-testnet"], default="shadow-only")
    parser.add_argument("--shadow-sqlite-path", default="", help="Local SQLite file path for offline shadow runs (never :memory:)")
    parser.add_argument("--clear-halt", action="store_true", help="Manually clear a tripped -10R/-5% halt")
    parser.add_argument("--ack", default="", help=f"Required acknowledgement ({MANUAL_RESET_ACK}) for --clear-halt")
    parser.add_argument("--actor", default="", help="Operator name for --clear-halt")
    args = parser.parse_args(argv)

    if not args.clear_halt:
        verify_f10_spec_freeze()

    dsn = (os.getenv("F10_NEON_DSN") or "").strip()
    owner_id = (os.getenv("EXECUTION_OWNER_ID") or f"f10-{uuid.uuid4().hex[:8]}").strip()
    if dsn:
        ledger: Any = PostgresExecutionLedger(
            dsn,
            sslmode=os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full"),
            require_writer_fence=True,
            initialize_schema=False,
        )
        verify_f10_postgres_isolation(ledger)
    else:
        if args.mode == "live-testnet":
            raise RuntimeError("F10_NEON_DSN is required for live-testnet mode.")
        if not args.shadow_sqlite_path or args.shadow_sqlite_path == ":memory:":
            raise RuntimeError("Provide --shadow-sqlite-path (non-memory) or F10_NEON_DSN.")
        ledger = ExecutionLedger(args.shadow_sqlite_path, require_writer_fence=True)

    try:
        if args.clear_halt:
            print(json.dumps(clear_f10_manual_halt(ledger, ack=args.ack, actor=args.actor), indent=2))
            return 0

        # Fetch read-only Mainnet 4H candles BEFORE acquiring the 300s Testnet ownership lease,
        # so slow public market-data responses can never expire the execution lease before reconcile.
        now_pref = datetime.now(timezone.utc)
        now_pref_ms = int(now_pref.timestamp() * 1000)
        insts_pref = [usdt_to_deribit_instrument(s) for s in SYMBOLS]
        c4h_pref, c_errs_pref = fetch_mainnet_4h_candles_with_errors(
            insts_pref, now_utc_ms=now_pref_ms, lookback_days=120
        )
        bars_1d_pref = resample_closed_4h_to_1d(c4h_pref, now_utc_ms=now_pref_ms)

        gateway = None
        client = None
        if args.mode == "live-testnet":
            creds = validate_deribit_testnet_mutation_environment()
            client = DeribitClient(
                creds.client_id,
                creds.client_secret,
                testnet=True,
                auth_scope="trade:read_write account:read",
                allow_mutations=True,
            )
            gateway = create_deribit_execution_gateway(
                ledger,
                client._get_order_breaker(),
                account_id=F10_ACCOUNT_ID,
                owner_id=owner_id,
                close_ledger=False,
            )
            client.bind_execution_gateway(gateway)

        res = execute_f10_cycle(
            ledger=ledger,
            gateway=gateway,
            client=client,
            mode=args.mode,
            bars_1d_by_inst=bars_1d_pref,
            now_utc=now_pref,
        )
        if c_errs_pref:
            merged_errs = dict(res.get("candle_fetch_errors") or {})
            merged_errs.update(c_errs_pref)
            res["candle_fetch_errors"] = merged_errs
            if res.get("cycle_id"):
                _exec_write(
                    ledger,
                    "UPDATE f10_forward_cycles SET payload_json = ? WHERE cycle_id = ?",
                    (json.dumps(res, default=str), res["cycle_id"]),
                )
        print(json.dumps(res, indent=2, default=str))
        return 0
    finally:
        ledger.close()


if __name__ == "__main__":
    raise SystemExit(main())
