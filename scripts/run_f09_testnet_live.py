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
import time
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

from daily_risk_control import evaluate_daily_risk_guard
from breakout_contradiction_gate import evaluate_breakout_contradiction
from conformal_drift_monitor import PageHinkleyDriftDetector, SplitConformalBinaryGate

import adaptive_capital_and_cost_gate as accg
from deribit_alpha_engine import build_deribit_derivatives_features
from f09_console_report import format_f09_console_report
from f09_mainnet_market_data import (
    DERIBIT_MAINNET_PUBLIC_BASE,
    MainnetPublicClient,
    check_mainnet_testnet_basis_drift,
    compute_data_source_hash,
    fetch_mainnet_4h_candles,
    fetch_mainnet_funding_history,
    validate_funding_completeness,
)
from f09_neon_telemetry import (
    compute_spec_hash,
    persist_f09_forward_telemetry_postgres,
    resolve_commit_sha,
)
from f09_run_contract import DEFAULT_CANARY_INSTRUMENTS, compute_exec_code_hash, find_canary_quarantined_instruments
from deribit_client import DeribitClient, DeribitRPCError, OrderOutcomeUnknown, SYMBOL_MAP
from f09_resilience import TokenBucketRateLimiter, reconcile_protected_positions, retry_with_jitter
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


def _build_default_conformal_gate(alpha: float = 0.15) -> SplitConformalBinaryGate:
    """Deterministic baseline conformal gate when no external gate is injected."""
    gate = SplitConformalBinaryGate(alpha=alpha)
    probs = [
        0.88, 0.85, 0.82, 0.79, 0.76, 0.74, 0.71, 0.68, 0.65, 0.62,
        0.58, 0.55, 0.52, 0.48, 0.45, 0.42, 0.35, 0.28, 0.22, 0.18,
        0.15, 0.12, 0.09, 0.06,
    ]
    labels = [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 0, 1, 0, 1, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ]
    return gate.fit(probs, labels)


def _extract_candidate_probability(cand: Mapping[str, Any]) -> Optional[float]:
    for key in ("meta_prob", "probability", "prob_up", "confidence"):
        if key in cand and cand[key] is not None:
            try:
                val = float(cand[key])
                if 0.0 <= val <= 1.0:
                    return val
            except (TypeError, ValueError):
                continue
    return None


def _load_latest_alt_data_features(archive_dir: Path | None = None) -> dict[str, float]:
    """Load the most recent point-in-time alt-data snapshot features if available (fail-open to empty dict)."""
    try:
        env_dir = os.getenv("F09_ALT_DATA_ARCHIVE_DIR", "").strip()
        if archive_dir is None and not env_dir and os.getenv("PYTEST_CURRENT_TEST"):
            return {}
        target_dir = Path(env_dir) if env_dir else (archive_dir or Path("data/archives"))
        if not target_dir.exists():
            return {}
        files = sorted(target_dir.glob("*.json.gz"))
        if not files:
            return {}
        import gzip
        from scripts.archive_alt_data import extract_alt_data_features
        with gzip.open(files[-1], "rt", encoding="utf-8") as gz:
            snap = json.load(gz)
        return extract_alt_data_features(snap)
    except Exception:
        return {}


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
            # Strictly require closed 4H bars (4 hourly bars and bar_end <= now_utc)
            now_cutoff_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            df_4h = df_4h[
                (df_4h["bar_count"] == 4) & ((df_4h["bar_4h_ms"] + FOUR_HOURS_MS) <= now_cutoff_ms)
            ].copy()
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
    return_diagnostics: bool = False,
):
    """Evaluate only the latest closed 4h bar per symbol; fail closed on missing/stale funding."""
    u_cfg = spec["universe_rule"]
    s_cfg = spec["signal_rule"]
    e_cfg = spec["exit_rule"]
    md_cfg = spec.get("market_data_rule", {})
    top_k = int(u_cfg["top_k"])
    lookback = max(1, int(u_cfg["lookback_bars"]))
    min_age_days = float(u_cfg["min_listing_age_days"])
    d_win = int(s_cfg["donchian_window_bars"])
    max_fz = float(s_cfg["max_abs_funding_zscore_72h"])
    stop_atr_mult = float(e_cfg["initial_stop_atr_mult"])
    funding_fail_closed = bool(md_cfg.get("funding_fail_closed", True))
    min_funding_hours = int(md_cfg.get("min_funding_hours", 72))
    max_funding_stale_hours = int(md_cfg.get("max_funding_staleness_hours", 2))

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
    full["_eligible_dollar_vol_30d"] = full["dollar_vol_30d"].where(full["coin_age_days"] >= min_age_days)
    full["liq_rank"] = (
        full.groupby("timestamp_ms")["_eligible_dollar_vol_30d"]
        .rank(ascending=False, method="first")
        .fillna(9999.0)
    )
    full = full.drop(columns=["_eligible_dollar_vol_30d"])

    latest_rows = (
        full.sort_values("timestamp_ms")
        .groupby("instrument_name", as_index=False)
        .tail(1)
        .sort_values("liq_rank")
    )

    latest_ts_by_inst = {str(r.instrument_name): int(r.timestamp_ms) for r in latest_rows.itertuples(index=False)}
    valid_funding_insts, funding_rejections = validate_funding_completeness(
        f_df,
        latest_ts_by_inst,
        min_hours=min_funding_hours,
        max_staleness_hours=max_funding_stale_hours,
    )

    latest_bar_by_inst: dict[str, dict[str, float]] = {}
    candidates: list[dict[str, Any]] = []
    symbol_decisions: list[dict[str, Any]] = []

    for row in latest_rows.itertuples(index=False):
        inst = str(row.instrument_name)
        close_px = float(row.close)
        atr_val = float(row.atr) if np.isfinite(row.atr) else None
        dh_val = float(row.dh) if np.isfinite(row.dh) else None
        dl_val = float(row.dl) if np.isfinite(row.dl) else None
        p200 = float(row.price_vs_ema200) if np.isfinite(row.price_vs_ema200) else 0.0
        btc200 = float(row.btc_ema200) if np.isfinite(row.btc_ema200) else 0.0
        fz_val = float(row.funding_zscore_72h) if inst in valid_funding_insts else None

        if atr_val is not None and atr_val > 0.0:
            latest_bar_by_inst[inst] = {
                "high": float(row.high),
                "low": float(row.low),
                "close": close_px,
                "atr": atr_val,
                "timestamp_ms": int(row.timestamp_ms),
            }
        sym = inst_to_sym.get(inst)
        if not sym:
            continue

        base_dec = {
            "symbol": sym,
            "instrument_name": inst,
            "timestamp_ms": int(row.timestamp_ms),
            "liq_rank": int(row.liq_rank),
            "coin_age_days": round(float(row.coin_age_days), 1),
            "mainnet_close": close_px,
            "donchian_high": dh_val,
            "donchian_low": dl_val,
            "price_vs_ema200": p200,
            "price_vs_ema200_pct": round(p200 * 100.0, 2),
            "btc_ema200": btc200,
            "atr": atr_val,
            "funding_zscore_72h": round(fz_val, 4) if fz_val is not None else None,
            "bar_close_ms": int(row.timestamp_ms) + FOUR_HOURS_MS,
            "funding_source": "DERIBIT_MAINNET_PUBLIC",
            "fz_window_hours": 72,
            "rank_source": "MAINNET_30D_DOLLAR_VOL",
            "age_source": "FETCHED_HISTORY_WINDOW",
            "shadow_meta_prob": None,
        }

        if int(row.is_zero_volume) != 0:
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": "SKIP_ZERO_VOLUME_BAR"})
            continue
        if float(row.coin_age_days) < min_age_days:
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": f"SKIP_YOUNG_COIN:{row.coin_age_days:.1f}d<{min_age_days:.0f}d"})
            continue
        if float(row.liq_rank) > top_k or float(row.dollar_vol_30d) <= 0.0:
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": f"SKIP_OUTSIDE_TOP_{top_k}:rank={int(row.liq_rank)}"})
            continue
        if dh_val is None or dl_val is None or atr_val is None or atr_val <= 0.0:
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": "SKIP_INDICATORS_NOT_READY"})
            continue
        if funding_fail_closed and inst not in valid_funding_insts:
            symbol_decisions.append({**base_dec, "decision": "HOLD", "reason_code": funding_rejections.get(inst, "HOLD_FUNDING_INVALID")})
            continue
        eff_fz = float(row.funding_zscore_72h)
        f8_raw = float(getattr(row, "funding_8h", 0.0) or 0.0)
        base_dec["funding_8h_bps"] = round(f8_raw * 10000.0, 4)
        base_dec["funding_low_base_flag"] = bool(abs(eff_fz) >= max_fz and abs(f8_raw) < 0.0001)
        if abs(eff_fz) >= max_fz:
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": f"SKIP_FUNDING_CROWDED:|{eff_fz:.2f}|>={max_fz:.2f}"})
            continue

        side = None
        stop_px = None
        if close_px > dh_val and p200 > 0.0 and btc200 > 0.0:
            side = "BUY"
            stop_px = close_px - (stop_atr_mult * atr_val)
        elif close_px < dl_val and p200 < 0.0 and btc200 < 0.0:
            side = "SELL"
            stop_px = close_px + (stop_atr_mult * atr_val)

        if side is not None and stop_px is not None and stop_px > 0.0:
            brk_lvl = dh_val if side == "BUY" else dl_val
            symbol_decisions.append({
                **base_dec,
                "decision": f"SIGNAL_{side}",
                "reason_code": "DONCHIAN_BREAKOUT_REGIME_ALIGNED",
                "stop_price": stop_px,
                "breakout_level": brk_lvl,
            })
            candidates.append({
                "signal_key": f"f09_{sym}_{int(row.timestamp_ms)}_{side}",
                "symbol": sym,
                "instrument_name": inst,
                "timestamp_ms": int(row.timestamp_ms),
                "side": side,
                "reference_price": close_px,
                "stop_price": stop_px,
                "breakout_level": brk_lvl,
                "atr": atr_val,
                "coin_age_days": round(float(row.coin_age_days), 1),
                "liq_rank": int(row.liq_rank),
                "funding_zscore_72h": round(eff_fz, 4),
            })
        else:
            if close_px > dh_val or close_px < dl_val:
                reason = "SKIP_MACRO_EMA200_MISMATCH"
            else:
                reason = "SKIP_NO_BREAKOUT"
            symbol_decisions.append({**base_dec, "decision": "SKIP", "reason_code": reason})

    if return_diagnostics:
        return candidates, latest_bar_by_inst, symbol_decisions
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


class F09StrategyPlugin:
    """StrategyPlugin adapter wrapping F09_v1_FROZEN evaluation."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.spec = dict(spec)
        self.spec_id = str(spec.get("spec_id", "F09_SWING_4H_DONCHIAN_TRAIL_EV_META"))
        self.spec_hash = compute_spec_hash(spec)

    def evaluate(
        self,
        candles_4h: Any,
        funding_hourly: Any,
        *,
        now_ms: int,
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        from strategy_venue_interfaces import StrategyIntent
        cands, decs = evaluate_latest_f09_candidates(candles_4h, funding_hourly, self.spec)
        intents = [
            StrategyIntent(
                signal_key=str(c["signal_key"]),
                symbol=str(c["symbol"]),
                instrument_name=str(c["instrument_name"]),
                bar_close_ms=int(c["timestamp_ms"]) + (4 * 3600 * 1000),
                side=str(c["side"]),
                reference_price=Decimal(str(c["reference_price"])),
                stop_price=Decimal(str(c["stop_price"])),
                spec_id=self.spec_id,
                spec_hash=self.spec_hash,
                metadata={"atr": c.get("atr"), "liq_rank": c.get("liq_rank"), "now_ms": int(now_ms)},
            )
            for c in cands
        ]
        return intents, decs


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
    ledger_ref = getattr(gateway, "ledger", None)
    unresolved_for_q: list[Mapping[str, Any]] = []
    if ledger_ref is not None and hasattr(ledger_ref, "unresolved_intents"):
        try:
            unresolved_for_q = list(
                ledger_ref.unresolved_intents(
                    exchange=getattr(gateway, "exchange", "DERIBIT"),
                    environment=getattr(gateway, "environment", "testnet"),
                    account_id=getattr(gateway, "account_id", ""),
                )
                or []
            )
        except Exception:
            unresolved_for_q = []
    canary_quarantined = find_canary_quarantined_instruments(
        open_orders=open_orders,
        open_positions=positions,
        unresolved_intents=unresolved_for_q,
    )
    linked_f09_insts = {
        str(u.get("instrument_id") or "")
        for u in unresolved_for_q
        if not bool(u.get("reduce_only")) and "_canary_" not in str(u.get("client_order_id") or "").lower()
    }
    if ledger_ref is not None and hasattr(ledger_ref, "protected_entry_intents"):
        try:
            for p_row in (
                ledger_ref.protected_entry_intents(
                    exchange=getattr(gateway, "exchange", "DERIBIT"),
                    environment=getattr(gateway, "environment", "testnet"),
                    account_id=getattr(gateway, "account_id", ""),
                )
                or []
            ):
                if "_canary_" not in str(p_row.get("client_order_id") or "").lower():
                    linked_f09_insts.add(str(p_row.get("instrument_id") or ""))
        except Exception:
            pass

    for pos in positions:
        inst = str(pos.get("instrument_name") or "")
        if inst in canary_quarantined or (inst in DEFAULT_CANARY_INSTRUMENTS and inst not in linked_f09_insts):
            _can_age_s = 0.0
            try:
                _gw_fb = gateway or getattr(client, "execution_gateway", None) or getattr(client, "gateway", None)
                _ldg_fb = getattr(_gw_fb, "ledger", None)
                if _ldg_fb is not None and hasattr(_ldg_fb, "get_admission_blockers"):
                    for _blk in _ldg_fb.get_admission_blockers(
                        exchange="DERIBIT",
                        environment="testnet",
                        account_id=str(getattr(_gw_fb, "account_id", "deribit_testnet_f09")),
                    ):
                        if str(_blk.get("instrument_id") or "") == inst and "_canary_" in str(_blk.get("client_order_id") or "").lower():
                            _can_age_s = max(_can_age_s, time.time() - float(_blk.get("created_at") or time.time()))
            except Exception:
                pass
            _open_inst_orders = [
                o for o in (client.get_all_open_orders() or [])
                if isinstance(o, Mapping) and str(o.get("instrument_name") or "") == inst and bool(o.get("reduce_only"))
            ] if (_can_age_s >= 1200.0 and getattr(client, "allow_mutations", False)) else []
            if _can_age_s >= 1200.0 and getattr(client, "allow_mutations", False) and not _open_inst_orders:
                _pos_sz = float(client.position_size_from_record(pos))
                if abs(_pos_sz) > 1e-8:
                    _fb_side = "SELL" if _pos_sz > 0 else "BUY"
                    _fb_sym = inst_to_sym.get(inst, inst.split("_")[0] + "USDT")
                    _fb_label = f"f09f_canary_fb_{inst.split('_')[0].lower()}_{int(time.time())}"[:64]
                    client.place_reduce_only_market_order(_fb_sym, _fb_side, abs(_pos_sz), client_label=_fb_label)
                    updates.append({
                        "symbol": inst_to_sym.get(inst, inst),
                        "instrument_name": inst,
                        "status": "CANARY_FALLBACK_FLATTEN_20M",
                        "age_sec": round(_can_age_s, 1),
                        "label": _fb_label,
                    })
                    continue
            updates.append({
                "symbol": inst_to_sym.get(inst, inst),
                "instrument_name": inst,
                "status": "HOLD_UNLINKED_CANARY_POSITION_ALERT",
                "reason": "canary_quarantine_no_ratchet_no_flatten",
            })
            continue
        sym = inst_to_sym.get(inst)
        bar = latest_bar_by_inst.get(inst)
        if not sym or not bar:
            continue
        try:
            # Stage 2 Batch A: Always resolve base units via position_size_from_record / size_currency
            if hasattr(client, "position_size_from_record") and pos.get("size_currency") is not None:
                signed_base = float(client.position_size_from_record(dict(pos)))
                size = abs(signed_base)
            elif pos.get("size_currency") is not None:
                size = abs(float(pos.get("size_currency") or 0.0))
            else:
                size = abs(float(pos.get("size", 0) or 0.0))
            if size <= 0:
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
            if len(stops) == 0:
                flat_rec: dict[str, Any] = {
                    "symbol": sym,
                    "instrument_name": inst,
                    "order_id": "",
                    "previous_stop": None,
                    "target_stop": None,
                    "base_size": size,
                    "status": "UNPROTECTED_SPANNING_BAR_DRY_RUN",
                }
                # Dust guard: quantize to lot step; tolerate sub-minimum residual with alert
                quantized_size = size
                min_amt = float((SYMBOL_MAP.get(sym) or {}).get("min_qty", 0.0) or 0.0)
                if hasattr(client, "round_amount"):
                    try:
                        quantized_size = float(client.round_amount(sym, size))
                    except Exception:
                        quantized_size = size
                if quantized_size <= 0.0 or (min_amt > 0.0 and quantized_size < min_amt):
                    flat_rec["status"] = "TOLERATED_DUST_RESIDUAL"
                    flat_rec["quantized_size"] = quantized_size
                    updates.append(flat_rec)
                    continue

                if allow_live_orders:
                    flat_lbl = f"f09f_{sym.lower()}_{int(datetime.now(timezone.utc).timestamp())}"[:64]
                    try:
                        # Check open orders for this instrument first; cancel any earlier resting reduce-only order
                        inst_open = client.get_open_orders_by_instrument(inst) if hasattr(client, "get_open_orders_by_instrument") else [
                            o for o in open_orders if str(o.get("instrument_name") or "") == inst
                        ]
                        resting_ro = [
                            o for o in inst_open
                            if o.get("reduce_only") is True and str(o.get("order_type") or "").lower() != "stop_market"
                        ]
                        for ro_ord in resting_ro:
                            oid = str(ro_ord.get("order_id") or "")
                            if oid and hasattr(client, "cancel_order"):
                                try:
                                    client.cancel_order(oid)
                                except Exception:
                                    pass
                            # Read cancelled order back through observe_order_state before sizing any new flatten
                            if oid and hasattr(client, "get_order") and gateway is not None and hasattr(gateway, "observe_order_state"):
                                try:
                                    raw_ro = client.get_order(oid)
                                    ro_snap = raw_ro.get("order", raw_ro) if isinstance(raw_ro, Mapping) and isinstance(raw_ro.get("order"), Mapping) else raw_ro
                                    if isinstance(ro_snap, Mapping):
                                        gateway.observe_order_state(ro_snap, client=client)
                                except Exception:
                                    pass
                        fresh_size = quantized_size
                        if resting_ro:
                            flat_rec["cancelled_prior_reduce_only_orders"] = [str(o.get("order_id") or "") for o in resting_ro]
                            # Re-read fresh position AFTER cancel + observe_order_state and compute flatten size from it
                            if hasattr(client, "get_position_size"):
                                fresh_raw = abs(float(client.get_position_size(sym) or 0.0))
                                fresh_size = float(client.round_amount(sym, fresh_raw)) if hasattr(client, "round_amount") else fresh_raw
                                flat_rec["post_cancel_position_size"] = fresh_raw
                            dust_tol_pre = min_amt if min_amt > 0 else 1e-9
                            if fresh_size <= 0.0 or fresh_size < dust_tol_pre:
                                flat_rec["status"] = "FLATTENED_BY_PRIOR_RESTING_ORDER"
                                updates.append(flat_rec)
                                continue
                        if hasattr(client, "place_reduce_only_market_order"):
                            client.place_reduce_only_market_order(sym, close_side, fresh_size, client_label=flat_lbl)
                        elif hasattr(client, "place_market_order"):
                            client.place_market_order(sym, close_side, fresh_size, reduce_only=True, client_label=flat_lbl)
                        flat_rec["flatten_label"] = flat_lbl
                        # Two consecutive reads to verify flatness (never claim flat blindly)
                        verified_flat = True
                        if hasattr(client, "get_position_size"):
                            rem1 = abs(float(client.get_position_size(sym) or 0.0))
                            rem2 = abs(float(client.get_position_size(sym) or 0.0))
                            dust_tol = min_amt if min_amt > 0 else 1e-9
                            verified_flat = (rem1 < dust_tol and rem2 < dust_tol)
                            flat_rec["post_flatten_reads"] = [rem1, rem2]
                        flat_rec["status"] = "FLATTENED_UNPROTECTED_VERIFIED" if verified_flat else "FLATTEN_UNVERIFIED_ESCALATE"
                    except Exception as exc:
                        err_low = str(exc).lower()
                        if "locked" in err_low or "book_closed" in err_low or "10019" in err_low:
                            flat_rec["status"] = "BOOK_LOCKED_UNPROTECTED_POSITION"
                        else:
                            flat_rec["status"] = "SYMBOL_ISOLATED_FLATTEN_ERROR"
                        flat_rec["flatten_error"] = str(exc)
                updates.append(flat_rec)
                continue
        except Exception as sym_exc:
            updates.append({
                "symbol": sym,
                "instrument_name": inst,
                "status": "SYMBOL_ISOLATED_RATCHET_ERROR",
                "error": str(sym_exc),
            })
            continue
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
                err_lower = str(exc).lower()
                is_book_locked = "locked" in err_lower or "book_closed" in err_lower
                is_explicit_rpc_reject = type(exc).__name__ == "DeribitRPCError"
                if is_book_locked or is_explicit_rpc_reject:
                    if (
                        gateway is not None
                        and hasattr(gateway, "reverify_protective_stop_after_edit")
                        and hasattr(client, "get_order")
                    ):
                        try:
                            existing_stop = client.get_order(record["order_id"])
                            gateway.reverify_protective_stop_after_edit(client, existing_stop)
                        except Exception as rev_exc:
                            record["reverify_error"] = str(rev_exc)
                    record["status"] = (
                        "BOOK_LOCKED_KEEP_EXISTING_STOP"
                        if is_book_locked
                        else "EDIT_REJECTED_KEEP_EXISTING_STOP"
                    )
                else:
                    raise
        updates.append(record)
    return updates


def append_forward_telemetry(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")


def build_protection_audit_summary(client: Any, fallback_positions: Any = None) -> dict[str, Any]:
    """Run a fail-safe post-cycle position-vs-stop protection audit."""
    get_open_orders = getattr(client, "get_all_open_orders", None) or getattr(client, "get_open_orders", None)
    if not callable(get_open_orders):
        return {
            "status": "SKIPPED_NO_OPEN_ORDERS_METHOD",
            "total_audited": 0,
            "protected_count": 0,
            "anomaly_count": 0,
            "anomalies": [],
        }
    try:
        limiter = TokenBucketRateLimiter(rate_per_sec=8.0, burst=4)
        limiter.acquire(1.0)
        positions = retry_with_jitter(lambda: list(client.get_positions()), max_attempts=3)
        limiter.acquire(1.0)
        open_orders = retry_with_jitter(lambda: list(get_open_orders()), max_attempts=3)
        items = reconcile_protected_positions(positions, open_orders)
        anomalies = [i for i in items if i.status != "PROTECTED"]
        return {
            "status": "OK" if not anomalies else "ANOMALIES_DETECTED",
            "total_audited": len(items),
            "protected_count": sum(1 for i in items if i.status == "PROTECTED"),
            "anomaly_count": len(anomalies),
            "anomalies": [
                {
                    "instrument_name": i.instrument_name,
                    "position_size": i.position_size,
                    "protected_size": i.protected_size,
                    "status": i.status,
                    "stop_order_ids": list(i.stop_order_ids),
                }
                for i in anomalies
            ],
        }
    except Exception as exc:
        return {
            "status": f"AUDIT_ERROR:{type(exc).__name__}",
            "total_audited": len(fallback_positions or []),
            "protected_count": 0,
            "anomaly_count": 0,
            "anomalies": [],
        }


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
    enforce_daily_risk_guard: Optional[bool] = None,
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
        available_funds=Decimal(str(snap["available_funds"])),
        currency="USDC",
        margin_mode=str(snap["margin_mode"]),
        source="deribit_testnet_account_summaries",
    )

    all_positions = retry_with_jitter(lambda: list(client.get_positions()), max_attempts=3)
    active_open_all = [
        p for p in all_positions
        if abs(float(p.get("size", 0) or 0)) > 0
    ]
    auto_quarantined: set[str] = set()
    for p in active_open_all:
        inst_name = str(p.get("instrument_name") or "").strip()
        if not inst_name or inst_name in quarantined:
            continue
        try:
            if bool(client.is_venue_locked("USDC", instrument_name=inst_name)):
                auto_quarantined.add(inst_name)
        except TypeError:
            pass
    quarantined = quarantined | auto_quarantined
    quarantined_locked_insts = {
        str(p.get("instrument_name") or "")
        for p in active_open_all
        if str(p.get("instrument_name") or "") in quarantined
    }
    # All open positions (including QUARANTINED_LOCKED) count toward max_concurrent_positions.
    # Quarantined/locked positions are excluded from trailing-stop edits since their books are locked.
    positions = [
        p for p in all_positions
        if str(p.get("instrument_name") or "") not in quarantined
    ]
    open_instruments = {
        str(p.get("instrument_name"))
        for p in active_open_all
    }
    supported_testnet = set(client.get_tradeable())
    candidates, latest_bar_by_inst, symbol_decisions = evaluate_latest_f09_candidates(
        clean_candles, funding_hourly, spec, supported_symbols=set(SYMBOL_MAP.keys()), return_diagnostics=True
    )
    dec_by_inst = {d["instrument_name"]: d for d in symbol_decisions}

    # 0. Reconcile unresolved intents (including missing stop children / flat escalation)
    _reconcile_runtime_errors: list[dict[str, Any]] = []
    _gw_rec = gateway or getattr(client, "execution_gateway", None) or getattr(client, "gateway", None)
    if _gw_rec is not None and hasattr(_gw_rec, "reconcile_unresolved_intents"):
        try:
            _gw_rec.reconcile_unresolved_intents(client, lane="F09", dry_run=not allow_live_orders)
        except Exception as _rec_exc:
            print(
                f"[WARN] F09 reconcile_unresolved_intents failed ({type(_rec_exc).__name__}): {_rec_exc}",
                file=sys.stderr,
            )
            _reconcile_runtime_errors.append({
                "error": f"reconcile_runtime:{type(_rec_exc).__name__}",
                "detail": str(_rec_exc)[:200],
            })

    # 1. Ratchet trailing stops on existing open positions BEFORE new entries
    trailing_updates = ratchet_open_position_stops(
        client=client,
        gateway=gateway,
        positions=positions,
        latest_bar_by_inst=latest_bar_by_inst,
        spec=spec,
        allow_live_orders=allow_live_orders,
    )

    # 1a. Record per-cycle equity snapshot so rolling <= 00:00 UTC baseline stays < 5h old
    snapshot_write_error: str | None = None
    try:
        _gw_ref = gateway or getattr(client, "execution_gateway", None) or getattr(client, "gateway", None)
        _ldg_ref = getattr(_gw_ref, "ledger", None)
        if _ldg_ref is not None and hasattr(_ldg_ref, "record_account_risk_snapshot"):
            _ldg_ref.record_account_risk_snapshot(
                exchange=str(getattr(_gw_ref, "exchange", "DERIBIT")),
                environment=str(getattr(_gw_ref, "environment", "testnet")),
                account_id=str(getattr(_gw_ref, "account_id", os.getenv("DERIBIT_EXECUTION_ACCOUNT_ID", "deribit_testnet_f09"))),
                currency="USDC",
                observed_at=float(now.timestamp()),
                equity=str(equity_dec),
                source="f09_4h_cycle_snapshot",
            )
        else:
            snapshot_write_error = "LEDGER_MISSING_RECORD_ACCOUNT_RISK_SNAPSHOT"
    except Exception as snap_exc:
        snapshot_write_error = f"{type(snap_exc).__name__}: {snap_exc}"

    # 1b. Enforce fail-closed UTC-day equity drawdown guard before new entries
    should_enforce_daily_risk = (
        bool(enforce_daily_risk_guard)
        if enforce_daily_risk_guard is not None
        else bool(
            (allow_live_orders or os.getenv("F09_ENFORCE_DAILY_RISK_DRY_RUN", "").strip().lower() in ("1", "true", "yes"))
            and getattr(client, "require_execution_gateway", False)
        )
    )
    daily_risk_summary: dict[str, Any] = {
        "enforced": should_enforce_daily_risk,
        "allowed": True,
        "reason": "DAILY_RISK_NOT_ENFORCED_DRY_RUN",
        "utc_day": now.astimezone(timezone.utc).date().isoformat(),
        "snapshot_write_error": snapshot_write_error,
    }
    daily_risk_blocked = False
    if should_enforce_daily_risk:
        max_daily_loss_frac = Decimal(
            str(r_cfg.get("max_daily_loss_fraction", os.getenv("F09_MAX_DAILY_LOSS_FRACTION", "0.02")))
        )
        max_daily_loss_amt_raw = r_cfg.get("max_daily_loss_amount", os.getenv("F09_MAX_DAILY_LOSS_AMOUNT"))
        max_daily_loss_amt = Decimal(str(max_daily_loss_amt_raw)) if max_daily_loss_amt_raw else None
        dr_res = evaluate_daily_risk_guard(
            client,
            current_equity=equity_dec,
            max_daily_loss_fraction=max_daily_loss_frac,
            max_daily_loss_amount=max_daily_loss_amt,
            now=now,
        )
        daily_risk_blocked = not dr_res.allowed
        daily_risk_summary = {
            "enforced": True,
            "allowed": dr_res.allowed,
            "reason": dr_res.reason,
            "utc_day": dr_res.utc_day,
            "baseline_source": getattr(dr_res, "baseline_source", None),
            "snapshot_age_hours": getattr(dr_res, "snapshot_age_hours", None),
            "baseline_lateness_seconds": getattr(dr_res, "baseline_lateness_seconds", None),
            "snapshot_write_error": snapshot_write_error,
            "baseline_equity": str(dr_res.baseline_equity) if dr_res.baseline_equity is not None else None,
            "adjusted_baseline_equity": (
                str(dr_res.adjusted_baseline_equity) if dr_res.adjusted_baseline_equity is not None else None
            ),
            "current_equity": str(dr_res.current_equity) if dr_res.current_equity is not None else None,
            "external_flows": str(dr_res.external_flows) if dr_res.external_flows is not None else None,
            "daily_pnl": str(dr_res.daily_pnl) if dr_res.daily_pnl is not None else None,
            "loss_fraction": str(dr_res.loss_fraction) if dr_res.loss_fraction is not None else None,
        }

    # 2. Evaluate & execute new entries (skip if started >15m after closed 4H bar close or daily risk blocked)
    planned: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    latest_closed_end_ms = max(
        (int(v.get("timestamp_ms", 0)) + FOUR_HOURS_MS for v in latest_bar_by_inst.values() if v.get("timestamp_ms")),
        default=0,
    )
    late_run_grace_ms = int(float(os.getenv("F09_LATE_RUN_GRACE_SECONDS", "900")) * 1000)
    late_run_entries_skipped = bool(latest_closed_end_ms > 0 and (now_ms - latest_closed_end_ms) > late_run_grace_ms)

    if late_run_entries_skipped:
        for _c in candidates:
            _inst = _c.get("instrument_name")
            if _inst in dec_by_inst:
                dec_by_inst[_inst]["decision"] = "SKIP"
                dec_by_inst[_inst]["reason_code"] = "MISSED_ENTRY_WINDOW"
                dec_by_inst[_inst]["counterfactual_side"] = _c.get("side")
                dec_by_inst[_inst]["counterfactual_ref_price"] = _c.get("reference_price")

    from portfolio_risk import sector as _portfolio_sector
    max_same_dir = int(spec.get("portfolio_rule", {}).get("max_same_direction", 4))
    max_sector_pos = int(spec.get("portfolio_rule", {}).get("max_sector", 3))
    risk_per_trade_frac = float(spec.get("execution_and_risk_rule", {}).get("risk_per_trade_fraction", 0.01))
    max_total_open_risk_frac = float(
        spec.get("portfolio_rule", {}).get("max_total_open_risk_fraction", 0.06)
    )
    open_risk_fraction = float(len(active_open_all)) * risk_per_trade_frac
    open_side_counts: dict[str, int] = {"BUY": 0, "SELL": 0}
    open_sector_counts: dict[str, int] = {}
    for p in active_open_all:
        p_inst = str(p.get("instrument_name") or "")
        p_sym = next(
            (k for k, v in SYMBOL_MAP.items() if (v.get("instrument") if isinstance(v, Mapping) else v) == p_inst),
            "",
        )
        if p_sym:
            sec = _portfolio_sector(p_sym)
            open_sector_counts[sec] = open_sector_counts.get(sec, 0) + 1
        sz = float(client.position_size_from_record(p)) if hasattr(client, "position_size_from_record") else float(p.get("size") or 0.0)
        if sz > 0:
            open_side_counts["BUY"] += 1
        elif sz < 0:
            open_side_counts["SELL"] += 1

    # Restore durable Page-Hinkley slippage drift state across 4H cycles (Neon first, local file fallback)
    drift_state_path = Path(telemetry_path).with_name("f09_slippage_drift_state.json") if telemetry_path else None
    slippage_detector = PageHinkleyDriftDetector(delta=0.5, threshold=25.0, min_instances=5, direction="up")
    _ds: dict[str, Any] | None = None
    _pg_drift_dsn = os.getenv("EXECUTION_LEDGER_DSN", "").strip()
    if _pg_drift_dsn and os.getenv("EXECUTION_LEDGER_BACKEND", "").strip().lower() == "postgres":
        try:
            from f09_neon_telemetry import load_latest_f09_slippage_drift_state_postgres
            _ds = load_latest_f09_slippage_drift_state_postgres(
                dsn=_pg_drift_dsn,
                account_id=os.getenv("DERIBIT_EXECUTION_ACCOUNT_ID", "deribit_testnet_f09"),
                sslmode=os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full"),
            )
        except Exception:
            _ds = None
    if _ds is None and drift_state_path and drift_state_path.exists():
        try:
            _ds = json.loads(drift_state_path.read_text(encoding="utf-8"))
        except Exception:
            _ds = None
    if isinstance(_ds, Mapping):
        try:
            slippage_detector.n = int(_ds.get("n", 0))
            slippage_detector.mean = float(_ds.get("mean", 0.0))
            slippage_detector.cum_sum = float(_ds.get("cum_sum", 0.0))
            slippage_detector.ext_sum = float(_ds.get("ext_sum", _ds.get("min_cum_sum", 0.0)))
            slippage_detector.drift_detected = bool(_ds.get("drift_detected", False))
        except Exception:
            pass

    for cand in (candidates if (not late_run_entries_skipped and not daily_risk_blocked) else []):
        if len(open_instruments) + len(executed) >= max_positions:
            break
        cand_side = str(cand.get("side") or "").upper()
        cand_sec = _portfolio_sector(cand["symbol"])
        if cand_side in open_side_counts and open_side_counts[cand_side] >= max_same_dir:
            if cand["instrument_name"] in dec_by_inst:
                dec_by_inst[cand["instrument_name"]]["decision"] = "SKIP"
                dec_by_inst[cand["instrument_name"]]["reason_code"] = "MAX_SAME_DIRECTION_CAP"
            planned.append({
                "symbol": cand["symbol"],
                "side": cand["side"],
                "admitted": False,
                "reasons": ["MAX_SAME_DIRECTION_CAP"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        if open_sector_counts.get(cand_sec, 0) >= max_sector_pos:
            if cand["instrument_name"] in dec_by_inst:
                dec_by_inst[cand["instrument_name"]]["decision"] = "SKIP"
                dec_by_inst[cand["instrument_name"]]["reason_code"] = "MAX_SECTOR_CONCENTRATION_CAP"
            planned.append({
                "symbol": cand["symbol"],
                "side": cand["side"],
                "admitted": False,
                "reasons": ["MAX_SECTOR_CONCENTRATION_CAP"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        if (open_risk_fraction + risk_per_trade_frac) > (max_total_open_risk_frac + 1e-12):
            if cand["instrument_name"] in dec_by_inst:
                dec_by_inst[cand["instrument_name"]]["decision"] = "SKIP"
                dec_by_inst[cand["instrument_name"]]["reason_code"] = "OPEN_RISK_HEAT_CAP"
            planned.append({
                "symbol": cand["symbol"],
                "side": cand["side"],
                "admitted": False,
                "reasons": ["OPEN_RISK_HEAT_CAP"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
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
        _entry_open_orders = client.get_all_open_orders() if hasattr(client, "get_all_open_orders") else []
        _canary_q_insts = find_canary_quarantined_instruments(
            open_orders=_entry_open_orders,
            open_positions=active_open_all,
        )
        if inst in _canary_q_insts:
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = "CANARY_QUARANTINED"
            continue
        if inst in quarantined:
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = "QUARANTINED_LOCKED"
            continue
        try:
            inst_locked = bool(client.is_venue_locked("USDC", instrument_name=inst))
        except TypeError:
            inst_locked = False
        if sym not in supported_testnet or inst_locked:
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = "TESTNET_UNAVAILABLE"
            planned.append({
                "symbol": sym,
                "side": cand["side"],
                "mainnet_price": cand["reference_price"],
                "admitted": False,
                "reasons": ["TESTNET_UNAVAILABLE"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        inst_spec = build_instrument_spec(client, sym)
        live_px = float(client.get_live_price(sym) or cand["reference_price"])
        max_drift = float(spec.get("market_data_rule", {}).get("max_mainnet_testnet_basis_drift_pct", 0.015))
        drift_ok, basis_drift, drift_reason = check_mainnet_testnet_basis_drift(
            cand["reference_price"], live_px, max_drift_pct=max_drift
        )
        if inst in dec_by_inst:
            dec_by_inst[inst]["testnet_mark"] = live_px
            dec_by_inst[inst]["basis_drift_pct"] = round(basis_drift, 6)
        if not drift_ok:
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = drift_reason or "TESTNET_PRICE_DRIFT_EXCEEDED"
            planned.append({
                "symbol": sym,
                "side": cand["side"],
                "mainnet_price": cand["reference_price"],
                "testnet_price": live_px,
                "basis_drift_pct": round(basis_drift * 100.0, 3),
                "admitted": False,
                "reasons": [drift_reason or "TESTNET_PRICE_DRIFT_EXCEEDED"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        # Anchor Testnet stop distance proportionally to Testnet price using Mainnet ATR %
        atr_mult = float(spec["exit_rule"]["initial_stop_atr_mult"])
        mainnet_atr_pct = float(cand["atr"]) / float(cand["reference_price"])
        raw_stop = live_px * (1.0 - atr_mult * mainnet_atr_pct) if cand["side"] == "BUY" else live_px * (1.0 + atr_mult * mainnet_atr_pct)
        stop_px = float(client.round_price(sym, raw_stop))
        spread_info = client.get_order_book_spread(sym)
        spread_pct = Decimal(str(spread_info.get("spread_pct", 999.0)))
        best_bid_val = spread_info.get("best_bid") if isinstance(spread_info, Mapping) else None
        best_ask_val = spread_info.get("best_ask") if isinstance(spread_info, Mapping) else None
        _book_empty = (
            spread_pct >= Decimal("999")
            or (isinstance(spread_info, Mapping) and "best_bid" in spread_info and float(best_bid_val or 0) <= 0)
            or (isinstance(spread_info, Mapping) and "best_ask" in spread_info and float(best_ask_val or 0) <= 0)
        )
        if _book_empty:
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = "TESTNET_BOOK_EMPTY"
                dec_by_inst[inst]["counterfactual_side"] = cand["side"]
                dec_by_inst[inst]["testnet_spread_bps"] = None
            planned.append({
                "symbol": sym,
                "side": cand["side"],
                "entry_price": live_px,
                "stop_price": stop_px,
                "spread_bps": None,
                "admitted": False,
                "reasons": ["TESTNET_BOOK_EMPTY"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
        if spread_pct >= Decimal("0.01"):
            _wide_bps = round(float(spread_pct) * 10000.0, 2)
            if inst in dec_by_inst:
                dec_by_inst[inst]["decision"] = "SKIP"
                dec_by_inst[inst]["reason_code"] = "TESTNET_WIDE_SPREAD"
                dec_by_inst[inst]["counterfactual_side"] = cand["side"]
                dec_by_inst[inst]["testnet_spread_bps"] = _wide_bps
            planned.append({
                "symbol": sym,
                "side": cand["side"],
                "entry_price": live_px,
                "stop_price": stop_px,
                "spread_bps": _wide_bps,
                "admitted": False,
                "reasons": ["TESTNET_WIDE_SPREAD"],
                "quantity": "0",
                "notional_usdc": "0",
            })
            continue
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
        effective_mult = decision.effective_risk_multiplier
        contradiction_meta: dict[str, Any] = {}
        if admitted:
            alt_feats = _load_latest_alt_data_features()
            if "hl_btc_funding" not in alt_feats and funding_rate != Decimal("0"):
                alt_feats["hl_btc_funding"] = float(funding_rate)
            breakout_atr = abs(float(live_px) - float(cand.get("breakout_level", live_px))) / max(float(cand["atr"]), 1e-9)
            verdict = evaluate_breakout_contradiction(
                side=cand["side"],
                breakout_strength_atr=max(0.5, breakout_atr),
                alt_features=alt_feats,
                basis_drift_pct=float(basis_drift),
            )
            contradiction_meta = {
                "action": verdict.action,
                "size_multiplier": verdict.size_multiplier,
                "uncertainty_u": verdict.uncertainty_u,
                "reasons": list(verdict.reasons),
            }
            if verdict.action == "ABSTAIN" or verdict.size_multiplier <= 0.0:
                admitted = False
                reasons.append(f"FINABSTAIN_CONTRADICTION:{','.join(verdict.reasons)}")
            elif verdict.size_multiplier < 1.0:
                effective_mult = effective_mult * Decimal(str(verdict.size_multiplier))
                reasons.append(f"FINABSTAIN_SCALE:{verdict.size_multiplier:.2f}")

        conformal_meta: Optional[dict[str, Any]] = None
        cand_prob = _extract_candidate_probability(cand)
        if admitted and cand_prob is not None:
            c_gate = _build_default_conformal_gate()
            c_dec = c_gate.evaluate(cand_prob)
            conformal_meta = {
                "admit": c_dec.admit,
                "abstain": c_dec.abstain,
                "prediction_set": list(c_dec.prediction_set),
                "raw_prob": c_dec.raw_prob,
                "prob_lower": c_dec.prob_lower,
                "prob_upper": c_dec.prob_upper,
                "alpha": c_dec.alpha,
                "reason": c_dec.reason,
            }
            if c_dec.abstain or not c_dec.admit:
                admitted = False
                reasons.append(f"CONFORMAL_GATE:{c_dec.reason}")

        if admitted and slippage_detector.drift_detected:
            effective_mult = effective_mult * Decimal("0.50")
            reasons.append("PAGE_HINKLEY_SLIPPAGE_DRIFT_HALF_SIZE")

        if admitted:
            size_res = calculate_position_size(
                capital,
                inst_spec,
                entry_price=Decimal(str(live_px)),
                stop_price=Decimal(str(stop_px)),
                limits=risk_limits,
                risk_multiplier=effective_mult,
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
            "breakout_contradiction": contradiction_meta or None,
            "conformal": conformal_meta,
        }
        planned.append(item_summary)

        if not allow_live_orders or not admitted or size_res is None:
            continue

        qty = float(size_res.quantity)
        bar_close_ms = int(cand.get("timestamp_ms") or 0) + FOUR_HOURS_MS
        spec_tag = str(spec.get("spec_hash") or "f09v1")[:8]
        entry_label = f"f09e_{sym.lower()}_{bar_close_ms}_{spec_tag}"[:64]
        stop_label = f"f09s_{sym.lower()}_{bar_close_ms}_{spec_tag}"[:64]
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
        slippage_detector.update(slip_bps)
        if drift_state_path:
            try:
                drift_state_path.parent.mkdir(parents=True, exist_ok=True)
                drift_state_path.write_text(json.dumps({
                    "n": int(slippage_detector.n),
                    "mean": float(slippage_detector.mean),
                    "cum_sum": float(slippage_detector.cum_sum),
                    "ext_sum": float(slippage_detector.ext_sum),
                    "drift_detected": bool(slippage_detector.drift_detected),
                }), encoding="utf-8")
            except Exception:
                pass

        # Anchor stop distance in ATR units from actual testnet fill price (execution-layer translation)
        stop_atr_dist = float(atr_mult) * float(cand.get("atr") or 0.0)
        if stop_atr_dist > 0.0:
            raw_fill_stop = (avg_fill - stop_atr_dist) if cand["side"] == "BUY" else (avg_fill + stop_atr_dist)
            fill_anchored_stop = float(client.round_price(sym, raw_fill_stop)) if hasattr(client, "round_price") else round(raw_fill_stop, 4)
            if fill_anchored_stop > 0.0 and ((cand["side"] == "BUY" and fill_anchored_stop < avg_fill) or (cand["side"] == "SELL" and fill_anchored_stop > avg_fill)):
                stop_px = fill_anchored_stop
        entry_delay_s = max(0.0, (now_ms - int(latest_closed_end_ms)) / 1000.0) if latest_closed_end_ms > 0 else 0.0
        if inst in dec_by_inst:
            dec_by_inst[inst]["mainnet_close"] = cand.get("reference_price")
            dec_by_inst[inst]["testnet_fill_price"] = avg_fill
            dec_by_inst[inst]["stop_atr_distance"] = round(stop_atr_dist, 6)
            dec_by_inst[inst]["entry_delay_s"] = round(entry_delay_s, 3)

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
        open_risk_fraction += risk_per_trade_frac
        if cand_side in open_side_counts:
            open_side_counts[cand_side] += 1
        open_sector_counts[cand_sec] = open_sector_counts.get(cand_sec, 0) + 1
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

    btc_dec = dec_by_inst.get("BTC_USDC-PERPETUAL", {})
    btc_ema_pct = btc_dec.get("price_vs_ema200_pct")
    if isinstance(btc_ema_pct, (int, float)):
        btc_regime = f"BULL ({btc_ema_pct:+.2f}%)" if btc_ema_pct > 0 else f"BEAR ({btc_ema_pct:+.2f}%)"
    else:
        btc_regime = "UNKNOWN"
    latest_bar_ms = max(
        (int(v.get("timestamp_ms", 0)) for v in latest_bar_by_inst.values()),
        default=None,
    )
    import hashlib as _hashlib
    _u_syms = sorted(SYMBOL_MAP.keys())
    _universe_version = f"deribit_usdc_{len(_u_syms)}_{_hashlib.sha256(','.join(_u_syms).encode()).hexdigest()[:8]}"
    _gw_diag = gateway or getattr(client, "execution_gateway", None) or getattr(client, "gateway", None)
    _rec_blocking = list(getattr(_gw_diag, "last_reconcile_still_blocking", []) or [])
    _rec_skipped = list(getattr(_gw_diag, "last_reconcile_skipped_errors", []) or []) + _reconcile_runtime_errors
    _heat_cap_binding = any(
        isinstance(p, Mapping) and "OPEN_RISK_HEAT_CAP" in (p.get("reasons") or [])
        for p in planned
    )
    result = {
        "status": "COMPLETED",
        "timestamp_utc": now.isoformat(),
        "bar_timestamp_ms": latest_bar_ms,
        "spec_id": spec["spec_id"],
        "universe_version": _universe_version,
        "universe_size": len(_u_syms),
        "signal_source": str(spec.get("market_data_rule", {}).get("signal_data_source", "DERIBIT_MAINNET_PUBLIC")),
        "execution_venue": str(spec.get("market_data_rule", {}).get("execution_venue", "DERIBIT_TESTNET")),
        "allow_live_orders": allow_live_orders,
        "risk_equity_usdc": round(float(equity_dec), 2),
        "available_funds_usdc": round(float(snap["available_funds"]), 2),
        "late_run_entries_skipped": late_run_entries_skipped,
        "open_positions_count": len(open_instruments),
        "max_positions": max_positions,
        "open_risk_fraction_slot_based": round(open_risk_fraction, 6),
        "heat_cap_binding": _heat_cap_binding,
        "quarantined_locked_count": len(quarantined_locked_insts),
        "quarantined_locked_instruments": sorted(quarantined_locked_insts),
        "auto_quarantined_locked_instruments": sorted(auto_quarantined),
        "daily_risk_guard": daily_risk_summary,
        "slippage_drift_detector": {
            "n": int(locals()["slippage_detector"].n) if "slippage_detector" in locals() and locals()["slippage_detector"] is not None else 0,
            "drift_detected": bool(locals()["slippage_detector"].drift_detected) if "slippage_detector" in locals() and locals()["slippage_detector"] is not None else False,
            "cum_sum": round(float(locals()["slippage_detector"].cum_sum), 4) if "slippage_detector" in locals() and locals()["slippage_detector"] is not None else 0.0,
            "mean": round(float(locals()["slippage_detector"].mean), 4) if "slippage_detector" in locals() and locals()["slippage_detector"] is not None else 0.0,
            "ext_sum": round(float(locals()["slippage_detector"].ext_sum), 4) if "slippage_detector" in locals() and locals()["slippage_detector"] is not None else 0.0,
        },
        "btc_regime": btc_regime,
        "candle_rejections": candle_rejections,
        "reconcile_still_blocking": _rec_blocking,
        "reconcile_skipped_errors": _rec_skipped,
        "stuck_blocker_alert_2h": any(
            float(b.get("age_sec") or 0.0) >= 7200.0
            for b in _rec_blocking
            if isinstance(b, Mapping)
        ),
        "trailing_updates": trailing_updates,
        "candidates_evaluated": len(candidates),
        "planned_orders": planned,
        "executed_entries": executed,
        "protection_audit_summary": build_protection_audit_summary(client, all_positions),
        "symbol_decisions": symbol_decisions,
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
        ro_id = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
        ro_sec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
        if not ro_id or not ro_sec:
            raise RuntimeError("Missing DERIBIT_TESTNET_READONLY_CLIENT_ID or DERIBIT_TESTNET_READONLY_CLIENT_SECRET for dry-run")
        client = DeribitClient(ro_id, ro_sec, testnet=True, auth_scope="trade:read account:read", allow_mutations=False)
        import tempfile
        dry_db_path = Path(tempfile.gettempdir()) / f"f09_dry_preview_{uuid.uuid4().hex[:12]}.sqlite"
        ledger = ExecutionLedger(str(dry_db_path), require_writer_fence=True)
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
        mainnet_stats: dict[str, Any] = {}
        funding_fetch_errors: dict[str, str] = {}
        candle_fetch_errors: dict[str, str] = {}
        allow_entries_this_run = allow_live
        if args.refresh_live_candles:
            mainnet_client = MainnetPublicClient(
                base_url=str(spec.get("market_data_rule", {}).get("signal_base_url", DERIBIT_MAINNET_PUBLIC_BASE))
            )
            insts = sorted({v["instrument"] for v in SYMBOL_MAP.values()})
            now_ms = int(now.timestamp() * 1000)
            c4, mainnet_stats = fetch_mainnet_4h_candles(
                mainnet_client, c4, instruments=insts, now_utc_ms=now_ms
            )
            candle_fetch_errors = dict(mainnet_stats.get("fetch_errors") or {})
            fh, funding_fetch_errors = fetch_mainnet_funding_history(
                mainnet_client, fh, instruments=insts, now_utc_ms=now_ms, lookback_hours=120
            )
            # Fail closed on new entries if BTC or >20% of universe failed to download
            # (prevents silent Top-10 rank shifts), while still allowing trailing-stop ratchets.
            max_missing_allowed = max(3, int(0.20 * len(insts)))
            if "BTC_USDC-PERPETUAL" in candle_fetch_errors or len(candle_fetch_errors) > max_missing_allowed:
                allow_entries_this_run = False
        res = execute_f09_testnet_cycle(
            client=client,
            gateway=gateway,
            candles_4h=c4,
            funding_hourly=fh,
            spec=spec,
            tier_cap_usdc=Decimal(str(args.tier_cap_usdc)),
            allow_live_orders=allow_entries_this_run,
            now_utc=now,
            telemetry_path=Path(args.telemetry_file),
            quarantined_instruments=[x.strip() for x in args.quarantined_instruments.split(",") if x.strip()],
        )
        if args.refresh_live_candles and allow_live and not allow_entries_this_run:
            res["status"] = "HOLD_MARKET_DATA_INCOMPLETE"
            res["allow_live_orders_requested"] = True
        commit_sha = resolve_commit_sha()
        spec_hash = compute_spec_hash(spec)
        data_source_hash = compute_data_source_hash(
            signal_source_url=str(spec.get("market_data_rule", {}).get("signal_base_url", DERIBIT_MAINNET_PUBLIC_BASE)),
            candles_4h=c4,
            funding_hourly=fh,
        )
        res["commit_sha"] = commit_sha
        res["exec_code_hash"] = compute_exec_code_hash()
        res["spec_hash"] = spec_hash
        res["data_source_hash"] = data_source_hash
        if mainnet_stats:
            res["mainnet_dropped_incomplete_buckets"] = mainnet_stats.get("dropped_incomplete_buckets", {})
        if candle_fetch_errors:
            res["candle_fetch_errors"] = candle_fetch_errors
        if funding_fetch_errors:
            res["funding_fetch_errors"] = funding_fetch_errors

        account_id = os.getenv("DERIBIT_EXECUTION_ACCOUNT_ID", "deribit_testnet_f09")
        symbol_decisions = res.get("symbol_decisions") or []

        # Build read-only mainnet paper shadow record BEFORE Neon write so it persists durably in Neon too
        _shadow_entries_for_neon: list[dict[str, Any]] = []
        try:
            from scripts.run_f09_mainnet_shadow import build_shadow_record
            _testnet_book_blockers = {"TESTNET_BOOK_EMPTY", "TESTNET_WIDE_SPREAD"}
            _shadow_blockers = {"MISSED_ENTRY_WINDOW"} | _testnet_book_blockers
            shadow_cands = [
                {
                    "symbol": d.get("symbol"),
                    "instrument_name": d.get("instrument_name"),
                    "side": (
                        str(d.get("decision", "")).replace("SIGNAL_", "")
                        if str(d.get("decision", "")).startswith("SIGNAL_")
                        else str(d.get("counterfactual_side") or "")
                    ),
                    "reference_price": d.get("mainnet_close") or 0.0,
                    "stop_price": d.get("stop_price") or (d.get("donchian_low") if (str(d.get("decision", "")) == "SIGNAL_BUY" or d.get("counterfactual_side") == "BUY") else d.get("donchian_high")) or 0.0,
                }
                for d in symbol_decisions
                if str(d.get("decision", "")).startswith("SIGNAL_") or str(d.get("reason_code", "")) in _testnet_book_blockers
            ]
            shadow_rec = build_shadow_record(
                candidates=shadow_cands,
                symbol_decisions=symbol_decisions,
                now_ms=int(now.timestamp() * 1000),
            )
            res["mainnet_shadow_record"] = shadow_rec
            dr_guard = res.get("daily_risk_guard") or {}
            default_blocker = (
                f"DAILY_RISK_BLOCKED:{dr_guard.get('reason')}"
                if (dr_guard.get("enforced") and dr_guard.get("allowed") is False)
                else ("HOLD_MARKET_DATA_INCOMPLETE" if res.get("status") == "HOLD_MARKET_DATA_INCOMPLETE" else "NONE")
            )
            for d in symbol_decisions:
                dec_s = str(d.get("decision") or "")
                rc_s = str(d.get("reason_code") or "")
                if dec_s.startswith("SIGNAL_") or rc_s in _shadow_blockers:
                    side_s = dec_s.replace("SIGNAL_", "") if dec_s.startswith("SIGNAL_") else str(d.get("counterfactual_side") or "")
                    if side_s in {"BUY", "SELL"}:
                        _shadow_entries_for_neon.append({
                            "symbol": d.get("symbol"),
                            "side": side_s,
                            "post_signal_blocker": rc_s if rc_s in _shadow_blockers else default_blocker,
                            "entry_assumption": "NEXT_BAR_OPEN",
                            "gate_e_label": "SHADOW_ELIGIBLE_NOT_EXECUTED",
                            "mainnet_close": d.get("mainnet_close"),
                            "stop_price": d.get("stop_price"),
                            "atr": d.get("atr"),
                            "funding_zscore_72h": d.get("funding_zscore_72h"),
                        })
            shadow_path = Path("artifacts/f09_mainnet_shadow.jsonl")
            shadow_path.parent.mkdir(parents=True, exist_ok=True)
            with shadow_path.open("a", encoding="utf-8") as _sfh:
                _sfh.write(json.dumps(shadow_rec, sort_keys=True) + "\n")
            res["mainnet_shadow_logged"] = True
        except Exception as _sexc:
            res["mainnet_shadow_logged"] = False
            res["mainnet_shadow_error"] = type(_sexc).__name__

        telemetry_sink = "JSONL_ONLY"
        dsn = os.getenv("EXECUTION_LEDGER_DSN", "").strip()
        if args.ledger_backend == "postgres" and dsn:
            is_pre_clock = str(os.getenv("F09_IS_PRE_CLOCK", "false")).strip().lower() == "true"
            ok_pg, pg_status = persist_f09_forward_telemetry_postgres(
                dsn=dsn,
                sslmode=os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full"),
                account_id=account_id,
                spec_id=spec["spec_id"],
                spec_hash=spec_hash,
                commit_sha=commit_sha,
                data_source_hash=data_source_hash,
                bar_timestamp_ms=res.get("bar_timestamp_ms"),
                mode=args.mode,
                result=res,
                symbol_decisions=symbol_decisions,
                is_pre_clock=is_pre_clock,
            )
            telemetry_sink = pg_status
            res["neon_telemetry_status"] = pg_status
            if _shadow_entries_for_neon:
                from f09_neon_telemetry import persist_f09_funnel_shadow_entries_postgres
                _sb_ok, _sb_cnt, _sb_status = persist_f09_funnel_shadow_entries_postgres(
                    dsn=dsn,
                    account_id=account_id,
                    bar_timestamp_ms=res.get("bar_timestamp_ms"),
                    entries=_shadow_entries_for_neon,
                    sslmode=os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full"),
                )
                res["funnel_shadow_book_status"] = _sb_status
                res["funnel_shadow_book_inserted"] = _sb_cnt

        # Ping external dead-man's switch if configured
        _dm_url = (os.getenv("F09_DEADMAN_WEBHOOK_URL") or "").strip()
        if _dm_url:
            from strategy_venue_interfaces import ping_deadman_switch
            res["deadman_ping_ok"] = ping_deadman_switch(
                _dm_url,
                {
                    "lane": "F09",
                    "status": res.get("status"),
                    "commit_sha": commit_sha,
                    "exec_code_hash": res.get("exec_code_hash"),
                    "bar_timestamp_ms": res.get("bar_timestamp_ms"),
                    "neon_telemetry_status": telemetry_sink,
                },
            )

        print(
            format_f09_console_report(
                res,
                symbol_decisions=symbol_decisions,
                commit_sha=commit_sha,
                account_id=account_id,
                telemetry_sink=telemetry_sink,
            )
        )
        summary_json = {k: v for k, v in res.items() if k != "symbol_decisions"}
        print(json.dumps(summary_json, indent=2, sort_keys=True))
    finally:
        gateway.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
