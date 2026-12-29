"""Unauthenticated Deribit Mainnet public market-data & fail-closed funding module.

Signals for F09 are computed strictly from Deribit Mainnet public candles and
hourly funding history (https://www.deribit.com/api/v2). Execution remains
isolated on Deribit Testnet (https://test.deribit.com/api/v2).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Mapping, Sequence

import pandas as pd
import requests

DERIBIT_MAINNET_PUBLIC_BASE = "https://www.deribit.com/api/v2"
ONE_HOUR_MS = 3_600_000
FOUR_HOURS_MS = 4 * ONE_HOUR_MS


class MainnetPublicClient:
    """Read-only HTTP JSON-RPC client pinned strictly to Deribit Mainnet public endpoints."""

    def __init__(self, *, base_url: str = DERIBIT_MAINNET_PUBLIC_BASE, timeout_seconds: float | tuple[float, float] = (5.0, 12.0), session=None):
        self.base_url = str(base_url).rstrip("/")
        self.timeout_seconds = timeout_seconds if isinstance(timeout_seconds, tuple) else (5.0, float(timeout_seconds))
        self.session = session or requests.Session()
        self._rpc_id = 0

    def public_get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        if not isinstance(path, str) or not path.startswith("/public/"):
            raise PermissionError("MainnetPublicClient permits /public/* endpoints only")
        self._rpc_id += 1
        method = path.lstrip("/")
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                if path == "/public/get_tradingview_chart_data":
                    resp = self.session.get(
                        f"{self.base_url}{path}",
                        params=dict(params or {}),
                        timeout=self.timeout_seconds,
                    )
                else:
                    resp = self.session.post(
                        f"{self.base_url}{path}",
                        json={
                            "jsonrpc": "2.0",
                            "id": self._rpc_id,
                            "method": method,
                            "params": dict(params or {}),
                        },
                        timeout=self.timeout_seconds,
                    )
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, dict) or "error" in payload and payload["error"] is not None:
                    raise RuntimeError(f"Deribit Mainnet RPC error on {method}: {payload.get('error')}")
                if "result" not in payload:
                    raise RuntimeError(f"Deribit Mainnet RPC missing result on {method}")
                return payload["result"]
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.35 * (attempt + 1))
        raise RuntimeError(f"Deribit Mainnet public call failed for {method}: {type(last_exc).__name__}") from last_exc


def fetch_mainnet_4h_candles(
    public_client: Any,
    base_candles_4h: pd.DataFrame,
    *,
    instruments: Sequence[str],
    now_utc_ms: int,
    lookback_bars: int = 120,
    max_wall_seconds: float = 120.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch Mainnet 1H bars, resample exact 4H UTC buckets, and report incomplete-bucket counts."""
    effective_4h_bars = max(int(lookback_bars), 1160) if base_candles_4h.empty else int(lookback_bars)
    start_ms = int(now_utc_ms) - (effective_4h_bars * FOUR_HOURS_MS)
    fetched_frames: list[pd.DataFrame] = []
    dropped_incomplete_buckets: dict[str, int] = {}
    fetch_errors: dict[str, str] = {}
    deadline = time.monotonic() + float(max_wall_seconds)

    for idx_i, inst in enumerate(instruments):
        if time.monotonic() >= deadline:
            fetch_errors[inst] = "FETCH_BUDGET_EXCEEDED"
            continue
        if idx_i > 0:
            time.sleep(0.06)
        try:
            res = public_client.public_get(
                "/public/get_tradingview_chart_data",
                {
                    "instrument_name": inst,
                    "start_timestamp": start_ms,
                    "end_timestamp": int(now_utc_ms),
                    "resolution": "60",
                },
            )
            if not isinstance(res, Mapping) or res.get("status") != "ok":
                fetch_errors[inst] = "CHART_STATUS_NOT_OK"
                continue
            ticks = res.get("ticks") or []
            if not ticks:
                fetch_errors[inst] = "CHART_EMPTY"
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
            latest_bucket = int(df_4h["bar_4h_ms"].max())
            incomplete_mask = (df_4h["bar_count"] != 4) & (df_4h["bar_4h_ms"] != latest_bucket)
            dropped_count = int(incomplete_mask.sum())
            if dropped_count > 0:
                dropped_incomplete_buckets[inst] = dropped_count
            df_4h = df_4h[~incomplete_mask].copy()
            if df_4h.empty:
                fetch_errors[inst] = "NO_COMPLETE_4H_BUCKETS"
                continue
            df_4h["instrument_name"] = inst
            df_4h = df_4h.rename(columns={"bar_4h_ms": "timestamp_ms"})[
                ["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"]
            ]
            fetched_frames.append(df_4h)
        except Exception as exc:
            fetch_errors[inst] = f"FETCH_ERROR:{type(exc).__name__}"

    if not fetched_frames:
        out = base_candles_4h.copy()
    else:
        merged = pd.concat([base_candles_4h, *fetched_frames], ignore_index=True)
        out = (
            merged.sort_values(["instrument_name", "timestamp_ms"])
            .drop_duplicates(["instrument_name", "timestamp_ms"], keep="last")
            .reset_index(drop=True)
        )
    if not out.empty:
        out["timestamp_ms"] = out["timestamp_ms"].astype("int64")

    stats = {
        "source": getattr(public_client, "base_url", DERIBIT_MAINNET_PUBLIC_BASE),
        "dropped_incomplete_buckets": dropped_incomplete_buckets,
        "fetch_errors": fetch_errors,
    }
    return out, stats


def normalize_deribit_funding_rows(instrument_name: str, rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert raw Deribit /public/get_funding_rate_history rows to deribit_alpha_engine schema."""
    if not rows:
        return pd.DataFrame({
            "instrument_name": pd.Series(dtype="str"),
            "timestamp_ms": pd.Series(dtype="int64"),
            "interest_1h": pd.Series(dtype="float64"),
            "interest_8h": pd.Series(dtype="float64"),
        })
    parsed = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ts = row.get("timestamp")
        i1 = row.get("interest_1h")
        i8 = row.get("interest_8h")
        if ts is None or i1 is None or i8 is None:
            continue
        try:
            ts_int = int(ts)
            i1_f = float(i1)
            i8_f = float(i8)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(i1_f) and math.isfinite(i8_f)):
            continue
        parsed.append({
            "instrument_name": str(instrument_name),
            "timestamp_ms": ts_int,
            "interest_1h": i1_f,
            "interest_8h": i8_f,
        })
    if not parsed:
        return pd.DataFrame({
            "instrument_name": pd.Series(dtype="str"),
            "timestamp_ms": pd.Series(dtype="int64"),
            "interest_1h": pd.Series(dtype="float64"),
            "interest_8h": pd.Series(dtype="float64"),
        })
    df = pd.DataFrame(parsed).sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last").reset_index(drop=True)
    df["timestamp_ms"] = df["timestamp_ms"].astype("int64")
    df["interest_1h"] = df["interest_1h"].astype("float64")
    df["interest_8h"] = df["interest_8h"].astype("float64")
    return df


def fetch_mainnet_funding_history(
    public_client: Any,
    base_funding_hourly: pd.DataFrame,
    *,
    instruments: Sequence[str],
    now_utc_ms: int,
    lookback_hours: int = 120,
    max_wall_seconds: float = 90.0,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Fetch hourly funding history (interest_1h, interest_8h) from Mainnet public API."""
    start_ms = int(now_utc_ms) - (max(int(lookback_hours), 96) * ONE_HOUR_MS)
    fetched_frames: list[pd.DataFrame] = []
    fetch_errors: dict[str, str] = {}
    deadline = time.monotonic() + float(max_wall_seconds)

    for idx_i, inst in enumerate(instruments):
        if time.monotonic() >= deadline:
            fetch_errors[inst] = "FUNDING_FETCH_BUDGET_EXCEEDED"
            continue
        if idx_i > 0:
            time.sleep(0.05)
        try:
            rows = public_client.public_get(
                "/public/get_funding_rate_history",
                {
                    "instrument_name": inst,
                    "start_timestamp": start_ms,
                    "end_timestamp": int(now_utc_ms),
                },
            )
            if not isinstance(rows, list):
                fetch_errors[inst] = "FUNDING_RESPONSE_MALFORMED"
                continue
            df_f = normalize_deribit_funding_rows(inst, rows)
            if df_f.empty:
                fetch_errors[inst] = "FUNDING_EMPTY"
                continue
            fetched_frames.append(df_f)
        except Exception as exc:
            fetch_errors[inst] = f"FUNDING_FETCH_ERROR:{type(exc).__name__}"

    frames = []
    if base_funding_hourly is not None and not base_funding_hourly.empty:
        base_copy = base_funding_hourly.copy()
        if {"instrument_name", "timestamp_ms", "interest_1h", "interest_8h"}.issubset(base_copy.columns):
            base_copy["timestamp_ms"] = base_copy["timestamp_ms"].astype("int64")
            base_copy["interest_1h"] = base_copy["interest_1h"].astype("float64")
            base_copy["interest_8h"] = base_copy["interest_8h"].astype("float64")
            frames.append(base_copy[["instrument_name", "timestamp_ms", "interest_1h", "interest_8h"]])
    frames.extend(fetched_frames)

    if not frames:
        empty = pd.DataFrame({
            "instrument_name": pd.Series(dtype="str"),
            "timestamp_ms": pd.Series(dtype="int64"),
            "interest_1h": pd.Series(dtype="float64"),
            "interest_8h": pd.Series(dtype="float64"),
        })
        return empty, fetch_errors

    merged = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["instrument_name", "timestamp_ms"])
        .drop_duplicates(["instrument_name", "timestamp_ms"], keep="last")
        .reset_index(drop=True)
    )
    merged["timestamp_ms"] = merged["timestamp_ms"].astype("int64")
    return merged, fetch_errors


def validate_funding_completeness(
    funding_hourly: pd.DataFrame,
    latest_bar_ts_by_inst: Mapping[str, int],
    *,
    min_hours: int = 72,
    max_staleness_hours: int = 2,
) -> tuple[set[str], dict[str, str]]:
    """Fail closed per instrument when hourly funding is missing, too short, or stale.

    Never allows a missing funding series to default to z-score 0.0 and silently pass.
    """
    valid: set[str] = set()
    rejections: dict[str, str] = {}

    if funding_hourly is None or funding_hourly.empty or not {
        "instrument_name", "timestamp_ms", "interest_1h", "interest_8h"
    }.issubset(funding_hourly.columns):
        for inst in latest_bar_ts_by_inst:
            rejections[inst] = "HOLD_FUNDING_MISSING"
        return valid, rejections

    grouped = {str(k): g for k, g in funding_hourly.groupby("instrument_name", sort=False)}
    max_stale_ms = int(max_staleness_hours) * ONE_HOUR_MS

    for inst, bar_open_ms in latest_bar_ts_by_inst.items():
        grp = grouped.get(inst)
        if grp is None or grp.empty:
            rejections[inst] = "HOLD_FUNDING_MISSING"
            continue
        ref_ms = int(bar_open_ms)
        eligible = grp[grp["timestamp_ms"] <= ref_ms].sort_values("timestamp_ms")
        if len(eligible) < int(min_hours):
            rejections[inst] = f"HOLD_FUNDING_TOO_SHORT:{len(eligible)}<{min_hours}"
            continue
        tail = eligible.tail(int(min_hours))
        if tail["interest_8h"].isna().any() or tail["interest_1h"].isna().any():
            rejections[inst] = "HOLD_FUNDING_NON_FINITE"
            continue
        latest_ts = int(tail["timestamp_ms"].iloc[-1])
        if (ref_ms - latest_ts) > max_stale_ms:
            stale_h = round((ref_ms - latest_ts) / ONE_HOUR_MS, 2)
            rejections[inst] = f"HOLD_FUNDING_STALE:{stale_h}h>{max_staleness_hours}h"
            continue
        valid.add(inst)

    return valid, rejections


def check_mainnet_testnet_basis_drift(
    mainnet_price: float,
    testnet_price: float,
    *,
    max_drift_pct: float = 0.015,
) -> tuple[bool, float, str | None]:
    """Verify Testnet execution price is within allowed drift of Mainnet signal price."""
    try:
        m = float(mainnet_price)
        t = float(testnet_price)
    except (TypeError, ValueError):
        return False, float("inf"), "TESTNET_PRICE_INVALID"
    if not (math.isfinite(m) and math.isfinite(t)) or m <= 0 or t <= 0:
        return False, float("inf"), "TESTNET_PRICE_INVALID"
    drift = abs(t - m) / m
    if drift > float(max_drift_pct):
        return False, drift, f"TESTNET_PRICE_DRIFT_EXCEEDED:{drift*100:.2f}%>{max_drift_pct*100:.2f}%"
    return True, drift, None


def compute_data_source_hash(
    *,
    signal_source_url: str,
    candles_4h: pd.DataFrame,
    funding_hourly: pd.DataFrame,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the exact market data snapshot."""
    candle_summary = {}
    if candles_4h is not None and not candles_4h.empty:
        for inst, grp in candles_4h.groupby("instrument_name", sort=True):
            candle_summary[str(inst)] = [int(len(grp)), int(grp["timestamp_ms"].max())]
    funding_summary = {}
    if funding_hourly is not None and not funding_hourly.empty:
        for inst, grp in funding_hourly.groupby("instrument_name", sort=True):
            funding_summary[str(inst)] = [int(len(grp)), int(grp["timestamp_ms"].max())]
    payload = {
        "signal_source_url": str(signal_source_url),
        "candles_4h": candle_summary,
        "funding_hourly": funding_summary,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
