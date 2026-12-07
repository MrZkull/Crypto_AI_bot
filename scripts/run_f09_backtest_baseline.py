"""Run deterministic Mainnet 4H backtest baselines for F09 v1 and F10 Shadow variants."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import config
from deribit_alpha_engine import build_deribit_derivatives_features
from f09_mainnet_market_data import (
    MainnetPublicClient,
    fetch_mainnet_4h_candles,
    fetch_mainnet_funding_history,
)
from f09_paper_shadow import simulate_mainnet_paper_shadow


VARIANTS: list[dict[str, Any]] = [
    {
        "variant_id": "F09_v1_FROZEN",
        "label": "F09 v1 (Current Frozen Spec)",
        "rules_summary": "Top-10 | Age>=180d | DC40 | Asset+BTC EMA200 | |fz|<2.2",
        "top_k": 10,
        "lookback_bars": 180,
        "min_age_days": 180.0,
        "donchian_window_bars": 40,
        "require_asset_ema200": True,
        "require_btc_ema200": True,
        "max_abs_funding_zscore": 2.2,
        "stop_atr_mult": 2.0,
        "max_hold_bars": 48,
        "cost_bps": 21.0,
    },
    {
        "variant_id": "F09_v1_MATURE_90D",
        "label": "F09 v1.1 (Age>=90d Diagnostic)",
        "rules_summary": "Top-10 | Age>=90d | DC40 | Asset+BTC EMA200 | |fz|<2.2",
        "top_k": 10,
        "lookback_bars": 180,
        "min_age_days": 90.0,
        "donchian_window_bars": 40,
        "require_asset_ema200": True,
        "require_btc_ema200": True,
        "max_abs_funding_zscore": 2.2,
        "stop_atr_mult": 2.0,
        "max_hold_bars": 48,
        "cost_bps": 21.0,
    },
    {
        "variant_id": "F10_SHADOW_FAST",
        "label": "F10 Fast Shadow (Proposed Parallel Lane)",
        "rules_summary": "Top-15 | Age>=90d | DC20 | Asset EMA200 only | |fz|<2.8",
        "top_k": 15,
        "lookback_bars": 180,
        "min_age_days": 90.0,
        "donchian_window_bars": 20,
        "require_asset_ema200": True,
        "require_btc_ema200": False,
        "max_abs_funding_zscore": 2.8,
        "stop_atr_mult": 2.0,
        "max_hold_bars": 48,
        "cost_bps": 21.0,
    },
]


def _compute_atr14(g: pd.DataFrame) -> pd.Series:
    high = g["high"].astype(float)
    low = g["low"].astype(float)
    close = g["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def evaluate_variant(
    feat: pd.DataFrame,
    candles_4h: pd.DataFrame,
    cfg: dict[str, Any],
    now_ms: int,
) -> dict[str, Any]:
    top_k = int(cfg["top_k"])
    lookback = max(1, int(cfg["lookback_bars"]))
    min_age_days = float(cfg["min_age_days"])
    d_win = int(cfg["donchian_window_bars"])
    max_fz = float(cfg["max_abs_funding_zscore"])
    stop_mult = float(cfg["stop_atr_mult"])
    req_asset_ema = bool(cfg["require_asset_ema200"])
    req_btc_ema = bool(cfg["require_btc_ema200"])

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
        g["atr14"] = _compute_atr14(g)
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

    full["_elig_vol"] = full["dollar_vol_30d"].where(full["coin_age_days"] >= min_age_days)
    full["liq_rank"] = (
        full.groupby("timestamp_ms")["_elig_vol"]
        .rank(ascending=False, method="first")
        .fillna(9999.0)
    )
    full.drop(columns=["_elig_vol"], inplace=True)

    signals: list[dict[str, Any]] = []
    last_sig_ts_by_inst: dict[str, int] = {}
    cooldown_ms = int(4 * 3600 * 1000 * 6)  # 6 bars minimum spacing per symbol

    for row in full.itertuples(index=False):
        if int(getattr(row, "is_zero_volume", 0)) != 0:
            continue
        if float(row.coin_age_days) < min_age_days:
            continue
        if float(row.liq_rank) > top_k or float(row.dollar_vol_30d) <= 0.0:
            continue
        if not np.isfinite(row.dh) or not np.isfinite(row.dl) or not np.isfinite(row.atr14) or float(row.atr14) <= 0.0:
            continue
        fz = float(getattr(row, "funding_zscore_72h", 0.0) or 0.0)
        if abs(fz) >= max_fz:
            continue

        close_px = float(row.close)
        p200 = float(row.price_vs_ema200)
        btc200 = float(row.btc_ema200)
        atr_val = float(row.atr14)
        side = None
        stop_px = None

        long_ok = (close_px > float(row.dh)) and (not req_asset_ema or p200 > 0.0) and (not req_btc_ema or btc200 > 0.0)
        short_ok = (close_px < float(row.dl)) and (not req_asset_ema or p200 < 0.0) and (not req_btc_ema or btc200 < 0.0)
        if long_ok:
            side = "BUY"
            stop_px = close_px - (stop_mult * atr_val)
        elif short_ok:
            side = "SELL"
            stop_px = close_px + (stop_mult * atr_val)

        if side and stop_px and stop_px > 0.0:
            inst = str(row.instrument_name)
            ts_ms = int(row.timestamp_ms)
            if ts_ms - last_sig_ts_by_inst.get(inst, 0) < cooldown_ms:
                continue
            last_sig_ts_by_inst[inst] = ts_ms
            signals.append({
                "instrument_name": inst,
                "timestamp_ms": ts_ms,
                "side": side,
                "stop_price": float(stop_px),
            })

    sim = simulate_mainnet_paper_shadow(
        candles_4h,
        signals,
        cost_bps=float(cfg["cost_bps"]),
        max_hold_bars=int(cfg["max_hold_bars"]),
        min_trades_for_gate=80,
    )

    trades = sim.get("trades") or []
    trade_count = int(sim.get("trade_count", len(trades)))
    wins = sum(1 for t in trades if float(t.get("net_return", t.get("net_ret", 0.0)) or 0.0) > 0.0)
    win_rate_pct = round((wins / trade_count) * 100.0, 1) if trade_count > 0 else 0.0

    # Active evaluation span (bars where at least 1 coin met min_age_days & indicators)
    eligible_ts = full.loc[
        (full["coin_age_days"] >= min_age_days) & full["dh"].notna(), "timestamp_ms"
    ]
    if not eligible_ts.empty:
        span_start_ms = int(eligible_ts.min())
        span_end_ms = int(eligible_ts.max())
        eval_days = max(1.0, (span_end_ms - span_start_ms) / 86400000.0)
    else:
        span_start_ms = now_ms
        span_end_ms = now_ms
        eval_days = 0.0

    trades_per_month = round((trade_count / eval_days) * 30.0, 2) if eval_days > 0 else 0.0

    sig_ts_sorted = sorted({int(s["timestamp_ms"]) for s in signals})
    longest_dry_spell_days = 0.0
    if sig_ts_sorted:
        gaps = [
            (sig_ts_sorted[0] - span_start_ms) / 86400000.0,
            (span_end_ms - sig_ts_sorted[-1]) / 86400000.0,
        ]
        for i in range(1, len(sig_ts_sorted)):
            gaps.append((sig_ts_sorted[i] - sig_ts_sorted[i - 1]) / 86400000.0)
        longest_dry_spell_days = round(max(0.0, max(gaps)), 1)
        last_sig_utc = datetime.fromtimestamp(sig_ts_sorted[-1] / 1000.0, tz=timezone.utc).isoformat()
        days_since_last = round(max(0.0, (now_ms - sig_ts_sorted[-1]) / 86400000.0), 1)
    else:
        longest_dry_spell_days = round(eval_days, 1)
        last_sig_utc = None
        days_since_last = round(eval_days, 1)

    latest_eligible_coins = int(
        full.sort_values("timestamp_ms")
        .groupby("instrument_name")
        .tail(1)
        .query("coin_age_days >= @min_age_days and liq_rank <= @top_k")
        .shape[0]
    )

    return {
        "variant_id": cfg["variant_id"],
        "label": cfg["label"],
        "rules_summary": cfg["rules_summary"],
        "eval_window_days": round(eval_days, 1),
        "active_eligible_coins": latest_eligible_coins,
        "trade_count": trade_count,
        "trades_per_month": trades_per_month,
        "win_rate_pct": win_rate_pct,
        "profit_factor": round(float(sim.get("profit_factor", 0.0) or 0.0), 3),
        "psr": round(float(sim.get("psr", 0.0) or 0.0), 4),
        "max_drawdown_pct": round(float(sim.get("max_drawdown_pct", 0.0) or 0.0), 2),
        "longest_dry_spell_days": longest_dry_spell_days,
        "days_since_last_signal": days_since_last,
        "last_signal_utc": last_sig_utc,
        "promotion_verdict": str(sim.get("promotion_verdict", "INSUFFICIENT_EVIDENCE")),
        "estimated_months_to_80_trades": round(80.0 / trades_per_month, 1) if trades_per_month > 0 else None,
    }


def main() -> int:
    now_dt = datetime.now(timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    client = MainnetPublicClient()

    active_insts_resp = client.public_get(
        "/public/get_instruments",
        {"currency": "USDC", "kind": "future", "expired": "false"},
    )
    active_set = {
        str(x.get("instrument_name"))
        for x in (active_insts_resp or [])
        if isinstance(x, dict) and str(x.get("instrument_name", "")).endswith("_USDC-PERPETUAL")
    }
    instruments = []
    for sym in config.SYMBOLS:
        inst = f"{sym.replace('USDT', '')}_USDC-PERPETUAL"
        if not active_set or inst in active_set:
            instruments.append(inst)
    if "BTC_USDC-PERPETUAL" not in instruments:
        instruments.insert(0, "BTC_USDC-PERPETUAL")

    print(f"Fetching Mainnet 4H candles & funding for {len(instruments)} USDC perpetuals...")
    candles_4h, candle_meta = fetch_mainnet_4h_candles(
        client,
        pd.DataFrame(),
        instruments=instruments,
        now_utc_ms=now_ms,
        lookback_bars=1500,
    )
    funding_hourly, funding_errs = fetch_mainnet_funding_history(
        client,
        pd.DataFrame(),
        instruments=instruments,
        now_utc_ms=now_ms,
        lookback_hours=24 * 190,
    )
    if funding_hourly.empty:
        funding_hourly = pd.DataFrame({
            "instrument_name": pd.Series(dtype="str"),
            "timestamp_ms": pd.Series(dtype="int64"),
            "interest_1h": pd.Series(dtype="float64"),
            "interest_8h": pd.Series(dtype="float64"),
        })

    btc_df = candles_4h[candles_4h["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()
    feat = build_deribit_derivatives_features(candles_4h, funding_hourly, btc_df)

    results = [evaluate_variant(feat, candles_4h, cfg, now_ms) for cfg in VARIANTS]
    payload = {
        "generated_at_utc": now_dt.isoformat(),
        "data_source": "DERIBIT_MAINNET_PUBLIC_4H",
        "instruments_fetched": len(candles_4h["instrument_name"].unique()) if not candles_4h.empty else 0,
        "total_4h_bars": int(len(candles_4h)),
        "variants": results,
    }

    out_path = REPO / "research" / "f09_backtest_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[OK] Saved {out_path} ({payload['instruments_fetched']} instruments, {payload['total_4h_bars']} bars)")
    print(f"{'VARIANT':<20} {'COINS':>5} {'DAYS':>6} {'TRADES':>6} {'TR/MO':>6} {'WIN%':>6} {'PF':>6} {'MAXDD%':>7} {'MAXDRY':>7} {'CURDRY':>7} {'MO->80':>7}")
    print("-" * 98)
    for r in results:
        mo80 = f"{r['estimated_months_to_80_trades']:.1f}" if r["estimated_months_to_80_trades"] is not None else "inf"
        print(
            f"{r['variant_id']:<20} {r['active_eligible_coins']:>5} {r['eval_window_days']:>6.1f} "
            f"{r['trade_count']:>6} {r['trades_per_month']:>6.2f} {r['win_rate_pct']:>6.1f} "
            f"{r['profit_factor']:>6.2f} {r['max_drawdown_pct']:>7.2f} {r['longest_dry_spell_days']:>6.1f}d "
            f"{r['days_since_last_signal']:>6.1f}d {mo80:>7}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
