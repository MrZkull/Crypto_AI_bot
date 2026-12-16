"""Idempotent forward paper-shadow signal evaluator for pre-registered F09 spec."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from deribit_alpha_engine import build_deribit_derivatives_features
from feature_schema_registry import get_schema_contract, validate_feature_frame


def evaluate_f09_shadow_signals(
    candles_4h: pd.DataFrame,
    funding_hourly: pd.DataFrame,
    spec: dict,
) -> list[dict]:
    """Generate deterministic, non-duplicating F09 paper-shadow signals on closed 4h bars."""
    u_cfg = spec["universe_rule"]
    s_cfg = spec["signal_rule"]
    top_k = int(u_cfg["top_k"])
    lookback = max(1, int(u_cfg["lookback_bars"]))
    min_age_days = float(u_cfg["min_listing_age_days"])
    d_win = int(s_cfg["donchian_window_bars"])
    max_fz = float(s_cfg["max_abs_funding_zscore_72h"])

    btc_df = candles_4h[candles_4h["instrument_name"] == "BTC_USDC-PERPETUAL"].copy()
    feat = build_deribit_derivatives_features(candles_4h, funding_hourly, btc_df)
    validate_feature_frame(feat, get_schema_contract("DERIBIT_DERIVATIVES_V1"), check_tail_rows=1)

    per_inst = []
    min_p = min(30, lookback)
    for _, grp in feat.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").reset_index(drop=True).copy()
        first_ts = int(g["timestamp_ms"].iloc[0])
        g["coin_age_days"] = (g["timestamp_ms"] - first_ts) / (86400.0 * 1000.0)
        g["dollar_vol_30d"] = (g["close"].astype(float) * g["volume"].astype(float)).rolling(lookback, min_periods=min_p).sum().fillna(0.0)
        g["dh"] = g["high"].astype(float).rolling(d_win, min_periods=d_win).max().shift(1)
        g["dl"] = g["low"].astype(float).rolling(d_win, min_periods=d_win).min().shift(1)
        per_inst.append(g)

    full = pd.concat(per_inst, ignore_index=True).sort_values("timestamp_ms").reset_index(drop=True)
    btc_ema = (
        full[full["instrument_name"] == "BTC_USDC-PERPETUAL"][["timestamp_ms", "price_vs_ema200"]]
        .sort_values("timestamp_ms").drop_duplicates("timestamp_ms")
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
    full.drop(columns=["_eligible_dollar_vol_30d"], inplace=True)

    signals: list[dict] = []
    seen_keys: set[tuple[str, int]] = set()
    for row in full.itertuples(index=False):
        key = (str(row.instrument_name), int(row.timestamp_ms))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if int(row.is_zero_volume) != 0:
            continue
        if float(row.coin_age_days) < min_age_days:
            continue
        if float(row.liq_rank) > top_k or float(row.dollar_vol_30d) <= 0.0:
            continue
        if not np.isfinite(row.dh) or not np.isfinite(row.dl):
            continue
        if abs(float(row.funding_zscore_72h)) >= max_fz:
            continue

        close_px = float(row.close)
        p200 = float(row.price_vs_ema200)
        btc200 = float(row.btc_ema200)
        side = None
        if close_px > float(row.dh) and p200 > 0.0 and btc200 > 0.0:
            side = "BUY"
        elif close_px < float(row.dl) and p200 < 0.0 and btc200 < 0.0:
            side = "SELL"

        if side is not None:
            signals.append({
                "signal_key": f"{row.instrument_name}:{int(row.timestamp_ms)}",
                "instrument_name": str(row.instrument_name),
                "timestamp_ms": int(row.timestamp_ms),
                "side": side,
                "close_price": close_px,
                "atr": float(row.atr),
                "coin_age_days": round(float(row.coin_age_days), 1),
            })
    return signals


def main(argv=None) -> int:
    spec_path = REPO / "config" / "f09_spec_v1.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    _env_arch = (os.getenv("DERIBIT_ARCHIVE_PARQUET_DIR") or os.getenv("F09_ARCHIVE_PARQUET_DIR") or "").strip()
    _arch_candidates = [
        Path(_env_arch) if _env_arch else None,
        REPO / "data" / "archive_parquet",
        REPO / "research_outputs" / "parquet",
        Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Deribit_Research_Archive_v1\parquet"),
    ]
    arch = next((p for p in _arch_candidates if p is not None and (p / "candles_4h.parquet").exists()), None)
    if arch is None:
        raise FileNotFoundError(
            "Deribit parquet archive not found; set DERIBIT_ARCHIVE_PARQUET_DIR or place parquet files under data/archive_parquet"
        )
    c4 = pd.read_parquet(arch / "candles_4h.parquet", columns=["instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"])
    fh = pd.read_parquet(arch / "funding_hourly.parquet")
    sigs = evaluate_f09_shadow_signals(c4, fh, spec)
    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spec_id": spec["spec_id"],
        "total_eligible_shadow_signals": len(sigs),
        "latest_5_signals": sigs[-5:],
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
