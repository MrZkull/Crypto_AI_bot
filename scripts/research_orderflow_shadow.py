"""Pre-Registered 4H Order-Flow & Positioning Shadow Research (Read-Only).

PRE-REGISTRATION HEADER (LOCKED BEFORE OUT-OF-SAMPLE EVALUATION)
===============================================================
- Hypothesis H1 (Primary Positioning): 4H breakout signals where point-in-time funding
  is non-crowded (|funding_8h| <= 0.0005) and DVOL 24h z-score <= 1.75 achieve higher
  out-of-sample Profit Factor and lower Max Drawdown than unfiltered signals.
- Hypothesis H2 (Secondary Tape): Aggressor volume imbalance (delta / total_volume in [-1, 1])
  combined with normalized body/ATR improves breakout continuation only on liquid Deribit
  USDC perpetuals (4H volume >= $250,000).
- Pass/Fail Gate: Out-of-sample N >= 30 trades, Purged Walk-Forward Sharpe >= 1.0,
  and Deflated Sharpe Ratio (DSR) >= 0.90 adjusted for total_trials in trial_registry.json.
- Quarantine: Strictly read-only public market endpoints; never imports deribit_client or
  deribit_execution_gateway.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f09_mainnet_market_data import MainnetPublicClient

PRE_REGISTRATION = {
    "study_id": "X02_4H_ORDERFLOW_POSITIONING_SHADOW_V1",
    "hypotheses": [
        "H1_NON_CROWDED_FUNDING_AND_DVOL_FILTER",
        "H2_BOUNDED_DELTA_VOLUME_AND_BODY_ATR_INTERACTION",
    ],
    "min_oos_trades": 30,
    "min_oos_sharpe": 1.0,
    "min_dsr": 0.90,
    "min_4h_venue_volume_usdc": 250_000.0,
}


def fetch_paginated_raw_tape(
    client: MainnetPublicClient,
    instrument_name: str,
    *,
    start_timestamp_ms: int,
    end_timestamp_ms: int,
    page_limit: int = 1000,
    max_pages: int = 25,
) -> dict[str, Any]:
    """Fetch time-ranged public trades with pagination and SHA-256 snapshot hash for replay."""
    cursor_ms = int(start_timestamp_ms)
    end_ms = int(end_timestamp_ms)
    seen_ids: set[str] = set()
    all_trades: list[dict[str, Any]] = []

    for _ in range(max_pages):
        res = client.public_get(
            "/public/get_last_trades_by_instrument_and_time",
            {
                "instrument_name": instrument_name,
                "start_timestamp": cursor_ms,
                "end_timestamp": end_ms,
                "count": min(1000, int(page_limit)),
                "sorting": "asc",
            },
        )
        batch = list((res or {}).get("trades") or [])
        if not batch:
            break
        new_in_batch = 0
        max_ts = cursor_ms
        for tr in batch:
            tid = str(tr.get("trade_id") or "")
            ts = int(tr.get("timestamp") or 0)
            if ts > max_ts:
                max_ts = ts
            if tid and tid in seen_ids:
                continue
            if tid:
                seen_ids.add(tid)
            all_trades.append(dict(tr))
            new_in_batch += 1
        if not bool((res or {}).get("has_more")) or new_in_batch == 0 or max_ts >= end_ms:
            break
        cursor_ms = max_ts

    canonical = json.dumps(all_trades, sort_keys=True, separators=(",", ":"))
    tape_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "instrument_name": instrument_name,
        "start_timestamp_ms": int(start_timestamp_ms),
        "end_timestamp_ms": int(end_timestamp_ms),
        "trade_count": len(all_trades),
        "raw_tape_sha256": tape_sha256,
        "trades": all_trades,
    }


def compute_bar_orderflow_features(
    trades: Sequence[Mapping[str, Any]],
    *,
    bar_open: float,
    bar_close: float,
    atr_4h: float,
) -> dict[str, float]:
    """Compute dimensionally sound footprint/tape metrics: delta/volume in [-1, 1], body/ATR, and liq share."""
    buy_vol = 0.0
    sell_vol = 0.0
    liq_vol = 0.0
    liq_maker_vol = 0.0
    liq_taker_vol = 0.0
    notional_usdc = 0.0

    for tr in trades:
        amt = float(tr.get("amount") or 0.0)
        px = float(tr.get("price") or 0.0)
        direction = str(tr.get("direction") or "").lower()
        liq_flag = str(tr.get("liquidation") or "").upper()
        if amt <= 0.0:
            continue
        notional_usdc += amt * px
        if direction == "buy":
            buy_vol += amt
        elif direction == "sell":
            sell_vol += amt
        if liq_flag in {"M", "T", "MT"}:
            liq_vol += amt
            if "M" in liq_flag:
                liq_maker_vol += amt
            if "T" in liq_flag:
                liq_taker_vol += amt

    total_vol = buy_vol + sell_vol
    net_delta = buy_vol - sell_vol
    delta_ratio = (net_delta / total_vol) if total_vol > 0.0 else 0.0
    delta_ratio = max(-1.0, min(1.0, delta_ratio))

    safe_atr = max(float(atr_4h), 1e-9)
    body_over_atr = abs(float(bar_close) - float(bar_open)) / safe_atr
    liq_share = (liq_vol / total_vol) if total_vol > 0.0 else 0.0

    return {
        "total_volume": round(total_vol, 6),
        "notional_usdc": round(notional_usdc, 2),
        "net_delta": round(net_delta, 6),
        "delta_over_volume": round(delta_ratio, 6),
        "body_over_atr": round(body_over_atr, 6),
        "liquidation_share": round(liq_share, 6),
        "liquidation_maker_volume": round(liq_maker_vol, 6),
        "liquidation_taker_volume": round(liq_taker_vol, 6),
        "delta_x_body_atr": round(delta_ratio * body_over_atr, 6),
    }


def build_positioning_shadow_row(
    *,
    bar_close_utc: str,
    instrument_name: str,
    oi_current: float,
    oi_prev_bar: float,
    funding_8h: float,
    perp_mark: float,
    index_price: float,
    dvol_index: float,
    liquidation_share: float,
    signal_action: str = "SKIPPED",
    skip_reason: str = "",
) -> dict[str, Any]:
    """Build one positioning dashboard shadow row per 4H bar (explicitly noting 8h OI reporting delay)."""
    oi_change_pct = ((oi_current - oi_prev_bar) / oi_prev_bar) * 100.0 if oi_prev_bar > 0 else 0.0
    basis_bps = ((perp_mark - index_price) / index_price) * 10_000.0 if index_price > 0 else 0.0
    return {
        "bar_close_utc": bar_close_utc,
        "instrument_name": instrument_name,
        "oi_change_pct_8h_delayed": round(oi_change_pct, 4),
        "funding_8h": round(float(funding_8h), 6),
        "basis_bps": round(basis_bps, 2),
        "dvol_index": round(float(dvol_index), 2),
        "liquidation_share": round(float(liquidation_share), 6),
        "signal_action": signal_action,
        "skip_reason": skip_reason,
    }


def main() -> int:
    print(json.dumps({"pre_registration": PRE_REGISTRATION, "status": "READY_READ_ONLY"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
