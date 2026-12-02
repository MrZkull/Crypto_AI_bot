"""Programmatic Mainnet coin screen across open Deribit linear USDC perpetuals."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd

from f09_mainnet_market_data import MainnetPublicClient, ONE_HOUR_MS

CORE_10_SYMBOLS = {
    "BTC_USDC-PERPETUAL",
    "ETH_USDC-PERPETUAL",
    "SOL_USDC-PERPETUAL",
    "XRP_USDC-PERPETUAL",
    "NEARUSDT",
    "ADA_USDC-PERPETUAL",
    "AVAX_USDC-PERPETUAL",
    "LTC_USDC-PERPETUAL",
    "LINK_USDC-PERPETUAL",
    "BNB_USDC-PERPETUAL",
}


NON_CRYPTO_BASES = {"EURC", "PAXG", "USDT", "USDC", "USDE"}


def _is_rwa_or_non_crypto(inst: dict[str, Any]) -> bool:
    base = str(inst.get("base_currency") or "").upper()
    if base in NON_CRYPTO_BASES:
        return True
    utype = str(inst.get("underlying_type") or "").lower()
    pgroup = str(inst.get("product_group") or "").upper()
    if pgroup == "RWA":
        return True
    if utype and utype != "crypto":
        return True
    return False


def screen_mainnet_usdc_perpetuals(
    client: MainnetPublicClient,
    *,
    min_age_days: float = 180.0,
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Query Deribit Mainnet for open linear USDC perpetuals & rank liquidity/stability."""
    instruments = client.public_get("/public/get_instruments", {"currency": "USDC", "kind": "future", "expired": False})
    if not isinstance(instruments, list):
        return []
    book_summaries = client.public_get("/public/get_book_summary_by_currency", {"currency": "USDC", "kind": "future"})
    bs_by_inst = {
        str(r.get("instrument_name") or ""): r
        for r in (book_summaries or [])
        if isinstance(r, dict)
    }

    now_ms = int(time.time() * 1000)
    start_30d_ms = now_ms - (30 * 24 * ONE_HOUR_MS)
    start_120h_ms = now_ms - (120 * ONE_HOUR_MS)

    candidates: list[dict[str, Any]] = []
    returns_by_inst: dict[str, pd.Series] = {}

    for inst in instruments:
        if not isinstance(inst, dict):
            continue
        if not inst.get("is_active", True):
            continue
        if str(inst.get("settlement_period") or "").lower() != "perpetual":
            continue
        if _is_rwa_or_non_crypto(inst):
            continue

        name = str(inst.get("instrument_name") or "")
        if not name.endswith("_USDC-PERPETUAL"):
            continue

        created_ms = int(inst.get("creation_timestamp") or now_ms)
        age_days = max(0.0, (now_ms - created_ms) / (86400.0 * 1000.0))

        # Order book snapshot for spread (bps) and depth within 10 bps
        spread_bps = None
        depth_10bps_usdc = 0.0
        try:
            ob = client.public_get("/public/get_order_book", {"instrument_name": name, "depth": 20})
            bids = ob.get("bids") or []
            asks = ob.get("asks") or []
            if bids and asks:
                best_bid = float(bids[0][0])
                best_ask = float(asks[0][0])
                mid = 0.5 * (best_bid + best_ask)
                if mid > 0:
                    spread_bps = ((best_ask - best_bid) / mid) * 10000.0
                    band = mid * 0.001
                    for px, amt in bids:
                        if float(px) >= mid - band:
                            depth_10bps_usdc += float(px) * float(amt)
                    for px, amt in asks:
                        if float(px) <= mid + band:
                            depth_10bps_usdc += float(px) * float(amt)
        except Exception:
            pass

        # 30d hourly chart for volume & return series
        vol_30d_usd = 0.0
        median_daily_usd = 0.0
        max_bar_share = 0.0
        zero_vol_hours = 0
        try:
            ch = client.public_get(
                "/public/get_tradingview_chart_data",
                {
                    "instrument_name": name,
                    "start_timestamp": start_30d_ms,
                    "end_timestamp": now_ms,
                    "resolution": "60",
                },
            )
            ticks = ch.get("ticks") or []
            closes = ch.get("close") or []
            vols = ch.get("volume") or []
            if ticks and closes and vols and len(ticks) == len(closes) == len(vols):
                s_close = pd.Series([float(x) for x in closes], index=pd.to_datetime(ticks, unit="ms", utc=True))
                s_vol = pd.Series([float(x) for x in vols], index=s_close.index)
                bar_usd = s_close * s_vol
                vol_30d_usd = float(bar_usd.sum())
                daily_usd = bar_usd.resample("1D").sum()
                median_daily_usd = float(daily_usd.median()) if not daily_usd.empty else 0.0
                max_bar_share = float(bar_usd.max() / vol_30d_usd) if vol_30d_usd > 0 else 0.0
                zero_vol_hours = int((s_vol <= 0.0).sum())
                returns_by_inst[name] = s_close.pct_change().dropna()
        except Exception:
            pass

        # Funding stability (std of interest_8h over last ~120h)
        funding_std_8h = None
        try:
            fh = client.public_get(
                "/public/get_funding_rate_history",
                {
                    "instrument_name": name,
                    "start_timestamp": start_120h_ms,
                    "end_timestamp": now_ms,
                },
            )
            if isinstance(fh, list) and fh:
                i8_vals = [float(r["interest_8h"]) for r in fh if r.get("interest_8h") is not None and math.isfinite(float(r["interest_8h"]))]
                if len(i8_vals) >= 2:
                    funding_std_8h = float(np.std(i8_vals, ddof=1))
        except Exception:
            pass

        bs_row = bs_by_inst.get(name, {})
        vol_24h_book_usd = float(bs_row.get("volume_usd") or 0.0)
        est_cost_bps = round(10.0 + float(spread_bps or 10.0) + 2.0 * max(1.5, (2500.0 / max(depth_10bps_usdc, 1.0)) * 10.0), 2)
        candidates.append({
            "instrument_name": name,
            "age_days": round(age_days, 1),
            "age_gte_180d": age_days >= float(min_age_days),
            "vol_24h_book_usd": round(vol_24h_book_usd, 0),
            "vol_30d_usd": round(vol_30d_usd, 0),
            "median_daily_usd": round(median_daily_usd, 0),
            "max_bar_vol_share": round(max_bar_share, 4),
            "vol_spike_flagged": max_bar_share > 0.25,
            "spread_bps": round(spread_bps, 2) if spread_bps is not None else None,
            "depth_10bps_usdc": round(depth_10bps_usdc, 0),
            "est_roundtrip_cost_bps": est_cost_bps,
            "funding_std_8h": round(funding_std_8h, 7) if funding_std_8h is not None else None,
            "zero_vol_hours_30d": zero_vol_hours,
        })
        time.sleep(0.05)

    # Compute mean return correlation against available Core-10 series
    core_series = [s for k, s in returns_by_inst.items() if k in CORE_10_SYMBOLS]
    for row in candidates:
        s = returns_by_inst.get(row["instrument_name"])
        if s is None or s.empty or not core_series:
            row["corr_vs_core10"] = None
            continue
        corrs = []
        for cs in core_series:
            aligned = pd.concat([s.rename("a"), cs.rename("b")], axis=1, sort=False).dropna()
            if len(aligned) >= 24:
                c = float(aligned["a"].corr(aligned["b"]))
                if math.isfinite(c):
                    corrs.append(c)
        row["corr_vs_core10"] = round(float(np.mean(corrs)), 3) if corrs else None

    candidates.sort(key=lambda r: (r["median_daily_usd"], r["vol_24h_book_usd"]), reverse=True)
    return candidates[: int(top_n)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()
    client = MainnetPublicClient()
    rows = screen_mainnet_usdc_perpetuals(client, top_n=args.top_n)
    print(json.dumps(rows, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
