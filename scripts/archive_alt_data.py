#!/usr/bin/env python3
"""
Daily Point-in-Time Alternative Data Archiver (Anti-Decay Moat).

Captures public snapshots of:
  1. Deribit DVOL (BTC & ETH implied volatility indices)
  2. Hyperliquid public perp open interest, funding, and mark/oracle prices
  3. Polymarket public crypto/macro event-contract prices (repricing risk gauge)

Stores compressed gzipped JSON in data/archives/YYYY-MM-DD.json.gz with strict
UTC collection timestamps to prevent look-ahead bias in walk-forward research.
"""
from __future__ import annotations

import gzip
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _fetch_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> Any:
    headers = {"User-Agent": "CryptoAIBot-AltDataArchiver/1.0"}
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def collect_deribit_dvol() -> dict[str, Any]:
    out: dict[str, Any] = {}
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - (6 * 3600 * 1000)
    for ccy in ("BTC", "ETH"):
        try:
            url = (
                "https://www.deribit.com/api/v2/public/get_volatility_index_data"
                f"?currency={ccy}&start_timestamp={start_ms}&end_timestamp={end_ms}&resolution=3600"
            )
            data = _fetch_json(url).get("result", {}).get("data", [])
            if data:
                latest = data[-1]  # [timestamp_ms, open, high, low, close]
                out[ccy] = {
                    "index_price": latest[4],
                    "open": latest[1],
                    "high": latest[2],
                    "low": latest[3],
                    "close": latest[4],
                    "timestamp_ms": latest[0],
                }
            else:
                out[ccy] = {"error": "empty_volatility_index_data"}
        except Exception as exc:
            out[ccy] = {"error": str(exc)}
    return out


def collect_hyperliquid_positioning() -> dict[str, Any]:
    try:
        raw = _fetch_json("https://api.hyperliquid.xyz/info", payload={"type": "metaAndAssetCtxs"})
        meta = raw[0].get("universe", []) if isinstance(raw, list) and len(raw) >= 2 else []
        ctxs = raw[1] if isinstance(raw, list) and len(raw) >= 2 else []
        coins: dict[str, Any] = {}
        for item, ctx in zip(meta, ctxs):
            name = item.get("name")
            if name in ("BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK", "SUI", "ARB", "OP", "XRP"):
                coins[name] = {
                    "funding": ctx.get("funding"),
                    "open_interest": ctx.get("openInterest"),
                    "mark_px": ctx.get("markPx"),
                    "oracle_px": ctx.get("oraclePx"),
                    "day_ntl_vlm": ctx.get("dayNtlVlm"),
                }
        return {"status": "OK", "coins": coins}
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)}


def collect_polymarket_crypto_events() -> dict[str, Any]:
    try:
        raw = _fetch_json("https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=25&tag_slug=crypto")
        markets = []
        if isinstance(raw, list):
            for m in raw[:15]:
                markets.append(
                    {
                        "id": m.get("id"),
                        "question": m.get("question"),
                        "outcomePrices": m.get("outcomePrices"),
                        "volume24hr": m.get("volume24hr"),
                        "liquidity": m.get("liquidity"),
                        "endDate": m.get("endDate"),
                    }
                )
        return {"status": "OK", "count": len(markets), "markets": markets}
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)}


def main() -> int:
    now = datetime.now(timezone.utc)
    snapshot = {
        "schema_version": "1.0.0",
        "collected_at_utc": now.isoformat(),
        "collected_at_epoch": now.timestamp(),
        "sources": {
            "deribit_dvol": collect_deribit_dvol(),
            "hyperliquid_perps": collect_hyperliquid_positioning(),
            "polymarket_crypto": collect_polymarket_crypto_events(),
        },
    }
    out_dir = Path("data/archives")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{now.strftime('%Y-%m-%d')}.json.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(snapshot, gz, separators=(",", ":"))
    print(f"Saved compressed alt-data snapshot to {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
