#!/usr/bin/env python3
"""
Daily Point-in-Time Alternative Data Archiver (Anti-Decay Moat v2.0).

Captures public snapshots of:
  1. Deribit DVOL (BTC & ETH implied volatility indices)
  2. Deribit Options Surface (7d & 30d ATM IV, Term-Structure Slope, 25-Delta Risk Reversal Skew, 25d Butterfly)
  3. Hyperliquid public perp open interest, funding, and mark/oracle prices
  4. Polymarket public crypto & macro/TradFi event-contract prices (weekend repricing risk gauge)

Stores compressed gzipped JSON in data/archives/YYYY-MM-DD.json.gz with strict
UTC collection timestamps to prevent look-ahead bias in walk-forward research.
"""
from __future__ import annotations

import gzip
import json
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _fetch_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 15.0, *, attempts: int = 3) -> Any:
    import time as _time
    headers = {"User-Agent": "CryptoAIBot-AltDataArchiver/2.0"}
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    last_exc: Exception | None = None
    for idx in range(max(1, int(attempts))):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            last_exc = exc
            if idx + 1 < attempts:
                _time.sleep(0.5 * (2 ** idx))
    assert last_exc is not None
    raise last_exc


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black76_delta(
    forward: float,
    strike: float,
    t_years: float,
    iv_pct: float,
    option_type: str,
) -> float | None:
    """Compute undiscounted Black-76 forward delta for a call ('C') or put ('P')."""
    if forward <= 0.0 or strike <= 0.0 or t_years <= 0.0 or iv_pct <= 0.0:
        return None
    sigma = iv_pct / 100.0
    vol_sqrt_t = sigma * math.sqrt(t_years)
    if vol_sqrt_t <= 1e-12:
        return None
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * t_years) / vol_sqrt_t
    opt = option_type.upper()
    if opt.startswith("C"):
        return _norm_cdf(d1)
    if opt.startswith("P"):
        return _norm_cdf(d1) - 1.0
    return None


def _interpolate_iv_at_delta(points: list[tuple[float, float]], target_delta: float) -> float | None:
    """Interpolate IV (pct) at target_delta from sorted (delta, iv_pct) pairs."""
    if not points:
        return None
    pts = sorted(points, key=lambda x: x[0])
    # Exact or bracketing interpolation
    for i in range(len(pts) - 1):
        d0, iv0 = pts[i]
        d1, iv1 = pts[i + 1]
        if (d0 <= target_delta <= d1) or (d1 <= target_delta <= d0):
            if abs(d1 - d0) < 1e-12:
                return iv0
            w = (target_delta - d0) / (d1 - d0)
            return iv0 + w * (iv1 - iv0)
    # Fallback to nearest if within 0.12 delta of target
    nearest_d, nearest_iv = min(pts, key=lambda x: abs(x[0] - target_delta))
    if abs(nearest_d - target_delta) <= 0.12:
        return nearest_iv
    return None


def summarize_options_chain(
    instruments: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    now_ms: int,
) -> dict[str, Any]:
    """Compute 7d and 30d ATM IV, term slope, 25d risk-reversal skew, and 25d butterfly."""
    inst_map = {
        str(item.get("instrument_name")): item
        for item in instruments
        if item.get("instrument_name") and item.get("is_active", True)
    }
    by_expiry: dict[int, list[dict[str, Any]]] = {}
    for row in summaries:
        name = str(row.get("instrument_name") or "")
        meta = inst_map.get(name)
        if not meta:
            continue
        mark_iv = float(row.get("mark_iv") or 0.0)
        fwd = float(row.get("underlying_price") or 0.0)
        strike = float(meta.get("strike") or 0.0)
        exp_ms = int(meta.get("expiration_timestamp") or 0)
        opt_type = str(meta.get("option_type") or "")
        if mark_iv <= 0.0 or fwd <= 0.0 or strike <= 0.0 or exp_ms <= now_ms:
            continue
        dte_days = (exp_ms - now_ms) / 86_400_000.0
        if dte_days < 2.0 or dte_days > 65.0:
            continue
        t_years = dte_days / 365.0
        delta = black76_delta(fwd, strike, t_years, mark_iv, opt_type)
        if delta is None:
            continue
        by_expiry.setdefault(exp_ms, []).append(
            {
                "instrument_name": name,
                "option_type": opt_type.lower(),
                "strike": strike,
                "forward": fwd,
                "mark_iv": mark_iv,
                "delta": delta,
                "dte_days": dte_days,
                "open_interest": float(row.get("open_interest") or 0.0),
            }
        )

    if not by_expiry:
        return {"status": "EMPTY"}

    def _pick_bucket(target_dte: float, min_dte: float, max_dte: float) -> dict[str, Any] | None:
        eligible = [
            (exp_ms, rows)
            for exp_ms, rows in by_expiry.items()
            if min_dte <= rows[0]["dte_days"] <= max_dte and len(rows) >= 4
        ]
        if not eligible:
            return None
        exp_ms, rows = min(eligible, key=lambda kv: abs(kv[1][0]["dte_days"] - target_dte))
        dte = rows[0]["dte_days"]
        fwd = rows[0]["forward"]
        calls = [(r["delta"], r["mark_iv"]) for r in rows if r["option_type"] == "call"]
        puts = [(r["delta"], r["mark_iv"]) for r in rows if r["option_type"] == "put"]

        atm_call_iv = _interpolate_iv_at_delta(calls, 0.50)
        atm_put_iv = _interpolate_iv_at_delta(puts, -0.50)
        atm_candidates = [v for v in (atm_call_iv, atm_put_iv) if v is not None]
        if not atm_candidates:
            nearest_atm = min(rows, key=lambda r: abs(r["strike"] - fwd))
            atm_iv = nearest_atm["mark_iv"]
        else:
            atm_iv = sum(atm_candidates) / len(atm_candidates)

        iv_25c = _interpolate_iv_at_delta(calls, 0.25)
        iv_25p = _interpolate_iv_at_delta(puts, -0.25)
        rr25 = (iv_25c - iv_25p) if (iv_25c is not None and iv_25p is not None) else None
        bf25 = (
            (0.5 * (iv_25c + iv_25p) - atm_iv)
            if (iv_25c is not None and iv_25p is not None and atm_iv is not None)
            else None
        )
        total_oi = sum(r["open_interest"] for r in rows)
        return {
            "expiration_timestamp_ms": exp_ms,
            "dte_days": round(dte, 3),
            "forward_price": round(fwd, 4),
            "atm_iv": round(atm_iv, 4),
            "iv_call_25d": round(iv_25c, 4) if iv_25c is not None else None,
            "iv_put_25d": round(iv_25p, 4) if iv_25p is not None else None,
            "rr25": round(rr25, 4) if rr25 is not None else None,
            "bf25": round(bf25, 4) if bf25 is not None else None,
            "expiry_oi": round(total_oi, 2),
        }

    b7 = _pick_bucket(target_dte=7.0, min_dte=3.0, max_dte=13.0)
    b30 = _pick_bucket(target_dte=30.0, min_dte=18.0, max_dte=45.0)
    term_slope = (
        round(b7["atm_iv"] - b30["atm_iv"], 4)
        if (b7 is not None and b30 is not None and b7.get("atm_iv") is not None and b30.get("atm_iv") is not None)
        else None
    )
    return {
        "status": "OK",
        "bucket_7d": b7,
        "bucket_30d": b30,
        "iv_term_slope_7d_30d": term_slope,
    }


def collect_deribit_options_surface(now_ms: int | None = None) -> dict[str, Any]:
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    out: dict[str, Any] = {}
    for ccy in ("BTC", "ETH"):
        try:
            inst_url = f"https://www.deribit.com/api/v2/public/get_instruments?currency={ccy}&kind=option&expired=false"
            book_url = f"https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={ccy}&kind=option"
            instruments = _fetch_json(inst_url).get("result", [])
            summaries = _fetch_json(book_url).get("result", [])
            out[ccy] = summarize_options_chain(instruments, summaries, ts_ms)
        except Exception as exc:
            out[ccy] = {"status": "ERROR", "error": str(exc)}
    return out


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
            if name in ("BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK", "SUI", "ARB", "OP", "XRP", "HYPE", "FET", "WLD", "RENDER"):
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


def _collect_polymarket_tag(tag_slug: str, limit: int = 15) -> dict[str, Any]:
    try:
        raw = _fetch_json(
            f"https://gamma-api.polymarket.com/markets?active=true&closed=false&limit=25&tag_slug={tag_slug}"
        )
        markets = []
        if isinstance(raw, list):
            for m in raw[:limit]:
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
        return {"status": "OK", "tag": tag_slug, "count": len(markets), "markets": markets}
    except Exception as exc:
        return {"status": "ERROR", "tag": tag_slug, "error": str(exc)}


def collect_polymarket_crypto_events() -> dict[str, Any]:
    return _collect_polymarket_tag("crypto", limit=15)


def collect_polymarket_macro_events() -> dict[str, Any]:
    """Capture macro/economics & TradFi index repricing odds (including weekend risk-off gauge)."""
    econ = _collect_polymarket_tag("economics", limit=10)
    fin = _collect_polymarket_tag("finance", limit=10)
    combined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in (econ, fin):
        if block.get("status") == "OK":
            for m in block.get("markets", []):
                mid = str(m.get("id") or "")
                if mid and mid not in seen:
                    seen.add(mid)
                    combined.append(m)
    status = "OK" if (econ.get("status") == "OK" or fin.get("status") == "OK") else "ERROR"
    return {"status": status, "count": len(combined), "markets": combined[:15]}


def extract_alt_data_features(snapshot: dict[str, Any]) -> dict[str, float]:
    """Extract deterministic flat numeric features from an archived alt-data snapshot."""
    sources = snapshot.get("sources", {})
    feats: dict[str, float] = {}

    dvol = sources.get("deribit_dvol", {})
    for ccy in ("BTC", "ETH"):
        val = dvol.get(ccy, {}).get("close")
        if isinstance(val, (int, float)):
            feats[f"{ccy.lower()}_dvol"] = float(val)

    surf = sources.get("deribit_options_surface", {})
    for ccy in ("BTC", "ETH"):
        c_block = surf.get(ccy, {})
        if not isinstance(c_block, dict):
            continue
        slope = c_block.get("iv_term_slope_7d_30d")
        if isinstance(slope, (int, float)):
            feats[f"{ccy.lower()}_iv_term_slope_7d_30d"] = float(slope)
        for bname, prefix in (("bucket_7d", "7d"), ("bucket_30d", "30d")):
            b = c_block.get(bname) or {}
            if not isinstance(b, dict):
                continue
            for k in ("atm_iv", "rr25", "bf25"):
                v = b.get(k)
                if isinstance(v, (int, float)):
                    feats[f"{ccy.lower()}_{k}_{prefix}"] = float(v)

    hl = sources.get("hyperliquid_perps", {}).get("coins", {})
    for coin in ("BTC", "ETH", "SOL"):
        cinfo = hl.get(coin, {})
        try:
            if cinfo.get("funding") is not None:
                feats[f"hl_{coin.lower()}_funding"] = float(cinfo["funding"])
            if cinfo.get("open_interest") is not None:
                feats[f"hl_{coin.lower()}_oi"] = float(cinfo["open_interest"])
        except (TypeError, ValueError):
            pass

    for key in ("polymarket_crypto", "polymarket_macro"):
        pm = sources.get(key, {})
        mkts = pm.get("markets", []) if isinstance(pm, dict) else []
        total_vlm = 0.0
        max_prob_conviction = 0.0
        for m in mkts:
            try:
                total_vlm += float(m.get("volume24hr") or 0.0)
            except (TypeError, ValueError):
                pass
            raw_prices = m.get("outcomePrices")
            if isinstance(raw_prices, str):
                try:
                    raw_prices = json.loads(raw_prices)
                except Exception:
                    raw_prices = []
            if isinstance(raw_prices, list) and raw_prices:
                try:
                    p0 = float(raw_prices[0])
                    max_prob_conviction = max(max_prob_conviction, abs(p0 - 0.5) * 2.0)
                except (TypeError, ValueError):
                    pass
        feats[f"{key}_vlm24h"] = round(total_vlm, 2)
        feats[f"{key}_conviction"] = round(max_prob_conviction, 4)

    return feats


def collect_deribit_mainnet_market_microstructure(max_depth_instruments: int = 40) -> dict[str, Any]:
    """Capture live Deribit Mainnet USDC perp summaries (funding, OI, volume) + top-5 book depth/spread."""
    out: dict[str, Any] = {"instruments": {}, "summary_count": 0, "depth_count": 0, "errors": []}
    try:
        resp = _fetch_json(
            "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=USDC&kind=future"
        )
        rows = resp.get("result") or []
    except Exception as exc:
        out["errors"].append(f"book_summary:{type(exc).__name__}:{exc}")
        return out

    perp_names: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        inst = str(row.get("instrument_name") or "")
        if not inst.endswith("_USDC-PERPETUAL"):
            continue
        bid = row.get("bid_price")
        ask = row.get("ask_price")
        mid = ((float(bid) + float(ask)) / 2.0) if (bid and ask and float(bid) > 0 and float(ask) > 0) else None
        spread_bps = ((float(ask) - float(bid)) / mid * 10000.0) if (mid and mid > 0) else None
        out["instruments"][inst] = {
            "mark_price": float(row["mark_price"]) if row.get("mark_price") is not None else None,
            "bid_price": float(bid) if bid is not None else None,
            "ask_price": float(ask) if ask is not None else None,
            "spread_bps": round(spread_bps, 3) if spread_bps is not None else None,
            "open_interest": float(row["open_interest"]) if row.get("open_interest") is not None else None,
            "volume_usd": float(row["volume_usd"]) if row.get("volume_usd") is not None else None,
            "funding_8h": float(row["funding_8h"]) if row.get("funding_8h") is not None else None,
            "current_funding": float(row["current_funding"]) if row.get("current_funding") is not None else None,
        }
        perp_names.append(inst)
    out["summary_count"] = len(perp_names)

    for inst in sorted(perp_names)[:max_depth_instruments]:
        try:
            ob_resp = _fetch_json(
                f"https://www.deribit.com/api/v2/public/get_order_book?instrument_name={inst}&depth=5"
            )
            ob = ob_resp.get("result") or {}
            bids = ob.get("bids") or []
            asks = ob.get("asks") or []
            best_bid = float(bids[0][0]) if bids else None
            best_ask = float(asks[0][0]) if asks else None
            top5_bid_usd = sum(float(px) * float(qty) for px, qty in bids[:5]) if bids else 0.0
            top5_ask_usd = sum(float(px) * float(qty) for px, qty in asks[:5]) if asks else 0.0
            rec = out["instruments"].setdefault(inst, {})
            rec["top1_bid_usd"] = round(float(bids[0][0]) * float(bids[0][1]), 2) if bids else 0.0
            rec["top1_ask_usd"] = round(float(asks[0][0]) * float(asks[0][1]), 2) if asks else 0.0
            rec["top5_bid_usd"] = round(top5_bid_usd, 2)
            rec["top5_ask_usd"] = round(top5_ask_usd, 2)
            if best_bid and best_ask and best_bid > 0:
                mid_ob = (best_bid + best_ask) / 2.0
                rec["spread_bps"] = round((best_ask - best_bid) / mid_ob * 10000.0, 3)
            out["depth_count"] += 1
        except Exception as exc:
            out["errors"].append(f"order_book:{inst}:{type(exc).__name__}")
    return out


def main() -> int:
    now = datetime.now(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    snapshot = {
        "schema_version": "2.0.0",
        "collected_at_utc": now.isoformat(),
        "collected_at_epoch": now.timestamp(),
        "sources": {
            "deribit_dvol": collect_deribit_dvol(),
            "deribit_options_surface": collect_deribit_options_surface(now_ms=now_ms),
            "deribit_mainnet_microstructure": collect_deribit_mainnet_market_microstructure(),
            "hyperliquid_perps": collect_hyperliquid_positioning(),
            "polymarket_crypto": collect_polymarket_crypto_events(),
            "polymarket_macro": collect_polymarket_macro_events(),
        },
    }
    out_dir = Path("data/archives")
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly_path = out_dir / f"{now.strftime('%Y-%m-%dT%H')}.json.gz"
    daily_path = out_dir / f"{now.strftime('%Y-%m-%d')}.json.gz"
    for out_path in (hourly_path, daily_path):
        with gzip.open(out_path, "wt", encoding="utf-8") as gz:
            json.dump(snapshot, gz, separators=(",", ":"))
    print(f"Saved compressed alt-data snapshot to {hourly_path} and {daily_path} ({hourly_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
