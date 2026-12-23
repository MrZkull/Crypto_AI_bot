#!/usr/bin/env python3
"""B5 Decision-Time Spread & ±10 bps Depth Logger (Zero Orders, Weekly Compressed Files).

Captures Deribit Mainnet vs Testnet bid/ask, spread_bps, and +/-10 bps orderbook depth
for USDC perpetuals at F09 4H decision time. Appends weekly gzipped JSON archives under
`data/spread_archives/YYYY-Www.json.gz` (never stored in Neon).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def compute_book_spread_and_depth_10bps(orderbook: dict[str, Any]) -> dict[str, Any]:
    """Extract best bid/ask, spread_bps, and +/-10 bps depth in USDC from a Deribit book payload."""
    best_bid = float(orderbook.get("best_bid_price") or 0.0)
    best_ask = float(orderbook.get("best_ask_price") or 0.0)
    mid = 0.5 * (best_bid + best_ask) if (best_bid > 0 and best_ask > 0) else 0.0
    spread_bps = ((best_ask - best_bid) / mid) * 10000.0 if mid > 0 else None

    bid_depth_10 = 0.0
    for lvl in orderbook.get("bids") or []:
        px, amt = float(lvl[0]), float(lvl[1])
        if mid > 0 and px >= mid * (1.0 - 0.001):
            bid_depth_10 += px * amt
    ask_depth_10 = 0.0
    for lvl in orderbook.get("asks") or []:
        px, amt = float(lvl[0]), float(lvl[1])
        if mid > 0 and px <= mid * (1.0 + 0.001):
            ask_depth_10 += px * amt

    return {
        "best_bid": round(best_bid, 8) if best_bid else None,
        "best_ask": round(best_ask, 8) if best_ask else None,
        "mid_price": round(mid, 8) if mid else None,
        "spread_bps": round(spread_bps, 3) if spread_bps is not None else None,
        "bid_depth_10bps_usdc": round(bid_depth_10, 2),
        "ask_depth_10bps_usdc": round(ask_depth_10, 2),
        "depth_10bps_usdc": round(bid_depth_10 + ask_depth_10, 2),
    }


def fetch_venue_orderbook_snapshot(base_url: str, instrument_name: str, *, depth: int = 15, timeout: float = 8.0) -> dict[str, Any]:
    r = requests.get(
        f"{base_url.rstrip('/')}/public/get_order_book",
        params={"instrument_name": instrument_name, "depth": depth},
        timeout=timeout,
    )
    r.raise_for_status()
    res = r.json().get("result") or {}
    return compute_book_spread_and_depth_10bps(res)


def append_weekly_spread_snapshot(
    rows: Sequence[dict[str, Any]],
    *,
    archive_dir: Path | None = None,
    captured_at: datetime | None = None,
    trigger_queued_at_utc: str | None = None,
) -> Path:
    import os

    now = (captured_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    iso_year, iso_week, _ = now.isocalendar()
    out_dir = archive_dir or (REPO_ROOT / "data" / "spread_archives")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{iso_year}-W{iso_week:02d}.json.gz"

    queued_raw = (trigger_queued_at_utc if trigger_queued_at_utc is not None else os.getenv("F09_TRIGGER_QUEUED_AT_UTC", "")).strip()
    queue_to_capture_gap_sec = None
    if queued_raw:
        try:
            q_dt = datetime.fromisoformat(queued_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
            queue_to_capture_gap_sec = round((now - q_dt).total_seconds(), 2)
        except Exception:
            queue_to_capture_gap_sec = None

    # Compute delay from most recent 4H boundary (00, 04, 08, 12, 16, 20 UTC)
    bar_4h_close = now.replace(hour=(now.hour // 4) * 4, minute=0, second=0, microsecond=0)
    capture_vs_bar_close_delay_sec = round((now - bar_4h_close).total_seconds(), 2)

    existing: list[dict[str, Any]] = []
    if target.exists():
        try:
            with gzip.open(target, "rt", encoding="utf-8") as fh:
                existing = json.load(fh)
        except Exception:
            existing = []

    existing.append({
        "captured_at_utc": now.isoformat(),
        "f09_trigger_queued_at_utc": queued_raw or None,
        "queue_to_capture_gap_sec": queue_to_capture_gap_sec,
        "bar_close_utc": bar_4h_close.isoformat(),
        "capture_vs_bar_close_delay_sec": capture_vs_bar_close_delay_sec,
        "instruments": list(rows),
    })
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        json.dump(existing, fh, separators=(",", ":"))
    return target


def collect_spread_snapshots(instruments: Iterable[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for inst in sorted({str(x).strip() for x in instruments if str(x).strip()}):
        rec: dict[str, Any] = {"instrument_name": inst}
        for tag, url in (("mainnet", "https://www.deribit.com/api/v2"), ("testnet", "https://test.deribit.com/api/v2")):
            try:
                rec[tag] = fetch_venue_orderbook_snapshot(url, inst)
            except Exception as exc:
                rec[tag] = {"error": type(exc).__name__}
        out.append(rec)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive-dir", default="")
    args = ap.parse_args(argv)
    from deribit_client import SYMBOL_MAP

    insts = [v["instrument"] for v in SYMBOL_MAP.values() if isinstance(v, dict) and v.get("instrument")]
    rows = collect_spread_snapshots(insts)
    path = append_weekly_spread_snapshot(rows, archive_dir=Path(args.archive_dir) if args.archive_dir else None)
    print(json.dumps({"ok": True, "instruments_captured": len(rows), "archive_path": str(path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
