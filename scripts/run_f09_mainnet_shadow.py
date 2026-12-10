"""Read-Only Mainnet Paper Shadow Runner for F09."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence


def build_shadow_record(
    *,
    candidates: Sequence[dict[str, Any]],
    symbol_decisions: Sequence[dict[str, Any]],
    now_ms: int | None = None,
) -> dict[str, Any]:
    ts_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    paper_fills = []
    for c in candidates:
        ref_px = float(c.get("reference_price") or 0.0)
        stop_px = float(c.get("stop_price") or 0.0)
        paper_fills.append({
            "symbol": c.get("symbol"),
            "instrument_name": c.get("instrument_name"),
            "side": c.get("side"),
            "paper_fill_price": ref_px,
            "paper_stop_price": stop_px,
            "stop_distance": abs(ref_px - stop_px),
            "estimated_slippage_bps": 0.0,
            "entry_delay_s": 0.0,
            "mode": "MAINNET_PAPER_SHADOW_READONLY",
        })
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_ms": ts_ms,
        "mode": "MAINNET_PAPER_SHADOW_READONLY",
        "mutations_allowed": False,
        "candidates_count": len(candidates),
        "decisions_count": len(symbol_decisions),
        "paper_fills": paper_fills,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append read-only F09 mainnet paper shadow snapshot")
    parser.add_argument("--out", default="artifacts/f09_mainnet_shadow.jsonl")
    args = parser.parse_args(argv)
    rec = build_shadow_record(candidates=[], symbol_decisions=[])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps(rec, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
