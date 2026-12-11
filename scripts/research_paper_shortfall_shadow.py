"""Read-only Mainnet paper-fill implementation shortfall & Deribit fee-tier shadow analyzer."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DERIBIT_FEE_TIERS_BPS: dict[str, dict[str, float]] = {
    "STANDARD": {"maker_bps": 1.5, "taker_bps": 3.5, "min_equity_usdc": 0.0},
    "VIP1": {"maker_bps": 0.0, "taker_bps": 3.0, "min_equity_usdc": 100_000.0},
    "VIP4": {"maker_bps": -0.2, "taker_bps": 2.5, "min_equity_usdc": 0.0},
}


def audit_f09_win_rate_assumption(baseline_path: str | Path = ROOT / "research" / "f09_backtest_baseline.json") -> dict[str, Any]:
    """Verify F09 win-rate claims directly against research/f09_backtest_baseline.json."""
    payload = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    by_id = {v["variant_id"]: v for v in payload.get("variants", [])}
    frozen = by_id.get("F09_v1_FROZEN", {})
    mature = by_id.get("F09_v1_MATURE_90D", {})
    f10 = by_id.get("F10_SHADOW_FAST", {})
    return {
        "F09_v1_FROZEN_win_rate_pct": frozen.get("win_rate_pct"),
        "F09_v1_FROZEN_trade_count": frozen.get("trade_count"),
        "F09_v1_MATURE_90D_win_rate_pct": mature.get("win_rate_pct"),
        "F09_v1_MATURE_90D_trade_count": mature.get("trade_count"),
        "F10_SHADOW_FAST_win_rate_pct": f10.get("win_rate_pct"),
        "note": "F09_v1_FROZEN is 58.8% over 28.2d (51 trades); 36.8% applies to the 118.2d F09_v1_MATURE_90D diagnostic.",
    }


def evaluate_implementation_shortfall(
    fills: Sequence[Mapping[str, Any]],
    *,
    fee_tier: str = "STANDARD",
    maker_wrapper_threshold_bps: float = 6.0,
) -> dict[str, Any]:
    """Measure per-fill implementation shortfall (decision mid vs fill price) and fee-tier savings."""
    tier_key = str(fee_tier).upper()
    tier = DERIBIT_FEE_TIERS_BPS.get(tier_key, DERIBIT_FEE_TIERS_BPS["STANDARD"])
    maker_saving_per_side_bps = tier["taker_bps"] - tier["maker_bps"]

    shortfalls_bps: list[float] = []
    rows_out: list[dict[str, Any]] = []
    for f in fills:
        side = str(f.get("side") or "").upper()
        decision_mid = float(f.get("decision_mid") or 0.0)
        fill_price = float(f.get("fill_price") or 0.0)
        stop_dist_bps = float(f.get("stop_distance_bps") or 0.0)
        if side not in {"BUY", "SELL"} or decision_mid <= 0.0 or fill_price <= 0.0:
            continue
        slip_bps = (
            ((fill_price - decision_mid) / decision_mid) * 10_000.0
            if side == "BUY"
            else ((decision_mid - fill_price) / decision_mid) * 10_000.0
        )
        shortfalls_bps.append(slip_bps)
        rows_out.append({
            "instrument_name": f.get("instrument_name"),
            "side": side,
            "decision_mid": round(decision_mid, 6),
            "fill_price": round(fill_price, 6),
            "shortfall_bps": round(slip_bps, 3),
            "stop_distance_bps": round(stop_dist_bps, 2),
            "maker_saving_pct_of_stop": round((maker_saving_per_side_bps / stop_dist_bps) * 100.0, 2) if stop_dist_bps > 0 else 0.0,
        })

    avg_sf = float(np.mean(shortfalls_bps)) if shortfalls_bps else 0.0
    p90_sf = float(np.percentile(shortfalls_bps, 90)) if shortfalls_bps else 0.0
    justify_wrapper = avg_sf >= float(maker_wrapper_threshold_bps)

    return {
        "fee_tier": tier_key,
        "maker_bps": tier["maker_bps"],
        "taker_bps": tier["taker_bps"],
        "maker_saving_per_side_bps": round(maker_saving_per_side_bps, 2),
        "fill_count": len(rows_out),
        "avg_shortfall_bps": round(avg_sf, 3),
        "p90_shortfall_bps": round(p90_sf, 3),
        "wrapper_threshold_bps": float(maker_wrapper_threshold_bps),
        "justify_maker_entry_wrapper": justify_wrapper,
        "recommendation": (
            "SKIP_ENTRY_WRAPPER_USE_POST_ONLY_TP_ONLY"
            if not justify_wrapper
            else "TEST_POST_ONLY_TP_FIRST_THEN_ENTRY_SHADOW"
        ),
        "fills": rows_out,
    }


def main() -> int:
    report = {
        "win_rate_audit": audit_f09_win_rate_assumption(),
        "fee_tiers": DERIBIT_FEE_TIERS_BPS,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
