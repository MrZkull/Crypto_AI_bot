"""X01_TESTNET_EXERCISE lane: high-coverage plumbing & chaos harness on Deribit Testnet.

Strictly isolated from F09 strategy evidence:
- Sub-account default: deribit_testnet_x01
- Order label prefix: x01_
- Never counted toward F09 forward strategy milestones.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import os
import random
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

def _build_readonly_gateway(account_id: str):
    from deribit_client import DeribitClient
    from gateway_factory import create_deribit_execution_gateway

    ro_id = os.getenv("DERIBIT_TESTNET_X01_CLIENT_ID") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID", "")
    ro_sec = os.getenv("DERIBIT_TESTNET_X01_CLIENT_SECRET") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET", "")
    if not (ro_id and ro_sec):
        return None, None
    client = DeribitClient(ro_id, ro_sec, testnet=True, auth_scope="trade:read account:read", allow_mutations=False)
    breaker = client._get_order_breaker() if hasattr(client, "_get_order_breaker") else None
    gateway = create_deribit_execution_gateway(
        breaker,
        account_id=account_id,
        owner_id=f"x01_run_{uuid.uuid4().hex[:10]}",
        close_ledger=True,
    )
    return client, gateway

X01_DEFAULT_UNIVERSE = (
    "BTC_USDC-PERPETUAL",
    "ETH_USDC-PERPETUAL",
    "SOL_USDC-PERPETUAL",
    "XRP_USDC-PERPETUAL",
    "DOGE_USDC-PERPETUAL",
    "AVAX_USDC-PERPETUAL",
)


def plan_x01_exercise_actions(
    *,
    seed: int,
    cycle_index: int,
    open_positions_count: int,
    max_concurrent: int = 6,
    max_orders_per_day: int = 24,
    orders_today: int = 0,
    max_order_notional_usdc: Decimal = Decimal("50"),
    universe: Sequence[str] = X01_DEFAULT_UNIVERSE,
    chaos_mode: str = "NONE",
) -> list[dict[str, Any]]:
    """Generate deterministic, capped exercise orders with randomized tight stops/TPs."""
    if chaos_mode not in {"NONE", "CRASH_AFTER_SUBMIT", "CRASH_AFTER_FILL_BEFORE_STOP", "TIMEOUT"}:
        raise ValueError(f"Unsupported X01 chaos_mode: {chaos_mode}")
    if open_positions_count >= int(max_concurrent) or orders_today >= int(max_orders_per_day):
        return []

    rng = random.Random(f"{int(seed)}:{int(cycle_index)}")
    inst = universe[int(cycle_index) % len(universe)]
    side = rng.choice(["BUY", "SELL"])
    stop_atr_mult = round(rng.uniform(0.3, 1.0), 3)
    tp_atr_mult = round(rng.uniform(0.5, 2.0), 3)
    action_type = rng.choice(["ENTRY_BRACKET", "ENTRY_BRACKET", "TIME_EXIT_OR_CANCEL"])
    label = f"x01_{cycle_index}_{uuid.uuid4().hex[:10]}"

    return [{
        "lane_id": "X01_TESTNET_EXERCISE",
        "label_prefix": "x01_",
        "client_order_id": label,
        "instrument_name": inst,
        "side": side,
        "action_type": action_type,
        "stop_atr_mult": stop_atr_mult,
        "tp_atr_mult": tp_atr_mult,
        "max_notional_usdc": str(max_order_notional_usdc),
        "chaos_mode": chaos_mode,
    }]



X01_SCENARIO_BUCKETS = (
    "stop_fill",
    "tp_fill",
    "trailing_edit",
    "partial_fill",
    "cancel_replace",
    "crash_after_submit",
    "crash_after_fill_before_stop",
    "timeout",
)


def summarize_x01_scenario_coverage(telemetry_path: Path) -> dict[str, Any]:
    counts = {k: 0 for k in X01_SCENARIO_BUCKETS}
    stop_breaches = {"unexplained_position": 0, "order_without_ledger": 0, "entry_without_verified_stop": 0}
    if telemetry_path.exists():
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            for ev in rec.get("scenarios_hit") or []:
                if ev in counts:
                    counts[ev] += 1
            for br in rec.get("stop_breaches") or []:
                if br in stop_breaches:
                    stop_breaches[br] += 1
    return {
        "counts": counts,
        "uncovered_scenarios": [k for k, v in counts.items() if v == 0],
        "stop_breaches": stop_breaches,
        "halt_required": any(v > 0 for v in stop_breaches.values()),
    }


def append_x01_telemetry(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "live-testnet"], default="dry-run")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--cycle-index", type=int, default=0)
    parser.add_argument("--chaos-mode", choices=["NONE", "CRASH_AFTER_SUBMIT", "CRASH_AFTER_FILL_BEFORE_STOP", "TIMEOUT"], default="NONE")
    parser.add_argument("--telemetry-file", default="artifacts/x01_exercise_telemetry.jsonl")
    args = parser.parse_args(argv)

    now = datetime.now(timezone.utc)
    account_id = os.getenv("X01_EXECUTION_ACCOUNT_ID", "deribit_testnet_x01")
    allow_live = args.mode == "live-testnet"

    planned = plan_x01_exercise_actions(
        seed=args.seed,
        cycle_index=args.cycle_index,
        open_positions_count=0,
        chaos_mode=args.chaos_mode,
    )

    result: dict[str, Any] = {
        "lane_id": "X01_TESTNET_EXERCISE",
        "account_id": account_id,
        "label_prefix": "x01_",
        "counts_toward_f09_strategy": False,
        "timestamp_utc": now.isoformat(),
        "mode": args.mode,
        "allow_live_orders": allow_live,
        "chaos_mode": args.chaos_mode,
        "planned_actions": planned,
        "status": "DRY_RUN_PLANNED" if not allow_live else "READY_FOR_SUBACCOUNT_CUTOVER",
    }

    if allow_live:
        x01_id = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_ID") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
        x01_sec = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_SECRET") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
        if not (x01_id and x01_sec):
            result["status"] = "HOLD_MISSING_X01_CREDENTIALS"
        else:
            try:
                from deribit_client import DeribitClient
                client = DeribitClient(x01_id, x01_sec, testnet=True, auth_scope="trade:read account:read", allow_mutations=False)
                positions = client.get_positions()
                result["testnet_positions_count"] = len(positions or [])
                result["credentials_present"] = True
                result["status"] = "LIVE_TESTNET_VERIFIED"
            except Exception as exc:
                result["credentials_present"] = True
                result["live_check_error"] = str(exc)
                result["status"] = "LIVE_TESTNET_CHECK_FAILED"

    result["scenario_coverage"] = summarize_x01_scenario_coverage(Path(args.telemetry_file))
    append_x01_telemetry(Path(args.telemetry_file), result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
