"""Forced multi-run micro-size F09-path canary (Gate O-1 verification)."""
from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


ALLOWED_GATEWAY_PREFIXES = ("f09_", "f09e_", "f09s_", "f09f_")


def make_canary_label(kind: str, side: str, run_tag: str | None = None) -> str:
    """Build a gateway-compliant canary label excluded from strategy statistics."""
    prefix_map = {"entry": "f09e_", "stop": "f09s_", "edit": "f09f_", "base": "f09_"}
    if kind not in prefix_map:
        raise ValueError(f"Unsupported canary label kind: {kind}")
    side_tok = side.lower()
    if side_tok not in ("long", "short"):
        raise ValueError(f"Unsupported canary side: {side}")
    tag = (run_tag or uuid.uuid4().hex[:8]).lower()
    label = f"{prefix_map[kind]}canary_{side_tok}_{tag}"
    assert label.startswith(ALLOWED_GATEWAY_PREFIXES)
    return label


@dataclass(frozen=True)
class CanaryStepRecord:
    step: str
    status: str
    detail: dict[str, Any]


def verify_post_canary_invariants(
    *,
    ledger_parent: Mapping[str, Any],
    exchange_positions_read_1: Sequence[Mapping[str, Any]],
    exchange_positions_read_2: Sequence[Mapping[str, Any]],
    exchange_orders_read_1: Sequence[Mapping[str, Any]],
    exchange_orders_read_2: Sequence[Mapping[str, Any]],
    breaker_state: str,
    counts_toward_f09_strategy: bool,
) -> dict[str, Any]:
    """Assert all Gate O-1 canary post-conditions across two independent exchange reads."""
    failures: list[str] = []
    if counts_toward_f09_strategy:
        failures.append("CANARY_MUST_NOT_COUNT_TOWARD_STRATEGY")
    if str(ledger_parent.get("state") or "") != "FLAT_VERIFIED":
        failures.append(f"PARENT_NOT_FLAT_VERIFIED:{ledger_parent.get('state')}")
    pstate = str(ledger_parent.get("protection_state") or "")
    if pstate in ("UNPROTECTED", "FLAT_UNEXPLAINED"):
        failures.append(f"FORBIDDEN_PROTECTION_STATE:{pstate}")

    open_pos_1 = [p for p in exchange_positions_read_1 if abs(float(p.get("size") or 0.0)) > 1e-8]
    open_pos_2 = [p for p in exchange_positions_read_2 if abs(float(p.get("size") or 0.0)) > 1e-8]
    if open_pos_1 or open_pos_2:
        failures.append(f"NON_ZERO_EXCHANGE_POSITIONS:read1={len(open_pos_1)},read2={len(open_pos_2)}")
    if list(exchange_orders_read_1) or list(exchange_orders_read_2):
        failures.append(
            f"NON_ZERO_EXCHANGE_ORDERS:read1={len(list(exchange_orders_read_1))},read2={len(list(exchange_orders_read_2))}"
        )
    if breaker_state != "CLOSED":
        failures.append(f"BREAKER_NOT_CLOSED:{breaker_state}")

    return {"passed": not failures, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description="F09 multi-run micro-size Gate O-1 canary.")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["long-enter", "long-reconcile", "short-enter", "short-reconcile"],
    )
    parser.add_argument("--instrument", default="ETH_USDC-PERPETUAL", choices=["BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL"])
    parser.add_argument("--dry-plan", action="store_true", help="Print the phase execution plan without placing orders.")
    args = parser.parse_args()

    side = "long" if args.phase.startswith("long") else "short"
    plan = {
        "phase": args.phase,
        "instrument": args.instrument,
        "side": side,
        "counts_toward_f09_strategy": False,
        "entry_label": make_canary_label("entry", side),
        "stop_label": make_canary_label("stop", side),
        "edit_label": make_canary_label("edit", side),
        "requires_active_daily_baseline": True,
        "straddles_run_boundary": True,
    }
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
