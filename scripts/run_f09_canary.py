"""Forced multi-run micro-size F09-path canary (Gate O-1 verification)."""
from __future__ import annotations

import argparse
import json
import os
import uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


ALLOWED_GATEWAY_PREFIXES = ("f09_", "f09e_", "f09s_", "f09f_")
APPROVED_CANARY_SPEC_HASHES = frozenset({
    "9916bc32cd08ccfa90a4f4ddbc2d1be0243dd9992f4505add7be6907590bf2ad",
})


def validate_canary_authorization(
    *,
    env: Mapping[str, str] | None = None,
    spec_hash: str,
    allowlisted_hashes: Sequence[str] = tuple(APPROVED_CANARY_SPEC_HASHES),
) -> None:
    """Enforce that canary execution can only run via manual workflow_dispatch on testnet with an approved spec_hash."""
    src = env if env is not None else os.environ
    if str(src.get("DERIBIT_ENVIRONMENT") or "").strip().lower() != "testnet":
        raise PermissionError("Canary is strictly forbidden outside DERIBIT_ENVIRONMENT=testnet")
    if str(src.get("GITHUB_EVENT_NAME") or "").strip() != "workflow_dispatch":
        raise PermissionError("Canary phases require manual GITHUB_EVENT_NAME=workflow_dispatch")
    if str(src.get("F09_CANARY_WORKFLOW_INPUT") or "").strip().lower() != "true":
        raise PermissionError("Canary requires explicit F09_CANARY_WORKFLOW_INPUT=true")
    if not spec_hash or spec_hash not in allowlisted_hashes:
        raise PermissionError(f"Spec hash {spec_hash!r} is not in allow-listed canary hashes")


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


def build_canary_candidate(
    *,
    instrument: str,
    side: str,
    mark_price: float,
    atr: float,
    min_lot_size: float,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Build a synthetic candidate routed through the real F09 entry/sizing path with minimum-lot override."""
    side_u = side.upper()
    if side_u not in ("LONG", "SHORT"):
        raise ValueError("side must be LONG or SHORT")
    symbol = instrument.split("_")[0] + "USDT"
    return {
        "symbol": symbol,
        "instrument_name": instrument,
        "direction": side_u,
        "mainnet_close": float(mark_price),
        "atr": float(atr),
        "quantity_override": float(min_lot_size),
        "is_canary": True,
        "counts_toward_f09_strategy": False,
        "entry_label": make_canary_label("entry", side_u.lower(), run_tag),
        "stop_label": make_canary_label("stop", side_u.lower(), run_tag),
        "edit_label": make_canary_label("edit", side_u.lower(), run_tag),
    }


def filter_strategy_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Exclude canary-labeled or counts_toward_f09_strategy=False records from strategy/SPRT/CUSUM metrics."""
    out: list[Mapping[str, Any]] = []
    for rec in records:
        if rec.get("counts_toward_f09_strategy") is False or rec.get("is_canary") is True:
            continue
        cid = str(rec.get("client_order_id") or rec.get("label") or "").lower()
        if "_canary_" in cid:
            continue
        out.append(rec)
    return out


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




def run_canary_reconcile_via_production_path(gateway: Any, client: Any, *, flat_recheck_delay_s: float = 0.5) -> Any:
    """Route canary reconcile through the exact production cycle-start reconcile method."""
    return gateway.reconcile_unresolved_intents(client, lane="F09", flat_recheck_delay_s=flat_recheck_delay_s)




def evaluate_canary_stop_outcome(
    *,
    scenario: str,
    stop_triggered: bool,
    reconciled_state: str,
    post_invariants_passed: bool,
) -> dict[str, Any]:
    """Classify canary result; an untriggered native stop within the window is INCONCLUSIVE, never PASS."""
    if scenario == "native_stop_trigger" and not stop_triggered:
        return {
            "outcome": "INCONCLUSIVE",
            "scenario_triggered": "none",
            "reason": "native_stop_did_not_trigger_within_window",
        }
    if not post_invariants_passed or reconciled_state not in ("FLAT_VERIFIED", "FLAT_UNEXPLAINED"):
        return {
            "outcome": "FAIL",
            "scenario_triggered": scenario,
            "reason": f"reconciled_state={reconciled_state},post_invariants_passed={post_invariants_passed}",
        }
    return {
        "outcome": "PASS",
        "scenario_triggered": scenario,
        "reconciled_state": reconciled_state,
    }


def build_oob_operator_close_plan(*, instrument: str, entry_side: str, quantity: float) -> dict[str, Any]:
    """Deterministic out-of-band reduce-only market close not recorded in the ledger (operator-action shape)."""
    close_side = "SELL" if entry_side.upper() == "LONG" else "BUY"
    return {
        "scenario": "out_of_band_close",
        "instrument_name": instrument,
        "side": close_side,
        "quantity": float(quantity),
        "reduce_only": True,
        "record_in_ledger": False,
        "expected_next_run_states": ["FLAT_VERIFIED", "FLAT_UNEXPLAINED"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="F09 multi-run micro-size Gate O-1 canary.")
    parser.add_argument(
        "--phase",
        required=True,
        choices=["long-enter", "long-reconcile", "short-enter", "short-reconcile"],
    )
    parser.add_argument("--instrument", default="DOGE_USDC-PERPETUAL", choices=["DOGE_USDC-PERPETUAL", "BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL"])
    parser.add_argument("--spec-hash", default=os.getenv("F09_SPEC_HASH", ""))
    parser.add_argument("--dry-plan", action="store_true", help="Print the phase execution plan without placing orders.")
    args = parser.parse_args()

    if not args.dry_plan:
        validate_canary_authorization(spec_hash=args.spec_hash)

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
