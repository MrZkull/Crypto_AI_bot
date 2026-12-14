"""Forced multi-run micro-size F09-path canary (Gate O-1 verification)."""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Sequence

from f09_run_contract import compute_exec_code_hash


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


def _execute_live_canary_phase(*, phase: str, instrument: str, run_tag: str) -> dict[str, Any]:
    """Execute one live Deribit Testnet canary phase using the fenced PostgreSQL gateway."""
    from deribit_client import DeribitClient, SYMBOL_MAP, validate_deribit_testnet_mutation_environment
    from deribit_execution_gateway import create_deribit_execution_gateway
    from execution_runtime import bind_durable_testnet_gateway

    inst_to_sym = {v["instrument"]: k for k, v in SYMBOL_MAP.items()}
    sym = inst_to_sym.get(instrument)
    if not sym:
        raise ValueError(f"Unsupported canary instrument: {instrument}")
    min_qty = float((SYMBOL_MAP.get(sym) or {}).get("min_qty", 10.0) or 10.0)

    side = "long" if phase.startswith("long") else "short"
    entry_side = "BUY" if side == "long" else "SELL"
    stop_side = "SELL" if side == "long" else "BUY"
    exec_hash = compute_exec_code_hash(".")

    creds = validate_deribit_testnet_mutation_environment()
    client = DeribitClient(
        creds.client_id,
        creds.client_secret,
        testnet=True,
        auth_scope="trade:read_write account:read",
        allow_mutations=True,
    )
    gateway = bind_durable_testnet_gateway(client)

    try:
        # Step 0: Run normal cycle-start reconcile first so any prior cycle residue is observed
        prior_rec = run_canary_reconcile_via_production_path(gateway, client, flat_recheck_delay_s=0.5)

        if phase == "reconcile":
            reconciled_now = run_canary_reconcile_via_production_path(gateway, client, flat_recheck_delay_s=0.5)
            pos_after = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument and abs(float(client.position_size_from_record(p))) > 1e-8]
            if not pos_after:
                gateway._cancel_resting_stops_for_flat_instrument(client, instrument)
            ord_after = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            rem_blockers = gateway.ledger.get_admission_blockers(
                exchange="DERIBIT", environment="testnet", account_id=gateway.account_id
            ) if hasattr(gateway.ledger, "get_admission_blockers") else gateway.ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=gateway.account_id
            )
            return {
                "phase": "reconcile",
                "instrument": instrument,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "reconciled": reconciled_now,
                "still_blocking": getattr(gateway, "last_reconcile_still_blocking", []),
                "skipped_errors": getattr(gateway, "last_reconcile_skipped_errors", []),
                "unresolved_count": len(rem_blockers),
                "exchange_positions": pos_after,
                "exchange_orders": ord_after,
            }

        if phase == "verify-post":
            unresolved_pre = gateway.ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=gateway.account_id
            )
            pos_chk = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument and abs(float(p.get("size") or 0.0)) > 1e-8]
            if not pos_chk and len(unresolved_pre) == 0:
                gateway._cancel_resting_stops_for_flat_instrument(client, instrument)
            pos1 = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            ord1 = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            time.sleep(0.5)
            pos2 = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            ord2 = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            unresolved = gateway.ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=gateway.account_id
            )
            return {
                "phase": phase,
                "instrument": instrument,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "breaker_state": client._get_order_breaker().state.value,
                "unresolved_count": len(unresolved),
                "exchange_positions_read_1": pos1,
                "exchange_positions_read_2": pos2,
                "exchange_orders_read_1": ord1,
                "exchange_orders_read_2": ord2,
                "reconcile_summary": prior_rec,
            }

        if phase in ("long-reconcile", "short-reconcile"):
            pos1 = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            ord1 = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            time.sleep(0.5)
            pos2 = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            ord2 = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            unresolved = gateway.ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=gateway.account_id
            )
            return {
                "phase": phase,
                "instrument": instrument,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "reconcile_results": prior_rec,
                "breaker_state": client._get_order_breaker().state.value,
                "unresolved_count": len(unresolved),
                "exchange_positions_read_1": pos1,
                "exchange_positions_read_2": pos2,
                "exchange_orders_read_1": ord1,
                "exchange_orders_read_2": ord2,
            }

        if phase == "oob-close":
            # Deterministic out-of-band operator close NOT recorded in the execution ledger
            pos_list = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            active_pos = next((p for p in pos_list if abs(float(p.get("size") or 0.0)) > 0), None)
            if not active_pos:
                raise RuntimeError(f"No open exchange position on {instrument} to close out-of-band")
            cur_dir = str(active_pos.get("direction") or "").lower()
            close_side = "SELL" if cur_dir == "buy" else "BUY"
            close_qty = abs(float(client.position_size_from_record(dict(active_pos))))
            close_qty = float(client.round_amount(sym, close_qty))
            # Use a separate client bound only to an ephemeral :memory: ledger so the shared Postgres ledger
            # does not record the close (reproducing an out-of-band operator flatten on the exchange).
            from execution_coordinator import ExecutionCoordinator
            from execution_storage import ExecutionLedger

            oob_client = DeribitClient(
                creds.client_id,
                creds.client_secret,
                testnet=True,
                auth_scope="trade:read_write account:read",
                allow_mutations=True,
            )
            ephemeral_ledger = ExecutionLedger(":memory:")
            ephemeral_fence = ephemeral_ledger.acquire_fenced_run_lease(
                "DERIBIT:TESTNET:oob_operator_sim", f"oob_{run_tag}", ttl_seconds=60.0
            )
            ephemeral_coord = ExecutionCoordinator(
                ephemeral_ledger,
                exchange="DERIBIT",
                environment="testnet",
                account_id="deribit_testnet_f09",
                breaker=oob_client._get_order_breaker(),
                writer_fence=ephemeral_fence,
            )
            ephemeral_gw = create_deribit_execution_gateway(
                ephemeral_ledger,
                oob_client._get_order_breaker(),
                account_id="deribit_testnet_f09",
                owner_id=f"oob_{run_tag}",
                lease_key="DERIBIT:TESTNET:oob_operator_sim",
                ttl_seconds=60.0,
            )
            ephemeral_gw.bind_exchange_client(oob_client)
            oob_client.bind_execution_gateway(ephemeral_gw)
            oob_label = f"f09f_oob_{sym.lower()}_{run_tag}"[:64]
            close_res = oob_client.place_reduce_only_market_order(
                sym, close_side, close_qty, client_label=oob_label
            )
            time.sleep(1.0)
            pos_after = [p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument]
            ord_after = [o for o in client.get_all_open_orders() if str(o.get("instrument_name") or "") == instrument]
            return {
                "phase": phase,
                "instrument": instrument,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "oob_close_label": oob_label,
                "oob_close_side": close_side,
                "oob_close_qty": close_qty,
                "oob_close_response": close_res,
                "exchange_positions_after": pos_after,
                "exchange_orders_after": ord_after,
            }

        # Entry / Kill-test phases: long-enter, short-enter, kill-before-stop, kill-after-stop
        entry_label = make_canary_label("entry", side, run_tag)
        stop_label = make_canary_label("stop", side, run_tag)
        qty = float(client.round_amount(sym, min_qty))

        entry_res = client.place_market_order(
            sym, entry_side, qty, reduce_only=False, client_label=entry_label
        )
        time.sleep(1.0)

        if phase == "kill-before-stop":
            print(json.dumps({
                "phase": phase,
                "instrument": instrument,
                "side": side,
                "entry_label": entry_label,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "simulated_crash": "BEFORE_STOP_PLACEMENT",
            }, indent=2), flush=True)
            os._exit(0)

        # Compute protective stop ~3% away from mark/fill price
        pos_now = next(
            (p for p in client.get_positions() if str(p.get("instrument_name") or "") == instrument),
            {},
        )
        ref_px = float(pos_now.get("average_price") or pos_now.get("mark_price") or 0.05)
        raw_stop_px = ref_px * (0.97 if entry_side == "BUY" else 1.03)
        stop_px = float(client.round_price(sym, raw_stop_px)) if hasattr(client, "round_price") else round(raw_stop_px, 5)

        stop_res = client.place_stop_loss(
            sym, stop_side, qty, stop_px, client_label=stop_label
        )
        stop_order = stop_res.get("order", stop_res) if isinstance(stop_res, Mapping) else {}
        stop_oid = str(stop_order.get("order_id") or "")

        live_signed = Decimal(str(qty)) if entry_side == "BUY" else -Decimal(str(qty))
        gateway.confirm_protection(
            entry_client_order_id=entry_label,
            stop_client_order_id=stop_label,
            protective_order_id=stop_oid,
            protected_quantity=Decimal(str(qty)),
            live_signed_position=live_signed,
        )

        if phase == "kill-after-stop":
            print(json.dumps({
                "phase": phase,
                "instrument": instrument,
                "side": side,
                "entry_label": entry_label,
                "stop_label": stop_label,
                "stop_order_id": stop_oid,
                "exec_code_hash": exec_hash,
                "counts_toward_f09_strategy": False,
                "simulated_crash": "AFTER_STOP_PLACEMENT",
            }, indent=2), flush=True)
            os._exit(0)

        return {
            "phase": phase,
            "instrument": instrument,
            "side": side,
            "quantity": qty,
            "entry_label": entry_label,
            "stop_label": stop_label,
            "stop_order_id": stop_oid,
            "stop_trigger_price": stop_px,
            "exec_code_hash": exec_hash,
            "counts_toward_f09_strategy": False,
            "entry_response": entry_res,
        }
    finally:
        try:
            gateway.close()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="F09 multi-run micro-size Gate O-1 canary.")
    parser.add_argument(
        "--phase",
        required=True,
        choices=[
            "long-enter",
            "long-reconcile",
            "short-enter",
            "short-reconcile",
            "oob-close",
            "kill-before-stop",
            "kill-after-stop",
            "verify-post",
    "reconcile",
        ],
    )
    parser.add_argument(
        "--instrument",
        default="DOGE_USDC-PERPETUAL",
        choices=["DOGE_USDC-PERPETUAL", "BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL"],
    )
    parser.add_argument("--spec-hash", default=os.getenv("F09_SPEC_HASH", ""))
    parser.add_argument("--run-tag", default=os.getenv("F09_CANARY_RUN_TAG", ""))
    parser.add_argument("--execute", action="store_true", help="Execute live Deribit Testnet canary phase.")
    parser.add_argument("--dry-plan", action="store_true", help="Print the phase execution plan without placing orders.")
    args = parser.parse_args()

    if not args.dry_plan:
        validate_canary_authorization(spec_hash=args.spec_hash)

    side = "long" if args.phase.startswith("long") else "short"
    tag = (args.run_tag or uuid.uuid4().hex[:8]).lower()

    if not args.execute or args.dry_plan:
        plan = {
            "phase": args.phase,
            "instrument": args.instrument,
            "side": side,
            "counts_toward_f09_strategy": False,
            "exec_code_hash": compute_exec_code_hash("."),
            "entry_label": make_canary_label("entry", side, tag),
            "stop_label": make_canary_label("stop", side, tag),
            "edit_label": make_canary_label("edit", side, tag),
            "requires_active_daily_baseline": True,
            "straddles_run_boundary": True,
        }
        print(json.dumps(plan, indent=2))
        return 0

    out = _execute_live_canary_phase(phase=args.phase, instrument=args.instrument, run_tag=tag)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
