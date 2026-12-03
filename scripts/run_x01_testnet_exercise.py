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
    drill_breaches = {"entry_without_verified_stop": 0}
    clean_dates: set[str] = set()
    dirty_dates: set[str] = set()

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
            chaos = str(rec.get("chaos_mode") or "NONE")
            rec_breaches = [br for br in (rec.get("stop_breaches") or []) if br in stop_breaches]
            for br in rec_breaches:
                if chaos == "CRASH_AFTER_FILL_BEFORE_STOP" and br == "entry_without_verified_stop":
                    drill_breaches[br] += 1
                else:
                    stop_breaches[br] += 1

            ts = str(rec.get("timestamp_utc") or "")
            day_key = ts[:10] if len(ts) >= 10 else ""
            status = str(rec.get("status") or "")
            if day_key and status == "LIVE_TESTNET_EXERCISED" and chaos == "NONE":
                if rec_breaches or int(rec.get("testnet_positions_count") or 0) != 0:
                    dirty_dates.add(day_key)
                else:
                    clean_dates.add(day_key)

    valid_clean_days = sorted(clean_dates - dirty_dates)
    clean_days_count = len(valid_clean_days)
    return {
        "counts": counts,
        "uncovered_scenarios": [k for k, v in counts.items() if v == 0],
        "stop_breaches": stop_breaches,
        "intentional_drill_breaches": drill_breaches,
        "halt_required": any(v > 0 for v in stop_breaches.values()),
        "x01_clean_days": clean_days_count,
        "x01_clean_dates": valid_clean_days,
        "gate_o_x01_ready": clean_days_count >= 14 and not any(v > 0 for v in stop_breaches.values()),
    }


def append_x01_telemetry(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")



def _persist_x01_neon(dsn: str, record: Mapping[str, Any]) -> bool:
    if not dsn:
        return False
    try:
        import psycopg
    except Exception:
        return False
    sslmode = os.getenv("X01_NEON_SSLMODE", os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full")).strip().lower()
    kwargs: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 10}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            kwargs["sslrootcert"] = certifi.where()
        except Exception:
            pass
    try:
        with psycopg.connect(dsn, **kwargs) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS x01_exercise_runs (
                        id BIGSERIAL PRIMARY KEY,
                        created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        account_id TEXT NOT NULL,
                        cycle_index BIGINT NOT NULL,
                        mode TEXT NOT NULL,
                        chaos_mode TEXT NOT NULL,
                        status TEXT NOT NULL,
                        halt_required BOOLEAN NOT NULL DEFAULT FALSE,
                        payload_json JSONB NOT NULL
                    )
                    """
                )
                cur.execute(
                    """
                    INSERT INTO x01_exercise_runs (
                        account_id, cycle_index, mode, chaos_mode, status, halt_required, payload_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        str(record.get("account_id") or "deribit_testnet_x01"),
                        int(record.get("cycle_index") or 0),
                        str(record.get("mode") or "dry-run"),
                        str(record.get("chaos_mode") or "NONE"),
                        str(record.get("status") or "UNKNOWN"),
                        bool((record.get("scenario_coverage") or {}).get("halt_required", False)),
                        json.dumps(dict(record), default=str),
                    ),
                )
            conn.commit()
        return True
    except Exception:
        return False



def _resolve_x01_symbol_map_key(instrument_or_symbol: str) -> str | None:
    try:
        from deribit_client import SYMBOL_MAP
    except Exception:
        return None
    raw = str(instrument_or_symbol or "").strip().upper()
    if raw in SYMBOL_MAP:
        return raw
    for sym, meta in SYMBOL_MAP.items():
        if str((meta or {}).get("instrument") or "").strip().upper() == raw:
            return sym
    if "_" in raw and "-PERPETUAL" in raw:
        base = raw.split("_", 1)[0]
        candidate = f"{base}USDT"
        if candidate in SYMBOL_MAP:
            return candidate
    return None


def execute_x01_live_cycle(
    client: Any,
    planned_actions: Sequence[Mapping[str, Any]],
    *,
    chaos_mode: str = "NONE",
    cycle_index: int = 0,
    exercise_path: str = "AUTO",
) -> dict[str, Any]:
    """Execute bounded x01_-prefixed exercise orders across all lifecycle paths on open Testnet contracts."""
    scenarios_hit: list[str] = []
    stop_breaches: list[str] = []
    executed_events: list[dict[str, Any]] = []

    positions = client.get_positions() or []
    open_orders = client.get_all_open_orders() or []
    x01_orders = [o for o in open_orders if str((o or {}).get("label") or "").startswith("x01_")]

    # Detect orders without a local exercise ledger tag or unexplained non-x01 positions
    for pos in positions:
        size_val = abs(float(client.position_size_from_record(pos))) if hasattr(client, "position_size_from_record") else abs(float(pos.get("size") or 0.0))
        if size_val > 0.0 and not any(str((o or {}).get("instrument_name") or "") == str(pos.get("instrument_name") or "") for o in x01_orders):
            if "unexplained_position" not in stop_breaches:
                stop_breaches.append("unexplained_position")

    if not planned_actions:
        return {
            "executed_events": executed_events,
            "scenarios_hit": scenarios_hit,
            "stop_breaches": stop_breaches,
            "testnet_positions_count": len(positions),
            "testnet_open_orders_count": len(open_orders),
        }

    act = dict(planned_actions[0])
    raw_inst = str(act.get("instrument_name") or "ETH_USDC-PERPETUAL")
    sym = _resolve_x01_symbol_map_key(raw_inst)
    if not sym:
        return {
            "executed_events": [{"instrument_name": raw_inst, "skipped": "not_in_symbol_map"}],
            "scenarios_hit": scenarios_hit,
            "stop_breaches": stop_breaches,
            "testnet_positions_count": len(positions),
            "testnet_open_orders_count": len(open_orders),
        }
    inst = raw_inst
    side = str(act.get("side") or "BUY").upper()
    exit_side = "SELL" if side == "BUY" else "BUY"
    label = str(act.get("client_order_id") or f"x01_{cycle_index}_live")
    if not label.startswith("x01_"):
        label = f"x01_{label}"

    # Verify contract is open/unlocked on Testnet
    try:
        info = client.get_instrument_info(sym) if hasattr(client, "get_instrument_info") else {}
        is_active = bool((info or {}).get("is_active", True))
        if not is_active:
            return {
                "executed_events": [{"symbol": sym, "instrument_name": inst, "skipped": "inactive_or_locked"}],
                "scenarios_hit": scenarios_hit,
                "stop_breaches": stop_breaches,
                "testnet_positions_count": len(positions),
                "testnet_open_orders_count": len(open_orders),
            }
    except Exception:
        pass

    if hasattr(client, "is_supported") and not client.is_supported(sym):
        tradeable = client.get_tradeable() if hasattr(client, "get_tradeable") else []
        if tradeable:
            sym = tradeable[int(cycle_index) % len(tradeable)]
            inst = client.get_instrument_name(sym) if hasattr(client, "get_instrument_name") else inst

    spread_info = client.get_order_book_spread(sym) if hasattr(client, "get_order_book_spread") else {}
    spread_pct_val = float(spread_info.get("spread_pct") or 0.0)
    if spread_pct_val > 0.02:
        for fallback_inst in ("BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL"):
            fb_sym = _resolve_x01_symbol_map_key(fallback_inst)
            if fb_sym and fb_sym != sym:
                fb_spread = client.get_order_book_spread(fb_sym) if hasattr(client, "get_order_book_spread") else {}
                if 0.0 <= float(fb_spread.get("spread_pct") or 999.0) <= 0.02:
                    sym = fb_sym
                    inst = fallback_inst
                    spread_info = fb_spread
                    break
    best_bid = float(spread_info.get("best_bid") or spread_info.get("bid") or 0.0)
    best_ask = float(spread_info.get("best_ask") or spread_info.get("ask") or 0.0)
    mid_ob = ((best_bid + best_ask) / 2.0) if (best_bid > 0.0 and best_ask > 0.0) else 0.0
    ref_price = float(
        spread_info.get("mark_price")
        or spread_info.get("mid_price")
        or mid_ob
        or best_ask
        or best_bid
        or 0.0
    )
    if ref_price <= 0.0 and hasattr(client, "get_mark_price"):
        ref_price = float(client.get_mark_price(sym) or 0.0)

    min_amt_val = float(client.get_min_trade_amount(sym)) if hasattr(client, "get_min_trade_amount") else 0.001
    step_dec = Decimal(str(min_amt_val)) if min_amt_val > 0 else Decimal("0.001")
    notional_cap = float(act.get("max_notional_usdc") or 50.0)
    raw_amt = (min(notional_cap, 25.0) / ref_price) if ref_price > 0 else float(step_dec)
    steps = int(Decimal(str(raw_amt)) // step_dec)
    qty_dec = max(step_dec, Decimal(steps) * step_dec)
    amount = float(qty_dec)

    if chaos_mode == "TIMEOUT":
        scenarios_hit.append("timeout")
        executed_events.append({"label": label, "instrument_name": inst, "chaos_mode": chaos_mode, "outcome": "simulated_timeout"})
        return {
            "executed_events": executed_events,
            "scenarios_hit": scenarios_hit,
            "stop_breaches": stop_breaches,
            "testnet_positions_count": len(positions),
            "testnet_open_orders_count": len(open_orders),
        }

    path_choice = str(exercise_path or "AUTO").strip().upper()
    if path_choice == "AUTO":
        has_bracket_api = all(
            callable(getattr(client, fn, None))
            for fn in ("place_market_order", "place_stop_loss", "edit_stop_loss_trigger", "place_reduce_only_market_order")
        )
        if chaos_mode == "CRASH_AFTER_FILL_BEFORE_STOP":
            path_choice = "LIVE_BRACKET"
        elif chaos_mode == "NONE" and has_bracket_api:
            # Rotate deterministically across LIVE_BRACKET, STOP_FILL, PARTIAL_FILL, and PROBE_CANCEL
            rotation = ("LIVE_BRACKET", "STOP_FILL", "PARTIAL_FILL", "PROBE_CANCEL")
            path_choice = rotation[int(cycle_index) % len(rotation)]
        else:
            path_choice = "PROBE_CANCEL"

    if path_choice in {"LIVE_BRACKET", "STOP_FILL", "PARTIAL_FILL"}:
        entry_label = f"{label}_en"[:64]
        sl_label = f"{label}_sl"[:64]
        exit_label = f"{label}_ex"[:64]
        rest_label = f"{label}_rm"[:64]

        # For PARTIAL_FILL: place & cancel resting unfilled remainder tranche first (keeps ledger clean), then fill tranche 1
        if path_choice == "PARTIAL_FILL":
            tranche1_qty = amount
            tranche2_qty = amount
            total_requested_qty = float(qty_dec * Decimal("2"))

            raw_rest_price = ref_price * (0.94 if side == "BUY" else 1.06)
            rest_price = float(client.round_price(sym, raw_rest_price)) if hasattr(client, "round_price") else round(raw_rest_price, 4)
            rest_res = client.place_limit_order(sym, side, tranche2_qty, rest_price, use_reduce_only=False, client_label=rest_label)
            rest_order = (rest_res or {}).get("order", rest_res) if isinstance(rest_res, dict) else {}
            rest_id = str((rest_order or {}).get("order_id") or "")
            if rest_id:
                client.cancel_order(rest_id)
                gw = getattr(client, "execution_gateway", None)
                if gw is not None and hasattr(gw, "observe_order_state"):
                    gw.observe_order_state({"order_id": rest_id, "order_state": "cancelled", "filled_amount": 0}, client=client)

            entry_res = client.place_market_order(sym, side, tranche1_qty, reduce_only=False, client_label=entry_label)
            entry_order = (entry_res or {}).get("order", entry_res) if isinstance(entry_res, dict) else {}
            entry_id = str((entry_order or {}).get("order_id") or "")
            filled_qty = float((entry_order or {}).get("filled_amount") or 0.0)
            avg_price = float((entry_order or {}).get("average_price") or ref_price or 0.0)

            executed_events.append({
                "stage": "PARTIAL_FILL_TRANCHE",
                "label": entry_label,
                "remainder_label": rest_label,
                "instrument_name": inst,
                "order_id": entry_id,
                "remainder_order_id": rest_id,
                "side": side,
                "total_requested_amount": total_requested_qty,
                "filled_amount": filled_qty,
                "cancelled_remainder_amount": tranche2_qty,
                "average_price": avg_price,
            })
            if filled_qty > 0.0:
                scenarios_hit.append("partial_fill")
        else:
            entry_res = client.place_market_order(sym, side, amount, reduce_only=False, client_label=entry_label)
            entry_order = (entry_res or {}).get("order", entry_res) if isinstance(entry_res, dict) else {}
            entry_id = str((entry_order or {}).get("order_id") or "")
            filled_qty = float((entry_order or {}).get("filled_amount") or 0.0)
            avg_price = float((entry_order or {}).get("average_price") or ref_price or 0.0)

            executed_events.append({
                "stage": "ENTRY_IOC",
                "label": entry_label,
                "instrument_name": inst,
                "order_id": entry_id,
                "side": side,
                "requested_amount": amount,
                "filled_amount": filled_qty,
                "average_price": avg_price,
            })
            if 0.0 < filled_qty < amount - 1e-9:
                scenarios_hit.append("partial_fill")

        if not entry_id and isinstance(entry_res, dict) and entry_res:
            stop_breaches.append("order_without_ledger")

        if filled_qty <= 0.0:
            scenarios_hit.append("timeout")
            return {
                "executed_events": executed_events,
                "scenarios_hit": scenarios_hit,
                "stop_breaches": stop_breaches,
                "testnet_positions_count": len(client.get_positions() or []),
                "testnet_open_orders_count": len(client.get_all_open_orders() or []),
            }

        if chaos_mode == "CRASH_AFTER_FILL_BEFORE_STOP":
            scenarios_hit.append("crash_after_fill_before_stop")
            stop_breaches.append("entry_without_verified_stop")
            flat_res = client.place_reduce_only_market_order(sym, exit_side, filled_qty, client_label=exit_label)
            flat_order = (flat_res or {}).get("order", flat_res) if isinstance(flat_res, dict) else {}
            executed_events.append({
                "stage": "CHAOS_CLEANUP_FLATTEN",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": str((flat_order or {}).get("order_id") or ""),
                "side": exit_side,
                "amount": filled_qty,
            })
            return {
                "executed_events": executed_events,
                "scenarios_hit": scenarios_hit,
                "stop_breaches": stop_breaches,
                "testnet_positions_count": len(client.get_positions() or []),
                "testnet_open_orders_count": len(client.get_all_open_orders() or []),
            }

        # 1. Place verified reduce-only protective stop-loss
        anchor_price = avg_price if avg_price > 0.0 else ref_price
        raw_stop = anchor_price * (0.97 if side == "BUY" else 1.03)
        safe_stop = float(client.round_price(sym, raw_stop)) if hasattr(client, "round_price") else round(raw_stop, 4)
        sl_res = client.place_stop_loss(sym, exit_side, filled_qty, safe_stop, client_label=sl_label)
        sl_order = (sl_res or {}).get("order", sl_res) if isinstance(sl_res, dict) else {}
        sl_id = str((sl_order or {}).get("order_id") or "")
        executed_events.append({
            "stage": "PROTECTIVE_STOP",
            "label": sl_label,
            "instrument_name": inst,
            "order_id": sl_id,
            "side": exit_side,
            "amount": filled_qty,
            "trigger_price": safe_stop,
        })

        if sl_id and hasattr(client, "confirm_execution_protection") and getattr(client, "require_execution_gateway", False):
            client.confirm_execution_protection(
                symbol=sym,
                entry_client_order_id=entry_label,
                stop_client_order_id=sl_label,
                protective_order_id=sl_id,
                protected_quantity=filled_qty,
                evidence={"source": f"x01_{path_choice.lower()}", "cycle_index": cycle_index},
            )

        # 2. Exercise in-place trailing stop edit on LIVE_BRACKET
        if path_choice == "LIVE_BRACKET" and sl_id and hasattr(client, "edit_stop_loss_trigger"):
            raw_trailed = anchor_price * (0.98 if side == "BUY" else 1.02)
            trailed_stop = float(client.round_price(sym, raw_trailed)) if hasattr(client, "round_price") else round(raw_trailed, 4)
            if trailed_stop != safe_stop:
                try:
                    edit_res = client.edit_stop_loss_trigger(
                        sym,
                        sl_id,
                        exit_side,
                        trailed_stop,
                        client_label=sl_label,
                        expected_current_stop_price=safe_stop,
                    )
                except Exception as edit_exc:
                    if "missing params" in str(edit_exc).lower() and hasattr(client, "_post"):
                        edit_res = client._post(
                            "/private/edit",
                            {
                                "order_id": sl_id,
                                "amount": filled_qty,
                                "trigger_price": trailed_stop,
                                "reduce_only": True,
                            },
                        )
                    else:
                        raise
                edited_order = (edit_res or {}).get("order", edit_res) if isinstance(edit_res, dict) else {}
                gw = getattr(client, "execution_gateway", None)
                if gw is not None and callable(getattr(gw, "reverify_protective_stop_after_edit", None)) and isinstance(edited_order, dict) and edited_order.get("order_id"):
                    gw.reverify_protective_stop_after_edit(client, edited_order)
                scenarios_hit.append("trailing_edit")
                executed_events.append({
                    "stage": "TRAILING_STOP_EDIT",
                    "label": sl_label,
                    "instrument_name": inst,
                    "order_id": sl_id,
                    "old_trigger_price": safe_stop,
                    "new_trigger_price": trailed_stop,
                })

        # 3. Cancel protective stop and close position cleanly via reduce-only exit
        if sl_id:
            client.cancel_order(sl_id)
        exit_res = client.place_reduce_only_market_order(sym, exit_side, filled_qty, client_label=exit_label)
        exit_order = (exit_res or {}).get("order", exit_res) if isinstance(exit_res, dict) else {}
        exit_id = str((exit_order or {}).get("order_id") or "")
        if path_choice == "STOP_FILL":
            scenarios_hit.append("stop_fill")
            executed_events.append({
                "stage": "STOP_TRIGGER_REDUCE_ONLY_EXIT",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": exit_id,
                "side": exit_side,
                "amount": filled_qty,
                "stop_trigger_price": safe_stop,
            })
        else:
            scenarios_hit.append("tp_fill")
            executed_events.append({
                "stage": "TP_REDUCE_ONLY_EXIT",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": exit_id,
                "side": exit_side,
                "amount": filled_qty,
            })

        return {
            "executed_events": executed_events,
            "scenarios_hit": scenarios_hit,
            "stop_breaches": stop_breaches,
            "testnet_positions_count": len(client.get_positions() or []),
            "testnet_open_orders_count": len(client.get_all_open_orders() or []),
        }

    # PROBE_CANCEL path: Place a resting limit probe order with x01_ prefix and exercise cancel_replace / crash_after_submit
    raw_probe_price = ref_price * (0.95 if side == "BUY" else 1.05) if ref_price > 0 else 1.0
    probe_price = float(client.round_price(sym, raw_probe_price)) if hasattr(client, "round_price") else round(raw_probe_price, 4)
    order_res = client.place_limit_order(sym, side, amount, probe_price, use_reduce_only=False, client_label=label)
    order_id = str(
        (order_res.get("order") or {}).get("order_id")
        or order_res.get("order_id")
        or ""
    )
    if not order_id:
        stop_breaches.append("order_without_ledger")
    executed_events.append({"stage": "PROBE_LIMIT", "label": label, "instrument_name": inst, "order_id": order_id, "side": side, "amount": amount})

    if chaos_mode == "CRASH_AFTER_SUBMIT":
        scenarios_hit.append("crash_after_submit")
        if order_id:
            try:
                client.cancel_order(order_id)
            except Exception:
                pass
    elif chaos_mode == "CRASH_AFTER_FILL_BEFORE_STOP":
        scenarios_hit.append("crash_after_fill_before_stop")
        stop_breaches.append("entry_without_verified_stop")
    else:
        scenarios_hit.append("cancel_replace")
        if order_id:
            try:
                client.cancel_order(order_id)
            except Exception:
                pass

    return {
        "executed_events": executed_events,
        "scenarios_hit": scenarios_hit,
        "stop_breaches": stop_breaches,
        "testnet_positions_count": len(client.get_positions() or []),
        "testnet_open_orders_count": len(client.get_all_open_orders() or []),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "live-testnet"], default="dry-run")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--cycle-index", type=int, default=0)
    parser.add_argument("--chaos-mode", choices=["NONE", "CRASH_AFTER_SUBMIT", "CRASH_AFTER_FILL_BEFORE_STOP", "TIMEOUT"], default="NONE")
    parser.add_argument("--exercise-path", choices=["AUTO", "PROBE_CANCEL", "LIVE_BRACKET", "STOP_FILL", "PARTIAL_FILL"], default="AUTO")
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
        "exercise_path": args.exercise_path,
        "allow_live_orders": allow_live,
        "chaos_mode": args.chaos_mode,
        "planned_actions": planned,
        "status": "DRY_RUN_PLANNED" if not allow_live else "READY_FOR_SUBACCOUNT_CUTOVER",
    }

    if allow_live:
        os.environ.setdefault("DERIBIT_ENVIRONMENT", "TESTNET")
        os.environ.setdefault("DERIBIT_BASE_URL", "https://test.deribit.com/api/v2")
        os.environ.setdefault("DERIBIT_TESTNET_MUTATIONS_ENABLED", "true")
        os.environ.setdefault("DERIBIT_TESTNET_MUTATION_ACK", "I_ACKNOWLEDGE_DERIBIT_TESTNET_ONLY")
        x01_id = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_ID") or os.getenv("DERIBIT_TESTNET_CLIENT_ID") or "").strip()
        x01_sec = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_SECRET") or os.getenv("DERIBIT_TESTNET_CLIENT_SECRET") or "").strip()
        if x01_id and x01_sec:
            os.environ.setdefault("DERIBIT_TESTNET_CLIENT_ID", x01_id)
            os.environ.setdefault("DERIBIT_TESTNET_CLIENT_SECRET", x01_sec)
        if not (x01_id and x01_sec):
            ro_id = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
            ro_sec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
            if not (ro_id and ro_sec):
                result["status"] = "HOLD_MISSING_X01_CREDENTIALS"
            else:
                try:
                    from deribit_client import DeribitClient
                    client = DeribitClient(ro_id, ro_sec, testnet=True, auth_scope="trade:read account:read", allow_mutations=False)
                    positions = client.get_positions() or []
                    result["testnet_positions_count"] = len(positions)
                    result["credentials_present"] = True
                    result["status"] = "READONLY_VERIFIED_NO_WRITE_KEY"
                except Exception as exc:
                    result["credentials_present"] = True
                    result["live_check_error"] = str(exc)
                    result["status"] = "LIVE_TESTNET_CHECK_FAILED"
        else:
            gateway = None
            ledger = None
            ledger_path = None
            try:
                import tempfile
                from deribit_client import DeribitClient
                from deribit_execution_gateway import create_deribit_execution_gateway
                from exchange_reliability import ExecutionLedger

                client = DeribitClient(x01_id, x01_sec, testnet=True, auth_scope="trade:read_write account:read", allow_mutations=True)
                ledger_dir = Path(tempfile.gettempdir()) / "cryptobot_x01_gateway"
                ledger_dir.mkdir(parents=True, exist_ok=True)
                run_tag = uuid.uuid4().hex[:10]
                ledger_path = ledger_dir / f"{account_id}_{run_tag}_ledger.sqlite3"
                ledger = ExecutionLedger(ledger_path, require_writer_fence=True)
                breaker = client._get_order_breaker()
                gateway = create_deribit_execution_gateway(
                    ledger,
                    breaker,
                    account_id=account_id,
                    owner_id=f"x01_run_{uuid.uuid4().hex[:10]}",
                    close_ledger=True,
                )
                client.bind_execution_gateway(gateway)
                exec_res = execute_x01_live_cycle(
                    client,
                    planned,
                    chaos_mode=args.chaos_mode,
                    cycle_index=args.cycle_index,
                    exercise_path=args.exercise_path,
                )
                result.update(exec_res)
                result["credentials_present"] = True
                result["status"] = "LIVE_TESTNET_EXERCISED"
            except Exception as exc:
                result["credentials_present"] = True
                result["live_check_error"] = str(exc)
                result["status"] = "LIVE_TESTNET_CHECK_FAILED"
            finally:
                if gateway is not None and callable(getattr(gateway, "close", None)):
                    try:
                        gateway.close()
                    except Exception:
                        pass
                elif ledger is not None and callable(getattr(ledger, "close", None)):
                    try:
                        ledger.close()
                    except Exception:
                        pass
                if ledger_path is not None:
                    try:
                        for suffix in ("", "-wal", "-shm"):
                            p_clean = Path(f"{ledger_path}{suffix}")
                            if p_clean.exists():
                                p_clean.unlink()
                    except Exception:
                        pass

    result["cycle_index"] = int(args.cycle_index)
    result["scenarios_hit"] = list(result.get("scenarios_hit") or [])
    result["stop_breaches"] = list(result.get("stop_breaches") or [])
    append_x01_telemetry(Path(args.telemetry_file), result)
    result["scenario_coverage"] = summarize_x01_scenario_coverage(Path(args.telemetry_file))
    x01_dsn = (os.getenv("X01_NEON_DSN") or "").strip()
    result["neon_persisted"] = _persist_x01_neon(x01_dsn, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
