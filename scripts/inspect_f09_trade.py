#!/usr/bin/env python3
"""Read-only forensic inspector for an F09 live trade across Neon Postgres and Deribit Testnet.

Zero mutations. Prompts masked for secrets when env vars are unset.
Checks:
  1. Parent `order_intents` row (state, protection_state, required/protected qty, payload).
  2. Linked stop child(ren) (`execution_protection_links`) and exit rows (`execution_exit_links`).
  3. Complete `order_events` history for parent and every linked child.
  4. Deribit Testnet read-only order state & trades by order ID and by instrument/label.
  5. Whether the trade appears in Gate E (`f09_forward_cycles.payload_json`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from postgres_execution_ledger import PostgresExecutionLedger
from scripts.operator_resolve import (
    ReadOnlyDeribitAuditor,
    _apply_doh_hostaddr_if_needed,
    _prompt_masked,
    _sanitize_dsn,
)


def _fetch_deribit_forensics(
    auditor: ReadOnlyDeribitAuditor,
    *,
    instrument_id: str,
    order_ids: list[str],
    entry_created_ts: float,
    label_prefix: str = "f09",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "open_positions": [
            p for p in auditor.get_positions()
            if str(p.get("instrument_name") or "") == instrument_id and abs(float(p.get("size") or 0.0)) > 0
        ],
        "open_orders": [
            o for o in auditor.get_open_orders()
            if str(o.get("instrument_name") or "") == instrument_id
        ],
        "orders_by_id": {},
        "trades_by_order_id": {},
        "instrument_trades_since_entry": [],
    }
    for oid in dict.fromkeys(x for x in order_ids if x):
        out["orders_by_id"][oid] = auditor.get_order_state(oid)
        recent = auditor.get_trades_by_order(oid, historical=False)
        hist = auditor.get_trades_by_order(oid, historical=True)
        out["trades_by_order_id"][oid] = {"recent": recent, "historical": hist}

    start_ms = max(0, int((entry_created_ts - 3600.0) * 1000.0))
    for hist_flag in (False, True):
        res = auditor._rpc(
            "private/get_user_trades_by_instrument_and_time",
            {
                "instrument_name": instrument_id,
                "start_timestamp": start_ms,
                "count": 100,
                "historical": hist_flag,
            },
        )
        trades = res.get("trades") if isinstance(res, dict) else (res if isinstance(res, list) else [])
        for tr in trades or []:
            if not isinstance(tr, dict):
                continue
            lbl = str(tr.get("label") or "")
            if (
                str(tr.get("order_id") or "") in order_ids
                or lbl.lower().startswith(label_prefix.lower())
                or True  # Keep all trades on this instrument after entry so re-issued stop IDs are never missed
            ):
                out["instrument_trades_since_entry"].append({
                    "historical": hist_flag,
                    "trade_id": tr.get("trade_id"),
                    "order_id": tr.get("order_id"),
                    "label": lbl,
                    "direction": tr.get("direction"),
                    "amount": tr.get("amount"),
                    "price": tr.get("price"),
                    "fee": tr.get("fee"),
                    "fee_currency": tr.get("fee_currency"),
                    "order_type": tr.get("order_type"),
                    "reduce_only": tr.get("reduce_only"),
                    "timestamp": tr.get("timestamp"),
                    "timestamp_utc": (
                        datetime.fromtimestamp(float(tr["timestamp"]) / 1000.0, tz=timezone.utc).isoformat()
                        if tr.get("timestamp") else None
                    ),
                })
    # Also search order history for the instrument to catch triggered stop IDs
    oh = auditor._rpc(
        "private/get_order_history_by_instrument",
        {"instrument_name": instrument_id, "count": 50},
    )
    out["order_history_by_instrument"] = [
        {
            "order_id": o.get("order_id"),
            "label": o.get("label"),
            "order_state": o.get("order_state"),
            "order_type": o.get("order_type"),
            "direction": o.get("direction"),
            "amount": o.get("amount"),
            "filled_amount": o.get("filled_amount"),
            "average_price": o.get("average_price"),
            "trigger_price": o.get("trigger_price"),
            "reduce_only": o.get("reduce_only"),
            "triggered": o.get("triggered"),
            "creation_timestamp": o.get("creation_timestamp"),
            "last_update_timestamp": o.get("last_update_timestamp"),
        }
        for o in (oh if isinstance(oh, list) else [])
        if isinstance(o, dict)
    ]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only forensic inspector for F09 trade ledger + Deribit fills")
    ap.add_argument("--account-id", default="deribit_testnet_f09")
    ap.add_argument("--client-order-id", default="f09e_nearusdt_1797926400000_f09v1")
    ap.add_argument("--intent-id", default="")
    ap.add_argument("--dsn-env", default="EXECUTION_LEDGER_READONLY_DSN")
    ap.add_argument("--skip-deribit", action="store_true")
    args = ap.parse_args()

    dsn = _sanitize_dsn(os.getenv(args.dsn_env) or os.getenv("EXECUTION_LEDGER_DSN") or "")
    if not dsn:
        dsn = _sanitize_dsn(
            _prompt_masked(
                "Paste READ-ONLY DSN from Neon project 'cryptobot-f09_New' (Database: neondb, Role: cryptobot_ledger_reader): "
            )
        )
    if not dsn:
        raise RuntimeError("Missing Neon DSN")
    dsn = _apply_doh_hostaddr_if_needed(dsn)

    report: dict[str, Any] = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "account_id": args.account_id,
        "query_target": args.intent_id or args.client_order_id,
        "parent_intent": None,
        "protection_links": [],
        "exit_links": [],
        "events_by_intent": {},
        "gate_e_presence": {"executed_entries_hits": 0, "closed_shadow_trades_hits": 0},
        "deribit_forensics": None,
    }

    ledger = PostgresExecutionLedger(dsn, initialize_schema=False, sslmode="verify-full")
    try:
        with ledger._connect() as conn:
            conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
            with conn.cursor() as cur:
                if args.intent_id:
                    cur.execute("SELECT * FROM order_intents WHERE intent_id = %s LIMIT 1", (args.intent_id.strip(),))
                else:
                    cur.execute(
                        "SELECT * FROM order_intents WHERE account_id = %s AND client_order_id = %s LIMIT 1",
                        (args.account_id, args.client_order_id.strip()),
                    )
                parent = cur.fetchone()
                if not parent:
                    print(json.dumps({"error": "PARENT_INTENT_NOT_FOUND", "target": report["query_target"]}, indent=2))
                    return 1
                parent_d = dict(parent)
                report["parent_intent"] = parent_d
                pid = str(parent_d["intent_id"])

                cur.execute(
                    """
                    SELECT epl.*, c.client_order_id AS child_client_order_id, c.exchange_order_id AS child_exchange_order_id,
                           c.state AS child_state, c.protection_state AS child_protection_state,
                           c.filled_quantity AS child_filled_quantity, c.average_fill_price AS child_avg_fill_price,
                           c.reduce_only AS child_reduce_only, c.payload_json AS child_payload_json,
                           c.updated_at AS child_updated_at
                    FROM execution_protection_links epl
                    LEFT JOIN order_intents c ON c.intent_id = epl.protective_intent_id
                    WHERE epl.parent_intent_id = %s
                    ORDER BY epl.updated_at ASC
                    """,
                    (pid,),
                )
                report["protection_links"] = [dict(r) for r in cur.fetchall()]

                cur.execute(
                    """
                    SELECT eel.*, c.client_order_id AS exit_client_order_id, c.exchange_order_id AS exit_exchange_order_id,
                           c.state AS exit_state, c.filled_quantity AS exit_filled_quantity,
                           c.average_fill_price AS exit_avg_fill_price, c.payload_json AS exit_payload_json,
                           c.updated_at AS exit_updated_at
                    FROM execution_exit_links eel
                    LEFT JOIN order_intents c ON c.intent_id = eel.exit_intent_id
                    WHERE eel.parent_intent_id = %s
                    ORDER BY eel.updated_at ASC
                    """,
                    (pid,),
                )
                report["exit_links"] = [dict(r) for r in cur.fetchall()]

                all_ids = [pid]
                for pl in report["protection_links"]:
                    if pl.get("protective_intent_id"):
                        all_ids.append(str(pl["protective_intent_id"]))
                for el in report["exit_links"]:
                    if el.get("exit_intent_id"):
                        all_ids.append(str(el["exit_intent_id"]))
                all_ids = list(dict.fromkeys(all_ids))

                for iid in all_ids:
                    cur.execute(
                        "SELECT * FROM order_events WHERE intent_id = %s ORDER BY created_at ASC",
                        (iid,),
                    )
                    report["events_by_intent"][iid] = [dict(r) for r in cur.fetchall()]

                lbl = str(parent_d.get("client_order_id") or "")
                cur.execute(
                    "SELECT cycle_id, is_pre_clock, open_positions_count, payload_json, created_at_utc FROM f09_forward_cycles ORDER BY created_at_utc DESC LIMIT 20"
                )
                exec_hits = 0
                shadow_hits = 0
                recent_flat = []
                for cyc in cur.fetchall():
                    pj = cyc.get("payload_json") or {}
                    if isinstance(pj, str):
                        pj = json.loads(pj)
                    for ex in pj.get("executed_entries") or []:
                        if lbl and str(ex.get("entry_label") or "") == lbl:
                            exec_hits += 1
                    for sh in pj.get("closed_shadow_trades") or []:
                        if lbl and lbl in json.dumps(sh):
                            shadow_hits += 1
                    recent_flat.append({
                        "cycle_id": cyc.get("cycle_id"),
                        "is_pre_clock": cyc.get("is_pre_clock"),
                        "open_positions_count": cyc.get("open_positions_count"),
                        "created_at_utc": str(cyc.get("created_at_utc")),
                    })
                report["gate_e_presence"] = {
                    "executed_entries_hits": exec_hits,
                    "closed_shadow_trades_hits": shadow_hits,
                    "recent_cycles_open_count": recent_flat[:8],
                }
    finally:
        ledger.close()

    if not args.skip_deribit:
        cid = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or os.getenv("DERIBIT_CLIENT_ID") or "").strip()
        csec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or os.getenv("DERIBIT_CLIENT_SECRET") or "").strip()
        if not cid:
            cid = input("Deribit Testnet READ-ONLY Client ID for deribit_testnet_f09 (blank to skip): ").strip()
        if cid and not csec:
            csec = _prompt_masked("Deribit Testnet READ-ONLY Client Secret: ").strip()
        if cid and csec:
            order_ids = [str(report["parent_intent"].get("exchange_order_id") or "")]
            for pl in report["protection_links"]:
                order_ids.append(str(pl.get("child_exchange_order_id") or ""))
            for el in report["exit_links"]:
                order_ids.append(str(el.get("exit_exchange_order_id") or ""))
            auditor = ReadOnlyDeribitAuditor(cid, csec)
            report["deribit_forensics"] = _fetch_deribit_forensics(
                auditor,
                instrument_id=str(report["parent_intent"].get("instrument_id") or ""),
                order_ids=[x for x in order_ids if x],
                entry_created_ts=float(report["parent_intent"].get("created_at") or 0.0),
                label_prefix="f09",
            )

    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
