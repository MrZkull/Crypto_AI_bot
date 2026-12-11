"""Operator backfill & audit helper for FLAT_UNEXPLAINED intents in Neon Postgres."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from decimal import Decimal

import psycopg
from postgres_execution_ledger import PostgresExecutionLedger

_PRICE_CACHE: dict[str, Decimal] = {}


def _fetch_public_deribit_price(instrument_name: str) -> Decimal:
    if instrument_name in _PRICE_CACHE:
        return _PRICE_CACHE[instrument_name]
    url = f"https://www.deribit.com/api/v2/public/ticker?instrument_name={instrument_name}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    result = data.get("result") or {}
    px = result.get("mark_price") or result.get("last_price")
    if not px:
        raise RuntimeError(f"Unable to fetch public price for {instrument_name}")
    val = Decimal(str(px))
    _PRICE_CACHE[instrument_name] = val
    return val


def _list_open_parent_rows(dsn: str, account_id: str) -> list[dict]:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT intent_id, client_order_id, instrument_id, side, state,
                   protection_state, filled_quantity, required_protection_quantity,
                   to_timestamp(updated_at) AT TIME ZONE 'UTC' AS updated_utc
            FROM order_intents
            WHERE exchange = 'DERIBIT'
              AND environment = 'testnet'
              AND account_id = %s
              AND reduce_only = FALSE
              AND CAST(filled_quantity AS NUMERIC) > 0
              AND protection_state != 'FLAT_VERIFIED'
              AND CAST(required_protection_quantity AS NUMERIC) > 0
            ORDER BY updated_at DESC
            """,
            (account_id,),
        )
        cols = [d[0] for d in cur.description]
        return [{k: (str(v) if v is not None else None) for k, v in zip(cols, r)} for r in cur.fetchall()]


def _run_audit_breakdown(dsn: str, ledger: PostgresExecutionLedger, account_id: str) -> dict:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT payload_json::jsonb->>'reason' AS reason, count(*)
            FROM order_events
            WHERE event_type = 'POSITION_FLAT_UNEXPLAINED'
            GROUP BY 1
            ORDER BY 2 DESC
            """
        )
        breakdown = [{"reason": r[0], "count": int(r[1])} for r in cur.fetchall()]
    unresolved = ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id=account_id)
    return {
        "position_flat_unexplained_breakdown": breakdown,
        "admission_gate_unresolved_count": len(unresolved),
    }


def _fix_mark_reference_stats(dsn: str) -> dict:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE order_events
            SET payload_json = (
                jsonb_set(
                    jsonb_set(payload_json::jsonb, '{excluded_from_stats}', 'true'::jsonb, true),
                    '{source}', '"operator_batch_mark_reference"'::jsonb, true
                )
            )::text
            WHERE event_type = 'POSITION_FLAT_UNEXPLAINED_RESOLVED'
              AND (
                  payload_json::jsonb->>'price_source' = 'deribit_public_mark_reference'
                  OR payload_json::jsonb->>'resolved_by' = 'operator_backfill_cli'
              )
            """
        )
        updated_events = cur.rowcount
        cur.execute(
            """
            UPDATE order_intents
            SET payload_json = (
                jsonb_set(
                    jsonb_set(payload_json::jsonb, '{excluded_from_stats}', 'true'::jsonb, true),
                    '{source}', '"operator_batch_mark_reference"'::jsonb, true
                )
            )::text
            WHERE protection_state = 'FLAT_VERIFIED'
              AND intent_id IN (
                  SELECT intent_id FROM order_events
                  WHERE event_type = 'POSITION_FLAT_UNEXPLAINED_RESOLVED'
                    AND (
                        payload_json::jsonb->>'price_source' = 'deribit_public_mark_reference'
                        OR payload_json::jsonb->>'resolved_by' = 'operator_backfill_cli'
                    )
              )
            """
        )
        updated_intents = cur.rowcount
        conn.commit()
    return {"updated_events": updated_events, "updated_intents": updated_intents}


def main() -> int:
    target = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("RESOLVE_INTENT_ID", "")).strip()
    if not target:
        print("No intent_id supplied; nothing to resolve.")
        return 0
    dsn = (os.getenv("X01_NEON_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "").strip().strip("'\"")
    if not dsn:
        raise SystemExit("X01_NEON_DSN is required")

    account_id = (os.getenv("X01_EXECUTION_ACCOUNT_ID") or "deribit_testnet_x01").strip()
    ledger = PostgresExecutionLedger(dsn, require_writer_fence=False)

    if target.upper() == "AUDIT_BREAKDOWN":
        print(json.dumps({"status": "AUDIT_ONLY", **_run_audit_breakdown(dsn, ledger, account_id)}, indent=2))
        return 0

    if target.upper() == "AUDIT_PARENTS":
        parents = _list_open_parent_rows(dsn, account_id)
        audit_res = _run_audit_breakdown(dsn, ledger, account_id)
        print(json.dumps({"status": "AUDIT_PARENTS", "open_parent_count": len(parents), "open_parents": parents, **audit_res}, indent=2))
        return 0

    if target.upper() in {"CLEAN_ALL_X01", "CLEAN_ALL_X01:CONFIRM"}:
        if "x01" not in str(account_id).lower():
            raise PermissionError("CLEAN_ALL_X01 is strictly restricted to X01 accounts")
        dry_run_clean = target.upper() != "CLEAN_ALL_X01:CONFIRM"
        print(f"[X01 AUDIT ALERT] CLEAN_ALL_X01 invoked (dry_run={dry_run_clean}, account={account_id})", flush=True)
        if dry_run_clean:
            blockers_preview = [
                {"intent_id": r["intent_id"], "client_order_id": r.get("client_order_id"), "protection_state": r.get("protection_state")}
                for r in ledger.get_admission_blockers(exchange="DERIBIT", environment="testnet", account_id=account_id)
                if str(r.get("protection_state") or "") == "FLAT_UNEXPLAINED" and str(r.get("client_order_id") or "").startswith("x01_")
            ]
            parents_preview = _list_open_parent_rows(dsn, account_id)
            print(json.dumps({
                "status": "CLEAN_ALL_X01_DRY_RUN_PREVIEW",
                "hint": "Pass CLEAN_ALL_X01:CONFIRM to execute mutation",
                "flat_unexplained_to_resolve": len(blockers_preview),
                "open_parents_to_clean": len(parents_preview),
                "preview_blockers": blockers_preview[:10],
                "preview_parents": parents_preview[:10],
            }, indent=2))
            return 0
        resolved_fu = []
        for row in ledger.get_admission_blockers(exchange="DERIBIT", environment="testnet", account_id=account_id):
            cid = str(row.get("client_order_id") or "")
            if str(row.get("protection_state") or "") == "FLAT_UNEXPLAINED" and cid.startswith("x01_"):
                iid = str(row["intent_id"])
                exit_px = _fetch_public_deribit_price(str(row.get("instrument_id") or "BTC_USDC-PERPETUAL"))
                ledger.resolve_flat_unexplained(
                    iid,
                    exit_price=exit_px,
                    resolved_by="operator_backfill_cli",
                    fee="0",
                    fee_currency="USDC",
                    excluded_from_stats=True,
                    evidence={"source": "operator_clean_all_x01", "price_source": "deribit_public_mark_reference"},
                )
                resolved_fu.append({"intent_id": iid, "client_order_id": cid})
        parents = _list_open_parent_rows(dsn, account_id)
        cleaned_parents = []
        for row in parents:
            iid = str(row["intent_id"])
            pstate = str(row.get("protection_state") or "")
            with psycopg.connect(dsn) as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE order_intents
                    SET protected_quantity = '0',
                        required_protection_quantity = '0',
                        protection_state = 'FLAT_VERIFIED',
                        updated_at = EXTRACT(EPOCH FROM NOW())
                    WHERE intent_id = %s
                    """,
                    (iid,),
                )
                cur.execute(
                    """
                    INSERT INTO order_events(intent_id, state, event_type, payload_json, created_at)
                    VALUES (%s, %s, 'POSITION_FLAT_VERIFIED', %s, EXTRACT(EPOCH FROM NOW()))
                    """,
                    (iid, str(row.get("state") or "FILLED"), json.dumps({"source": "operator_clean_all_x01", "prior_protection_state": pstate})),
                )
                conn.commit()
            cleaned_parents.append({"intent_id": iid, "client_order_id": row.get("client_order_id"), "prior_protection_state": pstate})
        remaining = _list_open_parent_rows(dsn, account_id)
        audit_res = _run_audit_breakdown(dsn, ledger, account_id)
        print(json.dumps({
            "status": "CLEAN_ALL_X01_OK",
            "resolved_flat_unexplained_count": len(resolved_fu),
            "cleaned_parents_count": len(cleaned_parents),
            "remaining_open_parents": remaining,
            **audit_res,
        }, indent=2))
        return 0

    if target.upper() == "CLEAN_FLAT_PARENTS":
        parents = _list_open_parent_rows(dsn, account_id)
        cleaned = []
        for row in parents:
            iid = str(row["intent_id"])
            pstate = str(row.get("protection_state") or "")
            if pstate == "FLAT_UNEXPLAINED":
                exit_px = _fetch_public_deribit_price(str(row.get("instrument_id") or "BTC_USDC-PERPETUAL"))
                ledger.resolve_flat_unexplained(
                    iid,
                    exit_price=exit_px,
                    resolved_by="operator_backfill_cli",
                    fee="0",
                    fee_currency="USDC",
                    excluded_from_stats=True,
                    evidence={"source": "operator_clean_flat_parents", "price_source": "deribit_public_mark_reference"},
                )
            else:
                with psycopg.connect(dsn) as conn, conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE order_intents
                        SET protected_quantity = '0',
                            required_protection_quantity = '0',
                            protection_state = 'FLAT_VERIFIED',
                            updated_at = EXTRACT(EPOCH FROM NOW())
                        WHERE intent_id = %s
                        """,
                        (iid,),
                    )
                    cur.execute(
                        """
                        INSERT INTO order_events(intent_id, state, event_type, payload_json, created_at)
                        VALUES (%s, %s, 'POSITION_FLAT_VERIFIED', %s, EXTRACT(EPOCH FROM NOW()))
                        """,
                        (iid, str(row.get("state") or "FILLED"), json.dumps({"source": "operator_clean_flat_parents", "prior_protection_state": pstate})),
                    )
                    conn.commit()
            cleaned.append({"intent_id": iid, "client_order_id": row.get("client_order_id"), "instrument_id": row.get("instrument_id"), "prior_protection_state": pstate})
        remaining = _list_open_parent_rows(dsn, account_id)
        print(json.dumps({"status": "CLEAN_FLAT_PARENTS_OK", "cleaned_count": len(cleaned), "cleaned": cleaned, "remaining_open_parents": remaining}, indent=2))
        return 0

    if target.upper() == "FIX_MARK_STATS":
        fix_res = _fix_mark_reference_stats(dsn)
        audit_res = _run_audit_breakdown(dsn, ledger, account_id)
        print(json.dumps({"status": "MARK_STATS_FIXED", **fix_res, **audit_res}, indent=2))
        return 0

    if target.upper() in {"ALL", "ALL_X01"}:
        candidates = [
            row for row in ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=account_id
            )
            if str(row.get("protection_state") or "") == "FLAT_UNEXPLAINED"
            and str(row.get("client_order_id") or "").startswith("x01_")
        ]
    else:
        one = ledger.get_intent(target)
        if not one:
            raise SystemExit(f"Intent not found: {target}")
        candidates = [one]

    resolved_items = []
    for intent in candidates:
        iid = str(intent["intent_id"])
        if str(intent.get("protection_state")) != "FLAT_UNEXPLAINED":
            continue
        inst = str(intent.get("instrument_id") or "BTC_USDC-PERPETUAL")
        exit_px = _fetch_public_deribit_price(inst)
        updated = ledger.resolve_flat_unexplained(
            iid,
            exit_price=exit_px,
            resolved_by="operator_backfill_cli",
            fee="0",
            fee_currency="USDC",
            excluded_from_stats=True,
            evidence={
                "source": "operator_batch_mark_reference",
                "price_source": "deribit_public_mark_reference",
                "audit_note": "Mark reference used only to unblock ledger; excluded_from_stats=True.",
            },
        )
        resolved_items.append({
            "intent_id": updated["intent_id"],
            "client_order_id": updated.get("client_order_id"),
            "instrument_id": updated["instrument_id"],
            "protection_state": updated["protection_state"],
            "exit_price_reference": str(exit_px),
            "excluded_from_stats": True,
        })

    print(json.dumps({
        "status": "RESOLVED",
        "resolved_count": len(resolved_items),
        "resolved": resolved_items,
        **_run_audit_breakdown(dsn, ledger, account_id),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
