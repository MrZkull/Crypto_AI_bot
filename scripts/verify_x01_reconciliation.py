"""Read-only post-deploy verification for X01 Neon execution ledger.

Executes SELECT queries only (safe for the read-only cryptobot_ledger_reader role).
Usage:
    $env:EXECUTION_LEDGER_DSN="postgresql://..."
    py -3 scripts/verify_x01_reconciliation.py
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    dsn = os.getenv("EXECUTION_LEDGER_DSN", "").strip().strip("'\"")
    if not dsn:
        print("ERROR: EXECUTION_LEDGER_DSN environment variable is not set.", file=sys.stderr)
        return 2
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError:
        print("ERROR: psycopg is required to query Neon Postgres.", file=sys.stderr)
        return 2

    target_id = os.getenv("X01_TARGET_INTENT_ID", "c991f414-90fc-548f-a580-56a089e9d3e5")
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT intent_id, instrument_id, side, reduce_only, state,
                          filled_quantity, required_protection_quantity,
                          protected_quantity, protection_state, updated_at
                   FROM order_intents WHERE intent_id = %s""",
                (target_id,),
            )
            row = cur.fetchone()
            print("=== Target Intent ===")
            print(row or f"NOT FOUND: {target_id}")

            cur.execute(
                """SELECT COUNT(*) AS blocking_count
                   FROM order_intents
                   WHERE state IN ('INTENT_CREATED','SUBMITTING','ACKNOWLEDGED','PARTIALLY_FILLED','UNKNOWN','RECONCILING')
                      OR (reduce_only = FALSE
                          AND CAST(filled_quantity AS NUMERIC) > 0
                          AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED','FLAT_UNEXPLAINED')
                               OR (protection_state = 'PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                               OR (protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') AND CAST(required_protection_quantity AS NUMERIC) <> 0)))"""
            )
            blocking = cur.fetchone()["blocking_count"]
            print(f"\n=== Admission Gate Blocking Intents: {blocking} ===")

            cur.execute(
                """SELECT intent_id, instrument_id, side, filled_quantity, protection_state, updated_at
                   FROM order_intents
                   WHERE protection_state = 'FLAT_UNEXPLAINED'
                   ORDER BY updated_at DESC LIMIT 20"""
            )
            unexplained = cur.fetchall()
            print(f"\n=== FLAT_UNEXPLAINED Rows ({len(unexplained)}) ===")
            for u in unexplained:
                print(u)

            cur.execute(
                """SELECT event_type, state, payload_json, created_at
                   FROM order_events
                   WHERE intent_id = %s
                   ORDER BY created_at DESC LIMIT 5""",
                (target_id,),
            )
            events = cur.fetchall()
            print(f"\n=== Latest Events for {target_id} ({len(events)}) ===")
            for ev in events:
                print(ev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
