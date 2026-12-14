import inspect
import json
import os
import certifi
import psycopg
from psycopg.rows import dict_row

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("PGSSLROOTCERT", certifi.where())

QUERIES = {
    "A1_f09_blocker_row": """
        SELECT intent_id, client_order_id, instrument_id, side, reduce_only, state, protection_state,
               quantity, filled_quantity, required_protection_quantity, protected_quantity,
               exchange_order_id, to_timestamp(created_at) AS created, to_timestamp(updated_at) AS updated
        FROM order_intents WHERE intent_id='67298306-663f-5001-9f24-98ce04ce063e';
    """,
    "A2_f09_blocker_events": """
        SELECT event_id, state, event_type, left(payload_json,300) AS payload, to_timestamp(created_at) AS ts
        FROM order_events WHERE intent_id='67298306-663f-5001-9f24-98ce04ce063e' ORDER BY event_id;
    """,
    "A3_f09_blocker_links": """
        SELECT 'protection' AS kind, protective_intent_id AS child, active::text AS info
        FROM execution_protection_links WHERE parent_intent_id='67298306-663f-5001-9f24-98ce04ce063e'
        UNION ALL
        SELECT 'exit', exit_intent_id, applied_filled_quantity
        FROM execution_exit_links WHERE parent_intent_id='67298306-663f-5001-9f24-98ce04ce063e';
    """,
    "B_all_admission_blockers": """
        SELECT account_id, intent_id, client_order_id, instrument_id, state, protection_state,
               required_protection_quantity, reduce_only,
               round(((extract(epoch from now())-created_at)/3600.0)::numeric,1) AS age_h
        FROM order_intents
        WHERE (state IN ('INTENT_CREATED','SUBMITTING','PARTIALLY_FILLED','UNKNOWN','RECONCILING')
               OR (state='ACKNOWLEDGED' AND reduce_only=FALSE)
               OR (reduce_only=FALSE AND CAST(filled_quantity AS NUMERIC)>0
                   AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED','FLAT_UNEXPLAINED')
                        OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC)<CAST(required_protection_quantity AS NUMERIC))
                        OR (protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') AND CAST(required_protection_quantity AS NUMERIC)<>0))))
        ORDER BY account_id, created_at;
    """,
    "C_non_terminal_exit_children": """
        SELECT p.account_id, p.intent_id AS parent, p.instrument_id, p.protection_state,
               c.intent_id AS child, c.client_order_id, c.state AS child_state, c.exchange_order_id,
               c.filled_quantity, l.applied_filled_quantity,
               round(((extract(epoch from now())-c.created_at)/3600.0)::numeric,1) AS age_h
        FROM execution_exit_links l
        JOIN order_intents p ON p.intent_id=l.parent_intent_id
        JOIN order_intents c ON c.intent_id=l.exit_intent_id
        WHERE c.state NOT IN ('FILLED','CANCELLED','REJECTED')
        ORDER BY p.account_id, p.created_at;
    """,
}

def main() -> int:
    dsn = (os.getenv("EXECUTION_LEDGER_DSN") or os.getenv("X01_NEON_DSN") or "").strip()
    if not dsn:
        raise RuntimeError("Missing EXECUTION_LEDGER_DSN")

    with psycopg.connect(dsn, sslmode="verify-full", autocommit=True, row_factory=dict_row) as conn:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
        for name, sql in QUERIES.items():
            rows = conn.execute(sql).fetchall()
            print(f"\n=== {name} (count={len(rows)}) ===")
            print(json.dumps(rows, indent=2, default=str))

    from postgres_execution_ledger import PostgresExecutionLedger
    ledger = PostgresExecutionLedger(dsn, initialize_schema=False, sslmode="verify-full")
    print("\n=== LEDGER_METHOD_COMPARISON ===")
    for acct in ("deribit_testnet_f09", "deribit_testnet_x01"):
        blk = ledger.get_admission_blockers(exchange="DERIBIT", environment="testnet", account_id=acct)
        unres = ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id=acct)
        blk_ids = [r.get("intent_id") for r in blk]
        unres_ids = [r.get("intent_id") for r in unres]
        print(json.dumps({
            "account_id": acct,
            "get_admission_blockers_count": len(blk),
            "unresolved_intents_count": len(unres),
            "in_blockers_only": sorted(set(blk_ids) - set(unres_ids)),
            "in_unresolved_only": sorted(set(unres_ids) - set(blk_ids)),
            "blockers": [
                {"intent_id": r.get("intent_id"), "state": r.get("state"),
                 "protection_state": r.get("protection_state"), "reduce_only": r.get("reduce_only"),
                 "instrument_id": r.get("instrument_id"), "required_protection_quantity": str(r.get("required_protection_quantity"))}
                for r in blk
            ],
        }, indent=2, default=str))
    ledger.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
