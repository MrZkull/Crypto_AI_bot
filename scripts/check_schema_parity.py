#!/usr/bin/env python3
"""Read-only PostgreSQL schema parity & role-grant verifier for migrations 008–015.

Usage:
  py -3 scripts/check_schema_parity.py --lane f09 --dsn-env EXECUTION_LEDGER_DSN --strict
  py -3 scripts/check_schema_parity.py --lane f10 --dsn-env F10_LEDGER_READER_DSN --strict
  py -3 scripts/check_schema_parity.py --lane a01 --dsn-env A01_NEON_DSN --strict
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any

# Expected (table_name, required_columns) per lane covering migrations 008–015
EXPECTED_SCHEMA_BY_LANE: dict[str, dict[str, tuple[str, ...]]] = {
    "core": {
        "execution_ledger_schema": ("version", "applied_at"),
        "order_intents": (
            "intent_id",
            "account_id",
            "client_order_id",
            "instrument_id",
            "side",
            "quantity",
            "filled_quantity",
            "required_protection_quantity",
            "average_fill_price",
            "reduce_only",
            "state",
            "protection_state",
            "created_at",
            "updated_at",
        ),
        "order_events": ("event_id", "intent_id", "event_type", "payload_json", "created_at"),
        "run_leases": ("generation",),
        "execution_mutations": ("mutation_id", "account_id", "operation", "state", "created_at"),
        "execution_mutation_events": ("event_id", "mutation_id", "event_type", "state", "created_at"),
        "execution_protection_links": ("parent_intent_id", "protective_intent_id", "active", "updated_at"),
        "execution_exit_links": ("parent_intent_id", "exit_intent_id", "applied_filled_quantity", "updated_at"),
        "account_risk_snapshots": ("exchange", "environment", "account_id", "currency", "observed_at", "equity", "source"),
        "daily_risk_halts": ("exchange", "environment", "account_id", "utc_day", "reason", "baseline_equity", "current_equity", "loss_fraction", "observed_at"),
        "risk_capture_leases": ("lease_key", "owner_id", "expires_at", "updated_at", "fencing_token"),
        "f09_forward_cycles": (
            "cycle_id",
            "account_id",
            "bar_timestamp_ms",
            "status",
            "executed_count",
            "payload_json",
            "created_at_utc",
        ),
        "f09_forward_symbol_decisions": (
            "decision_id",
            "cycle_id",
            "account_id",
            "bar_timestamp_ms",
            "symbol",
            "instrument_name",
            "decision",
            "reason_code",
            "created_at_utc",
        ),
        "f09_decision_audit": ("cycle_id", "symbol", "bar_timestamp_ms"),
    },
    "f10": {
        "f10_forward_cycles": ("cycle_id", "spec_id", "spec_hash", "mode", "day_bar_ms", "halted", "created_at"),
        "f10_shadow_positions": (
            "shadow_id",
            "variant_id",
            "symbol",
            "side",
            "entry_day_ms",
            "entry_price",
            "current_stop_price",
            "state",
            "accrued_funding_r",
            "weighted_r",
        ),
        "f10_shadow_decisions": (
            "decision_id",
            "cycle_id",
            "variant_id",
            "symbol",
            "day_bar_ms",
            "action",
            "reason_code",
            "counterfactual_eligible",
        ),
        "f10_halt_state": ("account_id", "halted", "halt_reason", "drawdown_r", "drawdown_pct", "updated_at"),
    },
    "a01": {
        "a01_shadow_cycles": ("cycle_id", "prompt_version", "prompt_hash", "candidates_scored", "created_at"),
        "a01_shadow_decisions": (
            "decision_id",
            "cycle_id",
            "candidate_id",
            "symbol",
            "side",
            "bar_ts_ms",
            "model_key",
            "p_win",
            "action",
            "returned_model",
            "resolved",
            "y_win",
            "realized_r",
            "resolved_bar_ts_ms",
        ),
        "a01_call_logs": ("log_id", "cycle_id", "model_key", "returned_model", "latency_ms", "throttled", "parse_failed"),
    },
    "x01_extra": {
        "x01_exercise_runs": (
            "id",
            "run_id",
            "account_id",
            "cycle_index",
            "mode",
            "chaos_mode",
            "status",
            "commit_sha",
            "spec_hash",
            "scenarios_json",
            "breaches_json",
            "payload_json",
            "created_at_utc",
        ),
    },
}

EXPECTED_GRANTS_BY_ROLE: dict[str, dict[str, tuple[str, ...]]] = {
    "cryptobot_writer": {
        "order_intents": ("SELECT", "INSERT", "UPDATE"),
        "order_events": ("SELECT", "INSERT"),
        "execution_mutations": ("SELECT", "INSERT", "UPDATE"),
        "execution_protection_links": ("SELECT", "INSERT", "UPDATE"),
    },
    "cryptobot_risk_capture_writer": {
        "account_risk_snapshots": ("SELECT", "INSERT"),
        "risk_capture_leases": ("SELECT", "INSERT", "UPDATE"),
    },
}


def compute_schema_parity_diff(
    actual_columns: dict[str, set[str]],
    expected_tables: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """Pure comparator returning missing tables and missing columns."""
    missing_tables: list[str] = []
    missing_columns: dict[str, list[str]] = {}
    for tbl, req_cols in expected_tables.items():
        cols = actual_columns.get(tbl)
        if cols is None:
            missing_tables.append(tbl)
            continue
        miss = [c for c in req_cols if c not in cols]
        if miss:
            missing_columns[tbl] = miss
    ok = (len(missing_tables) == 0) and (len(missing_columns) == 0)
    return {
        "ok": ok,
        "status": "OK" if ok else "SCHEMA_DRIFT",
        "missing_tables": missing_tables,
        "missing_columns": missing_columns,
    }


def check_schema_parity_readonly(
    conn: Any,
    *,
    lane: str = "f09",
    role_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Query information_schema.columns (+ optional has_table_privilege) read-only."""
    if lane == "x01":
        expected = {**EXPECTED_SCHEMA_BY_LANE["core"], **EXPECTED_SCHEMA_BY_LANE["x01_extra"]}
    else:
        key = "core" if lane in {"f09", "core"} else lane
        expected = EXPECTED_SCHEMA_BY_LANE.get(key) or EXPECTED_SCHEMA_BY_LANE["core"]
    actual_columns: dict[str, set[str]] = {}
    missing_grants: dict[str, list[str]] = {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = current_schema()
            """
        )
        for row in cur.fetchall():
            if isinstance(row, dict):
                t, c = str(row["table_name"]), str(row["column_name"])
            else:
                t, c = str(row[0]), str(row[1])
            actual_columns.setdefault(t, set()).add(c)

        for role in role_names:
            role_reqs = EXPECTED_GRANTS_BY_ROLE.get(role) or {}
            for tbl, privs in role_reqs.items():
                if tbl not in actual_columns:
                    continue
                for priv in privs:
                    try:
                        cur.execute("SELECT has_table_privilege(%s, %s, %s)", (role, f"public.{tbl}", priv))
                        r_val = cur.fetchone()
                        allowed = bool(list(r_val.values())[0] if isinstance(r_val, dict) else r_val[0])
                        if not allowed:
                            missing_grants.setdefault(role, []).append(f"{tbl}:{priv}")
                    except Exception:
                        missing_grants.setdefault(role, []).append(f"{tbl}:{priv}:CHECK_ERROR")

    diff = compute_schema_parity_diff(actual_columns, expected)
    diff["lane"] = lane
    diff["missing_grants"] = missing_grants
    if missing_grants:
        diff["ok"] = False
        diff["status"] = "SCHEMA_DRIFT"
    return diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lane", default="f09", choices=("f09", "x01", "core", "f10", "a01"))
    ap.add_argument("--dsn-env", default="EXECUTION_LEDGER_DSN")
    ap.add_argument("--check-role", action="append", default=[])
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any drift or missing grant is detected")
    args = ap.parse_args()

    dsn = (os.getenv(args.dsn_env) or "").strip()
    if not dsn:
        print(json.dumps({"ok": False, "status": "DSN_NOT_SET", "dsn_env": args.dsn_env}, indent=2))
        return 1 if args.strict else 0

    import psycopg
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
    kw: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            kw["sslrootcert"] = certifi.where()
        except Exception:
            pass

    with psycopg.connect(dsn, **kw) as conn:
        conn.read_only = True
        rep = check_schema_parity_readonly(conn, lane=args.lane, role_names=tuple(args.check_role))
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if (rep["ok"] or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
