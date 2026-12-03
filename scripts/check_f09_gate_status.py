"""Read-only Neon PostgreSQL & DECISIONS.md evaluator for F09 Gate O and Gate E.

Strict rules:
- Read-only queries only; no mutation or override flags accepted.
- Prints deterministic JSON with an inputs_sha256 digest.
- Computes x01_clean_days from x01_exercise_runs (>=90% daily scheduled cycles, 0 breaches, 0 residual pos).
- Computes slot_realization_pct from f09_forward_cycles (6 expected 4H slots/day realized within 15m tolerance).
- Verifies signed DECISIONS.md references for kill-switch drills and legal/tax checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from f09_graduation_gates import evaluate_gate_e_bayesian_sequential, evaluate_gate_o_operations


def parse_signed_decisions_attestations(decisions_path: Path) -> dict[str, dict[str, str]]:
    """Extract signed DECISIONS_REF attestations from DECISIONS.md."""
    refs: dict[str, dict[str, str]] = {}
    if not decisions_path.exists():
        return refs
    txt = decisions_path.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        m = re.search(r"DECISIONS_REF:([A-Z0-9_]+).*?status=([A-Z_]+).*?Signed:\s*`([^`]+)`\s*\(`([^`]+)`\)", line)
        if m:
            refs[m.group(1)] = {
                "ref": f"DECISIONS_REF:{m.group(1)}",
                "status": m.group(2),
                "signed_by": m.group(3),
                "signed_at_utc": m.group(4),
            }
    return refs


def compute_slot_realization_from_timestamps(
    cycle_timestamps_utc: list[datetime],
    *,
    tolerance_seconds: int = 900,
) -> dict[str, Any]:
    """Compute slot realization against 6 expected 4H slots/day (00:05, 04:05, 08:05, 12:05, 16:05, 20:05 UTC)."""
    if not cycle_timestamps_utc:
        return {"expected_slots": 0, "realized_slots": 0, "slot_realization_pct": 0.0, "f09_forward_days": 0.0}

    ts_sorted = sorted(t.astimezone(timezone.utc) for t in cycle_timestamps_utc)
    start_day = ts_sorted[0].date()
    end_day = ts_sorted[-1].date()
    slot_hours = (0, 4, 8, 12, 16, 20)

    expected = 0
    realized = 0
    cur_day = start_day
    while cur_day <= end_day:
        for hr in slot_hours:
            slot_dt = datetime(cur_day.year, cur_day.month, cur_day.day, hr, 5, 0, tzinfo=timezone.utc)
            if slot_dt < ts_sorted[0] - timedelta(seconds=tolerance_seconds) or slot_dt > ts_sorted[-1] + timedelta(seconds=tolerance_seconds):
                continue
            expected += 1
            if any(abs((t - slot_dt).total_seconds()) <= tolerance_seconds for t in ts_sorted):
                realized += 1
        cur_day += timedelta(days=1)

    pct = round((realized / expected) * 100.0, 2) if expected > 0 else 0.0
    forward_days = round(expected / 6.0, 2)
    return {
        "expected_slots": expected,
        "realized_slots": realized,
        "slot_realization_pct": pct,
        "f09_forward_days": forward_days,
    }


def _connect_readonly(dsn: str, sslmode: str):
    import psycopg
    from psycopg.rows import dict_row

    conn_kwargs: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15, "row_factory": dict_row}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            conn_kwargs["sslrootcert"] = certifi.where()
        except Exception:
            pass
    return psycopg.connect(dsn, **conn_kwargs)


def evaluate_all_gates_readonly() -> dict[str, Any]:
    f09_dsn = (os.getenv("EXECUTION_LEDGER_DSN") or "").strip()
    x01_dsn = (os.getenv("X01_NEON_DSN") or f09_dsn).strip()
    sslmode = (os.getenv("EXECUTION_LEDGER_SSLMODE") or "verify-full").strip().lower()

    decisions_refs = parse_signed_decisions_attestations(REPO_ROOT / "DECISIONS.md")
    ks_ref = decisions_refs.get("KILL_SWITCH_DRILLS_20261203")
    lt_ref = decisions_refs.get("LEGAL_TAX_COMPLIANCE_20261203")

    x01_rows: list[dict[str, Any]] = []
    f09_cycles: list[dict[str, Any]] = []
    unprotected_intent_ids: list[str] = []
    shadow_r_multiples: list[float] = []
    db_errors: list[str] = []

    if x01_dsn:
        try:
            with _connect_readonly(x01_dsn, sslmode) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT
                            id, account_id, cycle_index, mode, chaos_mode, status,
                            halt_required, payload_json, created_at_utc
                        FROM x01_exercise_runs
                        WHERE mode = 'live-testnet'
                        ORDER BY created_at_utc ASC, id ASC
                        """
                    )
                    x01_rows = [dict(r) for r in cur.fetchall()]
        except Exception as exc:
            db_errors.append(f"x01_query_failed:{type(exc).__name__}")
    else:
        db_errors.append("X01_NEON_DSN_NOT_SET")

    if f09_dsn:
        try:
            with _connect_readonly(f09_dsn, sslmode) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT cycle_id, status, open_positions_count, quarantined_locked_count,
                               is_pre_clock, payload_json, created_at_utc
                        FROM f09_forward_cycles
                        WHERE is_pre_clock = FALSE
                        ORDER BY created_at_utc ASC
                        """
                    )
                    f09_cycles = [dict(r) for r in cur.fetchall()]
                    cur.execute(
                        """
                        SELECT intent_id
                        FROM order_intents
                        WHERE exchange = 'DERIBIT'
                          AND environment = 'testnet'
                          AND account_id = 'deribit_testnet_f09'
                          AND reduce_only = FALSE
                          AND CAST(filled_quantity AS NUMERIC) > 0
                          AND (
                              protection_state NOT IN ('PROTECTED', 'FLAT_VERIFIED')
                              OR (protection_state = 'PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                              OR (protection_state = 'FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0)
                          )
                        """
                    )
                    unprotected_intent_ids = [str(r["intent_id"]) for r in cur.fetchall()]
        except Exception as exc:
            db_errors.append(f"f09_query_failed:{type(exc).__name__}")
    else:
        db_errors.append("EXECUTION_LEDGER_DSN_NOT_SET")

    day_runs: dict[str, set[str]] = {}
    dirty_days: set[str] = set()
    unprovoked_breaches = 0
    seen_run_ids: set[str] = set()
    deduped_x01_rows: list[dict[str, Any]] = []
    for row in x01_rows:
        payload = row.get("payload_json") or {}
        if isinstance(payload, str):
            payload = json.loads(payload)
        run_id = str(row.get("run_id") or payload.get("run_id") or f"{row.get('cycle_index')}_{row.get('id')}")
        if run_id in seen_run_ids:
            continue
        seen_run_ids.add(run_id)
        row["_resolved_run_id"] = run_id
        deduped_x01_rows.append(row)

        ts = row.get("created_at_utc")
        day_key = ts.astimezone(timezone.utc).strftime("%Y-%m-%d") if isinstance(ts, datetime) else str(ts)[:10]
        chaos = str(row.get("chaos_mode") or "NONE")
        breaches = row.get("breaches_json") if row.get("breaches_json") is not None else (payload.get("stop_breaches") or [])
        if isinstance(breaches, str):
            breaches = json.loads(breaches)
        real_breaches = [
            b for b in breaches
            if not (chaos == "CRASH_AFTER_FILL_BEFORE_STOP" and b == "entry_without_verified_stop")
        ]
        if chaos == "NONE" and bool(row.get("halt_required") or payload.get("halt_required")):
            real_breaches = list(real_breaches) + ["halt_required"]
        unprovoked_breaches += len(real_breaches)
        if str(row.get("status")) == "LIVE_TESTNET_EXERCISED":
            if chaos == "NONE" and (real_breaches or int(payload.get("testnet_positions_count") or 0) != 0):
                dirty_days.add(day_key)
            else:
                day_runs.setdefault(day_key, set()).add(run_id)

    clean_dates = sorted(d for d, rids in day_runs.items() if d not in dirty_days and len(rids) >= 43)

    cycle_ts = [r["created_at_utc"] for r in f09_cycles if isinstance(r.get("created_at_utc"), datetime)]
    slot_stats = compute_slot_realization_from_timestamps(cycle_ts, tolerance_seconds=900)
    latest_open_pos = int(f09_cycles[-1].get("open_positions_count") or 0) if f09_cycles else 0

    spec_path = REPO_ROOT / "config" / "f09_spec_v1.json"
    max_roundtrip_cost_bps = 25.0
    max_entry_slippage_bps = 12.5
    if spec_path.is_file():
        try:
            spec_obj = json.loads(spec_path.read_text(encoding="utf-8"))
            exec_rules = spec_obj.get("execution_and_risk_rule") or {}
            if exec_rules.get("max_roundtrip_cost_bps") is not None:
                max_roundtrip_cost_bps = float(exec_rules["max_roundtrip_cost_bps"])
            if exec_rules.get("max_entry_slippage_bps") is not None:
                max_entry_slippage_bps = float(exec_rules["max_entry_slippage_bps"])
        except Exception:
            pass

    entry_slippages_bps: list[float] = []
    shadow_roundtrip_costs_bps: list[float] = []
    for r in f09_cycles:
        p = r.get("payload_json") or {}
        if isinstance(p, str):
            p = json.loads(p)
        for entry in p.get("executed_entries") or []:
            if entry.get("entry_slippage_bps") is not None:
                entry_slippages_bps.append(abs(float(entry["entry_slippage_bps"])))
        for tr in p.get("closed_shadow_trades") or []:
            if tr.get("net_r") is not None:
                shadow_r_multiples.append(float(tr["net_r"]))
            if tr.get("cost_bps") is not None:
                shadow_roundtrip_costs_bps.append(float(tr["cost_bps"]))

    mean_entry_slip_bps = round(sum(entry_slippages_bps) / len(entry_slippages_bps), 3) if entry_slippages_bps else 0.0
    mean_shadow_cost_bps = round(sum(shadow_roundtrip_costs_bps) / len(shadow_roundtrip_costs_bps), 3) if shadow_roundtrip_costs_bps else 0.0
    costs_ok = (
        bool(f09_cycles)
        and not db_errors
        and mean_entry_slip_bps <= max_entry_slippage_bps
        and mean_shadow_cost_bps <= max_roundtrip_cost_bps
    )

    gate_o_inputs = {
        "x01_clean_days": len(clean_dates),
        "f09_forward_days": slot_stats["f09_forward_days"],
        "unprotected_positions": len(unprotected_intent_ids) if not db_errors else 1,
        "unreconciled_positions": unprovoked_breaches,
        "slot_realization_pct": slot_stats["slot_realization_pct"],
        "shadow_costs_within_budget": costs_ok,
        "kill_switch_drills_passed": bool(ks_ref and ks_ref.get("status") == "PASSED"),
        "legal_and_tax_checks_done": bool(lt_ref and lt_ref.get("status") == "PASSED"),
    }
    gate_o = evaluate_gate_o_operations(gate_o_inputs)
    gate_e = evaluate_gate_e_bayesian_sequential(shadow_r_multiples)

    raw_inputs_digest = hashlib.sha256(
        json.dumps(
            {
                "x01_run_ids": sorted(str(r.get("_resolved_run_id")) for r in deduped_x01_rows),
                "f09_cycle_ids": sorted(str(r.get("cycle_id")) for r in f09_cycles),
                "decisions_refs": decisions_refs,
                "shadow_r_multiples": shadow_r_multiples,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": raw_inputs_digest,
        "db_errors": db_errors,
        "signed_decisions_attestations": {
            "kill_switch_drills": ks_ref,
            "legal_and_tax_checks": lt_ref,
        },
        "x01_summary": {
            "total_deduped_live_runs": len(deduped_x01_rows),
            "x01_clean_days": len(clean_dates),
            "x01_clean_dates": clean_dates,
            "daily_cycle_counts": {d: len(rids) for d, rids in sorted(day_runs.items())},
            "unprovoked_breaches": unprovoked_breaches,
        },
        "f09_slot_realization": {
            **slot_stats,
            "latest_open_positions_count": latest_open_pos,
            "unprotected_intent_ids": unprotected_intent_ids,
            "mean_entry_slippage_bps": mean_entry_slip_bps,
            "mean_shadow_cost_bps": mean_shadow_cost_bps,
            "max_entry_slippage_bps_budget": max_entry_slippage_bps,
            "max_roundtrip_cost_bps_budget": max_roundtrip_cost_bps,
        },
        "gate_o": gate_o,
        "gate_e": {
            **gate_e,
            "min_prospective_trades_required": 80,
            "expected_monthly_trade_cadence": "10-15 trades/month OOS baseline (~3-5 months to reach 80 trades; longer if BTC < 200d EMA)",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = evaluate_all_gates_readonly()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
