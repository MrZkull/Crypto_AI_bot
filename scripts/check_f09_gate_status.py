"""Read-only Neon PostgreSQL & DECISIONS.md evaluator for F09 Gate O and Gate E.

Strict rules:
- Read-only queries only; no mutation or override flags accepted.
- Prints deterministic JSON with an inputs_sha256 digest and explicit sample counts (n).
- Refuses PASSED below minimum sample floors (n >= 10 for costs and X01 evidence), reporting INSUFFICIENT_DATA.
- Computes x01_clean_days from x01_exercise_runs (>=80% non-chaos share, 0 unprovoked breaches, 0 residual pos).
- Computes slot_realization_pct over trailing 28 days (97.0% floor, zero consecutive double misses).
- Verifies signed DECISIONS.md references with mandatory external evidence link and date.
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


def parse_signed_decisions_attestations(decisions_path: Path) -> dict[str, dict[str, Any]]:
    """Extract signed DECISIONS_REF attestations requiring evidence link and date."""
    refs: dict[str, dict[str, Any]] = {}
    if not decisions_path.exists():
        return refs
    txt = decisions_path.read_text(encoding="utf-8", errors="ignore")
    for line in txt.splitlines():
        m = re.search(
            r"DECISIONS_REF:([A-Z0-9_]+).*?status=([A-Z_]+).*?evidence=([^;\s]+).*?date=([0-9]{4}-[0-9]{2}-[0-9]{2}).*?Signed:\s*`([^`]+)`\s*\(`([^`]+)`\)",
            line,
        )
        if m:
            ev_link = m.group(3).strip("`")
            ev_date = m.group(4).strip()
            valid_ev = bool(ev_link and ev_date and not ev_link.lower().startswith("self-signed"))
            refs[m.group(1)] = {
                "ref": f"DECISIONS_REF:{m.group(1)}",
                "status": m.group(2) if valid_ev else "MISSING_EVIDENCE",
                "evidence": ev_link,
                "date": ev_date,
                "signed_by": m.group(5),
                "signed_at_utc": m.group(6),
                "evidence_verified": valid_ev,
            }
    return refs


def compute_slot_realization_from_timestamps(
    cycle_timestamps_utc: list[datetime],
    *,
    tolerance_seconds: int = 900,
    rolling_days: int = 28,
    excluded_slot_isos: set[str] | None = None,
) -> dict[str, Any]:
    """Compute trailing 28-day slot realization against 6 expected 4H slots/day and detect consecutive double misses."""
    if not cycle_timestamps_utc:
        return {
            "expected_slots": 0,
            "realized_slots": 0,
            "excluded_incident_slots": 0,
            "consecutive_double_misses": 0,
            "slot_realization_pct": 0.0,
            "f09_forward_days": 0.0,
        }

    excluded = excluded_slot_isos or set()
    ts_sorted = sorted(t.astimezone(timezone.utc) for t in cycle_timestamps_utc)
    window_start = max(ts_sorted[0], ts_sorted[-1] - timedelta(days=rolling_days))
    start_day = window_start.date()
    end_day = ts_sorted[-1].date()
    slot_hours = (0, 4, 8, 12, 16, 20)

    expected = 0
    realized = 0
    excluded_cnt = 0
    prev_missed = False
    double_misses = 0

    cur_day = start_day
    while cur_day <= end_day:
        for hr in slot_hours:
            slot_dt = datetime(cur_day.year, cur_day.month, cur_day.day, hr, 5, 0, tzinfo=timezone.utc)
            if slot_dt < window_start - timedelta(seconds=tolerance_seconds) or slot_dt > ts_sorted[-1] + timedelta(seconds=tolerance_seconds):
                continue
            if slot_dt.isoformat() in excluded:
                excluded_cnt += 1
                continue
            expected += 1
            hit = any(abs((t - slot_dt).total_seconds()) <= tolerance_seconds for t in ts_sorted)
            if hit:
                realized += 1
                prev_missed = False
            else:
                if prev_missed:
                    double_misses += 1
                prev_missed = True
        cur_day += timedelta(days=1)

    pct = round((realized / expected) * 100.0, 2) if expected > 0 else 0.0
    total_span_days = round((ts_sorted[-1] - ts_sorted[0]).total_seconds() / 86400.0, 2)
    forward_days = max(total_span_days, round(expected / 6.0, 2))
    return {
        "expected_slots": expected,
        "realized_slots": realized,
        "excluded_incident_slots": excluded_cnt,
        "consecutive_double_misses": double_misses,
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
    clock_start_raw = (os.getenv("F09_CLOCK_START_UTC") or "").strip()
    clock_start_dt = (
        datetime.fromisoformat(clock_start_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
        if clock_start_raw
        else None
    )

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
                        SELECT DISTINCT ON (account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint))
                               cycle_id, status, open_positions_count, quarantined_locked_count,
                               is_pre_clock, payload_json, created_at_utc
                        FROM f09_forward_cycles
                        WHERE is_pre_clock = FALSE
                        ORDER BY account_id, COALESCE(bar_timestamp_ms, EXTRACT(EPOCH FROM created_at_utc)::bigint), created_at_utc DESC
                        """
                    )
                    f09_cycles = sorted([dict(r) for r in cur.fetchall()], key=lambda x: x.get("created_at_utc") or datetime.min.replace(tzinfo=timezone.utc))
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

    if clock_start_dt is not None:
        f09_cycles = [
            r for r in f09_cycles
            if isinstance(r.get("created_at_utc"), datetime)
            and r["created_at_utc"].astimezone(timezone.utc) >= clock_start_dt
        ]

    day_non_chaos_runs: dict[str, set[str]] = {}
    day_chaos_runs: dict[str, set[str]] = {}
    dirty_days: set[str] = set()
    unprovoked_breaches = 0
    native_stop_fills = 0
    native_tp_fills = 0
    data_inconsistency_runs: list[dict[str, str]] = []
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

        native_hits = set(payload.get("native_scenarios_hit") or [])
        if "stop_fill" in native_hits:
            native_stop_fills += 1
        if "tp_fill" in native_hits:
            native_tp_fills += 1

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
            if real_breaches or int(payload.get("testnet_positions_count") or 0) != 0:
                dirty_days.add(day_key)
            elif chaos == "NONE":
                day_non_chaos_runs.setdefault(day_key, set()).add(run_id)
            else:
                day_chaos_runs.setdefault(day_key, set()).add(run_id)
        elif str(row.get("status")) == "LIVE_TESTNET_CHECK_FAILED":
            live_err = str(payload.get("live_check_error") or "")
            blockers = list(payload.get("blocking_intents") or [])
            if (
                "unresolved order/position intent" in live_err
                and blockers
                and all(str(b.get("protection_state") or "") == "FLAT_VERIFIED" for b in blockers)
            ):
                data_inconsistency_runs.append({
                    "run_id": run_id,
                    "day_utc": day_key,
                    "window_tag": "DATA_INCONSISTENCY_009_BACKFILL",
                    "cause": "009_execution_lifecycle.sql backfill overwrote required_protection_quantity on FLAT_VERIFIED rows",
                })

    clean_dates: list[str] = []
    daily_cycle_breakdown: dict[str, dict[str, Any]] = {}
    for d in sorted(set(day_non_chaos_runs) | set(day_chaos_runs)):
        nc = len(day_non_chaos_runs.get(d, set()))
        ch = len(day_chaos_runs.get(d, set()))
        tot = nc + ch
        non_chaos_share = round((nc / tot), 4) if tot > 0 else 0.0
        daily_cycle_breakdown[d] = {
            "non_chaos_n": nc,
            "chaos_n": ch,
            "total_n": tot,
            "non_chaos_share": non_chaos_share,
            "dirty": d in dirty_days,
        }
        # Require >= 43 non-chaos runs (chaos must not inflate denominator) and >= 80% non-chaos share
        if d not in dirty_days and nc >= 43 and non_chaos_share >= 0.80:
            clean_dates.append(d)

    cycle_ts = [r["created_at_utc"] for r in f09_cycles if isinstance(r.get("created_at_utc"), datetime)]
    slot_stats = compute_slot_realization_from_timestamps(cycle_ts, tolerance_seconds=900, rolling_days=28)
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

    min_cost_samples = 10
    min_x01_runs = 10
    slippage_n = len(entry_slippages_bps)
    shadow_cost_n = len(shadow_roundtrip_costs_bps)
    x01_n = len(deduped_x01_rows)

    mean_entry_slip_bps = round(sum(entry_slippages_bps) / slippage_n, 3) if slippage_n else None
    mean_shadow_cost_bps = round(sum(shadow_roundtrip_costs_bps) / shadow_cost_n, 3) if shadow_cost_n else None
    costs_data_state = "INSUFFICIENT_DATA" if (slippage_n < min_cost_samples or shadow_cost_n < min_cost_samples) else "READY"
    costs_ok = (
        costs_data_state == "READY"
        and not db_errors
        and mean_entry_slip_bps is not None
        and mean_shadow_cost_bps is not None
        and mean_entry_slip_bps <= max_entry_slippage_bps
        and mean_shadow_cost_bps <= max_roundtrip_cost_bps
    )

    unreconciled_ok = (not db_errors) and (x01_n >= min_x01_runs) and (unprovoked_breaches == 0)
    slot_ok = (
        (not db_errors)
        and slot_stats["expected_slots"] > 0
        and slot_stats["slot_realization_pct"] >= 97.0
        and slot_stats["consecutive_double_misses"] == 0
    )

    gate_o_inputs = {
        "x01_clean_days": len(clean_dates),
        "f09_forward_days": slot_stats["f09_forward_days"],
        "unprotected_positions": len(unprotected_intent_ids) if not db_errors else 1,
        "unreconciled_positions": unprovoked_breaches if unreconciled_ok else max(1, unprovoked_breaches),
        "slot_realization_pct": 99.0 if slot_ok else min(slot_stats["slot_realization_pct"], 96.99),
        "shadow_costs_within_budget": costs_ok,
        "kill_switch_drills_passed": bool(ks_ref and ks_ref.get("status") == "PASSED" and ks_ref.get("evidence_verified")),
        "legal_and_tax_checks_done": bool(lt_ref and lt_ref.get("status") == "PASSED" and lt_ref.get("evidence_verified")),
    }
    gate_o = evaluate_gate_o_operations(gate_o_inputs)
    gate_o["check_details_with_n"] = {
        "x01_clean_days_gte_14": {"passed": gate_o["checks"]["x01_clean_days_gte_14"], "n": len(clean_dates), "x01_runs_n": x01_n, "status": "INSUFFICIENT_DATA" if x01_n < min_x01_runs else ("PASSED" if gate_o["checks"]["x01_clean_days_gte_14"] else "ACCUMULATING")},
        "f09_forward_days_gte_28": {"passed": gate_o["checks"]["f09_forward_days_gte_28"], "n": len(f09_cycles), "forward_days": slot_stats["f09_forward_days"], "status": "PASSED" if gate_o["checks"]["f09_forward_days_gte_28"] else "ACCUMULATING"},
        "zero_unprotected_positions": {"passed": gate_o["checks"]["zero_unprotected_positions"], "n": len(unprotected_intent_ids), "status": "DB_ERROR" if db_errors else ("PASSED" if gate_o["checks"]["zero_unprotected_positions"] else "BLOCKED")},
        "zero_unreconciled_positions": {"passed": unreconciled_ok, "n": x01_n, "breaches_n": unprovoked_breaches, "status": "INSUFFICIENT_DATA" if x01_n < min_x01_runs else ("PASSED" if unreconciled_ok else "BLOCKED")},
        "slot_realization_gte_97pct_no_double_miss": {"passed": slot_ok, "n": slot_stats["expected_slots"], "realized_n": slot_stats["realized_slots"], "double_misses_n": slot_stats["consecutive_double_misses"], "status": "INSUFFICIENT_DATA" if slot_stats["expected_slots"] == 0 else ("PASSED" if slot_ok else "ACCUMULATING")},
        "shadow_costs_within_budget": {"passed": costs_ok, "entry_slippage_n": slippage_n, "shadow_cost_n": shadow_cost_n, "min_required_n": min_cost_samples, "status": costs_data_state if costs_data_state != "READY" else ("PASSED" if costs_ok else "BREACH")},
        "kill_switch_drills_passed": {"passed": gate_o["checks"]["kill_switch_drills_passed"], "n": 1 if ks_ref else 0, "evidence": (ks_ref or {}).get("evidence")},
        "legal_and_tax_checks_done": {"passed": gate_o["checks"]["legal_and_tax_checks_done"], "n": 1 if lt_ref else 0, "evidence": (lt_ref or {}).get("evidence")},
    }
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
        "clock_start_utc": clock_start_dt.isoformat() if clock_start_dt else None,
        "db_errors": db_errors,
        "signed_decisions_attestations": {
            "kill_switch_drills": ks_ref,
            "legal_and_tax_checks": lt_ref,
        },
        "x01_summary": {
            "total_deduped_live_runs": x01_n,
            "sample_status": "INSUFFICIENT_DATA" if x01_n < min_x01_runs else "READY",
            "x01_clean_days": len(clean_dates),
            "x01_clean_dates": clean_dates,
            "data_inconsistency_window": {
                "tag": "DATA_INCONSISTENCY_009_BACKFILL",
                "count": len(data_inconsistency_runs),
                "runs": data_inconsistency_runs[:25],
                "counted_as_strategy_failure": False,
            },
            "daily_cycle_counts": {d: v["total_n"] for d, v in daily_cycle_breakdown.items()},
            "daily_cycle_breakdown": daily_cycle_breakdown,
            "unprovoked_breaches": unprovoked_breaches,
            "native_stop_fills_n": native_stop_fills,
            "native_tp_fills_n": native_tp_fills,
            "native_14d_floor_met": native_stop_fills >= 10 and native_tp_fills >= 10,
        },
        "f09_slot_realization": {
            **slot_stats,
            "latest_open_positions_count": latest_open_pos,
            "unprotected_intent_ids": unprotected_intent_ids,
            "costs_data_state": costs_data_state,
            "entry_slippage_n": slippage_n,
            "shadow_roundtrip_cost_n": shadow_cost_n,
            "mean_entry_slippage_bps": mean_entry_slip_bps,
            "mean_shadow_cost_bps": mean_shadow_cost_bps,
            "max_entry_slippage_bps_budget": max_entry_slippage_bps,
            "max_roundtrip_cost_bps_budget": max_roundtrip_cost_bps,
        },
        "gate_o": gate_o,
        "gate_e": gate_e,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    payload = evaluate_all_gates_readonly()
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
