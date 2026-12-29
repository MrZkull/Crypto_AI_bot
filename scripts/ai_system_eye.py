#!/usr/bin/env python3
"""
Eye of the Project â€” Autonomous Multi-Agent System Watchtower for Crypto_AI_bot.
"""
from __future__ import annotations
from collections.abc import Mapping

import argparse
import html
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _http_json(
    url: str,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    req_headers = {"User-Agent": "CryptoAIBot-SystemEye/1.1"}
    if headers:
        req_headers.update(headers)
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return exc.code, body
    except Exception as exc:
        return 0, str(exc)


def compute_cusum_drift(returns: list[float], target_mean: float = 0.0, allowance: float = 0.25) -> dict[str, Any]:
    if not returns:
        return {"sample_size": 0, "cusum_neg": 0.0, "cusum_pos": 0.0, "threshold": 0.0, "decay_alert": False}
    mean_val = sum(returns) / len(returns)
    std = math.sqrt(sum((r - mean_val) ** 2 for r in returns) / max(len(returns), 1))
    scale = std if std > 1e-9 else 1.0
    k = allowance * scale
    s_pos = 0.0
    s_neg = 0.0
    for r in returns:
        z = r - target_mean
        s_pos = max(0.0, s_pos + z - k)
        s_neg = max(0.0, s_neg - z - k)
    threshold = 4.0 * scale
    return {
        "sample_size": len(returns),
        "mean_return": round(mean_val, 6),
        "cusum_neg": round(s_neg, 4),
        "cusum_pos": round(s_pos, 4),
        "threshold": round(threshold, 4),
        "decay_alert": bool(s_neg > threshold and len(returns) >= 8),
    }


def agent_a_ledger_auditor(dsn: str) -> dict[str, Any]:
    if not dsn:
        return {"status": "SKIPPED", "reason": "X01_LEDGER_READER_DSN not configured"}
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        return {"status": "ERROR", "reason": f"psycopg unavailable: {exc}"}

    clean_dsn = dsn.strip().strip("'").strip('"')
    findings: dict[str, Any] = {"status": "OK"}
    try:
        with psycopg.connect(clean_dsn, row_factory=dict_row, connect_timeout=12) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM order_intents
                    WHERE protection_state = 'FLAT_VERIFIED'
                      AND CAST(required_protection_quantity AS NUMERIC) <> 0
                    """
                )
                findings["admission_gate_blocking_intents"] = int(cur.fetchone()["cnt"])

                cur.execute("SELECT COUNT(*) AS cnt FROM order_intents WHERE protection_state = 'FLAT_UNEXPLAINED'")
                findings["flat_unexplained_count"] = int(cur.fetchone()["cnt"])

                cur.execute(
                    """
                    SELECT intent_id, instrument_id, side, state, protection_state, filled_quantity, updated_at
                    FROM order_intents
                    WHERE reduce_only = FALSE
                      AND CAST(filled_quantity AS NUMERIC) > 0
                      AND protection_state NOT IN ('PROTECTED', 'FLAT_VERIFIED', 'FLAT_UNEXPLAINED', 'NOT_APPLICABLE')
                    ORDER BY updated_at DESC
                    LIMIT 5
                    """
                )
                unprot_rows = cur.fetchall()
                findings["unprotected_open_entries"] = len(unprot_rows)
                if unprot_rows:
                    findings["unprotected_intent_details"] = [
                        {
                            "intent_id": str(r.get("intent_id", ""))[:12],
                            "instrument_id": r.get("instrument_id"),
                            "side": r.get("side"),
                            "state": r.get("state"),
                            "protection_state": r.get("protection_state"),
                            "filled_quantity": str(r.get("filled_quantity")),
                        }
                        for r in unprot_rows
                    ]

                cur.execute(
                    """
                    SELECT MAX(updated_at) AS last_ts, COUNT(*) AS total_24h
                    FROM order_intents
                    WHERE updated_at >= EXTRACT(EPOCH FROM NOW()) - 86400
                    """
                )
                row = cur.fetchone()
                last_ts = float(row["last_ts"]) if row and row["last_ts"] is not None else None
                findings["intents_updated_24h"] = int(row["total_24h"] or 0)
                findings["hours_since_last_intent_update"] = (
                    round((_utc_now().timestamp() - last_ts) / 3600.0, 2) if last_ts else None
                )

                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'order_intents'
                    """
                )
                cols = {r["column_name"] for r in cur.fetchall()}
                if "average_fill_price" in cols:
                    cur.execute(
                        """
                        SELECT p.intent_id, p.side, p.average_fill_price AS entry_price,
                               COALESCE(
                                   (SELECT SUM(CAST(c.average_fill_price AS NUMERIC) * CAST(c.filled_quantity AS NUMERIC))
                                           / NULLIF(SUM(CAST(c.filled_quantity AS NUMERIC)), 0)
                                    FROM execution_exit_links l
                                    JOIN order_intents c ON c.intent_id = l.exit_intent_id
                                    WHERE l.parent_intent_id = p.intent_id
                                      AND c.average_fill_price IS NOT NULL
                                      AND CAST(c.filled_quantity AS NUMERIC) > 0),
                                   (SELECT SUM(CAST(c.average_fill_price AS NUMERIC) * CAST(c.filled_quantity AS NUMERIC))
                                           / NULLIF(SUM(CAST(c.filled_quantity AS NUMERIC)), 0)
                                    FROM execution_protection_links l
                                    JOIN order_intents c ON c.intent_id = l.protective_intent_id
                                    WHERE l.parent_intent_id = p.intent_id
                                      AND c.average_fill_price IS NOT NULL
                                      AND CAST(c.filled_quantity AS NUMERIC) > 0)
                               ) AS exit_price
                        FROM order_intents p
                        WHERE p.reduce_only = FALSE
                          AND p.protection_state = 'FLAT_VERIFIED'
                          AND p.average_fill_price IS NOT NULL
                          AND CAST(p.filled_quantity AS NUMERIC) > 0
                        ORDER BY p.updated_at DESC
                        LIMIT 30
                        """
                    )
                    closed = cur.fetchall()
                    returns: list[float] = []
                    for c in closed:
                        if c.get("entry_price") is None or c.get("exit_price") is None:
                            continue
                        ep = float(c["entry_price"])
                        xp = float(c["exit_price"])
                        if ep > 0 and xp > 0:
                            returns.append((xp - ep) / ep if str(c["side"]).upper() == "BUY" else (ep - xp) / ep)
                    findings["cusum_drift"] = compute_cusum_drift(list(reversed(returns)))
                else:
                    findings["cusum_drift"] = {
                        **compute_cusum_drift([]),
                        "note": "cusum_waiting_for_priced_fills",
                    }

                # Watchtower stale (>30m) non-terminal intent & mutation checks across ALL accounts
                cur.execute(
                    """
                    SELECT intent_id, account_id, instrument_id, state, protection_state,
                           ROUND(((EXTRACT(EPOCH FROM NOW()) - updated_at) / 60.0)::numeric, 1) AS age_min
                    FROM order_intents
                    WHERE state IN ('CREATED', 'SUBMITTING', 'UNKNOWN', 'RECONCILING')
                      AND updated_at <= EXTRACT(EPOCH FROM NOW()) - 1800
                    ORDER BY updated_at ASC
                    LIMIT 10
                    """
                )
                stale_intents = cur.fetchall()
                findings["stale_transient_intents_30m"] = [
                    {
                        "intent_id": str(r.get("intent_id", ""))[:12],
                        "account_id": str(r.get("account_id") or ""),
                        "instrument_id": str(r.get("instrument_id") or ""),
                        "state": str(r.get("state") or ""),
                        "protection_state": str(r.get("protection_state") or ""),
                        "age_min": float(r.get("age_min") or 0.0),
                    }
                    for r in stale_intents
                ]

                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.tables
                        WHERE table_schema = current_schema()
                          AND table_name = 'execution_mutations'
                    ) AS has_tbl
                    """
                )
                has_mut_tbl = bool((cur.fetchone() or {}).get("has_tbl"))
                stale_muts = []
                if has_mut_tbl:
                    cur.execute(
                        """
                        SELECT mutation_id, account_id, operation, resource_id, state,
                               ROUND(((EXTRACT(EPOCH FROM NOW()) - updated_at) / 60.0)::numeric, 1) AS age_min
                        FROM execution_mutations
                        WHERE state IN ('SUBMITTING', 'UNKNOWN')
                          AND updated_at <= EXTRACT(EPOCH FROM NOW()) - 1800
                        ORDER BY updated_at ASC
                        LIMIT 10
                        """
                    )
                    stale_muts = [
                        {
                            "mutation_id": str(r.get("mutation_id", ""))[:12],
                            "account_id": str(r.get("account_id") or ""),
                            "operation": str(r.get("operation") or ""),
                            "resource_id": str(r.get("resource_id") or ""),
                            "state": str(r.get("state") or ""),
                            "age_min": float(r.get("age_min") or 0.0),
                        }
                        for r in cur.fetchall()
                    ]
                # F09 infrastructure-blocked aligned signals counter (24h, de-duplicated by instrument & bar)
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.tables
                        WHERE table_schema = current_schema()
                          AND table_name = 'f09_forward_symbol_decisions'
                    ) AS has_f09
                    """
                )
                has_f09_tbl = bool((cur.fetchone() or {}).get("has_f09"))
                infra_blocked_list: list[dict[str, Any]] = []
                if has_f09_tbl:
                    cur.execute(
                        """
                        SELECT column_name
                        FROM information_schema.columns
                        WHERE table_schema = current_schema()
                          AND table_name = 'f09_forward_symbol_decisions'
                        """
                    )
                    f09_cols = {str(r.get("column_name") or "").lower() for r in cur.fetchall()}
                    order_col = next(
                        (col for col in ("decision_id", "id", "created_at_utc", "cycle_id") if col in f09_cols),
                        None,
                    )
                    order_clause = f", d.{order_col} ASC" if order_col else ""
                    cur.execute(
                        f"""
                        SELECT DISTINCT ON (d.account_id, d.instrument_name, d.bar_timestamp_ms)
                               d.symbol, d.bar_timestamp_ms, d.decision, d.reason_code, c.status AS cycle_status, c.payload_json
                        FROM f09_forward_symbol_decisions d
                        JOIN f09_forward_cycles c ON c.cycle_id = d.cycle_id
                        WHERE d.bar_timestamp_ms >= (EXTRACT(EPOCH FROM NOW()) * 1000)::bigint - 86400000
                          AND (d.decision LIKE 'SIGNAL_%' OR d.reason_code = 'MISSED_ENTRY_WINDOW')
                          AND c.executed_count = 0
                        ORDER BY d.account_id, d.instrument_name, d.bar_timestamp_ms{order_clause}
                        """
                    )
                    for r in cur.fetchall():
                        pj = {}
                        try:
                            pj = json.loads(r.get("payload_json") or "{}")
                        except Exception:
                            pj = {}
                        dr = pj.get("daily_risk_guard") or {}
                        c_stat = str(r.get("cycle_status") or "")
                        rc = str(r.get("reason_code") or "")
                        if (dr.get("enforced") and dr.get("allowed") is False) or any(
                            tok in c_stat for tok in ("HALT", "DAILY_RISK", "STALE", "GAP")
                        ):
                            infra_blocked_list.append({
                                "symbol": str(r.get("symbol") or ""),
                                "bar_timestamp_ms": int(r.get("bar_timestamp_ms") or 0),
                                "blocker": str(dr.get("reason") or c_stat),
                            })
                findings["signals_blocked_by_infra"] = len(infra_blocked_list)
                findings["infra_blocked_signals"] = infra_blocked_list[:10]

                # Multi-DB read-only schema parity audit + heartbeat (f09 neondb, f10db, a01db)
                repo_root_str = str(Path(__file__).resolve().parent.parent)
                if repo_root_str not in sys.path:
                    sys.path.insert(0, repo_root_str)
                from scripts.check_schema_parity import check_schema_parity_readonly

                parity_results: dict[str, Any] = {}
                parity_hb: dict[str, Any] = {
                    "checked_at_utc": _utc_now().isoformat(),
                    "f09_ran": False,
                    "x01_ran": False,
                    "f10_ran": False,
                    "a01_ran": False,
                }
                try:
                    parity_results["x01"] = check_schema_parity_readonly(conn, lane="x01")
                    parity_hb["x01_ran"] = True
                except Exception as _sp_exc:
                    parity_results["x01"] = {"ok": False, "status": "SCHEMA_CHECK_ERROR", "error": type(_sp_exc).__name__}

                f09_ro_dsn = (os.getenv("EXECUTION_LEDGER_READONLY_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "").strip().strip("'").strip('"')
                f09_recent: list[dict[str, Any]] = []
                f09_open_vs_flat: list[dict[str, Any]] = []

                def _audit_f09_on_conn(_f09_conn: Any) -> None:
                    nonlocal f09_recent, f09_open_vs_flat
                    with _f09_conn.cursor() as _f09_cur:
                        # B3: F09 cron delay telemetry (cycle_start_utc - bar_close_utc)
                        try:
                            _f09_cur.execute(
                                """
                                SELECT cycle_id, bar_timestamp_ms, spec_id, commit_sha, created_at_utc
                                FROM f09_forward_cycles
                                WHERE bar_timestamp_ms IS NOT NULL
                                ORDER BY created_at_utc DESC
                                LIMIT 42
                                """
                            )
                            f09_recent = [dict(r) for r in _f09_cur.fetchall()]
                            delays: list[float] = []
                            for r in f09_recent:
                                bts = int(r["bar_timestamp_ms"])
                                ts_dt = r.get("created_at_utc")
                                if ts_dt is not None:
                                    bar_close_s = (bts + 14_400_000) / 1000.0
                                    diff_m = (ts_dt.astimezone(timezone.utc).timestamp() - bar_close_s) / 60.0
                                    if -5.0 <= diff_m <= 720.0:
                                        delays.append(max(0.0, diff_m))
                            delays.sort()
                            if delays:
                                p50_m = delays[int(0.5 * (len(delays) - 1))]
                                p90_m = delays[int(0.9 * (len(delays) - 1))]
                                findings["f09_cron_delay"] = {
                                    "n": len(delays),
                                    "p50_delay_min": round(p50_m, 2),
                                    "p90_delay_min": round(p90_m, 2),
                                    "max_delay_min": round(delays[-1], 2),
                                    "p90_alert": p90_m > 10.0,
                                }
                            else:
                                findings["f09_cron_delay"] = {"n": 0, "p90_alert": False}
                        except Exception as _cd_exc:
                            findings["f09_cron_delay"] = {"n": 0, "p90_alert": False, "error": type(_cd_exc).__name__}

                        # Check F09 ledger-open intents vs exchange-flat snapshots across >=2 consecutive cycles
                        try:
                            _f09_cur.execute(
                                """
                                SELECT cycle_id, open_positions_count, payload_json, created_at_utc
                                FROM f09_forward_cycles
                                ORDER BY created_at_utc DESC
                                LIMIT 4
                                """
                            )
                            recent_cyc_rows = [dict(r) for r in _f09_cur.fetchall()]
                            if len(recent_cyc_rows) >= 2:
                                flat_cycles = []
                                for rc in recent_cyc_rows[:2]:
                                    pj = rc.get("payload_json") or {}
                                    if isinstance(pj, str):
                                        try:
                                            pj = json.loads(pj)
                                        except Exception:
                                            pj = {}
                                    open_pos = pj.get("open_positions") or []
                                    open_insts = {str(p.get("instrument_name") or "") for p in open_pos if isinstance(p, dict)}
                                    ts_dt = rc.get("created_at_utc")
                                    flat_cycles.append((ts_dt, int(rc.get("open_positions_count") or 0), open_insts))
                                _f09_cur.execute(
                                    """
                                    SELECT intent_id, client_order_id, instrument_id, side, filled_quantity, protection_state, created_at
                                    FROM order_intents
                                    WHERE account_id = 'deribit_testnet_f09'
                                      AND reduce_only = FALSE
                                      AND CAST(filled_quantity AS NUMERIC) > 0
                                      AND protection_state NOT IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED')
                                    LIMIT 20
                                    """
                                )
                                for oi in _f09_cur.fetchall():
                                    oi_inst = str(oi.get("instrument_id") or "")
                                    oi_ts = float(oi.get("created_at") or 0.0)
                                    consecutive_flat = 0
                                    for ts_dt, op_cnt, op_insts in flat_cycles:
                                        cyc_ts = ts_dt.astimezone(timezone.utc).timestamp() if isinstance(ts_dt, datetime) else 0.0
                                        if cyc_ts > oi_ts + 60.0 and (op_cnt == 0 or oi_inst not in op_insts):
                                            consecutive_flat += 1
                                    if consecutive_flat >= 2:
                                        f09_open_vs_flat.append({
                                            "intent_id": str(oi.get("intent_id") or "")[:12],
                                            "client_order_id": str(oi.get("client_order_id") or ""),
                                            "instrument_id": oi_inst,
                                            "protection_state": str(oi.get("protection_state") or ""),
                                            "consecutive_flat_cycles": consecutive_flat,
                                        })
                        except Exception as _ovf_exc:
                            findings["f09_open_vs_exchange_flat_error"] = type(_ovf_exc).__name__

                if f09_ro_dsn and f09_ro_dsn != clean_dsn:
                    try:
                        with psycopg.connect(f09_ro_dsn, row_factory=dict_row, connect_timeout=10) as f09_conn:
                            f09_conn.read_only = True
                            parity_results["f09"] = check_schema_parity_readonly(f09_conn, lane="f09")
                            parity_hb["f09_ran"] = True
                            _audit_f09_on_conn(f09_conn)
                    except Exception as _f09_exc:
                        parity_results["f09"] = {"ok": False, "status": "SCHEMA_CHECK_ERROR", "error": type(_f09_exc).__name__}
                elif f09_ro_dsn == clean_dsn and f09_ro_dsn:
                    parity_results["f09"] = check_schema_parity_readonly(conn, lane="f09")
                    parity_hb["f09_ran"] = True
                    _audit_f09_on_conn(conn)
                else:
                    # Fail visibly instead of silently auditing X01 DB as if it were F09.
                    parity_results["f09"] = {"ok": False, "status": "MISSING_F09_DSN"}
                    findings["f09_cron_delay"] = {"n": 0, "p90_alert": False, "error": "MISSING_F09_DSN"}
                    findings["f09_open_vs_exchange_flat_error"] = "MISSING_F09_DSN"

                f10_dsn = (os.getenv("F10_LEDGER_READER_DSN") or os.getenv("F10_NEON_DSN") or "").strip().strip("'").strip('"')
                if f10_dsn:
                    try:
                        with psycopg.connect(f10_dsn, row_factory=dict_row, connect_timeout=10) as f10_conn:
                            f10_conn.read_only = True
                            parity_results["f10"] = check_schema_parity_readonly(f10_conn, lane="f10")
                            parity_hb["f10_ran"] = True
                            with f10_conn.cursor() as f10_cur:
                                f10_cur.execute(
                                    "SELECT spec_hash FROM f10_forward_cycles ORDER BY created_at DESC LIMIT 1"
                                )
                                row_f10 = f10_cur.fetchone()
                                if row_f10:
                                    findings["f10_latest_spec_hash"] = str(row_f10.get("spec_hash") or "")
                    except Exception as _f10_exc:
                        parity_results["f10"] = {"ok": False, "status": "SCHEMA_CHECK_ERROR", "error": type(_f10_exc).__name__}

                a01_dsn = (os.getenv("A01_NEON_DSN") or "").strip().strip("'").strip('"')
                if a01_dsn:
                    try:
                        with psycopg.connect(a01_dsn, row_factory=dict_row, connect_timeout=10) as a01_conn:
                            a01_conn.read_only = True
                            parity_results["a01"] = check_schema_parity_readonly(a01_conn, lane="a01")
                            parity_hb["a01_ran"] = True
                            with a01_conn.cursor() as a01_cur:
                                a01_cur.execute(
                                    "SELECT prompt_hash FROM a01_shadow_cycles ORDER BY created_at DESC LIMIT 1"
                                )
                                row_a01 = a01_cur.fetchone()
                                if row_a01:
                                    findings["a01_latest_prompt_hash"] = str(row_a01.get("prompt_hash") or "")
                    except Exception as _a01_exc:
                        parity_results["a01"] = {"ok": False, "status": "SCHEMA_CHECK_ERROR", "error": type(_a01_exc).__name__}

                any_drift = any(r.get("status") == "SCHEMA_DRIFT" for r in parity_results.values())
                findings["schema_parity"] = {
                    "ok": not any_drift and parity_hb["f09_ran"],
                    "status": "SCHEMA_DRIFT" if any_drift else ("OK" if parity_hb["f09_ran"] else "SCHEMA_CHECK_ERROR"),
                    "lanes": parity_results,
                    "missing_tables": [f"{ln}:{t}" for ln, r in parity_results.items() for t in (r.get("missing_tables") or [])],
                    "missing_columns": {f"{ln}.{t}": cols for ln, r in parity_results.items() for t, cols in (r.get("missing_columns") or {}).items()},
                }
                findings["schema_parity_heartbeat"] = parity_hb

                # Hash-drift verification across pinned F09/F10/A01 specs (uses real F09 DB rows)
                hash_mismatches: list[str] = []
                if f09_recent and str(f09_recent[0].get("spec_id") or "") not in {"", "F09_SWING_4H_DONCHIAN_TRAIL_EV_META"}:
                    hash_mismatches.append(f"f09_spec_id={f09_recent[0].get('spec_id')}")
                expected_f10_hash = "4c0d92f77c856946d20f0876b39f5a07b03462d9d22dc3ffd64acecee99bea92"
                if findings.get("f10_latest_spec_hash") and findings["f10_latest_spec_hash"] != expected_f10_hash:
                    hash_mismatches.append(f"f10_spec_hash={findings['f10_latest_spec_hash']}")
                expected_a01_ph = "11adb747656ebff8d7d57c8c899626b37272d5b9be0c8a29b8450b3f9a605604"
                if findings.get("a01_latest_prompt_hash") and findings["a01_latest_prompt_hash"] != expected_a01_ph:
                    hash_mismatches.append(f"a01_prompt_hash={findings['a01_latest_prompt_hash']}")
                findings["hash_drift"] = {"ok": len(hash_mismatches) == 0, "mismatches": hash_mismatches}
                findings["f09_open_vs_exchange_flat"] = f09_open_vs_flat

                findings["stale_unresolved_mutations_30m"] = stale_muts
    except Exception as exc:
        return {"status": "ERROR", "reason": f"Neon read-only audit failed: {exc}"}

    return findings


def agent_b_workflow_and_telemetry_auditor(repo: str, github_token: str) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "OK"}
    scan_path = Path("scan_status.json")
    if scan_path.exists():
        try:
            result["scan_status"] = json.loads(scan_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            result["scan_status_error"] = str(exc)

    archive_dir = Path("data/archives")
    today_file = archive_dir / f"{_utc_now().strftime('%Y-%m-%d')}.json.gz"
    archives = sorted(archive_dir.glob("*.json.gz")) if archive_dir.exists() else []
    result["alt_data_archive"] = {
        "total_snapshots": len(archives),
        "latest_snapshot": archives[-1].name if archives else None,
        "today_present": today_file.exists(),
    }

    if repo and github_token:
        url = f"https://api.github.com/repos/{repo}/actions/runs?per_page=25"
        status, data = _http_json(
            url,
            headers={
                "Authorization": f"Bearer {github_token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if status == 200 and isinstance(data, dict):
            by_workflow: dict[str, dict[str, Any]] = {}
            for r in data.get("workflow_runs", []):
                wf_name = r.get("name", "unknown")
                if wf_name not in by_workflow:
                    by_workflow[wf_name] = {
                        "run_number": r.get("run_number"),
                        "conclusion": r.get("conclusion"),
                        "status": r.get("status"),
                        "created_at": r.get("created_at"),
                        "head_sha": (r.get("head_sha") or "")[:8],
                    }
            result["latest_workflow_runs"] = by_workflow
        else:
            result["github_api_status"] = status
    else:
        result["github_api"] = "SKIPPED"
    return result


def agent_c_render_health_probe(health_url: str) -> dict[str, Any]:
    if not health_url:
        return {"status": "SKIPPED"}
    code, body = _http_json(health_url, timeout=55.0)
    if code != 200:
        code, body = _http_json(health_url, timeout=30.0)
    if isinstance(body, dict):
        sanitized = {k: v for k, v in body.items() if k != "open_watchtower_incidents"}
        snippet_str = str(sanitized)[:160]
    else:
        snippet_str = str(body)[:160]
    return {"url": health_url, "http_status": code, "healthy": code == 200, "snippet": snippet_str}


NEON_FREE_COMPUTE_CUH_LIMIT = 100.0
NEON_FREE_TRANSFER_BYTES_LIMIT = 5_000_000_000  # 5 GB monthly Free plan allowance


def _discover_neon_org_id(hdrs: dict[str, str]) -> str:
    env_org = os.getenv("NEON_ORG_ID", "").strip()
    if env_org:
        return env_org
    status, data = _http_json("https://console.neon.tech/api/v2/users/me/organizations", headers=hdrs, timeout=12.0)
    if status == 200 and isinstance(data, dict):
        orgs = data.get("organizations") or []
        if isinstance(orgs, list):
            for org in orgs:
                if isinstance(org, dict) and org.get("id"):
                    return str(org["id"]).strip()
    return ""


def _parse_neon_project_consumption(proj: Mapping[str, Any]) -> tuple[float, float]:
    """Extract (compute_sec, transfer_bytes) supporting both v2 (compute_unit_seconds) & v1 schemas."""
    compute_sec = 0.0
    transfer_bytes = 0.0
    for period in proj.get("periods") or []:
        if not isinstance(period, Mapping):
            continue
        for row in (period.get("consumption") or []):
            if not isinstance(row, Mapping):
                continue
            for metric in (row.get("metrics") or []):
                if not isinstance(metric, Mapping):
                    continue
                m_name = str(metric.get("metric_name") or "")
                m_val = float(metric.get("value") or 0.0)
                if m_name in {"compute_unit_seconds", "compute_time_seconds"}:
                    compute_sec += m_val
                elif m_name == "public_network_transfer_bytes":
                    transfer_bytes += m_val
    return compute_sec, transfer_bytes


def collect_neon_consumption(
    api_key: str | None = None,
    project_ids: list[str] | None = None,
    *,
    now_utc: datetime | None = None,
    org_id: str | None = None,
) -> dict[str, Any]:
    """Read-only Neon Consumption API probe tracking compute CU-hours (100 CU-h) & egress (5 GB)."""
    token = (os.getenv("NEON_API_KEY", "") if api_key is None else api_key).strip()
    if not token:
        return {"status": "SKIPPED", "reason": "NEON_API_KEY_UNSET", "projects": [], "alerts": []}

    now_dt = now_utc or _utc_now()
    month_start = now_dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    hdrs = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    pids: list[str] = list(project_ids or [])
    if not pids:
        env_list = os.getenv("NEON_PROJECT_IDS", "").strip()
        if env_list:
            pids.extend([x.strip() for x in env_list.split(",") if x.strip()])
        for k in ("NEON_PROJECT_ID_F09", "NEON_PROJECT_ID_F10", "NEON_PROJECT_ID_X01", "NEON_PROJECT_ID_A01"):
            val = os.getenv(k, "").strip()
            if val and val not in pids:
                pids.append(val)

    resolved_org = (org_id if org_id is not None else _discover_neon_org_id(hdrs)).strip()
    base_params: dict[str, str] = {
        "from": month_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "to": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "granularity": "daily",
        "metrics": "compute_unit_seconds,public_network_transfer_bytes",
    }
    if resolved_org:
        base_params["org_id"] = resolved_org
    if pids:
        base_params["project_ids"] = ",".join(pids)

    candidate_urls = [
        "https://console.neon.tech/api/v2/consumption_history/v2/projects?" + urllib.parse.urlencode(base_params),
        "https://console.neon.tech/api/v2/consumption_history/projects?" + urllib.parse.urlencode({
            k: v for k, v in base_params.items() if k != "metrics"
        }),
    ]
    status, data = 0, {}
    for cand_url in candidate_urls:
        status, data = _http_json(cand_url, headers=hdrs, timeout=20.0)
        if status == 200 and isinstance(data, dict):
            break

    projects_out: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []

    if status == 200 and isinstance(data, dict):
        for proj in data.get("projects") or []:
            if not isinstance(proj, dict):
                continue
            pid = str(proj.get("project_id") or "")
            if pids and pid not in pids:
                continue
            compute_sec, transfer_bytes = _parse_neon_project_consumption(proj)
            cu_hours = round(compute_sec / 3600.0, 2)
            compute_pct = round(100.0 * cu_hours / NEON_FREE_COMPUTE_CUH_LIMIT, 1)
            transfer_gb = round(transfer_bytes / 1_000_000_000.0, 3)
            transfer_pct = round(100.0 * transfer_bytes / NEON_FREE_TRANSFER_BYTES_LIMIT, 1)
            max_pct = max(compute_pct, transfer_pct)
            proj_sev = "CRITICAL" if max_pct >= 80.0 else ("WARN" if max_pct >= 60.0 else "OK")
            rec = {
                "project_id": pid,
                "compute_cu_hours": cu_hours,
                "compute_limit_cu_hours": NEON_FREE_COMPUTE_CUH_LIMIT,
                "compute_pct": compute_pct,
                "transfer_gb": transfer_gb,
                "transfer_limit_gb": round(NEON_FREE_TRANSFER_BYTES_LIMIT / 1_000_000_000.0, 1),
                "transfer_pct": transfer_pct,
                "severity": proj_sev,
            }
            projects_out.append(rec)
            if proj_sev in {"WARN", "CRITICAL"}:
                alerts.append(rec)

        overall_status = "CRITICAL" if any(a["severity"] == "CRITICAL" for a in alerts) else ("WARN" if alerts else "OK")
        return {
            "status": overall_status,
            "source": "consumption_history",
            "window_start_utc": month_start.isoformat(),
            "projects": projects_out,
            "alerts": alerts,
        }

    # Per-project metadata fallback (Free plan keys often lack consumption_history_v2 org entitlement)
    for pid in pids[:6]:
        p_code, p_data = _http_json(f"https://console.neon.tech/api/v2/projects/{urllib.parse.quote(pid)}", headers=hdrs, timeout=15.0)
        if p_code == 200 and isinstance(p_data, dict):
            proj_obj = p_data.get("project") if isinstance(p_data.get("project"), dict) else p_data
            compute_sec = float(proj_obj.get("compute_time_seconds") or proj_obj.get("active_time_seconds") or 0.0)
            transfer_bytes = float(proj_obj.get("data_transfer_bytes") or proj_obj.get("public_network_transfer_bytes") or 0.0)
            cu_hours = round(compute_sec / 3600.0, 2)
            compute_pct = round(100.0 * cu_hours / NEON_FREE_COMPUTE_CUH_LIMIT, 1)
            transfer_gb = round(transfer_bytes / 1_000_000_000.0, 3)
            transfer_pct = round(100.0 * transfer_bytes / NEON_FREE_TRANSFER_BYTES_LIMIT, 1)
            max_pct = max(compute_pct, transfer_pct)
            proj_sev = "CRITICAL" if max_pct >= 80.0 else ("WARN" if max_pct >= 60.0 else "OK")
            rec = {
                "project_id": pid,
                "name": str(proj_obj.get("name") or pid),
                "compute_cu_hours": cu_hours,
                "compute_limit_cu_hours": NEON_FREE_COMPUTE_CUH_LIMIT,
                "compute_pct": compute_pct,
                "transfer_gb": transfer_gb,
                "transfer_limit_gb": round(NEON_FREE_TRANSFER_BYTES_LIMIT / 1_000_000_000.0, 1),
                "transfer_pct": transfer_pct,
                "quota_reset_at": proj_obj.get("quota_reset_at"),
                "severity": proj_sev,
            }
            projects_out.append(rec)
            if proj_sev in {"WARN", "CRITICAL"}:
                alerts.append(rec)

    if projects_out:
        overall_status = "CRITICAL" if any(a["severity"] == "CRITICAL" for a in alerts) else ("WARN" if alerts else "OK")
        return {
            "status": overall_status,
            "source": "project_metadata_fallback",
            "consumption_api_http_status": status,
            "window_start_utc": month_start.isoformat(),
            "projects": projects_out,
            "alerts": alerts,
        }

    return {
        "status": "ERROR",
        "http_status": status,
        "reason": f"Neon Consumption API HTTP {status}",
        "projects": [],
        "alerts": [],
    }


def deterministic_judge(bundle: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    structured_issues: list[dict[str, Any]] = []
    severity = "OK"

    def _add_issue(key: str, category: str, sev: str, msg: str) -> None:
        issues.append(msg)
        structured_issues.append({
            "issue_key": key,
            "category": category,
            "severity": sev,
            "message": msg,
        })

    ledger = bundle.get("agent_a_ledger", {})
    if ledger.get("admission_gate_blocking_intents", 0) > 0:
        severity = "CRITICAL"
        _add_issue(
            "ledger:admission_gate_blocking",
            "LEDGER",
            "CRITICAL",
            f"Admission gate blocked by {ledger['admission_gate_blocking_intents']} FLAT_VERIFIED intent(s) with non-zero required_protection_quantity.",
        )
    if ledger.get("unprotected_open_entries", 0) > 0:
        severity = "CRITICAL"
        details = ledger.get("unprotected_intent_details") or []
        if details:
            for d in details:
                iid = str(d.get("intent_id") or "unknown")
                inst = str(d.get("instrument_id") or "")
                _add_issue(
                    f"ledger:unprotected_open:{iid}",
                    "LEDGER",
                    "CRITICAL",
                    f"Unprotected open entry {iid} ({inst} {d.get('side', '')} qty={d.get('filled_quantity', '')}, protection={d.get('protection_state', '')}).",
                )
        else:
            _add_issue(
                "ledger:unprotected_open:aggregate",
                "LEDGER",
                "CRITICAL",
                f"{ledger['unprotected_open_entries']} filled entry intent(s) lack verified protection.",
            )
    if ledger.get("flat_unexplained_count", 0) > 0:
        severity = "CRITICAL"
        _add_issue(
            "ledger:flat_unexplained",
            "LEDGER",
            "CRITICAL",
            f"{ledger['flat_unexplained_count']} FLAT_UNEXPLAINED intent(s) require trade-history audit.",
        )
    if ledger.get("status") == "ERROR":
        severity = "CRITICAL"
        _add_issue(
            "ledger:audit_error",
            "LEDGER",
            "CRITICAL",
            f"Ledger audit error: {ledger.get('reason')}",
        )

    for sm in ledger.get("stale_unresolved_mutations_30m") or []:
        severity = "CRITICAL"
        mid = str(sm.get("mutation_id") or "unknown")
        _add_issue(
            f"ledger:stale_mutation_30m:{mid}",
            "LEDGER",
            "CRITICAL",
            f"Stale non-terminal mutation {mid} ({sm.get('account_id', '')} {sm.get('operation', '')} {sm.get('resource_id', '')} state={sm.get('state', '')}, age={sm.get('age_min', '')}m > 30m).",
        )

    for si in ledger.get("stale_transient_intents_30m") or []:
        severity = "CRITICAL"
        iid = str(si.get("intent_id") or "unknown")
        _add_issue(
            f"ledger:stale_intent_30m:{iid}",
            "LEDGER",
            "CRITICAL",
            f"Stale non-terminal intent {iid} ({si.get('account_id', '')} {si.get('instrument_id', '')} state={si.get('state', '')}, age={si.get('age_min', '')}m > 30m).",
        )

    cusum = ledger.get("cusum_drift", {})
    if cusum.get("decay_alert"):
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:cusum_decay",
            "LEDGER",
            "WARN",
            f"CUSUM decay alert (neg={cusum.get('cusum_neg')} > thr={cusum.get('threshold')}).",
        )

    infra_cnt = int(ledger.get("signals_blocked_by_infra") or 0)
    if infra_cnt > 0:
        severity = "CRITICAL"
        first_blk = (ledger.get("infra_blocked_signals") or [{}])[0]
        _add_issue(
            "ledger:f09_infra_signal_block",
            "LEDGER",
            "CRITICAL",
            f"{infra_cnt} aligned F09 signal(s) blocked by infrastructure gate in last 24h (latest: {first_blk.get('symbol', '?')} -> {first_blk.get('blocker', 'INFRA_BLOCK')}).",
        )

    ovf_list = ledger.get("f09_open_vs_exchange_flat") or []
    if ovf_list:
        severity = "CRITICAL"
        for ovf in ovf_list:
            iid = str(ovf.get("intent_id") or "unknown")
            _add_issue(
                f"ledger:f09_open_vs_exchange_flat:{iid}",
                "LEDGER",
                "CRITICAL",
                (
                    f"F09 ledger-open vs exchange-flat mismatch on {ovf.get('client_order_id') or iid} "
                    f"({ovf.get('instrument_id', '')}, state={ovf.get('protection_state', '')}) across "
                    f"{ovf.get('consecutive_flat_cycles', 2)} consecutive flat cycles."
                ),
            )

    sp = ledger.get("schema_parity") or {}
    sp_hb = ledger.get("schema_parity_heartbeat") or {}
    if sp.get("status") == "SCHEMA_DRIFT":
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:schema_drift",
            "LEDGER",
            "WARN",
            f"SCHEMA_DRIFT detected: missing_tables={sp.get('missing_tables') or []}, missing_columns={sp.get('missing_columns') or {}}.",
        )
    elif sp_hb and not sp_hb.get("f09_ran"):
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:schema_parity_skipped",
            "LEDGER",
            "WARN",
            f"Schema parity heartbeat missing primary f09 check: {sp_hb}.",
        )

    cd = ledger.get("f09_cron_delay") or {}
    if cd.get("p90_alert"):
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:f09_cron_delay_p90",
            "PIPELINES",
            "WARN",
            f"F09 cron delay p90={cd.get('p90_delay_min')}m exceeded 10.0m (n={cd.get('n')}, p50={cd.get('p50_delay_min')}m).",
        )
    elif sp_hb.get("f09_ran") and int(cd.get("n") or 0) == 0 and "f09_cron_delay" in ledger:
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:f09_cron_delay_empty",
            "PIPELINES",
            "WARN",
            f"F09 cron delay telemetry returned n=0 despite f09_ran=True (error={cd.get('error') or 'EMPTY_TABLE'}); verify F09 DB DSN wiring.",
        )

    hd = ledger.get("hash_drift") or {}
    if hd.get("mismatches"):
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "ledger:hash_drift",
            "LEDGER",
            "WARN",
            f"Unexpected spec/prompt hash drift detected: {hd.get('mismatches')}.",
        )

    wf = bundle.get("agent_b_workflows", {}).get("latest_workflow_runs", {})
    for name, info in wf.items():
        conc = str(info.get("conclusion") or "").lower()
        if conc in {"failure", "timed_out", "cancelled"}:
            if severity == "OK":
                severity = "WARN"
            _add_issue(
                f"workflow:failure:{name}",
                "PIPELINES",
                "WARN",
                f"Workflow '{name}' (#{info.get('run_number')}) ended with '{conc}' on {info.get('head_sha')}.",
            )

    arch_info = bundle.get("agent_b_workflows", {}).get("alt_data_archive", {})
    if isinstance(arch_info, dict) and arch_info.get("today_present") is False:
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "alt_data:today_missing",
            "PIPELINES",
            "WARN",
            "Today's alt-data archive snapshot is missing.",
        )

    render = bundle.get("agent_c_render", {})
    if render.get("http_status") not in (None, 200) and render.get("status") != "SKIPPED":
        if severity == "OK":
            severity = "WARN"
        _add_issue(
            "render:health_http",
            "RENDER",
            "WARN",
            f"Render health probe returned HTTP {render.get('http_status')}.",
        )

    neon_q = bundle.get("agent_d_neon_quota", {})
    if isinstance(neon_q, dict) and neon_q.get("status") not in (None, "SKIPPED", "OK"):
        for al in neon_q.get("alerts") or []:
            asev = str(al.get("severity") or "WARN").upper()
            if asev == "CRITICAL":
                severity = "CRITICAL"
            elif severity == "OK":
                severity = "WARN"
            pid = str(al.get("project_id") or "unknown")
            _add_issue(
                f"neon:quota:{pid}",
                "LEDGER",
                asev,
                (
                    f"Neon project {pid} approaching quota: "
                    f"compute={al.get('compute_cu_hours')}/{al.get('compute_limit_cu_hours')} CU-h ({al.get('compute_pct')}%), "
                    f"egress={al.get('transfer_gb')}/{al.get('transfer_limit_gb')} GB ({al.get('transfer_pct')}%)."
                ),
            )
        if neon_q.get("status") == "ERROR" and not (neon_q.get("alerts") or []):
            if severity == "OK":
                severity = "WARN"
            _add_issue(
                "neon:consumption_api_error",
                "LEDGER",
                "WARN",
                f"Neon consumption probe failed: {neon_q.get('reason')}",
            )

    return {
        "severity": severity,
        "summary": "All systems nominal; zero ledger blocks or workflow failures." if not issues else " | ".join(issues),
        "issues": issues,
        "structured_issues": structured_issues,
        "recommended_action": "None required." if not issues else "Inspect flagged component before next scan window.",
        "judge_mode": "deterministic_rules",
    }


def reconcile_issue_lifecycle(
    prior_tracker: Mapping[str, Any] | None,
    structured_issues: list[Mapping[str, Any]],
    scan_ts_utc: str,
) -> dict[str, dict[str, Any]]:
    """Transition resolved issues to RESOLVED automatically while keeping full history."""
    tracker: dict[str, dict[str, Any]] = {}
    if isinstance(prior_tracker, Mapping):
        for k, v in prior_tracker.items():
            if isinstance(v, Mapping):
                tracker[str(k)] = dict(v)

    active_keys: set[str] = set()
    for item in structured_issues:
        key = str(item.get("issue_key") or "").strip()
        if not key:
            continue
        active_keys.add(key)
        existing = tracker.get(key)
        if existing:
            was_resolved = str(existing.get("status", "")).upper() == "RESOLVED"
            existing["status"] = "OPEN"
            existing["severity"] = item.get("severity", existing.get("severity", "WARN"))
            existing["category"] = item.get("category", existing.get("category", "SYSTEM"))
            existing["message"] = item.get("message", existing.get("message", ""))
            existing["last_seen_utc"] = scan_ts_utc
            if was_resolved or not existing.get("incident_started_at_utc"):
                existing["incident_started_at_utc"] = scan_ts_utc
            existing["resolved_at_utc"] = None
            existing["occurrences"] = int(existing.get("occurrences", 1)) + 1
        else:
            tracker[key] = {
                "issue_key": key,
                "status": "OPEN",
                "severity": item.get("severity", "WARN"),
                "category": item.get("category", "SYSTEM"),
                "message": item.get("message", ""),
                "first_seen_utc": scan_ts_utc,
                "incident_started_at_utc": scan_ts_utc,
                "last_seen_utc": scan_ts_utc,
                "resolved_at_utc": None,
                "last_resolved_at_utc": None,
                "occurrences": 1,
            }

    for key, rec in tracker.items():
        if key not in active_keys and str(rec.get("status", "")).upper() != "RESOLVED":
            rec["status"] = "RESOLVED"
            rec["resolved_at_utc"] = scan_ts_utc
            rec["last_resolved_at_utc"] = scan_ts_utc

    return tracker


def gemini_judge(bundle: dict[str, Any], api_key: str, model: str = "gemini-3.8-flash") -> dict[str, Any]:
    base_verdict = deterministic_judge(bundle)
    if not api_key:
        return base_verdict

    prompt = (
        "You are the 'Eye of the Project' — an institutional quantitative trading risk and operations watchtower "
        "for Crypto_AI_bot (Deribit perp execution + Neon Postgres ledger + GitHub Actions + Render dashboard).\n"
        "Analyze the structured telemetry below from Agents A, B, C, and D. Correlate cross-system mismatches.\n"
        "IMPORTANT RULES:\n"
        "1. Never downgrade a deterministic CRITICAL issue.\n"
        "2. Do NOT escalate severity or create new issues for 'open_watchtower_incidents' echoed from Render /health, "
        "because Watchtower itself manages that counter.\n"
        "3. Do NOT upgrade WARN to CRITICAL solely for transient telemetry API probes (e.g. Neon consumption API).\n"
        "Return ONLY valid JSON with keys:\n"
        '{"severity":"OK|WARN|CRITICAL","summary":"1-2 sentence synthesis","issues":["..."],"recommended_action":"concrete step"}\n\n'
        f"TELEMETRY:\n{json.dumps(bundle, default=str)}"
    )
    candidates = list(dict.fromkeys([model, "gemini-3.5-flash-lite"]))
    last_err = ""
    for cand in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent?key={urllib.parse.quote(api_key)}"
        status, resp = _http_json(
            url,
            payload={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            },
            timeout=20.0,
        )
        if status == 200 and isinstance(resp, dict):
            try:
                text = resp["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                # Strict deterministic alerting: LLM may annotate, NEVER change severity or suppress issues
                llm_summary = str(parsed.get("summary") or "").strip()
                llm_action = str(parsed.get("recommended_action") or "").strip()
                return {
                    "severity": base_verdict["severity"],
                    "summary": base_verdict["summary"],
                    "llm_annotation": llm_summary,
                    "issues": list(base_verdict.get("issues") or []),
                    "structured_issues": list(base_verdict.get("structured_issues") or []),
                    "recommended_action": llm_action or base_verdict["recommended_action"],
                    "judge_mode": f"deterministic+gemini_note:{cand}",
                }
            except Exception as exc:
                last_err = f"{cand}:parse_error:{exc}"
        else:
            last_err = f"{cand}:HTTP_{status}"
    if last_err:
        print(f"Gemini watchtower fallback triggered ({last_err}); using deterministic rules.")
    return base_verdict



def format_telegram_html(report: dict[str, Any]) -> str:
    verdict = report.get("verdict", {})
    telemetry = report.get("telemetry", {})
    ledger = telemetry.get("agent_a_ledger", {})
    wf_bundle = telemetry.get("agent_b_workflows", {})
    render = telemetry.get("agent_c_render", {})

    sev = str(verdict.get("severity", "OK")).upper()
    badge = {"OK": "\U0001f7e2 OK", "WARN": "ðŸŸ¡ WARN", "CRITICAL": "ðŸ”´ CRITICAL"}.get(sev, f"âšª {sev}")

    now_utc = _utc_now()
    now_ist = now_utc + timedelta(hours=5, minutes=30)
    ts_line = f"{now_ist.strftime('%Y-%m-%d %H:%M IST')} ({now_utc.strftime('%H:%M UTC')})"

    if ledger.get("status") == "SKIPPED":
        ledger_block = "â€¢ Status: <code>SKIPPED (X01_LEDGER_READER_DSN unset)</code>"
    elif ledger.get("status") == "ERROR":
        ledger_block = f"â€¢ Error: <code>{html.escape(str(ledger.get('reason', 'unknown'))[:120])}</code>"
    else:
        cusum = ledger.get("cusum_drift", {})
        cusum_txt = (
            f"ALERT (neg={cusum.get('cusum_neg')})"
            if cusum.get("decay_alert")
            else f"Healthy (neg={cusum.get('cusum_neg', 0.0)} / thr={cusum.get('threshold', 0.0)})"
        )
        ledger_block = (
            f"â€¢ Gate Blocks: <code>{ledger.get('admission_gate_blocking_intents', 0)}</code> | "
            f"FLAT_UNEXPLAINED: <code>{ledger.get('flat_unexplained_count', 0)}</code>\n"
            f"â€¢ Unprotected Open: <code>{ledger.get('unprotected_open_entries', 0)}</code> | "
            f"24h Intents: <code>{ledger.get('intents_updated_24h', 0)}</code>\n"
            f"â€¢ CUSUM Drift: <code>{html.escape(cusum_txt)}</code>"
        )

    runs = wf_bundle.get("latest_workflow_runs", {})
    if isinstance(runs, dict) and runs:
        failed = [k for k, v in runs.items() if v.get("conclusion") == "failure"]
        wf_txt = f"{len(runs) - len(failed)}/{len(runs)} passing" + (
            f" (Failed: {', '.join(failed[:2])})" if failed else ""
        )
    else:
        wf_txt = "Checked via Actions"

    arch = wf_bundle.get("alt_data_archive", {})
    arch_txt = f"{arch.get('latest_snapshot') or 'none'} (total={arch.get('total_snapshots', 0)})"

    render_code = render.get("http_status", "N/A")
    render_txt = f"HTTP {render_code} {'OK' if render_code == 200 else 'CHECK'}"

    summary = html.escape(str(verdict.get("summary", "")))
    action = html.escape(str(verdict.get("recommended_action", "None required.")))
    engine = html.escape(str(verdict.get("judge_mode", "deterministic")))

    lines = [
        f"ðŸ‘ï¸ <b>EYE OF THE PROJECT â€” {badge}</b>",
        f"<b>Time:</b> <code>{ts_line}</code>",
        f"<b>Engine:</b> <code>{engine}</code>",
        "",
        "<b>ðŸ“Š 1. X01 Ledger &amp; Risk Gate</b>",
        ledger_block,
        "",
        "<b>âš™ï¸ 2. Pipelines &amp; Alt-Data Moat</b>",
        f"â€¢ Workflows: <code>{html.escape(wf_txt)}</code>",
        f"â€¢ Alt-Data Archive: <code>{html.escape(arch_txt)}</code>",
        "",
        "<b>ðŸŒ 3. Render Dashboard</b>",
        f"â€¢ Health Probe: <code>{html.escape(render_txt)}</code>",
        "",
        f"<b>ðŸ§  Synthesis:</b> {summary}",
        f"<b>ðŸŽ¯ Action:</b> <code>{action}</code>",
    ]
    return "\n".join(lines)


def send_telegram_alert(report: dict[str, Any], token: str, chat_id: str) -> bool:
    if not token or not chat_id:
        return False
    msg = format_telegram_html(report)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    status, _ = _http_json(
        url,
        payload={
            "chat_id": chat_id,
            "text": msg,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
    )
    return status == 200


def push_to_dashboard(report: dict[str, Any], push_url: str, secret: str) -> tuple[bool, int]:
    if not push_url:
        return False, 0
    headers = {"X-Eye-Secret": secret} if secret else {}
    status, _ = _http_json(push_url, headers=headers, payload=report, timeout=45.0)
    return status in (200, 201, 204), status




def save_report_to_gist(filename: str, report: dict[str, Any], gist_id: str, token: str) -> tuple[bool, int]:
    """Persist JSON report to a private GitHub Gist so Render survives spin-downs & deploys."""
    if not gist_id or not token:
        return False, 0
    url = f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}"
    body = json.dumps({"files": {filename: {"content": json.dumps(report, indent=2, default=str)}}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "CryptoAIBot-SystemEye/1.2",
        },
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return resp.status in (200, 201), resp.status
    except urllib.error.HTTPError as exc:
        return False, exc.code
    except Exception:
        return False, 0




def append_history_to_gist(report: dict[str, Any], gist_id: str, token: str, max_entries: int = 60) -> tuple[bool, int]:
    """Read-modify-write rolling eye_history.json in the private GitHub Gist."""
    if not gist_id or not token:
        return False, 0
    url = f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
        "User-Agent": "CryptoAIBot-SystemEye/1.3",
    }
    history: list[dict[str, Any]] = []
    try:
        req_get = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req_get, timeout=20.0) as resp:
            if resp.status == 200:
                files = json.loads(resp.read().decode("utf-8", errors="replace")).get("files") or {}
                raw_hist = (files.get("eye_history.json") or {}).get("content")
                if raw_hist:
                    parsed = json.loads(raw_hist)
                    if isinstance(parsed, list):
                        history = parsed
    except Exception:
        history = []

    prior_tracker: dict[str, Any] = {}
    for h in history:
        if isinstance(h, dict) and isinstance(h.get("issue_tracker"), dict):
            prior_tracker.update(h["issue_tracker"])
    local_hist = Path("eye_history.json")
    if not prior_tracker and local_hist.exists():
        try:
            for h in json.loads(local_hist.read_text(encoding="utf-8")):
                if isinstance(h, dict) and isinstance(h.get("issue_tracker"), dict):
                    prior_tracker.update(h["issue_tracker"])
        except Exception:
            pass

    v = report.get("verdict") or {}
    t = report.get("telemetry") or {}
    scan_ts = t.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()
    tracker = reconcile_issue_lifecycle(prior_tracker, v.get("structured_issues") or [], scan_ts)
    report["issue_tracker"] = tracker

    entry = {
        "timestamp_utc": scan_ts,
        "severity": v.get("severity", "OK"),
        "summary": v.get("summary", ""),
        "issues": v.get("issues") or [],
        "structured_issues": v.get("structured_issues") or [],
        "issue_tracker": tracker,
        "recommended_action": v.get("recommended_action", ""),
        "judge_mode": v.get("judge_mode", "deterministic_rules"),
        "agent_a_ledger": t.get("agent_a_ledger") or {},
        "agent_b_workflows": t.get("agent_b_workflows") or {},
        "agent_c_render": t.get("agent_c_render") or {},
    }
    # Deduplicate by timestamp_utc if re-run
    history = [h for h in history if h.get("timestamp_utc") != entry["timestamp_utc"]]
    history.append(entry)
    history = history[-max_entries:]

    Path("eye_history.json").write_text(json.dumps(history, indent=2, default=str), encoding="utf-8")
    body = json.dumps({"files": {"eye_history.json": {"content": json.dumps(history, indent=2, default=str)}}}).encode("utf-8")
    req_patch = urllib.request.Request(url, data=body, headers=headers, method="PATCH")
    try:
        with urllib.request.urlopen(req_patch, timeout=20.0) as resp:
            return resp.status in (200, 201), resp.status
    except urllib.error.HTTPError as exc:
        return False, exc.code
    except Exception:
        return False, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Eye of the Project autonomous watchtower.")
    parser.add_argument("--output", default="eye_report.json", help="Path to write JSON watchtower report.")
    parser.add_argument("--notify-always", action="store_true", help="Send Telegram digest even when severity=OK.")
    args = parser.parse_args()

    bundle = {
        "timestamp_utc": _utc_now().isoformat(),
        "agent_a_ledger": agent_a_ledger_auditor(os.getenv("X01_LEDGER_READER_DSN", "")),
        "agent_b_workflows": agent_b_workflow_and_telemetry_auditor(
            os.getenv("GITHUB_REPOSITORY", "MrZkull/Crypto_AI_bot"),
            os.getenv("GITHUB_TOKEN", ""),
        ),
        "agent_c_render": agent_c_render_health_probe(
            os.getenv("RENDER_HEALTH_URL", "https://crypto-ai-bot-v2-dnug.onrender.com/health")
        ),
        "agent_d_neon_quota": collect_neon_consumption(),
    }
    verdict = gemini_judge(
        bundle,
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=os.getenv("GEMINI_WATCHER_MODEL", "gemini-3.8-flash").strip(),
    )
    local_prior: dict[str, Any] = {}
    gist_id_env = os.getenv("AI_STATE_GIST_ID", "").strip()
    gist_tok_env = os.getenv("AI_STATE_GIST_TOKEN", "").strip()
    if gist_id_env and gist_tok_env:
        try:
            g_url = f"https://api.github.com/gists/{urllib.parse.quote(gist_id_env)}"
            g_req = urllib.request.Request(
                g_url,
                headers={
                    "Authorization": f"Bearer {gist_tok_env}",
                    "Accept": "application/vnd.github+json",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "CryptoAIBot-SystemEye/1.3",
                },
                method="GET",
            )
            with urllib.request.urlopen(g_req, timeout=20.0) as g_resp:
                if g_resp.status == 200:
                    g_files = json.loads(g_resp.read().decode("utf-8", errors="replace")).get("files") or {}
                    raw_h = (g_files.get("eye_history.json") or {}).get("content")
                    if raw_h:
                        for h in json.loads(raw_h):
                            if isinstance(h, dict) and isinstance(h.get("issue_tracker"), dict):
                                local_prior.update(h["issue_tracker"])
        except Exception:
            pass
    if not local_prior and Path("eye_history.json").exists():
        try:
            for h in json.loads(Path("eye_history.json").read_text(encoding="utf-8")):
                if isinstance(h, dict) and isinstance(h.get("issue_tracker"), dict):
                    local_prior.update(h["issue_tracker"])
        except Exception:
            pass
    tracker_now = reconcile_issue_lifecycle(local_prior, verdict.get("structured_issues") or [], bundle["timestamp_utc"])
    report = {"verdict": verdict, "telemetry": bundle, "issue_tracker": tracker_now}
    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

    pushed, push_code = push_to_dashboard(
        report,
        push_url=os.getenv("RENDER_EYE_PUSH_URL", "https://crypto-ai-bot-v2-dnug.onrender.com/api/eye-report").strip(),
        secret=os.getenv("EYE_WEBHOOK_SECRET", "").strip(),
    )
    print(f"Dashboard report pushed: {pushed} (HTTP {push_code})")
    gist_ok, gist_code = save_report_to_gist(
        "eye_report.json",
        report,
        gist_id=os.getenv("AI_STATE_GIST_ID", "").strip(),
        token=os.getenv("AI_STATE_GIST_TOKEN", "").strip(),
    )
    if os.getenv("AI_STATE_GIST_ID", "").strip():
        print(f"Eye Gist persisted: {gist_ok} (HTTP {gist_code})")
    hist_ok, hist_code = append_history_to_gist(
        report,
        gist_id=os.getenv("AI_STATE_GIST_ID", "").strip(),
        token=os.getenv("AI_STATE_GIST_TOKEN", "").strip(),
    )
    if os.getenv("AI_STATE_GIST_ID", "").strip():
        print(f"Eye History Gist persisted: {hist_ok} (HTTP {hist_code})")

    if verdict["severity"] in ("WARN", "CRITICAL") or args.notify_always:
        sent = send_telegram_alert(
            report,
            token=os.getenv("TELEGRAM_TOKEN", "").strip(),
            chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        )
        print(f"Telegram alert dispatched: {sent}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
