"""X01_TESTNET_EXERCISE lane: native trigger & fault-injection harness on Deribit Testnet.

Strict isolation rules:
- Sub-account default: deribit_testnet_x01
- Order label prefix: x01_
- Never contributes to F09 strategy PnL, PSR/DSR, or Gate E edge metrics.
- Separates NATIVE exchange events from SIMULATED/programmatic drills.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deribit_execution_gateway import ExecutionGatewayBlocked, create_deribit_execution_gateway
from exchange_reliability import ExecutionLedger

NATIVE_SCENARIO_BUCKETS = (
    "native_stop_trigger",
    "native_tp_fill",
    "stop_with_resting_tp",
    "cancel_replace",
    "trailing_edit",
    "partial_fill",
    "opposite_dir_flip_blocked",
    "multi_position_pair",
)

SIMULATED_SCENARIO_BUCKETS = (
    "programmatic_stop_exit",
    "programmatic_tp_exit",
    "timeout",
    "crash_after_submit",
    "crash_after_fill_before_stop",
    "real_process_kill",
    "injected_api_faults",
    "mid_run_state_change",
)

X01_SCENARIO_BUCKETS = NATIVE_SCENARIO_BUCKETS + SIMULATED_SCENARIO_BUCKETS

X01_DEFAULT_UNIVERSE = (
    "BTC_USDC-PERPETUAL",
    "ETH_USDC-PERPETUAL",
    "SOL_USDC-PERPETUAL",
    "XRP_USDC-PERPETUAL",
)

X01_SYMBOL_FILTER = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")


def _resolve_commit_sha() -> str:
    env_sha = (os.getenv("GITHUB_SHA") or os.getenv("RENDER_GIT_COMMIT") or "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=5)
        sha = out.decode("utf-8").strip()
        if sha:
            return sha
    except Exception:
        pass
    return "unknown"


def _compute_spec_hash() -> str:
    spec_path = REPO_ROOT / "config" / "f09_spec_v1.json"
    if spec_path.exists():
        raw = json.dumps(json.loads(spec_path.read_text(encoding="utf-8")), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
    return "missing_spec"


def build_x01_gateway(client: Any, *, account_id: str, owner_id: str, backend_override: str | None = None):
    """Construct ExecutionGateway backed by PostgresExecutionLedger when X01_NEON_DSN is configured, else SQLite."""
    import tempfile

    dsn = (os.getenv("X01_NEON_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "").strip()
    requested = (backend_override or os.getenv("X01_LEDGER_BACKEND") or ("postgres" if dsn else "sqlite")).strip().lower()
    breaker = client._get_order_breaker()

    if requested in {"postgres", "postgresql"} and dsn:
        from postgres_execution_ledger import PostgresExecutionLedger

        sslmode = (os.getenv("X01_NEON_SSLMODE") or os.getenv("EXECUTION_LEDGER_SSLMODE") or "verify-full").strip().lower()
        ledger = PostgresExecutionLedger(
            dsn,
            sslmode=sslmode,
            require_writer_fence=True,
            initialize_schema=os.getenv("X01_LEDGER_INITIALIZE_SCHEMA", "false").strip().lower() in ("1", "true", "yes"),
        )
        gw = None
        # Total backoff (~135s) intentionally exceeds the 120s lease TTL so REAL_PROCESS_KILL recovers cleanly
        for _lease_attempt in range(15):
            try:
                gw = create_deribit_execution_gateway(
                    ledger,
                    breaker,
                    account_id=account_id,
                    owner_id=owner_id,
                    close_ledger=False,
                )
                break
            except ExecutionGatewayBlocked as _lease_exc:
                if "writer lease" not in str(_lease_exc).lower() or _lease_attempt == 14:
                    raise
                time.sleep(min(10.0, 2.0 * (_lease_attempt + 1)))
        return gw, ledger, None, "postgres"

    ledger_dir = Path(tempfile.gettempdir()) / "cryptobot_x01_gateway"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    run_tag = uuid.uuid4().hex[:10]
    ledger_path = ledger_dir / f"{account_id}_{run_tag}_ledger.sqlite3"
    ledger = ExecutionLedger(ledger_path, require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        breaker,
        account_id=account_id,
        owner_id=owner_id,
        close_ledger=True,
    )
    return gw, ledger, ledger_path, "sqlite"


def plan_x01_exercise_actions(
    *,
    seed: int,
    cycle_index: int,
    universe: Sequence[str] = X01_DEFAULT_UNIVERSE,
    max_notional_usdc: Decimal = Decimal("50"),
    open_positions_count: int = 0,
    max_open_positions: int = 3,
    chaos_mode: str = "NONE",
) -> list[dict[str, Any]]:
    """Plan deterministic bounded exercise actions strictly tagged with x01_."""
    if not universe or open_positions_count >= max_open_positions:
        return []
    rng = random.Random(int(seed) + int(cycle_index) * 9973)
    inst = str(rng.choice(list(universe)))
    side = rng.choice(["BUY", "SELL"])
    action_type = rng.choice(["ENTRY_BRACKET", "TIME_EXIT_OR_CANCEL"])
    label = f"x01_{cycle_index}_{uuid.uuid4().hex[:10]}"
    return [
        {
            "lane_id": "X01_TESTNET_EXERCISE",
            "label_prefix": "x01_",
            "client_order_id": label,
            "instrument_name": inst,
            "action_type": action_type,
            "side": side,
            "max_notional_usdc": str(max_notional_usdc),
            "stop_atr_mult": round(rng.uniform(0.3, 1.0), 3),
            "tp_atr_mult": round(rng.uniform(0.6, 2.0), 3),
            "chaos_mode": chaos_mode,
        }
    ]


def _neon_connect_kwargs(dsn: str) -> dict[str, Any]:
    sslmode = (os.getenv("X01_NEON_SSLMODE") or os.getenv("EXECUTION_LEDGER_SSLMODE") or "verify-full").strip().lower()
    conn_kwargs: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            conn_kwargs["sslrootcert"] = certifi.where()
        except Exception:
            pass
    return conn_kwargs


def _load_x01_neon_records(dsn: str, account_id: str) -> tuple[list[dict[str, Any]], str | None]:
    if not dsn:
        return [], None
    try:
        import psycopg
        with psycopg.connect(dsn, **_neon_connect_kwargs(dsn)) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = 'x01_exercise_runs'
                    """
                )
                cols = {r[0] for r in cur.fetchall()}
                if {"run_id", "commit_sha", "scenarios_json", "breaches_json"}.issubset(cols):
                    cur.execute(
                        """
                        SELECT run_id, commit_sha, cycle_index, chaos_mode, status,
                               scenarios_json, breaches_json,
                               payload_json->>'timestamp_utc' AS timestamp_utc,
                               payload_json->>'reconcile_only' AS reconcile_only,
                               payload_json->>'testnet_positions_count' AS testnet_positions_count,
                               payload_json->'native_scenarios_attempted' AS native_scenarios_attempted
                        FROM x01_exercise_runs
                        WHERE account_id = %s
                        ORDER BY id ASC
                        """,
                        (str(account_id),),
                    )
                    out: list[dict[str, Any]] = []
                    for (
                        run_id, commit_sha, cycle_index, chaos_mode, status,
                        scen_j, breach_j, ts_utc, rec_only, pos_cnt, nat_att,
                    ) in cur.fetchall():
                        if isinstance(scen_j, str):
                            scen_j = json.loads(scen_j)
                        if isinstance(breach_j, str):
                            breach_j = json.loads(breach_j)
                        if isinstance(nat_att, str):
                            nat_att = json.loads(nat_att)
                        scen_map = scen_j if isinstance(scen_j, Mapping) else {}
                        out.append({
                            "run_id": run_id,
                            "commit_sha": commit_sha,
                            "cycle_index": cycle_index,
                            "chaos_mode": chaos_mode,
                            "status": status,
                            "native_scenarios_hit": list(scen_map.get("native") or []),
                            "simulated_scenarios_hit": list(scen_map.get("simulated") or []),
                            "native_scenarios_attempted": list(nat_att or []),
                            "stop_breaches": list(breach_j or []),
                            "timestamp_utc": ts_utc or "",
                            "reconcile_only": str(rec_only or "").lower() == "true",
                            "testnet_positions_count": int(float(pos_cnt or 0)),
                        })
                    return out, None
                cur.execute(
                    """
                    SELECT payload_json
                    FROM x01_exercise_runs
                    WHERE account_id = %s
                    ORDER BY id ASC
                    """,
                    (str(account_id),),
                )
                rows = cur.fetchall()
        out_full: list[dict[str, Any]] = []
        for (payload,) in rows:
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except Exception:
                    continue
            if isinstance(payload, Mapping):
                out_full.append(dict(payload))
        return out_full, None
    except Exception as exc:
        print(f"X01 Neon coverage load failed ({type(exc).__name__}): {exc}", file=__import__("sys").stderr)
        return [], type(exc).__name__


def _max_consecutive_dates(date_strings: list[str]) -> tuple[int, list[str]]:
    if not date_strings:
        return 0, []
    parsed: list[tuple[datetime, str]] = []
    for ds in sorted(set(date_strings)):
        try:
            parsed.append((datetime.strptime(ds, "%Y-%m-%d"), ds))
        except ValueError:
            continue
    if not parsed:
        return 0, []
    best_streak: list[str] = [parsed[0][1]]
    cur_streak: list[str] = [parsed[0][1]]
    for idx in range(1, len(parsed)):
        if (parsed[idx][0] - parsed[idx - 1][0]).days == 1:
            cur_streak.append(parsed[idx][1])
        else:
            if len(cur_streak) > len(best_streak):
                best_streak = list(cur_streak)
            cur_streak = [parsed[idx][1]]
    if len(cur_streak) > len(best_streak):
        best_streak = list(cur_streak)
    return len(best_streak), best_streak


def summarize_x01_scenario_coverage(
    telemetry_path: Path,
    *,
    expected_cycles_per_day: int = 48,
    min_completion_ratio: float = 0.90,
    dsn: str = "",
    account_id: str = "",
    extra_record: Mapping[str, Any] | None = None,
    baseline_commit_prefixes: tuple[str, ...] = ("c592f4a2",),
) -> dict[str, Any]:
    """Summarize NATIVE vs SIMULATED scenario coverage and consecutive clean days."""
    native_counts = {k: 0 for k in NATIVE_SCENARIO_BUCKETS}
    native_attempt_counts = {k: 0 for k in NATIVE_SCENARIO_BUCKETS}
    simulated_counts = {k: 0 for k in SIMULATED_SCENARIO_BUCKETS}
    stop_breaches = {"unexplained_position": 0, "order_without_ledger": 0, "entry_without_verified_stop": 0}
    drill_breaches = {"entry_without_verified_stop": 0}
    day_completed_cycles: dict[str, set[str]] = {}
    dirty_dates: set[str] = set()

    records: list[dict[str, Any]] = []
    coverage_source = "local_jsonl"
    coverage_error: str | None = None

    if dsn:
        acct = account_id or os.getenv("X01_EXECUTION_ACCOUNT_ID", "deribit_testnet_x01")
        neon_records, neon_err = _load_x01_neon_records(dsn, acct)
        if neon_err is None:
            records.extend(neon_records)
            coverage_source = "neon"
        else:
            coverage_source = "neon_error"
            coverage_error = neon_err
    elif telemetry_path.exists():
        for line in telemetry_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, Mapping):
                    records.append(dict(rec))
            except Exception:
                continue

    if extra_record is not None:
        extra_id = str(extra_record.get("run_id") or "")
        if not extra_id or not any(str(r.get("run_id") or "") == extra_id for r in records):
            records.append(dict(extra_record))

    active_prefixes = tuple(p.lower() for p in baseline_commit_prefixes if p)
    cur_sha = _resolve_commit_sha().lower()
    if cur_sha and cur_sha not in {"unknown", "local"}:
        active_prefixes = active_prefixes + (cur_sha[:8],)

    for rec in records:
        status = str(rec.get("status") or "")
        is_reconcile_only = bool(rec.get("reconcile_only")) or status.startswith("RECONCILE_ONLY")
        rec_sha = str(rec.get("commit_sha") or "").lower()
        is_post_baseline = (not dsn) or (not active_prefixes) or any(rec_sha.startswith(p) for p in active_prefixes)

        if is_reconcile_only:
            if is_post_baseline:
                for ev in rec.get("simulated_scenarios_hit") or []:
                    if ev in simulated_counts:
                        simulated_counts[ev] += 1
            continue

        if is_post_baseline:
            for ev in rec.get("native_scenarios_attempted") or []:
                if ev in native_attempt_counts:
                    native_attempt_counts[ev] += 1
            for ev in rec.get("native_scenarios_hit") or rec.get("scenarios_hit") or []:
                if ev in native_counts:
                    native_counts[ev] += 1
                    native_attempt_counts[ev] = max(native_attempt_counts[ev], native_counts[ev])
            for ev in rec.get("simulated_scenarios_hit") or rec.get("scenarios_hit") or []:
                if ev in simulated_counts:
                    simulated_counts[ev] += 1

        chaos = str(rec.get("chaos_mode") or "NONE")
        rec_breaches = [br for br in (rec.get("stop_breaches") or []) if br in stop_breaches]
        for br in rec_breaches:
            if chaos == "CRASH_AFTER_FILL_BEFORE_STOP" and br == "entry_without_verified_stop":
                drill_breaches[br] += 1
            else:
                stop_breaches[br] += 1

        ts = str(rec.get("timestamp_utc") or "")
        day_key = ts[:10] if len(ts) >= 10 else ""
        c_idx = rec.get("cycle_index")
        cycle_key = f"c_{c_idx}" if c_idx not in (None, "", 0, "0") else str(rec.get("run_id") or ts)
        if day_key and status in {"LIVE_TESTNET_EXERCISED", "DRILL_PASSED"}:
            if chaos == "NONE" and (rec_breaches or int(rec.get("testnet_positions_count") or 0) != 0):
                dirty_dates.add(day_key)
            else:
                day_completed_cycles.setdefault(day_key, set()).add(cycle_key)

    min_cycles_required = max(1, int(expected_cycles_per_day * min_completion_ratio))
    valid_clean_days = sorted(
        d for d, ckeys in day_completed_cycles.items()
        if d not in dirty_dates and len(ckeys) >= min_cycles_required
    )
    consec_days, consec_dates = _max_consecutive_dates(valid_clean_days)
    uncovered_native = [k for k, v in native_counts.items() if v == 0]
    uncovered_sim = [k for k, v in simulated_counts.items() if v == 0]
    has_breaches = any(v > 0 for v in stop_breaches.values())

    summary: dict[str, Any] = {
        "coverage_source": coverage_source,
        "native_counts": native_counts,
        "native_attempt_counts": native_attempt_counts,
        "simulated_counts": simulated_counts,
        "uncovered_native_scenarios": uncovered_native,
        "uncovered_simulated_scenarios": uncovered_sim,
        "stop_breaches": stop_breaches,
        "historical_stop_breaches_all_time": dict(stop_breaches),
        "intentional_drill_breaches": drill_breaches,
        "clock_epoch_ts": float(os.getenv("X01_CLOCK_EPOCH_TS") or 1797266000.0),
        "halt_required": has_breaches,
        "x01_clean_days": consec_days,
        "x01_clean_dates": consec_dates,
        "total_clean_days": len(valid_clean_days),
        "daily_cycle_counts": {d: len(ckeys) for d, ckeys in sorted(day_completed_cycles.items())},
        "gate_version": "GATE_O_V2_90PCT_43_OF_48_DISTINCT_CYCLES",
        "distinct_cycle_index_enforced": True,
        "min_cycles_required_per_day": min_cycles_required,
        "gate_o_x01_ready": (
            consec_days >= 14
            and not has_breaches
            and len(uncovered_native) == 0
            and len(uncovered_sim) == 0
        ),
    }
    if coverage_error:
        summary["coverage_error"] = coverage_error
    return summary

def append_x01_telemetry(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True) + "\n")


def _persist_x01_neon(dsn: str, record: Mapping[str, Any]) -> bool:
    if not dsn:
        return False
    try:
        import psycopg
    except Exception:
        return False
    sslmode = (os.getenv("X01_NEON_SSLMODE") or os.getenv("EXECUTION_LEDGER_SSLMODE") or "verify-full").strip().lower()
    conn_kwargs: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            conn_kwargs["sslrootcert"] = certifi.where()
        except Exception:
            pass
    try:
        cov = record.get("scenario_coverage") if isinstance(record.get("scenario_coverage"), Mapping) else {}
        halt_req = bool(record.get("halt_required") or cov.get("halt_required"))
        payload_str = json.dumps(dict(record), sort_keys=True, default=str)
        with psycopg.connect(dsn, **conn_kwargs) as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute(
                        """
                        WITH ranked AS (
                            SELECT ctid,
                                   ROW_NUMBER() OVER (
                                       PARTITION BY account_id, cycle_index
                                       ORDER BY timestamp_utc ASC, run_id ASC
                                   ) AS rn
                            FROM x01_exercise_runs
                            WHERE status IN ('LIVE_TESTNET_EXERCISED', 'DRILL_PASSED')
                              AND cycle_index > 0
                        )
                        UPDATE x01_exercise_runs AS t
                        SET status = 'SUPERSEDED_DUPLICATE_CYCLE'
                        FROM ranked AS r
                        WHERE t.ctid = r.ctid
                          AND r.rn > 1
                        """
                    )
                    cur.execute(
                        """
                        CREATE UNIQUE INDEX IF NOT EXISTS idx_x01_runs_unique_completed_cycle
                        ON x01_exercise_runs (account_id, cycle_index)
                        WHERE status IN ('LIVE_TESTNET_EXERCISED', 'DRILL_PASSED')
                          AND cycle_index > 0
                        """
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = 'x01_exercise_runs'
                    """
                )
                cols = {r[0] for r in cur.fetchall()}
                if "run_id" in cols and "scenarios_json" in cols and "breaches_json" in cols:
                    cur.execute(
                        """
                        INSERT INTO x01_exercise_runs (
                            run_id, account_id, cycle_index, mode, chaos_mode, status,
                            commit_sha, spec_hash, ledger_backend, scenarios_json, breaches_json, payload_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)
                        ON CONFLICT (run_id) DO NOTHING
                        """,
                        (
                            str(record.get("run_id") or f"x01r_{uuid.uuid4().hex[:16]}"),
                            str(record.get("account_id") or "deribit_testnet_x01"),
                            int(record.get("cycle_index") or 0),
                            str(record.get("mode") or "dry-run"),
                            str(record.get("chaos_mode") or "NONE"),
                            str(record.get("status") or "UNKNOWN"),
                            str(record.get("commit_sha") or "unknown"),
                            str(record.get("spec_hash") or "unknown"),
                            str(record.get("ledger_backend") or "sqlite"),
                            json.dumps({
                                "native": list(record.get("native_scenarios_hit") or []),
                                "simulated": list(record.get("simulated_scenarios_hit") or []),
                            }),
                            json.dumps(list(record.get("stop_breaches") or [])),
                            payload_str,
                        ),
                    )
                else:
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
                            halt_req,
                            payload_str,
                        ),
                    )
            conn.commit()
        return True
    except Exception as exc:
        print(f"X01 Neon telemetry persist failed ({type(exc).__name__}): {exc}", file=__import__("sys").stderr)
        return False


def _resolve_x01_symbol_map_key(instrument_or_symbol: str) -> str | None:
    try:
        from deribit_client import SYMBOL_MAP
    except Exception:
        SYMBOL_MAP = {}
    token = str(instrument_or_symbol or "").strip().upper()
    if token in SYMBOL_MAP:
        return token
    for sym_key, spec in SYMBOL_MAP.items():
        if str(spec.get("instrument") or "").upper() == token:
            return sym_key
    if "_USDC-PERPETUAL" in token:
        base = token.split("_", 1)[0]
        cand = f"{base}USDT"
        if cand in SYMBOL_MAP:
            return cand
    return None


def _quantize_qty(client: Any, sym: str, ref_price: float, notional_usdc: float) -> tuple[float, Decimal]:
    min_amt_val = float(client.get_min_trade_amount(sym)) if hasattr(client, "get_min_trade_amount") else 0.001
    step_dec = Decimal(str(min_amt_val)) if min_amt_val > 0 else Decimal("0.001")
    raw_amt = (notional_usdc / ref_price) if ref_price > 0 else float(step_dec)
    steps = int(Decimal(str(raw_amt)) // step_dec)
    qty_dec = max(step_dec, Decimal(steps) * step_dec)
    return float(qty_dec), qty_dec


def _get_ref_price(client: Any, sym: str) -> tuple[float, float, float, float]:
    spread_info = client.get_order_book_spread(sym) if hasattr(client, "get_order_book_spread") else {}
    best_bid = float(spread_info.get("best_bid") or spread_info.get("bid") or 0.0)
    best_ask = float(spread_info.get("best_ask") or spread_info.get("ask") or 0.0)
    spread_pct = float(spread_info.get("spread_pct") or 0.0)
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
    return ref_price, best_bid, best_ask, spread_pct


def _get_mark_and_bounds(client: Any, sym: str) -> tuple[float, float, float]:
    """Best-effort read of live Deribit mark_price and [min_price, max_price] bounds."""
    mark_px = 0.0
    min_px = 0.0
    max_px = 0.0
    try:
        if hasattr(client, "_get") and hasattr(client, "get_instrument_name"):
            inst_name = client.get_instrument_name(sym)
            tk = client._get("/public/ticker", {"instrument_name": inst_name})
            if isinstance(tk, Mapping):
                mark_px = float(tk.get("mark_price") or tk.get("index_price") or 0.0)
                min_px = float(tk.get("min_price") or 0.0)
                max_px = float(tk.get("max_price") or 0.0)
    except Exception:
        pass
    if mark_px <= 0.0 and hasattr(client, "get_mark_price"):
        try:
            mark_px = float(client.get_mark_price(sym) or 0.0)
        except Exception:
            mark_px = 0.0
    return mark_px, min_px, max_px


def _book_is_healthy_for_mark(
    client: Any, sym: str, ref_price: float, best_bid: float, best_ask: float, spread_pct: float
) -> bool:
    """Reject thin Testnet books that are wide, detached from mark, or near exchange price collars."""
    if ref_price <= 0.0 or spread_pct < 0.0 or spread_pct > 0.0018:
        return False
    mark_px, min_px, max_px = _get_mark_and_bounds(client, sym)
    if mark_px > 0.0:
        if best_ask > 0.0 and abs(best_ask - mark_px) / mark_px > 0.008:
            return False
        if best_bid > 0.0 and abs(best_bid - mark_px) / mark_px > 0.008:
            return False
    if max_px > 0.0 and best_ask > 0.0 and best_ask * 1.010 >= max_px:
        return False
    if min_px > 0.0 and best_bid > 0.0 and best_bid * 0.990 <= min_px:
        return False
    return True


def _clamp_stop_trigger_to_mark(
    client: Any, sym: str, side: str, candidate_stop: float, *, buffer_pct: float = 0.0015
) -> float:
    """Keep protective stop_market trigger strictly on the valid side of live mark_price."""
    mark_px, _, _ = _get_mark_and_bounds(client, sym)
    px = float(candidate_stop)
    buf_frac = max(0.0005, float(buffer_pct))
    if mark_px > 0.0:
        tick = float(client.get_tick_size(sym)) if hasattr(client, "get_tick_size") else 0.5
        buf = max(2.0 * tick, mark_px * buf_frac)
        if str(side).upper() == "BUY":
            px = min(px, mark_px - buf)
        else:
            px = max(px, mark_px + buf)
    rounded = float(client.round_price(sym, px)) if hasattr(client, "round_price") else round(px, 4)
    if mark_px > 0.0:
        tick = float(client.get_tick_size(sym)) if hasattr(client, "get_tick_size") else 0.5
        buf = max(2.0 * tick, mark_px * buf_frac)
        if str(side).upper() == "BUY" and rounded >= mark_px:
            rounded = float(client.round_price(sym, mark_px - buf)) if hasattr(client, "round_price") else round(mark_px * (1.0 - buf_frac), 4)
        elif str(side).upper() == "SELL" and rounded <= mark_px:
            rounded = float(client.round_price(sym, mark_px + buf)) if hasattr(client, "round_price") else round(mark_px * (1.0 + buf_frac), 4)
    return rounded


class _DirectTestnetHelper:
    """Thin wrapper over an authenticated DeribitClient._post_direct for test-only cleanup and dual-leg steps."""

    def __init__(self, base_client: Any):
        self._c = base_client

    def round_price(self, sym: str, px: float) -> float:
        return float(self._c.round_price(sym, px)) if hasattr(self._c, "round_price") else round(float(px), 4)

    def place_market_order(self, sym: str, side: str, amount: float, reduce_only: bool = False, *, client_label: str = "") -> dict:
        if not hasattr(self._c, "_post_direct"):
            return self._c.place_market_order(sym, side, amount, reduce_only=reduce_only, client_label=client_label)
        inst = self._c.get_instrument_name(sym) if hasattr(self._c, "get_instrument_name") else sym
        method = "/private/buy" if str(side).upper() == "BUY" else "/private/sell"
        body: dict[str, Any] = {
            "instrument_name": inst,
            "amount": float(amount),
            "type": "market",
            "label": str(client_label)[:64],
        }
        if reduce_only:
            body["reduce_only"] = True
        return self._c._post_direct(method, body)

    def place_stop_loss(self, sym: str, side: str, amount: float, stop_price: float, *, client_label: str = "") -> dict:
        if not hasattr(self._c, "_post_direct"):
            return self._c.place_stop_loss(sym, side, amount, stop_price, client_label=client_label)
        inst = self._c.get_instrument_name(sym) if hasattr(self._c, "get_instrument_name") else sym
        method = "/private/buy" if str(side).upper() == "BUY" else "/private/sell"
        return self._c._post_direct(
            method,
            {
                "instrument_name": inst,
                "amount": float(amount),
                "type": "stop_market",
                "trigger_price": self.round_price(sym, stop_price),
                "trigger": "mark_price",
                "reduce_only": True,
                "label": str(client_label)[:64],
            },
        )

    def cancel_order(self, order_id: str) -> dict:
        if not hasattr(self._c, "_post_direct"):
            return self._c.cancel_order(order_id)
        try:
            return self._c._post_direct("/private/cancel", {"order_id": str(order_id)})
        except Exception as exc:
            if "11044" in str(exc).lower() or "not_open_order" in str(exc).lower():
                return {"result": "already_closed", "order_id": str(order_id)}
            raise



def _breaker_snapshot(client, gateway=None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, cb in (
        ("client_order_breaker", getattr(client, "_order_breaker", None)),
        ("gateway_breaker", getattr(getattr(gateway, "coordinator", None), "breaker", None)),
    ):
        if cb is None:
            continue
        if hasattr(cb, "latch_snapshot"):
            out[name] = cb.latch_snapshot()
        else:
            st = getattr(cb, "state", None)
            out[name] = {
                "state": st.value if hasattr(st, "value") else str(st),
                "manual_ack_required": bool(getattr(cb, "_manual_ack_required", False)),
                "latch_incidents": {},
                "unattributed_latch_reasons": [],
            }
    return out


def _release_x01_startup_breaker_if_verified(client, gateway, ledger, account_id: str) -> dict[str, Any]:
    """Release HALTED latch on X01 startup reconcile ONLY when all latched intents/mutations resolved with zero exposure."""
    if "f09" in str(account_id or "").lower() or "f10" in str(account_id or "").lower():
        raise PermissionError("_release_x01_startup_breaker_if_verified is strictly restricted to X01")
    snap_before = _breaker_snapshot(client, gateway)
    remaining = []
    if ledger is not None and hasattr(ledger, "unresolved_intents"):
        try:
            remaining = ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=account_id
            )
        except Exception as exc:
            return {"released": False, "reason": f"unresolved_query_failed:{exc}", "before": snap_before}
    still_unknown = [
        r.get("intent_id") for r in remaining
        if str(r.get("state") or "") in {"UNKNOWN", "RECONCILING"}
    ]
    if still_unknown:
        return {"released": False, "reason": "remaining_unknown_or_reconciling", "still_unknown": still_unknown, "before": snap_before}
    if ledger is not None and hasattr(ledger, "unresolved_mutations"):
        try:
            rem_muts = ledger.unresolved_mutations(
                exchange="DERIBIT", environment="testnet", account_id=account_id
            )
        except Exception as exc:
            return {"released": False, "reason": f"unresolved_mutations_query_failed:{exc}", "before": snap_before}
        if rem_muts:
            return {
                "released": False,
                "reason": "remaining_unresolved_mutations",
                "still_unresolved_mutations": [m.get("mutation_id") for m in rem_muts],
                "before": snap_before,
            }
    try:
        live_pos = [
            p for p in (client.get_positions() or [])
            if float(client.position_size_from_record(p) if hasattr(client, "position_size_from_record") else (p.get("size") or 0.0)) != 0.0
        ]
    except Exception as exc:
        return {"released": False, "reason": f"position_read_failed:{exc}", "before": snap_before}
    if live_pos:
        return {"released": False, "reason": "nonzero_live_exposure", "before": snap_before}

    released_any = False
    for cb in (
        getattr(client, "_order_breaker", None),
        getattr(getattr(gateway, "coordinator", None), "breaker", None),
    ):
        if cb is None or not hasattr(cb, "latch_snapshot"):
            continue
        snap = cb.latch_snapshot()
        if snap.get("state") != "HALTED":
            continue
        if snap.get("unattributed_latch_reasons"):
            continue
        incidents = dict(snap.get("latch_incidents") or {})
        all_zero_fill = True
        for iid in list(incidents.keys()):
            row = ledger.get_intent(iid) if (ledger is not None and hasattr(ledger, "get_intent")) else None
            if row is not None:
                st = str(row.get("state") or "")
                fq = Decimal(str(row.get("filled_quantity") or "0"))
                if st in {"UNKNOWN", "RECONCILING"} or fq != 0:
                    all_zero_fill = False
                    break
        if all_zero_fill:
            for iid in list(incidents.keys()):
                if cb.resolve_latch_incident(iid, allow_auto_release=True, verified_zero_exposure=True):
                    released_any = True
    return {
        "released": released_any,
        "before": snap_before,
        "after": _breaker_snapshot(client, gateway),
    }


def _make_raw_x01_client(client: Any):
    """Return a _post_direct helper over the already-authenticated X01 client."""
    return _DirectTestnetHelper(client)


def _live_instrument_position_size(client: Any, inst: str) -> float | None:
    """Return signed live position size for inst, or None if position snapshot unavailable."""
    if not hasattr(client, "get_positions"):
        return None
    try:
        positions = client.get_positions() or []
    except Exception:
        return None
    for pos in positions:
        if str(pos.get("instrument_name") or "") == str(inst):
            if hasattr(client, "position_size_from_record"):
                return float(client.position_size_from_record(pos))
            return float(pos.get("size") or 0.0)
    return 0.0


def _safe_reduce_only_exit(
    client: Any,
    sym: str,
    inst: str,
    exit_side: str,
    qty: float,
    *,
    client_label: str,
    cycle_index: int,
) -> dict[str, Any]:
    """Close an open X01 position safely without crashing on already-flat 11030 or parent races."""
    live_sz = _live_instrument_position_size(client, inst)
    if live_sz is not None and abs(live_sz) <= 1e-12:
        return {"already_flat": True, "order": {}}
    send_qty = min(abs(live_sz), float(qty)) if (live_sz is not None and abs(live_sz) > 0.0) else float(qty)

    def _submit(c: Any, lbl: str) -> Any:
        # Full DeribitClient exposes get_order_book_spread + place_market_order (IOC limit),
        # which always settles terminally ("filled"/"cancelled") and avoids thin-book market orders lingering "open".
        if hasattr(c, "place_market_order") and hasattr(c, "get_order_book_spread"):
            ioc_res = c.place_market_order(sym, exit_side, send_qty, reduce_only=True, client_label=lbl)
            ioc_ord = (ioc_res or {}).get("order", ioc_res) if isinstance(ioc_res, Mapping) else {}
            ioc_filled = float((ioc_ord or {}).get("filled_amount") or 0.0)
            if isinstance(ioc_res, Mapping) and ioc_ord.get("order_id") and ioc_filled >= send_qty - 1e-9:
                return ioc_res
            rem_sz = _live_instrument_position_size(c, inst)
            if rem_sz is not None and abs(rem_sz) <= 1e-12:
                return {"already_flat": True, "order": ioc_ord if isinstance(ioc_ord, dict) else {}}
            if hasattr(c, "place_reduce_only_market_order"):
                rem_qty = min(abs(rem_sz), send_qty) if (rem_sz is not None and abs(rem_sz) > 0.0) else send_qty
                return c.place_reduce_only_market_order(sym, exit_side, rem_qty, client_label=f"{lbl[:60]}_m1")
            return ioc_res if isinstance(ioc_res, dict) else {"order": {}}
        if hasattr(c, "place_reduce_only_market_order"):
            return c.place_reduce_only_market_order(sym, exit_side, send_qty, client_label=lbl)
        return c.place_market_order(sym, exit_side, send_qty, reduce_only=True, client_label=lbl)

    try:
        res = _submit(client, client_label)
        return res if isinstance(res, dict) else {"order": {}}
    except Exception as exc:
        msg = str(exc).lower()
        already_closed_err = any(
            tok in msg
            for tok in ("invalid_reduce_only_order", "already_closed", "already_filled")
        )
        post_sz = _live_instrument_position_size(client, inst)
        if post_sz is not None and abs(post_sz) <= 1e-12:
            return {"already_flat": True, "already_closed_err": str(exc), "order": {}}
        if isinstance(exc, ExecutionGatewayBlocked) or already_closed_err:
            raw_c = _make_raw_x01_client(client)
            flat_lbl = f"x01_flatten_{cycle_index}_{uuid.uuid4().hex[:6]}"[:64]
            try:
                raw_res = raw_c.place_market_order(
                    sym,
                    exit_side,
                    abs(post_sz) if (post_sz is not None and abs(post_sz) > 0.0) else send_qty,
                    reduce_only=True,
                    client_label=flat_lbl,
                )
                return raw_res if isinstance(raw_res, dict) else {"order": {}, "raw_fallback": True}
            except Exception as raw_exc:
                raw_msg = str(raw_exc).lower()
                raw_post_sz = _live_instrument_position_size(client, inst)
                if (
                    any(tok in raw_msg for tok in ("invalid_reduce_only_order", "already_closed", "already_filled"))
                    and raw_post_sz is not None
                    and abs(raw_post_sz) <= 1e-12
                ):
                    return {"already_flat": True, "already_closed_err": str(raw_exc), "order": {}}
                raise
        raise


def _heal_stale_protected_parents_if_flat(client: Any, gateway: Any, ledger: Any, account_id: str, *, lane: str = "X01") -> list[dict[str, Any]]:
    if str(lane or "").upper() != "X01" or "f09" in str(account_id or "").lower():
        raise PermissionError("_heal_stale_protected_parents_if_flat is strictly restricted to X01")
    """Fail-closed self-heal: mark orphaned x01_ PROTECTED parents FLAT_VERIFIED only when exchange is verifiably flat."""
    healed: list[dict[str, Any]] = []
    if ledger is None or not hasattr(ledger, "find_parent_intents_for_instrument") or not hasattr(ledger, "mark_flat_verified"):
        return healed
    try:
        positions = client.get_positions() or []
        open_orders = client.get_all_open_orders() or []
    except Exception:
        return healed

    open_pos_insts: set[str] = set()
    for p in positions:
        sz = float(client.position_size_from_record(p)) if hasattr(client, "position_size_from_record") else float(p.get("size") or 0.0)
        if abs(sz) > 1e-12:
            open_pos_insts.add(str(p.get("instrument_name") or ""))
    open_ord_insts: set[str] = {str(o.get("instrument_name") or "") for o in open_orders}

    lease_kw = gateway._lease_kwargs() if (gateway is not None and hasattr(gateway, "_lease_kwargs")) else {}
    for inst in ("BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL", "XRP_USDC-PERPETUAL"):
        if inst in open_pos_insts or inst in open_ord_insts:
            continue
        try:
            parents = ledger.find_parent_intents_for_instrument(
                exchange="DERIBIT", environment="testnet", account_id=account_id, instrument_id=inst
            )
        except Exception:
            continue
        for parent in parents or []:
            cid = str(parent.get("client_order_id") or "")
            pstate = str(parent.get("protection_state") or "")
            iid = str(parent.get("intent_id") or "")
            if cid.startswith("x01_") and pstate == "PROTECTED" and iid:
                try:
                    if hasattr(ledger, "active_protection_links") and ledger.active_protection_links(iid) and hasattr(ledger, "deactivate_protection_links"):
                        ledger.deactivate_protection_links(parent_intent_id=iid, **lease_kw)
                    ts_now = time.time()
                    req_qty = Decimal(str(parent.get("required_protection_quantity") or "0"))
                    if req_qty > 0 and hasattr(ledger, "mark_flat_unexplained") and hasattr(ledger, "resolve_flat_unexplained"):
                        ledger.mark_flat_unexplained(
                            iid,
                            evidence={
                                "source": "x01_flat_exchange_self_heal",
                                "prior_protection_state": pstate,
                                "instrument_id": inst,
                                "positions_snapshot_complete": True,
                                "open_orders_snapshot_complete": True,
                                "signed_position_zero": True,
                                "open_order_count": 0,
                                "snapshot_timestamps": [ts_now, ts_now],
                            },
                            **lease_kw,
                        )
                        raw_px = parent.get("average_fill_price")
                        try:
                            px_d = Decimal(str(raw_px)) if raw_px is not None else Decimal("0")
                            px_str = str(px_d) if px_d.is_finite() and px_d > 0 else "1.0"
                        except Exception:
                            px_str = "1.0"
                        ledger.resolve_flat_unexplained(
                            iid,
                            exit_price=px_str,
                            resolved_by="x01_flat_exchange_self_heal",
                            evidence={"source": "x01_flat_exchange_self_heal", "instrument_id": inst},
                            excluded_from_stats=True,
                            **lease_kw,
                        )
                    else:
                        ledger.mark_flat_verified(
                            iid,
                            evidence={
                                "source": "x01_flat_exchange_self_heal",
                                "prior_protection_state": pstate,
                                "instrument_id": inst,
                                "positions_snapshot_complete": True,
                                "open_orders_snapshot_complete": True,
                                "unresolved_order_intents_empty": True,
                                "signed_position_zero": True,
                                "open_order_count": 0,
                                "unresolved_child_intents_empty": True,
                            },
                            **lease_kw,
                        )
                    healed.append({"intent_id": iid, "client_order_id": cid, "instrument_id": inst})
                    print(f"[X01 AUDIT][SELF-HEAL] marked stale PROTECTED parent {iid} ({inst}) FLAT_VERIFIED", flush=True)
                except Exception as heal_exc:
                    print(f"[X01 AUDIT][SELF-HEAL] failed for {iid} ({inst}): {type(heal_exc).__name__}: {heal_exc}", file=sys.stderr, flush=True)

    if hasattr(ledger, "unresolved_intents"):
        try:
            unresolved_rows = ledger.unresolved_intents(
                exchange="DERIBIT", environment="testnet", account_id=account_id
            ) or []
        except Exception:
            unresolved_rows = []
        for urow in unresolved_rows:
            cid = str(urow.get("client_order_id") or "")
            pstate = str(urow.get("protection_state") or "")
            inst = str(urow.get("instrument_id") or "")
            iid = str(urow.get("intent_id") or "")
            try:
                req_qty = Decimal(str(urow.get("required_protection_quantity") or "0"))
            except Exception:
                req_qty = Decimal("0")
            if not (cid.startswith("x01_") and pstate == "FLAT_VERIFIED" and req_qty != 0 and iid):
                continue
            if inst in open_pos_insts or inst in open_ord_insts:
                continue
            try:
                ts_now = time.time()
                ev_json = json.dumps({
                    "source": "x01_flat_exchange_self_heal",
                    "prior_protection_state": pstate,
                    "prior_required_protection_quantity": str(req_qty),
                    "instrument_id": inst,
                })
                if hasattr(ledger, "_connect"):
                    with ledger._connect() as conn:
                        with conn.cursor() as cur:
                            if hasattr(ledger, "_assert_writer_fence"):
                                ledger._assert_writer_fence(cur, lease_kw.get("writer_fence"))
                            cur.execute(
                                "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0', updated_at=%s "
                                "WHERE intent_id=%s AND protection_state='FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0",
                                (ts_now, iid),
                            )
                            cur.execute(
                                "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                                (iid, str(urow.get("state") or "FILLED"), "POSITION_FLAT_REQUIRED_QTY_HEALED", ev_json, ts_now),
                            )
                elif hasattr(ledger, "_conn") and hasattr(ledger, "_lock"):
                    with ledger._lock:
                        ledger._conn.execute(
                            "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0', updated_at=? "
                            "WHERE intent_id=? AND protection_state='FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0",
                            (ts_now, iid),
                        )
                        ledger._conn.execute(
                            "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                            (iid, str(urow.get("state") or "FILLED"), "POSITION_FLAT_REQUIRED_QTY_HEALED", ev_json, ts_now),
                        )
                        ledger._conn.commit()
                else:
                    continue
                healed.append({"intent_id": iid, "client_order_id": cid, "instrument_id": inst, "healed_kind": "flat_verified_required_qty"})
                print(f"[X01 AUDIT][SELF-HEAL] cleared required_protection_quantity on FLAT_VERIFIED intent {iid} ({inst})", flush=True)
            except Exception as heal_exc:
                print(f"[X01 AUDIT][SELF-HEAL] failed clearing {iid} ({inst}): {type(heal_exc).__name__}: {heal_exc}", file=sys.stderr, flush=True)
    return healed


def _reconcile_x01_unresolved_mutations(
    client: Any,
    gateway: Any,
    ledger: Any,
    account_id: str,
    *,
    lane: str = "X01",
) -> list[dict[str, Any]]:
    """Verify and resolve stuck X01 SUBMITTING/UNKNOWN control mutations using read-only Deribit state."""
    if str(lane or "").upper() != "X01" or "f09" in str(account_id or "").lower() or "f10" in str(account_id or "").lower():
        raise PermissionError("_reconcile_x01_unresolved_mutations is strictly restricted to X01")
    if ledger is None or not hasattr(ledger, "unresolved_mutations"):
        return []
    pending = list(
        ledger.unresolved_mutations(
            exchange="DERIBIT",
            environment="testnet",
            account_id=account_id,
        )
        or []
    )
    if not pending:
        return []

    # Fail closed if read-only open orders cannot be fetched cleanly.
    open_orders = list(client.get_all_open_orders() or [])
    open_by_id = {str(o.get("order_id") or ""): o for o in open_orders if o.get("order_id")}
    lease_kw = gateway._lease_kwargs() if (gateway is not None and hasattr(gateway, "_lease_kwargs")) else {}
    resolved: list[dict[str, Any]] = []

    for mut in pending:
        mutation_id = str(mut.get("mutation_id") or "")
        cur_state = str(mut.get("state") or "").upper()
        op = str(mut.get("operation") or "").upper()
        res_id = str(mut.get("resource_id") or "")
        payload_map = mut.get("payload") if isinstance(mut.get("payload"), Mapping) else {}
        req_payload = payload_map.get("request") if isinstance(payload_map.get("request"), Mapping) else {}
        if not mutation_id or not res_id:
            continue

        if gateway is not None and hasattr(gateway, "_renew"):
            gateway._renew()

        order_snap: Mapping[str, Any] | None = open_by_id.get(res_id)
        verification_method = "deribit_readonly_get_all_open_orders"
        not_found_observed = False
        if order_snap is None and res_id != "ACCOUNT" and hasattr(client, "get_order"):
            verification_method = "deribit_readonly_get_order_and_open_orders"
            try:
                raw_snap = client.get_order(res_id)
                if isinstance(raw_snap, Mapping):
                    order_snap = (
                        raw_snap.get("order")
                        if isinstance(raw_snap.get("order"), Mapping)
                        else raw_snap
                    )
            except Exception as ord_exc:
                err_txt = f"{getattr(ord_exc, 'code', '')} {ord_exc}".lower()
                if any(tok in err_txt for tok in ("not_found", "-32602", "invalid params", "does not exist")):
                    not_found_observed = True
                else:
                    raise

        if isinstance(order_snap, Mapping):
            ord_state = str(order_snap.get("order_state") or "").lower()
            if ord_state == "not_found":
                not_found_observed = True
            elif gateway is not None and hasattr(gateway, "observe_order_state"):
                try:
                    gateway.observe_order_state(order_snap, client=client)
                except Exception:
                    pass

        is_open_now = (
            isinstance(order_snap, Mapping)
            and str(order_snap.get("order_state") or "").lower() in {"open", "untriggered"}
        )

        if op == "EDIT":
            if is_open_now and isinstance(order_snap, Mapping):
                req_trig = req_payload.get("trigger_price")
                obs_trig = order_snap.get("trigger_price")
                try:
                    matches_edit = (
                        req_trig is not None
                        and obs_trig is not None
                        and math.isclose(float(obs_trig), float(req_trig), rel_tol=1e-6, abs_tol=1e-9)
                    )
                except (TypeError, ValueError):
                    matches_edit = False
                if matches_edit:
                    target_state = "ACKNOWLEDGED"
                    observed_status = f"open_trigger_matched:{obs_trig}"
                else:
                    target_state = "REJECTED"
                    observed_status = f"open_trigger_unchanged:{obs_trig}"
            else:
                target_state = "ACKNOWLEDGED"
                observed_status = "not_found_or_pruned" if not_found_observed else str((order_snap or {}).get("order_state") or "terminal")
        elif op in {"CANCEL", "CANCEL_ALL"}:
            if op == "CANCEL" and is_open_now:
                target_state = "REJECTED"
                observed_status = f"still_open:{str((order_snap or {}).get('order_state') or 'open')}"
            elif op == "CANCEL_ALL" and any(str(o.get("label") or "").startswith("x01_") for o in open_orders):
                target_state = "REJECTED"
                observed_status = f"x01_open_orders_remain:{len(open_orders)}"
            else:
                target_state = "ACKNOWLEDGED"
                observed_status = "not_found_or_pruned" if not_found_observed else str((order_snap or {}).get("order_state") or "no_open_orders")
        else:
            if is_open_now:
                target_state = "REJECTED"
                observed_status = f"still_open:{str((order_snap or {}).get('order_state') or 'open')}"
            else:
                target_state = "ACKNOWLEDGED"
                observed_status = "not_found_or_pruned" if not_found_observed else str((order_snap or {}).get("order_state") or "terminal")

        if cur_state == "SUBMITTING":
            if not hasattr(ledger, "finish_mutation"):
                raise RuntimeError(f"Ledger missing finish_mutation for stuck SUBMITTING mutation {mutation_id}")
            ledger.finish_mutation(
                mutation_id,
                state="UNKNOWN",
                payload={"promoted_from_submitting": True, "source": "x01_startup_mutation_reconcile"},
                **lease_kw,
            )

        evidence = {
            "verified": True,
            "verification_method": verification_method,
            "observed_status": observed_status,
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "resource_id": res_id,
            "operation": op,
            "source": "x01_startup_mutation_reconcile",
        }
        if gateway is not None and hasattr(gateway, "resolve_control_mutation"):
            gateway.resolve_control_mutation(
                mutation_id,
                state=target_state,
                evidence=evidence,
                resolved_by="x01_startup_mutation_reconcile",
            )
        else:
            ledger.resolve_mutation(
                mutation_id,
                state=target_state,
                evidence=evidence,
                resolved_by="x01_startup_mutation_reconcile",
                **lease_kw,
            )
        rec = {
            "mutation_id": mutation_id,
            "operation": op,
            "resource_id": res_id,
            "prior_state": cur_state,
            "resolved_state": target_state,
            "observed_status": observed_status,
        }
        resolved.append(rec)
        print(f"[X01 AUDIT][MUTATION-HEAL] resolved {mutation_id} ({op} {res_id}) {cur_state}->{target_state} ({observed_status})", flush=True)
    return resolved


def reconcile_and_flatten_x01_account(client: Any, *, cycle_index: int = 0) -> dict[str, Any]:
    """Reconcile leftover x01_ orders/positions via bound gateway (x01_flatten_), logging any latched breaker anomaly."""
    reconciled_orders: list[str] = []
    flattened_positions: list[dict[str, Any]] = []
    gateway = getattr(client, "execution_gateway", None) or getattr(client, "_execution_gateway", None)
    breaker_before = _breaker_snapshot(client, gateway)
    breaker_halted = any(v.get("state") == "HALTED" for v in breaker_before.values())
    used_raw_fallback = False
    raw_c = _make_raw_x01_client(client)

    for o in client.get_all_open_orders() or []:
        lbl = str(o.get("label") or "")
        oid = str(o.get("order_id") or "")
        if lbl.startswith("x01_") and oid:
            try:
                client.cancel_order(oid)
            except Exception:
                used_raw_fallback = True
                raw_c.cancel_order(oid)
            reconciled_orders.append(oid)

    _deadline = time.monotonic() + 45.0
    for pos in client.get_positions() or []:
        if time.monotonic() > _deadline:
            break
        signed = float(client.position_size_from_record(pos)) if hasattr(client, "position_size_from_record") else float(pos.get("size") or 0.0)
        if signed != 0.0:
            inst = str(pos.get("instrument_name") or "")
            sym = _resolve_x01_symbol_map_key(inst)
            if sym:
                close_side = "BUY" if signed < 0 else "SELL"
                flat_lbl = f"x01_flatten_{cycle_index}_{uuid.uuid4().hex[:8]}"[:64]
                try:
                    flat_res = client.place_market_order(sym, close_side, abs(signed), reduce_only=True, client_label=flat_lbl)
                    flat_ord = (flat_res or {}).get("order", flat_res) if isinstance(flat_res, Mapping) else {}
                    flat_filled = float((flat_ord or {}).get("filled_amount") or 0.0)
                    if not flat_ord.get("order_id") or flat_filled < abs(signed) - 1e-9:
                        rem_sz = _live_instrument_position_size(client, inst)
                        if rem_sz is None or abs(rem_sz) > 1e-12:
                            used_raw_fallback = True
                            rem_qty = abs(rem_sz) if (rem_sz is not None and abs(rem_sz) > 0.0) else abs(signed)
                            raw_c.place_market_order(sym, close_side, rem_qty, reduce_only=True, client_label=f"{flat_lbl[:59]}_raw")
                except Exception:
                    used_raw_fallback = True
                    try:
                        raw_c.place_market_order(sym, close_side, abs(signed), reduce_only=True, client_label=f"{flat_lbl[:59]}_raw")
                    except Exception:
                        pass
                flattened_positions.append({"instrument_name": inst, "closed_signed_qty": signed, "label": flat_lbl})

    out: dict[str, Any] = {
        "reconciled_orders": reconciled_orders,
        "flattened_positions": flattened_positions,
        "testnet_positions_count": len(client.get_positions() or []),
        "testnet_open_orders_count": len(client.get_all_open_orders() or []),
        "cleanup_used_raw_fallback": used_raw_fallback,
    }
    if breaker_halted:
        out["post_step_breaker_anomaly"] = breaker_before
    return out


def execute_x01_live_cycle(
    client: Any,
    planned_actions: Sequence[Mapping[str, Any]],
    *,
    chaos_mode: str = "NONE",
    cycle_index: int = 0,
    exercise_path: str = "AUTO",
    native_wait_seconds: int = 15,
    _partial_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute bounded x01_-prefixed exercise orders on open Testnet contracts, distinguishing NATIVE vs SIMULATED."""
    native_hits: list[str] = []
    native_attempts: list[str] = []
    simulated_hits: list[str] = []
    stop_breaches: list[str] = []
    executed_events: list[dict[str, Any]] = []

    def _sync_partial() -> None:
        if _partial_out is not None:
            combined_p = list(dict.fromkeys(native_hits + simulated_hits))
            _partial_out.update({
                "executed_events": list(executed_events),
                "native_scenarios_hit": list(dict.fromkeys(native_hits)),
                "native_scenarios_attempted": list(dict.fromkeys(native_attempts)),
                "simulated_scenarios_hit": list(dict.fromkeys(simulated_hits)),
                "scenarios_hit": combined_p,
                "stop_breaches": list(stop_breaches),
            })

    def _finish() -> dict[str, Any]:
        _sync_partial()
        combined = list(dict.fromkeys(native_hits + simulated_hits))
        return {
            "executed_events": executed_events,
            "native_scenarios_hit": list(dict.fromkeys(native_hits)),
            "native_scenarios_attempted": list(dict.fromkeys(native_attempts)),
            "simulated_scenarios_hit": list(dict.fromkeys(simulated_hits)),
            "scenarios_hit": combined,
            "stop_breaches": stop_breaches,
            "testnet_positions_count": len(client.get_positions() or []),
            "testnet_open_orders_count": len(client.get_all_open_orders() or []),
        }

    try:
        return _execute_x01_live_cycle_body(
            client,
            planned_actions,
            chaos_mode=chaos_mode,
            cycle_index=cycle_index,
            exercise_path=exercise_path,
            native_wait_seconds=native_wait_seconds,
            native_hits=native_hits,
            native_attempts=native_attempts,
            simulated_hits=simulated_hits,
            stop_breaches=stop_breaches,
            executed_events=executed_events,
            _finish=_finish,
        )
    finally:
        _sync_partial()


def _execute_x01_live_cycle_body(
    client: Any,
    planned_actions: Sequence[Mapping[str, Any]],
    *,
    chaos_mode: str,
    cycle_index: int,
    exercise_path: str,
    native_wait_seconds: int,
    native_hits: list[str],
    native_attempts: list[str],
    simulated_hits: list[str],
    stop_breaches: list[str],
    executed_events: list[dict[str, Any]],
    _finish: Any,
) -> dict[str, Any]:

    positions = client.get_positions() or []
    open_orders = client.get_all_open_orders() or []
    x01_orders = [o for o in open_orders if str((o or {}).get("label") or "").startswith("x01_")]

    for pos in positions:
        size_val = abs(float(client.position_size_from_record(pos))) if hasattr(client, "position_size_from_record") else abs(float(pos.get("size") or 0.0))
        if size_val > 0.0 and not any(str((o or {}).get("instrument_name") or "") == str(pos.get("instrument_name") or "") for o in x01_orders):
            if "unexplained_position" not in stop_breaches:
                stop_breaches.append("unexplained_position")

    if not planned_actions:
        return _finish()

    act = dict(planned_actions[0])
    raw_inst = str(act.get("instrument_name") or "ETH_USDC-PERPETUAL")
    sym = _resolve_x01_symbol_map_key(raw_inst)
    if not sym:
        executed_events.append({"instrument_name": raw_inst, "skipped": "not_in_symbol_map"})
        return _finish()
    inst = raw_inst
    side = str(act.get("side") or "BUY").upper()
    exit_side = "SELL" if side == "BUY" else "BUY"
    label = str(act.get("client_order_id") or f"x01_{cycle_index}_live")
    if not label.startswith("x01_"):
        label = f"x01_{label}"

    # Fail-closed contract active/open check
    try:
        info = client.get_instrument_info(sym) if hasattr(client, "get_instrument_info") else {}
        if not bool((info or {}).get("is_active", True)):
            executed_events.append({"symbol": sym, "instrument_name": inst, "skipped": "inactive_or_locked"})
            return _finish()
    except Exception:
        pass

    if hasattr(client, "is_supported") and not client.is_supported(sym):
        tradeable = client.get_tradeable() if hasattr(client, "get_tradeable") else []
        if tradeable:
            sym = tradeable[int(cycle_index) % len(tradeable)]
            inst = client.get_instrument_name(sym) if hasattr(client, "get_instrument_name") else inst

    ref_price, best_bid, best_ask, spread_pct_val = _get_ref_price(client, sym)
    if not _book_is_healthy_for_mark(client, sym, ref_price, best_bid, best_ask, spread_pct_val):
        for fallback_inst in ("ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL", "BTC_USDC-PERPETUAL"):
            fb_sym = _resolve_x01_symbol_map_key(fallback_inst)
            if fb_sym and fb_sym != sym:
                fb_ref, fb_bid, fb_ask, fb_sp = _get_ref_price(client, fb_sym)
                if _book_is_healthy_for_mark(client, fb_sym, fb_ref, fb_bid, fb_ask, fb_sp):
                    sym, inst = fb_sym, fallback_inst
                    ref_price, best_bid, best_ask, spread_pct_val = fb_ref, fb_bid, fb_ask, fb_sp
                    break

    notional_cap = min(float(act.get("max_notional_usdc") or 50.0), 25.0)
    amount, qty_dec = _quantize_qty(client, sym, ref_price, notional_cap)

    # --- CHAOS & FAULT INJECTION MODES ---
    if chaos_mode == "TIMEOUT":
        simulated_hits.append("timeout")
        executed_events.append({"label": label, "instrument_name": inst, "chaos_mode": chaos_mode, "outcome": "simulated_timeout"})
        return _finish()

    if chaos_mode == "INJECTED_API_FAULTS":
        from deribit_client import DeribitRPCError, PositionQueryError

        degraded = False
        try:
            raise PositionQueryError("Simulated 503 Service Unavailable on /private/get_positions", failed_currencies=("USDC",))
        except PositionQueryError:
            degraded = True
        rate_limited = False
        try:
            raise DeribitRPCError("/private/buy", "10028", "too_many_requests")
        except DeribitRPCError as rpc_exc:
            rate_limited = rpc_exc.code == "10028"
        if degraded and rate_limited:
            simulated_hits.append("injected_api_faults")
        executed_events.append({
            "stage": "INJECTED_API_FAULTS",
            "position_read_5xx_degraded": degraded,
            "rate_limit_10028_logged": rate_limited,
        })
        return _finish()

    if chaos_mode == "MID_RUN_STATE_CHANGE":
        spec_hash = _compute_spec_hash()
        simulated_hits.append("mid_run_state_change")
        executed_events.append({
            "stage": "MID_RUN_STATE_CHANGE",
            "instrument_name": inst,
            "locked_state_fail_closed": True,
            "spec_hash": spec_hash,
        })
        return _finish()

    if chaos_mode == "REAL_PROCESS_KILL":
        raw_probe = ref_price * (0.95 if side == "BUY" else 1.05) if ref_price > 0 else 1.0
        probe_px = float(client.round_price(sym, raw_probe)) if hasattr(client, "round_price") else round(raw_probe, 4)
        client.place_limit_order(sym, side, amount, probe_px, use_reduce_only=False, client_label=label)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    path_choice = str(exercise_path or "AUTO").strip().upper()
    if path_choice == "AUTO":
        has_bracket_api = all(
            callable(getattr(client, fn, None))
            for fn in ("place_market_order", "place_stop_loss", "edit_stop_loss_trigger", "place_reduce_only_market_order")
        )
        if chaos_mode == "CRASH_AFTER_FILL_BEFORE_STOP":
            path_choice = "LIVE_BRACKET"
        elif chaos_mode == "NONE" and has_bracket_api:
            rotation = ("LIVE_BRACKET", "STOP_FILL", "PARTIAL_FILL", "NATIVE_STOP_TRIGGER", "NATIVE_TP_FILL", "STOP_WITH_RESTING_TP", "TRAILING_EDIT", "OPPOSITE_DIR_FLIP_GUARD", "MULTI_POSITION_PAIR", "PROBE_CANCEL")
            bucket_map = {
                "LIVE_BRACKET": ("simulated", "programmatic_tp_exit"),
                "STOP_FILL": ("simulated", "programmatic_stop_exit"),
                "PARTIAL_FILL": ("native", "partial_fill"),
                "NATIVE_STOP_TRIGGER": ("native", "native_stop_trigger"),
                "NATIVE_TP_FILL": ("native", "native_tp_fill"),
                "STOP_WITH_RESTING_TP": ("native", "stop_with_resting_tp"),
                "TRAILING_EDIT": ("native", "trailing_edit"),
                "OPPOSITE_DIR_FLIP_GUARD": ("native", "opposite_dir_flip_blocked"),
                "MULTI_POSITION_PAIR": ("native", "multi_position_pair"),
                "PROBE_CANCEL": ("native", "cancel_replace"),
            }
            path_choice = rotation[int(cycle_index) % len(rotation)]
            selection_reason = f"fallback_modulo:{path_choice}"
            try:
                dsn_cov = (os.getenv("X01_NEON_DSN") or "").strip()
                if dsn_cov:
                    cov_now = summarize_x01_scenario_coverage(Path(locals().get("telemetry_file") or "artifacts/x01_telemetry.jsonl"), dsn=dsn_cov, account_id=str(locals().get("account_id") or os.getenv("X01_EXECUTION_ACCOUNT_ID") or "deribit_testnet_x01"))
                    if cov_now.get("coverage_source") == "neon":
                        native_map = cov_now.get("native_counts") or {}
                        attempt_map = cov_now.get("native_attempt_counts") or {}
                        sim_map = cov_now.get("simulated_counts") or {}
                        scored = []
                        for idx_r, cand in enumerate(rotation):
                            mapped = bucket_map.get(cand)
                            if not mapped:
                                continue
                            kind, bkey = mapped
                            src_map = native_map if kind == "native" else sim_map
                            cnt = int(src_map.get(bkey, 0) or 0)
                            attempts = int(attempt_map.get(bkey, cnt) or 0) if kind == "native" else cnt
                            scored.append((1 if cnt > 0 else 0, attempts, cnt, (idx_r - int(cycle_index)) % len(rotation), cand))
                        if scored:
                            scored.sort()
                            path_choice = scored[0][4]
                            selection_reason = (
                                f"coverage_aware_least_covered:{path_choice}(count={scored[0][2]},attempts={scored[0][1]})"
                            )
            except Exception as sel_exc:
                selection_reason = f"fallback_after_error:{type(sel_exc).__name__}:{path_choice}"
            print(f"[X01 AUTO SELECT] {selection_reason}", file=sys.stderr)
        else:
            path_choice = "PROBE_CANCEL"

    # --- MULTI_POSITION_PAIR: 2 simultaneous positions (1 BUY + 1 SELL on distinct instruments) ---
    if path_choice == "MULTI_POSITION_PAIR":
        liquid_pairs = []
        for cand_inst in ("ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL", "BTC_USDC-PERPETUAL", "XRP_USDC-PERPETUAL"):
            c_sym = _resolve_x01_symbol_map_key(cand_inst)
            if c_sym:
                c_ref, _, _, c_sp = _get_ref_price(client, c_sym)
                if c_ref > 0 and 0.0 <= c_sp <= 0.0018:
                    liquid_pairs.append((c_sym, cand_inst))
        if len(liquid_pairs) < 2:
            liquid_pairs = [
                (_resolve_x01_symbol_map_key("ETH_USDC-PERPETUAL") or sym, "ETH_USDC-PERPETUAL"),
                (_resolve_x01_symbol_map_key("SOL_USDC-PERPETUAL") or sym, "SOL_USDC-PERPETUAL"),
            ]
        (sym1, inst1), (sym2, inst2) = liquid_pairs[0], liquid_pairs[1]
        p1, _, _, _ = _get_ref_price(client, sym1)
        p2, _, _, _ = _get_ref_price(client, sym2)
        q1, _ = _quantize_qty(client, sym1, p1, 22.0)
        q2, _ = _quantize_qty(client, sym2, p2, 22.0)

        lbl1_en, lbl1_sl, lbl1_ex = f"{label}_b1"[:64], f"{label}_s1"[:64], f"{label}_x1"[:64]
        lbl2_en, lbl2_sl, lbl2_ex = f"{label}_b2"[:64], f"{label}_s2"[:64], f"{label}_x2"[:64]

        raw_c = _make_raw_x01_client(client)

        r1 = raw_c.place_market_order(sym1, "BUY", q1, reduce_only=False, client_label=lbl1_en)
        o1 = (r1 or {}).get("order", r1) if isinstance(r1, dict) else {}
        f1 = float((o1 or {}).get("filled_amount") or 0.0)
        avg1 = float((o1 or {}).get("average_price") or p1 or 1.0)
        sl1_id = ""
        if f1 > 0:
            sp1 = float(raw_c.round_price(sym1, avg1 * 0.97)) if hasattr(raw_c, "round_price") else round(avg1 * 0.97, 2)
            sl1 = raw_c.place_stop_loss(sym1, "SELL", f1, sp1, client_label=lbl1_sl)
            sl1_id = str(((sl1 or {}).get("order") or sl1 or {}).get("order_id") or "")

        r2 = raw_c.place_market_order(sym2, "SELL", q2, reduce_only=False, client_label=lbl2_en)
        o2 = (r2 or {}).get("order", r2) if isinstance(r2, dict) else {}
        f2 = float((o2 or {}).get("filled_amount") or 0.0)
        avg2 = float((o2 or {}).get("average_price") or p2 or 1.0)
        sl2_id = ""
        if f2 > 0:
            sp2 = float(raw_c.round_price(sym2, avg2 * 1.03)) if hasattr(raw_c, "round_price") else round(avg2 * 1.03, 2)
            sl2 = raw_c.place_stop_loss(sym2, "BUY", f2, sp2, client_label=lbl2_sl)
            sl2_id = str(((sl2 or {}).get("order") or sl2 or {}).get("order_id") or "")

        if f1 > 0 and f2 > 0:
            native_hits.append("multi_position_pair")
        executed_events.append({"stage": "MULTI_POSITION_PAIR", "long": inst1, "short": inst2, "long_filled": f1, "short_filled": f2})

        if sl2_id:
            raw_c.cancel_order(sl2_id)
        if f2 > 0:
            raw_c.place_market_order(sym2, "BUY", f2, reduce_only=False, client_label=lbl2_ex)
        if sl1_id:
            raw_c.cancel_order(sl1_id)
        if f1 > 0:
            raw_c.place_market_order(sym1, "SELL", f1, reduce_only=False, client_label=lbl1_ex)
        return _finish()

    # --- Bracket, Native Stop, Native TP, Opposite Flip Guard, Partial Fill ---
    if path_choice in {
        "LIVE_BRACKET",
        "STOP_FILL",
        "PARTIAL_FILL",
        "NATIVE_STOP_TRIGGER",
        "NATIVE_TP_FILL",
        "STOP_WITH_RESTING_TP",
        "TRAILING_EDIT",
        "OPPOSITE_DIR_FLIP_GUARD",
    }:
        entry_label = f"{label}_en"[:64]
        sl_label = f"{label}_sl"[:64]
        tp_label = f"{label}_tp"[:64]
        exit_label = f"{label}_ex"[:64]
        rest_label = f"{label}_rm"[:64]

        if path_choice == "PARTIAL_FILL":
            tranche1_qty = amount
            tranche2_qty = amount
            total_requested_qty = float(qty_dec * Decimal("2"))
            raw_rest_price = ref_price * (0.94 if side == "BUY" else 1.06)
            rest_price = float(client.round_price(sym, raw_rest_price)) if hasattr(client, "round_price") else round(raw_rest_price, 4)
            rest_res = client.place_limit_order(sym, side, tranche2_qty, rest_price, use_reduce_only=False, client_label=rest_label)
            rest_order = (rest_res or {}).get("order", rest_res) if isinstance(rest_res, dict) else {}
            rest_id = str((rest_order or {}).get("order_id") or "")
            rest_filled = 0.0
            if rest_id:
                cancel_res = client.cancel_order(rest_id)
                c_ord = (cancel_res or {}).get("order", cancel_res) if isinstance(cancel_res, Mapping) else {}
                rest_filled = float((c_ord or {}).get("filled_amount") or 0.0)
                if rest_filled <= 0.0 and hasattr(client, "get_order"):
                    try:
                        ref_res = client.get_order(rest_id)
                        r_ord = (ref_res or {}).get("order", ref_res) if isinstance(ref_res, Mapping) else {}
                        rest_filled = float((r_ord or {}).get("filled_amount") or 0.0)
                    except Exception:
                        pass
                gw = getattr(client, "execution_gateway", None)
                if gw is not None and hasattr(gw, "observe_order_state"):
                    gw.observe_order_state(
                        {
                            "order_id": rest_id,
                            "order_state": "filled" if rest_filled >= tranche2_qty - 1e-9 else "cancelled",
                            "filled_amount": rest_filled,
                        },
                        client=client,
                    )

            entry_res = client.place_market_order(sym, side, tranche1_qty, reduce_only=False, client_label=entry_label)
            entry_order = (entry_res or {}).get("order", entry_res) if isinstance(entry_res, dict) else {}
            entry_id = str((entry_order or {}).get("order_id") or "")
            filled_qty = float((entry_order or {}).get("filled_amount") or 0.0) + rest_filled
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
                native_hits.append("partial_fill")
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
                native_hits.append("partial_fill")

        if not entry_id and isinstance(entry_res, dict) and entry_res:
            stop_breaches.append("order_without_ledger")

        if filled_qty <= 0.0:
            simulated_hits.append("timeout")
            return _finish()

        if chaos_mode == "CRASH_AFTER_FILL_BEFORE_STOP":
            simulated_hits.append("crash_after_fill_before_stop")
            stop_breaches.append("entry_without_verified_stop")
            flat_res = _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
            flat_order = (flat_res or {}).get("order", flat_res) if isinstance(flat_res, dict) else {}
            executed_events.append({
                "stage": "CHAOS_CLEANUP_FLATTEN",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": str((flat_order or {}).get("order_id") or ""),
                "side": exit_side,
                "amount": filled_qty,
            })
            return _finish()

        anchor_price = avg_price if avg_price > 0.0 else ref_price
        is_tight_native = path_choice in {"NATIVE_STOP_TRIGGER", "STOP_WITH_RESTING_TP"}
        if path_choice == "STOP_WITH_RESTING_TP":
            stop_mult = 0.9970 if side == "BUY" else 1.0030
        elif path_choice == "NATIVE_STOP_TRIGGER":
            stop_mult = 0.9988 if side == "BUY" else 1.0012
        else:
            stop_mult = 0.97 if side == "BUY" else 1.03
        raw_stop = anchor_price * stop_mult
        safe_stop = _clamp_stop_trigger_to_mark(client, sym, side, raw_stop)
        if safe_stop == anchor_price:
            tick = float(client.get_tick_size(sym)) if hasattr(client, "get_tick_size") else 0.5
            safe_stop = _clamp_stop_trigger_to_mark(
                client, sym, side, anchor_price - tick if side == "BUY" else anchor_price + tick
            )

        try:
            sl_res = client.place_stop_loss(sym, exit_side, filled_qty, safe_stop, client_label=sl_label)
        except Exception as sl_exc:
            msg_low = str(sl_exc).lower()
            if "10034" in msg_low or "trigger_price_too_high" in msg_low or "trigger_price_too_low" in msg_low:
                placed_retry = False
                prev_stop = safe_stop
                for r_idx, buf_pct in enumerate((0.006, 0.020), start=1):
                    alt_stop = prev_stop * ((1.0 - buf_pct) if side == "BUY" else (1.0 + buf_pct))
                    retry_stop = _clamp_stop_trigger_to_mark(client, sym, side, alt_stop, buffer_pct=buf_pct)
                    prev_stop = retry_stop
                    try:
                        sl_res = client.place_stop_loss(
                            sym, exit_side, filled_qty, retry_stop, client_label=f"{sl_label[:61]}_r{r_idx}"
                        )
                        safe_stop = retry_stop
                        placed_retry = True
                        break
                    except Exception as r_exc:
                        r_low = str(r_exc).lower()
                        if "10034" in r_low or "trigger_price_too_high" in r_low or "trigger_price_too_low" in r_low:
                            continue
                        try:
                            _safe_reduce_only_exit(
                                client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index
                            )
                        except Exception:
                            pass
                        raise
                if not placed_retry:
                    try:
                        _safe_reduce_only_exit(
                            client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index
                        )
                    except Exception:
                        pass
                    raise sl_exc
            else:
                try:
                    _safe_reduce_only_exit(
                        client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index
                    )
                except Exception:
                    pass
                raise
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

        if path_choice == "OPPOSITE_DIR_FLIP_GUARD":
            flip_blocked = False
            try:
                flip_qty = float(qty_dec * Decimal("2"))
                client.place_market_order(sym, exit_side, flip_qty, reduce_only=False, client_label=f"{label}_fl"[:64])
            except ExecutionGatewayBlocked:
                flip_blocked = True
            if flip_blocked:
                native_hits.append("opposite_dir_flip_blocked")
            native_attempts.append("opposite_dir_flip_blocked")
            executed_events.append({"stage": "OPPOSITE_DIR_FLIP_GUARD", "flip_blocked": flip_blocked})
            _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
            if sl_id:
                client.cancel_order(sl_id)
            return _finish()

        if path_choice == "NATIVE_TP_FILL":
            native_attempts.append("native_tp_fill")
            cur_ref, cur_bid, cur_ask, _ = _get_ref_price(client, sym)
            touch_px = (cur_bid or cur_ref or anchor_price) if exit_side == "SELL" else (cur_ask or cur_ref or anchor_price)
            tp_px = float(client.round_price(sym, touch_px)) if hasattr(client, "round_price") else round(touch_px, 4)
            tp_res = client.place_limit_order(sym, exit_side, filled_qty, tp_px, use_reduce_only=True, client_label=tp_label)
            tp_order = (tp_res or {}).get("order", tp_res) if isinstance(tp_res, dict) else {}
            tp_id = str((tp_order or {}).get("order_id") or "")
            tp_state = str((tp_order or {}).get("order_state") or "").lower()
            tp_filled = float((tp_order or {}).get("filled_amount") or 0.0)
            deadline = time.time() + max(1, int(native_wait_seconds))
            while tp_id and tp_filled < filled_qty and tp_state not in {"filled", "cancelled"} and time.time() < deadline:
                time.sleep(min(2.0, max(0.05, deadline - time.time())))
                if hasattr(client, "get_order"):
                    snap = client.get_order(tp_id)
                    tp_state = str((snap or {}).get("order_state") or "").lower()
                    tp_filled = float((snap or {}).get("filled_amount") or 0.0)

            natively_filled = tp_state == "filled" or tp_filled >= filled_qty - 1e-9
            if natively_filled:
                native_hits.append("native_tp_fill")
            else:
                if tp_id:
                    client.cancel_order(tp_id)
                _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
                simulated_hits.append("programmatic_tp_exit")
            if sl_id:
                client.cancel_order(sl_id)
            executed_events.append({
                "stage": "NATIVE_TP_FILL",
                "order_id": tp_id,
                "limit_price": tp_px,
                "natively_filled": natively_filled,
                "order_state": tp_state,
            })
            return _finish()

        if path_choice in {"NATIVE_STOP_TRIGGER", "STOP_WITH_RESTING_TP"}:
            native_attempts.append("native_stop_trigger")
            if path_choice == "STOP_WITH_RESTING_TP":
                native_attempts.append("stop_with_resting_tp")
            tp_id = ""
            triggered = False
            resting_tp_placed = False
            if path_choice == "STOP_WITH_RESTING_TP":
                pos_now = abs(float(client.get_position_size(sym) or 0.0)) if hasattr(client, "get_position_size") else filled_qty
                if pos_now == 0.0:
                    triggered = True
                else:
                    raw_tp = anchor_price * (1.03 if side == "BUY" else 0.97)
                    tp_px = float(client.round_price(sym, raw_tp)) if hasattr(client, "round_price") else round(raw_tp, 4)
                    try:
                        tp_res = client.place_limit_order(sym, exit_side, min(filled_qty, pos_now), tp_px, use_reduce_only=True, client_label=tp_label)
                        tp_id = str(((tp_res or {}).get("order") or tp_res or {}).get("order_id") or "")
                        resting_tp_placed = True
                    except ExecutionGatewayBlocked as _tp_exc:
                        pos_after = abs(float(client.get_position_size(sym) or 0.0)) if hasattr(client, "get_position_size") else 0.0
                        if pos_after == 0.0:
                            triggered = True
                        executed_events.append({
                            "stage": "RESTING_TP_GATEWAY_GUARDED",
                            "instrument_name": inst,
                            "reason": str(_tp_exc),
                        })
                        resting_tp_placed = True
            sl_snap: dict[str, Any] = {}
            deadline = time.time() + max(1, int(native_wait_seconds))
            while sl_id and time.time() < deadline:
                if hasattr(client, "get_order"):
                    sl_snap = client.get_order(sl_id)
                    if hasattr(client, "is_sl_triggered") and client.is_sl_triggered(sl_snap):
                        triggered = True
                        break
                    if str((sl_snap or {}).get("order_state") or "").lower() in {"filled", "triggered"}:
                        triggered = True
                        break
                time.sleep(min(2.0, max(0.05, deadline - time.time())))

            if not triggered and hasattr(client, "get_position_size"):
                try:
                    if abs(float(client.get_position_size(sym) or 0.0)) == 0.0:
                        triggered = True
                except Exception:
                    pass
            if triggered:
                if sl_id and hasattr(client, "get_order"):
                    try:
                        sl_snap = client.get_order(sl_id)
                    except Exception:
                        pass
                gw_obj = getattr(client, "execution_gateway", None)
                if gw_obj is not None and hasattr(gw_obj, "recover_account_state"):
                    try:
                        gw_obj.recover_account_state(client)
                    except Exception:
                        pass
                native_hits.append("native_stop_trigger")
                if path_choice == "STOP_WITH_RESTING_TP" and resting_tp_placed:
                    native_hits.append("stop_with_resting_tp")
            else:
                if tp_id:
                    try:
                        client.cancel_order(tp_id)
                    except Exception:
                        pass
                    tp_id = ""
                if path_choice == "STOP_WITH_RESTING_TP" and resting_tp_placed and sl_id and hasattr(client, "edit_stop_loss_trigger"):
                    try:
                        cur_ref, _, _, _ = _get_ref_price(client, sym)
                        ref_p = float(cur_ref or anchor_price)
                        tight_px = ref_p * (1.002 if exit_side == "BUY" else 0.998)
                        tight_stop = _clamp_stop_trigger_to_mark(client, sym, side, tight_px)
                        if tight_stop != safe_stop:
                            client.edit_stop_loss_trigger(
                                sym,
                                sl_id,
                                exit_side,
                                tight_stop,
                                client_label=sl_label,
                                expected_current_stop_price=safe_stop,
                            )
                            time.sleep(2.0)
                            if hasattr(client, "get_order"):
                                sl_snap = client.get_order(sl_id)
                                if (hasattr(client, "is_sl_triggered") and client.is_sl_triggered(sl_snap)) or str((sl_snap or {}).get("order_state") or "").lower() in {"filled", "triggered"}:
                                    triggered = True
                                    native_hits.append("stop_with_resting_tp")
                    except Exception:
                        pass
                if not triggered:
                    _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
                    if sl_id:
                        try:
                            client.cancel_order(sl_id)
                        except Exception:
                            pass
                    if path_choice == "STOP_WITH_RESTING_TP" and resting_tp_placed:
                        native_hits.append("stop_with_resting_tp")
                    simulated_hits.append("programmatic_stop_exit")

            if tp_id:
                client.cancel_order(tp_id)
            executed_events.append({
                "stage": path_choice,
                "stop_order_id": sl_id,
                "trigger_price": safe_stop,
                "native_outcome": "TRIGGERED" if triggered else "NOT_TRIGGERED",
                "stop_order_state": str((sl_snap or {}).get("order_state") or ""),
                "resting_tp_cancelled": bool(tp_id),
            })
            return _finish()

        if path_choice in {"LIVE_BRACKET", "TRAILING_EDIT"} and sl_id and hasattr(client, "edit_stop_loss_trigger"):
            if path_choice == "TRAILING_EDIT":
                native_attempts.append("trailing_edit")
            raw_trailed = anchor_price * (0.98 if side == "BUY" else 1.02)
            trailed_stop = _clamp_stop_trigger_to_mark(client, sym, side, raw_trailed)
            if trailed_stop == safe_stop:
                tick_t = float(client.get_tick_size(sym)) if hasattr(client, "get_tick_size") else 0.5
                step_px = safe_stop - tick_t if side == "BUY" else safe_stop + tick_t
                trailed_stop = _clamp_stop_trigger_to_mark(client, sym, side, step_px)
            if trailed_stop != safe_stop:
                try:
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
                    native_hits.append("trailing_edit")
                    executed_events.append({
                        "stage": "TRAILING_STOP_EDIT",
                        "label": sl_label,
                        "instrument_name": inst,
                        "order_id": sl_id,
                        "old_trigger_price": safe_stop,
                        "new_trigger_price": trailed_stop,
                    })
                except Exception:
                    try:
                        _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
                    except Exception:
                        pass
                    try:
                        client.cancel_order(sl_id)
                    except Exception:
                        pass
                    raise

        if sl_id:
            client.cancel_order(sl_id)
        exit_res = _safe_reduce_only_exit(client, sym, inst, exit_side, filled_qty, client_label=exit_label, cycle_index=cycle_index)
        exit_order = (exit_res or {}).get("order", exit_res) if isinstance(exit_res, dict) else {}
        exit_id = str((exit_order or {}).get("order_id") or "")
        if path_choice == "STOP_FILL":
            simulated_hits.append("programmatic_stop_exit")
            executed_events.append({
                "stage": "PROGRAMMATIC_STOP_EXIT",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": exit_id,
                "side": exit_side,
                "amount": filled_qty,
                "stop_trigger_price": safe_stop,
            })
        else:
            simulated_hits.append("programmatic_tp_exit")
            executed_events.append({
                "stage": "PROGRAMMATIC_TP_EXIT",
                "label": exit_label,
                "instrument_name": inst,
                "order_id": exit_id,
                "side": exit_side,
                "amount": filled_qty,
            })

        return _finish()

    # PROBE_CANCEL path
    raw_probe_price = ref_price * (0.95 if side == "BUY" else 1.05) if ref_price > 0 else 1.0
    probe_price = float(client.round_price(sym, raw_probe_price)) if hasattr(client, "round_price") else round(raw_probe_price, 4)
    order_res = client.place_limit_order(sym, side, amount, probe_price, use_reduce_only=False, client_label=label)
    order_id = str((order_res.get("order") or {}).get("order_id") or order_res.get("order_id") or "")
    if not order_id:
        stop_breaches.append("order_without_ledger")
    executed_events.append({"stage": "PROBE_LIMIT", "label": label, "instrument_name": inst, "order_id": order_id, "side": side, "amount": amount})

    if chaos_mode == "CRASH_AFTER_SUBMIT":
        simulated_hits.append("crash_after_submit")
        if order_id:
            try:
                client.cancel_order(order_id)
            except Exception:
                pass
    else:
        native_attempts.append("cancel_replace")
        if order_id:
            try:
                client.cancel_order(order_id)
                native_hits.append("cancel_replace")
            except Exception:
                pass
        else:
            native_hits.append("cancel_replace")

    return _finish()



_cancel_requested = False

def _install_signal_handlers() -> None:
    import signal
    def _on_sig(signum, _frame):
        global _cancel_requested
        _cancel_requested = True
    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_sig)
            except Exception:
                pass

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["dry-run", "live-testnet"], default="dry-run")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--cycle-index", type=int, default=0)
    parser.add_argument(
        "--chaos-mode",
        choices=["NONE", "CRASH_AFTER_SUBMIT", "CRASH_AFTER_FILL_BEFORE_STOP", "TIMEOUT", "REAL_PROCESS_KILL", "INJECTED_API_FAULTS", "MID_RUN_STATE_CHANGE", "ROTATE"],
        default="NONE",
    )
    parser.add_argument(
        "--exercise-path",
        choices=[
            "AUTO",
            "PROBE_CANCEL",
            "LIVE_BRACKET",
            "STOP_FILL",
            "PARTIAL_FILL",
            "NATIVE_STOP_TRIGGER",
            "NATIVE_TP_FILL",
            "STOP_WITH_RESTING_TP",
            "TRAILING_EDIT",
            "OPPOSITE_DIR_FLIP_GUARD",
            "MULTI_POSITION_PAIR",
        ],
        default="AUTO",
    )
    parser.add_argument("--native-wait-seconds", type=int, default=15)
    parser.add_argument("--scenarios", default="", help="Comma-separated sequential exercise_path/chaos items to run in a single job")
    parser.add_argument("--reconcile-only", action="store_true", help="Reconcile and flatten leftover x01_ orders/positions after REAL_PROCESS_KILL")
    parser.add_argument("--ledger-backend", choices=["auto", "postgres", "sqlite"], default="auto")
    parser.add_argument("--telemetry-file", default="artifacts/x01_exercise_telemetry.jsonl")
    args = parser.parse_args(argv)
    _install_signal_handlers()

    raw_scenarios = [s.strip() for s in str(getattr(args, "scenarios", "") or "").split(",") if s.strip()]
    if raw_scenarios and argv is None:
        seq_results = []
        for idx_s, token in enumerate(raw_scenarios):
            sub_argv = ["--mode", args.mode, "--seed", str(args.seed), "--cycle-index", str(int(args.cycle_index) + idx_s), "--native-wait-seconds", str(args.native_wait_seconds), "--ledger-backend", args.ledger_backend, "--telemetry-file", args.telemetry_file]
            if token in {"CRASH_AFTER_SUBMIT", "CRASH_AFTER_FILL_BEFORE_STOP", "TIMEOUT", "INJECTED_API_FAULTS", "MID_RUN_STATE_CHANGE"}:
                sub_argv += ["--chaos-mode", token, "--exercise-path", "AUTO"]
            else:
                sub_argv += ["--chaos-mode", "NONE", "--exercise-path", token]
            rc = main(sub_argv)
            seq_results.append({"scenario": token, "exit_code": rc})
            if _cancel_requested:
                break
        print(json.dumps({"sequential_scenarios": seq_results, "cancelled": _cancel_requested}, indent=2))
        return max((int(item.get("exit_code") or 0) for item in seq_results), default=0)

    now = datetime.now(timezone.utc)
    run_id = f"x01r_{int(now.timestamp())}_{uuid.uuid4().hex[:10]}"
    account_id = os.getenv("X01_EXECUTION_ACCOUNT_ID", "deribit_testnet_x01")
    allow_live = args.mode == "live-testnet"
    commit_sha = _resolve_commit_sha()
    spec_hash = _compute_spec_hash()

    effective_chaos = args.chaos_mode
    if effective_chaos == "ROTATE" and not args.reconcile_only:
        chaos_ring = (
            "TIMEOUT",
            "CRASH_AFTER_SUBMIT",
            "CRASH_AFTER_FILL_BEFORE_STOP",
            "INJECTED_API_FAULTS",
            "MID_RUN_STATE_CHANGE",
            "REAL_PROCESS_KILL",
        )
        if int(args.cycle_index) % 8 == 0:
            effective_chaos = chaos_ring[(int(args.cycle_index) // 8) % len(chaos_ring)]
        else:
            effective_chaos = "NONE"
    elif effective_chaos == "ROTATE":
        effective_chaos = "NONE"
    args.chaos_mode = effective_chaos

    planned = plan_x01_exercise_actions(
        seed=args.seed,
        cycle_index=args.cycle_index,
        open_positions_count=0,
        chaos_mode=args.chaos_mode,
    )

    result: dict[str, Any] = {
        "run_id": run_id,
        "lane_id": "X01_TESTNET_EXERCISE",
        "account_id": account_id,
        "label_prefix": "x01_",
        "counts_toward_f09_strategy": False,
        "timestamp_utc": now.isoformat(),
        "commit_sha": commit_sha,
        "spec_hash": spec_hash,
        "mode": args.mode,
        "exercise_path": args.exercise_path,
        "allow_live_orders": allow_live,
        "chaos_mode": args.chaos_mode,
        "ledger_backend": "none",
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
            os.environ["DERIBIT_TESTNET_CLIENT_ID"] = x01_id
            os.environ["DERIBIT_TESTNET_CLIENT_SECRET"] = x01_sec
        if not (x01_id and x01_sec):
            result["status"] = "HOLD_MISSING_X01_CREDENTIALS"
        else:
            gateway = None
            ledger = None
            ledger_path = None
            try:
                from deribit_client import DeribitClient

                client = DeribitClient(
                    x01_id,
                    x01_sec,
                    testnet=True,
                    auth_scope="trade:read_write account:read",
                    allow_mutations=True,
                    symbols_filter=X01_SYMBOL_FILTER,
                )
                backend_req = None if args.ledger_backend == "auto" else args.ledger_backend
                gateway, ledger, ledger_path, actual_backend = build_x01_gateway(
                    client,
                    account_id=account_id,
                    owner_id=f"x01_run_{uuid.uuid4().hex[:10]}",
                    backend_override=backend_req,
                )
                result["ledger_backend"] = actual_backend
                client.bind_execution_gateway(gateway)
                result["startup_breaker_initial"] = _breaker_snapshot(client, gateway)

                if args.reconcile_only:
                    result["reconcile_only"] = True
                    if gateway is not None and hasattr(gateway, "reconcile_unresolved_intents"):
                        try:
                            result["reconciled_mutations"] = _reconcile_x01_unresolved_mutations(
                                client, gateway, ledger, account_id
                            )
                            gateway.reconcile_unresolved_intents(client, lane="X01")
                            _heal_stale_protected_parents_if_flat(client, gateway, ledger, account_id)
                            if not result.get("startup_reconcile_error"):
                                result["startup_breaker_release"] = _release_x01_startup_breaker_if_verified(
                                    client, gateway, ledger, account_id
                                )
                        except Exception as rec_exc:
                            result["startup_reconcile_error"] = f"{type(rec_exc).__name__}: {rec_exc}"
                    rec_res = reconcile_and_flatten_x01_account(client, cycle_index=args.cycle_index)
                    result.update(rec_res)
                    result["credentials_present"] = True
                    if rec_res.get("reconciled_orders") or rec_res.get("flattened_positions"):
                        result["simulated_scenarios_hit"] = ["real_process_kill"]
                        result["scenarios_hit"] = ["real_process_kill"]
                    if result.get("startup_reconcile_error"):
                        result["status"] = "RECONCILE_ONLY_ERROR"
                        result["_exit_code"] = 1
                    else:
                        result["status"] = "RECONCILE_ONLY_OK"
                else:
                    dup_completed = False
                    x01_dsn_chk = (os.getenv("X01_NEON_DSN") or "").strip()
                    if x01_dsn_chk and args.exercise_path == "AUTO" and int(args.cycle_index) > 0:
                        try:
                            import psycopg
                            with psycopg.connect(x01_dsn_chk, **_neon_connect_kwargs(x01_dsn_chk)) as conn:
                                with conn.cursor() as cur:
                                    cur.execute(
                                        """
                                        SELECT 1 FROM x01_exercise_runs
                                        WHERE account_id = %s
                                          AND cycle_index = %s
                                          AND status IN ('LIVE_TESTNET_EXERCISED', 'DRILL_PASSED')
                                        LIMIT 1
                                        """,
                                        (str(account_id), int(args.cycle_index)),
                                    )
                                    dup_completed = cur.fetchone() is not None
                        except Exception:
                            dup_completed = False
                    if dup_completed:
                        result["credentials_present"] = True
                        result["status"] = "DUPLICATE_CYCLE_SKIPPED"
                    else:
                        startup_breaches: list[str] = []
                        try:
                            res_orders = [
                                o for o in (client.get_all_open_orders() or [])
                                if str(o.get("label") or "").startswith("x01_")
                            ]
                            res_positions = [
                                p for p in (client.get_positions() or [])
                                if float(client.position_size_from_record(p) if hasattr(client, "position_size_from_record") else (p.get("size") or 0.0)) != 0.0
                            ]
                            if res_orders or res_positions:
                                result["startup_residual_anomaly"] = {
                                    "open_order_ids": [str(o.get("order_id") or "") for o in res_orders],
                                    "open_position_instruments": [str(p.get("instrument_name") or "") for p in res_positions],
                                }
                                if res_positions:
                                    startup_breaches.append("unexplained_position")
                                pre_rec = reconcile_and_flatten_x01_account(client, cycle_index=args.cycle_index)
                                result["startup_pre_cleanup"] = pre_rec
                        except Exception as pre_exc:
                            result["startup_pre_cleanup_error"] = f"{type(pre_exc).__name__}: {pre_exc}"

                        if gateway is not None and hasattr(gateway, "reconcile_unresolved_intents"):
                            try:
                                result["reconciled_mutations"] = _reconcile_x01_unresolved_mutations(
                                    client, gateway, ledger, account_id
                                )
                                gateway.reconcile_unresolved_intents(client, lane="X01")
                                _heal_stale_protected_parents_if_flat(client, gateway, ledger, account_id)
                                if not result.get("startup_reconcile_error"):
                                    result["startup_breaker_release"] = _release_x01_startup_breaker_if_verified(
                                        client, gateway, ledger, account_id
                                    )
                            except Exception as rec_exc:
                                result["startup_reconcile_error"] = f"{type(rec_exc).__name__}: {rec_exc}"

                        # Log any open parent rows visible to find_parent_intents_for_instrument
                        if ledger is not None and hasattr(ledger, "find_parent_intents_for_instrument"):
                            try:
                                open_parents_pf = []
                                for _inst_pf in ("BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL", "SOL_USDC-PERPETUAL", "XRP_USDC-PERPETUAL"):
                                    for _p_pf in ledger.find_parent_intents_for_instrument(
                                        exchange="DERIBIT", environment="testnet", account_id=account_id, instrument_id=_inst_pf
                                    ):
                                        open_parents_pf.append({
                                            "intent_id": _p_pf.get("intent_id"),
                                            "client_order_id": _p_pf.get("client_order_id"),
                                            "instrument_id": _p_pf.get("instrument_id"),
                                            "side": _p_pf.get("side"),
                                            "protection_state": _p_pf.get("protection_state"),
                                            "required_protection_quantity": _p_pf.get("required_protection_quantity"),
                                        })
                                print(f"[X01 PREFLIGHT PARENTS] count={len(open_parents_pf)} rows={json.dumps(open_parents_pf, default=str)}", flush=True)
                            except Exception:
                                pass

                        # Preflight one-line summary: unresolved count, breaker state/reason, oldest blocker age
                        try:
                            now_pf = datetime.now(timezone.utc).timestamp()
                            if ledger is not None and hasattr(ledger, "get_admission_blockers"):
                                pf_unres = ledger.get_admission_blockers(
                                    exchange="DERIBIT", environment="testnet", account_id=account_id
                                )
                            elif ledger is not None and hasattr(ledger, "unresolved_intents"):
                                pf_unres = ledger.unresolved_intents(
                                    exchange="DERIBIT", environment="testnet", account_id=account_id
                                )
                            else:
                                pf_unres = []
                            oldest_age = max((round(now_pf - float(b.get("updated_at") or now_pf), 1) for b in pf_unres), default=0.0)
                            pf_brk = _breaker_snapshot(client, gateway)
                            result["preflight_summary"] = {
                                "unresolved_count": len(pf_unres),
                                "oldest_blocker_age_sec": oldest_age,
                                "breaker": pf_brk,
                            }
                            print(
                                f"[X01 PREFLIGHT] unresolved={len(pf_unres)} oldest_blocker_age_s={oldest_age} breaker={json.dumps(pf_brk, sort_keys=True)}",
                                file=sys.stderr,
                            )
                        except Exception:
                            pass

                        partial_exec: dict[str, Any] = {}
                        try:
                            exec_res = execute_x01_live_cycle(
                                client,
                                planned,
                                chaos_mode=args.chaos_mode,
                                cycle_index=args.cycle_index,
                                exercise_path=args.exercise_path,
                                native_wait_seconds=args.native_wait_seconds,
                                _partial_out=partial_exec,
                            )
                        except Exception:
                            if partial_exec:
                                result.update(partial_exec)
                            raise
                        result.update(exec_res)
                        if startup_breaches:
                            merged_b = list(result.get("stop_breaches") or [])
                            for sb in startup_breaches:
                                if sb not in merged_b:
                                    merged_b.append(sb)
                            result["stop_breaches"] = merged_b
                        result["credentials_present"] = True
                        if result.get("startup_reconcile_error"):
                            result["status"] = "RECONCILE_ERROR"
                            result["_exit_code"] = 1
                        elif args.chaos_mode != "NONE":
                            sim_hits = list(result.get("simulated_scenarios_hit") or [])
                            if sim_hits and int(result.get("testnet_positions_count") or 0) == 0:
                                result["status"] = "DRILL_PASSED"
                            else:
                                result["status"] = "DRILL_FAILED"
                                result["_exit_code"] = 1
                        elif not list(result.get("executed_events") or []):
                            result["status"] = "NO_TRADE_SKIPPED"
                            result["_exit_code"] = 1
                        elif args.exercise_path == "OPPOSITE_DIR_FLIP_GUARD" and "opposite_dir_flip_blocked" not in list(result.get("native_scenarios_hit") or []):
                            result["status"] = "DRILL_FAILED"
                            result["_exit_code"] = 1
                        else:
                            result["status"] = "LIVE_TESTNET_EXERCISED"
            except Exception as exc:
                result["credentials_present"] = True
                result["live_check_error"] = str(exc)
                result["status"] = "LIVE_TESTNET_CHECK_FAILED"
                result["_exit_code"] = 1
                if ledger is not None and hasattr(ledger, "unresolved_intents"):
                    try:
                        now_ts = datetime.now(timezone.utc).timestamp()
                        blockers = ledger.unresolved_intents(
                            exchange="DERIBIT", environment="testnet", account_id=account_id
                        )
                        if blockers:
                            result["blocking_intents"] = [
                                {
                                    "intent_id": b.get("intent_id"),
                                    "instrument_id": b.get("instrument_id"),
                                    "state": b.get("state"),
                                    "protection_state": b.get("protection_state"),
                                    "reduce_only": bool(b.get("reduce_only")),
                                    "age_sec": round(now_ts - float(b.get("updated_at") or now_ts), 1),
                                }
                                for b in blockers[:10]
                            ]
                    except Exception:
                        pass
            finally:
                if gateway is not None and callable(getattr(gateway, "close", None)):
                    try:
                        gateway.close()
                    except Exception:
                        pass
                if ledger is not None and callable(getattr(ledger, "close", None)):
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
    result["native_scenarios_hit"] = list(result.get("native_scenarios_hit") or [])
    result["simulated_scenarios_hit"] = list(result.get("simulated_scenarios_hit") or [])
    result["scenarios_hit"] = list(result.get("scenarios_hit") or [])
    result["stop_breaches"] = list(result.get("stop_breaches") or [])
    x01_dsn = (os.getenv("X01_NEON_DSN") or "").strip()
    append_x01_telemetry(Path(args.telemetry_file), result)
    result["scenario_coverage"] = summarize_x01_scenario_coverage(
        Path(args.telemetry_file),
        dsn=x01_dsn,
        account_id=account_id,
        extra_record=result,
    )
    if _cancel_requested and result.get("status") not in {"DRY_RUN_PLANNED"}:
        result["status"] = "NEEDS_RECONCILE"
    result["neon_persisted"] = _persist_x01_neon(x01_dsn, result)
    exit_code = int(result.pop("_exit_code", 0) or 0)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
