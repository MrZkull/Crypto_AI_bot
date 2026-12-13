"""Run Contract, Rolling Daily Baseline, Lane Kill Switch, and Exchange-to-Ledger Audit."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from f09_resilience import extract_position_size


@dataclass(frozen=True)
class RollingBaselineResult:
    allowed: bool
    status: str  # OK | LATE_RECOVERED | FAIL_CLOSED_STALE | FAIL_CLOSED_TRANSFER_DETECTED | FAIL_CLOSED_NO_SNAPSHOT
    utc_day: str
    baseline_equity: float | None
    snapshot_age_hours: float | None
    reconciled_delta: float


def evaluate_rolling_daily_baseline(
    *,
    now_utc: datetime,
    snapshots: Sequence[Mapping[str, Any]],
    tx_log_since_midnight: Sequence[Mapping[str, Any]] = (),
    max_staleness_hours: float = 5.0,
    allow_late_recovery: bool = True,
) -> RollingBaselineResult:
    """Resolve daily baseline as last snapshot <= 00:00 UTC, or reconcile via tx log if within staleness bound."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    day_start = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    day_start_ts = day_start.timestamp()
    now_ts = now_utc.timestamp()
    utc_day = day_start.strftime("%Y-%m-%d")

    prior_snaps = [s for s in snapshots if float(s.get("ts") or 0.0) <= day_start_ts]
    if prior_snaps:
        latest = max(prior_snaps, key=lambda s: float(s.get("ts") or 0.0))
        age_h = (day_start_ts - float(latest["ts"])) / 3600.0
        if age_h <= max_staleness_hours:
            return RollingBaselineResult(
                allowed=True,
                status="OK",
                utc_day=utc_day,
                baseline_equity=float(latest["equity"]),
                snapshot_age_hours=round(age_h, 3),
                reconciled_delta=0.0,
            )
        return RollingBaselineResult(
            allowed=False,
            status="FAIL_CLOSED_STALE",
            utc_day=utc_day,
            baseline_equity=None,
            snapshot_age_hours=round(age_h, 3),
            reconciled_delta=0.0,
        )

    post_snaps = [s for s in snapshots if day_start_ts < float(s.get("ts") or 0.0) <= now_ts]
    if not post_snaps or not allow_late_recovery:
        return RollingBaselineResult(
            allowed=False,
            status="FAIL_CLOSED_NO_SNAPSHOT",
            utc_day=utc_day,
            baseline_equity=None,
            snapshot_age_hours=None,
            reconciled_delta=0.0,
        )

    earliest_post = min(post_snaps, key=lambda s: float(s.get("ts") or 0.0))
    post_ts = float(earliest_post["ts"])
    if (post_ts - day_start_ts) / 3600.0 > max_staleness_hours:
        return RollingBaselineResult(
            allowed=False,
            status="FAIL_CLOSED_STALE",
            utc_day=utc_day,
            baseline_equity=None,
            snapshot_age_hours=round((post_ts - day_start_ts) / 3600.0, 3),
            reconciled_delta=0.0,
        )

    net_pnl_and_fees = 0.0
    for tx in tx_log_since_midnight:
        tx_ts = float(tx.get("ts") or 0.0)
        if not (day_start_ts <= tx_ts <= post_ts):
            continue
        tx_type = str(tx.get("type") or "").lower()
        if tx_type in ("transfer", "deposit", "withdrawal"):
            return RollingBaselineResult(
                allowed=False,
                status="FAIL_CLOSED_TRANSFER_DETECTED",
                utc_day=utc_day,
                baseline_equity=None,
                snapshot_age_hours=None,
                reconciled_delta=0.0,
            )
        net_pnl_and_fees += float(tx.get("change") or 0.0)

    reconstructed = float(earliest_post["equity"]) - net_pnl_and_fees
    return RollingBaselineResult(
        allowed=True,
        status="LATE_RECOVERED",
        utc_day=utc_day,
        baseline_equity=round(reconstructed, 6),
        snapshot_age_hours=round((post_ts - day_start_ts) / 3600.0, 3),
        reconciled_delta=round(net_pnl_and_fees, 6),
    )


def check_lane_kill_switch(lane_prefix: str = "F09", env: Mapping[str, str] | None = None) -> tuple[bool, str]:
    """Return (halted, reason) from runtime environment kill-switch flags."""
    src = env if env is not None else os.environ
    global_halt = str(src.get("CRYPTOBOT_GLOBAL_KILL_SWITCH", "")).strip().lower()
    if global_halt in ("1", "true", "yes", "halt"):
        return True, "CRYPTOBOT_GLOBAL_KILL_SWITCH_ACTIVE"
    lane_key = f"{lane_prefix.upper()}_LANE_KILL_SWITCH"
    lane_halt = str(src.get(lane_key, "")).strip().lower()
    if lane_halt in ("1", "true", "yes", "halt"):
        return True, f"{lane_key}_ACTIVE"
    return False, "ARMED"


def build_run_contract(
    *,
    commit_sha: str,
    spec_hash: str,
    ledger_backend: str,
    db_role: str,
    is_owner_role: bool,
    db_missing: Sequence[str],
    account_id: str,
    expected_account_id: str,
    baseline_status: str,
    breaker_state: str,
    unresolved_count: int,
    clock_skew_s: float,
    max_clock_skew_s: float = 5.0,
    kill_switch_halted: bool = False,
) -> dict[str, Any]:
    """Build unified preflight run contract and evaluate fail-closed readiness."""
    failures: list[str] = []
    if not commit_sha or commit_sha == "unknown":
        failures.append("MISSING_COMMIT_SHA")
    if not spec_hash:
        failures.append("MISSING_SPEC_HASH")
    if ledger_backend != "postgres":
        failures.append(f"INVALID_LEDGER_BACKEND:{ledger_backend}")
    if is_owner_role or not db_role:
        failures.append(f"INVALID_DB_ROLE:{db_role}")
    if db_missing:
        failures.extend(list(db_missing))
    if account_id != expected_account_id:
        failures.append(f"ACCOUNT_MISMATCH:{account_id}!={expected_account_id}")
    if baseline_status not in ("OK", "LATE_RECOVERED"):
        failures.append(f"BASELINE_NOT_READY:{baseline_status}")
    if breaker_state != "CLOSED":
        failures.append(f"BREAKER_NOT_CLOSED:{breaker_state}")
    if unresolved_count > 0:
        failures.append(f"UNRESOLVED_INTENTS:{unresolved_count}")
    if abs(clock_skew_s) > max_clock_skew_s:
        failures.append(f"CLOCK_SKEW_EXCEEDED:{clock_skew_s}s")
    if kill_switch_halted:
        failures.append("LANE_KILL_SWITCH_HALTED")

    return {
        "status": "OK" if not failures else "FAIL_CLOSED",
        "failures": failures,
        "commit_sha": commit_sha,
        "spec_hash": spec_hash,
        "ledger_backend": ledger_backend,
        "db_role": db_role,
        "is_owner_role": is_owner_role,
        "account_id": account_id,
        "baseline_status": baseline_status,
        "breaker_state": breaker_state,
        "unresolved_count": unresolved_count,
        "clock_skew_s": round(float(clock_skew_s), 3),
        "kill_switch_halted": kill_switch_halted,
    }


PRE_CUTOVER_HISTORICAL_F09_LABELS: frozenset[str] = frozenset({
    "f09e_btcusdt_f83a4256bc894e",
    "f09s_btcusdt_4ec2cc33549a45",
    "f09f_suiusdt_1797077198",
    "f09f_suiusdt_1797062808",
    "f09f_suiusdt_1797058123",
    "f09f_suiusdt_1797052669",
    "f09f_suiusdt_1797048408",
    "f09f_suiusdt_1797033987",
    "f09f_suiusdt_1797022817",
    "f09f_suiusdt_1797019623",
    "f09f_suiusdt_1797005197",
    "f09f_suiusdt_1796548189",
    "f09f_suiusdt_1796501184",
    "f09f_suiusdt_1796489533",
    "f09f_suiusdt_1796486852",
    "f09f_suiusdt_1796472384",
    "f09f_suiusdt_1796457990",
    "f09f_suiusdt_1796451888",
    "f09f_suiusdt_1796443610",
    "f09f_suiusdt_1796429222",
    "f09f_suiusdt_1796421299",
    "f09f_suiusdt_1796415945",
    "f09f_suiusdt_1796414836",
    "f09f_suiusdt_1796400462",
    "f09f_suiusdt_1796385985",
    "f09f_suiusdt_1796381059",
    "f09f_suiusdt_1796380488",
    "f09f_suiusdt_1796379933",
})


def audit_exchange_to_ledger(
    *,
    exchange_positions: Sequence[Mapping[str, Any]],
    exchange_orders_and_trades: Sequence[Mapping[str, Any]],
    ledger_intents: Sequence[Mapping[str, Any]],
    label_prefixes: tuple[str, ...] = ("f09", "x01"),
) -> dict[str, Any]:
    """Read-only exchange-to-ledger invariant check across open positions and labeled orders/trades."""
    by_inst: dict[str, list[Mapping[str, Any]]] = {}
    by_label: dict[str, Mapping[str, Any]] = {}
    for row in ledger_intents:
        inst = str(row.get("instrument_id") or row.get("instrument_name") or "").strip()
        cid = str(row.get("client_order_id") or "").strip()
        if inst:
            by_inst.setdefault(inst, []).append(row)
        if cid:
            by_label[cid] = row

    anomalies: list[dict[str, Any]] = []
    for pos in exchange_positions:
        size = extract_position_size(pos)
        if abs(size) <= 1e-8:
            continue
        inst = str(pos.get("instrument_name") or "").strip()
        matching = [
            r for r in by_inst.get(inst, [])
            if str(r.get("state") or "").upper() in ("FILLED", "OPEN", "PARTIAL")
            and str(r.get("protection_state") or "").upper() == "PROTECTED"
        ]
        if not matching:
            anomalies.append({"type": "ORPHAN_EXCHANGE_POSITION", "instrument_name": inst, "size": size})

    for item in exchange_orders_and_trades:
        label = str(item.get("label") or item.get("client_order_id") or "").strip()
        if not label:
            continue
        if any(label.lower().startswith(pfx) for pfx in label_prefixes):
            if label not in by_label and label not in PRE_CUTOVER_HISTORICAL_F09_LABELS:
                anomalies.append({"type": "UNTRACKED_LABELED_ACTIVITY", "label": label})

    return {
        "status": "OK" if not anomalies else "ANOMALIES_DETECTED",
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
    }


EXECUTION_HASH_FILES = (
    "deribit_client.py",
    "deribit_execution_gateway.py",
    "exchange_reliability.py",
    "postgres_execution_ledger.py",
    "execution_coordinator.py",
    "execution_runtime.py",
    "daily_risk_control.py",
    "f09_run_contract.py",
    "f09_resilience.py",
    "f09_graduation_gates.py",
    "f09_neon_telemetry.py",
    "scripts/run_f09_testnet_live.py",
    "scripts/run_f09_canary.py",
    "requirements.txt",
    "requirements-postgres.txt",
    ".github/workflows/pipeline_f09_4h_testnet.yml",
    ".github/workflows/f09_canary_dispatch.yml",
    ".github/workflows/ci_test_gate.yml",
)

DEFAULT_CANARY_INSTRUMENTS = frozenset({"DOGE_USDC-PERPETUAL"})


def compute_exec_code_hash(repo_root: str | Path = ".") -> str:
    """Compute deterministic SHA-256 over execution-path code so research-only commits do not reset Gate O."""
    import hashlib
    from pathlib import Path as _Path

    root = _Path(repo_root)
    h = hashlib.sha256()
    for rel in EXECUTION_HASH_FILES:
        p = root / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        if p.is_file():
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        else:
            h.update(b"<MISSING>")
        h.update(b"\0")
    return h.hexdigest()


def is_canary_label(label: str | None) -> bool:
    return "_canary_" in str(label or "").strip().lower()


def find_canary_quarantined_instruments(
    *,
    open_orders: Sequence[Mapping[str, Any]] = (),
    open_positions: Sequence[Mapping[str, Any]] = (),
    unresolved_intents: Sequence[Mapping[str, Any]] = (),
) -> set[str]:
    """Return instrument_names carrying active canary labels so scheduled F09 cycles never interfere."""
    quarantined: set[str] = set()
    for row in open_orders:
        if is_canary_label(row.get("label")):
            inst = str(row.get("instrument_name") or "").strip()
            if inst:
                quarantined.add(inst)
    for row in unresolved_intents:
        if is_canary_label(row.get("client_order_id")) or is_canary_label(row.get("label")):
            inst = str(row.get("instrument_id") or row.get("instrument_name") or "").strip()
            if inst:
                quarantined.add(inst)
    if quarantined:
        for pos in open_positions:
            inst = str(pos.get("instrument_name") or "").strip()
            if inst in quarantined and abs(float(pos.get("size") or 0.0)) > 0:
                quarantined.add(inst)
    return quarantined
