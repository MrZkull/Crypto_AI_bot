#!/usr/bin/env python3
"""Audited operator resolution tool (dry-run by default; SHA-256 plan confirmation required)."""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import certifi
import requests

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("PGSSLROOTCERT", certifi.where())

from exchange_reliability import CircuitBreaker
from execution_coordinator import ExecutionCoordinator
from postgres_execution_ledger import PostgresExecutionLedger


class ReadOnlyDeribitAuditor:
    def __init__(self, client_id: str, client_secret: str, base_url: str = "https://test.deribit.com/api/v2") -> None:
        self.base = base_url.rstrip("/")
        auth = requests.get(
            f"{self.base}/public/auth",
            params={"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret},
            timeout=15,
        ).json()
        token = ((auth.get("result") or {}).get("access_token") or "").strip()
        if not token:
            raise RuntimeError(f"Deribit read-only auth failed: {auth.get('error')}")
        self.headers = {"Authorization": f"Bearer {token}"}

    def _rpc(self, method: str, params: Mapping[str, Any]) -> Any:
        resp = requests.get(f"{self.base}/{method}", params=dict(params), headers=self.headers, timeout=15).json()
        if "error" in resp:
            return {"_rpc_error": resp["error"]}
        return resp.get("result")

    def get_positions(self) -> list[dict[str, Any]]:
        res = self._rpc("private/get_positions", {"currency": "USDC", "kind": "future"})
        return res if isinstance(res, list) else []

    def get_open_orders(self) -> list[dict[str, Any]]:
        res = self._rpc("private/get_open_orders", {"currency": "USDC", "kind": "future"})
        return res if isinstance(res, list) else []

    def get_order_state(self, order_id: str) -> dict[str, Any] | None:
        res = self._rpc("private/get_order_state", {"order_id": order_id})
        return res if isinstance(res, dict) and res.get("order_id") else None

    def get_trades_by_order(self, order_id: str, *, historical: bool) -> list[dict[str, Any]]:
        res = self._rpc("private/get_user_trades_by_order", {"order_id": order_id, "historical": bool(historical)})
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and isinstance(res.get("trades"), list):
            return res["trades"]
        return []


def _git_sha() -> str:
    env_sha = (os.getenv("GITHUB_SHA") or "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _prompt_masked(prompt: str) -> str:
    """Prompt for a secret string while echoing '*' per character (never prints plaintext)."""
    if os.name == "nt" and sys.stdin.isatty():
        import msvcrt

        sys.stdout.write(prompt)
        sys.stdout.flush()
        chars: list[str] = []
        while True:
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                break
            if ch == "\x03":
                sys.stdout.write("\n")
                raise KeyboardInterrupt
            if ch == "\b":
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if ch in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            chars.append(ch)
            sys.stdout.write("*")
            sys.stdout.flush()
        return "".join(chars)
    return getpass.getpass(prompt)


def _sanitize_dsn(raw: str) -> str:
    s = str(raw or "").strip()
    if s.lower().startswith("psql "):
        s = s[5:].strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    return s


def _resolve_ipv4_doh(hostname: str) -> str | None:
    for url in ("https://1.1.1.1/dns-query", "https://dns.google/resolve"):
        try:
            r = requests.get(
                url,
                params={"name": hostname, "type": "A"},
                headers={"accept": "application/dns-json"},
                timeout=10,
            ).json()
            for ans in (r.get("Answer") or []):
                if ans.get("type") == 1 and ans.get("data"):
                    return str(ans["data"]).strip()
        except Exception:
            continue
    return None


def _apply_doh_hostaddr_if_needed(dsn: str) -> str:
    """Resolve Neon hostname via DoH if ISP DNS fails and inject hostaddr= (keeps verify-full TLS SNI)."""
    clean = _sanitize_dsn(dsn)
    if not clean or "://" not in clean:
        return clean
    parts = urlsplit(clean)
    host = parts.hostname or ""
    if not host:
        return clean
    q = dict(parse_qsl(parts.query, keep_blank_values=True))
    if "hostaddr" in q:
        return clean
    try:
        socket.getaddrinfo(host, parts.port or 5432)
        return clean
    except OSError:
        ip = _resolve_ipv4_doh(host)
        if not ip:
            return clean
        print(f"  [DNS fallback] Local ISP DNS failed for {host}; using DoH-resolved {ip} with verify-full TLS SNI.", file=sys.stderr)
        q["hostaddr"] = ip
        return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(q), parts.fragment))


def _canonical_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_resolution_plan(
    ledger: PostgresExecutionLedger,
    deribit: ReadOnlyDeribitAuditor,
    *,
    account_id: str,
    mode: str,
    reason_code: str,
    max_items: int,
) -> dict[str, Any]:
    pos_r1 = deribit.get_positions()
    ord_r1 = deribit.get_open_orders()
    time.sleep(0.5)
    pos_r2 = deribit.get_positions()
    ord_r2 = deribit.get_open_orders()

    open_insts = {
        str(p.get("instrument_name") or "")
        for p in (pos_r1 + pos_r2)
        if abs(float(p.get("size_currency") or p.get("size") or 0.0)) > 1e-8
    }
    open_oids = {
        str(o.get("order_id") or "").strip()
        for o in (ord_r1 + ord_r2)
        if str(o.get("order_id") or "").strip()
    }

    attn = ledger.get_attention_set(exchange="DERIBIT", environment="testnet", account_id=account_id)
    actions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    if mode in ("children", "all"):
        for child in attn.get("NEEDS_CHILD_RESOLUTION", []):
            if len(actions) >= max_items:
                break
            cid = str(child.get("intent_id") or "")
            inst = str(child.get("instrument_id") or "")
            oid = str(child.get("exchange_order_id") or "").strip()
            if inst in open_insts:
                skipped.append({"intent_id": cid, "reason": "INSTRUMENT_POSITION_OPEN_ON_EXCHANGE"})
                continue
            if not oid or oid in open_oids:
                skipped.append({"intent_id": cid, "reason": "ORDER_MISSING_ID_OR_STILL_OPEN"})
                continue
            ord_state = deribit.get_order_state(oid)
            if ord_state is not None:
                st = str(ord_state.get("order_state") or "").lower()
                filled_amt = Decimal(str(ord_state.get("filled_amount") or "0"))
                if filled_amt > 0 or st == "filled":
                    skipped.append({"intent_id": cid, "reason": f"CHILD_HAS_FILLS:{filled_amt}"})
                    continue
                if st not in {"cancelled", "canceled", "expired", "rejected"}:
                    skipped.append({"intent_id": cid, "reason": f"CHILD_NON_TERMINAL_ON_EXCHANGE:{st}"})
                    continue
                evidence = {"two_read_flat_verified": True, "order_id": oid, "exchange_order_state": st, "filled_amount": "0"}
            else:
                recent_tr = deribit.get_trades_by_order(oid, historical=False)
                hist_tr = deribit.get_trades_by_order(oid, historical=True)
                if len(recent_tr) > 0 or len(hist_tr) > 0:
                    skipped.append({"intent_id": cid, "reason": f"CHILD_TRADES_FOUND:{len(recent_tr) + len(hist_tr)}"})
                    continue
                evidence = {
                    "two_read_flat_verified": True,
                    "order_id": oid,
                    "exchange_order_state": "NOT_FOUND_PRUNED",
                    "recent_trades_count": 0,
                    "historical_trades_count": 0,
                }
            actions.append({
                "target_type": "EXIT_CHILD_INTENT",
                "target_id": cid,
                "client_order_id": str(child.get("client_order_id") or ""),
                "instrument_id": inst,
                "action": "TRANSITION_CHILD_CANCELLED",
                "reason_code": reason_code,
                "evidence": evidence,
            })

    if mode in ("flat_unexplained", "all"):
        seen_pids: set[str] = set()
        candidates = list(attn.get("NEEDS_OPERATOR", [])) + [
            r for r in attn.get("BLOCKING", [])
            if not bool(r.get("reduce_only"))
            and str(r.get("state") or "") == "FILLED"
            and str(r.get("protection_state") or "") == "UNPROTECTED"
        ]
        for parent in candidates:
            if len(actions) >= max_items:
                break
            pid = str(parent.get("intent_id") or "")
            if not pid or pid in seen_pids:
                continue
            seen_pids.add(pid)
            inst = str(parent.get("instrument_id") or "")
            if inst in open_insts:
                skipped.append({"intent_id": pid, "reason": "INSTRUMENT_POSITION_OPEN_ON_EXCHANGE"})
                continue
            actions.append({
                "target_type": "PARENT_INTENT",
                "target_id": pid,
                "client_order_id": str(parent.get("client_order_id") or ""),
                "instrument_id": inst,
                "action": "RESOLVE_FLAT_UNEXPLAINED",
                "reason_code": reason_code,
                "evidence": {
                    "two_read_flat_verified": True,
                    "instrument_id": inst,
                    "previous_protection_state": str(parent.get("protection_state") or ""),
                },
            })

    if mode == "repair_inconsistent_flat":
        rows_incon: list[dict[str, Any]] = []
        if hasattr(ledger, "unresolved_intents"):
            for ur in ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id=account_id) or []:
                if (
                    str(ur.get("protection_state") or "") == "FLAT_VERIFIED"
                    and Decimal(str(ur.get("required_protection_quantity") or "0")) != 0
                ):
                    rows_incon.append(ur)
        for ur in rows_incon:
            if len(actions) >= max_items:
                break
            pid = str(ur.get("intent_id") or "")
            inst = str(ur.get("instrument_id") or "")
            if not pid:
                continue
            if inst in open_insts:
                skipped.append({"intent_id": pid, "reason": "INSTRUMENT_POSITION_OPEN_ON_EXCHANGE"})
                continue
            if any(str(o.get("instrument_name") or "") == inst for o in (ord_r1 + ord_r2)):
                skipped.append({"intent_id": pid, "reason": "INSTRUMENT_HAS_OPEN_ORDERS_ON_EXCHANGE"})
                continue
            before_req = str(ur.get("required_protection_quantity") or "0")
            before_prot = str(ur.get("protected_quantity") or "0")
            actions.append({
                "target_type": "PARENT_INTENT",
                "target_id": pid,
                "client_order_id": str(ur.get("client_order_id") or ""),
                "instrument_id": inst,
                "action": "REPAIR_INCONSISTENT_FLAT_REQUIRED_QTY",
                "reason_code": reason_code,
                "before": {
                    "protection_state": str(ur.get("protection_state") or ""),
                    "required_protection_quantity": before_req,
                    "protected_quantity": before_prot,
                },
                "after": {
                    "protection_state": "FLAT_VERIFIED",
                    "required_protection_quantity": "0",
                    "protected_quantity": "0",
                },
                "evidence": {
                    "two_read_flat_verified": True,
                    "instrument_id": inst,
                    "before_required_protection_quantity": before_req,
                    "before_protected_quantity": before_prot,
                    "after_required_protection_quantity": "0",
                    "after_protected_quantity": "0",
                },
            })

    plan_core = {"account_id": account_id, "mode": mode, "reason_code": reason_code, "actions": actions}
    return {
        "account_id": account_id,
        "mode": mode,
        "reason_code": reason_code,
        "actions_count": len(actions),
        "skipped_count": len(skipped),
        "plan_sha256": _canonical_hash(plan_core),
        "actions": actions,
        "skipped": skipped,
    }


def _inspect_intent_events(ledger: Any, intent_id: str) -> dict[str, Any]:
    """Read-only forensic dump of an intent row and its append-only order_events history."""
    row = ledger.get_intent(intent_id) if hasattr(ledger, "get_intent") else None
    events: list[dict[str, Any]] = []
    if hasattr(ledger, "events_for_intent"):
        events = list(ledger.events_for_intent(intent_id) or [])
    elif hasattr(ledger, "_connect"):
        with ledger._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT event_id, intent_id, state, event_type, payload_json, created_at "
                    "FROM order_events WHERE intent_id = %s ORDER BY event_id ASC",
                    (str(intent_id),),
                )
                events = [dict(r) for r in cur.fetchall()]
    return {"intent": row, "events": events}


def main() -> int:
    ap = argparse.ArgumentParser(description="Audited operator resolution tool (dry-run by default)")
    ap.add_argument("--account-id", required=True, choices=["deribit_testnet_f09", "deribit_testnet_x01"])
    ap.add_argument("--mode", default="children", choices=["children", "flat_unexplained", "repair_inconsistent_flat", "all"])
    ap.add_argument("--reason-code", default="OPERATOR_RESOLVE")
    ap.add_argument("--inspect-intent", default="", help="Read-only: print intent + order_events history as JSON and exit")
    ap.add_argument("--dsn-env", default="", help="Optional env var name overriding Neon DSN lookup")
    ap.add_argument("--actor", default=os.getenv("GITHUB_ACTOR") or "operator")
    ap.add_argument("--run-id", default=os.getenv("GITHUB_RUN_ID") or f"local-{int(time.time())}")
    ap.add_argument("--max-items", type=int, default=25)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--confirm-sha256", default="")
    args = ap.parse_args()

    if args.max_items < 1 or args.max_items > 100:
        raise ValueError("--max-items must be between 1 and 100")

    if args.inspect_intent:
        override_dsn = _sanitize_dsn(os.getenv(args.dsn_env, "")) if args.dsn_env else ""
        dsn = override_dsn or _sanitize_dsn(
            (os.getenv("X01_LEDGER_READER_DSN") or os.getenv("X01_NEON_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "")
            if args.account_id == "deribit_testnet_x01"
            else (os.getenv("EXECUTION_LEDGER_READONLY_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "")
        )
        if not dsn:
            _proj = "cryptobot-x01_New" if args.account_id == "deribit_testnet_x01" else "cryptobot-f09_New"
            dsn = _sanitize_dsn(
                _prompt_masked(f"Paste READ-ONLY DSN from Neon project '{_proj}' (Database: neondb, Role: cryptobot_ledger_reader): ")
            )
        if not dsn:
            raise RuntimeError("Missing Neon DSN for --inspect-intent")
        dsn = _apply_doh_hostaddr_if_needed(dsn)
        ledger = PostgresExecutionLedger(dsn, initialize_schema=False, sslmode="verify-full")
        try:
            print(json.dumps(_inspect_intent_events(ledger, args.inspect_intent.strip()), indent=2, default=str))
            return 0
        finally:
            ledger.close()

    if args.account_id == "deribit_testnet_x01":
        dsn = _sanitize_dsn(os.getenv("X01_NEON_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "")
        cid = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_ID") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
        csec = (os.getenv("DERIBIT_TESTNET_X01_CLIENT_SECRET") or os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
        _proj = "cryptobot-x01_New"
        _wrole = "x01_writer"
    else:
        dsn = _sanitize_dsn(os.getenv("EXECUTION_LEDGER_DSN") or "")
        cid = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or "").strip()
        csec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or "").strip()
        _proj = "cryptobot-f09_New"
        _wrole = "cryptobot_writer"

    if not dsn:
        dsn = _sanitize_dsn(_prompt_masked(f"Paste WRITER DSN from Neon project '{_proj}' (Database: neondb, Role: {_wrole}): "))
    if not cid:
        cid = _prompt_masked(f"Paste Deribit Testnet Client ID (Account: {args.account_id} -> API -> Client ID): ").strip()
    if not csec:
        csec = _prompt_masked(f"Paste Deribit Testnet Client Secret (Account: {args.account_id} -> API -> Client Secret): ").strip()
    if not dsn or not cid or not csec:
        raise RuntimeError("Missing required Neon DSN or Deribit credentials")

    dsn = _apply_doh_hostaddr_if_needed(dsn)
    mig_dsn = _sanitize_dsn(os.getenv("EXECUTION_LEDGER_MIGRATION_DSN") or "")
    if args.mode == "repair_inconsistent_flat" and not mig_dsn:
        mig_dsn = _sanitize_dsn(
            _prompt_masked(f"Paste OWNER DSN from Neon project '{_proj}' (Database: neondb, Role: neondb_owner) [Enter to skip]: ")
        )
    if mig_dsn:
        mig_dsn = _apply_doh_hostaddr_if_needed(mig_dsn)
    if mig_dsn:
        import psycopg
        with psycopg.connect(mig_dsn, sslmode="verify-full", autocommit=True) as mconn:
            mconn.execute("""
                CREATE TABLE IF NOT EXISTS operator_resolutions (
                    resolution_id TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    commit_sha TEXT NOT NULL,
                    evidence_hash TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at DOUBLE PRECISION NOT NULL
                );
            """)

    deribit = ReadOnlyDeribitAuditor(cid, csec)
    ledger = PostgresExecutionLedger(dsn, initialize_schema=False, sslmode="verify-full")
    try:
        plan = build_resolution_plan(
            ledger, deribit, account_id=args.account_id, mode=args.mode,
            reason_code=args.reason_code, max_items=args.max_items,
        )
        if not args.execute:
            print(json.dumps({"dry_run": True, **plan}, indent=2, default=str))
            return 0

        if not args.confirm_sha256 or args.confirm_sha256.strip() != plan["plan_sha256"]:
            raise RuntimeError(f"Confirmation hash mismatch: expected {plan['plan_sha256']}, got {args.confirm_sha256!r}")

        import random
        from exchange_reliability import StaleWriterFence

        lease_key = f"DERIBIT:TESTNET:{args.account_id}"
        owner_id = f"op-resolve-{args.run_id}"

        def _acquire_fence_bounded(max_wait_s: float = 150.0):
            deadline = time.monotonic() + max_wait_s
            while True:
                f = ledger.acquire_fenced_run_lease(lease_key, owner_id, ttl_seconds=120.0)
                if f is not None:
                    return f
                if time.monotonic() >= deadline:
                    raise RuntimeError("Could not acquire writer lease for operator resolution within timeout")
                time.sleep(min(8.0 + random.uniform(0.2, 2.0), max(0.2, deadline - time.monotonic())))

        fence = _acquire_fence_bounded()
        coordinator = ExecutionCoordinator(
            ledger,
            CircuitBreaker(),
            exchange="DERIBIT",
            environment="testnet",
            account_id=args.account_id,
            writer_fence=fence,
        )
        commit_sha = _git_sha()
        applied: list[dict[str, Any]] = []
        try:
            for item in plan["actions"]:
                ev_json = json.dumps(item["evidence"], sort_keys=True, default=str)
                ev_hash = _canonical_hash(item["evidence"])
                res_id = f"opres_{uuid.uuid4().hex[:20]}"
                for attempt in range(4):
                    try:
                        if item["action"] == "TRANSITION_CHILD_CANCELLED":
                            coordinator.reconcile_orphan_stop_order_gone(
                                item["target_id"],
                                evidence_ref=res_id,
                                exchange_order_id=item["evidence"].get("order_id"),
                                details={**item["evidence"], "operator_resolution_id": res_id, "reason_code": args.reason_code},
                            )
                        elif item["action"] == "RESOLVE_FLAT_UNEXPLAINED":
                            cur_row = ledger.get_intent(item["target_id"]) or {}
                            if str(cur_row.get("protection_state") or "") == "UNPROTECTED":
                                # Re-verify two-read flat state inside the writer fence (avoid TOCTOU with dry-run)
                                ts_r1 = time.time()
                                pos_v1 = deribit.get_positions()
                                ord_v1 = deribit.get_open_orders()
                                time.sleep(0.5)
                                ts_r2 = time.time()
                                pos_v2 = deribit.get_positions()
                                ord_v2 = deribit.get_open_orders()
                                inst_v = str(item.get("instrument_id") or "")
                                live_insts = {
                                    str(p.get("instrument_name") or "")
                                    for p in (pos_v1 + pos_v2)
                                    if abs(float(p.get("size_currency") or p.get("size") or 0.0)) > 1e-8
                                }
                                if inst_v and inst_v in live_insts:
                                    raise RuntimeError(
                                        f"Instrument {inst_v} has an open position on exchange during execute; aborting resolution"
                                    )
                                open_ord_cnt = sum(
                                    1
                                    for o in (ord_v1 + ord_v2)
                                    if str(o.get("instrument_name") or "") == inst_v
                                )
                                if open_ord_cnt > 0:
                                    raise RuntimeError(
                                        f"Instrument {inst_v} has {open_ord_cnt} open orders on exchange during execute; aborting resolution"
                                    )
                                if hasattr(ledger, "active_protection_links"):
                                    active_links = list(ledger.active_protection_links(item["target_id"]) or [])
                                    for lnk in active_links:
                                        prot_id = lnk.get("protective_intent_id") if isinstance(lnk, dict) else None
                                        if prot_id:
                                            ledger.deactivate_protection_links(
                                                protective_intent_id=str(prot_id),
                                                writer_fence=coordinator.writer_fence,
                                            )
                                    if active_links and ledger.active_protection_links(item["target_id"]):
                                        ledger.deactivate_protection_links(
                                            parent_intent_id=item["target_id"],
                                            writer_fence=coordinator.writer_fence,
                                        )
                                ledger.mark_flat_unexplained(
                                    item["target_id"],
                                    evidence={
                                        **item["evidence"],
                                        "positions_snapshot_complete": True,
                                        "open_orders_snapshot_complete": True,
                                        "signed_position_zero": True,
                                        "open_order_count": 0,
                                        "positions_verified_flat_reads": 2,
                                        "snapshot_timestamps": [ts_r1, ts_r2],
                                        "reason": "operator_verified_oob_flat",
                                    },
                                    writer_fence=coordinator.writer_fence,
                                )
                            from decimal import Decimal as _Dec, InvalidOperation as _InvOp
                            raw_px = (
                                cur_row.get("average_fill_price")
                                or cur_row.get("avg_fill_price")
                                or cur_row.get("average_price")
                                or (cur_row.get("payload") or {}).get("price")
                                or item["evidence"].get("exit_price")
                            )
                            excluded_stats = False
                            exit_px_arg: str | None = None
                            try:
                                px_val = _Dec(str(raw_px)) if raw_px is not None else _Dec("0")
                                if not px_val.is_finite() or px_val <= 0:
                                    exit_px_arg = None
                                    excluded_stats = True
                                else:
                                    exit_px_arg = str(px_val)
                            except (_InvOp, TypeError, ValueError):
                                exit_px_arg = None
                                excluded_stats = True
                            ledger.resolve_flat_unexplained(
                                item["target_id"],
                                exit_price=exit_px_arg,
                                resolved_by=f"{args.actor}:{res_id}",
                                evidence={
                                    **item["evidence"],
                                    "operator_resolution_id": res_id,
                                    "reason_code": args.reason_code,
                                    "price_backfill_excluded_from_stats": excluded_stats,
                                    "price_status": "UNPRICED" if exit_px_arg is None else "PRICED",
                                },
                                excluded_from_stats=excluded_stats,
                                writer_fence=coordinator.writer_fence,
                            )
                        elif item["action"] == "REPAIR_INCONSISTENT_FLAT_REQUIRED_QTY":
                            cur_row = ledger.get_intent(item["target_id"]) or {}
                            if str(cur_row.get("protection_state") or "") != "FLAT_VERIFIED":
                                continue
                            # Re-verify two-read exchange flat inside writer fence before clearing residual req qty
                            ts_r1 = time.time()
                            pos_v1 = deribit.get_positions()
                            ord_v1 = deribit.get_open_orders()
                            time.sleep(0.5)
                            ts_r2 = time.time()
                            pos_v2 = deribit.get_positions()
                            ord_v2 = deribit.get_open_orders()
                            inst_v = str(item.get("instrument_id") or "")
                            live_insts = {
                                str(p.get("instrument_name") or "")
                                for p in (pos_v1 + pos_v2)
                                if abs(float(p.get("size_currency") or p.get("size") or 0.0)) > 1e-8
                            }
                            if inst_v and inst_v in live_insts:
                                raise RuntimeError(f"Instrument {inst_v} has live exposure during execute; aborting repair")
                            if any(str(o.get("instrument_name") or "") == inst_v for o in (ord_v1 + ord_v2)):
                                raise RuntimeError(f"Instrument {inst_v} has open orders during execute; aborting repair")
                            before_req = str(cur_row.get("required_protection_quantity") or "0")
                            before_prot = str(cur_row.get("protected_quantity") or "0")
                            repair_ev = {
                                **item["evidence"],
                                "operator_resolution_id": res_id,
                                "reason_code": args.reason_code,
                                "before_required_protection_quantity": before_req,
                                "before_protected_quantity": before_prot,
                                "after_required_protection_quantity": "0",
                                "after_protected_quantity": "0",
                                "snapshot_timestamps": [ts_r1, ts_r2],
                            }
                            now_rep = time.time()
                            if hasattr(ledger, "_connect"):
                                with ledger._connect() as conn:
                                    with conn.cursor() as cur:
                                        if hasattr(ledger, "_assert_writer_fence"):
                                            ledger._assert_writer_fence(cur, coordinator.writer_fence)
                                        cur.execute(
                                            "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0', updated_at=%s "
                                            "WHERE intent_id=%s AND protection_state='FLAT_VERIFIED'",
                                            (now_rep, item["target_id"]),
                                        )
                                        cur.execute(
                                            "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                                            (item["target_id"], str(cur_row.get("state") or "FILLED"), "OPERATOR_FLAT_REQUIRED_QTY_REPAIRED", json.dumps(repair_ev, sort_keys=True), now_rep),
                                        )
                            elif hasattr(ledger, "_conn") and hasattr(ledger, "_lock"):
                                with ledger._lock:
                                    ledger._conn.execute(
                                        "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0', updated_at=? "
                                        "WHERE intent_id=? AND protection_state='FLAT_VERIFIED'",
                                        (now_rep, item["target_id"]),
                                    )
                                    ledger._conn.execute(
                                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                                        (item["target_id"], str(cur_row.get("state") or "FILLED"), "OPERATOR_FLAT_REQUIRED_QTY_REPAIRED", json.dumps(repair_ev, sort_keys=True), now_rep),
                                    )
                                    ledger._conn.commit()
                        break
                    except StaleWriterFence:
                        if attempt >= 3:
                            raise
                        fence = _acquire_fence_bounded(max_wait_s=60.0)
                        coordinator.writer_fence = fence
                try:
                    ledger.record_operator_resolution(
                        resolution_id=res_id, exchange="DERIBIT", environment="testnet",
                        account_id=args.account_id, target_type=item["target_type"],
                        target_id=item["target_id"], action=item["action"],
                        reason_code=args.reason_code, actor=args.actor, run_id=str(args.run_id),
                        commit_sha=commit_sha, evidence_hash=ev_hash, evidence_json=ev_json,
                        created_at=time.time(),
                    )
                except Exception as rec_exc:
                    import sys
                    print(f"[operator_resolve] warning: record_operator_resolution failed for {res_id}: {rec_exc}", file=sys.stderr)
                applied.append({"resolution_id": res_id, "target_id": item["target_id"], "action": item["action"]})
        finally:
            ledger.release_fenced_run_lease(fence)

        constraint_validated = False
        if args.mode == "repair_inconsistent_flat" and mig_dsn:
            import psycopg
            with psycopg.connect(mig_dsn, sslmode="verify-full", autocommit=True) as mconn:
                rem = mconn.execute(
                    "SELECT COUNT(*) FROM order_intents WHERE protection_state = 'FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0"
                ).fetchone()[0]
                if int(rem or 0) == 0:
                    mconn.execute(
                        """
                        DO $$
                        BEGIN
                            IF EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chk_flat_verified_zero_required_qty') THEN
                                ALTER TABLE order_intents VALIDATE CONSTRAINT chk_flat_verified_zero_required_qty;
                            END IF;
                        END
                        $$;
                        """
                    )
                    constraint_validated = True

        print(json.dumps({"dry_run": False, "applied_count": len(applied), "constraint_validated": constraint_validated, "applied": applied}, indent=2, default=str))
        return 0
    finally:
        ledger.close()


if __name__ == "__main__":
    raise SystemExit(main())
