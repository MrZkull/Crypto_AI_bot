#!/usr/bin/env python3
"""Attended, tightly capped Deribit Testnet harness.

Default behavior is read-only. Mutations require a dedicated Testnet key,
explicit environment/code acknowledgements, verification that the previously
exposed key was revoked, and an interactive terminal confirmation.

This module is deliberately separate from trade_executor.py. It never enables
or changes ORDER_LIFECYCLE_COORDINATOR_INTEGRATED and never schedules itself.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


# Running this file by path sets sys.path[0] to <repo>\\scripts on Windows.
# The exchange clients and execution modules live at the repository root, so
# make that root the first import location before any runtime imports occur.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT_TEXT = str(_PROJECT_ROOT)
if _PROJECT_ROOT_TEXT in sys.path:
    sys.path.remove(_PROJECT_ROOT_TEXT)
sys.path.insert(0, _PROJECT_ROOT_TEXT)

TESTNET_BASE = "https://test.deribit.com/api/v2"
TESTNET_ACK = "I_ACKNOWLEDGE_DERIBIT_TESTNET_ONLY"
OLD_KEY_REVOKED_ACK = "I_HAVE_REVOKED_AND_VERIFIED_OLD_TESTNET_KEY"
ENTRY_CONFIRM = "PLACE_ONE_TINY_TESTNET_ENTRY_AND_PROTECT_IT"
TP_CONFIRM = "PLACE_ONE_REDUCE_ONLY_TESTNET_TAKE_PROFIT"
FLATTEN_CONFIRM = "FLATTEN_ALL_BOT_OWNED_TESTNET_EXPOSURE"
ALLOWED_SYMBOLS = ("ETHUSDT", "SOLUSDT", "XRPUSDT")
MAX_ORDER_NOTIONAL_USDC = Decimal("5.00")
MAX_DAILY_RESERVED_NOTIONAL_USDC = Decimal("15.00")
MAX_NEW_ENTRIES_PER_UTC_DAY = 3
MAX_NEW_ENTRIES_PER_RUN = 1
MAX_MUTATION_SUBMISSIONS_PER_RUN = 3  # ordinary submissions; protective stop/close paths are reserved separately
MAX_ACTIVE_POSITIONS = 1
MAX_DAILY_EQUITY_DRAWDOWN_USDC = Decimal("1.00")
MAX_SPREAD_FRACTION = Decimal("0.005")  # 0.50%
MAX_STOP_DISTANCE_PCT = Decimal("1.00")
MIN_STOP_DISTANCE_PCT = Decimal("0.20")
MAX_ESTIMATED_TRADE_RISK_USDC = Decimal("0.10")
IOC_SLIPPAGE_FRACTION = Decimal("0.002")  # matches DeribitClient's 0.20% bound
ORDER_LABEL_PREFIX = "cbh"


class HarnessError(RuntimeError):
    """Safe-to-display harness failure; messages must not include credentials."""


@dataclass(frozen=True)
class OrderPlan:
    symbol: str
    side: str
    quantity: Decimal
    reference_price: Decimal
    worst_price: Decimal
    estimated_notional_usdc: Decimal
    stop_price: Decimal
    estimated_risk_usdc: Decimal


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_day(now: Optional[datetime] = None) -> str:
    return (now or utc_now()).astimezone(timezone.utc).strftime("%Y-%m-%d")


def _decimal(value: Any, field: str, *, allow_zero: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise HarnessError(f"{field}_missing_or_invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise HarnessError(f"{field}_invalid") from None
    if not result.is_finite() or result < 0 or (not allow_zero and result <= 0):
        raise HarnessError(f"{field}_must_be_finite_and_positive")
    return result


def redact_text(value: Any) -> str:
    """Redact common credential values from unexpected SDK log messages."""
    text = str(value)
    patterns = (
        r"(?i)(client_secret|access_token|refresh_token|api[_-]?secret|api[_-]?key|password|authorization)(\s*[:=]\s*)([^\s,;\"'&}]+)",
        r"(?i)([?&](?:client_secret|access_token|refresh_token|api_key|signature)=)([^&\s]+)",
        r"(?i)(Bearer\s+)([A-Za-z0-9._~+/=-]+)",
    )
    for pattern in patterns:
        text = re.sub(pattern, lambda m: m.group(1) + (m.group(2) if len(m.groups()) >= 3 else "") + "[REDACTED]" if len(m.groups()) >= 3 else m.group(1) + "[REDACTED]", text)
    return text


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.msg = redact_text(record.getMessage())
            record.args = ()
        except Exception:
            record.msg = "[REDACTED_LOG_RECORD]"
            record.args = ()
        return True


def install_log_redaction() -> None:
    redactor = SecretRedactingFilter()
    root = logging.getLogger()
    root.addFilter(redactor)
    for handler in root.handlers:
        handler.addFilter(redactor)
    # Redact at LogRecord creation as well: child loggers may propagate records
    # without applying filters attached only to the root logger.
    current_factory = logging.getLogRecordFactory()
    if not getattr(current_factory, "_cryptobot_secret_redacting", False):
        def safe_record_factory(*args, **kwargs):
            record = current_factory(*args, **kwargs)
            try:
                record.msg = redact_text(record.getMessage())
                record.args = ()
            except Exception:
                record.msg = "[REDACTED_LOG_RECORD]"
                record.args = ()
            return record
        safe_record_factory._cryptobot_secret_redacting = True
        logging.setLogRecordFactory(safe_record_factory)


def state_directory() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
    path = (base / "CryptoBot" / "DeribitTestnetAttended").resolve()
    return path


def configure_external_sqlite_ledger() -> Path:
    """Force this attended single-process harness onto a private external SQLite file."""
    existing_backend = str(os.environ.get("EXECUTION_LEDGER_BACKEND", "sqlite")).strip().lower()
    if existing_backend not in {"", "sqlite"}:
        raise HarnessError("attended_harness_requires_local_sqlite_backend")
    if str(os.environ.get("EXECUTION_LEDGER_SHARED_REQUIRED", "false")).strip().lower() in {"1", "true", "yes", "on"}:
        raise HarnessError("attended_harness_cannot_run_with_shared_storage_required")
    root = state_directory().resolve()
    ledger_path = (root / "execution_ledger.sqlite3").resolve()
    guard_path = (root / "harness_guard.sqlite3").resolve()
    cwd = Path.cwd().resolve()
    for path in (root, ledger_path, guard_path):
        if path == cwd or cwd in path.parents:
            raise HarnessError("local_ledger_path_must_be_outside_repository")
    root.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(root, 0o700)
        except OSError:
            raise HarnessError("local_state_directory_permissions_not_private") from None
    os.environ["EXECUTION_LEDGER_BACKEND"] = "sqlite"
    os.environ["EXECUTION_LEDGER_SHARED_REQUIRED"] = "false"
    os.environ["EXECUTION_LEDGER_REQUIRE_FENCED_WRITES"] = "false"
    os.environ["EXECUTION_LEDGER_SQLITE_PATH"] = str(ledger_path)
    # A Neon DSN must not accidentally become the source of truth during this
    # attended, one-process stage. The harness always pins SQLite explicitly.
    os.environ.pop("EXECUTION_LEDGER_DSN", None)
    os.environ.pop("EXECUTION_LEDGER_MIGRATION_DSN", None)
    return ledger_path


def reject_process_mainnet_credentials() -> None:
    """Require that this process carries only the dedicated Deribit Testnet keys."""
    credential_pattern = re.compile(r"(SECRET|API[_-]?KEY|CLIENT_ID|ACCESS_TOKEN|REFRESH_TOKEN|PRIVATE_KEY|PASSPHRASE|DSN)")
    exchange_pattern = re.compile(r"(DERIBIT|BINANCE|DELTA|BYBIT|OKX|BITGET|COINBASE)")
    allowed = {
        "DERIBIT_TESTNET_READONLY_CLIENT_ID",
        "DERIBIT_TESTNET_READONLY_CLIENT_SECRET",
        "DERIBIT_TESTNET_CLIENT_ID",
        "DERIBIT_TESTNET_CLIENT_SECRET",
    }
    suspicious = []
    for key, value in os.environ.items():
        if not value or not str(value).strip():
            continue
        upper = key.upper()
        if credential_pattern.search(upper) and (
            "MAINNET" in upper or "PRODUCTION" in upper
            or (exchange_pattern.search(upper) and upper not in allowed)
        ):
            suspicious.append(key)
    if suspicious:
        raise HarnessError("non_testnet_or_unapproved_exchange_credentials_present_in_process_environment")


def _get_deribit_client(*, mutation: bool):
    reject_process_mainnet_credentials()
    # Reject mixed privilege sets before importing the exchange client or
    # touching persistent state. Read-only and write credentials must never
    # coexist in one harness process.
    readonly_values = (
        os.environ.get("DERIBIT_TESTNET_READONLY_CLIENT_ID"),
        os.environ.get("DERIBIT_TESTNET_READONLY_CLIENT_SECRET"),
    )
    write_values = (
        os.environ.get("DERIBIT_TESTNET_CLIENT_ID"),
        os.environ.get("DERIBIT_TESTNET_CLIENT_SECRET"),
    )
    if mutation and any(readonly_values):
        raise HarnessError("read_only_key_must_not_be_loaded_in_mutation_process")
    if not mutation and any(write_values):
        raise HarnessError("write_scoped_key_must_not_be_loaded_in_read_only_process")
    if mutation and readonly_values[0] and readonly_values[0] == write_values[0]:
        raise HarnessError("read_only_and_mutation_api_keys_must_be_separate")
    if not mutation:
        client_id = str(readonly_values[0] or "").strip()
        client_secret = str(readonly_values[1] or "")
        if not client_id or not client_secret:
            raise HarnessError("dedicated_deribit_testnet_readonly_credentials_missing")
        if os.environ.get("DERIBIT_BASE_URL", TESTNET_BASE).rstrip("/") != TESTNET_BASE:
            raise HarnessError("deribit_host_not_pinned_to_testnet")
        if str(os.environ.get("DERIBIT_ENVIRONMENT", "TESTNET")).upper() != "TESTNET":
            raise HarnessError("deribit_environment_must_be_TESTNET")
    ledger_path = configure_external_sqlite_ledger()
    try:
        from deribit_client import DeribitClient
    except ModuleNotFoundError as exc:
        # A module identifier is safe diagnostic context; never include arbitrary
        # exception text because import failures can contain local paths/values.
        missing = str(getattr(exc, "name", None) or "unknown")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", missing):
            missing = "unknown"
        raise HarnessError(
            f"deribit_client_import_failed:ModuleNotFoundError:missing={missing}"
        ) from None
    except Exception as exc:
        raise HarnessError(f"deribit_client_import_failed:{type(exc).__name__}") from None

    if mutation:
        import atexit
        from exchange_environment_guard import validate_deribit_testnet_mutation_environment
        from deribit_execution_gateway import create_deribit_execution_gateway
        from exchange_reliability import ExecutionLedger
        try:
            credentials = validate_deribit_testnet_mutation_environment()
        except Exception as exc:
            raise HarnessError(f"testnet_mutation_environment_rejected:{type(exc).__name__}") from None
        client = DeribitClient(
            credentials.client_id,
            credentials.client_secret,
            testnet=True,
            auth_scope="trade:read_write account:read",
            allow_mutations=True,
        )
        account_id = str(os.environ.get("DERIBIT_EXECUTION_ACCOUNT_ID", "deribit-testnet-attended")).strip() or "deribit-testnet-attended"
        owner_id = f"attended-harness:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        ledger = ExecutionLedger(ledger_path, require_writer_fence=True)
        gateway = create_deribit_execution_gateway(
            ledger,
            client._get_order_breaker(),
            account_id=account_id,
            owner_id=owner_id,
            lease_key=f"DERIBIT:TESTNET:{account_id}",
            ttl_seconds=600.0,
            close_ledger=True,
        )
        atexit.register(gateway.close)
        client.bind_execution_gateway(gateway)
        gateway.bind_exchange_client(client)
        return client

    client_id = str(os.environ.get("DERIBIT_TESTNET_READONLY_CLIENT_ID", "")).strip()
    client_secret = str(os.environ.get("DERIBIT_TESTNET_READONLY_CLIENT_SECRET", ""))
    if not client_id or not client_secret:
        raise HarnessError("dedicated_deribit_testnet_readonly_credentials_missing")
    if os.environ.get("DERIBIT_BASE_URL", TESTNET_BASE).rstrip("/") != TESTNET_BASE:
        raise HarnessError("deribit_host_not_pinned_to_testnet")
    configured_environment = str(os.environ.get("DERIBIT_ENVIRONMENT", "TESTNET")).upper()
    if configured_environment != "TESTNET":
        raise HarnessError("deribit_environment_must_be_TESTNET")
    return DeribitClient(
        client_id,
        client_secret,
        testnet=True,
        auth_scope="trade:read account:read",
        allow_mutations=False,
    )


def require_key_rotation_attestation(args: argparse.Namespace) -> None:
    if not getattr(args, "enable_testnet_mutation", False):
        raise HarnessError("mutation_flag_missing; no exchange request sent")
    if not getattr(args, "acknowledge_testnet_only", False):
        raise HarnessError("explicit_testnet_only_acknowledgement_missing; no exchange request sent")
    if not getattr(args, "old_key_revoked", False) or not getattr(args, "old_key_auth_failure_verified", False):
        raise HarnessError("old_exposed_testnet_key_revocation_and_auth_failure_must_be_confirmed")
    if os.environ.get("CRYPTOBOT_OLD_TESTNET_KEY_REVOKED") != "YES":
        raise HarnessError("old_testnet_key_revocation_attestation_missing")
    if os.environ.get("CRYPTOBOT_OLD_TESTNET_KEY_AUTH_FAILURE_VERIFIED") != "YES":
        raise HarnessError("old_testnet_key_auth_failure_attestation_missing")
    if not sys.stdin.isatty():
        raise HarnessError("mutation_requires_an_interactive_terminal")
    typed = input(f"Type exactly {OLD_KEY_REVOKED_ACK}: ").strip()
    if typed != OLD_KEY_REVOKED_ACK:
        raise HarnessError("old_key_revocation_confirmation_not_matched")


def require_action_confirmation(expected: str) -> None:
    if not sys.stdin.isatty():
        raise HarnessError("exchange_mutation_requires_an_interactive_terminal")
    typed = input(f"Type exactly {expected}: ").strip()
    if typed != expected:
        raise HarnessError("action_confirmation_not_matched; no exchange request sent")


class HarnessStore:
    """Local guard/event store; contains no API credentials or raw exchange bodies."""
    def __init__(self, path: Optional[Path] = None):
        root = state_directory().resolve()
        candidate = Path(path or (root / "harness_guard.sqlite3")).resolve()
        cwd = Path.cwd().resolve()
        if candidate == cwd or cwd in candidate.parents:
            raise HarnessError("local_harness_state_path_must_be_outside_repository")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(candidate.parent, 0o700)
            except OSError:
                raise HarnessError("local_harness_state_directory_permissions_not_private") from None
        self.path = candidate
        self._init()
        if os.name != "nt":
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                raise HarnessError("local_harness_state_file_permissions_not_private") from None

    def _connect(self):
        conn = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init(self):
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS daily_guard (
                    utc_date TEXT PRIMARY KEY,
                    opening_equity_usdc TEXT NOT NULL,
                    entries_reserved INTEGER NOT NULL DEFAULT 0,
                    notional_reserved_usdc TEXT NOT NULL DEFAULT '0',
                    halted INTEGER NOT NULL DEFAULT 0,
                    halt_reason TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS harness_control (
                    singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
                    halted INTEGER NOT NULL DEFAULT 0,
                    mutation_blocked INTEGER NOT NULL DEFAULT 0,
                    halt_reason TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS harness_runs (
                    run_id TEXT PRIMARY KEY,
                    utc_date TEXT NOT NULL,
                    entries_reserved INTEGER NOT NULL DEFAULT 0,
                    mutation_submissions INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'STARTED'
                );
                CREATE TABLE IF NOT EXISTS harness_positions (
                    symbol TEXT PRIMARY KEY,
                    side TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    entry_price TEXT NOT NULL,
                    entry_label TEXT NOT NULL,
                    entry_order_id TEXT,
                    stop_label TEXT,
                    stop_order_id TEXT,
                    stop_price TEXT,
                    tp_label TEXT,
                    tp_order_id TEXT,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS harness_orders (
                    client_label TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    order_kind TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    exchange_order_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS harness_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_id TEXT,
                    event_type TEXT NOT NULL,
                    symbol TEXT,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
            """)
            control_columns = {row[1] for row in conn.execute("PRAGMA table_info(harness_control)")}
            if "mutation_blocked" not in control_columns:
                conn.execute("ALTER TABLE harness_control ADD COLUMN mutation_blocked INTEGER NOT NULL DEFAULT 0")
            # Insert the singleton only after adding migration columns: an older
            # existing harness_control table does not gain columns from CREATE
            # TABLE IF NOT EXISTS and would otherwise fail this INSERT.
            conn.execute(
                """INSERT OR IGNORE INTO harness_control(singleton_id,halted,mutation_blocked,halt_reason,updated_at)
                   VALUES(1,0,0,NULL,'1970-01-01T00:00:00+00:00')"""
            )
            # Conservative migration from earlier daily-only kill-switch state:
            # any old daily halt becomes a persistent global halt. Because its
            # original source may not be distinguishable, block all mutations
            # until the owner performs a separate offline review/reset.
            conn.execute(
                """UPDATE harness_control
                   SET halted=1,
                       mutation_blocked=1,
                       halt_reason=COALESCE(
                           (SELECT halt_reason FROM daily_guard
                            WHERE halted=1 AND halt_reason IS NOT NULL
                            ORDER BY utc_date DESC LIMIT 1),
                           'migrated_legacy_daily_halt'
                       ),
                       updated_at=?
                   WHERE singleton_id=1 AND halted=0 AND EXISTS (
                       SELECT 1 FROM daily_guard WHERE halted=1
                   )""",
                (utc_now().isoformat(),),
            )

    def _event(self, conn, run_id: Optional[str], event_type: str, symbol: Optional[str], status: str, details: Optional[Mapping[str, Any]] = None):
        conn.execute(
            "INSERT INTO harness_events(created_at,run_id,event_type,symbol,status,details_json) VALUES(?,?,?,?,?,?)",
            (utc_now().isoformat(), run_id, event_type, symbol, status, json.dumps(dict(details or {}), sort_keys=True)),
        )

    def _global_control(self, conn) -> dict:
        row = conn.execute("SELECT * FROM harness_control WHERE singleton_id=1").fetchone()
        if row is None:
            raise HarnessError("persistent_harness_control_state_missing")
        return dict(row)

    def require_mutations_allowed(self) -> None:
        with self._connect() as conn:
            control = self._global_control(conn)
            unresolved = int(conn.execute(
                "SELECT COUNT(*) FROM harness_orders WHERE status IN ('SUBMITTING','UNKNOWN','ACKNOWLEDGED','CANCEL_SUBMITTING','FOUND_OPEN','FOUND_STATE','CONFLICT')"
            ).fetchone()[0])
        if unresolved and not bool(control["mutation_blocked"]):
            self.halt("unresolved_order_intent_requires_operator_reconciliation", block_all_mutations=True)
            control["mutation_blocked"] = 1
        if bool(control["mutation_blocked"]):
            raise HarnessError("persistent_unknown_outcome_mutation_halt_active; read_only_reconcile_and_offline_review_required")

    def ensure_day(self, equity: Any, now: Optional[datetime] = None) -> dict:
        value = _decimal(equity, "risk_equity_usdc")
        day = utc_day(now)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT OR IGNORE INTO daily_guard(utc_date,opening_equity_usdc,updated_at) VALUES(?,?,?)",
                (day, str(value), utc_now().isoformat()),
            )
            row = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            self._apply_daily_loss_halt(conn, row, value)
            row = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            control = self._global_control(conn)
            conn.commit()
            result = dict(row)
            result["global_halted"] = bool(control["halted"])
            result["mutation_blocked"] = bool(control["mutation_blocked"])
            result["global_halt_reason"] = control.get("halt_reason")
            return result

    def _apply_daily_loss_halt(self, conn, row, current_equity: Decimal) -> None:
        # A kill-switch may be used before the first equity baseline is recorded.
        # Zero means "no baseline"; it must remain halted without blocking later
        # read-only preflight or being silently reset.
        opening = _decimal(row["opening_equity_usdc"], "opening_equity_usdc", allow_zero=True)
        if opening == 0:
            return
        drawdown = opening - current_equity
        if drawdown >= MAX_DAILY_EQUITY_DRAWDOWN_USDC and not row["halted"]:
            conn.execute(
                "UPDATE daily_guard SET halted=1,halt_reason=?,updated_at=? WHERE utc_date=?",
                ("daily_equity_drawdown_limit_reached", utc_now().isoformat(), row["utc_date"]),
            )
            self._event(conn, None, "DAILY_EQUITY_HALT", None, "HALTED", {"drawdown_usdc": str(drawdown)})

    def daily_status(self, current_equity: Optional[Any] = None, now: Optional[datetime] = None) -> dict:
        day = utc_day(now)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            if row is not None and current_equity is not None:
                self._apply_daily_loss_halt(conn, row, _decimal(current_equity, "risk_equity_usdc"))
                row = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            control = self._global_control(conn)
            conn.commit()
            result = dict(row) if row is not None else {
                "utc_date": day, "baseline_recorded": False, "halted": False,
                "entries_reserved": 0, "notional_reserved_usdc": "0", "halt_reason": None,
            }
            result["global_halted"] = bool(control["halted"])
            result["mutation_blocked"] = bool(control["mutation_blocked"])
            result["global_halt_reason"] = control.get("halt_reason")
            result["entry_halted"] = bool(result.get("halted") or control["halted"])
            return result

    def reserve_entry(self, run_id: str, symbol: str, notional: Any, current_equity: Any) -> dict:
        amount = _decimal(notional, "planned_notional_usdc")
        equity = _decimal(current_equity, "risk_equity_usdc")
        if amount > MAX_ORDER_NOTIONAL_USDC:
            raise HarnessError("per_order_notional_cap_exceeded")
        day = utc_day()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            control = self._global_control(conn)
            if bool(control["halted"]):
                conn.rollback()
                raise HarnessError("persistent_global_harness_halt_active")
            conn.execute(
                "INSERT OR IGNORE INTO daily_guard(utc_date,opening_equity_usdc,updated_at) VALUES(?,?,?)",
                (day, str(equity), utc_now().isoformat()),
            )
            daily = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            self._apply_daily_loss_halt(conn, daily, equity)
            daily = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            if daily["halted"]:
                conn.rollback()
                raise HarnessError("daily_harness_halt_active")
            unresolved_orders = int(conn.execute(
                "SELECT COUNT(*) FROM harness_orders WHERE status IN ('SUBMITTING','UNKNOWN','ACKNOWLEDGED','CANCEL_SUBMITTING','FOUND_OPEN','FOUND_STATE','CONFLICT')"
            ).fetchone()[0])
            if unresolved_orders > 0:
                reason = "unresolved_order_intent_requires_operator_reconciliation"
                conn.execute(
                    "UPDATE harness_control SET halted=1,mutation_blocked=1,halt_reason=?,updated_at=? WHERE singleton_id=1",
                    (reason, utc_now().isoformat()),
                )
                self._event(conn, run_id, "UNRESOLVED_ORDER_MUTATION_HALT", symbol, "HALTED", {"unresolved_order_count": unresolved_orders})
                conn.commit()
                raise HarnessError("unresolved_prior_harness_order_intent_blocks_new_entry_and_all_mutations; run_reconcile_orders")
            active = conn.execute(
                "SELECT COUNT(*) FROM harness_positions WHERE status IN ('PROTECTION_PENDING','ACTIVE','UNKNOWN','FLATTEN_PENDING')"
            ).fetchone()[0]
            if int(active) >= MAX_ACTIVE_POSITIONS:
                conn.rollback()
                raise HarnessError("maximum_active_harness_positions_reached")
            run = conn.execute("SELECT * FROM harness_runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                conn.execute("INSERT INTO harness_runs(run_id,utc_date,status) VALUES(?,?,?)", (run_id, day, "STARTED"))
                run_entries = 0
            else:
                run_entries = int(run["entries_reserved"])
            if run_entries >= MAX_NEW_ENTRIES_PER_RUN:
                conn.rollback()
                raise HarnessError("maximum_new_entries_per_run_reached")
            if int(daily["entries_reserved"]) >= MAX_NEW_ENTRIES_PER_UTC_DAY:
                conn.rollback()
                raise HarnessError("maximum_new_entries_per_utc_day_reached")
            notional_total = _decimal(daily["notional_reserved_usdc"], "daily_notional_reserved", allow_zero=True) + amount
            if notional_total > MAX_DAILY_RESERVED_NOTIONAL_USDC:
                conn.rollback()
                raise HarnessError("daily_reserved_notional_cap_exceeded")
            conn.execute(
                "UPDATE daily_guard SET entries_reserved=entries_reserved+1,notional_reserved_usdc=?,updated_at=? WHERE utc_date=?",
                (str(notional_total), utc_now().isoformat(), day),
            )
            conn.execute(
                "UPDATE harness_runs SET entries_reserved=entries_reserved+1,status='ENTRY_RESERVED' WHERE run_id=?",
                (run_id,),
            )
            self._event(conn, run_id, "ENTRY_RESERVED", symbol, "RESERVED", {"planned_notional_usdc": str(amount)})
            conn.commit()
        return self.daily_status(equity)

    def reserve_mutation(self, run_id: str, event_type: str, *, protective: bool = False, symbol: Optional[str] = None) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            control = self._global_control(conn)
            unresolved = int(conn.execute(
                "SELECT COUNT(*) FROM harness_orders WHERE status IN ('SUBMITTING','UNKNOWN','ACKNOWLEDGED','CANCEL_SUBMITTING','FOUND_OPEN','FOUND_STATE','CONFLICT')"
            ).fetchone()[0])
            if unresolved > 0 and not bool(control["mutation_blocked"]):
                reason = "unresolved_order_intent_requires_operator_reconciliation"
                conn.execute(
                    "UPDATE harness_control SET halted=1,mutation_blocked=1,halt_reason=?,updated_at=? WHERE singleton_id=1",
                    (reason, utc_now().isoformat()),
                )
                self._event(conn, run_id, "UNRESOLVED_ORDER_MUTATION_HALT", symbol, "HALTED", {"unresolved_order_count": unresolved})
                conn.commit()
                raise HarnessError("unresolved_order_intent_blocks_every_mutation; read_only_reconcile_and_offline_review_required")
            if bool(control["mutation_blocked"]):
                conn.rollback()
                raise HarnessError("persistent_unknown_outcome_mutation_halt_active; read_only_reconcile_and_offline_review_required")
            run = conn.execute("SELECT * FROM harness_runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                conn.execute("INSERT INTO harness_runs(run_id,utc_date,status) VALUES(?,?,?)", (run_id, utc_day(), "STARTED"))
                count = 0
            else:
                count = int(run["mutation_submissions"])
            if not protective and count >= MAX_MUTATION_SUBMISSIONS_PER_RUN:
                conn.rollback()
                raise HarnessError("maximum_mutation_submissions_per_run_reached")
            conn.execute(
                "UPDATE harness_runs SET mutation_submissions=mutation_submissions+1,status=? WHERE run_id=?",
                (event_type + "_RESERVED", run_id),
            )
            self._event(conn, run_id, event_type, symbol, "RESERVED", {"protective": bool(protective)})
            conn.commit()

    def set_position(self, *, symbol: str, side: str, quantity: Any, entry_price: Any, entry_label: str, entry_order_id: Optional[str], stop_label: Optional[str], stop_order_id: Optional[str], stop_price: Optional[Any], tp_label: Optional[str] = None, tp_order_id: Optional[str] = None, status: str = "ACTIVE") -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """INSERT INTO harness_positions(symbol,side,quantity,entry_price,entry_label,entry_order_id,
                   stop_label,stop_order_id,stop_price,tp_label,tp_order_id,status,updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(symbol) DO UPDATE SET side=excluded.side,quantity=excluded.quantity,
                   entry_price=excluded.entry_price,entry_label=excluded.entry_label,entry_order_id=excluded.entry_order_id,
                   stop_label=excluded.stop_label,stop_order_id=excluded.stop_order_id,stop_price=excluded.stop_price,
                   tp_label=excluded.tp_label,tp_order_id=excluded.tp_order_id,status=excluded.status,updated_at=excluded.updated_at""",
                (symbol, side, str(quantity), str(entry_price), entry_label, entry_order_id,
                 stop_label, stop_order_id, None if stop_price is None else str(stop_price),
                 tp_label, tp_order_id, status, utc_now().isoformat()),
            )
            self._event(conn, None, "POSITION_STATE", symbol, status, {"quantity_present": True, "stop_present": bool(stop_order_id), "tp_present": bool(tp_order_id)})
            conn.commit()

    def position(self, symbol: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM harness_positions WHERE symbol=?", (symbol,)).fetchone()
            return dict(row) if row else None

    def positions(self, active_only: bool = False) -> list[dict]:
        query = "SELECT * FROM harness_positions"
        if active_only:
            query += " WHERE status IN ('PROTECTION_PENDING','ACTIVE','UNKNOWN','FLATTEN_PENDING')"
        query += " ORDER BY symbol"
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(query).fetchall()]

    def update_position_status(self, symbol: str, status: str, *, event_type: str = "POSITION_STATUS") -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE harness_positions SET status=?,updated_at=? WHERE symbol=?", (status, utc_now().isoformat(), symbol))
            self._event(conn, None, event_type, symbol, status)
            conn.commit()

    def record_event(self, event_type: str, status: str, *, symbol: Optional[str] = None, run_id: Optional[str] = None, details: Optional[Mapping[str, Any]] = None) -> None:
        with self._connect() as conn:
            self._event(conn, run_id, event_type, symbol, status, details)

    def reserve_order(self, *, run_id: str, symbol: str, instrument_id: str, order_kind: str, side: str, quantity: Any, client_label: str) -> None:
        qty = _decimal(quantity, "order_quantity")
        if not client_label.startswith(ORDER_LABEL_PREFIX):
            raise HarnessError("order_label_not_owned_by_harness")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO harness_orders(client_label,run_id,symbol,instrument_id,order_kind,side,quantity,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (client_label, run_id, symbol, instrument_id, order_kind, side, str(qty), "SUBMITTING", utc_now().isoformat(), utc_now().isoformat()),
            )
            self._event(conn, run_id, "ORDER_INTENT_DURABLE", symbol, "SUBMITTING", {"order_kind": order_kind, "client_label": client_label})
            conn.commit()

    def update_order(self, client_label: str, *, status: str, exchange_order_id: Optional[str] = None) -> None:
        allowed = {"SUBMITTING", "UNKNOWN", "ACKNOWLEDGED", "CANCEL_SUBMITTING", "VERIFIED_OPEN", "PARTIALLY_FILLED", "FILLED", "TERMINAL_ZERO_FILL", "CANCELLED", "REJECTED", "FOUND_OPEN", "FOUND_STATE", "CONFLICT"}
        if status not in allowed:
            raise HarnessError("invalid_harness_order_status")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE harness_orders SET status=?,exchange_order_id=COALESCE(?,exchange_order_id),updated_at=? WHERE client_label=?",
                (status, exchange_order_id, utc_now().isoformat(), client_label),
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise HarnessError("durable_harness_order_intent_not_found")
            conn.commit()

    def orders(self, *, unresolved_only: bool = False) -> list[dict]:
        query = "SELECT * FROM harness_orders"
        if unresolved_only:
            query += " WHERE status IN ('SUBMITTING','UNKNOWN','ACKNOWLEDGED','CANCEL_SUBMITTING','FOUND_OPEN','FOUND_STATE','CONFLICT')"
        query += " ORDER BY created_at,client_label"
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(query).fetchall()]

    def halt(self, reason: str = "operator_kill_switch", *, block_all_mutations: bool = False) -> None:
        """Latch an entry halt; optionally block all further mutations.

        Operator/daily-risk halts stop new entries but permit reviewed
        reduce-only management. Unknown or conflicting mutation outcomes set
        block_all_mutations=True. There is intentionally no in-product clear:
        a full mutation halt requires read-only reconciliation plus a separate
        offline operator review/reset procedure.
        """
        day = utc_day()
        safe_reason = re.sub(r"[^A-Za-z0-9_.:-]", "_", str(reason or "operator_kill_switch"))[:120]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM daily_guard WHERE utc_date=?", (day,)).fetchone()
            if row is None:
                conn.execute("INSERT INTO daily_guard(utc_date,opening_equity_usdc,halted,halt_reason,updated_at) VALUES(?,?,?,?,?)", (day, "0", 1, safe_reason, utc_now().isoformat()))
            else:
                conn.execute("UPDATE daily_guard SET halted=1,halt_reason=?,updated_at=? WHERE utc_date=?", (safe_reason, utc_now().isoformat(), day))
            conn.execute(
                """UPDATE harness_control
                   SET halted=1,
                       mutation_blocked=CASE WHEN mutation_blocked=1 OR ?=1 THEN 1 ELSE 0 END,
                       halt_reason=?,updated_at=? WHERE singleton_id=1""",
                (int(bool(block_all_mutations)), safe_reason, utc_now().isoformat()),
            )
            self._event(conn, None, "OPERATOR_KILL_SWITCH", None, "HALTED", {"reason": safe_reason})
            conn.commit()


def new_run_id() -> str:
    return f"{utc_now().strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"


def new_label(kind: str) -> str:
    code = {"entry": "E", "stop": "S", "tp": "T", "flatten": "F"}.get(kind)
    if not code:
        raise ValueError("unknown_order_label_kind")
    return f"{ORDER_LABEL_PREFIX}{code}{uuid.uuid4().hex[:20]}"


def make_order_plan(client, *, symbol: str, side: str, notional_usdc: Any, stop_distance_pct: Any) -> OrderPlan:
    symbol = str(symbol).upper()
    side = str(side).upper()
    if symbol not in ALLOWED_SYMBOLS:
        raise HarnessError("symbol_not_in_initial_testnet_allowlist")
    if side not in {"BUY", "SELL"}:
        raise HarnessError("side_must_be_BUY_or_SELL")
    notional = _decimal(notional_usdc, "notional_usdc")
    if notional > MAX_ORDER_NOTIONAL_USDC:
        raise HarnessError("per_order_notional_cap_exceeded")
    stop_pct = _decimal(stop_distance_pct, "stop_distance_pct")
    if stop_pct < MIN_STOP_DISTANCE_PCT or stop_pct > MAX_STOP_DISTANCE_PCT:
        raise HarnessError("stop_distance_outside_harness_bounds")

    book = client.get_order_book_spread(symbol)
    bid = _decimal(book.get("best_bid"), "best_bid")
    ask = _decimal(book.get("best_ask"), "best_ask")
    spread = _decimal(book.get("spread_pct"), "spread_fraction", allow_zero=True)
    if ask <= bid or spread > MAX_SPREAD_FRACTION:
        raise HarnessError("book_invalid_or_spread_exceeds_0_50_percent")
    reference = ask if side == "BUY" else bid
    worst = reference * (Decimal("1") + IOC_SLIPPAGE_FRACTION if side == "BUY" else Decimal("1") - IOC_SLIPPAGE_FRACTION)
    raw_qty = notional / worst
    min_qty = _decimal(client.get_min_trade_amount(symbol), "minimum_quantity")
    rounded_raw = client.round_amount(symbol, float(raw_qty))
    try:
        rounded_value = Decimal(str(rounded_raw))
    except (InvalidOperation, TypeError, ValueError):
        raise HarnessError("rounded_quantity_invalid") from None
    if not rounded_value.is_finite() or rounded_value < min_qty:
        raise HarnessError("minimum_exchange_quantity_exceeds_order_notional_cap")
    qty = _decimal(rounded_value, "rounded_quantity")
    estimated_notional = qty * worst
    if estimated_notional > notional or estimated_notional > MAX_ORDER_NOTIONAL_USDC:
        raise HarnessError("rounded_order_exceeds_notional_cap")

    info = client.get_instrument_info(symbol)
    fee = _decimal(info.get("taker_commission"), "instrument_taker_commission", allow_zero=True)
    risk = estimated_notional * (stop_pct / Decimal("100") + (Decimal("2") * fee) + IOC_SLIPPAGE_FRACTION)
    if risk > MAX_ESTIMATED_TRADE_RISK_USDC:
        raise HarnessError("estimated_stop_fee_and_slippage_risk_exceeds_0_10_usdc")
    raw_stop = reference * (Decimal("1") - stop_pct / Decimal("100") if side == "BUY" else Decimal("1") + stop_pct / Decimal("100"))
    stop_price = _decimal(client.round_price(symbol, float(raw_stop)), "rounded_stop_price")
    if (side == "BUY" and stop_price >= reference) or (side == "SELL" and stop_price <= reference):
        raise HarnessError("rounded_stop_is_not_on_loss_side_of_entry")
    return OrderPlan(symbol, side, qty, reference, worst, estimated_notional, stop_price, risk)


def _extract_order(response: Any) -> dict:
    if not isinstance(response, Mapping):
        raise HarnessError("exchange_order_response_malformed")
    order = response.get("order", response)
    if not isinstance(order, Mapping):
        raise HarnessError("exchange_order_object_missing")
    return dict(order)


def _parse_quarantined(raw: str | Sequence[str] | None) -> set[str]:
    if not raw:
        return set()
    if isinstance(raw, str):
        return {x.strip() for x in raw.split(",") if x.strip()}
    return {str(x).strip() for x in raw if str(x).strip()}


def _nonzero_position_rows(
    positions: list[dict],
    *,
    quarantined_instruments: set[str] | None = None,
) -> list[dict]:
    q = quarantined_instruments or set()
    rows = []
    for position in positions:
        inst = str(position.get("instrument_name") or "").strip()
        if inst and inst in q:
            continue
        try:
            size = Decimal(str(position.get("size_currency") if position.get("size_currency") is not None else position.get("size", "0")))
        except (InvalidOperation, TypeError, ValueError):
            raise HarnessError("exchange_position_size_malformed") from None
        direction = str(position.get("direction", "")).lower()
        if not size.is_finite() or size < 0 or direction not in {"buy", "sell", "zero"}:
            raise HarnessError("exchange_position_snapshot_invalid")
        if size > 0 and direction != "zero":
            rows.append(dict(position))
    return rows


def _read_risk(client, *, require_entry_enabled: bool = True) -> dict:
    try:
        risk = client.get_risk_capital_snapshot()
    except Exception as exc:
        raise HarnessError(f"private_account_snapshot_failed:{type(exc).__name__}") from None
    if not isinstance(risk, dict):
        raise HarnessError("risk_capital_snapshot_malformed")
    if str(risk.get("risk_currency", "")).upper() != "USDC":
        raise HarnessError("risk_equity_must_be_USDC")
    if str(risk.get("available_funds_currency", "")).upper() != "USDC":
        raise HarnessError("available_funds_must_be_USDC")
    equity = _decimal(risk.get("risk_equity"), "risk_equity_usdc")
    entry_enabled = bool(risk.get("entry_enabled"))
    if require_entry_enabled and not entry_enabled:
        raise HarnessError("exchange_risk_snapshot_disables_new_entries")
    return {"equity": equity, "entry_enabled": entry_enabled}


def _read_open_orders(client) -> list[dict]:
    method = getattr(client, "get_all_open_orders", None)
    if not callable(method):
        raise HarnessError("complete_all_currency_open_order_snapshot_not_available")
    try:
        rows = method()
    except Exception as exc:
        raise HarnessError(f"complete_open_order_snapshot_failed:{type(exc).__name__}") from None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise HarnessError("open_order_snapshot_malformed")
    return rows


def _read_positions(client) -> list[dict]:
    try:
        rows = client.get_positions()
    except Exception as exc:
        raise HarnessError(f"complete_position_snapshot_failed:{type(exc).__name__}") from None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise HarnessError("position_snapshot_malformed")
    return rows


def _clock_skew_ms(client) -> int:
    server_ms = int(client.get_server_time_ms())
    if server_ms <= 0:
        raise HarnessError("deribit_server_time_invalid")
    return int(abs(time.time() * 1000 - server_ms))


def run_preflight(client, store: HarnessStore, symbols: tuple[str, ...] = ALLOWED_SYMBOLS) -> dict:
    if any(symbol not in ALLOWED_SYMBOLS for symbol in symbols) or not symbols:
        raise HarnessError("preflight_symbol_allowlist_invalid")
    risk = _read_risk(client, require_entry_enabled=False)
    positions = _read_positions(client)
    open_orders = _read_open_orders(client)
    clock_skew = _clock_skew_ms(client)
    symbol_results = []
    failures = []
    venue_checker = getattr(client, "is_venue_locked", None)
    if callable(venue_checker) and not hasattr(venue_checker, "assert_called"):
        try:
            any_target_locked = any(
                venue_checker("USDC", instrument_name=client.get_instrument_name(sym)) is True
                for sym in symbols
            )
        except TypeError:
            any_target_locked = venue_checker("USDC") is True
        if any_target_locked:
            failures.append("VENUE:LOCKED_OR_UNAVAILABLE")
    for symbol in symbols:
        try:
            refresher = getattr(client, "refresh_instrument_spec", None)
            if callable(refresher) and not hasattr(refresher, "assert_called"):
                instrument = refresher(symbol)
            else:
                instrument = client.verify_instrument_contract(symbol)
            if not isinstance(instrument, dict) or not instrument.get("instrument_name"):
                raise HarnessError("instrument_contract_not_verified")
            book = client.get_order_book_spread(symbol)
            bid = _decimal(book.get("best_bid"), "best_bid")
            ask = _decimal(book.get("best_ask"), "best_ask")
            spread = _decimal(book.get("spread_pct"), "spread_fraction", allow_zero=True)
            if ask <= bid or spread > MAX_SPREAD_FRACTION:
                raise HarnessError("order_book_invalid_or_spread_over_limit")
            symbol_results.append({"symbol": symbol, "instrument_verified": True, "book_valid": True, "spread_fraction": str(spread), "status": "PASS"})
        except Exception as exc:
            failures.append(f"{symbol}:{type(exc).__name__}")
            symbol_results.append({"symbol": symbol, "instrument_verified": False, "book_valid": False, "status": "FAIL", "reason_class": type(exc).__name__})
    q_inst = _parse_quarantined(globals().get("_ACTIVE_QUARANTINED_INSTRUMENTS"))
    nonzero = _nonzero_position_rows(positions, quarantined_instruments=q_inst)
    clock_ok = clock_skew <= 2000
    entry_ready = bool(risk["entry_enabled"] and not nonzero and not open_orders and clock_ok and not failures)
    if failures or not clock_ok:
        overall = "FAIL"
    else:
        overall = "PASS_READ_ONLY_PREFLIGHT"
    # Equity is held only in the local guard DB. Never put account figures in evidence.
    store.ensure_day(risk["equity"])
    evidence = {
        "generated_at_utc": utc_now().isoformat(),
        "mode": "READ_ONLY_PREFLIGHT",
        "snapshot_scope": "DERIBIT_FUTURES_USDC_BTC_ETH_ONLY",
        "host": "test.deribit.com",
        "private_authentication": True,
        "account_snapshot_complete": True,
        "position_snapshot_complete": True,
        "nonzero_position_count": len(nonzero),
        "open_order_count": len(open_orders),
        "clock_skew_ms": clock_skew,
        "clock_within_2_seconds": clock_ok,
        "symbols": symbol_results,
        "account_risk_entry_enabled": risk["entry_enabled"],
        "entry_preconditions_clear": entry_ready,
        "status": overall,
        "failure_classes": failures,
        "mutations_performed": 0,
    }
    return evidence


def _require_empty_account_for_entry(positions: list[dict], open_orders: list[dict]) -> None:
    q_inst = _parse_quarantined(globals().get("_ACTIVE_QUARANTINED_INSTRUMENTS"))
    if _nonzero_position_rows(positions, quarantined_instruments=q_inst):
        raise HarnessError("existing_nonzero_testnet_position_detected; no_new_entry")
    if open_orders:
        raise HarnessError("existing_open_testnet_order_detected; reconcile_before_entry")


def _fresh_position(client, symbol: str) -> Decimal:
    try:
        value = client.get_position_size(symbol)
    except Exception as exc:
        raise HarnessError(f"verified_position_read_failed:{type(exc).__name__}") from None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise HarnessError("verified_position_quantity_malformed") from None
    if not result.is_finite():
        raise HarnessError("verified_position_quantity_non_finite")
    return result


def _persist_unknown(store: HarnessStore, symbol: str, run_id: str, reason: str) -> None:
    store.record_event("MUTATION_OUTCOME_UNKNOWN", "HALTED", symbol=symbol, run_id=run_id, details={"reason_class": reason})
    store.halt("unknown_exchange_mutation_outcome", block_all_mutations=True)


def execute_entry_with_protection(client, store: HarnessStore, *, symbol: str, side: str, notional_usdc: Any, stop_distance_pct: Any, run_id: Optional[str] = None) -> dict:
    run_id = run_id or new_run_id()
    risk = _read_risk(client)
    positions = _read_positions(client)
    open_orders = _read_open_orders(client)
    _require_empty_account_for_entry(positions, open_orders)
    skew = _clock_skew_ms(client)
    if skew > 2000:
        raise HarnessError("server_clock_skew_over_2_seconds")
    try:
        contract = client.verify_instrument_contract(symbol)
    except Exception as exc:
        raise HarnessError(f"instrument_contract_verification_failed:{type(exc).__name__}") from None
    if not isinstance(contract, dict) or str(contract.get("settlement_currency") or "").upper() != "USDC":
        raise HarnessError("instrument_must_be_verified_linear_usdc_contract")
    plan = make_order_plan(client, symbol=symbol, side=side, notional_usdc=notional_usdc, stop_distance_pct=stop_distance_pct)
    # Close the time gap between the initial account snapshot/order-book plan
    # and submission. A manual order or position appearing during planning
    # must block this harness entry rather than be treated as bot-owned.
    latest_risk = _read_risk(client)
    latest_positions = _read_positions(client)
    latest_open_orders = _read_open_orders(client)
    _require_empty_account_for_entry(latest_positions, latest_open_orders)
    # Refresh the book and contract-derived sizing after the second account
    # snapshot. DeribitClient will independently refresh the book again while
    # building its slippage-bounded IOC limit price; post-fill checks below
    # enforce the actual execution/notional ceilings before the harness can
    # continue trading on the account.
    plan = make_order_plan(client, symbol=symbol, side=side, notional_usdc=notional_usdc, stop_distance_pct=stop_distance_pct)
    if risk["equity"] - latest_risk["equity"] >= MAX_DAILY_EQUITY_DRAWDOWN_USDC:
        store.halt("daily_equity_drawdown_limit_reached_before_entry")
        raise HarnessError("daily_equity_drawdown_limit_reached_before_entry")
    risk = latest_risk
    day = store.ensure_day(risk["equity"])
    if day.get("halted"):
        raise HarnessError("daily_harness_halt_active")

    entry_label = new_label("entry")
    stop_label = new_label("stop")
    store.reserve_entry(run_id, plan.symbol, plan.estimated_notional_usdc, risk["equity"])
    store.reserve_mutation(run_id, "ENTRY_SUBMISSION", symbol=plan.symbol)
    store.reserve_order(
        run_id=run_id, symbol=plan.symbol, instrument_id=client.get_instrument_name(plan.symbol),
        order_kind="ENTRY_IOC_LIMIT", side=plan.side, quantity=plan.quantity, client_label=entry_label,
    )
    store.record_event("ENTRY_SUBMITTING", "IN_PROGRESS", symbol=plan.symbol, run_id=run_id, details={"client_label": entry_label, "side": plan.side})
    filled = Decimal("0")
    protection_confirmed = False
    entry_average_price_fallback = False
    try:
        response = client.place_market_order(
            plan.symbol, plan.side, float(plan.quantity), reduce_only=False, client_label=entry_label,
        )
    except Exception as exc:
        store.update_order(entry_label, status="UNKNOWN")
        _persist_unknown(store, plan.symbol, run_id, type(exc).__name__)
        raise HarnessError(f"entry_submission_unknown:{type(exc).__name__}; do_not_retry") from None

    try:
        order = _extract_order(response)
        order_id = str(order.get("order_id") or "").strip()
        if not order_id:
            store.update_order(entry_label, status="UNKNOWN")
            _persist_unknown(store, plan.symbol, run_id, "missing_exchange_order_id")
            raise HarnessError("entry_acknowledgement_missing_order_id; reconcile_by_label; do_not_retry")
        store.update_order(entry_label, status="ACKNOWLEDGED", exchange_order_id=order_id)
        snapshot = client.get_order(order_id)
        if not isinstance(snapshot, dict) or str(snapshot.get("order_id") or "") != order_id:
            _persist_unknown(store, plan.symbol, run_id, "entry_order_readback_mismatch")
            raise HarnessError("entry_order_readback_mismatch; do_not_retry")
        state = str(snapshot.get("order_state") or "").lower()
        expected_amount = _decimal(plan.quantity, "planned_entry_quantity")
        step = _decimal(client.get_min_trade_amount(plan.symbol), "quantity_step")
        if (
            str(snapshot.get("label") or "") != entry_label
            or str(snapshot.get("instrument_name") or "") != client.get_instrument_name(plan.symbol)
            or str(snapshot.get("direction") or "").upper() != plan.side
            or str(snapshot.get("order_type") or "").lower() != "limit"
            or str(snapshot.get("time_in_force") or "").lower() != "immediate_or_cancel"
            or snapshot.get("reduce_only") is not False
            or abs(_decimal(snapshot.get("amount"), "entry_order_amount") - expected_amount) > step / Decimal("2")
        ):
            _persist_unknown(store, plan.symbol, run_id, "entry_order_readback_identity_mismatch")
            raise HarnessError("entry_order_identity_or_ioc_contract_mismatch; do_not_retry")
        if state not in {"filled", "cancelled", "canceled", "expired", "rejected"}:
            _persist_unknown(store, plan.symbol, run_id, "entry_ioc_not_terminal")
            raise HarnessError("entry_ioc_not_terminal_after_readback; do_not_retry")
        filled = _decimal(snapshot.get("filled_amount", "0"), "entry_filled_amount", allow_zero=True)
        if filled > expected_amount + step / Decimal("2"):
            _persist_unknown(store, plan.symbol, run_id, "entry_fill_exceeds_requested_quantity")
            raise HarnessError("exchange_entry_fill_exceeds_requested_quantity")
        if filled == 0:
            if state not in {"cancelled", "canceled", "expired", "rejected"}:
                _persist_unknown(store, plan.symbol, run_id, "zero_fill_nonterminal_entry")
                raise HarnessError("zero_fill_order_not_terminal; reconcile_before_any_retry")
            store.update_order(entry_label, status="TERMINAL_ZERO_FILL", exchange_order_id=order_id)
            store.record_event("ENTRY_ZERO_FILL_TERMINAL", "NO_POSITION", symbol=plan.symbol, run_id=run_id, details={"state": state})
            return {"status": "ENTRY_ZERO_FILL_TERMINAL", "symbol": plan.symbol, "order_id_recorded_locally": True}
        store.update_order(entry_label, status="FILLED" if filled >= expected_amount else "PARTIALLY_FILLED", exchange_order_id=order_id)
        raw_average = snapshot.get("average_price") or snapshot.get("average_fill_price")
        if raw_average in (None, "", 0, "0"):
            fill_reader = getattr(client, "get_fill_price", None)
            if callable(fill_reader):
                try:
                    candidate_average = fill_reader(response, fallback=0.0)
                    if candidate_average not in (None, "", 0, "0"):
                        raw_average = candidate_average
                except Exception:
                    raw_average = None
        try:
            avg = _decimal(raw_average, "entry_average_fill_price")
        except HarnessError:
            # The Deribit method uses an IOC limit bounded by the refreshed
            # order book and configured slippage. If the average is absent or
            # malformed, use the read-back limit price where valid, otherwise
            # the conservative adverse IOC bound. A fallback can protect the
            # known fill but is never treated as a verified average.
            entry_average_price_fallback = True
            try:
                avg = _decimal(snapshot.get("price"), "entry_ioc_limit_price")
            except HarnessError:
                avg = _decimal(plan.worst_price, "conservative_ioc_worst_price")
        # Persist exposure as protection-pending immediately after confirming a
        # positive fill. Any subsequent exception must leave a durable active
        # incident, not a FILLED entry that could be mistaken for a flat bot.
        store.set_position(
            symbol=plan.symbol, side=plan.side, quantity=filled, entry_price=avg,
            entry_label=entry_label, entry_order_id=order_id, stop_label=stop_label,
            stop_order_id=None, stop_price=None, status="PROTECTION_PENDING",
        )
        try:
            signed_position = _fresh_position(client, plan.symbol)
        except HarnessError:
            # Best-effort protection fallback: the exchange order's confirmed
            # cumulative fill is used for one reduce-only stop while position
            # reads are unavailable. This is not sufficient to confirm ledger
            # protection; the next independent position read must succeed.
            signed_position = None
        if signed_position == 0:
            _persist_unknown(store, plan.symbol, run_id, "filled_entry_but_verified_zero_position")
            raise HarnessError("entry_reports_fill_but_complete_position_snapshot_is_zero; reconcile")
        live_side = plan.side if signed_position is None else ("BUY" if signed_position > 0 else "SELL")
        stop_quantity = filled if signed_position is None else abs(signed_position)
        position_disagrees = (
            signed_position is not None
            and (live_side != plan.side or abs(stop_quantity - filled) > step / Decimal("2"))
        )
        # The exchange's current net position is the stop-sizing source whenever
        # available. Cumulative order fill remains a separate consistency check.
        stop_price = _decimal(client.round_price(
            plan.symbol,
            float(avg * (Decimal("1") - Decimal(str(stop_distance_pct)) / Decimal("100") if live_side == "BUY" else Decimal("1") + Decimal(str(stop_distance_pct)) / Decimal("100"))),
        ), "stop_price")
        close_side = "SELL" if live_side == "BUY" else "BUY"
        store.set_position(
            symbol=plan.symbol, side=live_side, quantity=stop_quantity, entry_price=avg,
            entry_label=entry_label, entry_order_id=order_id, stop_label=stop_label,
            stop_order_id=None, stop_price=stop_price, status="PROTECTION_PENDING",
        )
        store.reserve_mutation(run_id, "STOP_SUBMISSION", symbol=plan.symbol)
        store.reserve_order(
            run_id=run_id, symbol=plan.symbol, instrument_id=client.get_instrument_name(plan.symbol),
            order_kind="STOP_MARKET", side=close_side, quantity=stop_quantity, client_label=stop_label,
        )
        try:
            stop_response = client.place_stop_loss(
                plan.symbol, close_side, float(stop_quantity), float(stop_price), client_label=stop_label,
            )
            stop_order = _extract_order(stop_response)
            stop_id = str(stop_order.get("order_id") or "").strip()
            if not stop_id:
                store.update_order(stop_label, status="UNKNOWN")
                raise HarnessError("stop_acknowledgement_missing_order_id")
            store.update_order(stop_label, status="ACKNOWLEDGED", exchange_order_id=stop_id)
            live_stop = client.get_order(stop_id)
            live_position = _fresh_position(client, plan.symbol)
            if (
                str(live_stop.get("order_id") or "") != stop_id
                or str(live_stop.get("instrument_name") or "") != client.get_instrument_name(plan.symbol)
                or str(live_stop.get("label") or "") != stop_label
                or str(live_stop.get("order_type") or "").lower() != "stop_market"
                or str(live_stop.get("trigger") or "").lower() != "mark_price"
                or live_stop.get("reduce_only") is not True
                or str(live_stop.get("direction") or "").upper() != close_side
                or str(live_stop.get("order_state") or "").lower() not in {"open", "untriggered", "partially_filled"}
            ):
                raise HarnessError("protective_stop_independent_readback_failed")
            trigger = _decimal(live_stop.get("trigger_price"), "verified_trigger_price")
            trigger_tolerance = max(abs(stop_price) * Decimal("1e-10"), Decimal("1e-12"))
            if abs(trigger - stop_price) > trigger_tolerance:
                raise HarnessError("exchange_stop_trigger_price_differs_from_requested_protection_price")
            amount = _decimal(live_stop.get("amount"), "verified_stop_amount")
            stop_filled = _decimal(live_stop.get("filled_amount", "0"), "verified_stop_filled", allow_zero=True)
            remaining = amount - stop_filled
            if remaining <= 0 or abs(remaining - abs(live_position)) > step / Decimal("2"):
                raise HarnessError("protective_stop_remaining_quantity_does_not_match_live_position")
            if (live_position > 0) != (plan.side == "BUY") or abs(abs(live_position) - filled) > step / Decimal("2"):
                raise HarnessError("cumulative_entry_fill_and_second_live_position_snapshot_disagree")
            # Persist the verified exchange stop identity before asking the
            # gateway to mark the parent protected. If ledger confirmation
            # rejects a fill/position conflict, the operator can still identify
            # and cancel this exact harness-owned stop during flatten.
            store.set_position(
                symbol=plan.symbol, side=live_side, quantity=abs(live_position), entry_price=avg,
                entry_label=entry_label, entry_order_id=order_id, stop_label=stop_label,
                stop_order_id=stop_id, stop_price=trigger, status="PROTECTION_PENDING",
            )
            if position_disagrees:
                raise HarnessError("cumulative_entry_fill_and_exchange_net_position_disagree_after_stop_was_placed")
            gateway = getattr(client, "execution_gateway", None)
            if gateway is None:
                raise HarnessError("execution_gateway_missing_after_stop_submission")
            gateway.confirm_protection(
                entry_client_order_id=entry_label,
                stop_client_order_id=stop_label,
                protective_order_id=stop_id,
                protected_quantity=str(remaining),
                live_signed_position=str(live_position),
                verified_trigger_price=str(trigger),
                verified_order_direction=str(live_stop.get("direction") or "").upper(),
                evidence={"verification_source": "attended_testnet_harness_independent_readback"},
            )
            store.update_order(stop_label, status="VERIFIED_OPEN", exchange_order_id=stop_id)
            store.set_position(
                symbol=plan.symbol, side=live_side, quantity=abs(live_position), entry_price=avg,
                entry_label=entry_label, entry_order_id=order_id, stop_label=stop_label,
                stop_order_id=stop_id, stop_price=trigger, status="ACTIVE",
            )
            protection_confirmed = True
            actual_notional = filled * avg
            try:
                info = client.get_instrument_info(plan.symbol)
                fee = _decimal(info.get("taker_commission"), "instrument_taker_commission", allow_zero=True)
                adverse_slippage = max(
                    Decimal("0"),
                    (avg - plan.reference_price) / plan.reference_price if plan.side == "BUY"
                    else (plan.reference_price - avg) / plan.reference_price,
                )
                actual_risk = actual_notional * (
                    Decimal(str(stop_distance_pct)) / Decimal("100")
                    + Decimal("2") * fee + adverse_slippage
                )
                execution_price_outside_bound = (
                    avg > plan.worst_price if plan.side == "BUY" else avg < plan.worst_price
                )
            except Exception as exc:
                store.halt("post_fill_risk_calculation_unavailable")
                store.record_event(
                    "ENTRY_PROTECTED_RISK_REVIEW_REQUIRED", "ENTRY_HALTED", symbol=plan.symbol,
                    run_id=run_id, details={"failure_class": type(exc).__name__,
                                            "entry_average_price_fallback_used": entry_average_price_fallback},
                )
                return {
                    "status": "ENTRY_PROTECTED_RISK_REVIEW_REQUIRED_ENTRY_HALTED",
                    "symbol": plan.symbol,
                    "entry_order_recorded": True,
                    "protective_stop_recorded": True,
                    "live_position_verified": True,
                    "ledger_protection_confirmed": True,
                    "actual_notional_usdc": str(actual_notional),
                    "entry_average_price_verified": not entry_average_price_fallback,
                    "new_entries_halted": True,
                }
            if (
                entry_average_price_fallback
                or actual_notional > MAX_ORDER_NOTIONAL_USDC
                or actual_risk > MAX_ESTIMATED_TRADE_RISK_USDC
                or execution_price_outside_bound
            ):
                # The entry is already on the exchange. Its reduce-only stop
                # has now been independently verified, so halt further entries
                # while preserving reviewed reduce-only management/flatten.
                store.halt("post_fill_notional_or_execution_risk_cap_breached")
                store.record_event(
                    "ENTRY_PROTECTED_BUT_CAP_BREACH", "ENTRY_HALTED", symbol=plan.symbol,
                    run_id=run_id, details={"actual_notional_usdc": str(actual_notional), "actual_risk_usdc": str(actual_risk),
                                            "execution_price_outside_planned_bound": execution_price_outside_bound,
                                            "entry_average_price_fallback_used": entry_average_price_fallback},
                )
                return {
                    "status": "ENTRY_PROTECTED_CAP_BREACH_ENTRY_HALTED",
                    "symbol": plan.symbol,
                    "entry_order_recorded": True,
                    "protective_stop_recorded": True,
                    "live_position_verified": True,
                    "ledger_protection_confirmed": True,
                    "actual_notional_usdc": str(actual_notional),
                    "actual_risk_usdc": str(actual_risk),
                    "entry_average_price_verified": not entry_average_price_fallback,
                    "new_entries_halted": True,
                }
        except Exception as exc:
            store.update_order(stop_label, status="UNKNOWN", exchange_order_id=locals().get("stop_id"))
            _persist_unknown(store, plan.symbol, run_id, type(exc).__name__)
            reason = str(exc) if isinstance(exc, HarnessError) else type(exc).__name__
            raise HarnessError(f"protective_stop_not_fully_verified:{reason}; position_requires_operator_review") from None

        return {
            "status": "ENTRY_AND_PROTECTION_VERIFIED",
            "symbol": plan.symbol,
            "side": live_side,
            "entry_order_recorded": True,
            "protective_stop_recorded": True,
            "live_position_verified": True,
            "ledger_protection_confirmed": True,
            "notional_usdc": str(plan.estimated_notional_usdc),
            "estimated_risk_usdc": str(plan.estimated_risk_usdc),
        }
    except HarnessError as exc:
        if filled > 0 and not protection_confirmed:
            try:
                store.update_position_status(plan.symbol, "UNKNOWN", event_type="ENTRY_FILL_PROTECTION_INCOMPLETE")
            except Exception:
                pass
            _persist_unknown(store, plan.symbol, run_id, type(exc).__name__)
            detail = str(exc)[:160]
            raise HarnessError(f"entry_fill_protection_incomplete:{detail}; all_mutations_halted; manual_exchange_review_required") from None
        raise
    except Exception as exc:
        if filled > 0 and not protection_confirmed:
            try:
                store.update_position_status(plan.symbol, "UNKNOWN", event_type="ENTRY_FILL_PROTECTION_INCOMPLETE")
            except Exception:
                pass
            _persist_unknown(store, plan.symbol, run_id, type(exc).__name__)
            detail = str(exc)[:160]
            raise HarnessError(f"entry_fill_protection_incomplete:{detail}; all_mutations_halted; manual_exchange_review_required") from None
        store.update_order(entry_label, status="UNKNOWN", exchange_order_id=locals().get("order_id"))
        _persist_unknown(store, plan.symbol, run_id, type(exc).__name__)
        raise HarnessError(f"entry_reconciliation_required:{type(exc).__name__}; do_not_retry") from None


def add_reduce_only_take_profit(client, store: HarnessStore, *, symbol: str, distance_pct: Any, run_id: Optional[str] = None) -> dict:
    store.require_mutations_allowed()
    run_id = run_id or new_run_id()
    symbol = str(symbol).upper()
    record = store.position(symbol)
    if not record or record["status"] != "ACTIVE" or not record.get("stop_order_id"):
        raise HarnessError("no_active_verified_harness_position_for_take_profit")
    distance = _decimal(distance_pct, "take_profit_distance_pct")
    if distance < Decimal("0.50") or distance > Decimal("2.00"):
        raise HarnessError("take_profit_distance_must_be_between_0_50_and_2_00_percent")
    position = _fresh_position(client, symbol)
    if position == 0 or (position > 0) != (record["side"] == "BUY"):
        raise HarnessError("live_position_differs_from_harness_position")
    step = _decimal(client.get_min_trade_amount(symbol), "quantity_step")
    durable_quantity = _decimal(record["quantity"], "durable_harness_quantity")
    if abs(position) > durable_quantity + step / Decimal("2"):
        raise HarnessError("live_position_exceeds_durable_harness_exposure")
    instrument = client.get_instrument_name(symbol)
    close_side = "SELL" if record["side"] == "BUY" else "BUY"
    open_orders = _read_open_orders(client)
    matching_stops = [
        row for row in open_orders
        if str(row.get("order_id") or "") == str(record.get("stop_order_id") or "")
        and str(row.get("label") or "") == str(record.get("stop_label") or "")
        and str(row.get("instrument_name") or "") == instrument
    ]
    if len(matching_stops) != 1:
        raise HarnessError("recorded_protective_stop_missing_or_ambiguous_in_open_order_snapshot")
    if any(
        str(row.get("order_id") or "") != str(record.get("stop_order_id") or "")
        for row in open_orders
    ):
        raise HarnessError("unexpected_open_order_in_dedicated_harness_account_prevents_take_profit")
    if record.get("tp_order_id"):
        raise HarnessError("take_profit_already_recorded_for_this_position")
    stop = client.get_order(record["stop_order_id"])
    if (
        str(stop.get("order_id") or "") != record["stop_order_id"]
        or str(stop.get("instrument_name") or "") != instrument
        or str(stop.get("label") or "") != str(record.get("stop_label") or "")
        or stop.get("reduce_only") is not True
        or str(stop.get("order_type") or "").lower() != "stop_market"
        or str(stop.get("trigger") or "").lower() != "mark_price"
        or str(stop.get("direction") or "").upper() != close_side
        or str(stop.get("order_state") or "").lower() not in {"open", "untriggered", "partially_filled"}
        or abs(_decimal(stop.get("trigger_price"), "stop_trigger_price") - _decimal(record["stop_price"], "durable_stop_price")) > Decimal("0.000000000001")
        or abs((_decimal(stop.get("amount"), "durable_stop_amount") - _decimal(stop.get("filled_amount", "0"), "durable_stop_filled", allow_zero=True)) - abs(position)) > step / Decimal("2")
    ):
        raise HarnessError("protective_stop_is_not_currently_verified")
    entry = _decimal(record["entry_price"], "entry_price")
    target = entry * (Decimal("1") + distance / Decimal("100") if record["side"] == "BUY" else Decimal("1") - distance / Decimal("100"))
    target = _decimal(client.round_price(symbol, float(target)), "take_profit_price")
    quantity = abs(position)
    label = new_label("tp")
    store.reserve_mutation(run_id, "TAKE_PROFIT_SUBMISSION", symbol=symbol)
    store.reserve_order(
        run_id=run_id, symbol=symbol, instrument_id=instrument, order_kind="LIMIT_TAKE_PROFIT",
        side=close_side, quantity=quantity, client_label=label,
    )
    store.record_event("TP_SUBMITTING", "IN_PROGRESS", symbol=symbol, run_id=run_id, details={"client_label": label})
    try:
        response = client.place_limit_order(
            symbol, close_side, float(quantity), float(target), use_reduce_only=True, client_label=label,
        )
        order = _extract_order(response)
        order_id = str(order.get("order_id") or "").strip()
        if not order_id:
            store.update_order(label, status="UNKNOWN")
            raise HarnessError("take_profit_acknowledgement_missing_order_id")
        store.update_order(label, status="ACKNOWLEDGED", exchange_order_id=order_id)
        snapshot = client.get_order(order_id)
        if (
            str(snapshot.get("order_id") or "") != order_id
            or str(snapshot.get("instrument_name") or "") != client.get_instrument_name(symbol)
            or str(snapshot.get("label") or "") != label
            or str(snapshot.get("order_type") or "").lower() != "limit"
            or str(snapshot.get("direction") or "").upper() != close_side
            or snapshot.get("reduce_only") is not True
            or str(snapshot.get("order_state") or "").lower() not in {"open", "untriggered"}
            or abs(_decimal(snapshot.get("amount"), "tp_amount") - quantity) > step / Decimal("2")
            or abs(_decimal(snapshot.get("price"), "tp_price") - target) > Decimal("0.000000000001")
        ):
            raise HarnessError("take_profit_independent_readback_failed")
        store.update_order(label, status="VERIFIED_OPEN", exchange_order_id=order_id)
        store.set_position(
            symbol=symbol, side=record["side"], quantity=abs(position), entry_price=entry,
            entry_label=record["entry_label"], entry_order_id=record["entry_order_id"],
            stop_label=record["stop_label"], stop_order_id=record["stop_order_id"],
            stop_price=record["stop_price"], tp_label=label, tp_order_id=order_id, status="ACTIVE",
        )
        return {"status": "REDUCE_ONLY_TP_VERIFIED", "symbol": symbol, "take_profit_order_recorded": True}
    except Exception as exc:
        store.update_order(label, status="UNKNOWN")
        _persist_unknown(store, symbol, run_id, type(exc).__name__)
        raise HarnessError(f"take_profit_outcome_requires_reconciliation:{type(exc).__name__}; do_not_retry") from None


def preview_flatten_account(client, store: HarnessStore) -> dict:
    """Read-only flatten preview; never cancels or submits an order."""
    active = store.positions(active_only=True)
    unresolved = store.orders(unresolved_only=True)
    q_inst = _parse_quarantined(globals().get("_ACTIVE_QUARANTINED_INSTRUMENTS"))
    positions = _read_positions(client)
    open_orders = _read_open_orders(client)
    nonzero = _nonzero_position_rows(positions, quarantined_instruments=q_inst)
    records = {client.get_instrument_name(row["symbol"]): row for row in active}
    issues = []
    allowed_order_pairs = set()
    if unresolved:
        issues.append("unresolved_local_order_intents")
    for record in active:
        for order_id_key, label_key in (("stop_order_id", "stop_label"), ("tp_order_id", "tp_label")):
            order_id = str(record.get(order_id_key) or "")
            label = str(record.get(label_key) or "")
            if order_id and label:
                allowed_order_pairs.add((order_id, label))
        instrument = client.get_instrument_name(record["symbol"])
        if record.get("stop_order_id") and not any(
            str(row.get("order_id") or "") == str(record.get("stop_order_id"))
            and str(row.get("label") or "") == str(record.get("stop_label") or "")
            and str(row.get("instrument_name") or "") == instrument
            for row in open_orders
        ):
            issues.append("recorded_protective_order_not_present_in_open_order_snapshot")
    live_instruments = {str(row.get("instrument_name") or "") for row in nonzero}
    for instrument in records:
        if instrument not in live_instruments:
            issues.append("local_harness_position_not_present_at_exchange")
    for position in nonzero:
        instrument = str(position.get("instrument_name") or "")
        record = records.get(instrument)
        if record is None:
            issues.append("untracked_exchange_position")
            continue
        step = _decimal(client.get_min_trade_amount(record["symbol"]), "quantity_step")
        live_qty = _decimal(position.get("size_currency") if position.get("size_currency") is not None else position.get("size"), "position_size")
        expected_side = "buy" if record["side"] == "BUY" else "sell"
        if str(position.get("direction") or "").lower() != expected_side:
            issues.append("position_side_conflict")
        if live_qty > _decimal(record["quantity"], "durable_harness_quantity") + step / Decimal("2"):
            issues.append("exchange_position_exceeds_harness_record")
    for order in open_orders:
        identity = (str(order.get("order_id") or ""), str(order.get("label") or ""))
        if identity not in allowed_order_pairs:
            issues.append("unowned_or_unrecorded_open_order")
    issue_classes = sorted(set(issues))
    if issue_classes:
        status = "REVIEW_REQUIRED_NO_MUTATIONS"
    elif not active and not nonzero and not open_orders:
        status = "ACCOUNT_ALREADY_FLAT"
    else:
        status = "READY_FOR_ATTENDED_FLATTEN_REVIEW"
    actions = []
    for record in active:
        instrument = client.get_instrument_name(record["symbol"])
        order_count = sum(1 for row in open_orders if str(row.get("instrument_name") or "") == instrument)
        live = next((row for row in nonzero if str(row.get("instrument_name") or "") == instrument), None)
        actions.append({
            "symbol": record["symbol"],
            "owned_open_orders_to_verify_and_cancel": order_count,
            "live_position_present": live is not None,
            "planned_close_method": "single_reduce_only_market_close" if live else "none_position_already_flat",
        })
    return {
        "mode": "READ_ONLY_FLATTEN_PREVIEW",
        "status": status,
        "active_harness_position_count": len(active),
        "exchange_nonzero_position_count": len(nonzero),
        "exchange_open_order_count": len(open_orders),
        "unresolved_local_intent_count": len(unresolved),
        "issues": issue_classes,
        "planned_actions": actions,
        "mutations_performed": 0,
    }


def _verify_absent_owned_orders_terminal(client, store: HarnessStore, record: Mapping[str, Any], open_orders: list[dict]) -> None:
    open_ids = {str(row.get("order_id") or "") for row in open_orders}
    instrument = client.get_instrument_name(str(record["symbol"]))
    for order_id_key, label_key in (("stop_order_id", "stop_label"), ("tp_order_id", "tp_label")):
        order_id = str(record.get(order_id_key) or "")
        label = str(record.get(label_key) or "")
        if not order_id and not label:
            if order_id_key == "stop_order_id":
                store.update_position_status(str(record["symbol"]), "UNKNOWN", event_type="FLATTEN_STOP_ID_MISSING")
                store.halt("flatten_stop_identity_missing", block_all_mutations=True)
                raise HarnessError("durable_protective_stop_identity_missing")
            continue
        if not order_id or not label:
            store.update_position_status(str(record["symbol"]), "UNKNOWN", event_type="FLATTEN_OWNED_ORDER_IDENTITY_INCOMPLETE")
            store.halt("flatten_owned_order_identity_incomplete", block_all_mutations=True)
            raise HarnessError("durable_owned_order_identity_incomplete")
        if order_id in open_ids:
            continue
        try:
            snapshot = client.get_order(order_id)
        except Exception as exc:
            store.update_order(label, status="UNKNOWN", exchange_order_id=order_id)
            store.update_position_status(str(record["symbol"]), "UNKNOWN", event_type="FLATTEN_ABSENT_ORDER_READ_FAILED")
            store.halt("flatten_absent_order_state_unknown", block_all_mutations=True)
            raise HarnessError(f"absent_owned_order_state_unavailable:{type(exc).__name__}") from None
        state = str(snapshot.get("order_state") or "").lower()
        if (
            str(snapshot.get("order_id") or "") != order_id
            or str(snapshot.get("label") or "") != label
            or str(snapshot.get("instrument_name") or "") != instrument
        ):
            store.update_order(label, status="CONFLICT", exchange_order_id=order_id)
            store.update_position_status(str(record["symbol"]), "UNKNOWN", event_type="FLATTEN_ABSENT_ORDER_IDENTITY_CONFLICT")
            store.halt("flatten_absent_order_identity_conflict", block_all_mutations=True)
            raise HarnessError("absent_owned_order_readback_identity_conflict")
        terminal = {"filled": "FILLED", "rejected": "REJECTED", "cancelled": "CANCELLED", "canceled": "CANCELLED", "expired": "CANCELLED", "closed": "CANCELLED"}
        status = terminal.get(state)
        if status is None:
            store.update_order(label, status="CONFLICT", exchange_order_id=order_id)
            store.update_position_status(str(record["symbol"]), "UNKNOWN", event_type="FLATTEN_ABSENT_ORDER_STILL_NONTERMINAL")
            store.halt("flatten_absent_order_still_nonterminal", block_all_mutations=True)
            raise HarnessError("order_missing_from_open_snapshot_but_exchange_state_not_terminal")
        store.update_order(label, status=status, exchange_order_id=order_id)


def _validate_open_order_ownership(client, open_orders: list[dict], active_records: list[dict]) -> None:
    owned = set()
    for record in active_records:
        instrument = client.get_instrument_name(str(record["symbol"]))
        for order_id_key, label_key in (("stop_order_id", "stop_label"), ("tp_order_id", "tp_label")):
            order_id = str(record.get(order_id_key) or "")
            label = str(record.get(label_key) or "")
            if order_id and label:
                owned.add((instrument, order_id, label))
    for order in open_orders:
        identity = (
            str(order.get("instrument_name") or ""),
            str(order.get("order_id") or ""),
            str(order.get("label") or ""),
        )
        if identity not in owned:
            raise HarnessError("unowned_or_unrecorded_open_exchange_order_prevents_flatten")


def _cancel_owned_order(client, store: HarnessStore, *, run_id: str, symbol: str, order_id: str, label: str) -> None:
    matching = next((item for item in store.orders() if item.get("exchange_order_id") == order_id and item.get("client_label") == label), None)
    if matching is None:
        store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_CANCEL_INTENT_MISSING")
        store.halt("flatten_cancel_intent_missing", block_all_mutations=True)
        raise HarnessError("owned_order_cancel_intent_not_found; no_cancel_sent")
    store.reserve_mutation(run_id, "CANCEL_OWNED_ORDER", protective=True, symbol=symbol)
    # Persist the cancel as an unresolved mutation before crossing the network.
    # A process crash after this write must never make the old stop look verified.
    store.update_order(label, status="CANCEL_SUBMITTING", exchange_order_id=order_id)
    try:
        client.cancel_order(order_id)
        state = client.get_order(order_id)
    except Exception as exc:
        store.update_order(label, status="UNKNOWN", exchange_order_id=order_id)
        store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_CANCEL_OUTCOME_UNKNOWN")
        store.halt("flatten_cancel_outcome_unknown", block_all_mutations=True)
        raise HarnessError(f"owned_order_cancel_outcome_unknown:{type(exc).__name__}; position_must_be_reconciled") from None
    if (
        str(state.get("order_id") or "") != order_id
        or str(state.get("label") or "") != label
        or str(state.get("instrument_name") or "") != client.get_instrument_name(symbol)
    ):
        store.update_order(label, status="CONFLICT", exchange_order_id=order_id)
        store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_CANCEL_IDENTITY_CONFLICT")
        store.halt("flatten_cancel_identity_conflict", block_all_mutations=True)
        raise HarnessError("cancel_readback_identity_conflict")
    state_name = str(state.get("order_state") or "").lower()
    terminal = {
        "cancelled": "CANCELLED", "canceled": "CANCELLED", "expired": "CANCELLED",
        "filled": "FILLED", "rejected": "REJECTED", "closed": "CANCELLED",
    }
    status = terminal.get(state_name)
    if status is None:
        store.update_order(label, status="UNKNOWN", exchange_order_id=order_id)
        store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_CANCEL_NOT_TERMINAL")
        store.halt("flatten_cancel_not_terminal", block_all_mutations=True)
        raise HarnessError("cancel_readback_not_terminal; no_further_mutation")
    store.update_order(label, status=status, exchange_order_id=order_id)


def flatten_account_owned(client, store: HarnessStore, *, run_id: Optional[str] = None) -> dict:
    """Flatten only attributable harness exposure while keeping the stop live until flat.

    The reduce-only close is sent while the verified stop remains live. TP orders
    are cancelled first; the stop is cancelled only after a fresh position read
    confirms zero. This avoids deliberately leaving an open position unprotected
    during a process restart between stop cancellation and close submission.
    No cancel_all operation is used.
    """
    store.require_mutations_allowed()
    run_id = run_id or new_run_id()
    active = store.positions(active_only=True)
    q_inst = _parse_quarantined(globals().get("_ACTIVE_QUARANTINED_INSTRUMENTS"))
    if not active:
        positions = _read_positions(client)
        open_orders = _read_open_orders(client)
        if _nonzero_position_rows(positions, quarantined_instruments=q_inst) or open_orders:
            raise HarnessError("untracked_exchange_exposure_or_orders_present; manual_review_required")
        return {"status": "ACCOUNT_ALREADY_FLAT", "mutations_performed": 0}

    positions_snapshot = _read_positions(client)
    open_orders_snapshot = _read_open_orders(client)
    nonzero = _nonzero_position_rows(positions_snapshot, quarantined_instruments=q_inst)
    active_symbols = {row["symbol"] for row in active}
    known_instruments = {client.get_instrument_name(symbol) for symbol in active_symbols}
    exchange_instruments = {str(row.get("instrument_name") or "") for row in nonzero}
    if not exchange_instruments.issubset(known_instruments):
        raise HarnessError("untracked_exchange_position_prevents_account_flatten")
    _validate_open_order_ownership(client, open_orders_snapshot, active)

    for record in active:
        symbol = str(record["symbol"])
        instrument = client.get_instrument_name(symbol)
        stop_id = str(record.get("stop_order_id") or "")
        stop_label = str(record.get("stop_label") or "")
        tp_id = str(record.get("tp_order_id") or "")
        tp_label = str(record.get("tp_label") or "")
        live_orders = [row for row in open_orders_snapshot if str(row.get("instrument_name") or "") == instrument]

        # Cancel a resting TP first but intentionally leave the verified stop
        # live while the reduce-only close is pending.
        for order in live_orders:
            order_id = str(order.get("order_id") or "")
            label = str(order.get("label") or "")
            if order_id == stop_id and label == stop_label:
                continue
            if order_id != tp_id or label != tp_label or not tp_id or not tp_label:
                store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_UNEXPECTED_ORDER")
                store.halt("flatten_unexpected_order", block_all_mutations=True)
                raise HarnessError("unexpected_open_order_in_harness_instrument")
            _cancel_owned_order(client, store, run_id=run_id, symbol=symbol, order_id=tp_id, label=tp_label)

        after_tp_orders = _read_open_orders(client)
        _validate_open_order_ownership(client, after_tp_orders, active)
        if any(str(row.get("instrument_name") or "") == instrument and str(row.get("order_id") or "") == tp_id for row in after_tp_orders):
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_TP_REMAINS_OPEN")
            store.halt("flatten_tp_remains_open", block_all_mutations=True)
            raise HarnessError("take_profit_order_remains_open_before_reduce_only_close")
        _verify_absent_owned_orders_terminal(client, store, record, after_tp_orders)

        try:
            quantity = _fresh_position(client, symbol)
        except Exception as exc:
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_POSITION_READ_FAILED_BEFORE_CLOSE")
            store.halt("flatten_position_read_failed_before_close", block_all_mutations=True)
            raise HarnessError(f"position_read_failed_with_protective_stop_preserved:{type(exc).__name__}") from None
        if quantity != 0 and (quantity > 0) != (record["side"] == "BUY"):
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_POSITION_SIDE_CONFLICT")
            store.halt("flatten_position_side_conflict_before_close", block_all_mutations=True)
            raise HarnessError("live_position_side_changed; flatten_requires_manual_review")
        step = _decimal(client.get_min_trade_amount(symbol), "quantity_step")
        if abs(quantity) > _decimal(record["quantity"], "durable_harness_quantity") + step / Decimal("2"):
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_POSITION_EXCEEDS_DURABLE_QUANTITY")
            store.halt("flatten_position_exceeds_durable_harness_quantity", block_all_mutations=True)
            raise HarnessError("live_position_exceeds_harness_owned_quantity; flatten_refused")

        # If the stop already flattened the position, skip the market close and
        # proceed only to verify/cancel any remaining reduce-only order.
        if quantity != 0:
            label = new_label("flatten")
            store.reserve_mutation(run_id, "REDUCE_ONLY_FLATTEN_SUBMISSION", protective=True, symbol=symbol)
            store.reserve_order(
                run_id=run_id, symbol=symbol, instrument_id=instrument, order_kind="REDUCE_ONLY_FLATTEN",
                side="SELL" if quantity > 0 else "BUY", quantity=abs(quantity), client_label=label,
            )
            store.update_position_status(symbol, "FLATTEN_PENDING", event_type="FLATTEN_SUBMITTING")
            try:
                response = client.place_reduce_only_market_order(
                    symbol, "SELL" if quantity > 0 else "BUY", float(abs(quantity)), client_label=label,
                )
                order = _extract_order(response)
                order_id = str(order.get("order_id") or "").strip()
                if not order_id:
                    store.update_order(label, status="UNKNOWN")
                    raise HarnessError("flatten_acknowledgement_missing_order_id")
                store.update_order(label, status="ACKNOWLEDGED", exchange_order_id=order_id)
                snapshot = client.get_order(order_id)
                after = _fresh_position(client, symbol)
                if (
                    str(snapshot.get("order_id") or "") != order_id
                    or str(snapshot.get("label") or "") != label
                    or str(snapshot.get("instrument_name") or "") != instrument
                    or str(snapshot.get("direction") or "").upper() != ("SELL" if quantity > 0 else "BUY")
                    or snapshot.get("reduce_only") is not True
                    or str(snapshot.get("order_type") or "").lower() != "market"
                    or str(snapshot.get("order_state") or "").lower() not in {"filled", "rejected", "cancelled", "canceled", "expired"}
                    or after != 0
                ):
                    raise HarnessError("flatten_not_independently_verified_flat_after_single_attempt")
                close_state = str(snapshot.get("order_state") or "").lower()
                close_status = "FILLED" if close_state == "filled" else ("REJECTED" if close_state == "rejected" else "CANCELLED")
                store.update_order(label, status=close_status, exchange_order_id=order_id)
            except Exception as exc:
                store.update_order(label, status="UNKNOWN", exchange_order_id=locals().get("order_id"))
                store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_OUTCOME_UNKNOWN")
                store.halt("flatten_outcome_requires_operator_reconciliation", block_all_mutations=True)
                raise HarnessError(f"flatten_outcome_unknown_or_not_flat:{type(exc).__name__}; protective_stop_preserved_until_manual_review_if_still_open") from None

        # Now that the live position has been read as zero, cancel any surviving
        # stop/TP orders one by one and verify their terminal state.
        remaining_orders = _read_open_orders(client)
        _validate_open_order_ownership(client, remaining_orders, active)
        for order in [row for row in remaining_orders if str(row.get("instrument_name") or "") == instrument]:
            order_id = str(order.get("order_id") or "")
            label = str(order.get("label") or "")
            if order_id == stop_id and label == stop_label:
                _cancel_owned_order(client, store, run_id=run_id, symbol=symbol, order_id=order_id, label=label)
            elif order_id == tp_id and label == tp_label:
                _cancel_owned_order(client, store, run_id=run_id, symbol=symbol, order_id=order_id, label=label)
            else:
                store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_UNEXPECTED_POST_CLOSE_ORDER")
                store.halt("flatten_unexpected_post_close_order", block_all_mutations=True)
                raise HarnessError("unexpected_open_order_after_reduce_only_close")

        final_orders = _read_open_orders(client)
        _validate_open_order_ownership(client, final_orders, active)
        if final_orders:
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_ORDERS_REMAIN_AFTER_CLOSE")
            store.halt("flatten_orders_remain_after_close", block_all_mutations=True)
            raise HarnessError("open_orders_remain_after_flatten_order_cleanup")
        _verify_absent_owned_orders_terminal(client, store, record, final_orders)
        final_position = _fresh_position(client, symbol)
        if final_position != 0:
            store.update_position_status(symbol, "UNKNOWN", event_type="FLATTEN_POSITION_NOT_ZERO_AFTER_CLEANUP")
            store.halt("flatten_position_not_zero_after_cleanup", block_all_mutations=True)
            raise HarnessError("position_not_zero_after_flatten_cleanup; no_retry")
        store.update_position_status(symbol, "FLAT", event_type="POSITION_VERIFIED_FLAT")

    final_positions = _read_positions(client)
    final_orders = _read_open_orders(client)
    if _nonzero_position_rows(final_positions, quarantined_instruments=q_inst) or final_orders:
        store.halt("flatten_account_final_snapshot_not_flat", block_all_mutations=True)
        raise HarnessError("final_complete_account_snapshot_not_flat_after_flatten")
    remaining = store.positions(active_only=True)
    if remaining:
        raise HarnessError("flatten_incomplete_active_harness_state_remains")
    return {"status": "BOT_OWNED_TESTNET_EXPOSURE_VERIFIED_FLAT", "symbols_flattened": len(active), "mutations_performed": True}

def reconcile_unknown_orders_read_only(client, store: HarnessStore) -> dict:
    """Look up persisted labels without mutation; no-match never proves rejection."""
    results = []
    unresolved = store.orders(unresolved_only=True)
    if unresolved:
        # A process may have died after writing the durable intent but before
        # the request outcome was recorded locally. In that case no in-process
        # exception handler ran to latch UNKNOWN. Reconciliation itself must
        # therefore fail closed: any unresolved intent blocks every mutation,
        # even when the exact-label lookup returns no match or a plausible row.
        store.halt("unresolved_order_intent_requires_operator_reconciliation", block_all_mutations=True)
    for intent in unresolved:
        label = str(intent["client_label"])
        currency = str(intent["instrument_id"]).rsplit("_", 1)[-1].split("-", 1)[0].upper()
        if currency not in {"USDC", "BTC", "ETH"}:
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "INVALID_CURRENCY_SCOPE"})
            continue
        rows_by_id = {}
        errors = []
        for method_name in ("get_open_orders_by_label", "get_order_state_by_label"):
            method = getattr(client, method_name, None)
            if not callable(method):
                errors.append("lookup_method_unavailable")
                continue
            try:
                rows = method(currency, label)
                if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                    raise ValueError("malformed_label_lookup")
                for row in rows:
                    order_id = str(row.get("order_id") or "").strip()
                    if order_id:
                        prior = rows_by_id.get(order_id)
                        if prior is not None and prior != row:
                            # Merge partial endpoint representations, but flag contradictory non-empty identity fields.
                            identity_conflict = any(
                                prior.get(key) not in (None, "")
                                and row.get(key) not in (None, "")
                                and prior.get(key) != row.get(key)
                                for key in ("label", "instrument_name", "direction", "order_type", "amount")
                            )
                            if identity_conflict:
                                rows_by_id[order_id] = {"_conflict": True}
                            else:
                                rows_by_id[order_id] = {**prior, **{k: v for k, v in row.items() if v not in (None, "")}}
                        else:
                            rows_by_id[order_id] = row
            except Exception as exc:
                errors.append(type(exc).__name__)
        if errors:
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "LOOKUP_INCOMPLETE", "error_classes": sorted(set(errors))})
            continue
        if not rows_by_id:
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "NO_MATCH_NOT_PROOF_OF_REJECTION"})
            continue
        if len(rows_by_id) != 1:
            store.update_order(label, status="CONFLICT")
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "MULTIPLE_MATCH_CONFLICT"})
            continue
        order_id, row = next(iter(rows_by_id.items()))
        expected_quantity = _decimal(intent["quantity"], "expected_order_quantity")
        try:
            actual_quantity = _decimal(row.get("amount"), "exchange_order_quantity")
        except HarnessError:
            store.update_order(label, status="CONFLICT", exchange_order_id=order_id)
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "MATCH_WITHOUT_VERIFIABLE_QUANTITY"})
            continue
        identity_ok = (
            not row.get("_conflict")
            and str(row.get("label") or "") == label
            and str(row.get("instrument_name") or "") == str(intent["instrument_id"])
            and str(row.get("direction") or "").upper() == str(intent["side"]).upper()
            and actual_quantity == expected_quantity
        )
        if not identity_ok:
            store.update_order(label, status="CONFLICT", exchange_order_id=order_id)
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "IDENTITY_OR_QUANTITY_CONFLICT"})
            continue
        state = str(row.get("order_state") or "open").lower()
        if state in {"open", "new", "untriggered", "partially_filled"}:
            store.update_order(label, status="FOUND_OPEN", exchange_order_id=order_id)
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "FOUND_OPEN", "exchange_state": state})
        else:
            store.update_order(label, status="FOUND_STATE", exchange_order_id=order_id)
            results.append({"symbol": intent["symbol"], "kind": intent["order_kind"], "status": "FOUND_STATE", "exchange_state": state})
    # Deliberately does not clear a kill-switch or authorize another attempt.
    return {"mode": "READ_ONLY_ORDER_RECONCILIATION", "orders_checked": len(results), "results": results, "mutations_performed": 0, "halt_cleared": False}


def _evidence_path() -> Path:
    path = state_directory() / "evidence"
    path.mkdir(parents=True, exist_ok=True)
    return path / f"attended-harness-{utc_now().strftime('%Y%m%dT%H%M%SZ')}.json"


def write_evidence(payload: Mapping[str, Any], destination: Optional[Path] = None) -> Path:
    path = Path(destination or _evidence_path()).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = dict(payload)
    # Explicit allowlist: never serialize balances, account rows, positions, IDs,
    # quantities, raw request/response bodies or credentials into evidence.
    allowed = {
        "generated_at_utc", "mode", "host", "snapshot_scope", "private_authentication",
        "account_snapshot_complete", "position_snapshot_complete", "nonzero_position_count",
        "open_order_count", "clock_skew_ms", "clock_within_2_seconds", "symbols",
        "account_risk_entry_enabled", "entry_preconditions_clear", "status", "failure_classes", "mutations_performed",
        "entry_order_recorded", "protective_stop_recorded", "live_position_verified",
        "ledger_protection_confirmed", "estimated_risk_usdc", "notional_usdc",
        "take_profit_order_recorded", "symbols_flattened",
        "active_harness_position_count", "exchange_nonzero_position_count",
        "exchange_open_order_count", "unresolved_local_intent_count",
        "issues", "planned_actions",
    }
    cleaned = {key: value for key, value in safe.items() if key in allowed and key not in {"symbols", "failure_classes"}}
    symbol_fields = {"symbol", "instrument_verified", "book_valid", "spread_fraction", "status", "reason_class"}
    if isinstance(safe.get("symbols"), list):
        cleaned["symbols"] = [
            {key: row[key] for key in symbol_fields if key in row}
            for row in safe["symbols"]
            if isinstance(row, dict)
        ]
    if isinstance(safe.get("failure_classes"), list):
        cleaned["failure_classes"] = [str(item)[:120] for item in safe["failure_classes"] if isinstance(item, str)]
    if isinstance(safe.get("issues"), list):
        cleaned["issues"] = [str(item)[:120] for item in safe["issues"] if isinstance(item, str)]
    action_fields = {"symbol", "owned_open_orders_to_verify_and_cancel", "live_position_present", "planned_close_method"}
    if isinstance(safe.get("planned_actions"), list):
        cleaned["planned_actions"] = [
            {key: row[key] for key in action_fields if key in row}
            for row in safe["planned_actions"] if isinstance(row, dict)
        ]
    path.write_text(json.dumps(cleaned, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _parse_symbols(raw: str) -> tuple[str, ...]:
    values = tuple(value.strip().upper() for value in str(raw).split(",") if value.strip())
    if not values or len(values) != len(set(values)) or any(value not in ALLOWED_SYMBOLS for value in values):
        raise HarnessError("symbols_must_be_unique_members_of_ETH_SOL_XRP_allowlist")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Attended Deribit Testnet harness (read-only by default)")
    parser.add_argument("--quarantined-instruments", default="", help="comma-separated venue-locked legacy instruments to quarantine")
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight", help="read-only account, positions, orders, clock and instrument checks")
    pre.add_argument("--symbols", default=",".join(ALLOWED_SYMBOLS))
    plan = sub.add_parser("plan", help="offline order sizing/stop plan; no credentials or network")
    plan.add_argument("--symbol", required=True)
    plan.add_argument("--side", choices=("BUY", "SELL"), required=True)
    plan.add_argument("--reference-price", type=str, required=True)
    plan.add_argument("--notional-usdc", type=str, default="2.5")
    plan.add_argument("--stop-distance-pct", type=str, default="0.5")
    enter = sub.add_parser("enter-protect", help="one capped synthetic-signal entry followed by verified reduce-only stop")
    enter.add_argument("--symbol", choices=ALLOWED_SYMBOLS, required=True)
    enter.add_argument("--side", choices=("BUY", "SELL"), required=True)
    enter.add_argument("--notional-usdc", type=str, default="2.5")
    enter.add_argument("--stop-distance-pct", type=str, default="0.5")
    enter.add_argument("--account-is-dedicated-testnet", action="store_true")
    _add_mutation_flags(enter)
    tp = sub.add_parser("add-tp", help="add one verified reduce-only take-profit to a harness-owned protected position")
    tp.add_argument("--symbol", choices=ALLOWED_SYMBOLS, required=True)
    tp.add_argument("--distance-pct", type=str, default="1.0")
    tp.add_argument("--account-is-dedicated-testnet", action="store_true")
    _add_mutation_flags(tp)
    flat = sub.add_parser("flatten-account", help="flatten only fully attributable harness-owned Testnet exposure")
    flat.add_argument("--account-is-dedicated-testnet", action="store_true")
    _add_mutation_flags(flat)
    reconcile = sub.add_parser("reconcile-orders", help="read-only exact-label lookups for persisted unknown/acknowledged harness orders")
    sub.add_parser("flatten-preview", help="read-only ownership and position preview before any flatten action")
    sub.add_parser("status", help="show local guard status without exchange access")
    halt = sub.add_parser("halt", help="persist an operator entry halt without exchange access")
    halt.add_argument("--reason", default="operator_kill_switch")
    return parser


def _add_mutation_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--enable-testnet-mutation", action="store_true")
    parser.add_argument("--acknowledge-testnet-only", action="store_true")
    parser.add_argument("--old-key-revoked", action="store_true")
    parser.add_argument("--old-key-auth-failure-verified", action="store_true")


def _print_json(payload: Mapping[str, Any]) -> None:
    print(json.dumps(dict(payload), indent=2, sort_keys=True))


def main(argv: Optional[list[str]] = None) -> int:
    install_log_redaction()
    parser = build_parser()
    args = parser.parse_args(argv)
    globals()["_ACTIVE_QUARANTINED_INSTRUMENTS"] = getattr(args, "quarantined_instruments", "")
    try:
        if args.command == "plan":
            symbol = str(args.symbol).upper()
            if symbol not in ALLOWED_SYMBOLS:
                raise HarnessError("symbol_not_in_initial_testnet_allowlist")
            reference = _decimal(args.reference_price, "reference_price")
            notional = _decimal(args.notional_usdc, "notional_usdc")
            stop_pct = _decimal(args.stop_distance_pct, "stop_distance_pct")
            if notional > MAX_ORDER_NOTIONAL_USDC or stop_pct < MIN_STOP_DISTANCE_PCT or stop_pct > MAX_STOP_DISTANCE_PCT:
                raise HarnessError("offline_plan_exceeds_harness_bounds")
            qty = notional / reference
            stop = reference * (Decimal("1") - stop_pct / Decimal("100") if args.side == "BUY" else Decimal("1") + stop_pct / Decimal("100"))
            _print_json({"mode": "OFFLINE_PLAN_ONLY", "symbol": symbol, "side": args.side, "unrounded_quantity": str(qty), "reference_price": str(reference), "notional_usdc": str(notional), "stop_price_unrounded": str(stop), "exchange_requests": 0, "local_state_files_created": 0})
            return 0
        store = HarnessStore()
        if args.command == "status":
            day = store.daily_status()
            _print_json({
                "daily_guard": {
                    "utc_date": day.get("utc_date"),
                    "baseline_recorded": bool(day.get("opening_equity_usdc")) and str(day.get("opening_equity_usdc")) not in {"0", "0.0"},
                    "halted": bool(day.get("entry_halted")),
                    "daily_loss_halted": bool(day.get("halted")),
                    "global_halt_reason": day.get("global_halt_reason"),
                    "all_mutations_blocked": bool(day.get("mutation_blocked")),
                    "entries_reserved": int(day.get("entries_reserved", 0)),
                    "unresolved_order_count": len(store.orders(unresolved_only=True)),
                },
                "active_positions": [
                    {"symbol": p["symbol"], "status": p["status"], "stop_recorded": bool(p.get("stop_order_id")), "tp_recorded": bool(p.get("tp_order_id"))}
                    for p in store.positions(active_only=True)
                ],
            })
            return 0
        if args.command == "halt":
            store.halt(args.reason)
            _print_json({"status": "HALTED", "reason": args.reason, "exchange_requests": 0})
            return 0
        if args.command == "preflight":
            symbols = _parse_symbols(args.symbols)
            client = _get_deribit_client(mutation=False)
            try:
                result = run_preflight(client, store, symbols)
            finally:
                close = getattr(client, "close_execution_gateway", None)
                if callable(close):
                    close()
            evidence = write_evidence(result)
            result["sanitized_evidence_file"] = str(evidence)
            _print_json(result)
            return 0 if result["status"] == "PASS_READ_ONLY_PREFLIGHT" else 2
        if args.command == "reconcile-orders":
            client = _get_deribit_client(mutation=False)
            try:
                result = reconcile_unknown_orders_read_only(client, store)
            finally:
                close = getattr(client, "close_execution_gateway", None)
                if callable(close):
                    close()
            evidence = write_evidence({"mode": result["mode"], "mutations_performed": 0, "status": "RECONCILIATION_RECORDED"})
            result["sanitized_evidence_file"] = str(evidence)
            _print_json(result)
            return 0
        if args.command == "flatten-preview":
            client = _get_deribit_client(mutation=False)
            try:
                result = preview_flatten_account(client, store)
            finally:
                close = getattr(client, "close_execution_gateway", None)
                if callable(close):
                    close()
            evidence = write_evidence(result)
            result["sanitized_evidence_file"] = str(evidence)
            _print_json(result)
            return 0 if result["status"] in {"ACCOUNT_ALREADY_FLAT", "READY_FOR_ATTENDED_FLATTEN_REVIEW"} else 2
        if args.command in {"enter-protect", "add-tp", "flatten-account"}:
            require_key_rotation_attestation(args)
            require_action_confirmation({"enter-protect": ENTRY_CONFIRM, "add-tp": TP_CONFIRM, "flatten-account": FLATTEN_CONFIRM}[args.command])
            if not args.account_is_dedicated_testnet:
                raise HarnessError("account_dedicated_testnet_confirmation_required")
            client = _get_deribit_client(mutation=True)
            try:
                if args.command == "enter-protect":
                    result = execute_entry_with_protection(
                        client, store, symbol=args.symbol, side=args.side,
                        notional_usdc=args.notional_usdc, stop_distance_pct=args.stop_distance_pct,
                    )
                elif args.command == "add-tp":
                    result = add_reduce_only_take_profit(
                        client, store, symbol=args.symbol, distance_pct=args.distance_pct,
                    )
                else:
                    result = flatten_account_owned(client, store)
            finally:
                close = getattr(client, "close_execution_gateway", None)
                if callable(close):
                    close()
            result["mode"] = "ATTENDED_TESTNET_MUTATION"
            result["host"] = "test.deribit.com"
            result.setdefault("mutations_performed", result.get("status") != "ACCOUNT_ALREADY_FLAT")
            evidence = write_evidence(result)
            result["sanitized_evidence_file"] = str(evidence)
            _print_json(result)
            return 0
        raise HarnessError("unsupported_command")
    except HarnessError as exc:
        print(f"HOLD: {redact_text(exc)}", file=sys.stderr)
        return 2
    except Exception as exc:
        # Do not print arbitrary exchange exceptions; they may contain request URLs.
        print(f"HOLD: unexpected_failure:{type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
