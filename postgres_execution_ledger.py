"""PostgreSQL-backed execution ledger for multi-host deployments.

This module mirrors the ExecutionLedger interface but stores order intents,
append-only events, and run leases in a shared PostgreSQL database. It does not
submit, cancel, or amend exchange orders.

The caller must provide a dedicated database DSN. Connections are opened per
operation so independent GitHub Actions runners and Render processes contend
on the same database transactions rather than process-local locks.
"""
from __future__ import annotations

import importlib
import json
import math
import time
import uuid
from decimal import Decimal
from typing import Any, Mapping, Optional

from fill_lifecycle import parse_signed_fee

from exchange_reliability import (
    IdempotencyConflict,
    InvalidTransition,
    OrderState,
    ProtectionInvariantError,
    ReliabilityError,
    UnresolvedExecutionState,
    _ALLOWED_TRANSITIONS,
    _decimal,
    StaleWriterFence,
    WriterFence,
)


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS order_intents (
        intent_id TEXT PRIMARY KEY,
        exchange TEXT NOT NULL,
        environment TEXT NOT NULL,
        account_id TEXT NOT NULL,
        client_order_id TEXT NOT NULL,
        instrument_id TEXT NOT NULL,
        side TEXT NOT NULL CHECK (side IN ('BUY','SELL')),
        quantity TEXT NOT NULL,
        settlement_currency TEXT NOT NULL,
        reduce_only BOOLEAN NOT NULL,
        state TEXT NOT NULL,
        exchange_order_id TEXT,
        filled_quantity TEXT NOT NULL DEFAULT '0',
        average_fill_price TEXT,
        protected_quantity TEXT NOT NULL DEFAULT '0',
        protection_state TEXT NOT NULL DEFAULT 'NOT_APPLICABLE',
        payload_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        UNIQUE(exchange, environment, account_id, client_order_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS order_events (
        event_id BIGSERIAL PRIMARY KEY,
        intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
        state TEXT NOT NULL,
        event_type TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_order_events_intent ON order_events(intent_id, event_id)",
    "CREATE INDEX IF NOT EXISTS idx_order_intents_recovery ON order_intents(exchange, environment, state, updated_at)",
    """
    CREATE TABLE IF NOT EXISTS run_leases (
        lease_key TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        generation BIGINT NOT NULL DEFAULT 1
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_ledger_schema (
        version INTEGER PRIMARY KEY,
        applied_at DOUBLE PRECISION NOT NULL
    )
    """,
    "INSERT INTO execution_ledger_schema(version, applied_at) VALUES (1, EXTRACT(EPOCH FROM NOW())) ON CONFLICT (version) DO NOTHING",

    "ALTER TABLE order_intents ADD COLUMN IF NOT EXISTS required_protection_quantity TEXT NOT NULL DEFAULT '0'",
    "UPDATE order_intents SET required_protection_quantity=filled_quantity WHERE reduce_only=FALSE AND CAST(filled_quantity AS NUMERIC)>0 AND CAST(required_protection_quantity AS NUMERIC)=0 AND protection_state NOT IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED')",
        "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0' "
        "WHERE protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') "
        "AND CAST(required_protection_quantity AS NUMERIC)<>0",
    """CREATE TABLE IF NOT EXISTS execution_mutations (
        mutation_id TEXT PRIMARY KEY, exchange TEXT NOT NULL, environment TEXT NOT NULL, account_id TEXT NOT NULL,
        operation TEXT NOT NULL, resource_id TEXT NOT NULL, request_hash TEXT NOT NULL, payload_json TEXT NOT NULL,
        state TEXT NOT NULL, response_id TEXT, created_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_execution_mutations_scope ON execution_mutations(exchange,environment,account_id,created_at)",
    "CREATE INDEX IF NOT EXISTS idx_execution_mutations_unresolved ON execution_mutations(exchange,environment,account_id,state) WHERE state IN ('SUBMITTING','UNKNOWN')",
    """CREATE TABLE IF NOT EXISTS execution_mutation_events (
        event_id BIGSERIAL PRIMARY KEY, mutation_id TEXT NOT NULL REFERENCES execution_mutations(mutation_id),
        event_type TEXT NOT NULL, state TEXT NOT NULL, payload_json TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_execution_mutation_events_mutation ON execution_mutation_events(mutation_id,event_id)",
    """CREATE TABLE IF NOT EXISTS execution_protection_links (
        parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id), protective_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
        active BOOLEAN NOT NULL DEFAULT TRUE, payload_json TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL, PRIMARY KEY(parent_intent_id,protective_intent_id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_execution_protection_active ON execution_protection_links(protective_intent_id,active)",
    """CREATE TABLE IF NOT EXISTS execution_exit_links (
        parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id), exit_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
        applied_filled_quantity TEXT NOT NULL DEFAULT '0', payload_json TEXT NOT NULL, created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL, PRIMARY KEY(parent_intent_id,exit_intent_id), UNIQUE(exit_intent_id)
    )""",
    """CREATE TABLE IF NOT EXISTS risk_capture_leases (
        lease_key TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        expires_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        fencing_token BIGINT NOT NULL DEFAULT 1
    )""",
    """CREATE TABLE IF NOT EXISTS account_risk_snapshots (
        exchange TEXT NOT NULL,
        environment TEXT NOT NULL,
        account_id TEXT NOT NULL,
        currency TEXT NOT NULL,
        observed_at DOUBLE PRECISION NOT NULL,
        equity TEXT NOT NULL,
        source TEXT NOT NULL,
        PRIMARY KEY (exchange, environment, account_id, currency, observed_at)
    )""",
    """CREATE INDEX IF NOT EXISTS idx_account_risk_snapshots_lookup
        ON account_risk_snapshots (exchange, environment, account_id, currency, observed_at)""",
    """CREATE TABLE IF NOT EXISTS operator_resolutions (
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
    )""",
    """CREATE INDEX IF NOT EXISTS idx_operator_resolutions_account
        ON operator_resolutions (exchange, environment, account_id, created_at DESC)""",
    """CREATE TABLE IF NOT EXISTS daily_risk_halts (
        exchange TEXT NOT NULL,
        environment TEXT NOT NULL,
        account_id TEXT NOT NULL,
        utc_day TEXT NOT NULL,
        reason TEXT NOT NULL,
        baseline_equity TEXT NOT NULL,
        current_equity TEXT NOT NULL,
        loss_fraction TEXT NOT NULL,
        observed_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (exchange, environment, account_id, utc_day)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_execution_exit_parent ON execution_exit_links(parent_intent_id,updated_at)",
    "INSERT INTO execution_ledger_schema(version, applied_at) VALUES (2, EXTRACT(EPOCH FROM clock_timestamp())) ON CONFLICT (version) DO NOTHING",
)


class PostgresExecutionLedger:
    """Shared transactional ledger implementing the SQLite ledger interface.

    Each method obtains its own connection and transaction. Row transitions use
    SELECT ... FOR UPDATE, and run lease acquisition is one conditional UPSERT.
    This provides cross-process coordination only for processes connected to
    the same PostgreSQL database.
    """

    def __init__(
        self,
        dsn: str,
        *,
        sslmode: str = "require",
        connect_timeout: int = 10,
        require_writer_fence: bool = False,
        initialize_schema: bool = True,
        verify_risk_capture_schema_only: bool = False,
    ) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("A dedicated PostgreSQL execution-ledger DSN is required")
        if sslmode not in {"disable", "allow", "prefer", "require", "verify-ca", "verify-full"}:
            raise ValueError("Unsupported PostgreSQL sslmode")
        if int(connect_timeout) < 1 or int(connect_timeout) > 60:
            raise ValueError("connect_timeout must be between 1 and 60 seconds")
        self._dsn = dsn.strip()
        self.sslmode = sslmode
        self.connect_timeout = int(connect_timeout)
        self.require_writer_fence = bool(require_writer_fence)
        self.initialize_schema_on_connect = bool(initialize_schema)
        self.verify_risk_capture_schema_only = bool(verify_risk_capture_schema_only)
        try:
            self._psycopg = importlib.import_module("psycopg")
            rows_module = importlib.import_module("psycopg.rows")
            self._dict_row = rows_module.dict_row
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL execution storage requires psycopg 3; install "
                "the optional requirements-postgres.txt extra"
            ) from exc
        if self.initialize_schema_on_connect:
            self._initialize_schema()
        elif self.verify_risk_capture_schema_only:
            self._verify_risk_capture_schema()
        else:
            self._verify_schema()

    @staticmethod
    def _default_sslrootcert() -> Optional[str]:
        import os
        from pathlib import Path
        env_cert = os.getenv("PGSSLROOTCERT", "").strip()
        if env_cert:
            return env_cert
        try:
            certifi = importlib.import_module("certifi")
            ca_path = certifi.where()
            if ca_path and Path(ca_path).is_file():
                return ca_path
        except Exception:
            pass
        return "system"

    def _connect(self):
        # Never log or include the DSN in raised errors.
        kwargs = {
            "row_factory": self._dict_row,
            "connect_timeout": self.connect_timeout,
            "sslmode": self.sslmode,
        }
        if self.sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in self._dsn.lower():
            rootcert = self._default_sslrootcert()
            if rootcert:
                kwargs["sslrootcert"] = rootcert
        import random, time
        last_exc = None
        for attempt in range(3):
            try:
                return self._psycopg.connect(self._dsn, **kwargs)
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep((0.4 * (2 ** attempt)) + random.uniform(0.0, 0.25))
        import os as _os, sys as _sys
        _alert_msg = f"[ALERT][NEON_CONNECT_EXHAUSTED] All Postgres connection retries failed: {type(last_exc).__name__}: {last_exc}"
        print(_alert_msg, file=_sys.stderr)
        _hook = (_os.getenv("NEON_ALERT_WEBHOOK_URL") or _os.getenv("F09_DEADMAN_WEBHOOK_URL") or "").strip()
        if _hook:
            try:
                from strategy_venue_interfaces import ping_deadman_switch
                ping_deadman_switch(_hook, {"event": "NEON_CONNECT_EXHAUSTED", "error": str(last_exc)})
            except Exception:
                pass
        raise last_exc

    def _initialize_schema(self) -> None:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    for statement in _SCHEMA_STATEMENTS:
                        cur.execute(statement)
                    cur.execute(
                        """SELECT COALESCE(
                               (SELECT EXISTS (
                                   SELECT 1
                                   FROM pg_catalog.pg_attribute a
                                   JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                                   JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                                   WHERE n.nspname = current_schema()
                                     AND c.relname = 'run_leases'
                                     AND a.attname = 'generation'
                                     AND a.attnum > 0
                                     AND NOT a.attisdropped
                               )),
                               (SELECT EXISTS (
                                   SELECT 1
                                   FROM information_schema.columns
                                   WHERE table_schema = current_schema()
                                     AND table_name = 'run_leases'
                                     AND column_name = 'generation'
                               )),
                               FALSE
                           ) AS generation_column_present"""
                    )
                    generation_row = cur.fetchone()
                    if not generation_row or not generation_row["generation_column_present"]:
                        raise ReliabilityError(
                            "Writer-generation schema migration is required before fenced PostgreSQL writes"
                        )
                    cur.execute("SELECT MAX(version) AS version FROM execution_ledger_schema")
                    row = cur.fetchone()
                    if not row or int(row["version"] or 0) < 2:
                        raise ReliabilityError("Unsupported execution-ledger schema version")
                    cur.execute("""SELECT
                        COALESCE(
                            (SELECT COUNT(*)
                             FROM pg_catalog.pg_attribute a
                             JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                             WHERE n.nspname = current_schema()
                               AND c.relname = 'order_intents'
                               AND a.attname = 'required_protection_quantity'
                               AND a.attnum > 0
                               AND NOT a.attisdropped),
                            (SELECT COUNT(*)
                             FROM information_schema.columns
                             WHERE table_schema = current_schema()
                               AND table_name = 'order_intents'
                               AND column_name = 'required_protection_quantity'),
                            0
                        ) AS residual_column,
                        COALESCE(
                            (SELECT COUNT(*)
                             FROM pg_catalog.pg_class c
                             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                             WHERE n.nspname = current_schema()
                               AND c.relkind IN ('r', 'p')
                               AND c.relname IN ('execution_mutations','execution_mutation_events','execution_protection_links','execution_exit_links')),
                            (SELECT COUNT(*)
                             FROM information_schema.tables
                             WHERE table_schema = current_schema()
                               AND table_name IN ('execution_mutations','execution_mutation_events','execution_protection_links','execution_exit_links')),
                            0
                        ) AS lifecycle_tables
                    """)
                    extension = cur.fetchone()
                    if not extension or int(extension["residual_column"] or 0) != 1 or int(extension["lifecycle_tables"] or 0) != 4:
                        raise ReliabilityError("Execution lifecycle schema migration 009 is required")
        except ReliabilityError:
            raise
        except Exception as exc:
            raise ReliabilityError(
                f"Could not initialize PostgreSQL execution ledger ({type(exc).__name__})"
            ) from exc

    def _verify_schema(self) -> None:
        """Read-only startup check for a runtime role without DDL privileges."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """SELECT COALESCE(
                               (SELECT EXISTS (
                                   SELECT 1
                                   FROM pg_catalog.pg_attribute a
                                   JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                                   JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                                   WHERE n.nspname = current_schema()
                                     AND c.relname = 'run_leases'
                                     AND a.attname = 'generation'
                                     AND a.attnum > 0
                                     AND NOT a.attisdropped
                               )),
                               (SELECT EXISTS (
                                   SELECT 1
                                   FROM information_schema.columns
                                   WHERE table_schema = current_schema()
                                     AND table_name = 'run_leases'
                                     AND column_name = 'generation'
                               )),
                               FALSE
                           ) AS generation_column_present"""
                    )
                    generation_row = cur.fetchone()
                    if not generation_row or not generation_row["generation_column_present"]:
                        raise ReliabilityError(
                            "Writer-generation schema migration is required before fenced PostgreSQL writes"
                        )
                    cur.execute("SELECT MAX(version) AS version FROM execution_ledger_schema")
                    row = cur.fetchone()
                    if not row or int(row["version"] or 0) < 2:
                        raise ReliabilityError("Unsupported execution-ledger schema version")
                    cur.execute("""SELECT
                        COALESCE(
                            (SELECT COUNT(*)
                             FROM pg_catalog.pg_attribute a
                             JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
                             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                             WHERE n.nspname = current_schema()
                               AND c.relname = 'order_intents'
                               AND a.attname = 'required_protection_quantity'
                               AND a.attnum > 0
                               AND NOT a.attisdropped),
                            (SELECT COUNT(*)
                             FROM information_schema.columns
                             WHERE table_schema = current_schema()
                               AND table_name = 'order_intents'
                               AND column_name = 'required_protection_quantity'),
                            0
                        ) AS residual_column,
                        COALESCE(
                            (SELECT COUNT(*)
                             FROM pg_catalog.pg_class c
                             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                             WHERE n.nspname = current_schema()
                               AND c.relkind IN ('r', 'p')
                               AND c.relname IN ('execution_mutations','execution_mutation_events','execution_protection_links','execution_exit_links')),
                            (SELECT COUNT(*)
                             FROM information_schema.tables
                             WHERE table_schema = current_schema()
                               AND table_name IN ('execution_mutations','execution_mutation_events','execution_protection_links','execution_exit_links')),
                            0
                        ) AS lifecycle_tables
                    """)
                    extension = cur.fetchone()
                    if not extension or int(extension["residual_column"] or 0) != 1 or int(extension["lifecycle_tables"] or 0) != 4:
                        raise ReliabilityError("Execution lifecycle schema migration 009 is required")
        except ReliabilityError:
            raise
        except Exception as exc:
            raise ReliabilityError(
                f"Could not verify PostgreSQL execution-ledger schema ({type(exc).__name__})"
            ) from exc

    def _verify_risk_capture_schema(self) -> None:
        """Minimal read-only check for least-privilege risk-baseline roles."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT COUNT(*) AS cnt
                        FROM information_schema.tables
                        WHERE table_schema = current_schema()
                          AND table_name IN ('risk_capture_leases', 'account_risk_snapshots')
                        """
                    )
                    row = cur.fetchone()
                    if not row or int(row["cnt"] or 0) != 2:
                        raise ReliabilityError("Daily risk baseline schema tables are missing")
        except ReliabilityError:
            raise
        except Exception as exc:
            raise ReliabilityError(
                f"Could not verify PostgreSQL risk-capture schema ({type(exc).__name__})"
            ) from exc

    @staticmethod
    def _json(payload: Optional[Mapping[str, Any]]) -> str:
        return json.dumps(dict(payload or {}), sort_keys=True, separators=(",", ":"), default=str)

    @staticmethod
    def _normalise_intent(row: Mapping[str, Any]) -> dict:
        result = dict(row)
        result["reduce_only"] = bool(result["reduce_only"])
        result["payload"] = json.loads(result.pop("payload_json"))
        return result

    def close(self) -> None:
        # Connections are scoped to individual operations and closed by context managers.
        return None

    def _assert_writer_fence(self, cur, writer_fence: Optional[WriterFence]) -> None:
        """Lock and validate the lease row inside the same write transaction."""
        if writer_fence is None:
            if self.require_writer_fence:
                raise StaleWriterFence("A current writer-generation fence is required for ledger writes")
            return
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        cur.execute(
            """SELECT owner_id,generation,expires_at,
                      EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
               FROM run_leases WHERE lease_key=%s FOR UPDATE""",
            (writer_fence.lease_key,),
        )
        row = cur.fetchone()
        if (
            row is None
            or str(row["owner_id"]) != writer_fence.owner_id
            or int(row["generation"]) != writer_fence.generation
            or float(row["expires_at"]) <= float(row["now_epoch"])
        ):
            raise StaleWriterFence("Writer lease is missing, expired, or superseded by a newer generation")


    def get_admission_blockers(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        """Single canonical blocker predicate shared by preflight diagnostics and admission gate."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT * FROM order_intents
                    WHERE exchange=%s AND environment=%s AND account_id=%s
                      AND (state IN ('INTENT_CREATED','SUBMITTING','PARTIALLY_FILLED','UNKNOWN','RECONCILING')
                           OR (state = 'ACKNOWLEDGED' AND reduce_only = FALSE)
                           OR (reduce_only=FALSE
                               AND CAST(filled_quantity AS NUMERIC) > 0
                               AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED','FLAT_UNEXPLAINED')
                                    OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                                    OR (protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') AND CAST(required_protection_quantity AS NUMERIC) <> 0))))
                    ORDER BY created_at""",
                    (str(exchange).upper(), str(environment).lower(), str(account_id)),
                )
                return [self._normalise_intent(r) for r in cur.fetchall()]

    def get_attention_set(
        self, *, exchange: str, environment: str, account_id: str
    ) -> dict[str, list[dict]]:
        """Return canonical categorized intent sets shared by admission gate and reconciler."""
        ex = str(exchange).upper()
        env = str(environment).lower()
        acct = str(account_id)
        blocking = self.get_admission_blockers(exchange=ex, environment=env, account_id=acct)
        blocking_ids = {str(r["intent_id"]) for r in blocking}

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT DISTINCT c.*
                    FROM execution_exit_links l
                    JOIN order_intents p ON p.intent_id = l.parent_intent_id
                    JOIN order_intents c ON c.intent_id = l.exit_intent_id
                    WHERE p.exchange = %s AND p.environment = %s AND p.account_id = %s
                      AND c.state NOT IN ('FILLED', 'CANCELLED', 'REJECTED')
                    ORDER BY c.created_at""",
                    (ex, env, acct),
                )
                child_rows = [self._normalise_intent(r) for r in cur.fetchall()]

                cur.execute(
                    """SELECT * FROM order_intents
                    WHERE exchange = %s AND environment = %s AND account_id = %s
                      AND reduce_only = FALSE
                      AND CAST(filled_quantity AS NUMERIC) > 0
                      AND protection_state = 'UNVERIFIED_FLAT'
                    ORDER BY created_at""",
                    (ex, env, acct),
                )
                unverified_flat = [self._normalise_intent(r) for r in cur.fetchall()]

                cur.execute(
                    """SELECT * FROM order_intents
                    WHERE exchange = %s AND environment = %s AND account_id = %s
                      AND reduce_only = FALSE
                      AND CAST(filled_quantity AS NUMERIC) > 0
                      AND protection_state = 'FLAT_UNEXPLAINED'
                    ORDER BY created_at""",
                    (ex, env, acct),
                )
                flat_unexplained = [self._normalise_intent(r) for r in cur.fetchall()]

        all_visit: dict[str, dict] = {}
        for row in child_rows + blocking + unverified_flat:
            all_visit[str(row["intent_id"])] = row
        for b_id in blocking_ids:
            if b_id not in all_visit:
                for b_row in blocking:
                    if str(b_row["intent_id"]) == b_id:
                        all_visit[b_id] = b_row

        return {
            "BLOCKING": blocking,
            "NEEDS_CHILD_RESOLUTION": child_rows,
            "NEEDS_FLAT_VERIFICATION": unverified_flat,
            "NEEDS_OPERATOR": flat_unexplained,
            "RECONCILER_VISIT_SET": list(all_visit.values()),
        }

    def create_intent(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        client_order_id: str,
        instrument_id: str,
        side: str,
        quantity: Any,
        settlement_currency: str,
        reduce_only: bool = False,
        payload: Optional[Mapping[str, Any]] = None,
        enforce_unresolved_gate: bool = False,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        values = {
            "exchange": str(exchange).upper(),
            "environment": str(environment).lower(),
            "account_id": str(account_id),
            "client_order_id": str(client_order_id),
            "instrument_id": str(instrument_id),
            "side": str(side).upper(),
            "quantity": str(_decimal(quantity, "quantity")),
            "settlement_currency": str(settlement_currency).upper(),
            "reduce_only": bool(reduce_only),
        }
        if values["side"] not in {"BUY", "SELL"} or _decimal(values["quantity"], "quantity") <= 0:
            raise ValueError("Intent side or quantity is invalid")
        required = ("exchange", "environment", "account_id", "client_order_id", "instrument_id", "settlement_currency")
        if not all(values[key] for key in required):
            raise ValueError("Intent identity fields must be non-empty")
        identity = ("exchange", "environment", "account_id", "client_order_id")
        intent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "|".join(values[key] for key in identity)))
        payload_json = self._json(payload)
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                if enforce_unresolved_gate and not values["reduce_only"]:
                    # Serialize entry admissions for this account across PostgreSQL clients.
                    gate_key = "|".join(values[key] for key in ("exchange", "environment", "account_id"))
                    cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (gate_key,))
                    cur.execute(
                        "SELECT intent_id FROM order_intents WHERE exchange=%s AND environment=%s AND account_id=%s AND client_order_id=%s",
                        tuple(values[key] for key in ("exchange", "environment", "account_id", "client_order_id")),
                    )
                    existing_for_key = cur.fetchone()
                    if existing_for_key is None:
                        cur.execute(
                            """SELECT intent_id FROM order_intents
                            WHERE exchange=%s AND environment=%s AND account_id=%s
                              AND (state IN ('INTENT_CREATED','SUBMITTING','PARTIALLY_FILLED','UNKNOWN','RECONCILING')
                                   OR (state = 'ACKNOWLEDGED' AND reduce_only = FALSE)
                                   OR (reduce_only=FALSE
                                       AND CAST(filled_quantity AS NUMERIC) > 0
                                       AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED','FLAT_UNEXPLAINED')
                                            OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                                            OR (protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') AND CAST(required_protection_quantity AS NUMERIC) <> 0))))
                            ORDER BY created_at LIMIT 1""",
                            (values["exchange"], values["environment"], values["account_id"]),
                        )
                        unresolved = cur.fetchone()
                        if unresolved is not None:
                            raise UnresolvedExecutionState(
                                "New entry blocked by unresolved order/position intent " + str(unresolved["intent_id"])
                            )
                cur.execute(
                    """INSERT INTO order_intents
                    (intent_id,exchange,environment,account_id,client_order_id,
                     instrument_id,side,quantity,settlement_currency,reduce_only,
                     state,payload_json,created_at,updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (exchange,environment,account_id,client_order_id) DO NOTHING
                    RETURNING intent_id""",
                    (intent_id, values["exchange"], values["environment"], values["account_id"],
                     values["client_order_id"], values["instrument_id"], values["side"],
                     values["quantity"], values["settlement_currency"], values["reduce_only"],
                     OrderState.INTENT_CREATED.value, payload_json, now, now),
                )
                inserted = cur.fetchone() is not None
                cur.execute(
                    """SELECT * FROM order_intents
                    WHERE exchange=%s AND environment=%s AND account_id=%s AND client_order_id=%s
                    FOR UPDATE""",
                    tuple(values[key] for key in identity),
                )
                row = cur.fetchone()
                if row is None:
                    raise ReliabilityError("PostgreSQL intent insert could not be read back")
                for key in ("instrument_id", "side", "quantity", "settlement_currency", "reduce_only"):
                    if row[key] != values[key]:
                        raise IdempotencyConflict(f"Client order id reused with different {key}")
                if inserted:
                    cur.execute(
                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                        (intent_id, OrderState.INTENT_CREATED.value, "INTENT_CREATED", payload_json, now),
                    )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def get_intent(self, intent_id: str) -> dict:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM order_intents WHERE intent_id=%s", (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                return self._normalise_intent(row)

    def transition(
        self,
        intent_id: str,
        new_state: OrderState,
        *,
        event_type: Optional[str] = None,
        exchange_order_id: Optional[str] = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        if not isinstance(new_state, OrderState):
            new_state = OrderState(str(new_state))
        now = time.time()
        payload_json = self._json(payload)
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("SELECT state FROM order_intents WHERE intent_id=%s FOR UPDATE", (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                current = OrderState(row["state"])
                if new_state != current:
                    if new_state not in _ALLOWED_TRANSITIONS[current]:
                        raise InvalidTransition(f"{current.value} -> {new_state.value} is not allowed")
                    cur.execute(
                        """UPDATE order_intents SET state=%s,
                        exchange_order_id=COALESCE(%s,exchange_order_id), updated_at=%s
                        WHERE intent_id=%s""",
                        (new_state.value, exchange_order_id, now, str(intent_id)),
                    )
                    cur.execute(
                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                        (str(intent_id), new_state.value, event_type or new_state.value, payload_json, now),
                    )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def record_fill(
        self,
        intent_id: str,
        *,
        cumulative_filled_quantity: Any,
        average_fill_price: Any,
        exchange_order_id: Optional[str] = None,
        fee: Optional[Any] = None,
        fee_currency: Optional[str] = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        filled = _decimal(cumulative_filled_quantity, "cumulative_filled_quantity")
        price = _decimal(average_fill_price, "average_fill_price")
        if filled < 0 or (filled > 0 and price <= 0):
            raise ValueError("Invalid fill quantity or price")
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE", (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                requested = Decimal(row["quantity"])
                previous = Decimal(row["filled_quantity"])
                state = OrderState(row["state"])
                if filled < previous or filled > requested:
                    raise ValueError("Cumulative filled quantity must be monotonic and <= requested quantity")
                allowed_current = {
                    OrderState.SUBMITTING, OrderState.ACKNOWLEDGED,
                    OrderState.PARTIALLY_FILLED, OrderState.UNKNOWN,
                    OrderState.RECONCILING,
                }
                if state not in allowed_current:
                    raise InvalidTransition(f"Cannot record a fill while order state is {state.value}")
                if filled <= 0:
                    raise ValueError("A fill event must have positive cumulative filled quantity")
                new_state = OrderState.FILLED if filled == requested else OrderState.PARTIALLY_FILLED
                if new_state not in _ALLOWED_TRANSITIONS[state] and new_state != state:
                    raise InvalidTransition(f"{state.value} -> {new_state.value} is not allowed")
                if new_state == state and filled == previous:
                    self._assert_writer_fence(cur, writer_fence)
                    return self._normalise_intent(row)
                merged = dict(payload or {})
                if fee is not None:
                    if not str(fee_currency or "").strip():
                        raise ValueError("fee_currency is required when a fee is recorded")
                    merged["fee"] = str(_decimal(fee, "fee"))
                    merged["fee_currency"] = str(fee_currency).upper()
                exited_qty = Decimal("0")
                if not bool(row["reduce_only"]):
                    cur.execute(
                        "SELECT COALESCE(SUM(CAST(applied_filled_quantity AS NUMERIC)), 0) AS exited "
                        "FROM execution_exit_links WHERE parent_intent_id=%s",
                        (str(intent_id),),
                    )
                    ex_row = cur.fetchone()
                    exited_qty = Decimal(str((ex_row["exited"] if ex_row else None) or "0"))
                rem_required = max(Decimal("0"), filled - exited_qty)
                next_prot_state = "UNVERIFIED_FLAT" if rem_required == 0 else "REQUIRED"
                cur.execute(
                    """UPDATE order_intents SET state=%s,
                    exchange_order_id=COALESCE(%s,exchange_order_id), filled_quantity=%s,
                    average_fill_price=%s,
                    required_protection_quantity=CASE WHEN reduce_only=FALSE THEN %s ELSE required_protection_quantity END,
                    protection_state=CASE WHEN reduce_only=FALSE THEN %s ELSE protection_state END, updated_at=%s
                    WHERE intent_id=%s""",
                    (new_state.value, exchange_order_id, str(filled), str(price), str(rem_required), next_prot_state, now, str(intent_id)),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), new_state.value, "FILL_UPDATE", self._json(merged), now),
                )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def mark_protected(
        self,
        intent_id: str,
        protected_quantity: Any,
        *,
        required_quantity: Any = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        protected = _decimal(protected_quantity, "protected_quantity")
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("SELECT filled_quantity,state,required_protection_quantity,reduce_only FROM order_intents WHERE intent_id=%s FOR UPDATE", (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                filled = Decimal(row["filled_quantity"])
                required = Decimal(row["required_protection_quantity"] or "0") if required_quantity is None else _decimal(required_quantity, "required_quantity")
                if bool(row["reduce_only"]) or filled <= 0 or required <= 0 or required > filled or protected < required:
                    raise ProtectionInvariantError(
                        f"Protective quantity {protected} does not cover remaining required quantity {required} (gross fill {filled})"
                    )
                if OrderState(row["state"]) not in {
                    OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELLED
                }:
                    raise InvalidTransition("Protection cannot be confirmed before an exchange fill")
                cur.execute(
                    "UPDATE order_intents SET protected_quantity=%s, required_protection_quantity=%s, protection_state='PROTECTED', updated_at=%s WHERE intent_id=%s",
                    (str(protected), str(required), now, str(intent_id)),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), row["state"], "PROTECTION_VERIFIED", self._json(payload), now),
                )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def mark_unprotected(
        self, intent_id: str, *, payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("SELECT filled_quantity FROM order_intents WHERE intent_id=%s FOR UPDATE", (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                if Decimal(row["filled_quantity"]) <= 0:
                    raise ProtectionInvariantError("No confirmed filled quantity to protect")
                cur.execute(
                    "UPDATE order_intents SET protection_state='UNPROTECTED', updated_at=%s WHERE intent_id=%s",
                    (now, str(intent_id)),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), "UNPROTECTED", "PROTECTION_FAILURE", self._json(payload), now),
                )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def unresolved_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        query = """SELECT * FROM order_intents
            WHERE exchange=%s AND environment=%s AND account_id=%s
              AND ((reduce_only=FALSE AND state IN ('INTENT_CREATED','SUBMITTING','ACKNOWLEDGED','PARTIALLY_FILLED','UNKNOWN','RECONCILING'))
                   OR (reduce_only=TRUE AND state IN ('INTENT_CREATED','SUBMITTING','UNKNOWN','RECONCILING'))
                   OR (reduce_only=FALSE AND CAST(filled_quantity AS NUMERIC) > 0
                       AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED')
                            OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                            OR (protection_state='FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0))))
            ORDER BY created_at"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (str(exchange).upper(), str(environment).lower(), str(account_id)))
                return [self._normalise_intent(row) for row in cur.fetchall()]

    def has_unresolved_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> bool:
        return bool(self.unresolved_intents(
            exchange=exchange, environment=environment, account_id=account_id
        ))

    def pending_reconciliation(
        self, *, exchange: Optional[str] = None, environment: Optional[str] = None
    ) -> list[dict]:
        where = ["state IN ('UNKNOWN','RECONCILING')"]
        params: list[Any] = []
        if exchange:
            where.append("exchange=%s")
            params.append(str(exchange).upper())
        if environment:
            where.append("environment=%s")
            params.append(str(environment).lower())
        query = "SELECT * FROM order_intents WHERE " + " AND ".join(where) + " ORDER BY created_at"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, tuple(params))
                rows = cur.fetchall()
                return [self._normalise_intent(row) for row in rows]

    def acquire_fenced_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> Optional[WriterFence]:
        key = str(lease_key or "").strip()
        owner = str(owner_id or "").strip()
        ttl = float(ttl_seconds)
        if not key or not owner or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("lease_key, owner_id and finite positive ttl_seconds are required")
        query = """WITH db_clock AS (
            SELECT EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
        )
        INSERT INTO run_leases(lease_key,owner_id,expires_at,updated_at,generation)
        SELECT %s,%s,db_clock.now_epoch + %s,db_clock.now_epoch,1 FROM db_clock WHERE TRUE
        ON CONFLICT (lease_key) DO UPDATE SET
            owner_id=EXCLUDED.owner_id,
            generation=CASE
                WHEN run_leases.owner_id=EXCLUDED.owner_id
                 AND run_leases.expires_at>EXCLUDED.updated_at
                THEN run_leases.generation
                ELSE run_leases.generation+1
            END,
            expires_at=EXCLUDED.expires_at,
            updated_at=EXCLUDED.updated_at
        WHERE run_leases.expires_at <= EXCLUDED.updated_at
           OR run_leases.owner_id = EXCLUDED.owner_id
        RETURNING generation"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (key, owner, ttl))
                row = cur.fetchone()
                if row is None:
                    return None
                return WriterFence(key, owner, int(row["generation"]))

    def acquire_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> bool:
        return self.acquire_fenced_run_lease(
            lease_key, owner_id, ttl_seconds=ttl_seconds
        ) is not None

    def renew_fenced_run_lease(
        self, writer_fence: WriterFence, *, ttl_seconds: float = 120.0
    ) -> bool:
        ttl = float(ttl_seconds)
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        query = """WITH db_clock AS (
            SELECT EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
        )
        UPDATE run_leases
        SET expires_at=db_clock.now_epoch + %s, updated_at=db_clock.now_epoch
        FROM db_clock
        WHERE lease_key=%s AND owner_id=%s AND generation=%s
          AND run_leases.expires_at>db_clock.now_epoch
        RETURNING run_leases.lease_key"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (ttl, writer_fence.lease_key, writer_fence.owner_id, writer_fence.generation))
                return cur.fetchone() is not None

    def renew_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> bool:
        ttl = float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        query = """WITH db_clock AS (
            SELECT EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
        )
        UPDATE run_leases
        SET expires_at=db_clock.now_epoch + %s, updated_at=db_clock.now_epoch
        FROM db_clock
        WHERE lease_key=%s AND owner_id=%s AND run_leases.expires_at>db_clock.now_epoch
        RETURNING run_leases.lease_key"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (ttl, str(lease_key), str(owner_id)))
                return cur.fetchone() is not None

    def release_fenced_run_lease(self, writer_fence: WriterFence) -> bool:
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        query = """WITH db_clock AS (
            SELECT EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
        )
        UPDATE run_leases
        SET expires_at=db_clock.now_epoch - 1.0, updated_at=db_clock.now_epoch
        FROM db_clock
        WHERE lease_key=%s AND owner_id=%s AND generation=%s
        RETURNING run_leases.lease_key"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (writer_fence.lease_key, writer_fence.owner_id, writer_fence.generation))
                return cur.fetchone() is not None

    def release_run_lease(self, lease_key: str, owner_id: str) -> bool:
        query = """WITH db_clock AS (
            SELECT EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch
        )
        UPDATE run_leases
        SET expires_at=db_clock.now_epoch - 1.0, updated_at=db_clock.now_epoch
        FROM db_clock
        WHERE lease_key=%s AND owner_id=%s
        RETURNING run_leases.lease_key"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (str(lease_key), str(owner_id)))
                return cur.fetchone() is not None

    def get_intent_by_client_order_id(self, *, exchange: str, environment: str, account_id: str, client_order_id: str) -> Optional[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM order_intents WHERE exchange=%s AND environment=%s\n                    AND account_id=%s AND client_order_id=%s', (str(exchange).upper(), str(environment).lower(), str(account_id), str(client_order_id)))
                row = cur.fetchone()
                return self._normalise_intent(row) if row is not None else None

    def get_intent_by_exchange_order_id(self, exchange_order_id: str) -> Optional[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM order_intents WHERE exchange_order_id=%s ORDER BY updated_at DESC LIMIT 1', (str(exchange_order_id),))
                row = cur.fetchone()
                return self._normalise_intent(row) if row is not None else None

    def claim_submission(self, intent_id: str, *, writer_fence: Optional[WriterFence]=None) -> bool:
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('UPDATE order_intents SET state=%s,updated_at=%s WHERE intent_id=%s AND state=%s RETURNING intent_id', (OrderState.SUBMITTING.value, now, str(intent_id), OrderState.INTENT_CREATED.value))
                row = cur.fetchone()
                if row is None:
                    return False
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(intent_id), OrderState.SUBMITTING.value, 'SUBMISSION_CLAIMED', '{}', now))
                self._assert_writer_fence(cur, writer_fence)
                return True

    def link_protection_order(self, parent_intent_id: str, protective_intent_id: str, *, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> None:
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('SELECT instrument_id,reduce_only FROM order_intents WHERE intent_id=%s', (str(parent_intent_id),))
                parent = cur.fetchone()
                cur.execute('SELECT instrument_id,reduce_only FROM order_intents WHERE intent_id=%s', (str(protective_intent_id),))
                protective = cur.fetchone()
                if parent is None or protective is None:
                    raise KeyError('parent or protective intent missing')
                if not protective['reduce_only'] or parent['instrument_id'] != protective['instrument_id']:
                    raise ReliabilityError('Protective link must reference a same-instrument reduce-only order')
                cur.execute('INSERT INTO execution_protection_links\n                    (parent_intent_id,protective_intent_id,active,payload_json,created_at,updated_at)\n                    VALUES(%s,%s,TRUE,%s,%s,%s)\n                    ON CONFLICT(parent_intent_id,protective_intent_id) DO UPDATE SET\n                    active=TRUE,payload_json=EXCLUDED.payload_json,updated_at=EXCLUDED.updated_at', (str(parent_intent_id), str(protective_intent_id), self._json(payload), now, now))
                self._assert_writer_fence(cur, writer_fence)

    def active_protection_parent_ids(
        self,
        protective_intent_id: Optional[str] = None,
        *,
        exchange: Optional[str] = None,
        environment: Optional[str] = None,
        account_id: Optional[str] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> list[str]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                if protective_intent_id is not None:
                    cur.execute(
                        'SELECT DISTINCT parent_intent_id FROM execution_protection_links WHERE active=TRUE AND protective_intent_id=%s',
                        (str(protective_intent_id),),
                    )
                elif exchange and environment and account_id:
                    cur.execute(
                        'SELECT DISTINCT l.parent_intent_id FROM execution_protection_links l '
                        'JOIN order_intents p ON p.intent_id = l.parent_intent_id '
                        'WHERE l.active=TRUE AND p.exchange=%s AND p.environment=%s AND p.account_id=%s',
                        (str(exchange).upper(), str(environment).lower(), str(account_id)),
                    )
                else:
                    cur.execute('SELECT DISTINCT parent_intent_id FROM execution_protection_links WHERE active=TRUE')
                return [str(row['parent_intent_id']) for row in cur.fetchall()]

    def deactivate_protection_links(
        self,
        protective_intent_id: Optional[str] = None,
        *,
        parent_intent_id: Optional[str] = None,
        exchange: Optional[str] = None,
        environment: Optional[str] = None,
        account_id: Optional[str] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> int:
        if protective_intent_id is None and parent_intent_id is None and not (exchange and environment and account_id):
            raise ValueError(
                'deactivate_protection_links requires protective_intent_id, parent_intent_id, '
                'or (exchange, environment, account_id) scope'
            )
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                if protective_intent_id is not None:
                    cur.execute(
                        'UPDATE execution_protection_links SET active=FALSE,updated_at=EXTRACT(EPOCH FROM clock_timestamp()) '
                        'WHERE active=TRUE AND protective_intent_id=%s',
                        (str(protective_intent_id),),
                    )
                elif parent_intent_id is not None:
                    cur.execute(
                        'UPDATE execution_protection_links SET active=FALSE,updated_at=EXTRACT(EPOCH FROM clock_timestamp()) '
                        'WHERE active=TRUE AND parent_intent_id=%s',
                        (str(parent_intent_id),),
                    )
                else:
                    cur.execute(
                        'UPDATE execution_protection_links SET active=FALSE,updated_at=EXTRACT(EPOCH FROM clock_timestamp()) '
                        'WHERE active=TRUE AND parent_intent_id IN ('
                        'SELECT intent_id FROM order_intents WHERE exchange=%s AND environment=%s AND account_id=%s)',
                        (str(exchange).upper(), str(environment).lower(), str(account_id)),
                    )
                self._assert_writer_fence(cur, writer_fence)
                return int(cur.rowcount)

    def begin_mutation(self, *, mutation_id: str, exchange: str, environment: str, account_id: str, operation: str, resource_id: str, request_hash: str, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                mut_lock_key = 'execution_mutations|' + '|'.join((str(exchange).upper(), str(environment).lower(), str(account_id)))
                cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', (mut_lock_key,))
                cur.execute("SELECT mutation_id,state,operation,resource_id FROM execution_mutations\n                    WHERE exchange=%s AND environment=%s AND account_id=%s\n                      AND state IN ('SUBMITTING','UNKNOWN')\n                    ORDER BY created_at LIMIT 1 FOR UPDATE", (str(exchange).upper(), str(environment).lower(), str(account_id)))
                unresolved = cur.fetchone()
                if unresolved is not None:
                    raise UnresolvedExecutionState('Prior exchange control mutation remains unresolved: ' + str(unresolved['mutation_id']) + ' (' + str(unresolved['state']) + ')')
                cur.execute("INSERT INTO execution_mutations\n                    (mutation_id,exchange,environment,account_id,operation,resource_id,request_hash,\n                     payload_json,state,created_at,updated_at)\n                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s,'SUBMITTING',%s,%s)", (str(mutation_id), str(exchange).upper(), str(environment).lower(), str(account_id), str(operation), str(resource_id), str(request_hash), self._json(payload), now, now))
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(mutation_id), 'SUBMISSION_STARTED', 'SUBMITTING', self._json(payload), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_mutation(mutation_id)

    def finish_mutation(self, mutation_id: str, *, state: str, response_id: Optional[str]=None, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        state = str(state).upper()
        if state not in {'ACKNOWLEDGED', 'REJECTED', 'UNKNOWN'}:
            raise ValueError('Invalid execution mutation terminal state')
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("UPDATE execution_mutations SET state=%s,response_id=%s,payload_json=%s,updated_at=%s\n                    WHERE mutation_id=%s AND state='SUBMITTING' RETURNING mutation_id", (state, response_id, self._json(payload), now, str(mutation_id)))
                if cur.fetchone() is None:
                    raise ReliabilityError('Execution mutation missing or no longer submitting')
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(mutation_id), 'EXCHANGE_RESPONSE_RECORDED', state, self._json(payload), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_mutation(mutation_id)

    def get_mutation(self, mutation_id: str) -> dict:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM execution_mutations WHERE mutation_id=%s', (str(mutation_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(mutation_id)
                result = dict(row)
                result['payload'] = json.loads(result.pop('payload_json'))
                return result

    def resolve_mutation(self, mutation_id: str, *, state: str, evidence: Mapping[str, Any], resolved_by: str, writer_fence: Optional[WriterFence]=None) -> dict:
        state = str(state).upper()
        if state not in {'ACKNOWLEDGED', 'REJECTED'}:
            raise ValueError('A reconciled mutation must resolve to ACKNOWLEDGED or REJECTED')
        if not isinstance(evidence, Mapping) or evidence.get('verified') is not True:
            raise ValueError('Read-only reconciliation evidence must explicitly set verified=True')
        required = ('verification_method', 'observed_status', 'observed_at', 'resource_id')
        if any((not str(evidence.get(key) or '').strip() for key in required)):
            raise ValueError('Reconciliation evidence requires method, status, timestamp and resource identity')
        operator = str(resolved_by or '').strip()
        if not operator:
            raise ValueError('resolved_by operator identity is required')
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('SELECT * FROM execution_mutations WHERE mutation_id=%s FOR UPDATE', (str(mutation_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(mutation_id)
                if row['state'] != 'UNKNOWN':
                    raise ReliabilityError('Only UNKNOWN control mutations require explicit reconciliation')
                if str(evidence.get('resource_id')) != str(row['resource_id']):
                    raise ReliabilityError('Reconciliation evidence resource does not match the mutation')
                payload = json.loads(row['payload_json'])
                payload['reconciliation'] = dict(evidence)
                payload['reconciled_by'] = operator
                cur.execute("UPDATE execution_mutations SET state=%s,payload_json=%s,updated_at=%s WHERE mutation_id=%s AND state='UNKNOWN'", (state, self._json(payload), now, str(mutation_id)))
                if cur.rowcount != 1:
                    raise ReliabilityError('Control mutation reconciliation lost its state race')
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(mutation_id), 'READ_ONLY_RECONCILIATION_CONFIRMED', state, self._json({'reconciliation': dict(evidence), 'resolved_by': operator}), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_mutation(mutation_id)

    def mutation_events(self, mutation_id: str) -> list[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM execution_mutation_events WHERE mutation_id=%s ORDER BY event_id', (str(mutation_id),))
                rows = cur.fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def unresolved_mutations(self, *, exchange: Optional[str]=None, environment: Optional[str]=None, account_id: Optional[str]=None) -> list[dict]:
        clauses = ["state IN ('SUBMITTING','UNKNOWN')"]
        params = []
        for column, value, normalizer in (('exchange', exchange, str.upper), ('environment', environment, str.lower), ('account_id', account_id, str)):
            if value is not None:
                clauses.append(f'{column}=%s')
                params.append(normalizer(str(value)))
        sql = 'SELECT * FROM execution_mutations WHERE ' + ' AND '.join(clauses) + ' ORDER BY created_at'
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def account_intents(self, *, exchange: str, environment: str, account_id: str) -> list[dict]:
        """Return every durable order intent for an account, including terminal rows."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM order_intents\n                    WHERE exchange=%s AND environment=%s AND account_id=%s\n                    ORDER BY created_at,intent_id', (str(exchange).upper(), str(environment).lower(), str(account_id)))
                return [self._normalise_intent(row) for row in cur.fetchall()]

    def find_parent_intents_for_instrument(self, *, exchange: str, environment: str, account_id: str, instrument_id: str, side: Optional[str]=None) -> list[dict]:
        clauses = ['exchange=%s', 'environment=%s', 'account_id=%s', 'instrument_id=%s', 'reduce_only=FALSE', 'CAST(filled_quantity AS NUMERIC)>0', "protection_state!='FLAT_VERIFIED'", 'CAST(required_protection_quantity AS NUMERIC)>0']
        params: list[Any] = [str(exchange).upper(), str(environment).lower(), str(account_id), str(instrument_id)]
        if side:
            clauses.append('side=%s')
            params.append(str(side).upper())
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM order_intents WHERE ' + ' AND '.join(clauses) + ' ORDER BY created_at', tuple(params))
                return [self._normalise_intent(row) for row in cur.fetchall()]

    def link_exit_order(self, parent_intent_id: str, exit_intent_id: str, *, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(parent_intent_id),))
                parent = cur.fetchone()
                cur.execute('SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(exit_intent_id),))
                child = cur.fetchone()
                if parent is None or child is None:
                    raise KeyError('parent or exit intent missing')
                if bool(parent['reduce_only']) or not bool(child['reduce_only']):
                    raise ReliabilityError('Exit link must connect a non-reduce-only parent to a reduce-only child')
                for key in ('exchange', 'environment', 'account_id', 'instrument_id'):
                    if str(parent[key]) != str(child[key]):
                        raise ReliabilityError(f'Exit link {key} mismatch')
                if str(parent['side']).upper() == str(child['side']).upper():
                    raise ReliabilityError('Exit order side must oppose its parent entry side')
                if Decimal(parent['filled_quantity']) <= 0:
                    raise ProtectionInvariantError('Exit link requires a confirmed parent fill')
                cur.execute('SELECT parent_intent_id FROM execution_exit_links WHERE exit_intent_id=%s FOR UPDATE', (str(exit_intent_id),))
                existing = cur.fetchone()
                if existing and str(existing['parent_intent_id']) != str(parent_intent_id):
                    raise IdempotencyConflict('Exit intent is already linked to another parent')
                cur.execute("INSERT INTO execution_exit_links\n                    (parent_intent_id,exit_intent_id,applied_filled_quantity,payload_json,created_at,updated_at)\n                    VALUES(%s,%s,'0',%s,%s,%s)\n                    ON CONFLICT(parent_intent_id,exit_intent_id) DO NOTHING", (str(parent_intent_id), str(exit_intent_id), self._json(payload), now, now))
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(exit_intent_id), child['state'], 'EXIT_ORDER_LINKED', self._json({'parent_intent_id': str(parent_intent_id), **dict(payload or {})}), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_exit_link(exit_intent_id)

    def get_exit_link(self, exit_intent_id: str) -> Optional[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM execution_exit_links WHERE exit_intent_id=%s', (str(exit_intent_id),))
                row = cur.fetchone()
                return dict(row) if row else None

    def apply_exit_fill(self, exit_intent_id: str, cumulative_filled_quantity: Any, *, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> Optional[dict]:
        cumulative = _decimal(cumulative_filled_quantity, 'cumulative_exit_fill')
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('SELECT * FROM execution_exit_links WHERE exit_intent_id=%s FOR UPDATE', (str(exit_intent_id),))
                link = cur.fetchone()
                if link is None:
                    cur.execute(
                        'SELECT * FROM execution_protection_links WHERE protective_intent_id=%s AND active=TRUE FOR UPDATE',
                        (str(exit_intent_id),),
                    )
                    prot_link = cur.fetchone()
                    if prot_link is None:
                        return None
                    cur.execute('SELECT filled_quantity FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(exit_intent_id),))
                    child = cur.fetchone()
                    cur.execute('SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(prot_link['parent_intent_id']),))
                    parent = cur.fetchone()
                    if child is None or parent is None:
                        raise ReliabilityError('Protective stop allocation references a missing durable intent')
                    if cumulative > Decimal(child['filled_quantity']):
                        raise ProtectionInvariantError('Allocated protective fill exceeds durable stop fill')
                    raw_pm = prot_link.get('payload_json') or '{}'
                    p_meta = json.loads(raw_pm) if isinstance(raw_pm, str) else dict(raw_pm)
                    applied = Decimal(str(p_meta.get('applied_filled_quantity', '0')))
                    if cumulative < applied:
                        raise ProtectionInvariantError('Cumulative protective stop fill regressed')
                    delta = cumulative - applied
                    if delta == 0:
                        return dict(parent)
                    required = Decimal(parent['required_protection_quantity'])
                    if required <= 0 or delta > required:
                        raise ProtectionInvariantError('Protective stop fill exceeds remaining parent exposure')
                    remaining = required - delta
                    next_state = 'UNVERIFIED_FLAT' if remaining == 0 else 'PROTECTED'
                    next_active = False if remaining == 0 else True
                    p_meta['applied_filled_quantity'] = str(cumulative)
                    cur.execute(
                        'UPDATE execution_protection_links SET active=%s, payload_json=%s, updated_at=%s WHERE parent_intent_id=%s AND protective_intent_id=%s',
                        (next_active, json.dumps(p_meta), now, str(prot_link['parent_intent_id']), str(exit_intent_id)),
                    )
                    cur.execute(
                        'UPDATE order_intents SET required_protection_quantity=%s, protection_state=%s, updated_at=%s WHERE intent_id=%s',
                        (str(remaining), next_state, now, str(prot_link['parent_intent_id'])),
                    )
                    ev_payload = dict(payload or {})
                    ev_payload.update({
                        'protective_intent_id': str(exit_intent_id),
                        'fill_delta': str(delta),
                        'cumulative_protective_fill': str(cumulative),
                        'remaining_protection_quantity': str(remaining),
                        'protection_state': next_state,
                    })
                    cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(prot_link['parent_intent_id']), parent['state'], 'PROTECTIVE_STOP_FILL_APPLIED', json.dumps(ev_payload), now))
                    cur.execute('SELECT * FROM order_intents WHERE intent_id=%s', (str(prot_link['parent_intent_id']),))
                    updated_parent = cur.fetchone()
                    self._assert_writer_fence(cur, writer_fence)
                    return dict(updated_parent)
                cur.execute('SELECT filled_quantity FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(exit_intent_id),))
                child = cur.fetchone()
                cur.execute('SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(link['parent_intent_id']),))
                parent = cur.fetchone()
                if child is None or parent is None:
                    raise ReliabilityError('Exit allocation references a missing durable intent')
                if cumulative > Decimal(child['filled_quantity']):
                    raise ProtectionInvariantError('Allocated exit fill exceeds the durable child fill')
                applied = Decimal(link['applied_filled_quantity'])
                if cumulative < applied:
                    raise ProtectionInvariantError('Cumulative exit fill regressed')
                delta = cumulative - applied
                if delta == 0:
                    return self._normalise_intent(parent)
                required = Decimal(parent['required_protection_quantity'])
                if required <= 0 or delta > required:
                    raise ProtectionInvariantError('Exit fill exceeds remaining parent exposure')
                remaining = required - delta
                next_state = 'UNVERIFIED_FLAT' if remaining == 0 else 'REQUIRED'
                cur.execute('UPDATE execution_exit_links SET applied_filled_quantity=%s,updated_at=%s\n                    WHERE exit_intent_id=%s', (str(cumulative), now, str(exit_intent_id)))
                cur.execute("UPDATE order_intents SET required_protection_quantity=%s,\n                    protected_quantity='0',protection_state=%s,updated_at=%s WHERE intent_id=%s", (str(remaining), next_state, now, str(link['parent_intent_id'])))
                event_payload = {'exit_intent_id': str(exit_intent_id), 'cumulative_exit_fill': str(cumulative), 'incremental_exit_fill': str(delta), 'remaining_required_protection_quantity': str(remaining), **dict(payload or {})}
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(link['parent_intent_id']), parent['state'], 'EXIT_FILL_APPLIED', self._json(event_payload), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(str(link['parent_intent_id']))

    def record_fill_details(
        self, intent_id: str, trades: list[Mapping[str, Any]], *,
        complete_snapshot: bool = True, writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Persist order-scoped trade IDs and native-currency fees exactly once."""
        if not isinstance(trades, list) or not trades:
            raise ValueError("A non-empty trade detail list is required")
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute("SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE", (str(intent_id),))
                intent = cur.fetchone()
                if intent is None:
                    raise KeyError(intent_id)
                order_id = str(intent["exchange_order_id"] or "")
                instrument = str(intent["instrument_id"] or "")
                side = str(intent["side"] or "").upper()
                if not order_id or Decimal(intent["filled_quantity"]) <= 0:
                    raise ProtectionInvariantError("Fill details require an acknowledged order with a durable fill")
                cur.execute(
                    "SELECT payload_json FROM order_events WHERE intent_id=%s AND event_type='FILL_TRADE_DETAILS' ORDER BY event_id",
                    (str(intent_id),),
                )
                prior_rows = cur.fetchall()
                by_id: dict[str, dict[str, Any]] = {}
                for prior in prior_rows:
                    payload = json.loads(prior["payload_json"] or "{}")
                    for item in payload.get("new_trades", []):
                        tid = str(item.get("trade_id") or "")
                        if tid:
                            by_id[tid] = dict(item)
                incoming: dict[str, dict[str, Any]] = {}
                for raw in trades:
                    if not isinstance(raw, Mapping):
                        raise ValueError("Trade detail is not a mapping")
                    item = dict(raw)
                    tid = str(item.get("trade_id") or "").strip()
                    if not tid or str(item.get("order_id") or "") != order_id or str(item.get("instrument_id") or "") != instrument or str(item.get("side") or "").upper() != side:
                        raise ProtectionInvariantError("Trade detail identity differs from its durable order")
                    amount = _decimal(item.get("amount"), "trade_amount")
                    price = _decimal(item.get("price"), "trade_price")
                    item["trade_id"] = tid
                    item["amount"] = str(amount)
                    item["price"] = str(price)
                    if item.get("fee") is None or not str(item.get("fee_currency") or "").strip():
                        raise ValueError("Complete trade detail requires fee and native fee currency")
                    fee = parse_signed_fee(item.get("fee"))
                    currency = str(item.get("fee_currency") or "").strip().upper()
                    item["fee"] = str(fee)
                    item["fee_currency"] = currency
                    previous = incoming.get(tid) or by_id.get(tid)
                    if previous is not None and previous != item:
                        raise IdempotencyConflict("A previously recorded exchange trade ID changed its values")
                    incoming[tid] = item
                new_rows = [item for tid, item in incoming.items() if tid not in by_id]
                all_rows = list(by_id.values()) + new_rows
                total_qty = sum((_decimal(item["amount"], "trade_amount") for item in all_rows), Decimal("0"))
                filled_qty = Decimal(intent["filled_quantity"])
                if total_qty > filled_qty:
                    raise ProtectionInvariantError("Recorded trade details exceed durable cumulative fill")
                if complete_snapshot and total_qty != filled_qty:
                    raise ProtectionInvariantError("Complete trade detail snapshot does not equal durable cumulative fill")
                fee_totals: dict[str, Decimal] = {}
                total_value = Decimal("0")
                for item in all_rows:
                    qty = _decimal(item["amount"], "trade_amount")
                    total_value += qty * _decimal(item["price"], "trade_price")
                    if item.get("fee") is not None:
                        currency = str(item["fee_currency"]).upper()
                        fee_totals[currency] = fee_totals.get(currency, Decimal("0")) + parse_signed_fee(item["fee"])
                weighted_average = (total_value / total_qty) if total_qty else Decimal("0")
                summary = {
                    "trade_count": len(all_rows),
                    "cumulative_filled_quantity": str(total_qty),
                    "weighted_average_price": str(weighted_average),
                    "fees_by_currency": {key: str(value) for key, value in sorted(fee_totals.items())},
                    "new_trade_count": len(new_rows),
                }
                if new_rows:
                    payload = {"new_trades": new_rows, "complete_snapshot": bool(complete_snapshot), "summary": summary}
                    cur.execute(
                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                        (str(intent_id), str(intent["state"]), "FILL_TRADE_DETAILS", self._json(payload), now),
                    )
                self._assert_writer_fence(cur, writer_fence)
                return summary

    def protected_entry_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        """Return active PROTECTED non-reduce-only entry intents with open protection requirements."""
        query = """SELECT * FROM order_intents
            WHERE exchange=%s AND environment=%s AND account_id=%s
              AND reduce_only=FALSE
              AND protection_state='PROTECTED'
              AND CAST(required_protection_quantity AS NUMERIC) > 0
            ORDER BY created_at"""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (str(exchange).upper(), str(environment).lower(), str(account_id)))
                return [dict(row) for row in cur.fetchall()]

    def active_protection_links(self, parent_intent_id: str, *, writer_fence: Optional[WriterFence]=None) -> list[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT * FROM execution_protection_links\n                    WHERE parent_intent_id=%s AND active=TRUE ORDER BY created_at', (str(parent_intent_id),))
                return [dict(row) for row in cur.fetchall()]

    def claimed_trade_and_order_ids(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        instrument_id: str,
    ) -> tuple[set[str], set[str], set[str]]:
        """Return (trade_ids, order_ids, labels) already recorded in ledger intents/events."""
        tids: set[str] = set()
        oids: set[str] = set()
        labels: set[str] = set()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT intent_id, client_order_id, exchange_order_id, payload_json "
                    "FROM order_intents WHERE exchange=%s AND environment=%s AND account_id=%s AND instrument_id=%s",
                    (str(exchange), str(environment), str(account_id), str(instrument_id)),
                )
                rows = cur.fetchall()
                iids = []
                for r in rows:
                    iids.append(str(r["intent_id"]))
                    if r["client_order_id"]:
                        labels.add(str(r["client_order_id"]))
                    if r["exchange_order_id"]:
                        oids.add(str(r["exchange_order_id"]))
                    try:
                        p = json.loads(r["payload_json"] or "{}")
                    except Exception:
                        p = {}
                    for k in ("trade_ids", "matched_trade_ids"):
                        for t in (p.get(k) or []):
                            if t:
                                tids.add(str(t))
                    if p.get("order_id"):
                        oids.add(str(p["order_id"]))
                if iids:
                    cur.execute(
                        "SELECT payload_json FROM order_events WHERE intent_id = ANY(%s)",
                        (iids,),
                    )
                    for er in cur.fetchall():
                        try:
                            p = json.loads(er["payload_json"] or "{}")
                        except Exception:
                            p = {}
                        for k in ("trade_ids", "matched_trade_ids"):
                            for t in (p.get(k) or []):
                                if t:
                                    tids.add(str(t))
                        for nt in (p.get("new_trades") or []):
                            if isinstance(nt, Mapping) and nt.get("trade_id"):
                                tids.add(str(nt["trade_id"]))
                        if p.get("order_id"):
                            oids.add(str(p["order_id"]))
        return tids, oids, labels

    def attach_exit_evidence(
        self,
        intent_id: str,
        *,
        trade_ids: list[str],
        reviewed_by: str,
        approved_for_stats: bool = False,
        note: str = "",
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Append-only audit event attaching reviewed exit trade IDs without mutating exit_price."""
        actor = str(reviewed_by or "").strip()
        if not actor:
            raise ValueError("reviewed_by is required")
        clean_tids = [str(t).strip() for t in (trade_ids or []) if str(t).strip()]
        if not clean_tids:
            raise ValueError("At least one trade_id is required")
        now = time.time()
        payload = {
            "trade_ids": clean_tids,
            "reviewed_by": actor,
            "approved_for_stats": bool(approved_for_stats),
            "note": str(note or ""),
            "attached_at_utc": now,
        }
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute(
                    "SELECT state, protection_state FROM order_intents WHERE intent_id=%s FOR UPDATE",
                    (str(intent_id),),
                )
                row = cur.fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), str(row["state"]), "EXIT_EVIDENCE_ATTACHED", self._json(payload), now),
                )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(str(intent_id))

    def mark_flat_unexplained(
        self,
        intent_id: str,
        *,
        evidence: Mapping[str, Any],
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Mark a non-terminal filled entry intent FLAT_UNEXPLAINED only with complete flat evidence."""
        if not isinstance(evidence, Mapping):
            raise ValueError("FLAT_UNEXPLAINED evidence must be a mapping")
        if (
            evidence.get("positions_snapshot_complete") is not True
            or evidence.get("open_orders_snapshot_complete") is not True
            or evidence.get("signed_position_zero") is not True
            or evidence.get("open_order_count") != 0
            or not evidence.get("snapshot_timestamps")
        ):
            raise ProtectionInvariantError(
                "FLAT_UNEXPLAINED requires complete zero-position, zero-open-orders, and timestamped evidence"
            )
        payload = dict(evidence)
        payload["exit_price"] = None
        payload["excluded_from_stats"] = True
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute(
                    "SELECT state, reduce_only, filled_quantity, protection_state FROM order_intents WHERE intent_id=%s FOR UPDATE",
                    (str(intent_id),),
                )
                row = cur.fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                if bool(row["reduce_only"]) or Decimal(str(row["filled_quantity"] or "0")) <= 0:
                    raise ProtectionInvariantError("FLAT_UNEXPLAINED applies only to filled entry intents")
                if str(row["protection_state"] or "") in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}:
                    raise ProtectionInvariantError(
                        f"Intent {intent_id} is already in terminal protection_state {row['protection_state']}"
                    )
                cur.execute(
                    "UPDATE order_intents SET protected_quantity='0', required_protection_quantity='0', "
                    "protection_state='FLAT_UNEXPLAINED', updated_at=%s WHERE intent_id=%s",
                    (now, str(intent_id)),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), str(row["state"]), "POSITION_FLAT_UNEXPLAINED", self._json(payload), now),
                )
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(str(intent_id))

    def resolve_flat_unexplained(
        self,
        intent_id: str,
        *,
        exit_price: Any,
        resolved_by: str,
        fee: Any = "0",
        fee_currency: str = "USDC",
        evidence: Optional[Mapping[str, Any]] = None,
        excluded_from_stats: bool = False,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Operator backfill: attach verified exit evidence to a FLAT_UNEXPLAINED intent."""
        actor = str(resolved_by or "").strip()
        if not actor:
            raise ValueError("resolved_by is required")
        is_unpriced = exit_price is None or str(exit_price).strip().upper() in {"", "NONE", "UNPRICED"}
        if is_unpriced:
            if not bool(excluded_from_stats):
                raise ValueError("exit_price=None/'UNPRICED' requires excluded_from_stats=True")
            px_val: Optional[str] = None
        else:
            px = Decimal(str(exit_price))
            if not px.is_finite() or px <= 0:
                raise ValueError("exit_price must be a finite positive decimal")
            px_val = str(px)
        fee_dec = Decimal(str(fee))
        if not fee_dec.is_finite() or fee_dec < 0:
            raise ValueError("fee must be a finite non-negative decimal")
        payload = dict(evidence or {})
        payload.update({
            "exit_price": px_val,
            "price_status": "UNPRICED" if px_val is None else "PRICED",
            "fee": str(fee_dec),
            "fee_currency": str(fee_currency or "USDC").upper(),
            "resolved_by": actor,
            "excluded_from_stats": bool(excluded_from_stats),
        })
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute(
                    "SELECT state, reduce_only, protection_state FROM order_intents WHERE intent_id=%s FOR UPDATE",
                    (str(intent_id),),
                )
                row = cur.fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                if str(row["protection_state"]) != "FLAT_UNEXPLAINED":
                    raise ProtectionInvariantError(
                        f"Intent {intent_id} is {row['protection_state']}, not FLAT_UNEXPLAINED"
                    )
                cur.execute(
                    """SELECT COUNT(*) AS cnt
                    FROM execution_exit_links l
                    JOIN order_intents c ON c.intent_id = l.exit_intent_id
                    WHERE l.parent_intent_id = %s
                      AND c.state NOT IN ('FILLED', 'CANCELLED', 'REJECTED')""",
                    (str(intent_id),),
                )
                row_cnt = cur.fetchone()
                non_term = int((row_cnt["cnt"] if isinstance(row_cnt, dict) else row_cnt[0]) or 0)
                if non_term > 0:
                    raise ProtectionInvariantError("A linked exit order remains non-terminal")
                cur.execute(
                    "UPDATE order_intents SET protected_quantity='0', required_protection_quantity='0', "
                    "protection_state='FLAT_VERIFIED', updated_at=%s WHERE intent_id=%s",
                    (now, str(intent_id)),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)",
                    (str(intent_id), str(row["state"]), "POSITION_FLAT_UNEXPLAINED_RESOLVED", self._json(payload), now),
                )
                cur.execute("SELECT * FROM order_intents WHERE intent_id=%s", (str(intent_id),))
        return self.get_intent(str(intent_id))

    def mark_flat_verified(self, intent_id: str, *, evidence: Mapping[str, Any], writer_fence: Optional[WriterFence]=None) -> dict:
        if not isinstance(evidence, Mapping):
            raise ValueError('Flat verification evidence must be a mapping')
        flags = ('positions_snapshot_complete', 'open_orders_snapshot_complete', 'unresolved_order_intents_empty', 'signed_position_zero')
        if any((evidence.get(flag) is not True for flag in flags)):
            raise ProtectionInvariantError('Flat verification requires complete zero-position and order evidence')
        now = time.time()
        with self._connect() as conn:
            with conn.cursor() as cur:
                self._assert_writer_fence(cur, writer_fence)
                cur.execute('SELECT * FROM order_intents WHERE intent_id=%s FOR UPDATE', (str(intent_id),))
                row = cur.fetchone()
                if row is None:
                    raise KeyError(intent_id)
                if bool(row['reduce_only']) or Decimal(row['filled_quantity']) <= 0:
                    raise ProtectionInvariantError('Only a filled entry parent can be marked flat')
                if row['state'] not in {OrderState.FILLED.value, OrderState.CANCELLED.value, OrderState.REJECTED.value}:
                    raise ProtectionInvariantError('Parent order is not in a terminal state')
                if Decimal(row['required_protection_quantity']) != 0:
                    raise ProtectionInvariantError('Flat verification requires all entry exposure to be allocated to exits')
                if evidence.get('open_order_count') != 0 or evidence.get('unresolved_child_intents_empty') is not True:
                    raise ProtectionInvariantError('Flat verification requires zero open orders and resolved child intents')
                cur.execute('SELECT child.state FROM execution_exit_links link\n                    JOIN order_intents child ON child.intent_id=link.exit_intent_id\n                    WHERE link.parent_intent_id=%s', (str(intent_id),))
                children = cur.fetchall()
                if any((child['state'] not in {OrderState.FILLED.value, OrderState.CANCELLED.value, OrderState.REJECTED.value} for child in children)):
                    raise ProtectionInvariantError('A linked exit order remains non-terminal')
                cur.execute('SELECT 1 FROM execution_protection_links WHERE parent_intent_id=%s AND active=TRUE LIMIT 1', (str(intent_id),))
                if cur.fetchone():
                    raise ProtectionInvariantError('An active protective order link remains')
                cur.execute("UPDATE order_intents SET protected_quantity='0',\n                    required_protection_quantity='0',protection_state='FLAT_VERIFIED',updated_at=%s\n                    WHERE intent_id=%s", (now, str(intent_id)))
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(%s,%s,%s,%s,%s)', (str(intent_id), row['state'], 'POSITION_FLAT_VERIFIED', self._json(evidence), now))
                self._assert_writer_fence(cur, writer_fence)
        return self.get_intent(intent_id)

    def events(self, intent_id: str) -> list[dict]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM order_events WHERE intent_id=%s ORDER BY event_id",
                    (str(intent_id),),
                )
                return [dict(row) for row in cur.fetchall()]

    # --- Isolated Daily Risk Baseline Capture Lease & Snapshot API ---

    def acquire_fenced_risk_capture_lease(
        self,
        lease_key: str,
        owner_id: str,
        *,
        ttl_seconds: float = 180.0,
    ) -> Optional[int]:
        """Acquire or take over an expired risk-capture lease with a monotonic fencing token."""
        if not lease_key or not owner_id:
            raise ValueError("lease_key and owner_id are required")
        ttl = max(5.0, float(ttl_seconds))
        now = time.time()
        expires_at = now + ttl
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO risk_capture_leases (lease_key, owner_id, expires_at, updated_at, fencing_token)
                        VALUES (%s, %s, %s, %s, 1)
                        ON CONFLICT (lease_key) DO UPDATE
                        SET owner_id = EXCLUDED.owner_id,
                            expires_at = EXCLUDED.expires_at,
                            updated_at = EXCLUDED.updated_at,
                            fencing_token = risk_capture_leases.fencing_token + 1
                        WHERE risk_capture_leases.expires_at <= %s
                           OR risk_capture_leases.owner_id = EXCLUDED.owner_id
                        RETURNING fencing_token
                        """,
                        (lease_key, owner_id, expires_at, now, now),
                    )
                    row = cur.fetchone()
                conn.commit()
            return int(row["fencing_token"]) if row else None
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to acquire risk-capture lease ({type(exc).__name__})"
            ) from exc

    def renew_fenced_risk_capture_lease(
        self,
        lease_key: str,
        owner_id: str,
        fencing_token: int,
        *,
        ttl_seconds: float = 180.0,
    ) -> bool:
        """Renew an active fenced risk-capture lease if owner and fencing_token still match."""
        ttl = max(5.0, float(ttl_seconds))
        now = time.time()
        expires_at = now + ttl
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE risk_capture_leases
                        SET expires_at = %s, updated_at = %s
                        WHERE lease_key = %s
                          AND owner_id = %s
                          AND fencing_token = %s
                          AND expires_at > %s
                        RETURNING fencing_token
                        """,
                        (expires_at, now, lease_key, owner_id, int(fencing_token), now),
                    )
                    row = cur.fetchone()
                conn.commit()
            return bool(row)
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to renew risk-capture lease ({type(exc).__name__})"
            ) from exc

    def release_fenced_risk_capture_lease(
        self,
        lease_key: str,
        owner_id: str,
        fencing_token: int,
    ) -> bool:
        """Expire a held risk-capture lease via UPDATE (preserving monotonic fencing_token, no DELETE needed)."""
        now = time.time()
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        UPDATE risk_capture_leases
                        SET expires_at = 0.0, updated_at = %s
                        WHERE lease_key = %s
                          AND owner_id = %s
                          AND fencing_token = %s
                        RETURNING fencing_token
                        """,
                        (now, lease_key, owner_id, int(fencing_token)),
                    )
                    row = cur.fetchone()
                conn.commit()
            return bool(row)
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to release risk-capture lease ({type(exc).__name__})"
            ) from exc

    def first_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        """Return the earliest immutable account_risk_snapshots row within [start, end]."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT exchange, environment, account_id, currency, observed_at, equity, source
                        FROM account_risk_snapshots
                        WHERE exchange = %s
                          AND environment = %s
                          AND account_id = %s
                          AND currency = %s
                          AND observed_at >= %s
                          AND observed_at <= %s
                        ORDER BY observed_at ASC
                        LIMIT 1
                        """,
                        (exchange, environment, account_id, currency, float(start), float(end)),
                    )
                    row = cur.fetchone()
            return dict(row) if row else None
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to query account risk snapshots ({type(exc).__name__})"
            ) from exc

    def last_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        """Return the latest account risk snapshot in [start, end] (inclusive)."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT exchange, environment, account_id, currency, observed_at, equity, source
                        FROM account_risk_snapshots
                        WHERE exchange = %s
                          AND environment = %s
                          AND account_id = %s
                          AND currency = %s
                          AND observed_at >= %s
                          AND observed_at <= %s
                        ORDER BY observed_at DESC
                        LIMIT 1
                        """,
                        (exchange, environment, account_id, currency, float(start), float(end)),
                    )
                    row = cur.fetchone()
            return dict(row) if row else None
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to query account risk snapshots ({type(exc).__name__})"
            ) from exc

    def record_account_risk_snapshot_with_capture_lease(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        equity: str,
        observed_at: float,
        source: str,
        risk_capture_lease_key: str,
        risk_capture_lease_owner_id: str,
        risk_capture_fencing_token: int,
    ) -> dict:
        """Atomically verify the fenced risk-capture lease and insert an immutable risk snapshot."""
        now = time.time()
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT fencing_token
                        FROM risk_capture_leases
                        WHERE lease_key = %s
                          AND owner_id = %s
                          AND fencing_token = %s
                          AND expires_at > %s
                        FOR UPDATE
                        """,
                        (
                            risk_capture_lease_key,
                            risk_capture_lease_owner_id,
                            int(risk_capture_fencing_token),
                            now,
                        ),
                    )
                    if not cur.fetchone():
                        raise ReliabilityError(
                            "Risk-capture lease is inactive or fencing token is stale"
                        )

                    cur.execute(
                        """
                        INSERT INTO account_risk_snapshots
                            (exchange, environment, account_id, currency, observed_at, equity, source)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (exchange, environment, account_id, currency, observed_at)
                        DO NOTHING
                        RETURNING exchange, environment, account_id, currency, observed_at, equity, source
                        """,
                        (
                            exchange,
                            environment,
                            account_id,
                            currency,
                            float(observed_at),
                            str(equity),
                            str(source),
                        ),
                    )
                    row = cur.fetchone()
                    if not row:
                        cur.execute(
                            """
                            SELECT exchange, environment, account_id, currency, observed_at, equity, source
                            FROM account_risk_snapshots
                            WHERE exchange = %s
                              AND environment = %s
                              AND account_id = %s
                              AND currency = %s
                              AND observed_at = %s
                            """,
                            (exchange, environment, account_id, currency, float(observed_at)),
                        )
                        row = cur.fetchone()
                conn.commit()
            return dict(row)
        except ReliabilityError:
            raise
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to record account risk snapshot ({type(exc).__name__})"
            ) from exc

    def record_account_risk_snapshot(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        observed_at: float,
        equity: str,
        source: str,
    ) -> dict:
        """Persist an immutable equity snapshot using the caller's active fenced run."""
        ex = str(exchange).upper()
        env = str(environment).lower()
        acct = str(account_id)
        ccy = str(currency).upper()
        obs = float(observed_at)
        eq_str = str(_decimal(equity, "equity"))
        src = str(source or "f09_4h_cycle_snapshot").strip()
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO account_risk_snapshots
                        (exchange, environment, account_id, currency, observed_at, equity, source)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (exchange, environment, account_id, currency, observed_at)
                    DO NOTHING
                    """,
                    (ex, env, acct, ccy, obs, eq_str, src),
                )
                cur.execute(
                    """
                    SELECT exchange, environment, account_id, currency, observed_at, equity, source
                    FROM account_risk_snapshots
                    WHERE exchange = %s AND environment = %s AND account_id = %s
                      AND currency = %s AND observed_at = %s
                    """,
                    (ex, env, acct, ccy, obs),
                )
                row = cur.fetchone()
                conn.commit()
                return dict(row) if row is not None else {
                    "exchange": ex, "environment": env, "account_id": acct,
                    "currency": ccy, "observed_at": obs, "equity": eq_str, "source": src,
                }

    def record_operator_resolution(
        self,
        *,
        resolution_id: str,
        exchange: str,
        environment: str,
        account_id: str,
        target_type: str,
        target_id: str,
        action: str,
        reason_code: str,
        actor: str,
        run_id: str,
        commit_sha: str,
        evidence_hash: str,
        evidence_json: str,
        created_at: float,
    ) -> dict:
        """Append an audited operator resolution record."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO operator_resolutions (
                        resolution_id, exchange, environment, account_id,
                        target_type, target_id, action, reason_code,
                        actor, run_id, commit_sha, evidence_hash, evidence_json, created_at
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (resolution_id) DO NOTHING
                    """,
                    (
                        str(resolution_id), str(exchange).upper(), str(environment).lower(), str(account_id),
                        str(target_type), str(target_id), str(action), str(reason_code),
                        str(actor), str(run_id), str(commit_sha), str(evidence_hash),
                        str(evidence_json), float(created_at),
                    ),
                )
        return {
            "resolution_id": str(resolution_id),
            "target_type": str(target_type),
            "target_id": str(target_id),
            "action": str(action),
            "reason_code": str(reason_code),
            "evidence_hash": str(evidence_hash),
        }

    def close(self) -> None:
        """No-op close for compatibility with callers expecting a closeable ledger."""
        return None


    def get_daily_risk_halt(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        utc_day: str,
    ) -> Optional[dict]:
        """Return an active sticky UTC-day risk halt row if one exists."""
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT exchange, environment, account_id, utc_day, reason,
                               baseline_equity, current_equity, loss_fraction, observed_at
                        FROM daily_risk_halts
                        WHERE exchange = %s
                          AND environment = %s
                          AND account_id = %s
                          AND utc_day = %s
                        """,
                        (str(exchange).upper(), str(environment).lower(), str(account_id), str(utc_day)),
                    )
                    row = cur.fetchone()
            return dict(row) if row else None
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to query daily risk halt ({type(exc).__name__})"
            ) from exc

    def latch_daily_risk_halt(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        utc_day: str,
        reason: str,
        baseline_equity: Any,
        current_equity: Any,
        loss_fraction: Any,
        observed_at: float,
        lease_key: Optional[str] = None,
        owner_id: Optional[str] = None,
        generation: Optional[int] = None,
        **_extra: Any,
    ) -> dict:
        """Persist an immutable sticky UTC-day halt (INSERT-only / ON CONFLICT DO NOTHING)."""
        ex = str(exchange).upper()
        env = str(environment).lower()
        acct = str(account_id)
        day = str(utc_day)
        now = time.time()
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    if getattr(self, "require_writer_fence", False):
                        if not lease_key or not owner_id or generation is None:
                            raise ReliabilityError("Writer lease fence is required to latch daily risk halt")
                        cur.execute(
                            """
                            SELECT generation FROM run_leases
                            WHERE lease_key = %s AND owner_id = %s
                              AND generation = %s AND expires_at > %s
                            """,
                            (str(lease_key), str(owner_id), int(generation), now),
                        )
                        if cur.fetchone() is None:
                            raise ReliabilityError("Stale or missing writer lease fence for daily risk halt")
                    cur.execute(
                        """
                        INSERT INTO daily_risk_halts
                            (exchange, environment, account_id, utc_day, reason,
                             baseline_equity, current_equity, loss_fraction, observed_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (exchange, environment, account_id, utc_day) DO NOTHING
                        RETURNING exchange, environment, account_id, utc_day, reason,
                                  baseline_equity, current_equity, loss_fraction, observed_at
                        """,
                        (
                            ex, env, acct, day, str(reason),
                            str(baseline_equity), str(current_equity), str(loss_fraction), float(observed_at),
                        ),
                    )
                    row = cur.fetchone()
                    if row is None:
                        cur.execute(
                            """
                            SELECT exchange, environment, account_id, utc_day, reason,
                                   baseline_equity, current_equity, loss_fraction, observed_at
                            FROM daily_risk_halts
                            WHERE exchange = %s AND environment = %s
                              AND account_id = %s AND utc_day = %s
                            """,
                            (ex, env, acct, day),
                        )
                        row = cur.fetchone()
                conn.commit()
            if row is None:
                raise ReliabilityError("Daily risk halt row could not be verified after insert")
            return dict(row)
        except ReliabilityError:
            raise
        except Exception as exc:
            raise ReliabilityError(
                f"Failed to latch daily risk halt ({type(exc).__name__})"
            ) from exc
