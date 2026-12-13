from __future__ import annotations

import os
import sys
import threading
import types
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from exchange_reliability import (
    IdempotencyConflict,
    InvalidTransition,
    OrderState,
    ProtectionInvariantError,
)
from postgres_execution_ledger import PostgresExecutionLedger, _SCHEMA_STATEMENTS


class _FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.connection.statements.append((" ".join(sql.split()), params))
        if "lifecycle_tables" in sql:
            self._row = {"residual_column": 1, "lifecycle_tables": 4}
        elif "information_schema.columns" in sql:
            self._row = {"generation_column_present": True}
        elif "SELECT MAX(version)" in sql:
            self._row = {"version": 2}
        return self

    def fetchone(self):
        return self._row


class _FakeConnection:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return _FakeCursor(self)


class _FakePsycopg(types.ModuleType):
    def __init__(self):
        super().__init__("psycopg")
        self.calls = []
        self.connections = []

    def connect(self, dsn, **kwargs):
        self.calls.append((dsn, kwargs))
        connection = _FakeConnection()
        self.connections.append(connection)
        return connection


def test_postgres_constructor_runs_idempotent_schema_and_requires_tls_by_default(monkeypatch):
    fake_driver = _FakePsycopg()
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_driver)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    ledger = PostgresExecutionLedger("postgresql://user:[REDACTED]@example.invalid/db")

    assert fake_driver.calls[0][0] == "postgresql://user:[REDACTED]@example.invalid/db"
    assert fake_driver.calls[0][1]["sslmode"] == "require"
    assert fake_driver.calls[0][1]["connect_timeout"] == 10
    executed = [sql for sql, _ in fake_driver.connections[0].statements]
    assert len(executed) == len(_SCHEMA_STATEMENTS) + 3
    assert any("CREATE TABLE IF NOT EXISTS order_intents" in sql for sql in executed)
    assert any("CREATE TABLE IF NOT EXISTS order_events" in sql for sql in executed)
    assert any("CREATE TABLE IF NOT EXISTS run_leases" in sql for sql in executed)
    assert any("generation BIGINT NOT NULL DEFAULT 1" in sql for sql in executed)
    assert any("information_schema.columns" in sql for sql in executed)
    assert any("BIGSERIAL PRIMARY KEY" in sql for sql in executed)
    assert any("MAX(version)" in sql for sql in executed)
    ledger.close()


def test_postgres_constructor_rejects_invalid_sslmode():
    with pytest.raises(ValueError, match="sslmode"):
        PostgresExecutionLedger("postgresql://unused", sslmode="off")


def test_postgres_lease_statement_is_single_conditional_upsert():
    source = open(os.path.join(os.path.dirname(__file__), "..", "postgres_execution_ledger.py"), encoding="utf-8").read()
    assert "ON CONFLICT (lease_key) DO UPDATE" in source
    assert "run_leases.expires_at <= EXCLUDED.updated_at" in source
    assert "run_leases.owner_id = EXCLUDED.owner_id" in source
    assert "RETURNING generation" in source
    assert "run_leases.generation+1" in source


def test_postgres_lease_acquire_and_renew_use_database_clock():
    source = open(os.path.join(os.path.dirname(__file__), "..", "postgres_execution_ledger.py"), encoding="utf-8").read()
    assert source.count("EXTRACT(EPOCH FROM clock_timestamp())") >= 3
    assert "FROM db_clock" in source
    assert "run_leases.expires_at>db_clock.now_epoch" in source
    assert "finite positive ttl_seconds" in source


POSTGRES_DSN = os.getenv("EXECUTION_LEDGER_TEST_DSN", "").strip()
POSTGRES_SSLMODE = os.getenv(
    "EXECUTION_LEDGER_TEST_SSLMODE",
    os.getenv("EXECUTION_LEDGER_SSLMODE", "require"),
).strip().lower()
POSTGRES_EXPECT_DML_ONLY = os.getenv(
    "EXECUTION_LEDGER_TEST_EXPECT_DML_ONLY", ""
).strip().lower() in ("1", "true", "yes")


def _integration_ledger():
    return PostgresExecutionLedger(
        POSTGRES_DSN,
        sslmode=POSTGRES_SSLMODE,
        initialize_schema=not POSTGRES_EXPECT_DML_ONLY,
    )


@pytest.mark.skipif(not POSTGRES_DSN, reason="Set EXECUTION_LEDGER_TEST_DSN to run real PostgreSQL integration tests")
def test_real_postgres_order_ledger_lifecycle_and_restart():
    ledger = _integration_ledger()
    client_id = "pg-it-" + uuid.uuid4().hex[:24]
    account_id = "integration-" + uuid.uuid4().hex[:12]
    try:
        intent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=account_id,
            client_order_id=client_id, instrument_id="ETH_USDC-PERPETUAL",
            side="BUY", quantity="1", settlement_currency="USDC",
            payload={"test": "postgres-lifecycle"},
        )
        replay = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=account_id,
            client_order_id=client_id, instrument_id="ETH_USDC-PERPETUAL",
            side="BUY", quantity="1", settlement_currency="USDC",
            payload={"test": "postgres-lifecycle"},
        )
        assert replay["intent_id"] == intent["intent_id"]
        assert len(ledger.events(intent["intent_id"])) == 1

        ledger.transition(intent["intent_id"], OrderState.SUBMITTING)
        ledger.transition(intent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="pg-order-1")
        filled = ledger.record_fill(
            intent["intent_id"], cumulative_filled_quantity="1",
            average_fill_price="2500", exchange_order_id="pg-order-1",
            fee="0.01", fee_currency="USDC",
        )
        assert filled["state"] == OrderState.FILLED.value
        assert filled["filled_quantity"] == "1"
        assert filled["payload"]["test"] == "postgres-lifecycle"
        with pytest.raises(ProtectionInvariantError):
            ledger.mark_protected(intent["intent_id"], "0.99")
        assert ledger.mark_protected(intent["intent_id"], "1")["protection_state"] == "PROTECTED"
        assert len(ledger.events(intent["intent_id"])) >= 5
    finally:
        ledger.close()


@pytest.mark.skipif(not POSTGRES_DSN, reason="Set EXECUTION_LEDGER_TEST_DSN to run real PostgreSQL integration tests")
def test_real_postgres_lease_has_one_winner_across_independent_connections():
    # Initialize schema once before concurrent workers so DDL lock contention does not break the barrier.
    bootstrap = _integration_ledger()
    bootstrap.close()

    key = "integration-lease-" + uuid.uuid4().hex
    owners = ["owner-A-" + uuid.uuid4().hex[:8], "owner-B-" + uuid.uuid4().hex[:8]]
    barrier = threading.Barrier(2)

    def acquire(owner):
        ledger = PostgresExecutionLedger(
            POSTGRES_DSN,
            sslmode=POSTGRES_SSLMODE,
            initialize_schema=False,
        )
        try:
            barrier.wait(timeout=15)
            return ledger.acquire_run_lease(key, owner, ttl_seconds=30)
        finally:
            ledger.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(acquire, owners))
    assert sum(bool(value) for value in results) == 1

    ledger = _integration_ledger()
    try:
        winning_owner = owners[results.index(True)]
        losing_owner = owners[results.index(False)]
        assert not ledger.release_run_lease(key, losing_owner)
        assert ledger.release_run_lease(key, winning_owner)
    finally:
        ledger.close()


def test_postgres_fencing_checks_token_inside_transaction_and_requires_commit_edge_recheck():
    source = open(
        os.path.join(os.path.dirname(__file__), "..", "postgres_execution_ledger.py"),
        encoding="utf-8",
    ).read()
    assert "FROM run_leases WHERE lease_key=%s FOR UPDATE" in source
    assert "EXTRACT(EPOCH FROM clock_timestamp())::double precision AS now_epoch" in source
    assert source.count("self._assert_writer_fence(cur, writer_fence)") >= 10
    assert "WHERE lease_key=%s AND owner_id=%s AND generation=%s" in source


def test_postgres_schema_refuses_to_start_until_owner_migration_is_applied(monkeypatch):
    fake_driver = _FakePsycopg()
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()

    class MissingGenerationCursor(_FakeCursor):
        def execute(self, sql, params=None):
            super().execute(sql, params)
            if "information_schema.columns" in sql:
                self._row = {"generation_column_present": False}
            return self

    class MissingGenerationConnection(_FakeConnection):
        def cursor(self):
            return MissingGenerationCursor(self)

    class MissingGenerationDriver(_FakePsycopg):
        def connect(self, dsn, **kwargs):
            self.calls.append((dsn, kwargs))
            connection = MissingGenerationConnection()
            self.connections.append(connection)
            return connection

    driver = MissingGenerationDriver()
    monkeypatch.setitem(sys.modules, "psycopg", driver)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)
    with pytest.raises(Exception, match="migration is required"):
        PostgresExecutionLedger("postgresql://user:[REDACTED]@example.invalid/db")


def test_postgres_runtime_mode_performs_only_read_only_schema_verification(monkeypatch):
    fake_driver = _FakePsycopg()
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_driver)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    ledger = PostgresExecutionLedger(
        "postgresql://runtime:[REDACTED]@example.invalid/db",
        require_writer_fence=True,
        initialize_schema=False,
    )
    executed = [sql.upper() for sql, _ in fake_driver.connections[0].statements]
    assert len(executed) == 3
    assert any("INFORMATION_SCHEMA.COLUMNS" in sql for sql in executed)
    assert any("SELECT MAX(VERSION)" in sql for sql in executed)
    assert any("LIFECYCLE_TABLES" in sql for sql in executed)
    assert not any(token in sql for sql in executed for token in (
        "CREATE ", "ALTER ", "INSERT ", "UPDATE ", "DELETE "
    ))
    ledger.close()
