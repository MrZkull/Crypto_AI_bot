from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / "migrations" / "009_execution_lifecycle.sql"


def test_generation_migration_precedes_lifecycle_migration():
    generation_sql = (ROOT / "migrations" / "008_run_lease_generation.sql").read_text(encoding="utf-8").lower()
    assert "alter table run_leases" in generation_sql
    assert "add column if not exists generation bigint" in " ".join(generation_sql.split())
    assert "owner role" in generation_sql
    assert "update run_leases" in generation_sql


def test_owner_migration_is_additive_and_declares_all_lifecycle_objects():
    sql = MIGRATION.read_text(encoding="utf-8")
    normalized = " ".join(sql.lower().split())
    assert normalized.startswith("-- cryptobot execution-ledger schema migration 009")
    assert "owner-applied only" in normalized
    assert "requires migration 008_run_lease_generation.sql" in normalized
    assert "alter table order_intents add column if not exists required_protection_quantity" in normalized
    assert "create table if not exists execution_mutations" in normalized
    assert "create table if not exists execution_mutation_events" in normalized
    assert "create table if not exists execution_protection_links" in normalized
    assert "create table if not exists execution_exit_links" in normalized
    assert "insert into execution_ledger_schema(version, applied_at) values (2" in normalized
    assert normalized.rstrip().endswith("commit;")
    assert "drop table" not in normalized
    assert "truncate" not in normalized
    assert "delete from" not in normalized


class _Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.row_index = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.connection.statements.append(" ".join(sql.split()))
        return self

    def fetchone(self):
        rows = [
            {"generation_column_present": True},
            {"version": 2},
            {"residual_column": 1, "lifecycle_tables": 4},
        ]
        row = rows[self.row_index]
        self.row_index += 1
        return row


class _Connection:
    def __init__(self):
        self.statements = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return _Cursor(self)


class _FakePsycopg(types.ModuleType):
    def __init__(self):
        super().__init__("psycopg")
        self.connections = []

    def connect(self, dsn, **kwargs):
        connection = _Connection()
        self.connections.append(connection)
        return connection


def test_runtime_schema_verification_is_select_only_and_never_runs_migration(monkeypatch):
    fake_driver = _FakePsycopg()
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_driver)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    module = importlib.import_module("postgres_execution_ledger")
    ledger = module.PostgresExecutionLedger(
        "postgresql://placeholder@example.invalid/db",
        initialize_schema=False,
        require_writer_fence=True,
    )

    statements = fake_driver.connections[0].statements
    assert len(statements) == 3
    assert all(statement.lstrip().upper().startswith("SELECT") for statement in statements)
    assert not any(statement.upper().startswith(("ALTER", "CREATE", "INSERT", "UPDATE", "DELETE", "DROP")) for statement in statements)
    assert ledger.require_writer_fence is True
