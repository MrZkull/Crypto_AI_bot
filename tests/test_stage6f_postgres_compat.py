"""Stage 6H.6F-Prep: PostgreSQL schema v7 forward-compatibility and Windows verify-full CA tests."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from exchange_reliability import ReliabilityError
from postgres_execution_ledger import PostgresExecutionLedger


class _FakeCursor:
    def __init__(self, responses):
        self._responses = list(responses)
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.executed.append(sql)

    def fetchone(self):
        return self._responses.pop(0)


class _FakeConn:
    def __init__(self, responses):
        self._cur = _FakeCursor(responses)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self._cur


def test_verify_schema_accepts_neon_schema_version_7_with_generation_and_lifecycle_tables():
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger._connect = lambda: _FakeConn([
        {"generation_column_present": True},
        {"version": 7},
        {"residual_column": 1, "lifecycle_tables": 4},
    ])
    ledger._verify_schema()


def test_verify_schema_still_rejects_schema_version_1():
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger._connect = lambda: _FakeConn([
        {"generation_column_present": True},
        {"version": 1},
    ])
    with pytest.raises(ReliabilityError, match="Unsupported execution-ledger schema version"):
        ledger._verify_schema()


def test_connect_supplies_sslrootcert_for_verify_full_without_mutating_dsn():
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger._dsn = "postgresql://user:pass@example.neon.tech/neondb"
    ledger._dict_row = object()
    ledger.connect_timeout = 10
    ledger.sslmode = "verify-full"
    ledger._psycopg = MagicMock()
    ledger._connect()
    kwargs = ledger._psycopg.connect.call_args.kwargs
    assert kwargs["sslmode"] == "verify-full"
    assert "sslrootcert" in kwargs and kwargs["sslrootcert"]


def test_connect_does_not_override_explicit_dsn_sslrootcert():
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger._dsn = "postgresql://user:pass@example.neon.tech/neondb?sslrootcert=/custom/ca.pem"
    ledger._dict_row = object()
    ledger.connect_timeout = 10
    ledger.sslmode = "verify-full"
    ledger._psycopg = MagicMock()
    ledger._connect()
    kwargs = ledger._psycopg.connect.call_args.kwargs
    assert "sslrootcert" not in kwargs
