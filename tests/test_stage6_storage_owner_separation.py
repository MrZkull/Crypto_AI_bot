from __future__ import annotations

import pytest

import execution_storage
from execution_storage import ExecutionStorageConfigurationError


class _FakePostgresLedger:
    calls = []

    def __init__(self, dsn, **kwargs):
        self.__class__.calls.append((dsn, kwargs))


def test_postgres_factory_defaults_to_writer_fence_and_read_only_schema(monkeypatch):
    monkeypatch.setattr(execution_storage, "PostgresExecutionLedger", _FakePostgresLedger)
    monkeypatch.delenv("EXECUTION_LEDGER_REQUIRE_WRITER_FENCE", raising=False)
    monkeypatch.delenv("EXECUTION_LEDGER_INITIALIZE_SCHEMA", raising=False)
    _FakePostgresLedger.calls.clear()

    execution_storage.create_execution_ledger(
        backend="postgresql", dsn="postgresql://placeholder@example.invalid/db"
    )

    _, kwargs = _FakePostgresLedger.calls[-1]
    assert kwargs["require_writer_fence"] is True
    assert kwargs["initialize_schema"] is False


def test_postgres_factory_rejects_explicit_fence_disable(monkeypatch):
    monkeypatch.delenv("EXECUTION_LEDGER_INITIALIZE_SCHEMA", raising=False)
    with pytest.raises(ExecutionStorageConfigurationError, match="requires writer-generation fencing"):
        execution_storage.create_execution_ledger(
            backend="postgresql", dsn="postgresql://placeholder@example.invalid/db",
            require_writer_fence=False,
        )


def test_postgres_factory_rejects_runtime_schema_initialization(monkeypatch):
    monkeypatch.delenv("EXECUTION_LEDGER_REQUIRE_WRITER_FENCE", raising=False)
    with pytest.raises(ExecutionStorageConfigurationError, match="owner migrations separately"):
        execution_storage.create_execution_ledger(
            backend="postgresql", dsn="postgresql://placeholder@example.invalid/db",
            initialize_postgres_schema=True,
        )
