from __future__ import annotations

import pytest

from execution_storage import (
    ExecutionStorageConfigurationError,
    create_execution_ledger,
)
from exchange_reliability import ExecutionLedger


def test_factory_creates_local_sqlite_when_shared_storage_is_not_required(tmp_path):
    path = tmp_path / "local" / "ledger.sqlite3"
    ledger = create_execution_ledger(
        backend="sqlite", sqlite_path=path, shared_required=False
    )
    try:
        assert isinstance(ledger, ExecutionLedger)
        assert path.exists()
    finally:
        ledger.close()


def test_factory_rejects_sqlite_when_shared_storage_is_required():
    with pytest.raises(ExecutionStorageConfigurationError, match="SQLite cannot coordinate"):
        create_execution_ledger(backend="sqlite", shared_required=True)


def test_factory_rejects_memory_database_when_shared_storage_is_required():
    with pytest.raises(ExecutionStorageConfigurationError, match="SQLite cannot coordinate"):
        create_execution_ledger(
            backend="sqlite", sqlite_path=":memory:", shared_required=True
        )


def test_factory_requires_explicit_postgres_dsn():
    with pytest.raises(ExecutionStorageConfigurationError, match="DSN is missing"):
        create_execution_ledger(backend="postgresql", dsn="", shared_required=True)


def test_factory_rejects_unknown_backend():
    with pytest.raises(ExecutionStorageConfigurationError, match="Unsupported"):
        create_execution_ledger(backend="redis", shared_required=True)


def test_factory_can_require_generation_fence_for_sqlite(tmp_path):
    from exchange_reliability import StaleWriterFence

    ledger = create_execution_ledger(
        backend="sqlite", sqlite_path=tmp_path / "fenced.sqlite3",
        shared_required=False, require_writer_fence=True,
    )
    try:
        import pytest
        with pytest.raises(StaleWriterFence, match="required"):
            ledger.create_intent(
                exchange="DERIBIT", environment="testnet", account_id="acct",
                client_order_id="missing-fence", instrument_id="ETH_USDC-PERPETUAL",
                side="BUY", quantity="1", settlement_currency="USDC",
            )
    finally:
        ledger.close()
