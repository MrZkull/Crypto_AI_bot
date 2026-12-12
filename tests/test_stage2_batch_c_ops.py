"""Regression tests for Batch B-4 live wiring & Batch C ops preflight checks."""
from __future__ import annotations

from f09_neon_telemetry import persist_f09_forward_telemetry_postgres
from scripts.f09_db_preflight import REQUIRED_APPEND_TABLES
from scripts.run_f09_testnet_live import build_protection_audit_summary


def test_preflight_requires_all_three_f09_telemetry_append_tables() -> None:
    assert "f09_decision_audit" in REQUIRED_APPEND_TABLES
    assert "f09_forward_cycles" in REQUIRED_APPEND_TABLES
    assert "f09_forward_symbol_decisions" in REQUIRED_APPEND_TABLES


def test_build_protection_audit_summary_retries_10028_and_flags_anomalies() -> None:
    class Transient10028(RuntimeError):
        code = 10028

    class MockClient:
        def __init__(self) -> None:
            self.pos_calls = 0

        def get_positions(self) -> list[dict]:
            self.pos_calls += 1
            if self.pos_calls == 1:
                raise Transient10028("too_many_requests")
            return [
                {"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.2},
                {"instrument_name": "SOL_USDC-PERPETUAL", "size": -5.0},
            ]

        def get_open_orders(self) -> list[dict]:
            return [
                {
                    "order_id": "s-btc",
                    "instrument_name": "BTC_USDC-PERPETUAL",
                    "order_type": "stop_market",
                    "reduce_only": True,
                    "direction": "sell",
                    "amount": 0.2,
                    "order_state": "open",
                }
            ]

    client = MockClient()
    summary = build_protection_audit_summary(client)
    assert client.pos_calls == 2
    assert summary["status"] == "ANOMALIES_DETECTED"
    assert summary["total_audited"] == 2
    assert summary["protected_count"] == 1
    assert summary["anomaly_count"] == 1
    assert summary["anomalies"][0]["instrument_name"] == "SOL_USDC-PERPETUAL"
    assert summary["anomalies"][0]["status"] == "UNPROTECTED_NO_STOP"


def test_build_protection_audit_summary_skips_cleanly_when_client_lacks_open_orders() -> None:
    class MinimalClient:
        def get_positions(self) -> list[dict]:
            return []

    summary = build_protection_audit_summary(MinimalClient())
    assert summary["status"] == "SKIPPED_NO_OPEN_ORDERS_METHOD"
    assert summary["anomaly_count"] == 0


def test_neon_telemetry_skips_cleanly_when_dsn_empty() -> None:
    ok, status = persist_f09_forward_telemetry_postgres(
        dsn="",
        account_id="deribit_testnet_f09",
        spec_id="F09",
        spec_hash="abc",
        commit_sha="deadbeef",
        data_source_hash="123",
        bar_timestamp_ms=1700000000000,
        mode="dry-run",
        result={"status": "COMPLETED"},
        symbol_decisions=[],
    )
    assert ok is False
    assert status == "SKIPPED_NO_DSN"
