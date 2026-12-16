"""End-to-end tests for durable daily risk baseline lookup and sticky halt latching."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from daily_risk_control import evaluate_daily_risk_guard
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger


class _FakeDeribitWithLogs:
    def __init__(self, gateway, logs=None):
        self.execution_gateway = gateway
        self.require_execution_gateway = True
        self._logs = list(logs or [])

    def get_transaction_log(self, currency, *, start_timestamp, end_timestamp, count=1000, continuation=None):
        return {"logs": self._logs, "continuation": None}


def test_daily_risk_guard_fails_closed_without_baseline(tmp_path: Path):
    ledger = ExecutionLedger(tmp_path / "drg_missing.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_f09",
        owner_id="runner-1", lease_key="F09:DRG:MISSING", ttl_seconds=60.0,
    )
    try:
        client = _FakeDeribitWithLogs(gw)
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        res = evaluate_daily_risk_guard(client, current_equity=Decimal("8000"), now=now)
        assert res.allowed is False
        assert res.reason == "DAY_START_BASELINE_MISSING_OR_LATE"
    finally:
        gw.close()
        ledger.close()


def test_daily_risk_guard_passes_within_limit_and_latches_sticky_halt_on_breach(tmp_path: Path):
    ledger = ExecutionLedger(tmp_path / "drg_sticky.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_f09",
        owner_id="runner-1", lease_key="F09:DRG:STICKY", ttl_seconds=60.0,
    )
    try:
        # Late baseline (06:30 UTC > 60m opening window) must fail closed
        late_ts = datetime(2026, 12, 6, 6, 30, tzinfo=timezone.utc).timestamp()
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            currency="USDC",
            observed_at=late_ts,
            equity="8000.00",
        )
        client = _FakeDeribitWithLogs(gw)
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        late_res = evaluate_daily_risk_guard(
            client, current_equity=Decimal("7920.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert late_res.allowed is False
        assert late_res.reason == "DAY_START_BASELINE_MISSING_OR_LATE"

        day_start = datetime(2026, 12, 6, 0, 15, tzinfo=timezone.utc).timestamp()
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            currency="USDC",
            observed_at=day_start,
            equity="8000.00",
        )

        ok = evaluate_daily_risk_guard(
            client, current_equity=Decimal("7920.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert ok.allowed is True
        assert ok.reason == "DAILY_RISK_WITHIN_LIMIT"

        breach = evaluate_daily_risk_guard(
            client, current_equity=Decimal("7800.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert breach.allowed is False
        assert breach.reason == "MAX_DAILY_LOSS_LIMIT"

        rebound = evaluate_daily_risk_guard(
            client, current_equity=Decimal("8100.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert rebound.allowed is False
        assert rebound.reason == "MAX_DAILY_LOSS_LIMIT"
    finally:
        gw.close()
        ledger.close()
