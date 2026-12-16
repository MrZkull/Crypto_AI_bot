"""Regression tests for daily_risk_control, gateway recovery/control, dashboard routing/auth, and autopsy."""
from __future__ import annotations

import sys
import typing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import daily_risk_control
import dashboard
import scripts.ai_trade_autopsy as ai_trade_autopsy
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState


def test_daily_risk_result_type_hints_and_latest_pre_midnight_snapshot(tmp_path: Path) -> None:
    hints = typing.get_type_hints(daily_risk_control.DailyRiskResult)
    assert "baseline_error" in hints

    ledger = ExecutionLedger(tmp_path / "drg_premidnight.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="runner-1",
        lease_key="F09:DRG:PREMIDNIGHT",
        ttl_seconds=60.0,
    )
    seen_starts: list[int] = []

    class _Client:
        execution_gateway = gw
        require_execution_gateway = True

        def get_transaction_log(self, currency, *, start_timestamp, end_timestamp, count=1000, continuation=None):
            seen_starts.append(int(start_timestamp))
            return {
                "logs": [
                    {
                        "type": "deposit",
                        "currency": "USDC",
                        "change": "500.0",
                        "timestamp": int(datetime(2026, 12, 5, 23, 45, tzinfo=timezone.utc).timestamp() * 1000),
                    }
                ],
                "continuation": None,
            }

    try:
        t_old = datetime(2026, 12, 5, 19, 30, tzinfo=timezone.utc).timestamp()
        t_latest = datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc).timestamp()
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
            currency="USDC", observed_at=t_old, equity="7000.00",
        )
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
            currency="USDC", observed_at=t_latest, equity="8000.00",
        )
        now = datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc)
        res = daily_risk_control.evaluate_daily_risk_guard(
            _Client(), current_equity=Decimal("8500.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert res.allowed is True
        assert res.baseline_source == "ROLLING_PRE_MIDNIGHT"
        assert res.baseline_equity == Decimal("8000.00")
        assert res.external_flows == Decimal("500.0")
        assert seen_starts[0] == int(t_latest * 1000)
    finally:
        gw.close()
        ledger.close()


def test_gateway_recover_account_state_updates_ledger_with_readonly_client(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "gw_rec.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="runner-1",
        lease_key="F09:GW:REC",
        ttl_seconds=60.0,
    )
    try:
        intent = ledger.create_intent(
            client_order_id="f09_rec_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="BUY",
            quantity="1.0",
            settlement_currency="USDC",
            reduce_only=False,
            writer_fence=gw.coordinator.writer_fence,
        )
        ledger.transition(intent["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=gw.coordinator.writer_fence)
        ledger.transition(
            intent["intent_id"],
            OrderState.ACKNOWLEDGED,
            event_type="ACK",
            exchange_order_id="ord-123",
            writer_fence=gw.coordinator.writer_fence,
        )

        ro_client = MagicMock()
        ro_client.get_positions.return_value = []
        ro_client.get_all_open_orders.return_value = []
        ro_client.get_order.return_value = {
            "order_id": "ord-123",
            "label": "f09_rec_1",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "direction": "buy",
            "order_state": "cancelled",
            "filled_amount": 0.0,
            "amount": 1.0,
        }
        gw.recover_account_state(ro_client)
        assert ledger.get_intent(intent["intent_id"])["state"] == OrderState.CANCELLED.value
    finally:
        gw.close()
        ledger.close()


def test_dashboard_eye_history_route_and_webhook_fail_closed(monkeypatch) -> None:
    rules = {rule.rule: rule.endpoint for rule in dashboard.app.url_map.iter_rules()}
    assert rules.get("/api/eye-history") == "api_eye_history"
    assert rules.get("/api/analytics/live") == "api_analytics_live"

    monkeypatch.delenv("EYE_WEBHOOK_SECRET", raising=False)
    monkeypatch.setenv("DASHBOARD_READ_ONLY_MODE", "false")
    client = dashboard.app.test_client()
    r1 = client.post("/api/eye-report", json={"verdict": {"severity": "OK"}})
    r2 = client.post("/api/autopsy-report", json={"summary": {"status": "OK"}})
    assert r1.status_code in (401, 503)
    assert r2.status_code in (401, 503)


def test_autopsy_parses_hyphenated_deribit_instrument_for_funding() -> None:
    res = ai_trade_autopsy.classify_trade_deterministic(
        {
            "intent_id": "abcd1234",
            "instrument_id": "BTC-PERPETUAL",
            "side": "BUY",
            "entry_price": 90000.0,
            "exit_price": 89000.0,
            "filled_quantity": "0.01",
            "protection_state": "FLAT_VERIFIED",
            "events": [],
        },
        {"hyperliquid_funding": {"BTC": 0.0005}, "btc_dvol": 50.0},
    )
    assert res["root_cause"] == "CROWDING_OR_FUNDING"
