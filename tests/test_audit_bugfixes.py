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


def test_deribit_client_rate_limit_retryable_spread_and_set_leverage_propagation() -> None:
    import pytest
    from deribit_client import DeribitClient, DeribitRateLimitError, DeribitRPCError
    from deribit_execution_gateway import ExecutionGatewayBlocked

    assert DeribitClient._is_read_retryable(DeribitRateLimitError("/public/ticker", 10028, "rate")) is True

    c = DeribitClient.__new__(DeribitClient)
    c._get = MagicMock(side_effect=DeribitRPCError("/public/get_order_book", "10028", "too_many_requests"))
    with pytest.raises(DeribitRateLimitError):
        c.get_order_book_spread("BTCUSDT")

    c.get_instrument_name = MagicMock(return_value="BTC_USDC-PERPETUAL")
    c._post = MagicMock(side_effect=ExecutionGatewayBlocked("blocked"))
    with pytest.raises(ExecutionGatewayBlocked):
        c.set_leverage("BTCUSDT", 3)


def test_portfolio_risk_admit_sums_open_gross_notional() -> None:
    import portfolio_risk

    ok, reason = portfolio_risk.admit(
        open_trades=[{"symbol": "ETHUSDT", "signal": "BUY", "notional_usd": 4000.0}],
        symbol="SOLUSDT",
        side="BUY",
        balance=10000.0,
        notional=1500.0,
        risk_usd=100.0,
    )
    assert ok is False
    assert reason == "MAX_GROSS_NOTIONAL"


def test_record_fill_second_partial_preserves_applied_exits(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "partial_exit_fill.sqlite", require_writer_fence=True)
    try:
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:test", "owner-1", ttl_seconds=60.0)
        parent = ledger.create_intent(
            client_order_id="p_partial_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="BUY",
            quantity="10.0",
            settlement_currency="USDC",
            reduce_only=False,
            writer_fence=fence,
        )
        ledger.transition(parent["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
        ledger.transition(parent["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", writer_fence=fence)
        ledger.record_fill(
            parent["intent_id"], cumulative_filled_quantity="4.0", average_fill_price="2000.0", writer_fence=fence
        )
        exit_ord = ledger.create_intent(
            client_order_id="e_partial_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="SELL",
            quantity="2.0",
            settlement_currency="USDC",
            reduce_only=True,
            writer_fence=fence,
        )
        ledger.transition(exit_ord["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
        ledger.transition(exit_ord["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", writer_fence=fence)
        ledger.record_fill(
            exit_ord["intent_id"], cumulative_filled_quantity="2.0", average_fill_price="2100.0", writer_fence=fence
        )
        ledger.link_exit_order(parent["intent_id"], exit_ord["intent_id"], writer_fence=fence)
        ledger.apply_exit_fill(exit_ord["intent_id"], "2.0", writer_fence=fence)

        # Second partial fill arrives on parent (gross=8.0, already exited=2.0 -> remaining required=6.0)
        updated = ledger.record_fill(
            parent["intent_id"], cumulative_filled_quantity="8.0", average_fill_price="2010.0", writer_fence=fence
        )
        assert Decimal(updated["required_protection_quantity"]) == Decimal("6.0")
    finally:
        ledger.close()


def test_paper_shadow_trailing_stop_and_gate_e_effective_n() -> None:
    import numpy as np
    import pandas as pd
    from f09_paper_shadow import simulate_mainnet_paper_shadow
    from f09_graduation_gates import evaluate_gate_e_bayesian_sequential

    ts = np.arange(5, dtype=np.int64) * 14_400_000 + 1_790_000_000_000
    c4 = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 5,
        "timestamp_ms": ts,
        "open": [100.0, 100.0, 104.0, 102.0, 99.0],
        "high": [101.0, 105.0, 106.0, 103.0, 100.0],
        "low": [99.0, 99.5, 102.0, 99.5, 98.0],
        "close": [100.0, 104.0, 102.5, 100.0, 98.5],
        "volume": [100.0] * 5,
    })
    res = simulate_mainnet_paper_shadow(
        c4,
        [{
            "signal_key": "sig_trail",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "timestamp_ms": int(ts[0]),
            "side": "BUY",
            "stop_price": 96.0,
            "atr": 2.0,
        }],
        cost_bps=0.0,
    )
    assert res["trade_count"] == 1
    assert res["trades"][0]["exit_reason"] == "TRAILING_STOP"
    assert res["trades"][0]["exit_price"] >= 100.0

    r_vals = [0.25 + (1.2 if i % 2 == 0 else -1.2) for i in range(80)]
    raw = evaluate_gate_e_bayesian_sequential(r_vals)
    adj = evaluate_gate_e_bayesian_sequential(r_vals, effective_sample_size=20.0)
    assert adj["prob_positive_expectancy"] < raw["prob_positive_expectancy"]


def test_mutation_search_deduplicates_identical_spec_hash(tmp_path: Path, monkeypatch) -> None:
    import json
    import scripts.ai_mutation_search as ams

    reg_path = tmp_path / "trial_registry.json"
    feat_path = tmp_path / "feature_registry.json"
    feat_path.write_text(json.dumps({"features": []}), encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert ams.run_mutation_search(reg_path, feat_path) == 0
    assert ams.run_mutation_search(reg_path, feat_path) == 0
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["total_trials"] == 1
    assert len(reg["trials"]) == 1


def test_postgres_record_fill_avoids_integer_cast_on_decimal_remaining_qty() -> None:
    from contextlib import contextmanager
    from exchange_reliability import OrderState
    from postgres_execution_ledger import PostgresExecutionLedger

    executed: list[tuple[str, tuple]] = []
    exited_values = iter(["0", "0.5"])

    class FakeCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None) -> None:
            self._last_sql = " ".join(sql.split())
            executed.append((self._last_sql, tuple(params or ())))

        def fetchone(self):
            if "FROM order_intents" in self._last_sql:
                return {
                    "intent_id": "iid-pg-1",
                    "quantity": "0.5",
                    "filled_quantity": "0",
                    "state": OrderState.ACKNOWLEDGED.value,
                    "reduce_only": False,
                }
            if "FROM execution_exit_links" in self._last_sql:
                return {"exited": next(exited_values)}
            return None

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger.require_writer_fence = False
    ledger._connect = contextmanager(lambda: (yield FakeConn()))
    ledger.get_intent = lambda iid: {"intent_id": str(iid)}

    for expected_rem, expected_prot in [("0.5", "REQUIRED"), ("0", "UNVERIFIED_FLAT")]:
        executed.clear()
        ledger.record_fill(
            "iid-pg-1",
            cumulative_filled_quantity="0.5",
            average_fill_price="50000",
            exchange_order_id="pg_ex_1",
        )
        updates = [(sql, params) for sql, params in executed if sql.startswith("UPDATE order_intents")]
        assert len(updates) == 1
        sql, params = updates[0]
        assert "CASE WHEN %s = 0" not in sql
        assert "protection_state=CASE WHEN reduce_only=FALSE THEN %s ELSE protection_state END" in sql
        assert params[4] == expected_rem
        assert params[5] == expected_prot
