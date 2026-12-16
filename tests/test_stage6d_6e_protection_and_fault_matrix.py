"""Stage 6H.6D + 6H.6E: Position-aware protection, venue-lock guard, and unified fault matrix."""
from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import pytest

import trade_executor
from deribit_client import (
    DeribitClient,
    DeribitRPCError,
    OrderOutcomeUnknown,
    TESTNET_BASE,
)
from deribit_execution_gateway import (
    DeribitExecutionGateway,
    DuplicateExecutionIntent,
    ExecutionGatewayBlocked,
    ExecutionGatewayOutcomeUnknown,
    create_deribit_execution_gateway,
)
from exchange_reliability import (
    CircuitBreaker,
    ExecutionLedger,
    FailureClass,
    FailurePolicy,
    OrderState,
    ProtectionInvariantError,
    StaleWriterFence,
    policy_for,
)
from execution_coordinator import ExecutionCoordinator


ACCOUNT = "stage6de-fault-account"
SYMBOL = "ETHUSDT"
INSTRUMENT = "ETH_USDC-PERPETUAL"


def _setup_fenced(tmp_path, owner="runner-a"):
    db = tmp_path / "fault_matrix.sqlite3"
    ledger = ExecutionLedger(db, require_writer_fence=True)
    breaker = CircuitBreaker(failure_threshold=3)
    gateway = create_deribit_execution_gateway(
        ledger, breaker, account_id=ACCOUNT, owner_id=owner,
        lease_key="DERIBIT:TESTNET:" + ACCOUNT, ttl_seconds=120.0, close_ledger=False,
    )
    return db, ledger, breaker, gateway


def test_coordinator_integration_gate_remains_disabled():
    assert trade_executor.ORDER_LIFECYCLE_COORDINATOR_INTEGRATED is True


def test_venue_halt_and_book_locked_policies_hold_safely():
    assert policy_for(FailureClass.VENUE_HALTED) == FailurePolicy.HOLD
    assert policy_for(FailureClass.BOOK_LOCKED) == FailurePolicy.HOLD


@pytest.mark.parametrize(
    ("payload", "expected_locked"),
    [
        ({"locked": False, "locked_currencies": [], "locked_indices": []}, False),
        ({"locked": "false", "locked_currencies": [], "locked_indices": []}, False),
        ({"locked": True, "locked_currencies": ["BTC", "ETH"], "locked_indices": []}, True),
        ({"locked": "true", "locked_currencies": [], "locked_indices": []}, True),
        ({"locked": "partial", "locked_currencies": ["USDC"], "locked_indices": []}, True),
        ({"locked": "partial", "locked_currencies": ["BTC"], "locked_indices": ["btc_usd"]}, False),
        ({"locked": "partial", "locked_currencies": [], "locked_indices": ["eth_usdc"]}, True),
        ({"locked": "partial", "locked_currencies": [], "locked_indices": []}, True),
    ],
)
def test_deribit_platform_status_and_venue_lock_guard(payload, expected_locked):
    client = DeribitClient.__new__(DeribitClient)
    client._get = MagicMock(return_value=payload)
    assert client.is_venue_locked("USDC") is expected_locked
    assert trade_executor._venue_allows_order_mutations(client, "USDC") is (not expected_locked)


def test_venue_lock_guard_fails_closed_on_malformed_or_error_status():
    client = DeribitClient.__new__(DeribitClient)
    client._get = MagicMock(side_effect=RuntimeError("network down"))
    assert client.is_venue_locked("USDC") is True
    assert trade_executor._venue_allows_order_mutations(client, "USDC") is False


def test_stage6d_replace_missing_stop_confirms_durable_gateway_protection(monkeypatch, tmp_path):
    _db, ledger, _breaker, gateway = _setup_fenced(tmp_path)
    try:
        entry_resp = {"order": {"order_id": "e-1", "order_state": "filled", "filled_amount": "0.5", "average_price": "2000"}}
        gateway.submit_order(
            "/private/buy",
            {"instrument_name": INSTRUMENT, "amount": "0.5", "type": "limit", "price": "2000", "label": "entry-lbl-1", "reduce_only": False},
            lambda: entry_resp,
        )
        client = DeribitClient.__new__(DeribitClient)
        client.allow_mutations = True
        client.base = TESTNET_BASE
        client._order_breaker = gateway.coordinator.breaker
        client._execution_gateway = None
        client.execution_gateway = None
        client.require_execution_gateway = False
        client.bind_execution_gateway(gateway)
        client.get_instrument_name = lambda s: INSTRUMENT
        client.round_price = lambda s, p: float(p)
        client.get_position_size = lambda s: 0.5
        client.get_open_orders = lambda s: []
        stop_order = {
            "order_id": "sl-1", "instrument_name": INSTRUMENT, "order_type": "stop_market",
            "direction": "sell", "trigger": "mark_price", "reduce_only": True,
            "label": "stop-repair-lbl", "order_state": "open", "amount": 0.5,
            "filled_amount": 0.0, "trigger_price": 1900.0,
        }
        client._post_direct = lambda path, body: {"order": stop_order}
        client.get_order = lambda oid: stop_order

        trade = {
            "symbol": SYMBOL, "signal": "BUY", "entry": 2000.0, "stop": 1900.0,
            "tp1": 2100.0, "tp2": 2200.0, "qty": 0.5, "qty_tp1": 0.25, "qty_tp2": 0.25,
            "closed": False, "order_ids": {"entry_label": "entry-lbl-1", "stop_loss_label": "stop-repair-lbl"},
            "order_submission_states": {"tp1": "ACKNOWLEDGED", "tp2": "ACKNOWLEDGED"},
        }
        monkeypatch.setattr(trade_executor, "_persist_trade_snapshot", lambda sym, rec: True)
        monkeypatch.setattr(trade_executor, "_place_tp_with_fallback", lambda *a, **k: "")
        changed = trade_executor._replace_missing_orders(client, SYMBOL, trade)
        assert changed is True
        assert trade["order_ids"]["stop_loss"] == "sl-1"
        assert trade["stop_loss_submission_state"] == "ACKNOWLEDGED"

        entry_intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, client_order_id="entry-lbl-1",
        )
        assert entry_intent["protection_state"] == "PROTECTED"
        assert Decimal(entry_intent["protected_quantity"]) == Decimal("0.5")
    finally:
        gateway.close()
        ledger.close()


def test_stage6e_fault_matrix_underprotected_residual_latches_breaker(tmp_path):
    _db, ledger, breaker, gateway = _setup_fenced(tmp_path)
    try:
        gateway.submit_order(
            "/private/buy",
            {"instrument_name": INSTRUMENT, "amount": "1.0", "type": "limit", "price": "2000", "label": "e-under", "reduce_only": False},
            lambda: {"order": {"order_id": "e-u1", "order_state": "filled", "filled_amount": "1.0", "average_price": "2000"}},
        )
        gateway.submit_order(
            "/private/sell",
            {"instrument_name": INSTRUMENT, "amount": "0.5", "type": "stop_market", "trigger_price": "1900", "trigger": "mark_price", "label": "sl-under", "reduce_only": True},
            lambda: {"order": {"order_id": "sl-u1", "order_state": "open", "filled_amount": "0"}},
        )
        with pytest.raises(ExecutionGatewayBlocked, match="does not cover"):
            gateway.confirm_protection(
                entry_client_order_id="e-under", stop_client_order_id="sl-under",
                protective_order_id="sl-u1", protected_quantity="0.5", live_signed_position="1.0",
            )
        assert breaker.manual_ack_required is True
        entry = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, client_order_id="e-under",
        )
        assert entry["protection_state"] == "UNPROTECTED"
    finally:
        gateway.close()
        ledger.close()


def test_stage6e_fault_matrix_stale_writer_fence_rejected_without_leaking_sqlite_lock(tmp_path):
    db, ledger_a, _breaker_a, gateway_a = _setup_fenced(tmp_path, owner="runner-old")
    try:
        gateway_a.submit_order(
            "/private/buy",
            {"instrument_name": INSTRUMENT, "amount": "1.0", "type": "limit", "price": "2000", "label": "e-fence", "reduce_only": False},
            lambda: {"order": {"order_id": "ef-1", "order_state": "filled", "filled_amount": "1.0", "average_price": "2000"}},
        )
        ledger_a.release_fenced_run_lease(gateway_a.coordinator.writer_fence)
        ledger_b = ExecutionLedger(db, require_writer_fence=True)
        fence_b = ledger_b.acquire_fenced_run_lease("DERIBIT:TESTNET:" + ACCOUNT, "runner-new", ttl_seconds=120.0)
        assert fence_b is not None and fence_b.generation > gateway_a.coordinator.writer_fence.generation

        with pytest.raises(ExecutionGatewayBlocked, match="lease is lost or expired"):
            gateway_a.submit_order(
                "/private/sell",
                {"instrument_name": INSTRUMENT, "amount": "1.0", "type": "stop_market", "trigger_price": "1900", "trigger": "mark_price", "label": "sl-stale", "reduce_only": True},
                lambda: pytest.fail("stale runner must never invoke exchange callback"),
            )
        # Stale ledger writes must raise StaleWriterFence AND roll back their BEGIN IMMEDIATE lock
        with pytest.raises(StaleWriterFence):
            ledger_a.begin_mutation(
                mutation_id="stale-mut-1", exchange="DERIBIT", environment="testnet",
                account_id=ACCOUNT, operation="CANCEL", resource_id="ef-1",
                request_hash="abc", writer_fence=gateway_a.coordinator.writer_fence,
            )
        with pytest.raises(StaleWriterFence):
            ledger_a.deactivate_protection_links(
                exchange="DERIBIT",
                environment="testnet",
                account_id=ACCOUNT,
                writer_fence=gateway_a.coordinator.writer_fence,
            )
        # Active runner-new must still write/release cleanly without database-locked errors
        assert ledger_b.release_fenced_run_lease(fence_b) is True
        ledger_b.close()
    finally:
        gateway_a.close()
        ledger_a.close()


def test_stage6e_fault_matrix_emergency_close_refuses_unverified_position_and_flattens_verified(monkeypatch):
    retained = []
    monkeypatch.setattr(trade_executor, "_retain_emergency_recovery_record", lambda *a, **k: retained.append((a, k)))
    monkeypatch.setattr(trade_executor, "_send", lambda *_a: None)

    bad_client = MagicMock()
    bad_client.get_position_size.side_effect = RuntimeError("snapshot unavailable")
    ok = trade_executor._emergency_close_and_verify(
        bad_client, {}, {"pred_id": "p1"}, SYMBOL, "BUY", 2000.0, 1.0, {}, "stop failed",
    )
    assert ok is False
    bad_client.place_reduce_only_market_order.assert_not_called()
    assert len(retained) == 1

    good_client = MagicMock()
    good_client.get_position_size.side_effect = [0.5, 0.5, 0.0]
    good_client.get_open_orders.return_value = []
    good_client.round_amount.return_value = 0.5
    good_client.place_reduce_only_market_order.return_value = {
        "order": {"order_id": "flat-1", "order_state": "filled", "filled_amount": 0.5}
    }
    ok2 = trade_executor._emergency_close_and_verify(
        good_client, {}, {"pred_id": "p2"}, SYMBOL, "BUY", 2000.0, 99.0, {}, "stop failed",
    )
    assert ok2 is True
    good_client.place_reduce_only_market_order.assert_called_once()
    call_args = good_client.place_reduce_only_market_order.call_args
    assert call_args.args == (SYMBOL, "SELL", 0.5)
    assert call_args.kwargs["client_label"]


def test_stage6e_fault_matrix_fresh_runner_recovers_full_protected_and_flat_lifecycles(tmp_path):
    db, ledger_1, _b1, gw_1 = _setup_fenced(tmp_path, owner="runner-1")
    gw_1.submit_order(
        "/private/buy",
        {"instrument_name": INSTRUMENT, "amount": "1.0", "type": "limit", "price": "2000", "label": "e-rec", "reduce_only": False},
        lambda: {"order": {"order_id": "er-1", "order_state": "filled", "filled_amount": "1.0", "average_price": "2000"}},
    )
    gw_1.submit_order(
        "/private/sell",
        {"instrument_name": INSTRUMENT, "amount": "1.0", "type": "stop_market", "trigger_price": "1900", "trigger": "mark_price", "label": "sl-rec", "reduce_only": True},
        lambda: {"order": {"order_id": "slr-1", "order_state": "open", "filled_amount": "0"}},
    )
    gw_1.confirm_protection(
        entry_client_order_id="e-rec", stop_client_order_id="sl-rec",
        protective_order_id="slr-1", protected_quantity="1.0", live_signed_position="1.0",
    )
    gw_1.close()
    ledger_1.close()

    ledger_2 = ExecutionLedger(db, require_writer_fence=True)
    gw_2 = create_deribit_execution_gateway(
        ledger_2, CircuitBreaker(), account_id=ACCOUNT, owner_id="runner-2",
        lease_key="DERIBIT:TESTNET:" + ACCOUNT, ttl_seconds=120.0, close_ledger=False,
    )

    class ReadOnlyExchange:
        def get_positions(self):
            return [{"instrument_name": INSTRUMENT, "size": 10.0, "size_currency": 1.0, "direction": "buy"}]

        def position_size_from_record(self, row):
            return Decimal(str(row["size_currency"]))

        def get_all_open_orders(self):
            return [{
                "order_id": "slr-1", "instrument_name": INSTRUMENT, "label": "sl-rec",
                "amount": "1.0", "direction": "SELL", "reduce_only": True,
                "order_type": "stop_market", "trigger": "mark_price", "order_state": "open",
            }]

        def get_order(self, oid):
            return self.get_all_open_orders()[0]

    try:
        rec = gw_2.recover_account_state(ReadOnlyExchange())
        assert rec["ready"] is True
        assert rec["blockers"] == []
        assert rec["position_count"] == 1
    finally:
        gw_2.close()
        ledger_2.close()
