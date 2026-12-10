from __future__ import annotations

from decimal import Decimal

import pytest

from deribit_client import TESTNET_BASE
from deribit_execution_gateway import DeribitExecutionGateway, ExecutionGatewayOutcomeUnknown, create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState, ProtectionInvariantError, IdempotencyConflict
from fill_lifecycle import FillSnapshotError, normalize_trade_snapshot, summarize_trade_snapshot


ACCOUNT = "stage6c-account"
INSTRUMENT = "ETH_USDC-PERPETUAL"


def _raw_trades(order_id: str, *, side: str = "BUY"):
    return [
        {"trade_id": "t-1", "order_id": order_id, "instrument_name": INSTRUMENT,
         "direction": side.lower(), "amount": "0.20", "price": "2500", "fee": "0.010", "fee_currency": "USDC", "timestamp": 100},
        {"trade_id": "t-2", "order_id": order_id, "instrument_name": INSTRUMENT,
         "direction": side.lower(), "amount": "0.20", "price": "2510", "fee": "0.020", "fee_currency": "USDC", "timestamp": 101},
    ]


def _trades(order_id: str, *, side: str = "BUY"):
    return normalize_trade_snapshot(
        _raw_trades(order_id, side=side), expected_order_id=order_id,
        expected_instrument_id=INSTRUMENT, expected_side=side,
        expected_cumulative_quantity="0.40",
    )


def _fenced_ledger(path, owner):
    ledger = ExecutionLedger(path, require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("stage6c-test-lease", owner)
    assert fence is not None
    return ledger, fence


def _create_filled_entry(ledger, fence, *, quantity="1", order_id="entry-1"):
    intent = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
        client_order_id=f"entry-label-{order_id}", instrument_id=INSTRUMENT,
        side="BUY", quantity=quantity, settlement_currency="USDC", payload={"order_type": "limit"},
        writer_fence=fence,
    )
    ledger.transition(intent["intent_id"], OrderState.SUBMITTING, writer_fence=fence)
    ledger.record_acknowledged if False else None
    ledger.transition(intent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id=order_id, writer_fence=fence)
    ledger.record_fill(intent["intent_id"], cumulative_filled_quantity=quantity,
                       average_fill_price="2505", exchange_order_id=order_id, writer_fence=fence)
    return intent


def test_fill_snapshot_normalizes_native_fees_and_rejects_incomplete_or_wrong_identity():
    rows = _trades("order-1")
    summary = summarize_trade_snapshot(rows)
    assert summary["cumulative_filled_quantity"] == "0.40"
    assert Decimal(summary["weighted_average_price"]) == Decimal("2505")
    assert summary["fees_by_currency"] == {"USDC": "0.030"}
    with pytest.raises(FillSnapshotError, match="exactly equal"):
        normalize_trade_snapshot(_raw_trades("order-1")[:1], expected_order_id="order-1", expected_instrument_id=INSTRUMENT,
                                 expected_side="BUY", expected_cumulative_quantity="0.40")
    bad = [dict(_raw_trades("order-1")[0], order_id="other-order")]
    with pytest.raises(FillSnapshotError, match="identity"):
        normalize_trade_snapshot(bad, expected_order_id="order-1", expected_instrument_id=INSTRUMENT,
                                 expected_side="BUY", expected_cumulative_quantity="0.20")


def test_trade_details_are_idempotent_across_in_process_replay_and_fresh_ledger(tmp_path):
    db = tmp_path / "fill-detail-ledger.sqlite3"
    ledger, fence = _fenced_ledger(db, "runner-one")
    intent = _create_filled_entry(ledger, fence, quantity="0.40", order_id="entry-detail-1")
    trades = _trades("entry-detail-1")
    first = ledger.record_fill_details(intent["intent_id"], trades, complete_snapshot=True, writer_fence=fence)
    replay = ledger.record_fill_details(intent["intent_id"], trades, complete_snapshot=True, writer_fence=fence)
    assert first["new_trade_count"] == 2
    assert replay["new_trade_count"] == 0
    assert replay["trade_count"] == 2
    events = [event for event in ledger.events(intent["intent_id"]) if event["event_type"] == "FILL_TRADE_DETAILS"]
    assert len(events) == 1
    ledger.release_fenced_run_lease(fence)
    ledger.close()

    fresh, fresh_fence = _fenced_ledger(db, "runner-two")
    restored = fresh.get_intent(intent["intent_id"])
    assert restored["filled_quantity"] == "0.40"
    replay_after_restart = fresh.record_fill_details(intent["intent_id"], trades, complete_snapshot=True, writer_fence=fresh_fence)
    assert replay_after_restart["new_trade_count"] == 0
    assert replay_after_restart["fees_by_currency"] == {"USDC": "0.030"}
    fresh.release_fenced_run_lease(fresh_fence)
    fresh.close()


def test_trade_snapshot_requires_native_fee_currency_for_cost_accounting():
    no_fee = [dict(_raw_trades("order-fee-missing")[0])]
    no_fee[0].pop("fee")
    with pytest.raises(FillSnapshotError, match="fee and native fee currency are required"):
        normalize_trade_snapshot(
            no_fee, expected_order_id="order-fee-missing",
            expected_instrument_id=INSTRUMENT, expected_side="BUY",
            expected_cumulative_quantity="0.20",
        )


def test_ledger_rejects_fill_details_without_native_fee_evidence(tmp_path):
    ledger, fence = _fenced_ledger(tmp_path / "fill-no-fee.sqlite3", "runner-one")
    try:
        intent = _create_filled_entry(ledger, fence, quantity="0.20", order_id="entry-no-fee")
        raw = _raw_trades("entry-no-fee")[0]
        trade = {
            "trade_id": raw["trade_id"], "order_id": raw["order_id"],
            "instrument_id": INSTRUMENT, "side": "BUY",
            "amount": raw["amount"], "price": raw["price"],
        }
        with pytest.raises(ValueError, match="fee and native fee currency"):
            ledger.record_fill_details(intent["intent_id"], [trade], writer_fence=fence)
    finally:
        ledger.release_fenced_run_lease(fence)
        ledger.close()


def test_trade_id_reuse_with_changed_fee_is_an_idempotency_conflict(tmp_path):
    ledger, fence = _fenced_ledger(tmp_path / "fill-conflict.sqlite3", "runner-one")
    try:
        intent = _create_filled_entry(ledger, fence, quantity="0.40", order_id="entry-detail-2")
        trades = _trades("entry-detail-2")
        ledger.record_fill_details(intent["intent_id"], trades, writer_fence=fence)
        changed = [dict(row) for row in trades]
        changed[0]["fee"] = "0.999"
        with pytest.raises(IdempotencyConflict):
            ledger.record_fill_details(intent["intent_id"], changed, writer_fence=fence)
    finally:
        ledger.release_fenced_run_lease(fence)
        ledger.close()


def test_trade_details_cannot_exceed_durable_fill_or_be_marked_complete_when_short(tmp_path):
    ledger, fence = _fenced_ledger(tmp_path / "fill-quantity.sqlite3", "runner-one")
    try:
        intent = _create_filled_entry(ledger, fence, quantity="0.40", order_id="entry-detail-3")
        trade = _trades("entry-detail-3")[0]
        with pytest.raises(ProtectionInvariantError, match="does not equal"):
            ledger.record_fill_details(intent["intent_id"], [trade], complete_snapshot=True, writer_fence=fence)
        too_much = [dict(trade, amount="0.50")]
        with pytest.raises(ProtectionInvariantError, match="exceed durable"):
            ledger.record_fill_details(intent["intent_id"], too_much, complete_snapshot=True, writer_fence=fence)
    finally:
        ledger.release_fenced_run_lease(fence)
        ledger.close()


def test_gateway_persists_complete_fill_details_before_returning_acknowledged_response(tmp_path):
    ledger, _ = _fenced_ledger(tmp_path / "gateway-fill.sqlite3", "runner-one")
    gateway = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id=ACCOUNT, owner_id="runner-one",
        lease_key="stage6c-gateway-lease", close_ledger=False,
    )

    class FakeClient:
        allow_mutations = True
        base = TESTNET_BASE

        def get_user_trades_by_order(self, order_id, *, historical=False, strict=True):
            return [
                {"trade_id": "g-1", "order_id": order_id, "instrument_name": INSTRUMENT,
                 "direction": "buy", "amount": "0.40", "price": "2505", "fee": "0.02",
                 "fee_currency": "USDC", "timestamp": 10}
            ]

    client = FakeClient()
    gateway.bind_exchange_client(client)
    body = {"instrument_name": INSTRUMENT, "amount": "0.40", "type": "limit", "label": "gateway-fill-001", "reduce_only": False}
    response = {"order": {"order_id": "gateway-order-1", "order_state": "filled", "filled_amount": "0.40", "average_price": "2505"}}
    try:
        gateway.submit_order("/private/buy", body, lambda: response)
        intent = ledger.get_intent_by_client_order_id(exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, client_order_id="gateway-fill-001")
        assert intent["state"] == OrderState.FILLED.value
        events = [event for event in ledger.events(intent["intent_id"]) if event["event_type"] == "FILL_TRADE_DETAILS"]
        assert len(events) == 1
        import json
        detail_payload = json.loads(events[0]["payload_json"])
        assert detail_payload["summary"]["fees_by_currency"] == {"USDC": "0.02"}
    finally:
        gateway.close()
        ledger.close()


def test_restart_recovery_merges_partial_fill_and_trade_details_from_exact_label(tmp_path):
    db = tmp_path / "fresh-runner-recovery.sqlite3"
    first, fence = _fenced_ledger(db, "runner-before-crash")
    intent = first.create_intent(
        exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
        client_order_id="recover-label-001", instrument_id=INSTRUMENT, side="BUY",
        quantity="1.00", settlement_currency="USDC", payload={"order_type": "limit"}, writer_fence=fence,
    )
    first.transition(intent["intent_id"], OrderState.SUBMITTING, writer_fence=fence)
    first.transition(intent["intent_id"], OrderState.UNKNOWN, event_type="SIMULATED_RUNNER_LOSS", writer_fence=fence)
    first.release_fenced_run_lease(fence)
    first.close()

    fresh, fresh_fence = _fenced_ledger(db, "runner-after-restart")
    gateway = DeribitExecutionGateway(
        __import__("execution_coordinator").ExecutionCoordinator(
            fresh, CircuitBreaker(), exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, writer_fence=fresh_fence
        ),
    )

    class ReadOnlyExchange:
        allow_mutations = True
        base = TESTNET_BASE

        def get_positions(self):
            return [{"instrument_name": INSTRUMENT, "size": 3.0, "size_currency": 0.30, "direction": "buy"}]

        def position_size_from_record(self, row):
            return Decimal(str(row["size_currency"])) if row["direction"] == "buy" else -Decimal(str(row["size_currency"]))

        def get_all_open_orders(self):
            return [{"order_id": "late-ack-order", "instrument_name": INSTRUMENT, "label": "recover-label-001",
                     "amount": "1.00", "direction": "BUY", "reduce_only": False, "order_type": "limit", "order_state": "partially_filled", "filled_amount": "0.30", "average_price": "2500"}]

        def get_open_orders_by_label(self, currency, label):
            return self.get_all_open_orders()

        def get_order_state_by_label(self, currency, label):
            return self.get_all_open_orders()

        def get_user_trades_by_order(self, order_id, *, historical=False, strict=True):
            return [{"trade_id": "late-fill-1", "order_id": order_id, "instrument_name": INSTRUMENT,
                     "direction": "buy", "amount": "0.30", "price": "2500", "fee": "0.015",
                     "fee_currency": "USDC", "timestamp": 20}]

    exchange = ReadOnlyExchange()
    gateway.bind_exchange_client(exchange)
    try:
        result = gateway.recover_account_state(exchange)
        restored = fresh.get_intent(intent["intent_id"])
        assert restored["state"] == OrderState.PARTIALLY_FILLED.value
        assert restored["exchange_order_id"] == "late-ack-order"
        assert restored["filled_quantity"] == "0.30"
        details = [event for event in fresh.events(intent["intent_id"]) if event["event_type"] == "FILL_TRADE_DETAILS"]
        assert len(details) == 1
        assert result["ready"] is False  # protection/terminal gates intentionally still block
        assert any("live_position_parent_ambiguous" in blocker for blocker in result["blockers"])
    finally:
        gateway.close()
        fresh.release_fenced_run_lease(fresh_fence)
        fresh.close()


def test_incremental_cumulative_fill_snapshots_append_only_new_trade_ids(tmp_path):
    ledger, fence = _fenced_ledger(tmp_path / "incremental-fills.sqlite3", "runner-one")
    try:
        intent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="incremental-entry", instrument_id=INSTRUMENT, side="BUY",
            quantity="1.00", settlement_currency="USDC", writer_fence=fence,
        )
        ledger.transition(intent["intent_id"], OrderState.SUBMITTING, writer_fence=fence)
        ledger.transition(intent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="incremental-order", writer_fence=fence)
        ledger.record_fill(intent["intent_id"], cumulative_filled_quantity="0.20", average_fill_price="2500", exchange_order_id="incremental-order", writer_fence=fence)
        first_trade = _trades("incremental-order")[0]
        first = ledger.record_fill_details(intent["intent_id"], [first_trade], writer_fence=fence)
        assert first["new_trade_count"] == 1

        ledger.record_fill(intent["intent_id"], cumulative_filled_quantity="0.40", average_fill_price="2505", exchange_order_id="incremental-order", writer_fence=fence)
        complete = _trades("incremental-order")
        second = ledger.record_fill_details(intent["intent_id"], complete, writer_fence=fence)
        replay = ledger.record_fill_details(intent["intent_id"], complete, writer_fence=fence)
        assert second["new_trade_count"] == 1
        assert second["trade_count"] == 2
        assert second["fees_by_currency"] == {"USDC": "0.030"}
        assert replay["new_trade_count"] == 0
        events = [event for event in ledger.events(intent["intent_id"]) if event["event_type"] == "FILL_TRADE_DETAILS"]
        assert len(events) == 2
    finally:
        ledger.release_fenced_run_lease(fence)
        ledger.close()


def test_partial_exit_allocation_resumes_after_fresh_ledger_restart(tmp_path):
    db = tmp_path / "partial-exit-restart.sqlite3"
    ledger, fence = _fenced_ledger(db, "runner-one")
    parent = _create_filled_entry(ledger, fence, quantity="1.00", order_id="parent-entry")
    child = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
        client_order_id="partial-exit-child", instrument_id=INSTRUMENT, side="SELL",
        quantity="0.60", settlement_currency="USDC", reduce_only=True, writer_fence=fence,
    )
    ledger.transition(child["intent_id"], OrderState.SUBMITTING, writer_fence=fence)
    ledger.transition(child["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="child-exit-order", writer_fence=fence)
    ledger.link_exit_order(parent["intent_id"], child["intent_id"], writer_fence=fence)
    ledger.record_fill(child["intent_id"], cumulative_filled_quantity="0.20", average_fill_price="2510", exchange_order_id="child-exit-order", writer_fence=fence)
    first = ledger.apply_exit_fill(child["intent_id"], "0.20", writer_fence=fence)
    repeated = ledger.apply_exit_fill(child["intent_id"], "0.20", writer_fence=fence)
    assert Decimal(first["required_protection_quantity"]) == Decimal("0.8")
    assert Decimal(repeated["required_protection_quantity"]) == Decimal("0.8")
    ledger.release_fenced_run_lease(fence)
    ledger.close()

    fresh, fresh_fence = _fenced_ledger(db, "runner-two")
    try:
        fresh.record_fill(child["intent_id"], cumulative_filled_quantity="0.60", average_fill_price="2512", exchange_order_id="child-exit-order", writer_fence=fresh_fence)
        updated = fresh.apply_exit_fill(child["intent_id"], "0.60", writer_fence=fresh_fence)
        link = fresh.get_exit_link(child["intent_id"])
        assert Decimal(link["applied_filled_quantity"]) == Decimal("0.6")
        assert Decimal(updated["required_protection_quantity"]) == Decimal("0.4")
    finally:
        fresh.release_fenced_run_lease(fresh_fence)
        fresh.close()


def test_gateway_merges_recent_and_historical_trades_when_order_spans_24h(tmp_path):
    calls = []

    class SplitWindowClient:
        allow_mutations = True
        base = TESTNET_BASE

        def get_user_trades_by_order(self, order_id, *, historical=False, strict=True):
            calls.append(bool(historical))
            if historical:
                return [{
                    "trade_id": "old-fill", "order_id": order_id,
                    "instrument_name": INSTRUMENT, "direction": "buy",
                    "amount": "0.20", "price": "2490", "fee": "0.01",
                    "fee_currency": "USDC", "timestamp": 1,
                }]
            return [{
                "trade_id": "recent-fill", "order_id": order_id,
                "instrument_name": INSTRUMENT, "direction": "buy",
                "amount": "0.20", "price": "2510", "fee": "0.02",
                "fee_currency": "USDC", "timestamp": 2,
            }]

    ledger, fence = _fenced_ledger(tmp_path / "split-window.sqlite3", "runner-one")
    gateway = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id=ACCOUNT, owner_id="runner-one",
        lease_key="stage6c-split-window", close_ledger=False,
    )
    try:
        gateway.bind_exchange_client(SplitWindowClient())
        intent = {"intent_id": "split-window-intent", "instrument_id": INSTRUMENT, "side": "BUY"}
        rows = gateway._fill_snapshot(intent, "split-window-order", Decimal("0.40"))
        assert calls == [False, True]
        assert {row["trade_id"] for row in rows} == {"old-fill", "recent-fill"}
        assert summarize_trade_snapshot(rows)["fees_by_currency"] == {"USDC": "0.03"}
    finally:
        gateway.close()
        ledger.release_fenced_run_lease(fence)
        ledger.close()


def test_gateway_uses_recent_trade_store_first_and_historical_only_as_fallback(tmp_path):
    gateway_calls = []

    class RecentThenHistoricalClient:
        allow_mutations = True
        base = TESTNET_BASE

        def get_user_trades_by_order(self, order_id, *, historical=False, strict=True):
            gateway_calls.append(bool(historical))
            if not historical:
                return []
            return [{
                "trade_id": "historic-fill-1", "order_id": order_id,
                "instrument_name": INSTRUMENT, "direction": "buy",
                "amount": "0.40", "price": "2505", "fee": "0.02",
                "fee_currency": "USDC", "timestamp": 10,
            }]

    ledger, fence = _fenced_ledger(tmp_path / "history-fallback.sqlite3", "runner-one")
    gateway = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id=ACCOUNT, owner_id="runner-one",
        lease_key="stage6c-history-fallback", close_ledger=False,
    )
    try:
        gateway.bind_exchange_client(RecentThenHistoricalClient())
        intent = {"intent_id": "historic-intent", "instrument_id": INSTRUMENT, "side": "BUY"}
        rows = gateway._fill_snapshot(intent, "historic-order", Decimal("0.40"))
        assert gateway_calls == [False, False, False, True]
        assert rows and rows[0]["trade_id"] == "historic-fill-1"
    finally:
        gateway.close()
        ledger.release_fenced_run_lease(fence)
        ledger.close()
