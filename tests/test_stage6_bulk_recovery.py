from __future__ import annotations

from unittest.mock import Mock

import pytest

from deribit_client import DeribitClient, OpenOrdersQueryError, PositionQueryError
from deribit_execution_gateway import DeribitExecutionGateway, ExecutionGatewayBlocked
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState, ProtectionInvariantError
from execution_coordinator import ExecutionCoordinator


ACCOUNT = "batch6-recovery-account"
INSTRUMENT = "ETH_USDC-PERPETUAL"


def make_gateway(tmp_path, *, account=ACCOUNT, breaker=None):
    ledger = ExecutionLedger(tmp_path / "batch6.sqlite3", require_writer_fence=True)
    breaker = breaker or CircuitBreaker(failure_threshold=1)
    fence = ledger.acquire_fenced_run_lease("stage6-test-lease", "stage6-test-runner")
    assert fence is not None
    coordinator = ExecutionCoordinator(
        ledger, breaker, exchange="DERIBIT", environment="testnet", account_id=account,
        writer_fence=fence,
    )
    gateway = DeribitExecutionGateway(coordinator)
    return ledger, breaker, gateway


def submit(gateway, *, label, side, quantity, reduce_only=False, order_type="limit", order_id, state="filled", filled=None):
    path = "/private/buy" if side == "BUY" else "/private/sell"
    body = {
        "instrument_name": INSTRUMENT,
        "amount": str(quantity),
        "type": order_type,
        "label": label,
        "reduce_only": reduce_only,
        "trigger": "mark_price" if order_type == "stop_market" else None,
        "trigger_price": "1900" if order_type == "stop_market" else None,
    }
    if filled is None:
        filled = quantity if state == "filled" else 0
    response = {
        "order": {
            "order_id": order_id,
            "order_state": state,
            "filled_amount": str(filled),
            "average_price": "2500" if filled else None,
        }
    }
    gateway.submit_order(path, body, lambda: response)
    return response["order"]


def live_client(gateway, *, signed_quantity, orders):
    class FakeClient:
        def get_positions(self):
            if signed_quantity == 0:
                return []
            return [{
                "instrument_name": INSTRUMENT,
                "size": abs(signed_quantity) * 10,
                "size_currency": abs(signed_quantity),
                "direction": "buy" if signed_quantity > 0 else "sell",
            }]

        def position_size_from_record(self, row):
            amount = float(row["size_currency"])
            return amount if row["direction"] == "buy" else -amount

        def get_all_open_orders(self):
            return list(orders)

        def get_order(self, order_id):
            row = next((x for x in orders if str(x["order_id"]) == str(order_id)), None)
            if row is None:
                return {"order_id": str(order_id), "order_state": "not_found"}
            gateway.observe_order_state(row)
            return row

    return FakeClient()


def test_signed_short_position_is_accepted_and_protection_is_persisted(tmp_path):
    ledger, breaker, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="short-entry", side="SELL", quantity="1", order_id="entry-short")
        submit(
            gateway, label="short-stop", side="BUY", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-short", state="open", filled="0",
        )
        protected = gateway.confirm_protection(
            entry_client_order_id="short-entry", stop_client_order_id="short-stop",
            protective_order_id="stop-short", protected_quantity="1", live_signed_position="-0.75",
        )
        assert protected["required_protection_quantity"] == "0.75"
        assert protected["protected_quantity"] == "1"
        assert protected["protection_state"] == "PROTECTED"
    finally:
        gateway.close(); ledger.close()


def test_invalid_signed_position_marks_entry_unprotected_and_latches_breaker(tmp_path):
    ledger, breaker, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="long-entry", side="BUY", quantity="1", order_id="entry-long")
        submit(
            gateway, label="long-stop", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-long", state="open", filled="0",
        )
        with pytest.raises(ExecutionGatewayBlocked):
            gateway.confirm_protection(
                entry_client_order_id="long-entry", stop_client_order_id="long-stop",
                protective_order_id="stop-long", protected_quantity="1", live_signed_position="-0.5",
            )
        entry = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="long-entry",
        )
        assert entry["protection_state"] == "UNPROTECTED"
        assert breaker.manual_ack_required is True
    finally:
        gateway.close(); ledger.close()


@pytest.mark.parametrize(
    ("entry_side", "stop_side"),
    [("BUY", "SELL"), ("SELL", "BUY")],
)
def test_zero_live_position_cannot_be_marked_protected_for_either_direction(
    tmp_path, entry_side, stop_side
):
    ledger, breaker, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="zero-entry", side=entry_side, quantity="1", order_id="zero-entry")
        submit(
            gateway, label="zero-stop", side=stop_side, quantity="1", reduce_only=True,
            order_type="stop_market", order_id="zero-stop", state="open", filled="0",
        )
        with pytest.raises(ExecutionGatewayBlocked, match="non-zero"):
            gateway.confirm_protection(
                entry_client_order_id="zero-entry", stop_client_order_id="zero-stop",
                protective_order_id="zero-stop", protected_quantity="1", live_signed_position="0",
            )
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="zero-entry",
        )
        assert parent["protection_state"] == "UNPROTECTED"
        assert breaker.manual_ack_required is True
    finally:
        gateway.close(); ledger.close()


def test_partial_exit_fill_is_idempotent_and_residual_protection_uses_remaining_quantity(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry", side="BUY", quantity="1", order_id="entry-1")
        submit(
            gateway, label="stop", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-1", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry", stop_client_order_id="stop",
            protective_order_id="stop-1", protected_quantity="1", live_signed_position="1",
        )
        submit(
            gateway, label="tp1", side="SELL", quantity="0.6", reduce_only=True,
            order_id="tp1-order", state="partially_filled", filled="0.25",
        )
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, client_order_id="entry",
        )
        child = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT, client_order_id="tp1",
        )
        assert parent["required_protection_quantity"] == "0.75"
        assert parent["protection_state"] == "REQUIRED"
        assert ledger.apply_exit_fill(child["intent_id"], "0.25", **gateway._lease_kwargs())["required_protection_quantity"] == "0.75"
        gateway.confirm_protection(
            entry_client_order_id="entry", stop_client_order_id="stop",
            protective_order_id="stop-1", protected_quantity="1", live_signed_position="0.75",
        )
        parent = ledger.get_intent(parent["intent_id"])
        assert parent["required_protection_quantity"] == "0.75"
        assert parent["protection_state"] == "PROTECTED"
        assert ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id=ACCOUNT) == []
    finally:
        gateway.close(); ledger.close()


def test_exit_overfill_is_rejected_without_decreasing_parent_below_zero(tmp_path):
    ledger = ExecutionLedger(tmp_path / "exit-overfill.sqlite3", require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("exit-overfill", "exit-overfill-runner")
    assert fence is not None
    fence_kw = {"writer_fence": fence}
    try:
        parent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="parent", instrument_id=INSTRUMENT, side="BUY", quantity="1",
            settlement_currency="USDC", **fence_kw,
        )
        ledger.transition(parent["intent_id"], OrderState.SUBMITTING, **fence_kw)
        ledger.transition(parent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="entry-1", **fence_kw)
        ledger.record_fill(parent["intent_id"], cumulative_filled_quantity="1", average_fill_price="2500", **fence_kw)
        child = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="child", instrument_id=INSTRUMENT, side="SELL", quantity="1.2",
            settlement_currency="USDC", reduce_only=True, **fence_kw,
        )
        ledger.transition(child["intent_id"], OrderState.SUBMITTING, **fence_kw)
        ledger.transition(child["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="exit-1", **fence_kw)
        ledger.record_fill(child["intent_id"], cumulative_filled_quantity="1.2", average_fill_price="2490", **fence_kw)
        ledger.link_exit_order(parent["intent_id"], child["intent_id"], **fence_kw)
        with pytest.raises(ProtectionInvariantError, match="exceeds remaining"):
            ledger.apply_exit_fill(child["intent_id"], "1.2", **fence_kw)
        assert ledger.get_intent(parent["intent_id"])["required_protection_quantity"] == "1"
    finally:
        ledger.close()


def test_recovery_reconciles_live_short_position_and_existing_stop_without_mutations(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-short", side="SELL", quantity="1", order_id="entry-short")
        stop = submit(
            gateway, label="stop-short", side="BUY", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-short", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-short", stop_client_order_id="stop-short",
            protective_order_id="stop-short", protected_quantity="1", live_signed_position="-1",
        )
        exchange_stop = {
            **stop, "instrument_name": INSTRUMENT, "label": "stop-short", "direction": "buy",
            "amount": "1", "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
        }
        client = live_client(gateway, signed_quantity=-1, orders=[exchange_stop])
        report = gateway.recover_account_state(client)
        assert report["ready"] is True, report
        assert report["position_count"] == 1
        assert report["open_order_count"] == 1
    finally:
        gateway.close(); ledger.close()


def test_recovery_blocks_incomplete_position_snapshot(tmp_path):
    ledger, breaker, gateway = make_gateway(tmp_path)
    try:
        class BrokenClient:
            def get_positions(self):
                raise PositionQueryError("incomplete", failed_currencies=("BTC",))
            def get_all_open_orders(self):
                return []
        report = gateway.recover_account_state(BrokenClient())
        assert report["ready"] is False
        assert "complete_exchange_snapshot_unavailable" in report["blockers"][0]
        assert breaker.manual_ack_required is True
    finally:
        gateway.close(); ledger.close()


def test_account_wide_open_orders_requires_every_currency_query_to_succeed():
    client = DeribitClient.__new__(DeribitClient)
    client._get = Mock(side_effect=[
        [{"order_id": "1", "instrument_name": INSTRUMENT, "label": "x"}],
        RuntimeError("sensitive response"),
        [],
    ])
    with pytest.raises(OpenOrdersQueryError, match="BTC") as exc:
        client.get_all_open_orders()
    assert "sensitive response" not in str(exc.value)
    assert client._get.call_count == 3


def test_recovery_verifies_partial_exit_against_reduced_position_and_original_reduce_only_stop(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-partial", side="BUY", quantity="1", order_id="entry-p")
        submit(
            gateway, label="stop-partial", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-p", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-partial", stop_client_order_id="stop-partial",
            protective_order_id="stop-p", protected_quantity="1", live_signed_position="1",
        )
        submit(
            gateway, label="tp-partial", side="SELL", quantity="0.6", reduce_only=True,
            order_id="tp-p", state="partially_filled", filled="0.25",
        )
        rows = [
            {"order_id": "stop-p", "order_state": "open", "filled_amount": "0",
             "instrument_name": INSTRUMENT, "label": "stop-partial", "direction": "sell",
             "amount": "1", "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price"},
            {"order_id": "tp-p", "order_state": "partially_filled", "filled_amount": "0.25",
             "average_price": "2490", "instrument_name": INSTRUMENT, "label": "tp-partial",
             "direction": "sell", "amount": "0.6", "reduce_only": True, "order_type": "limit"},
        ]
        report = gateway.recover_account_state(live_client(gateway, signed_quantity=0.75, orders=rows))
        assert report["ready"] is True, report
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="entry-partial",
        )
        assert parent["required_protection_quantity"] == "0.75"
        assert parent["protected_quantity"] == "1"
        assert parent["protection_state"] == "PROTECTED"
    finally:
        gateway.close(); ledger.close()


def test_recovery_marks_flat_only_after_full_exit_and_stop_terminal_evidence(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-flat", side="BUY", quantity="1", order_id="entry-flat")
        submit(
            gateway, label="stop-flat", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-flat", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-flat", stop_client_order_id="stop-flat",
            protective_order_id="stop-flat", protected_quantity="1", live_signed_position="1",
        )
        submit(
            gateway, label="exit-flat", side="SELL", quantity="1", reduce_only=True,
            order_id="exit-flat", state="filled", filled="1",
        )

        class FlatClient:
            def get_positions(self):
                return []
            def position_size_from_record(self, row):
                raise AssertionError("No position rows expected")
            def get_all_open_orders(self):
                return []
            def get_order(self, order_id):
                row = {
                    "order_id": order_id, "order_state": "cancelled", "filled_amount": "0",
                    "instrument_name": INSTRUMENT, "label": "stop-flat", "direction": "sell",
                    "amount": "1", "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
                }
                gateway.observe_order_state(row)
                return row

        report = gateway.recover_account_state(FlatClient())
        assert report["ready"] is True, report
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="entry-flat",
        )
        assert parent["required_protection_quantity"] == "0"
        assert parent["protection_state"] == "FLAT_VERIFIED"
    finally:
        gateway.close(); ledger.close()


def test_recovery_blocks_open_order_identity_mismatch(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-mismatch", side="BUY", quantity="1", order_id="entry-m")
        stop = submit(
            gateway, label="stop-mismatch", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-m", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-mismatch", stop_client_order_id="stop-mismatch",
            protective_order_id="stop-m", protected_quantity="1", live_signed_position="1",
        )
        bad = {
            **stop, "instrument_name": INSTRUMENT, "label": "stop-mismatch", "direction": "buy",
            "amount": "1", "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
        }
        report = gateway.recover_account_state(live_client(gateway, signed_quantity=1, orders=[bad]))
        assert report["ready"] is False
        assert any("exchange_order_identity_mismatch" in item for item in report["blockers"])
    finally:
        gateway.close(); ledger.close()


def test_sqlite_legacy_schema_upgrade_backfills_required_protection_once(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.sqlite3"
    ledger = ExecutionLedger(path, require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("legacy-schema", "legacy-schema-runner")
    fence_kw = {"writer_fence": fence}
    parent = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
        client_order_id="legacy-parent", instrument_id=INSTRUMENT, side="BUY", quantity="1",
        settlement_currency="USDC", **fence_kw,
    )
    ledger.transition(parent["intent_id"], OrderState.SUBMITTING, **fence_kw)
    ledger.transition(parent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="legacy-entry", **fence_kw)
    ledger.record_fill(parent["intent_id"], cumulative_filled_quantity="1", average_fill_price="2500", **fence_kw)
    ledger.release_fenced_run_lease(fence)
    ledger.close()

    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE order_intents DROP COLUMN required_protection_quantity")
        connection.commit()

    upgraded = ExecutionLedger(path, require_writer_fence=True)
    upgraded_fence = upgraded.acquire_fenced_run_lease("legacy-schema", "legacy-schema-upgrade-runner")
    assert upgraded_fence is not None
    try:
        record = upgraded.get_intent(parent["intent_id"])
        assert record["required_protection_quantity"] == "1"
    finally:
        upgraded.close()


def test_reduce_only_submission_without_unique_parent_leaves_no_unresolved_child(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        with pytest.raises(Exception, match="exactly one durable filled parent"):
            submit(
                gateway, label="orphan-exit", side="SELL", quantity="0.2",
                reduce_only=True, order_id="never-sent", state="filled", filled="0.2",
            )
        orphan = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="orphan-exit",
        )
        assert orphan is None
        assert ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id=ACCOUNT) == []
    finally:
        gateway.close(); ledger.close()


def test_recovery_allocates_legacy_unlinked_partial_exit_before_protection_check(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-legacy", side="BUY", quantity="1", order_id="entry-legacy")
        stop = submit(
            gateway, label="stop-legacy", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-legacy", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-legacy", stop_client_order_id="stop-legacy",
            protective_order_id="stop-legacy", protected_quantity="1", live_signed_position="1",
        )
        # Model an older release that persisted a reduce-only child but did not
        # yet have execution_exit_links. Recovery must link and allocate it once.
        legacy = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="legacy-tp", instrument_id=INSTRUMENT, side="SELL", quantity="0.4",
            settlement_currency="USDC", reduce_only=True, **gateway._lease_kwargs(),
        )
        ledger.transition(legacy["intent_id"], OrderState.SUBMITTING, **gateway._lease_kwargs())
        ledger.transition(legacy["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="legacy-tp-id", **gateway._lease_kwargs())
        ledger.record_fill(
            legacy["intent_id"], cumulative_filled_quantity="0.2", average_fill_price="2510",
            **gateway._lease_kwargs(),
        )
        ledger.transition(legacy["intent_id"], OrderState.CANCELLED, **gateway._lease_kwargs())

        exchange_stop = {
            **stop, "instrument_name": INSTRUMENT, "label": "stop-legacy", "direction": "sell",
            "amount": "1", "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
        }
        report = gateway.recover_account_state(
            live_client(gateway, signed_quantity=0.8, orders=[exchange_stop])
        )
        assert report["ready"] is True, report
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="entry-legacy",
        )
        link = ledger.get_exit_link(legacy["intent_id"])
        assert link["parent_intent_id"] == parent["intent_id"]
        assert link["applied_filled_quantity"] == "0.2"
        assert parent["required_protection_quantity"] == "0.8"
        assert parent["protection_state"] == "PROTECTED"
    finally:
        gateway.close(); ledger.close()


def test_recovery_accepts_partial_stop_only_when_remaining_quantity_covers_residual(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="entry-stop-partial", side="BUY", quantity="1", order_id="entry-stop-partial")
        stop = submit(
            gateway, label="stop-partial", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="stop-partial", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="entry-stop-partial", stop_client_order_id="stop-partial",
            protective_order_id="stop-partial", protected_quantity="1", live_signed_position="1",
        )
        partial_stop = {
            **stop, "order_state": "partially_filled", "filled_amount": "0.2",
            "average_price": "2490", "instrument_name": INSTRUMENT,
            "label": "stop-partial", "direction": "sell", "amount": "1",
            "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
        }
        report = gateway.recover_account_state(
            live_client(gateway, signed_quantity=0.8, orders=[partial_stop])
        )
        assert report["ready"] is True, report
        parent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="entry-stop-partial",
        )
        stop_intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="stop-partial",
        )
        assert stop_intent["state"] == OrderState.PARTIALLY_FILLED.value
        assert stop_intent["filled_quantity"] == "0.2"
        assert parent["required_protection_quantity"] == "0.8"
        assert parent["protected_quantity"] == "0.8"
        assert parent["protection_state"] == "PROTECTED"
    finally:
        gateway.close(); ledger.close()


def test_get_all_open_orders_requires_complete_supported_currency_snapshots():
    client = DeribitClient.__new__(DeribitClient)
    calls = []
    payload = {
        "USDC": [{"order_id": "u1", "instrument_name": "ETH_USDC-PERPETUAL"}],
        "BTC": [],
        "ETH": [{"order_id": "e1", "instrument_name": "ETH- PERPETUAL"}],
    }

    def fetch(path, params):
        assert path == "/private/get_open_orders_by_currency"
        calls.append(params["currency"])
        assert params["kind"] == "future"
        assert params["type"] == "all"
        return payload[params["currency"]]

    client._get = Mock(side_effect=fetch)
    result = client.get_all_open_orders()
    assert calls == ["USDC", "BTC", "ETH"]
    assert [row["order_id"] for row in result] == ["u1", "e1"]


def test_get_all_open_orders_fails_closed_on_any_currency_failure_or_duplicate_id():
    client = DeribitClient.__new__(DeribitClient)

    def fail_one(_path, params):
        if params["currency"] == "BTC":
            raise TimeoutError("private detail must not leak")
        return []

    client._get = Mock(side_effect=fail_one)
    with pytest.raises(OpenOrdersQueryError, match="BTC:TimeoutError") as exc:
        client.get_all_open_orders()
    assert "private detail" not in str(exc.value)

    payloads = {
        "USDC": [{"order_id": "first", "instrument_name": "ETH_USDC-PERPETUAL"}],
        "BTC": [],
        "ETH": [{"order_id": "first", "instrument_name": "ETH_USDC-PERPETUAL"}],
    }
    client._get = Mock(side_effect=lambda _path, params: payloads[params["currency"]])
    with pytest.raises(OpenOrdersQueryError, match="ETH:DuplicateOrderId"):
        client.get_all_open_orders()


def test_fresh_runner_recovers_partial_exit_and_protection_from_shared_sqlite_only(tmp_path):
    db_path = tmp_path / "fresh-runner.sqlite3"
    ledger_one = ExecutionLedger(db_path, require_writer_fence=True)
    fence_one = ledger_one.acquire_fenced_run_lease("fresh-runner", "runner-one")
    assert fence_one is not None
    breaker_one = CircuitBreaker()
    coordinator_one = ExecutionCoordinator(
        ledger_one, breaker_one, exchange="DERIBIT", environment="testnet",
        account_id=ACCOUNT, writer_fence=fence_one,
    )
    gateway_one = DeribitExecutionGateway(coordinator_one)
    try:
        submit(gateway_one, label="fresh-entry", side="BUY", quantity="1", order_id="fresh-entry-id")
        stop = submit(
            gateway_one, label="fresh-stop", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="fresh-stop-id", state="open", filled="0",
        )
        gateway_one.confirm_protection(
            entry_client_order_id="fresh-entry", stop_client_order_id="fresh-stop",
            protective_order_id="fresh-stop-id", protected_quantity="1", live_signed_position="1",
        )
        tp = submit(
            gateway_one, label="fresh-tp1", side="SELL", quantity="0.6", reduce_only=True,
            order_id="fresh-tp1-id", state="partially_filled", filled="0.25",
        )
        assert tp["filled_amount"] == "0.25"
        parent = ledger_one.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="fresh-entry",
        )
        assert parent["required_protection_quantity"] == "0.75"
    finally:
        ledger_one.release_fenced_run_lease(fence_one)
        ledger_one.close()

    # A new local runner has no old Python objects or in-memory state. It gets a
    # higher generation and reconstructs from the canonical durable ledger.
    ledger_two = ExecutionLedger(db_path, require_writer_fence=True)
    fence_two = ledger_two.acquire_fenced_run_lease("fresh-runner", "runner-two")
    assert fence_two is not None
    assert fence_two.generation > fence_one.generation
    breaker_two = CircuitBreaker()
    coordinator_two = ExecutionCoordinator(
        ledger_two, breaker_two, exchange="DERIBIT", environment="testnet",
        account_id=ACCOUNT, writer_fence=fence_two,
    )
    gateway_two = DeribitExecutionGateway(coordinator_two)
    exchange_orders = [
        {
            **stop, "instrument_name": INSTRUMENT, "label": "fresh-stop", "direction": "sell",
            "amount": "1", "filled_amount": "0", "reduce_only": True,
            "order_type": "stop_market", "trigger": "mark_price",
        },
        {
            **tp, "instrument_name": INSTRUMENT, "label": "fresh-tp1", "direction": "sell",
            "amount": "0.6", "filled_amount": "0.25", "reduce_only": True,
            "order_type": "limit",
        },
    ]

    class FreshRunnerReadOnlyClient:
        def __init__(self):
            self.read_calls = []

        def get_positions(self):
            self.read_calls.append("positions")
            return [{
                "instrument_name": INSTRUMENT, "size": 7.5,
                "size_currency": 0.75, "direction": "buy",
            }]

        def position_size_from_record(self, row):
            return float(row["size_currency"]) if row["direction"] == "buy" else -float(row["size_currency"])

        def get_all_open_orders(self):
            self.read_calls.append("all_open_orders")
            return list(exchange_orders)

        def get_order(self, order_id):
            self.read_calls.append(f"order:{order_id}")
            row = next(row for row in exchange_orders if row["order_id"] == order_id)
            return row

        def get_open_orders_by_label(self, currency, label):
            self.read_calls.append(f"open_by_label:{currency}:{label}")
            return [row for row in exchange_orders if row["label"] == label]

        def get_order_state_by_label(self, currency, label):
            self.read_calls.append(f"state_by_label:{currency}:{label}")
            return []

    client = FreshRunnerReadOnlyClient()
    try:
        report = gateway_two.recover_account_state(client)
        assert report["ready"] is True, report
        assert report["position_count"] == 1
        assert report["open_order_count"] == 2
        assert report["unresolved_intent_count"] == 0
        assert report["unresolved_mutation_count"] == 0
        assert "positions" in client.read_calls
        assert "all_open_orders" in client.read_calls
        assert not any("submit" in call or "cancel" in call or "edit" in call for call in client.read_calls)
        parent = ledger_two.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="fresh-entry",
        )
        assert parent["required_protection_quantity"] == "0.75"
        assert parent["protection_state"] == "PROTECTED"
        # The prior runner's fence must not authorize any write after handoff.
        with pytest.raises(Exception, match="Writer lease is missing|superseded|expired"):
            ledger_two.transition(parent["intent_id"], OrderState.SUBMITTING, writer_fence=fence_one)
    finally:
        gateway_two.close()
        ledger_two.close()


def test_cumulative_exit_fill_replay_is_idempotent_and_regression_is_rejected(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    try:
        submit(gateway, label="dedupe-entry", side="BUY", quantity="1", order_id="dedupe-entry-id")
        submit(
            gateway, label="dedupe-stop", side="SELL", quantity="1", reduce_only=True,
            order_type="stop_market", order_id="dedupe-stop-id", state="open", filled="0",
        )
        gateway.confirm_protection(
            entry_client_order_id="dedupe-entry", stop_client_order_id="dedupe-stop",
            protective_order_id="dedupe-stop-id", protected_quantity="1", live_signed_position="1",
        )
        submit(
            gateway, label="dedupe-exit", side="SELL", quantity="0.6", reduce_only=True,
            order_id="dedupe-exit-id", state="partially_filled", filled="0.25",
        )
        child = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="dedupe-exit",
        )
        first = ledger.apply_exit_fill(child["intent_id"], "0.25", **gateway._lease_kwargs())
        second = ledger.apply_exit_fill(child["intent_id"], "0.25", **gateway._lease_kwargs())
        assert first["required_protection_quantity"] == "0.75"
        assert second["required_protection_quantity"] == "0.75"
        with pytest.raises(ProtectionInvariantError, match="regressed"):
            ledger.apply_exit_fill(child["intent_id"], "0.2", **gateway._lease_kwargs())
    finally:
        gateway.close()
        ledger.close()
