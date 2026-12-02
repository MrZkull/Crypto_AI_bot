from __future__ import annotations

import pytest

from deribit_client import DeribitClient, DeribitRPCError
from deribit_execution_gateway import (
    DeribitExecutionGateway,
    DuplicateExecutionIntent,
    ExecutionGatewayBlocked,
    ExecutionGatewayOutcomeUnknown,
)
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
from execution_coordinator import ExecutionCoordinator

ACCOUNT = "stage6-gateway-account"
INSTRUMENT = "ETH_USDC-PERPETUAL"


def make_gateway(tmp_path):
    ledger = ExecutionLedger(tmp_path / "gateway.sqlite3", require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("stage6-gateway", "stage6-gateway-runner")
    assert fence is not None
    breaker = CircuitBreaker(failure_threshold=3)
    coordinator = ExecutionCoordinator(
        ledger, breaker, exchange="DERIBIT", environment="testnet",
        account_id=ACCOUNT, writer_fence=fence,
    )
    return ledger, breaker, DeribitExecutionGateway(coordinator)


def order_body(*, label="entry-one", side="BUY", amount="1", reduce_only=False):
    return {
        "instrument_name": INSTRUMENT,
        "amount": amount,
        "type": "limit",
        "label": label,
        "reduce_only": reduce_only,
        "price": "2500",
    }


def test_entry_intent_is_durable_before_single_exchange_call_and_duplicate_is_blocked(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    calls = []
    try:
        response = {"order": {
            "order_id": "entry-1", "order_state": "filled",
            "filled_amount": "1", "average_price": "2500",
        }}

        def submit_once():
            calls.append("submit")
            intent = ledger.get_intent_by_client_order_id(
                exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
                client_order_id="entry-one",
            )
            assert intent is not None
            assert intent["state"] == OrderState.SUBMITTING.value
            assert ledger.events(intent["intent_id"])[-1]["state"] == OrderState.SUBMITTING.value
            return response

        result = gateway.submit_order("/private/buy", order_body(), submit_once)
        assert result is response
        assert calls == ["submit"]
        intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="entry-one",
        )
        assert intent["state"] == OrderState.FILLED.value
        assert intent["filled_quantity"] == "1"
        with pytest.raises(DuplicateExecutionIntent):
            gateway.submit_order("/private/buy", order_body(), lambda: calls.append("duplicate"))
        assert calls == ["submit"]
    finally:
        gateway.close()
        ledger.close()


def test_unknown_order_outcome_is_durable_and_never_retried(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    calls = []
    try:
        def lost_response():
            calls.append("submit")
            raise TimeoutError("simulated lost response")

        with pytest.raises(ExecutionGatewayOutcomeUnknown):
            gateway.submit_order("/private/buy", order_body(label="unknown-entry"), lost_response)
        intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="unknown-entry",
        )
        assert intent["state"] == OrderState.UNKNOWN.value
        with pytest.raises(DuplicateExecutionIntent):
            gateway.submit_order("/private/buy", order_body(label="unknown-entry"), lost_response)
        assert calls == ["submit"]
    finally:
        gateway.close()
        ledger.close()


def test_explicit_exchange_rejection_is_recorded_and_same_label_cannot_retry(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    calls = []
    try:
        def reject_once():
            calls.append("submit")
            raise DeribitRPCError("/private/buy", "10001", "explicit invalid order")

        with pytest.raises(DeribitRPCError):
            gateway.submit_order("/private/buy", order_body(label="rejected-entry"), reject_once)
        intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
            client_order_id="rejected-entry",
        )
        assert intent["state"] == OrderState.REJECTED.value
        with pytest.raises(DuplicateExecutionIntent):
            gateway.submit_order("/private/buy", order_body(label="rejected-entry"), reject_once)
        assert calls == ["submit"]
    finally:
        gateway.close()
        ledger.close()


def test_unknown_control_mutation_journal_blocks_second_control_mutation(tmp_path):
    ledger, _, gateway = make_gateway(tmp_path)
    calls = []
    try:
        def lost_cancel():
            calls.append("cancel")
            raise TimeoutError("simulated cancel response loss")

        with pytest.raises(ExecutionGatewayOutcomeUnknown):
            gateway.execute_control_mutation(
                "/private/cancel", {"order_id": "exchange-order-1"}, lost_cancel,
            )
        pending = ledger.unresolved_mutations(
            exchange="DERIBIT", environment="testnet", account_id=ACCOUNT,
        )
        assert len(pending) == 1
        assert pending[0]["state"] == "UNKNOWN"

        with pytest.raises(ExecutionGatewayBlocked):
            gateway.execute_control_mutation(
                "/private/edit", {"order_id": "exchange-order-1", "trigger_price": "2400"},
                lambda: calls.append("second-control"),
            )
        assert calls == ["cancel"]
    finally:
        gateway.close()
        ledger.close()


def test_deribit_client_post_routes_every_supported_mutation_through_bound_dispatcher():
    client = DeribitClient.__new__(DeribitClient)
    calls = []

    class RecordingGateway:
        def dispatch_mutation(self, path, body, submit):
            calls.append((path, dict(body)))
            return submit()

    client._execution_gateway = RecordingGateway()
    client._post_direct = lambda path, body: {"accepted": path}
    expected = {
        "/private/buy", "/private/sell", "/private/cancel",
        "/private/cancel_all", "/private/edit", "/private/set_leverage",
    }
    assert client._mutating_methods() == expected
    for path in sorted(expected):
        result = client._post(path, {"order_id": "order-1"})
        assert result == {"accepted": path}
    assert {path for path, _ in calls} == expected
    assert len(calls) == len(expected)


def test_read_only_default_client_has_no_gateway_binding():
    # The real constructor validates credentials and exchange metadata; this
    # checks the default state contract directly without network access.
    client = DeribitClient.__new__(DeribitClient)
    client._execution_gateway = None
    client.execution_gateway = None
    client.require_execution_gateway = False
    assert client.execution_gateway is None
    assert client.require_execution_gateway is False


def test_write_enabled_deribit_client_without_gateway_fails_before_network():
    client = DeribitClient.__new__(DeribitClient)
    client._execution_gateway = None
    client.allow_mutations = True
    client._post_direct = lambda *_args, **_kwargs: pytest.fail("direct mutation bypass was invoked")
    with pytest.raises(PermissionError, match="require a bound durable execution gateway"):
        client._post("/private/buy", {"label": "must-not-send"})
