from decimal import Decimal
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState


class _PrunedStopClient:
    def get_all_open_orders(self):
        return []

    def get_positions(self):
        return []

    def get_order_state(self, order_id: str):
        return None

    def get_user_trades_by_order(self, order_id: str, historical: bool = False):
        return []

    def position_size_from_record(self, rec):
        return float(rec.get("size", 0.0))


def test_reconcile_non_terminal_exit_children_calls_coordinator_and_deactivates_links(tmp_path):
    ledger = ExecutionLedger(str(tmp_path / "x01_test.sqlite"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_x01",
        owner_id="test-x01-owner",
        close_ledger=True,
    )
    try:
        fence = gw.coordinator.writer_fence
        parent = gw.coordinator.create_intent(
            client_order_id="x01_parent_test_1",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.001"),
            settlement_currency="USDC",
            reduce_only=False,
            payload={"order_type": "market"},
        )
        pid = parent["intent_id"]
        assert gw.coordinator.claim_submission(pid) is True
        gw.coordinator.record_fill(
            pid,
            cumulative_filled_quantity=Decimal("0.001"),
            average_fill_price=Decimal("60000"),
            exchange_order_id="ORD-PARENT-1",
        )

        child = gw.coordinator.create_intent(
            client_order_id="x01_child_sl_test_1",
            instrument_id="BTC_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.001"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"order_type": "stop_market", "trigger": "mark_price"},
        )
        cid = child["intent_id"]
        ledger.link_exit_order(pid, cid, payload={"protective_stop": True}, writer_fence=fence)
        assert gw.coordinator.claim_submission(cid) is True
        gw.coordinator.record_acknowledged(cid, exchange_order_id="USDC-SLMB-PRUNED-1")
        ledger.link_protection_order(pid, cid, payload={"protective_order_id": "USDC-SLMB-PRUNED-1"}, writer_fence=fence)

        resolved, errors = gw._reconcile_non_terminal_exit_children(_PrunedStopClient(), [ledger.get_intent(cid)])
        assert errors == []
        assert len(resolved) == 1
        assert resolved[0]["intent_id"] == cid
        assert ledger.get_intent(cid)["state"] == OrderState.CANCELLED.value
        assert ledger.active_protection_links(pid) == []
    finally:
        gw.close()


class DeribitRPCError(RuntimeError):
    def __init__(self, message: str, code: int = 10004):
        super().__init__(message)
        self.code = code


class _PrunedRpcErrorClient(_PrunedStopClient):
    def get_user_trades_by_order(self, order_id: str, historical: bool = False):
        raise DeribitRPCError("Deribit RPC private/get_user_trades_by_order failed (code=-32602): Invalid params", code=-32602)


def test_reconcile_non_terminal_exit_children_handles_pruned_rpc_not_found(tmp_path):
    ledger = ExecutionLedger(str(tmp_path / "x01_pruned_rpc.sqlite"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_x01",
        owner_id="test-x01-rpc-owner",
        close_ledger=True,
    )
    try:
        fence = gw.coordinator.writer_fence
        parent = gw.coordinator.create_intent(
            client_order_id="x01_parent_rpc_1",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.001"),
            settlement_currency="USDC",
            reduce_only=False,
            payload={"order_type": "market"},
        )
        pid = parent["intent_id"]
        assert gw.coordinator.claim_submission(pid) is True
        gw.coordinator.record_fill(
            pid,
            cumulative_filled_quantity=Decimal("0.001"),
            average_fill_price=Decimal("60000"),
            exchange_order_id="ORD-PARENT-RPC-1",
        )
        child = gw.coordinator.create_intent(
            client_order_id="x01_child_sl_rpc_1",
            instrument_id="BTC_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.001"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"order_type": "stop_market", "trigger": "mark_price"},
        )
        cid = child["intent_id"]
        ledger.link_exit_order(pid, cid, payload={"protective_stop": True}, writer_fence=fence)
        assert gw.coordinator.claim_submission(cid) is True
        gw.coordinator.record_acknowledged(cid, exchange_order_id="USDC-SLMB-277565")
        ledger.link_protection_order(pid, cid, payload={"protective_order_id": "USDC-SLMB-277565"}, writer_fence=fence)

        resolved, errors = gw._reconcile_non_terminal_exit_children(_PrunedRpcErrorClient(), [ledger.get_intent(cid)])
        assert errors == []
        assert len(resolved) == 1
        assert ledger.get_intent(cid)["state"] == OrderState.CANCELLED.value
        assert ledger.active_protection_links(pid) == []
    finally:
        gw.close()
