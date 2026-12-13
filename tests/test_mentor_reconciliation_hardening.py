"""Mentor-requested hardening tests for reconciliation, pagination, overshoot, preconditions, and lane gating."""
from __future__ import annotations

import os
from decimal import Decimal
import pytest

from deribit_client import DeribitClient
from deribit_execution_gateway import DeribitExecutionGateway
from execution_coordinator import ExecutionCoordinator
from exchange_reliability import (
    CircuitBreaker,
    OrderState,
    ProtectionInvariantError,
    ExecutionLedger,
)


class _StubClient:
    def __init__(self, trades_pages, positions=None, open_orders=None):
        self._trades = trades_pages
        self._positions = positions or []
        self._open_orders = open_orders or []

    def get_positions(self):
        return list(self._positions)

    def get_all_open_orders(self):
        return list(self._open_orders)

    def get_order_history_by_instrument_name(self, inst, count=50):
        return []

    def get_user_trades_by_instrument_and_time(self, inst, start_timestamp_ms=0, count=100, strict=True):
        if isinstance(self._trades, Exception):
            raise self._trades
        return list(self._trades)


def _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1"):
    ledger = ExecutionLedger(str(tmp_path / "ledger.db"))
    fence = ledger.acquire_fenced_run_lease("deribit:testnet:acct_1", "test_owner", ttl_seconds=60.0)
    coord = ExecutionCoordinator(
        ledger,
        exchange="DERIBIT",
        environment="testnet",
        account_id="acct_1",
        breaker=CircuitBreaker(),
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord)
    intent = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="acct_1",
        client_order_id=cid, instrument_id="BTC_USDC-PERPETUAL",
        side=side, quantity=qty, settlement_currency="USDC", reduce_only=False,
    )
    iid = intent["intent_id"]
    ledger.transition(iid, OrderState.SUBMITTING)
    ledger.transition(iid, OrderState.ACKNOWLEDGED, exchange_order_id=f"ex_{cid}")
    ledger.record_fill(iid, cumulative_filled_quantity=qty, average_fill_price="50000", exchange_order_id=f"ex_{cid}")
    return ledger, gw, iid


def test_1_opposite_entry_fills_not_attributed_to_earlier_entry(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1")
    # Later opposite-direction entry already recorded in ledger with exchange_order_id "ex_opp"
    opp = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="acct_1",
        client_order_id="entry_opp", instrument_id="BTC_USDC-PERPETUAL",
        side="SELL", quantity="1.0", settlement_currency="USDC", reduce_only=False,
        enforce_unresolved_gate=False,
    )
    ledger.transition(opp["intent_id"], OrderState.SUBMITTING)
    ledger.transition(opp["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="ex_opp")
    client = _StubClient([{"trade_id": "t_opp", "order_id": "ex_opp", "direction": "sell", "amount": 1.0, "price": 51000, "fee": 0.5}])
    gw.reconcile_unresolved_intents(client, lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_UNEXPLAINED"


def test_2_claimed_trade_cannot_be_reused_across_runs(tmp_path):
    ledger, gw, iid1 = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1")
    trades = [{"trade_id": "t_close_1", "order_id": "ex_close_1", "direction": "sell", "amount": 1.0, "price": 51000, "fee": 0.5}]
    gw.reconcile_unresolved_intents(_StubClient(trades), lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid1)["protection_state"] == "FLAT_VERIFIED"

    # Second entry in a later run must NOT reuse t_close_1
    i2 = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="acct_1",
        client_order_id="entry_2", instrument_id="BTC_USDC-PERPETUAL",
        side="BUY", quantity="1.0", settlement_currency="USDC", reduce_only=False,
    )
    ledger.transition(i2["intent_id"], OrderState.SUBMITTING)
    ledger.transition(i2["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="ex_entry_2")
    ledger.record_fill(i2["intent_id"], cumulative_filled_quantity="1.0", average_fill_price="50000", exchange_order_id="ex_entry_2")
    gw.reconcile_unresolved_intents(_StubClient(trades), lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(i2["intent_id"])["protection_state"] == "FLAT_UNEXPLAINED"


def test_3_deribit_client_has_more_pagination_and_unfinished_hold():
    client = DeribitClient("id", "sec", testnet=True)
    calls = []
    def fake_get(path, params=None):
        calls.append(dict(params))
        if len(calls) == 1:
            return {"trades": [{"trade_id": "t1", "timestamp": 1000}], "has_more": True}
        return {"trades": [{"trade_id": "t1", "timestamp": 1000}, {"trade_id": "t2", "timestamp": 1001}], "has_more": False}
    client._get = fake_get
    out = client.get_user_trades_by_instrument_and_time("BTC_USDC-PERPETUAL", start_timestamp_ms=900, historical=False)
    assert [t["trade_id"] for t in out] == ["t1", "t2"]

    # Unfinished pagination raises (gateway treats as HOLD)
    client._get = lambda path, params=None: {"trades": [{"trade_id": "t_loop", "timestamp": 1000}], "has_more": True}
    with pytest.raises(RuntimeError, match="Unfinished trade-history pagination"):
        client.get_user_trades_by_instrument_and_time("BTC_USDC-PERPETUAL", start_timestamp_ms=900, historical=False, strict=True)


def test_4_overshoot_prorates_last_trade_vwap_and_fee(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1")
    # Net signed = +1.0 (entry) - 0.6 - 0.8 + 0.4 = 0, while opposite-side trades sum to 1.4 (overshoot of 0.4 on 2nd)
    trades = [
        {"trade_id": "t1", "order_id": "o1", "direction": "sell", "amount": 0.6, "price": 50000, "fee": 0.6},
        {"trade_id": "t2", "order_id": "o2", "direction": "sell", "amount": 0.8, "price": 52000, "fee": 0.8},
        {"trade_id": "t3", "order_id": "o3", "direction": "buy", "amount": 0.4, "price": 52000, "fee": 0.4},
    ]
    gw.reconcile_unresolved_intents(_StubClient(trades), lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_VERIFIED"
    # Pro-rated: 0.6 @ 50000 (fee 0.6) + 0.4 @ 52000 (fee 0.4) -> VWAP 50800, total_fee 1.0
    import json
    exits = [r for r in ledger._conn.execute("SELECT payload_json FROM order_intents WHERE reduce_only=1").fetchall()]
    assert exits
    meta = json.loads(exits[0]["payload_json"])
    assert meta.get("reconstructed") is True
    assert Decimal(str(meta.get("total_fee"))) == Decimal("1.0")
    assert Decimal(str(meta.get("vwap_exit_price"))) == Decimal("50800")


def test_5_flat_exchange_with_nonzero_signed_trades_marks_flat_unexplained(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1")
    trades = [{"trade_id": "t1", "order_id": "o1", "direction": "sell", "amount": 2.0, "price": 51000, "fee": 1.0}]
    gw.reconcile_unresolved_intents(_StubClient(trades), lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_UNEXPLAINED"


def test_6_mark_flat_unexplained_refuses_open_position_and_terminal_intent(tmp_path):
    ledger, _, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_1")
    with pytest.raises(ProtectionInvariantError):
        ledger.mark_flat_unexplained(iid, evidence={"signed_position_zero": False, "open_order_count": 0})
    good_ev = {
        "positions_snapshot_complete": True,
        "open_orders_snapshot_complete": True,
        "signed_position_zero": True,
        "open_order_count": 0,
        "snapshot_timestamps": [1.0, 2.0],
    }
    ledger.mark_flat_unexplained(iid, evidence=good_ev)
    with pytest.raises(ProtectionInvariantError):
        ledger.mark_flat_unexplained(iid, evidence=good_ev)


def test_7_f09_lane_halts_instrument_and_attach_exit_evidence_is_immutable(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_f09")
    gw.reconcile_unresolved_intents(_StubClient([]), lane="F09", flat_recheck_delay_s=0.0)
    assert "BTC_USDC-PERPETUAL" in gw.halted_instruments
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_UNEXPLAINED"

    # Append-only evidence does not mutate protection_state or exit_price
    after = ledger.attach_exit_evidence(iid, trade_ids=["t_audit_1"], reviewed_by="mentor_review", approved_for_stats=False)
    assert after["protection_state"] == "FLAT_UNEXPLAINED"
    assert any(ev["event_type"] == "EXIT_EVIDENCE_ATTACHED" for ev in ledger.events(iid))


@pytest.mark.skipif(not os.getenv("EXECUTION_LEDGER_TEST_DSN"), reason="Postgres CI DSN not configured")
def test_postgres_parity_preconditions_and_append_only():
    from postgres_execution_ledger import PostgresExecutionLedger
    ledger = PostgresExecutionLedger(os.environ["EXECUTION_LEDGER_TEST_DSN"], sslmode=os.getenv("EXECUTION_LEDGER_TEST_SSLMODE", "require"), require_writer_fence=False)
    intent = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="pg_parity_acct",
        client_order_id="pg_parity_entry_1", instrument_id="BTC_USDC-PERPETUAL",
        side="BUY", quantity="0.5", settlement_currency="USDC", reduce_only=False,
        enforce_unresolved_gate=False,
    )
    iid = intent["intent_id"]
    ledger.transition(iid, OrderState.SUBMITTING)
    ledger.transition(iid, OrderState.ACKNOWLEDGED, exchange_order_id="pg_ex_1")
    ledger.record_fill(iid, cumulative_filled_quantity="0.5", average_fill_price="50000", exchange_order_id="pg_ex_1")
    with pytest.raises(ProtectionInvariantError):
        ledger.mark_flat_unexplained(iid, evidence={"signed_position_zero": False, "open_order_count": 1})
    good_ev = {
        "positions_snapshot_complete": True, "open_orders_snapshot_complete": True,
        "signed_position_zero": True, "open_order_count": 0, "snapshot_timestamps": [1.0, 2.0],
    }
    ledger.mark_flat_unexplained(iid, evidence=good_ev)
    after = ledger.attach_exit_evidence(iid, trade_ids=["pg_t1"], reviewed_by="ci_parity")
    assert after["protection_state"] == "FLAT_UNEXPLAINED"


def test_8_filled_intent_absent_from_order_history_does_not_raise_invalid_transition(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_filled_aged")
    # Empty order history + empty trades -> marks FLAT_UNEXPLAINED cleanly without InvalidTransition
    gw.reconcile_unresolved_intents(_StubClient([]), lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid)["state"] == OrderState.FILLED.value
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_UNEXPLAINED"


def test_9_filled_intent_present_in_order_history_does_not_raise_invalid_transition(tmp_path):
    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="1.0", cid="entry_filled_hist")
    hist_row = {
        "label": "entry_filled_hist",
        "order_id": "ex_entry_filled_hist",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 1.0,
        "filled_amount": 1.0,
        "average_price": 50000.0,
        "order_state": "filled",
    }
    client = _StubClient([], positions=[], open_orders=[])
    client.get_order_history_by_instrument_name = lambda inst, count=50: [hist_row]
    gw.reconcile_unresolved_intents(client, lane="X01", flat_recheck_delay_s=0.0)
    assert ledger.get_intent(iid)["state"] == OrderState.FILLED.value
    assert ledger.get_intent(iid)["protection_state"] == "FLAT_UNEXPLAINED"






def test_10_cancel_11044_resolves_without_breaker_trip(tmp_path):
    from deribit_client import DeribitRPCError

    ledger, gw, iid = _setup_filled_entry(tmp_path, side="BUY", qty="0.02", cid="x01_entry_11044")
    gw.submit_order(
        "/private/sell",
        {"instrument_name": "BTC_USDC-PERPETUAL", "amount": 0.02, "type": "stop_market", "trigger_price": 49000.0, "trigger": "mark_price", "reduce_only": True, "label": "x01_sl_11044"},
        lambda: {"order": {"order_id": "ord-sl-11044", "order_state": "open", "filled_amount": 0.0}},
    )
    gw.confirm_protection(
        entry_client_order_id="x01_entry_11044",
        stop_client_order_id="x01_sl_11044",
        protective_order_id="ord-sl-11044",
        protected_quantity="0.02",
        live_signed_position="0.02",
    )

    class FakeReadbackClient:
        def get_order(self, order_id: str):
            return {"order": {"order_id": order_id, "order_state": "filled", "filled_amount": 0.02, "average_price": 49000.0}}

    gw._client = FakeReadbackClient()

    def raise_11044():
        raise DeribitRPCError("/private/cancel", 11044, "not_open_order")

    res = gw.execute_control_mutation("/private/cancel", {"order_id": "ord-sl-11044"}, raise_11044)
    assert res["order_state"] == "already_closed_11044"
    sl_row = ledger.get_intent_by_client_order_id(
        exchange=gw.exchange,
        environment=gw.environment,
        account_id=gw.account_id,
        client_order_id="x01_sl_11044",
    )
    assert sl_row["state"] == OrderState.FILLED.value
    assert gw.coordinator.breaker._failures == 0
    assert str(gw.coordinator.breaker.state.value).upper() == 'CLOSED'


def test_11_old_btc_protected_parent_and_untriggered_stop_reconciles_cleanly(tmp_path):
    """Exact old-ledger BTC fixture: f09e_btcusdt_* FILLED/PROTECTED + untriggered stop 12ceab65... with exchange flat."""
    ledger = ExecutionLedger(str(tmp_path / "old_btc_ledger.db"))
    fence = ledger.acquire_fenced_run_lease("deribit:testnet:deribit_testnet_f09", "test_owner", ttl_seconds=60.0)
    coord = ExecutionCoordinator(
        ledger,
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        breaker=CircuitBreaker(),
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord)

    parent = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        client_order_id="f09e_btcusdt_f83a4256bc894e",
        instrument_id="BTC_USDC-PERPETUAL",
        side="SELL",
        quantity="0.0021",
        settlement_currency="USDC",
        reduce_only=False,
    )
    pid = parent["intent_id"]
    ledger.transition(pid, OrderState.SUBMITTING)
    ledger.transition(pid, OrderState.ACKNOWLEDGED, exchange_order_id="ex_btc_parent_dec3")
    ledger.record_fill(pid, cumulative_filled_quantity="0.0021", average_fill_price="57100.0", exchange_order_id="ex_btc_parent_dec3")

    gw.submit_order(
        "/private/buy",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": 0.0021,
            "type": "stop_market",
            "trigger_price": 58306.8,
            "trigger": "mark_price",
            "reduce_only": True,
            "label": "f09s_btcusdt_4ec2cc33549a45",
        },
        lambda: {"order": {"order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d", "order_state": "untriggered", "filled_amount": 0.0}},
    )
    gw.confirm_protection(
        entry_client_order_id="f09e_btcusdt_f83a4256bc894e",
        stop_client_order_id="f09s_btcusdt_4ec2cc33549a45",
        protective_order_id="12ceab65-0d72-5d4c-838a-1ddb71da167d",
        protected_quantity="0.0021",
        live_signed_position="-0.0021",
    )
    assert ledger.get_intent(pid)["protection_state"] == "PROTECTED"

    stop_hist = {
        "label": "f09s_btcusdt_4ec2cc33549a45",
        "order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 0.0021,
        "filled_amount": 0.0,
        "order_state": "cancelled",
        "reduce_only": True,
    }
    client = _StubClient([], positions=[], open_orders=[])
    client.get_order_history_by_instrument_name = lambda inst, count=50: [stop_hist]
    client.get_order = lambda oid: dict(stop_hist)

    gw.reconcile_unresolved_intents(client, lane="F09", flat_recheck_delay_s=0.0)

    final_parent = ledger.get_intent(pid)
    assert final_parent["state"] == OrderState.FILLED.value
    assert final_parent["protection_state"] == "FLAT_UNEXPLAINED"
    assert Decimal(str(final_parent["required_protection_quantity"])) == Decimal("0")
    assert "BTC_USDC-PERPETUAL" in gw.halted_instruments
    assert coord.breaker.state.value == "CLOSED"


def test_12_old_btc_protected_parent_native_stop_fill_reaches_flat_verified(tmp_path):
    """Same old-ledger BTC fixture when stop 12ceab65... fills on exchange -> observes fill and reaches FLAT_VERIFIED."""
    ledger = ExecutionLedger(str(tmp_path / "old_btc_filled_stop.db"))
    fence = ledger.acquire_fenced_run_lease("deribit:testnet:deribit_testnet_f09", "test_owner", ttl_seconds=60.0)
    coord = ExecutionCoordinator(
        ledger,
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        breaker=CircuitBreaker(),
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord)

    parent = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        client_order_id="f09e_btcusdt_f83a4256bc894e",
        instrument_id="BTC_USDC-PERPETUAL",
        side="SELL",
        quantity="0.0021",
        settlement_currency="USDC",
        reduce_only=False,
    )
    pid = parent["intent_id"]
    ledger.transition(pid, OrderState.SUBMITTING)
    ledger.transition(pid, OrderState.ACKNOWLEDGED, exchange_order_id="ex_btc_parent_dec3")
    ledger.record_fill(pid, cumulative_filled_quantity="0.0021", average_fill_price="57100.0", exchange_order_id="ex_btc_parent_dec3")

    gw.submit_order(
        "/private/buy",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": 0.0021,
            "type": "stop_market",
            "trigger_price": 58306.8,
            "trigger": "mark_price",
            "reduce_only": True,
            "label": "f09s_btcusdt_4ec2cc33549a45",
        },
        lambda: {"order": {"order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d", "order_state": "untriggered", "filled_amount": 0.0}},
    )
    gw.confirm_protection(
        entry_client_order_id="f09e_btcusdt_f83a4256bc894e",
        stop_client_order_id="f09s_btcusdt_4ec2cc33549a45",
        protective_order_id="12ceab65-0d72-5d4c-838a-1ddb71da167d",
        protected_quantity="0.0021",
        live_signed_position="-0.0021",
    )
    assert ledger.get_intent(pid)["protection_state"] == "PROTECTED"

    filled_stop = {
        "label": "f09s_btcusdt_4ec2cc33549a45",
        "order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 0.0021,
        "filled_amount": 0.0021,
        "average_price": 58310.0,
        "order_state": "filled",
        "reduce_only": True,
    }
    stop_trade = {
        "trade_id": "tr_btc_stop_12ceab65",
        "order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d",
        "label": "f09s_btcusdt_4ec2cc33549a45",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 0.0021,
        "price": 58310.0,
        "fee": 0.06,
        "fee_currency": "USDC",
        "timestamp": 1796329500000,
    }
    client = _StubClient([stop_trade], positions=[], open_orders=[])
    client.get_order = lambda oid: dict(filled_stop)
    client.get_order_history_by_instrument_name = lambda inst, count=50: [filled_stop]
    client.get_user_trades_by_order = lambda oid, historical=False, strict=True: [dict(stop_trade)] if not historical else []

    gw.reconcile_unresolved_intents(client, lane="F09", flat_recheck_delay_s=0.0)

    final_parent = ledger.get_intent(pid)
    assert final_parent["protection_state"] == "FLAT_VERIFIED"
    assert Decimal(str(final_parent["required_protection_quantity"])) == Decimal("0")
    assert coord.breaker.state.value == "CLOSED"


def test_13_old_btc_protected_parent_out_of_band_close_reconstructs_flat_verified(tmp_path):
    """Exact old-ledger BTC fixture closed out-of-band by operator reduce-only order -> trade-history netting reaches FLAT_VERIFIED."""
    import time

    ledger = ExecutionLedger(str(tmp_path / "old_btc_oob_close.db"))
    fence = ledger.acquire_fenced_run_lease("deribit:testnet:deribit_testnet_f09", "test_owner", ttl_seconds=60.0)
    coord = ExecutionCoordinator(
        ledger,
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        breaker=CircuitBreaker(),
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord)

    parent = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_f09",
        client_order_id="f09e_btcusdt_f83a4256bc894e",
        instrument_id="BTC_USDC-PERPETUAL",
        side="SELL",
        quantity="0.0021",
        settlement_currency="USDC",
        reduce_only=False,
    )
    pid = parent["intent_id"]
    ledger.transition(pid, OrderState.SUBMITTING)
    ledger.transition(pid, OrderState.ACKNOWLEDGED, exchange_order_id="ex_btc_parent_dec3")
    ledger.record_fill(pid, cumulative_filled_quantity="0.0021", average_fill_price="57100.0", exchange_order_id="ex_btc_parent_dec3")

    gw.submit_order(
        "/private/buy",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": 0.0021,
            "type": "stop_market",
            "trigger_price": 58306.8,
            "trigger": "mark_price",
            "reduce_only": True,
            "label": "f09s_btcusdt_4ec2cc33549a45",
        },
        lambda: {"order": {"order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d", "order_state": "untriggered", "filled_amount": 0.0}},
    )
    gw.confirm_protection(
        entry_client_order_id="f09e_btcusdt_f83a4256bc894e",
        stop_client_order_id="f09s_btcusdt_4ec2cc33549a45",
        protective_order_id="12ceab65-0d72-5d4c-838a-1ddb71da167d",
        protected_quantity="0.0021",
        live_signed_position="-0.0021",
    )

    cancelled_stop = {
        "label": "f09s_btcusdt_4ec2cc33549a45",
        "order_id": "12ceab65-0d72-5d4c-838a-1ddb71da167d",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 0.0021,
        "filled_amount": 0.0,
        "order_state": "cancelled",
        "reduce_only": True,
    }
    oob_trade = {
        "trade_id": "tr_oob_operator_close_01",
        "order_id": "ex_oob_manual_close_01",
        "label": "manual_operator_flatten",
        "instrument_name": "BTC_USDC-PERPETUAL",
        "direction": "buy",
        "amount": 0.0021,
        "price": 57200.0,
        "fee": 0.05,
        "fee_currency": "USDC",
        "timestamp": int(time.time() * 1000) + 1000,
    }
    client = _StubClient([oob_trade], positions=[], open_orders=[])
    client.get_order = lambda oid: dict(cancelled_stop)
    client.get_order_history_by_instrument_name = lambda inst, count=50: [cancelled_stop]

    gw.reconcile_unresolved_intents(client, lane="F09", flat_recheck_delay_s=0.0)

    final_parent = ledger.get_intent(pid)
    assert final_parent["protection_state"] == "FLAT_VERIFIED"
    assert coord.breaker.state.value == "CLOSED"
