from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import trade_executor
from deribit_client import DeribitRPCError, OrderOutcomeUnknown, ProtectiveOrderVerificationError


SYMBOL = "ETHUSDT"
INSTRUMENT = "ETH_USDC-PERPETUAL"


def _management_harness(monkeypatch, *, mode: str, side: str, failure: str | None = None):
    is_long = side == "BUY"
    entry = 2000.0
    tp1 = 2100.0 if is_long else 1900.0
    tp2 = 2200.0 if is_long else 1800.0
    live = (2040.0 if is_long else 1960.0) if mode == "break_even" else (2150.0 if is_long else 1850.0)
    signed_position = 0.4 if is_long else -0.4
    close_side = "SELL" if is_long else "BUY"
    old_stop_id = "sl-old"
    tp1_id = "tp1-old"
    tp2_id = "tp2-old"
    old_stop_price = (1900.0 if is_long else 2100.0) if mode == "break_even" else entry
    target_stop_price = entry if mode == "break_even" else tp1

    trade = {
        "pred_id": f"pred-{mode}-{side.lower()}",
        "symbol": SYMBOL,
        "signal": side,
        "entry": entry,
        "stop": old_stop_price,
        "tp1": tp1,
        "tp2": tp2,
        "qty": 1.0 if mode == "break_even" else 0.4,
        "qty_tp1": 0.6,
        "qty_tp2": 0.4,
        "risk_usd": 0,
        "tp1_hit": mode == "trailing",
        "tp2_hit": False,
        "closed": False,
        "order_ids": {
            "entry_label": "entry-label",
            "entry": "entry-order",
            "tp1": tp1_id,
            "tp2": tp2_id,
            "stop_loss": old_stop_id,
            "stop_loss_label": "old-stop-label",
        },
    }
    trades = {SYMBOL: trade}
    events = []

    client = MagicMock()
    client.require_execution_gateway = True
    client.get_positions.return_value = [{"instrument_name": INSTRUMENT, "size": signed_position}]
    client.get_instrument_name.return_value = INSTRUMENT
    client.get_live_price.return_value = live
    client.get_position_size.return_value = signed_position
    client.get_open_orders.return_value = []
    client.get_order.return_value = {
        "order_id": old_stop_id,
        "instrument_name": INSTRUMENT,
        "order_type": "stop_market",
        "direction": close_side.lower(),
        "trigger": "mark_price",
        "reduce_only": True,
        "label": "old-stop-label",
        "order_state": "open",
        "amount": 1.0,
        "filled_amount": 0.0,
        "trigger_price": old_stop_price,
    }
    client.round_price.side_effect = lambda _symbol, price: float(price)
    client.get_mark_price.return_value = live
    client.is_order_filled.side_effect = lambda order: str(order.get("order_state", "")).lower() == "filled"
    client.is_sl_triggered.return_value = False

    persisted = []
    emergency_calls = []

    def persist_snapshot(symbol, snapshot):
        persisted.append((symbol, dict(snapshot)))
        events.append(("persist", snapshot.get("stop_loss_edit_state"), bool(snapshot.get("pending_stop_edit"))))
        return True

    def confirm_protection(**kwargs):
        events.append(("confirm", kwargs.get("stop_client_order_id"), kwargs.get("protective_order_id")))
        if failure == "confirm":
            raise ProtectiveOrderVerificationError("simulated independent readback mismatch")
        assert kwargs["symbol"] == SYMBOL
        assert kwargs["entry_client_order_id"] == "entry-label"
        assert kwargs["stop_client_order_id"] == "old-stop-label"
        assert kwargs["protective_order_id"] == old_stop_id
        assert kwargs["protected_quantity"] == pytest.approx(1.0)
        return {"protection_state": "PROTECTED"}

    client.confirm_execution_protection.side_effect = confirm_protection

    def edit_stop(symbol, order_id, side_arg, price, *, client_label, expected_current_stop_price):
        events.append(("edit", order_id, price))
        assert (symbol, order_id, side_arg) == (SYMBOL, old_stop_id, close_side)
        assert client_label == "old-stop-label"
        assert expected_current_stop_price == pytest.approx(old_stop_price)
        if failure in {"edit_rejected", "rejected_order_changed"}:
            raise DeribitRPCError("private/edit", "10001", "simulated explicit rejection")
        if failure == "unknown":
            raise OrderOutcomeUnknown("simulated edit timeout")
        new_order = dict(client.get_order.return_value)
        new_order["trigger_price"] = price
        return {"order": new_order, "edit_verified": True}

    client.edit_stop_loss_trigger.side_effect = edit_stop
    client.cancel_order.side_effect = lambda order_id: events.append(("cancel", order_id))
    client.place_stop_loss.side_effect = lambda *args, **kwargs: events.append(("place_stop", args, kwargs))

    def safe_order(_client, order_id):
        if order_id == tp1_id:
            if mode == "break_even":
                return {
                    "order_id": tp1_id, "order_state": "filled",
                    "filled_amount": 0.6, "amount": 0.6, "average_price": tp1,
                }
            return {"order_id": tp1_id, "order_state": "open", "filled_amount": 0, "amount": 0.6}
        if order_id == tp2_id:
            return {"order_id": tp2_id, "order_state": "open", "filled_amount": 0, "amount": 0.4}
        return client.get_order.return_value

    monkeypatch.setattr(trade_executor, "load_trades", lambda: trades)
    monkeypatch.setattr(trade_executor, "save_trades", lambda value: events.append(("save_trades", None)))
    monkeypatch.setattr(trade_executor, "_replace_missing_orders", lambda *_args: False)
    monkeypatch.setattr(trade_executor, "_safe_get_order", safe_order)
    monkeypatch.setattr(trade_executor, "_persist_trade_snapshot", persist_snapshot)
    monkeypatch.setattr(trade_executor, "_send", lambda *_args: None)
    monkeypatch.setattr(trade_executor, "append_history", lambda *_args: None)
    monkeypatch.setattr(trade_executor, "_record_outcome", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(trade_executor, "_emergency_close_and_verify", lambda *args, **kwargs: emergency_calls.append((args, kwargs)) or False)

    if failure == "position_unavailable":
        client.get_position_size.side_effect = RuntimeError("position read unavailable")
    if failure == "position_wrong_direction":
        client.get_position_size.return_value = -signed_position
    if failure == "position_changed":
        client.get_position_size.side_effect = [signed_position, signed_position * 0.5]
    if failure == "rejected_order_changed":
        client.get_order.return_value["trigger_price"] = target_stop_price

    return {
        "client": client, "trade": trade, "trades": trades,
        "events": events, "persisted": persisted,
        "emergency_calls": emergency_calls,
        "expected_close_side": close_side,
        "expected_stop_price": target_stop_price,
        "old_stop_price": old_stop_price,
        "old_stop_id": old_stop_id,
        "signed_position": signed_position,
        "mode": mode,
        "side": side,
        "failure": failure,
    }


@pytest.mark.parametrize("mode", ["break_even", "trailing"])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_stop_adjustment_edits_existing_protection_without_cancel_or_resubmit(monkeypatch, mode, side):
    h = _management_harness(monkeypatch, mode=mode, side=side)
    trade_executor.check_open_trades(h["client"])

    trade = h["trade"]
    assert trade["order_ids"]["stop_loss"] == h["old_stop_id"]
    assert trade["order_ids"]["stop_loss_label"] == "old-stop-label"
    assert trade["stop_loss_edit_state"] == "ACKNOWLEDGED"
    assert "pending_stop_edit" not in trade
    assert trade["stop"] == pytest.approx(h["expected_stop_price"])
    assert trade["qty"] == pytest.approx(0.4)
    h["client"].edit_stop_loss_trigger.assert_called_once()
    h["client"].cancel_order.assert_not_called()
    h["client"].place_stop_loss.assert_not_called()
    assert h["client"].confirm_execution_protection.call_count == 1
    assert not h["emergency_calls"]
    edit_index = next(i for i, event in enumerate(h["events"]) if event[0] == "edit")
    intent_index = next(i for i, event in enumerate(h["events"]) if event[0] == "persist" and event[1] == "SUBMITTING")
    confirm_index = next(i for i, event in enumerate(h["events"]) if event[0] == "confirm")
    assert intent_index < edit_index < confirm_index


@pytest.mark.parametrize("mode", ["break_even", "trailing"])
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_explicit_edit_rejection_reverifies_original_stop_without_retry(monkeypatch, mode, side):
    h = _management_harness(monkeypatch, mode=mode, side=side, failure="edit_rejected")
    trade_executor.check_open_trades(h["client"])
    trade = h["trade"]
    assert trade["order_ids"]["stop_loss"] == h["old_stop_id"]
    assert trade["stop"] == pytest.approx(h["old_stop_price"])
    assert trade["stop_loss_edit_state"] == "REJECTED_OLD_STOP_REVERIFIED"
    assert "pending_stop_edit" not in trade
    assert not trade.get("manual_reconciliation_required")
    assert h["client"].edit_stop_loss_trigger.call_count == 1
    assert h["client"].cancel_order.call_count == 0
    assert h["client"].place_stop_loss.call_count == 0
    assert h["client"].confirm_execution_protection.call_count == 1
    assert not h["emergency_calls"]
    first_count = h["client"].edit_stop_loss_trigger.call_count
    trade_executor.check_open_trades(h["client"])
    assert h["client"].edit_stop_loss_trigger.call_count == first_count


@pytest.mark.parametrize(
    ("mode", "failure"),
    [
        ("break_even", "position_unavailable"),
        ("break_even", "position_wrong_direction"),
        ("break_even", "position_changed"),
        ("break_even", "unknown"),
        ("break_even", "confirm"),
        ("break_even", "rejected_order_changed"),
        ("trailing", "position_unavailable"),
        ("trailing", "position_wrong_direction"),
        ("trailing", "position_changed"),
        ("trailing", "unknown"),
        ("trailing", "confirm"),
        ("trailing", "rejected_order_changed"),
    ],
)
def test_stop_edit_failures_fail_closed_without_cancel_or_recreate(monkeypatch, mode, failure):
    h = _management_harness(monkeypatch, mode=mode, side="BUY", failure=failure)
    trade_executor.check_open_trades(h["client"])
    trade = h["trade"]
    assert trade.get("manual_reconciliation_required") is True
    assert trade.get("emergency_recovery_required") is True
    assert h["client"].cancel_order.call_count == 0
    assert h["client"].place_stop_loss.call_count == 0
    if failure in {"unknown", "position_changed"}:
        assert trade["stop_loss_edit_state"] == "UNKNOWN"
        assert not h["emergency_calls"]
    else:
        assert h["emergency_calls"]
    first_count = h["client"].edit_stop_loss_trigger.call_count
    trade_executor.check_open_trades(h["client"])
    assert h["client"].edit_stop_loss_trigger.call_count == first_count
    assert trade["closed"] is False
