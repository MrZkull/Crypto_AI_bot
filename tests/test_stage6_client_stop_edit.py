from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from deribit_client import (
    DeribitClient, DeribitRPCError, OrderOutcomeUnknown,
    ProtectiveOrderVerificationError,
)


INSTRUMENT = "ETH_USDC-PERPETUAL"


def _order(**overrides):
    value = {
        "order_id": "stop-123",
        "instrument_name": INSTRUMENT,
        "order_type": "stop_market",
        "direction": "sell",
        "trigger": "mark_price",
        "reduce_only": True,
        "label": "stop-label",
        "order_state": "open",
        "amount": 1.0,
        "filled_amount": 0.0,
        "trigger_price": 1900.0,
    }
    value.update(overrides)
    return value


def _client(before=None, after=None):
    client = object.__new__(DeribitClient)
    client.get_instrument_name = MagicMock(return_value=INSTRUMENT)
    client.round_price = MagicMock(side_effect=lambda _symbol, price: round(float(price) / 0.05) * 0.05)
    before = before or _order()
    after = after or _order(trigger_price=2000.0)
    client.get_order = MagicMock(side_effect=[before, after])
    client._post = MagicMock(return_value={"order": after})
    return client


def test_edit_stop_loss_trigger_modifies_only_trigger_and_preserves_identity_and_size():
    before = _order()
    after = _order(trigger_price=2000.0)
    client = _client(before, after)
    result = client.edit_stop_loss_trigger(
        "ETHUSDT", "stop-123", "SELL", 2000.0,
        client_label="stop-label", expected_current_stop_price=1900.0,
    )
    assert result["edit_verified"] is True
    assert result["order"]["order_id"] == "stop-123"
    assert result["order"]["amount"] == 1.0
    assert client._post.call_count == 1
    path, body = client._post.call_args.args
    assert path == "/private/edit"
    assert body == {"order_id": "stop-123", "trigger_price": 2000.0, "reduce_only": True}
    assert "amount" not in body
    assert client.get_order.call_count == 2


@pytest.mark.parametrize(
    "bad_before",
    [
        _order(order_id="other"),
        _order(instrument_name="BTC_USDC-PERPETUAL"),
        _order(order_type="limit"),
        _order(direction="buy"),
        _order(trigger="last_price"),
        _order(reduce_only=False),
        _order(label="other-label"),
        _order(order_state="cancelled"),
    ],
)
def test_edit_refuses_unverified_or_nonresting_existing_order_before_mutation(bad_before):
    client = _client(bad_before, _order(trigger_price=2000.0))
    with pytest.raises(ProtectiveOrderVerificationError):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 2000.0,
            client_label="stop-label", expected_current_stop_price=1900.0,
        )
    client._post.assert_not_called()


def test_edit_refuses_stale_expected_trigger_before_mutation():
    client = _client(_order(), _order(trigger_price=2000.0))
    with pytest.raises(ProtectiveOrderVerificationError):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 2000.0,
            client_label="stop-label", expected_current_stop_price=1950.0,
        )
    client._post.assert_not_called()


def test_edit_refuses_noop_trigger_before_mutation():
    client = _client(_order(), _order(trigger_price=1900.0))
    with pytest.raises(ValueError):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 1900.0,
            client_label="stop-label", expected_current_stop_price=1900.0,
        )
    client._post.assert_not_called()


def test_edit_ambiguous_response_is_not_retried():
    client = _client()
    client._post.side_effect = OrderOutcomeUnknown("timeout")
    with pytest.raises(OrderOutcomeUnknown):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 2000.0,
            client_label="stop-label", expected_current_stop_price=1900.0,
        )
    client._post.assert_called_once()


def test_edit_explicit_rejection_is_not_retried():
    client = _client()
    client._post.side_effect = DeribitRPCError("private/edit", "10001", "rejected")
    with pytest.raises(DeribitRPCError):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 2000.0,
            client_label="stop-label", expected_current_stop_price=1900.0,
        )
    client._post.assert_called_once()


@pytest.mark.parametrize(
    "bad_after",
    [
        _order(order_id="other", trigger_price=2000.0),
        _order(trigger_price=1900.0),
        _order(amount=0.8, trigger_price=2000.0),
        _order(filled_amount=0.1, trigger_price=2000.0),
        _order(reduce_only=False, trigger_price=2000.0),
        _order(order_state="filled", trigger_price=2000.0),
    ],
)
def test_edit_rejects_readback_that_does_not_preserve_live_stop_contract(bad_after):
    client = _client(_order(), bad_after)
    with pytest.raises((ProtectiveOrderVerificationError, OrderOutcomeUnknown)):
        client.edit_stop_loss_trigger(
            "ETHUSDT", "stop-123", "SELL", 2000.0,
            client_label="stop-label", expected_current_stop_price=1900.0,
        )
    client._post.assert_called_once()
