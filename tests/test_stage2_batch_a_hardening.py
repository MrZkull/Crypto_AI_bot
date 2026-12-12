"""Stage 2 Batch A regression tests reproducing real Deribit/F09/X01 failure shapes."""
from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path
import pytest

import deribit_client as dc
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
from scripts.f09_db_preflight import check_f09_db_privileges
from scripts.run_f09_testnet_live import ratchet_open_position_stops
from strategy_venue_interfaces import check_correlated_beta_exposure


def test_sui_32_to_0_full_base_flatten_verifies_flat_and_isolates_errors():
    placed = []
    pos_reads = {"SUIUSDT": [0.0, 0.0]}

    class MockClient:
        def get_all_open_orders(self):
            return []

        def position_size_from_record(self, pos):
            return float(pos["size_currency"])

        def round_amount(self, sym, amt):
            return round(amt, 1)

        def place_reduce_only_market_order(self, sym, side, amt, client_label=None):
            if sym == "ETHUSDT":
                raise RuntimeError("simulated per-symbol failure")
            placed.append((sym, side, amt))
            return {"order": {"order_id": "oid-1", "order_state": "filled"}}

        def get_position_size(self, sym):
            return pos_reads.get(sym, [0.0]).pop(0)

    positions = [
        {"instrument_name": "SUI_USDC-PERPETUAL", "size": 18.1248, "size_currency": 32.0, "direction": "buy", "average_price": 0.691875},
        {"instrument_name": "ETH_USDC-PERPETUAL", "size": 100.0, "size_currency": 0.05, "direction": "buy", "average_price": 2000.0},
    ]
    bars = {
        "SUI_USDC-PERPETUAL": {"high": 0.60, "low": 0.55, "close": 0.58, "atr": 0.02},
        "ETH_USDC-PERPETUAL": {"high": 2100.0, "low": 1900.0, "close": 2000.0, "atr": 50.0},
    }
    updates = ratchet_open_position_stops(
        client=MockClient(), gateway=None, positions=positions, latest_bar_by_inst=bars, spec={}, allow_live_orders=True
    )
    assert placed == [("SUIUSDT", "SELL", 32.0)]
    by_sym = {u["symbol"]: u for u in updates}
    assert by_sym["SUIUSDT"]["status"] == "FLATTENED_UNPROTECTED_VERIFIED"
    assert by_sym["ETHUSDT"]["status"] == "SYMBOL_ISOLATED_FLATTEN_ERROR"


def test_place_reduce_only_market_order_raises_below_minimum_on_0_05834_dust():
    client = object.__new__(dc.DeribitClient)
    client.get_instrument_name = lambda s: "SUI_USDC-PERPETUAL"
    client.round_amount = lambda s, a: 0.0
    with pytest.raises(dc.BelowMinimumOrderAmount):
        client.place_reduce_only_market_order("SUIUSDT", "SELL", 0.05834, client_label="f09f_sui_dust")


def test_get_order_book_spread_raises_typed_10028_instead_of_fake_wide_spread():
    client = object.__new__(dc.DeribitClient)
    client.get_instrument_name = lambda s: "BTC_USDC-PERPETUAL"

    def raise_10028(path, params=None):
        raise dc.DeribitRateLimitError(path, 10028, "too_many_requests")

    client._get = raise_10028
    with pytest.raises(dc.DeribitRateLimitError):
        client.get_order_book_spread("BTCUSDT")


def test_edit_stop_loss_trigger_retries_once_on_11030_after_readback():
    client = object.__new__(dc.DeribitClient)
    client.get_instrument_name = lambda s: "BTC_USDC-PERPETUAL"
    client.round_price = lambda s, p: round(float(p), 2)
    calls = {"edit": 0, "get": 0}
    snap_before = {
        "order_id": "stop-1", "instrument_name": "BTC_USDC-PERPETUAL", "order_type": "stop_market",
        "direction": "sell", "trigger": "mark_price", "reduce_only": True, "label": "f09_stop",
        "order_state": "untriggered", "trigger_price": 90000.0, "amount": 0.1, "filled_amount": 0.0,
    }
    snap_after = dict(snap_before, trigger_price=92000.0)

    def mock_get_order(oid):
        calls["get"] += 1
        return snap_before if calls["get"] <= 2 else snap_after

    def mock_post(path, body):
        calls["edit"] += 1
        if calls["edit"] == 1:
            raise dc.DeribitRPCError(path, 11030, "other_reject")
        return {"order": snap_after}

    client.get_order = mock_get_order
    client._post = mock_post
    res = client.edit_stop_loss_trigger(
        "BTCUSDT", "stop-1", "SELL", 92000.0, client_label="f09_stop", expected_current_stop_price=90000.0
    )
    assert res["edit_verified"] is True
    assert calls["edit"] == 2
    assert calls["get"] == 3


def test_correlated_beta_exposure_does_not_double_multiply_usdc_perp_notional():
    ok, reason = check_correlated_beta_exposure(
        open_positions=[{"instrument_name": "BTC_USDC-PERPETUAL", "size": 5000.0, "size_currency": 0.05, "direction": "buy", "mark_price": 100000.0}],
        proposed_side="BUY",
        proposed_notional_usdc=Decimal("5000"),
        equity_usdc=Decimal("10000"),
        max_same_direction_equity_mult=Decimal("1.5"),
    )
    assert ok is True and reason == "OK"


def test_claimed_trade_ids_indexes_new_trades_and_protected_parents_and_speed_bumped(tmp_path):
    ledger = ExecutionLedger(str(tmp_path / "batch_a.db"))
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_f09", owner_id="test-owner"
    )
    entry_trade = {
        "trade_id": "TR-ENTRY-1", "order_id": "ex-entry-1",
        "instrument_name": "BTC_USDC-PERPETUAL", "direction": "buy",
        "amount": 0.1, "price": 95000.0, "fee": 0.5, "fee_currency": "USDC",
    }
    stop_trade = {
        "trade_id": "TR-STOP-1", "order_id": "ex-stop-1",
        "instrument_name": "BTC_USDC-PERPETUAL", "direction": "sell",
        "amount": 0.1, "price": 91000.0, "fee": 0.3, "fee_currency": "USDC",
    }

    class MockExchange:
        def get_all_open_orders(self):
            return []

        def get_positions(self):
            return []

        def get_user_trades_by_order(self, oid, *, historical=False, strict=True):
            if oid == "ex-entry-1":
                return [entry_trade]
            if oid == "ex-stop-1":
                return [stop_trade]
            return []

        def get_order(self, oid):
            return {
                "order_id": "ex-stop-1",
                "instrument_name": "BTC_USDC-PERPETUAL",
                "order_state": "filled",
                "filled_amount": 0.1,
                "average_price": 91000.0,
                "trades": [stop_trade],
            }

        def get_user_trades_by_instrument_and_time(self, *args, **kwargs):
            return []

    ex = MockExchange()
    entry = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
        client_order_id="f09_entry_1", instrument_id="BTC_USDC-PERPETUAL",
        side="BUY", quantity="0.1", settlement_currency="USDC", reduce_only=False,
    )
    ledger.transition(entry["intent_id"], OrderState.SUBMITTING, event_type="TEST")
    ledger.transition(entry["intent_id"], OrderState.ACKNOWLEDGED, event_type="TEST", exchange_order_id="ex-entry-1")
    gw.observe_order_state(
        {
            "order_id": "ex-entry-1", "instrument_name": "BTC_USDC-PERPETUAL",
            "order_state": "filled", "filled_amount": 0.1, "average_price": 95000.0,
            "trades": [entry_trade],
        },
        client=ex,
    )
    tids, oids, labels = ledger.claimed_trade_and_order_ids(
        exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09", instrument_id="BTC_USDC-PERPETUAL"
    )
    assert "TR-ENTRY-1" in tids
    assert "ex-entry-1" in oids
    assert "f09_entry_1" in labels

    # Link a protective stop, observe speed_bumped without latching UNKNOWN, then poll native stop fill -> FLAT_VERIFIED
    stop = ledger.create_intent(
        exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
        client_order_id="f09_stop_1", instrument_id="BTC_USDC-PERPETUAL",
        side="SELL", quantity="0.1", settlement_currency="USDC", reduce_only=True,
        payload={"order_type": "stop_market", "trigger": "mark_price", "trigger_price": "91000.0"},
    )
    ledger.transition(stop["intent_id"], OrderState.SUBMITTING, event_type="TEST")
    ledger.transition(stop["intent_id"], OrderState.ACKNOWLEDGED, event_type="TEST", exchange_order_id="ex-stop-1")
    gw.confirm_protection(
        entry_client_order_id="f09_entry_1",
        stop_client_order_id="f09_stop_1",
        protective_order_id="ex-stop-1",
        protected_quantity="0.1",
        live_signed_position="0.1",
    )
    assert ledger.get_intent(entry["intent_id"])["protection_state"] == "PROTECTED"

    # Transient speed_bumped state must not mark UNKNOWN
    gw.observe_order_state({"order_id": "ex-stop-1", "order_state": "speed_bumped", "filled_amount": 0.0}, client=ex)
    assert ledger.get_intent(stop["intent_id"])["state"] != OrderState.UNKNOWN.value

    gw.reconcile_unresolved_intents(ex, flat_recheck_delay_s=0.0)
    assert ledger.get_intent(entry["intent_id"])["protection_state"] == "FLAT_VERIFIED"


def test_f09_db_preflight_fails_closed_when_dsn_empty():
    with pytest.raises(RuntimeError, match="EXECUTION_LEDGER_DSN is empty"):
        check_f09_db_privileges("")


def test_ast_lint_no_bare_pos_size_subscript_in_f09_ratchet():
    src = Path("scripts/run_f09_testnet_live.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "ratchet_open_position_stops":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant) and sub.slice.value == "size":
                    pytest.fail("Bare pos['size'] subscript is forbidden inside ratchet_open_position_stops")
