"""Regression tests covering all 4 X01 workflow failure modes & strict safety guards."""
from __future__ import annotations

import pytest

from scripts.run_x01_testnet_exercise import (
    _book_is_healthy_for_mark,
    _clamp_stop_trigger_to_mark,
    _heal_stale_protected_parents_if_flat,
    _reconcile_x01_unresolved_mutations,
    _release_x01_startup_breaker_if_verified,
    _safe_reduce_only_exit,
    execute_x01_live_cycle,
    reconcile_and_flatten_x01_account,
)


def test_safe_reduce_only_exit_skips_when_already_flat() -> None:
    called = []

    class FlatClient:
        def get_positions(self):
            return []

        def place_reduce_only_market_order(self, *args, **kwargs):
            called.append(args)
            raise AssertionError("Should not submit reduce-only order when already flat")

    res = _safe_reduce_only_exit(
        FlatClient(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=1
    )
    assert res["already_flat"] is True
    assert called == []


def test_safe_reduce_only_exit_handles_exact_invalid_reduce_only_when_flat() -> None:
    class RaceClient:
        def __init__(self) -> None:
            self.checks = 0

        def get_positions(self):
            self.checks += 1
            if self.checks == 1:
                return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.0005}]
            return []

        def place_reduce_only_market_order(self, *args, **kwargs):
            raise RuntimeError("Deribit RPC private/sell failed (code=11030): other_reject invalid_reduce_only_order")

    res = _safe_reduce_only_exit(
        RaceClient(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=2
    )
    assert res["already_flat"] is True


def test_safe_reduce_only_exit_does_not_swallow_generic_11030_when_position_open() -> None:
    class Generic11030Client:
        def get_positions(self):
            return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.0005}]

        def place_reduce_only_market_order(self, *args, **kwargs):
            raise RuntimeError("Deribit RPC private/sell failed (code=11030): other_reject price_band")

    with pytest.raises(RuntimeError, match="price_band"):
        _safe_reduce_only_exit(
            Generic11030Client(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=3
        )


def test_heal_stale_protected_parents_is_fail_closed_and_x01_only() -> None:
    marked = []

    class StubClient:
        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": -0.0172}]

        def get_all_open_orders(self):
            return []

    class StubLedger:
        def find_parent_intents_for_instrument(self, *, exchange, environment, account_id, instrument_id):
            if instrument_id == "BTC_USDC-PERPETUAL":
                return [{"intent_id": "btc-stale", "client_order_id": "x01_123_en", "protection_state": "PROTECTED"}]
            if instrument_id == "ETH_USDC-PERPETUAL":
                return [{"intent_id": "eth-live", "client_order_id": "x01_456_en", "protection_state": "PROTECTED"}]
            return []

        def mark_flat_verified(self, intent_id, *, evidence=None, **kwargs):
            marked.append((intent_id, evidence))

    with pytest.raises(PermissionError):
        _heal_stale_protected_parents_if_flat(StubClient(), None, StubLedger(), "deribit_testnet_f09", lane="F09")

    healed = _heal_stale_protected_parents_if_flat(StubClient(), None, StubLedger(), "deribit_testnet_x01", lane="X01")
    assert [h["intent_id"] for h in healed] == ["btc-stale"]
    assert len(marked) == 1


def test_heal_flat_verified_with_nonzero_required_protection_quantity(tmp_path) -> None:
    from exchange_reliability import ExecutionLedger

    class FlatClient:
        def get_positions(self):
            return []

        def get_all_open_orders(self):
            return []

    ledger = ExecutionLedger(str(tmp_path / "x01_heal.db"))
    try:
        intent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_x01",
            client_order_id="x01_stuck_flat_verified",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity="0.001",
            settlement_currency="USDC",
        )
        iid = intent["intent_id"]
        with ledger._lock:
            ledger._conn.execute(
                "UPDATE order_intents SET state='FILLED', filled_quantity='0.001', "
                "required_protection_quantity='0.001', protection_state='FLAT_VERIFIED' WHERE intent_id=?",
                (iid,),
            )
            ledger._conn.commit()
        assert len(ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01")) == 1

        healed = _heal_stale_protected_parents_if_flat(FlatClient(), None, ledger, "deribit_testnet_x01", lane="X01")
        assert [h["intent_id"] for h in healed] == [iid]
        assert ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01") == []

        next_intent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_x01",
            client_order_id="x01_next_entry_ok",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity="0.001",
            settlement_currency="USDC",
        )
        assert next_intent["client_order_id"] == "x01_next_entry_ok"
    finally:
        ledger.close()


def test_reconcile_and_flatten_falls_back_when_ioc_returns_empty_due_to_spread() -> None:
    calls: list[tuple[str, str, str, float]] = []

    class WideSpreadClient:
        def __init__(self) -> None:
            self.flat = False

        def get_all_open_orders(self):
            return []

        def get_positions(self):
            return [] if self.flat else [{"instrument_name": "XRP_USDC-PERPETUAL", "size": 20.0}]

        def position_size_from_record(self, rec):
            return float(rec.get("size") or 0.0)

        def get_instrument_name(self, sym):
            return "XRP_USDC-PERPETUAL"

        def place_market_order(self, sym, side, qty, reduce_only=False, client_label=None):
            calls.append(("ioc", sym, side, qty))
            return {}

        def _post_direct(self, method, body):
            calls.append(("raw", body["instrument_name"], method, body["amount"]))
            self.flat = True
            return {"order": {"order_id": "raw_1", "order_state": "filled", "filled_amount": body["amount"]}}

    out = reconcile_and_flatten_x01_account(WideSpreadClient(), cycle_index=123)
    assert out["cleanup_used_raw_fallback"] is True
    assert out["testnet_positions_count"] == 0
    assert calls[0][0] == "ioc"
    assert calls[1][0] == "raw"


def test_safe_reduce_only_exit_prefers_ioc_on_full_client_before_market_order() -> None:
    called: list[str] = []

    class FullClient:
        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": 0.01}]

        def get_order_book_spread(self, sym):
            return {"best_bid": 2000.0, "best_ask": 2001.0, "spread_pct": 0.0005}

        def place_market_order(self, sym, side, qty, reduce_only=False, client_label=None):
            called.append("ioc")
            return {"order": {"order_id": "ioc_1", "order_state": "filled", "filled_amount": qty}}

        def place_reduce_only_market_order(self, *args, **kwargs):
            called.append("mkt")
            raise AssertionError("Should not invoke raw market order when IOC exit fills cleanly")

    res = _safe_reduce_only_exit(
        FullClient(), "ETH", "ETH_USDC-PERPETUAL", "SELL", 0.01, client_label="x01_ex", cycle_index=4
    )
    assert called == ["ioc"]
    assert res["order"]["order_id"] == "ioc_1"


def test_clamp_stop_trigger_widen_on_retry_and_collar_margin() -> None:
    class BandClient:
        def get_instrument_name(self, sym):
            return "BTC_USDC-PERPETUAL"

        def get_tick_size(self, sym):
            return 0.5

        def round_price(self, sym, px):
            return round(px * 2.0) / 2.0

        def _get(self, path, params):
            return {"mark_price": 45000.0, "min_price": 42000.0, "max_price": 47500.0}

    c = BandClient()
    # Within 1% of max_price (47500 * 0.99 = 47025) must be rejected to prevent 10007 price_too_high
    assert _book_is_healthy_for_mark(c, "BTCUSDT", 45100.0, 45090.0, 47100.0, 0.001) is False
    tight = _clamp_stop_trigger_to_mark(c, "BTCUSDT", "BUY", 45050.0, buffer_pct=0.0015)
    wider = _clamp_stop_trigger_to_mark(c, "BTCUSDT", "BUY", 45050.0, buffer_pct=0.020)
    assert wider < tight < 45000.0


def test_execute_x01_live_cycle_widens_stop_on_10034_retry() -> None:
    attempts: list[float] = []

    class Retry10034Client:
        def get_positions(self):
            return []

        def get_all_open_orders(self):
            return []

        def get_instrument_info(self, sym):
            return {"is_active": True}

        def get_instrument_name(self, sym):
            return "ETH_USDC-PERPETUAL"

        def get_order_book_spread(self, sym):
            return {"best_bid": 1999.5, "best_ask": 2000.5, "spread_pct": 0.0005}

        def _get(self, path, params):
            return {"mark_price": 2000.0, "min_price": 1500.0, "max_price": 2500.0}

        def get_min_trade_amount(self, sym):
            return 0.001

        def get_tick_size(self, sym):
            return 0.05

        def round_price(self, sym, px):
            return round(float(px), 2)

        def place_market_order(self, sym, side, qty, reduce_only=False, client_label=None):
            return {"order": {"order_id": f"m_{side}", "order_state": "filled", "filled_amount": qty, "average_price": 2000.0}}

        def place_stop_loss(self, sym, side, qty, stop_price, client_label=None):
            attempts.append(float(stop_price))
            if len(attempts) == 1:
                raise RuntimeError("Deribit RPC private/sell failed (code=10034): trigger_price_too_high")
            return {"order": {"order_id": "sl_r1", "order_state": "untriggered", "trigger_price": stop_price}}

        def get_order(self, oid):
            return {"order_id": oid, "order_state": "untriggered"}

        def cancel_order(self, oid):
            return {"result": "cancelled"}

    res = execute_x01_live_cycle(
        Retry10034Client(),
        [{
            "action_type": "ENTRY_BRACKET",
            "client_order_id": "x01_77_retry",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "side": "BUY",
            "max_notional_usdc": "25",
        }],
        chaos_mode="NONE",
        cycle_index=77,
        exercise_path="NATIVE_STOP_TRIGGER",
        native_wait_seconds=1,
    )
    assert len(attempts) == 2
    assert attempts[1] < attempts[0]
    assert res["stop_breaches"] == []


def test_reconcile_x01_unresolved_mutations_clears_submitting_and_unknown_and_is_x01_only(tmp_path) -> None:
    from deribit_execution_gateway import create_deribit_execution_gateway
    from exchange_reliability import CircuitBreaker, ExecutionLedger

    ledger = ExecutionLedger(str(tmp_path / "x01_mut.sqlite3"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_x01", owner_id="x01-owner", close_ledger=False,
    )
    try:
        lease_kw = gw._lease_kwargs()
        # 1) Stuck SUBMITTING CANCEL where order is already cancelled on Deribit
        ledger.begin_mutation(
            mutation_id="mut-sub-cancel",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_x01",
            operation="CANCEL",
            resource_id="ord-cancelled-1",
            request_hash="h1",
            payload={"request": {"order_id": "ord-cancelled-1"}},
            **lease_kw,
        )
        # Cannot start another mutation until mut-sub-cancel resolves; resolve it directly via ledger for test #2?
        # Wait: begin_mutation enforces one unresolved mutation per account at a time, so verify resolve_all in sequence.
        class _ReadClient:
            def get_all_open_orders(self):
                return [{"order_id": "ord-edit-open-1", "order_state": "untriggered", "trigger_price": 1950.0, "label": "x01_sl"}]

            def get_order(self, oid):
                if oid == "ord-cancelled-1":
                    return {"order_id": oid, "order_state": "cancelled"}
                if oid == "ord-edit-open-1":
                    return {"order_id": oid, "order_state": "untriggered", "trigger_price": 1950.0}
                return {"order_id": oid, "order_state": "not_found"}

        rc = _ReadClient()
        with pytest.raises(PermissionError):
            _reconcile_x01_unresolved_mutations(rc, gw, ledger, "deribit_testnet_f09", lane="X01")
        with pytest.raises(PermissionError):
            _reconcile_x01_unresolved_mutations(rc, gw, ledger, "deribit_testnet_f10", lane="X01")

        healed1 = _reconcile_x01_unresolved_mutations(rc, gw, ledger, "deribit_testnet_x01")
        assert len(healed1) == 1
        assert healed1[0]["prior_state"] == "SUBMITTING"
        assert healed1[0]["resolved_state"] == "ACKNOWLEDGED"
        assert ledger.unresolved_mutations(exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01") == []

        # 2) Stuck UNKNOWN EDIT where stop trigger did NOT change on exchange -> REJECTED + still unblocks begin_mutation
        ledger.begin_mutation(
            mutation_id="mut-unk-edit",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_x01",
            operation="EDIT",
            resource_id="ord-edit-open-1",
            request_hash="h2",
            payload={"request": {"order_id": "ord-edit-open-1", "trigger_price": 1960.0}},
            **lease_kw,
        )
        ledger.finish_mutation("mut-unk-edit", state="UNKNOWN", payload={"err": "timeout"}, **lease_kw)

        # Verify breaker release blocks while unresolved mutation exists
        rel_blocked = _release_x01_startup_breaker_if_verified(rc, gw, ledger, "deribit_testnet_x01")
        assert rel_blocked["released"] is False
        assert rel_blocked["reason"] == "remaining_unresolved_mutations"

        healed2 = _reconcile_x01_unresolved_mutations(rc, gw, ledger, "deribit_testnet_x01")
        assert len(healed2) == 1
        assert healed2[0]["prior_state"] == "UNKNOWN"
        assert healed2[0]["resolved_state"] == "REJECTED"
        assert ledger.unresolved_mutations(exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01") == []

        # Now a new control mutation succeeds instead of failing with UnresolvedExecutionState
        res = gw.execute_control_mutation(
            "/private/cancel",
            {"order_id": "ord-cancelled-1"},
            lambda: {"order_id": "ord-cancelled-1", "order_state": "cancelled"},
        )
        assert res["order_id"] == "ord-cancelled-1"
    finally:
        gw.close()
        ledger.close()


def test_execute_x01_live_cycle_trailing_edit_records_attempt_and_flattens_on_error() -> None:
    calls: list[str] = []

    class FailingEditClient:
        def __init__(self) -> None:
            self.pos_size = 0.0

        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": self.pos_size}] if self.pos_size else []

        def position_size_from_record(self, rec):
            return float(rec.get("size") or 0.0)

        def get_all_open_orders(self):
            return []

        def get_instrument_info(self, sym):
            return {"is_active": True}

        def get_instrument_name(self, sym):
            return "ETH_USDC-PERPETUAL"

        def get_order_book_spread(self, sym):
            return {"best_bid": 1999.5, "best_ask": 2000.5, "spread_pct": 0.0005}

        def _get(self, path, params):
            return {"mark_price": 2000.0, "min_price": 1500.0, "max_price": 2500.0}

        def get_min_trade_amount(self, sym):
            return 0.001

        def get_tick_size(self, sym):
            return 0.05

        def round_price(self, sym, px):
            return round(float(px), 2)

        def place_market_order(self, sym, side, qty, reduce_only=False, client_label=None):
            calls.append(f"mkt:{side}:{reduce_only}")
            if str(side).upper() == "BUY" and not reduce_only:
                self.pos_size = float(qty)
            elif reduce_only:
                self.pos_size = 0.0
            return {"order": {"order_id": f"m_{side}", "order_state": "filled", "filled_amount": qty, "average_price": 2000.0}}

        def place_stop_loss(self, sym, side, qty, stop_price, client_label=None):
            calls.append(f"sl:{side}:{stop_price}")
            return {"order": {"order_id": "sl_1", "order_state": "untriggered", "trigger_price": stop_price}}

        def edit_stop_loss_trigger(self, *args, **kwargs):
            raise RuntimeError("Stop edit outcome is unknown (ExecutionGatewayBlocked); reconcile the existing order ID")

        def cancel_order(self, oid):
            calls.append(f"cancel:{oid}")
            return {"order_state": "cancelled"}

    partial: dict = {}
    with pytest.raises(RuntimeError, match="ExecutionGatewayBlocked"):
        execute_x01_live_cycle(
            FailingEditClient(),
            [{
                "action_type": "ENTRY_BRACKET",
                "client_order_id": "x01_88_edit",
                "instrument_name": "ETH_USDC-PERPETUAL",
                "side": "BUY",
                "max_notional_usdc": "25",
            }],
            chaos_mode="NONE",
            cycle_index=88,
            exercise_path="TRAILING_EDIT",
            _partial_out=partial,
        )
    assert "trailing_edit" in partial["native_scenarios_attempted"]
    assert "mkt:SELL:True" in calls
    assert "cancel:sl_1" in calls
