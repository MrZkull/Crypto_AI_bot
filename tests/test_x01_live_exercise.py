"""Unit tests for X01 live cycle execution, live bracket/stop-fill/partial-fill paths, chaos scenarios, and clean-day rollup."""
from __future__ import annotations

from scripts.run_x01_testnet_exercise import execute_x01_live_cycle, summarize_x01_scenario_coverage


class FakeX01Client:
    def __init__(self):
        self.placed = []
        self.stops = []
        self.edited = []
        self.cancelled = []
        self.reduced = []

    def get_positions(self):
        return []

    def get_all_open_orders(self):
        return []

    def position_size_from_record(self, pos):
        return float(pos.get("size") or 0.0)

    def get_instrument_info(self, symbol):
        return {"is_active": True}

    def get_order_book_spread(self, symbol):
        return {"best_bid": 1999.5, "best_ask": 2000.5, "spread_pct": 0.0005}

    def get_min_trade_amount(self, symbol):
        return 0.001

    def round_price(self, symbol, price):
        return round(float(price), 2)

    def place_limit_order(self, symbol, side, amount, price, stop_price=None, use_reduce_only=False, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"oid_{len(self.placed) + 1}"
        self.placed.append((symbol, side, amount, price, client_label))
        return {"order": {"order_id": oid}}

    def place_market_order(self, symbol, side, amount, reduce_only=False, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"mkt_{len(self.placed) + 1}"
        self.placed.append((symbol, side, amount, 2000.0, client_label))
        return {"order": {"order_id": oid, "order_state": "filled", "filled_amount": amount, "average_price": 2000.0}}

    def place_stop_loss(self, symbol, side, amount, stop_price, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"sl_{len(self.stops) + 1}"
        self.stops.append((symbol, side, amount, stop_price, client_label))
        return {"order": {"order_id": oid, "order_state": "untriggered"}}

    def edit_stop_loss_trigger(self, symbol, order_id, side, stop_price, *, client_label, expected_current_stop_price):
        self.edited.append((symbol, order_id, side, stop_price, expected_current_stop_price))
        return {"order": {"order_id": order_id, "trigger_price": stop_price}}

    def place_reduce_only_market_order(self, symbol, side, amount, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"flat_{len(self.reduced) + 1}"
        self.reduced.append((symbol, side, amount, client_label))
        return {"order": {"order_id": oid, "order_state": "filled", "filled_amount": amount}}

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return {"result": "cancelled"}


def test_x01_probe_cancel_and_clean_day_rollup(tmp_path):
    client = FakeX01Client()
    actions = [{
        "action_type": "TIME_EXIT_OR_CANCEL",
        "client_order_id": "x01_1_abc",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "side": "BUY",
        "max_notional_usdc": "50",
    }]
    res = execute_x01_live_cycle(client, actions, chaos_mode="NONE", cycle_index=1, exercise_path="PROBE_CANCEL")
    assert res["stop_breaches"] == []
    assert "cancel_replace" in res["scenarios_hit"]
    assert len(client.placed) == 1
    assert len(client.cancelled) == 1

    tfile = tmp_path / "x01.jsonl"
    tfile.write_text(
        '{"timestamp_utc": "2026-12-03T10:00:00+00:00", "status": "LIVE_TESTNET_EXERCISED", "chaos_mode": "NONE", "testnet_positions_count": 0, "scenarios_hit": ["cancel_replace"], "stop_breaches": []}\n',
        encoding="utf-8",
    )
    cov = summarize_x01_scenario_coverage(tfile)
    assert cov["counts"]["cancel_replace"] == 1
    assert cov["x01_clean_days"] == 1
    assert cov["halt_required"] is False


def test_x01_live_bracket_stop_fill_and_partial_fill_paths():
    actions = [{
        "action_type": "ENTRY_BRACKET",
        "client_order_id": "x01_2_brk",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "side": "BUY",
        "max_notional_usdc": "50",
    }]

    c1 = FakeX01Client()
    r1 = execute_x01_live_cycle(c1, actions, chaos_mode="NONE", cycle_index=2, exercise_path="LIVE_BRACKET")
    assert r1["stop_breaches"] == []
    assert r1["scenarios_hit"] == ["trailing_edit", "tp_fill"]

    c2 = FakeX01Client()
    r2 = execute_x01_live_cycle(c2, actions, chaos_mode="NONE", cycle_index=3, exercise_path="STOP_FILL")
    assert r2["stop_breaches"] == []
    assert r2["scenarios_hit"] == ["stop_fill"]

    c3 = FakeX01Client()
    r3 = execute_x01_live_cycle(c3, actions, chaos_mode="NONE", cycle_index=4, exercise_path="PARTIAL_FILL")
    assert r3["stop_breaches"] == []
    assert r3["scenarios_hit"] == ["partial_fill", "tp_fill"]
    assert len(c3.cancelled) == 2  # remainder limit + protective stop


def test_x01_chaos_modes_record_scenarios_and_flatten():
    client = FakeX01Client()
    actions = [{
        "action_type": "ENTRY_BRACKET",
        "client_order_id": "x01_3_ch",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "side": "SELL",
        "max_notional_usdc": "50",
    }]
    res_to = execute_x01_live_cycle(client, actions, chaos_mode="TIMEOUT", cycle_index=3)
    assert res_to["scenarios_hit"] == ["timeout"]

    res_sub = execute_x01_live_cycle(client, actions, chaos_mode="CRASH_AFTER_SUBMIT", cycle_index=4)
    assert res_sub["scenarios_hit"] == ["crash_after_submit"]

    res_fill = execute_x01_live_cycle(client, actions, chaos_mode="CRASH_AFTER_FILL_BEFORE_STOP", cycle_index=5)
    assert res_fill["scenarios_hit"] == ["crash_after_fill_before_stop"]
    assert "entry_without_verified_stop" in res_fill["stop_breaches"]
    assert len(client.reduced) == 1
