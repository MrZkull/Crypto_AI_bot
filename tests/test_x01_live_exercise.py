"""Unit tests for X01 live cycle execution, chaos scenarios, and coverage aggregation."""
from __future__ import annotations

from scripts.run_x01_testnet_exercise import execute_x01_live_cycle, summarize_x01_scenario_coverage


class FakeX01Client:
    def __init__(self):
        self.placed = []
        self.cancelled = []

    def get_positions(self):
        return []

    def get_all_open_orders(self):
        return []

    def position_size_from_record(self, pos):
        return float(pos.get("size") or 0.0)

    def get_instrument_info(self, symbol):
        return {"is_active": True}

    def get_order_book_spread(self, symbol):
        return {"mark_price": 2000.0, "mid_price": 2000.0}

    def get_min_trade_amount(self, symbol):
        return 0.001

    def place_limit_order(self, symbol, side, amount, price, stop_price=None, use_reduce_only=False, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"oid_{len(self.placed) + 1}"
        self.placed.append((symbol, side, amount, price, client_label))
        return {"order": {"order_id": oid}}

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return {"result": "cancelled"}


def test_x01_live_cycle_places_x01_order_cancels_and_records_coverage(tmp_path):
    client = FakeX01Client()
    actions = [{
        "client_order_id": "x01_1_abc",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "side": "BUY",
        "max_notional_usdc": "50",
    }]
    res = execute_x01_live_cycle(client, actions, chaos_mode="NONE", cycle_index=1)
    assert res["stop_breaches"] == []
    assert "cancel_replace" in res["scenarios_hit"]
    assert len(client.placed) == 1
    assert len(client.cancelled) == 1

    tfile = tmp_path / "x01.jsonl"
    tfile.write_text('{"scenarios_hit": ["cancel_replace"], "stop_breaches": []}\n', encoding="utf-8")
    cov = summarize_x01_scenario_coverage(tfile)
    assert cov["counts"]["cancel_replace"] == 1
    assert cov["halt_required"] is False
