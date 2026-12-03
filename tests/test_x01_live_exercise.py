"""Tests for generated docs/LANES.md, X01 native vs simulated coverage, and read-only gate status."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from scripts.check_f09_gate_status import (
    compute_slot_realization_from_timestamps,
    parse_signed_decisions_attestations,
)
from scripts.generate_lanes_doc import render_lanes_markdown
from scripts.run_x01_testnet_exercise import execute_x01_live_cycle, summarize_x01_scenario_coverage


class FakeNativeX01Client:
    def __init__(self):
        self.placed = []
        self.stops = []
        self.edited = []
        self.cancelled = []
        self.reduced = []
        self.order_states = {}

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
        oid = f"lim_{len(self.placed) + 1}"
        self.placed.append((symbol, side, amount, price, use_reduce_only, client_label))
        if use_reduce_only and abs(float(price) - 1999.5) < 2.0:
            self.order_states[oid] = {"order_id": oid, "order_state": "filled", "filled_amount": amount}
            return {"order": {"order_id": oid, "order_state": "filled", "filled_amount": amount}}
        self.order_states[oid] = {"order_id": oid, "order_state": "open", "filled_amount": 0.0}
        return {"order": {"order_id": oid, "order_state": "open", "filled_amount": 0.0}}

    def place_market_order(self, symbol, side, amount, reduce_only=False, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"mkt_{len(self.placed) + 1}"
        self.placed.append((symbol, side, amount, 2000.0, reduce_only, client_label))
        return {"order": {"order_id": oid, "order_state": "filled", "filled_amount": amount, "average_price": 2000.0}}

    def place_stop_loss(self, symbol, side, amount, stop_price, *, client_label=None):
        assert str(client_label or "").startswith("x01_")
        oid = f"sl_{len(self.stops) + 1}"
        self.stops.append((symbol, side, amount, stop_price, client_label))
        self.order_states[oid] = {"order_id": oid, "order_state": "triggered", "filled_amount": amount, "average_price": stop_price}
        return {"order": {"order_id": oid, "order_state": "untriggered"}}

    def is_sl_triggered(self, order):
        return str((order or {}).get("order_state") or "").lower() in {"triggered", "filled"}

    def get_order(self, order_id):
        return self.order_states.get(order_id, {"order_id": order_id, "order_state": "open"})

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


def test_lanes_markdown_matches_workflows():
    repo = Path(__file__).resolve().parent.parent
    expected = render_lanes_markdown(repo)
    assert (repo / "docs" / "LANES.md").read_text(encoding="utf-8") == expected


def test_native_vs_simulated_x01_scenarios_and_clean_day_denominator(tmp_path):
    actions = [{
        "action_type": "ENTRY_BRACKET",
        "client_order_id": "x01_10_nat",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "side": "BUY",
        "max_notional_usdc": "50",
    }]

    c_stop = FakeNativeX01Client()
    r_stop = execute_x01_live_cycle(c_stop, actions, chaos_mode="NONE", cycle_index=10, exercise_path="NATIVE_STOP_TRIGGER", native_wait_seconds=1)
    assert "native_stop_trigger" in r_stop["native_scenarios_hit"]
    assert r_stop["simulated_scenarios_hit"] == []

    c_tp = FakeNativeX01Client()
    r_tp = execute_x01_live_cycle(c_tp, actions, chaos_mode="NONE", cycle_index=11, exercise_path="NATIVE_TP_FILL", native_wait_seconds=1)
    assert "native_tp_fill" in r_tp["native_scenarios_hit"]

    c_both = FakeNativeX01Client()
    r_both = execute_x01_live_cycle(c_both, actions, chaos_mode="NONE", cycle_index=12, exercise_path="STOP_WITH_RESTING_TP", native_wait_seconds=1)
    assert "stop_with_resting_tp" in r_both["native_scenarios_hit"]
    assert len(c_both.cancelled) >= 1

    c_pair = FakeNativeX01Client()
    r_pair = execute_x01_live_cycle(c_pair, actions, chaos_mode="NONE", cycle_index=13, exercise_path="MULTI_POSITION_PAIR", native_wait_seconds=1)
    assert "multi_position_pair" in r_pair["native_scenarios_hit"]

    from deribit_execution_gateway import ExecutionGatewayBlocked
    c_flip = FakeNativeX01Client()
    orig_place_mkt = c_flip.place_market_order
    def _guarded_place_mkt(symbol, side, amount, reduce_only=False, *, client_label=None):
        if str(client_label or "").endswith("_fl"):
            raise ExecutionGatewayBlocked("Opposite-direction flip blocked by durable gateway")
        return orig_place_mkt(symbol, side, amount, reduce_only=reduce_only, client_label=client_label)
    c_flip.place_market_order = _guarded_place_mkt
    r_flip = execute_x01_live_cycle(c_flip, actions, chaos_mode="NONE", cycle_index=14, exercise_path="OPPOSITE_DIR_FLIP_GUARD")
    assert "opposite_dir_flip_blocked" in r_flip["native_scenarios_hit"]

    c_prog_tp = FakeNativeX01Client()
    c_prog_tp.place_limit_order = lambda symbol, side, amount, price, stop_price=None, use_reduce_only=False, *, client_label=None: {
        "order": {"order_id": "tp_unfilled", "order_state": "open", "filled_amount": 0.0}
    }
    r_prog_tp = execute_x01_live_cycle(c_prog_tp, actions, chaos_mode="NONE", cycle_index=15, exercise_path="NATIVE_TP_FILL", native_wait_seconds=1)
    assert "programmatic_tp_exit" in r_prog_tp["simulated_scenarios_hit"]
    assert "native_tp_fill" not in r_prog_tp["native_scenarios_hit"]

    c_fault = FakeNativeX01Client()
    r_fault = execute_x01_live_cycle(c_fault, actions, chaos_mode="INJECTED_API_FAULTS", cycle_index=16)
    assert "injected_api_faults" in r_fault["simulated_scenarios_hit"]

    tfile = tmp_path / "x01_denom.jsonl"
    lines = [
        f'{{"run_id": "r_{i}", "timestamp_utc": "2026-12-03T10:00:00+00:00", "status": "LIVE_TESTNET_EXERCISED", "chaos_mode": "NONE", "testnet_positions_count": 0, "native_scenarios_hit": ["cancel_replace"], "stop_breaches": []}}'
        for i in range(42)
    ]
    tfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cov_42 = summarize_x01_scenario_coverage(tfile, expected_cycles_per_day=48, min_completion_ratio=0.90)
    assert cov_42["x01_clean_days"] == 0

    lines.append('{"run_id": "r_43", "timestamp_utc": "2026-12-03T10:30:00+00:00", "status": "LIVE_TESTNET_EXERCISED", "chaos_mode": "NONE", "testnet_positions_count": 0, "native_scenarios_hit": ["cancel_replace"], "stop_breaches": []}')
    tfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cov_43 = summarize_x01_scenario_coverage(tfile, expected_cycles_per_day=48, min_completion_ratio=0.90)
    assert cov_43["x01_clean_days"] == 1


def test_gate_status_slot_realization_and_signed_decisions():
    repo = Path(__file__).resolve().parent.parent
    refs = parse_signed_decisions_attestations(repo / "DECISIONS.md")
    assert refs["KILL_SWITCH_DRILLS_20261203"]["status"] == "PASSED"
    assert refs["LEGAL_TAX_COMPLIANCE_20261203"]["status"] == "PASSED"

    ts_list = [
        datetime(2026, 12, 3, 0, 6, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 4, 8, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 8, 5, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 12, 10, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 16, 5, tzinfo=timezone.utc),
        datetime(2026, 12, 3, 20, 7, tzinfo=timezone.utc),
    ]
    stats = compute_slot_realization_from_timestamps(ts_list, tolerance_seconds=900)
    assert stats["expected_slots"] == 6
    assert stats["realized_slots"] == 6
    assert stats["slot_realization_pct"] == 100.0

    from f09_graduation_gates import evaluate_gate_e_bayesian_sequential, evaluate_gate_o_operations
    small_sample_gate_e = evaluate_gate_e_bayesian_sequential([1.5] * 20)
    assert small_sample_gate_e["prospective_trades"] == 20
    assert small_sample_gate_e["unlocked_tier"] == 0
    assert small_sample_gate_e["verdict"] == "INSUFFICIENT_PROSPECTIVE_TRADES"

    full_sample_gate_e = evaluate_gate_e_bayesian_sequential([0.45] * 80)
    assert full_sample_gate_e["prospective_trades"] == 80
    assert full_sample_gate_e["unlocked_tier"] >= 1

    blocked_unprotected = evaluate_gate_o_operations({
        "x01_clean_days": 14,
        "f09_forward_days": 28,
        "unprotected_positions": 1,
        "unreconciled_positions": 0,
        "slot_realization_pct": 100.0,
        "shadow_costs_within_budget": True,
        "kill_switch_drills_passed": True,
        "legal_and_tax_checks_done": True,
    })
    assert blocked_unprotected["passed"] is False
    assert "zero_unprotected_positions" in blocked_unprotected["missing"]


def test_evaluate_all_gates_readonly_parses_neon_x01_payload_schema(monkeypatch):
    from scripts import check_f09_gate_status as mod

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            if "FROM x01_exercise_runs" in sql:
                self._result = self._rows["x01"]
            elif "FROM f09_forward_cycles" in sql:
                self._result = self._rows["f09_cycles"]
            else:
                self._result = self._rows["unprotected"]

        def fetchall(self):
            return self._result

    class _FakeConn:
        def __init__(self, rows):
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return _FakeCursor(self._rows)

    sample_rows = {
        "x01": [
            {
                "id": 9,
                "account_id": "deribit_testnet_x01",
                "cycle_index": 997941,
                "mode": "live-testnet",
                "chaos_mode": "NONE",
                "status": "LIVE_TESTNET_EXERCISED",
                "halt_required": False,
                "payload_json": {"stop_breaches": [], "testnet_positions_count": 0},
                "created_at_utc": datetime(2026, 12, 3, 10, 44, tzinfo=timezone.utc),
            }
        ],
        "f09_cycles": [
            {
                "cycle_id": "c1",
                "status": "OK",
                "open_positions_count": 1,
                "quarantined_locked_count": 0,
                "is_pre_clock": False,
                "payload_json": {},
                "created_at_utc": datetime(2026, 12, 3, 12, 5, tzinfo=timezone.utc),
            }
        ],
        "unprotected": [],
    }

    monkeypatch.setenv("EXECUTION_LEDGER_DSN", "postgresql://user:pass@localhost/f09")
    monkeypatch.setenv("X01_NEON_DSN", "postgresql://user:pass@localhost/x01")
    monkeypatch.setattr(mod, "_connect_readonly", lambda dsn, sslmode: _FakeConn(sample_rows))

    report = mod.evaluate_all_gates_readonly()
    assert report["db_errors"] == []
    assert report["x01_summary"]["total_deduped_live_runs"] == 1
    assert report["x01_summary"]["daily_cycle_counts"] == {"2026-12-03": 1}
    assert report["x01_summary"]["unprovoked_breaches"] == 0
    assert report["gate_o"]["checks"]["zero_unprotected_positions"] is True
