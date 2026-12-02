"""Pre-Testnet Batch 1: Edge-case tests for PG read-only/advisory lock, manual tiers,
liquidation/funding guard, macro calendar blackout, and Deribit tick-size refresh."""
from __future__ import annotations

from decimal import Decimal
from unittest.mock import MagicMock

import pytest

from adaptive_capital_and_cost_gate import (
    evaluate_liquidation_and_funding_guard,
    evaluate_macro_calendar_gate,
    resolve_configured_tier,
)
from deribit_client import DeribitClient, DeribitRPCError
from postgres_execution_ledger import PostgresExecutionLedger


class _FakeCur:
    def __init__(self, rows=None):
        self.executed = []
        self._rows = list(rows or [])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None


class _FakeConn:
    def __init__(self, cur):
        self._cur = cur

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def cursor(self):
        return self._cur


def test_postgres_readonly_protection_queries_do_not_require_writer_fence():
    cur1 = _FakeCur([{"parent_intent_id": "p-1", "protective_intent_id": "s-1", "active": True}])
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger.require_writer_fence = True
    ledger._connect = lambda: _FakeConn(cur1)

    links = ledger.active_protection_links("p-1")
    assert len(links) == 1
    assert all("run_leases" not in sql for sql, _ in cur1.executed)

    cur2 = _FakeCur([{"parent_intent_id": "p-1"}])
    ledger._connect = lambda: _FakeConn(cur2)
    parents = ledger.active_protection_parent_ids("s-1")
    assert parents == ["p-1"]
    assert all("run_leases" not in sql for sql, _ in cur2.executed)


def test_postgres_begin_mutation_uses_advisory_lock_not_table_lock():
    import inspect
    src = inspect.getsource(PostgresExecutionLedger.begin_mutation)
    assert "LOCK TABLE" not in src
    assert "pg_advisory_xact_lock" in src
    assert "execution_mutations|" in src


def test_configured_tier_never_auto_upgrades_on_equity_growth():
    # Even if equity reaches $250, an account pinned to T0_MICRO stays T0_MICRO
    t = resolve_configured_tier("250", configured_tier_name="T0_MICRO")
    assert t.name == "T0_MICRO"
    assert t.max_positions == 2

    # Dropping below $20 fails closed
    with pytest.raises(ValueError, match="minimum tradeable capital"):
        resolve_configured_tier("19.50", configured_tier_name="T0_MICRO")

    with pytest.raises(ValueError, match="Unknown configured tier"):
        resolve_configured_tier("100", configured_tier_name="T9_INVALID")


def test_liquidation_and_funding_guard_edge_cases():
    # BUY healthy buffer: entry=2000, stop=1960 (dist=40), liq=1860 (raw=140, minus 1% fee 20 = 120 -> 3.0x)
    ok = evaluate_liquidation_and_funding_guard(
        side="BUY", entry_price="2000", stop_price="1960", liquidation_price="1860",
        expected_hold_hours="12", funding_rate_8h="0.0005",
    )
    assert ok.allowed is True
    assert ok.liq_to_stop_ratio == Decimal("3")

    # BUY liquidation inside stop fails closed
    bad_liq = evaluate_liquidation_and_funding_guard(
        side="BUY", entry_price="2000", stop_price="1900", liquidation_price="1920",
    )
    assert bad_liq.allowed is False
    assert "LIQUIDATION_INSIDE_STOP" in bad_liq.reasons

    # BUY insufficient buffer (< 2x after 1% liq fee) fails closed
    thin_buf = evaluate_liquidation_and_funding_guard(
        side="BUY", entry_price="2000", stop_price="1950", liquidation_price="1900",
    )
    assert thin_buf.allowed is False
    assert "INSUFFICIENT_LIQUIDATION_BUFFER" in thin_buf.reasons

    # SELL receiving positive funding is NOT penalized; SELL paying negative funding IS capped
    sell_earn = evaluate_liquidation_and_funding_guard(
        side="SELL", entry_price="2000", stop_price="2040", liquidation_price="2160",
        expected_hold_hours="24", funding_rate_8h="0.0020",
    )
    assert sell_earn.allowed is True
    assert sell_earn.projected_adverse_funding_pct == Decimal("0")

    sell_pay = evaluate_liquidation_and_funding_guard(
        side="SELL", entry_price="2000", stop_price="2040", liquidation_price="2160",
        expected_hold_hours="24", funding_rate_8h="-0.0010",
    )
    assert sell_pay.allowed is False
    assert "PROJECTED_FUNDING_CAP_EXCEEDED" in sell_pay.reasons


def test_macro_calendar_gate_blackout_overlap_and_fail_closed():
    fomc_ts = 1_800_000_000_000
    events = [
        {"event": "FOMC_RATE", "timestamp_utc_ms": fomc_ts, "half_window_minutes": 30, "risk_multiplier": "0.0"},
        {"event": "CPI_PRINT", "timestamp_utc_ms": fomc_ts + 10 * 60 * 1000, "half_window_minutes": 30, "risk_multiplier": "0.5"},
    ]
    # Inside overlap -> strictest (0.0) wins
    hit = evaluate_macro_calendar_gate(now_utc_ms=fomc_ts + 5 * 60 * 1000, calendar_events=events)
    assert hit.allowed is False
    assert hit.risk_multiplier == Decimal("0")
    assert set(hit.active_events) == {"FOMC_RATE", "CPI_PRINT"}

    # Outside both windows -> full 1.0
    clear = evaluate_macro_calendar_gate(now_utc_ms=fomc_ts + 90 * 60 * 1000, calendar_events=events)
    assert clear.allowed is True
    assert clear.risk_multiplier == Decimal("1.0")
    assert clear.active_events == ()

    # Malformed event fails closed
    bad = evaluate_macro_calendar_gate(now_utc_ms=fomc_ts, calendar_events=[{"event": "BROKEN"}])
    assert bad.allowed is False
    assert bad.risk_multiplier == Decimal("0")


def test_deribit_tick_size_refresh_and_rejection_classifier():
    client = DeribitClient.__new__(DeribitClient)
    client._instrument_cache = {}
    client._supported_symbols = set()
    fresh = {"instrument_name": "ETH_USDC-PERPETUAL", "tick_size": 0.05, "min_trade_amount": 0.0001}
    client.verify_instrument_contract = MagicMock(return_value=fresh)
    out = client.refresh_instrument_spec("ETHUSDT")
    assert out == fresh
    assert client._instrument_cache["ETH_USDC-PERPETUAL"] == fresh
    assert "ETHUSDT" in client._supported_symbols

    assert DeribitClient.is_tick_size_rejection(DeribitRPCError("private/buy", "10009", "invalid tick size")) is True
    assert DeribitClient.is_tick_size_rejection(DeribitRPCError("private/buy", "10001", "insufficient funds")) is False
    assert DeribitClient.is_tick_size_rejection(RuntimeError("tick size")) is False
