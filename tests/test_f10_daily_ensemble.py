"""Tests for the isolated F10 Daily Zarattini ensemble, shadow book, halt & gateway integration."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
from f09_run_contract import compute_exec_code_hash
from f10_daily_ensemble import (
    DAY_MS,
    FOUR_HOURS_MS,
    PINNED_F10_SPEC_HASH,
    check_manual_halt_required,
    compute_drawdown_r_and_pct,
    compute_f10_spec_hash,
    compute_funding_r_between,
    evaluate_variant_latest_signals,
    load_f10_spec,
    resample_closed_4h_to_1d,
    size_testnet_order_without_clipping,
    verify_f10_spec_freeze,
)
from scripts.run_f10_testnet_live import (
    F10_ACCOUNT_ID,
    MANUAL_RESET_ACK,
    clear_f10_manual_halt,
    ensure_sqlite_f10_tables,
    execute_f10_cycle,
)


def _make_1d_bars(n_days: int = 120, *, start_px: float = 100.0, breakout_last: bool = False, trend_up: bool = True) -> pd.DataFrame:
    base_day_ms = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    px = start_px
    for d in range(n_days):
        if trend_up:
            px = start_px + 0.1 * d if d < n_days - 1 else (start_px + 0.1 * d + 25.0 if breakout_last else start_px + 0.1 * d)
        else:
            px = start_px - 0.1 * d
        rows.append({
            "day_ms": base_day_ms + d * DAY_MS,
            "open": px - 0.5,
            "high": px + 1.0,
            "low": px - 1.0,
            "close": px,
            "volume": 1000.0,
        })
    return pd.DataFrame(rows)


def test_f10_exec_code_hash_unchanged_from_f09_contract() -> None:
    assert compute_exec_code_hash(".") == "44c9bf2f7a01672118c7187da8fa93a1add6c2bc917a2e629e9b1b1c4f423f2d"


def test_resample_closed_4h_to_1d_requires_six_complete_closed_bars() -> None:
    day0 = int(datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    day1 = day0 + DAY_MS
    rows = []
    for k in range(6):
        rows.append({
            "instrument_name": "ETH_USDC-PERPETUAL",
            "timestamp_ms": day0 + k * FOUR_HOURS_MS,
            "open": 100.0 + k, "high": 102.0 + k, "low": 99.0 + k, "close": 101.0 + k, "volume": 10.0,
        })
    # Incomplete day1 (only 3 bars)
    for k in range(3):
        rows.append({
            "instrument_name": "ETH_USDC-PERPETUAL",
            "timestamp_ms": day1 + k * FOUR_HOURS_MS,
            "open": 110.0, "high": 112.0, "low": 109.0, "close": 111.0, "volume": 10.0,
        })
    df = pd.DataFrame(rows)
    res = resample_closed_4h_to_1d(df, now_utc_ms=day1 + 4 * FOUR_HOURS_MS)
    assert "ETH_USDC-PERPETUAL" in res
    d1 = res["ETH_USDC-PERPETUAL"]
    assert len(d1) == 1
    assert int(d1["day_ms"].iloc[0]) == day0
    assert float(d1["volume"].iloc[0]) == 60.0


def test_volume_tie_break_is_causal_and_deterministic() -> None:
    spec = load_f10_spec()
    vcfg = spec["shadow_variants"][0]  # 1D_ENS_20_40_60_ALIGNED
    btc = _make_1d_bars(130, start_px=40000.0, breakout_last=False, trend_up=True)
    # Give ETH higher 30d USD volume than SOL
    eth = _make_1d_bars(130, start_px=2000.0, breakout_last=True, trend_up=True)
    sol = _make_1d_bars(130, start_px=100.0, breakout_last=True, trend_up=True)
    cands, _ = evaluate_variant_latest_signals(
        {"BTC_USDC-PERPETUAL": btc, "ETH_USDC-PERPETUAL": eth, "SOL_USDC-PERPETUAL": sol},
        vcfg,
        allow_catchup=False,
    )
    assert [c.symbol for c in cands][:2] == ["ETHUSDT", "SOLUSDT"]
    assert cands[0].usd_vol_30d > cands[1].usd_vol_30d


def test_no_silent_min_lot_clipping_skips_when_min_lot_exceeds_risk() -> None:
    res = size_testnet_order_without_clipping(
        equity_usdc=Decimal("1000"),
        risk_fraction=Decimal("0.005"),  # $5 risk budget
        weight=Decimal("1.0"),
        entry_price=Decimal("46000"),
        stop_price=Decimal("44000"),  # $2000 stop -> raw = 0.0025, let's force min_qty 0.01 ($20 risk)
        min_qty=Decimal("0.01"),
        qty_step=Decimal("0.01"),
        tick_size=Decimal("0.5"),
    )
    assert res["ok"] is False
    assert res["reason_code"] == "MIN_LOT_EXCEEDS_RISK_BUDGET"


def test_funding_accrual_monotonically_deduplicates_timestamps() -> None:
    rows = [
        {"timestamp": 1000, "interest_1h": 0.0001},
        {"timestamp": 2000, "interest_1h": 0.0002},
        {"timestamp": 2000, "interest_1h": 0.9999},  # duplicate ts ignored
        {"timestamp": 3000, "interest_1h": 0.0003},
    ]
    # Long pays positive funding; entry=100, risk_dist=5 (5% risk)
    f_r, max_ts = compute_funding_r_between(
        rows, last_funding_ms=1000, up_to_ms=3000, side="BUY", entry_price=100.0, risk_distance=5.0,
    )
    assert max_ts == 3000
    assert pytest.approx(f_r, rel=1e-6) == -0.0005 / 0.05


def test_manual_restart_halt_at_10r_or_5pct_stays_sticky() -> None:
    dd_r, dd_pct = compute_drawdown_r_and_pct([-5.0, -5.5], risk_per_unit=0.005)
    assert dd_r >= 10.0
    halted, reason = check_manual_halt_required(persisted_halt_row=None, drawdown_r=dd_r, drawdown_pct=dd_pct)
    assert halted is True
    assert "DRAWDOWN_R_LIMIT_BREACHED" in (reason or "")

    # Even if open R turns positive later, persisted halt remains active until manually cleared
    halted2, _ = check_manual_halt_required(
        persisted_halt_row={"halted": True, "halt_reason": reason},
        drawdown_r=0.0,
        drawdown_pct=0.0,
    )
    assert halted2 is True


def test_f10_cycle_shadows_all_3_variants_logs_counterfactuals_and_protects_live_order(tmp_path: Path) -> None:
    db_path = tmp_path / "f10_test.sqlite3"
    ledger = ExecutionLedger(str(db_path), require_writer_fence=True)
    ensure_sqlite_f10_tables(ledger)

    # Seed opening equity baseline inside ledger so daily_risk_control admits live trades
    now_dt = datetime(2026, 5, 10, 0, 10, tzinfo=timezone.utc)
    day_start = datetime(2026, 5, 10, 0, 0, tzinfo=timezone.utc).timestamp()
    ledger.record_account_risk_snapshot(
        exchange="DERIBIT",
        environment="testnet",
        account_id=F10_ACCOUNT_ID,
        currency="USDC",
        observed_at=day_start + 120.0,
        equity="8000.0",
        source="test_seed",
    )

    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id=F10_ACCOUNT_ID, owner_id="test-f10-owner", close_ledger=False,
    )

    class _MockF10Client:
        allow_mutations = True
        base = "https://test.deribit.com/api/v2"

        def __init__(self) -> None:
            self.orders: list[dict[str, Any]] = []
            self.positions: list[dict[str, Any]] = []
            self.edited_stops: list[dict[str, Any]] = []

        def get_account_balance(self) -> float:
            return 8000.0

        def get_transaction_log(self, currency="USDC", start_timestamp=0, end_timestamp=0, count=100, continuation=None):
            return {"logs": [], "continuation": None}

        def get_user_trades_by_order(self, order_id: str, historical: bool = False, strict: bool = False):
            return []

        def get_order_state(self, order_id: str):
            for o in self.orders:
                if o.get("order_id") == order_id:
                    return dict(o)
            return None

        def get_positions(self):
            return list(self.positions)

        def get_all_open_orders(self):
            return [o for o in self.orders if o.get("order_state") == "open"]

        def get_instrument_name(self, sym: str) -> str:
            return sym.replace("USDT", "_USDC-PERPETUAL")

        def get_instrument_info(self, sym: str) -> dict[str, Any]:
            return {"is_active": True, "min_trade_amount": 0.001 if sym != "BTCUSDT" else 0.0001, "tick_size": 0.1}

        def get_min_trade_amount(self, sym: str) -> float:
            return 0.001

        def get_tick_size(self, sym: str) -> float:
            return 0.1

        def round_price(self, sym: str, px: float) -> float:
            return round(px, 1)

        def position_size_from_record(self, rec: dict[str, Any]) -> float:
            return float(rec.get("size") or 0.0)

        def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
            # Lock SOL on Testnet so only ETH fills live while SOL logs TESTNET_LOCKED counterfactual
            inst = str(params.get("instrument_name") or "")
            return {"state": "locked" if "SOL" in inst else "open"}

        def place_market_order(self, sym: str, side: str, qty: float, reduce_only: bool = False, client_label: str = "") -> dict[str, Any]:
            inst = self.get_instrument_name(sym)
            intent = gw.coordinator.create_intent(
                client_order_id=client_label,
                instrument_id=inst,
                side=side.upper(),
                quantity=Decimal(str(qty)),
                settlement_currency="USDC",
                reduce_only=reduce_only,
                payload={"rpc_method": "/private/buy", "order_type": "limit", "label": client_label},
            )
            gw.coordinator.claim_submission(intent["intent_id"])
            gw.coordinator.record_fill(
                intent["intent_id"],
                cumulative_filled_quantity=Decimal(str(qty)),
                average_fill_price=Decimal("2025.0"),
                exchange_order_id=f"ORD-{client_label}",
            )
            self.positions.append({"instrument_name": inst, "size": qty if side == "BUY" else -qty})
            return {"order": {"order_id": f"ORD-{client_label}", "filled_amount": qty, "average_price": 2025.0}}

        def place_stop_loss(self, sym: str, close_side: str, qty: float, stop_price: float, client_label: str = "") -> dict[str, Any]:
            inst = self.get_instrument_name(sym)
            intent = gw.coordinator.create_intent(
                client_order_id=client_label,
                instrument_id=inst,
                side=close_side.upper(),
                quantity=Decimal(str(qty)),
                settlement_currency="USDC",
                reduce_only=True,
                payload={"order_type": "stop_market", "trigger": "mark_price", "trigger_price": stop_price, "label": client_label},
            )
            gw.coordinator.claim_submission(intent["intent_id"])
            oid = f"STOP-{client_label}"
            gw.coordinator.record_acknowledged(intent["intent_id"], exchange_order_id=oid)
            row = {
                "order_id": oid, "instrument_name": inst, "order_type": "stop_market",
                "reduce_only": True, "direction": close_side.lower(), "order_state": "open",
                "trigger": "mark_price", "trigger_price": stop_price, "label": client_label,
                "amount": qty, "filled_amount": 0.0,
            }
            self.orders.append(row)
            return {"order": row}

        def confirm_execution_protection(self, *, symbol: str, entry_client_order_id: str, stop_client_order_id: str, protective_order_id: str, protected_quantity: str, evidence: dict[str, Any]) -> None:
            gw.confirm_protection(
                entry_client_order_id=entry_client_order_id,
                stop_client_order_id=stop_client_order_id,
                protective_order_id=protective_order_id,
                protected_quantity=protected_quantity,
                live_signed_position=protected_quantity,
                evidence=evidence,
            )

        def edit_stop_loss_trigger(self, sym: str, order_id: str, close_side: str, new_trigger: float, client_label: str = "", expected_current_stop_price: float = 0.0) -> dict[str, Any]:
            for o in self.orders:
                if o["order_id"] == order_id:
                    o["trigger_price"] = new_trigger
                    self.edited_stops.append(dict(o))
                    return {"order": dict(o)}
            raise AssertionError("stop not found")

    client = _MockF10Client()
    client.execution_gateway = gw
    client.require_execution_gateway = True
    gw.bind_exchange_client(client)

    btc = _make_1d_bars(130, start_px=40000.0, breakout_last=False, trend_up=True)
    eth = _make_1d_bars(130, start_px=2000.0, breakout_last=True, trend_up=True)
    sol = _make_1d_bars(130, start_px=100.0, breakout_last=True, trend_up=True)

    try:
        res = execute_f10_cycle(
            ledger=ledger,
            gateway=gw,
            client=client,
            mode="live-testnet",
            bars_1d_by_inst={"BTC_USDC-PERPETUAL": btc, "ETH_USDC-PERPETUAL": eth, "SOL_USDC-PERPETUAL": sol},
            now_utc=now_dt,
            funding_fetcher=lambda *a, **kw: [],
        )
        assert res["halted"] is False
        assert len(res["shadow_variants"]) == 3
        # ETH executed live with protection, SOL logged TESTNET_LOCKED counterfactual
        assert any(a["symbol"] == "ETHUSDT" and a["status"] == "PROTECTED_LIVE_TESTNET" for a in res["live_actions"]), (res["daily_risk"], res["live_actions"], res["shadow_variants"])
        assert any(a["symbol"] == "SOLUSDT" and a["status"] == "TESTNET_STATE_LOCKED" for a in res["live_actions"])

        cf_rows = ledger._conn.execute(
            "SELECT * FROM f10_shadow_decisions WHERE counterfactual_eligible = 1 AND symbol = 'SOLUSDT'"
        ).fetchall()
        assert len(cf_rows) >= 1

        # Verify in-place protective stop ratchet + gateway reverify works on linked f10s_ order
        eth_rally = eth.copy()
        eth_rally.iloc[-1, eth_rally.columns.get_loc("close")] = float(eth_rally["close"].iloc[-1]) + 200.0
        eth_rally.iloc[-1, eth_rally.columns.get_loc("high")] = float(eth_rally["high"].iloc[-1]) + 200.0
        from scripts.run_f10_testnet_live import ratchet_live_f10_stops
        ratchet_res = ratchet_live_f10_stops(
            client, gw, bars_1d_by_inst={"ETH_USDC-PERPETUAL": eth_rally}, allow_live_orders=True,
        )
        assert any(r["symbol"] == "ETHUSDT" and r["status"] == "EDITED_AND_REVERIFIED" for r in ratchet_res)

        # Simulate manual halt -> assert subsequent cycle refuses new entries until manually cleared
        ledger._conn.execute(
            "INSERT INTO f10_halt_state (account_id, halted, halt_reason, drawdown_r, drawdown_pct, updated_at) VALUES (?, 1, 'TEST_HALT', '10.5', '0.052', ?)",
            (F10_ACCOUNT_ID, now_dt.timestamp()),
        )
        ledger._conn.commit()
        res2 = execute_f10_cycle(
            ledger=ledger,
            gateway=gw,
            client=client,
            mode="live-testnet",
            bars_1d_by_inst={"BTC_USDC-PERPETUAL": btc, "ETH_USDC-PERPETUAL": eth},
            now_utc=now_dt + timedelta(hours=4),
            funding_fetcher=lambda *a, **kw: [],
        )
        assert res2["halted"] is True
        assert res2["live_actions"] == []

        cleared = clear_f10_manual_halt(ledger, ack=MANUAL_RESET_ACK, actor="mentor_review")
        assert cleared["halted"] is False
    finally:
        ledger.close()


def test_f10_dashboard_lanes_and_auth_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import dashboard

    monkeypatch.delenv("F10_LEDGER_READER_DSN", raising=False)
    monkeypatch.delenv("F10_NEON_DSN", raising=False)
    rep = dashboard._query_f10_readonly()
    assert rep["ok"] is False
    assert rep["reason"] == "F10_LEDGER_READER_DSN_NOT_SET"

    ov = dashboard._query_all_lanes_readonly()
    assert "F10_LIVE_TESTNET" in ov["lanes"]
    assert "F10_SHADOW_BOOK" in ov["lanes"]
    assert "F09_LIVE_TESTNET" in ov["lanes"]

    with dashboard.app.test_client() as tc:
        unauth = tc.get("/api/f10/telemetry")
        assert unauth.status_code in {302, 401, 503}


def test_verify_f10_postgres_isolation_blocks_neondb_or_excess_privileges() -> None:
    from scripts.run_f10_testnet_live import verify_f10_postgres_isolation

    class _FakeCursor:
        def __init__(self, row, tables):
            self._row = row
            self._tables = tables

        def fetchone(self):
            return self._row

        def fetchall(self):
            return self._tables

    class _FakeConn:
        def __init__(self, row, tables):
            self._row = row
            self._tables = tables

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, q, params=()):
            if "information_schema.tables" in q:
                return _FakeCursor(None, self._tables)
            return _FakeCursor(self._row, self._tables)

    class _FakePgLedger:
        _dsn = "postgresql://stub"

        def __init__(self, row, tables):
            self._row = row
            self._tables = tables

        def _connect(self):
            return _FakeConn(self._row, self._tables)

    ok_tables = [
        {"table_name": "f10_forward_cycles"},
        {"table_name": "f10_shadow_positions"},
        {"table_name": "f10_shadow_decisions"},
        {"table_name": "f10_halt_state"},
    ]
    with pytest.raises(RuntimeError, match="points to 'neondb'"):
        verify_f10_postgres_isolation(
            _FakePgLedger({"db_name": "neondb", "db_user": "f10_app_writer", "can_delete_intents": False, "can_update_events": False}, ok_tables)
        )
    with pytest.raises(RuntimeError, match="DELETE on order_intents"):
        verify_f10_postgres_isolation(
            _FakePgLedger({"db_name": "f10db", "db_user": "f10_writer", "can_delete_intents": True, "can_update_events": False}, ok_tables)
        )
    ok = verify_f10_postgres_isolation(
        _FakePgLedger({"db_name": "f10db", "db_user": "f10_app_writer", "can_delete_intents": False, "can_update_events": False}, ok_tables)
    )
    assert ok == {"isolated": True, "db_name": "f10db", "db_user": "f10_app_writer"}


def test_setup_f10_neon_db_grants_readonly_execution_ledger_schema() -> None:
    src = Path("scripts/setup_f10_neon_db.py").read_text(encoding="utf-8")
    assert '"execution_ledger_schema"' in src
    assert "REVOKE INSERT, UPDATE, DELETE ON TABLE public.{}" in src
    assert "has_table_privilege(%s, 'public.execution_ledger_schema', 'SELECT')" in src


def test_run_f10_main_live_testnet_shares_order_breaker_with_client(tmp_path: Path, monkeypatch) -> None:
    from exchange_reliability import ExecutionLedger
    import scripts.run_f10_testnet_live as mod

    seen: dict[str, Any] = {}
    sqlite_file = tmp_path / "f10_wire.sqlite3"
    real_ledger = ExecutionLedger(str(sqlite_file), require_writer_fence=True)

    monkeypatch.setenv("F10_NEON_DSN", "postgresql://f10_app_writer:pw@localhost/f10db")
    monkeypatch.setenv("DERIBIT_ENVIRONMENT", "testnet")
    monkeypatch.setenv("DERIBIT_BASE_URL", "https://test.deribit.com/api/v2")
    monkeypatch.setenv("DERIBIT_TESTNET_MUTATIONS_ENABLED", "true")
    monkeypatch.setenv("DERIBIT_TESTNET_MUTATION_ACK", "I_ACKNOWLEDGE_DERIBIT_TESTNET_ONLY")
    monkeypatch.setenv("DERIBIT_TESTNET_CLIENT_ID", "f10_cid")
    monkeypatch.setenv("DERIBIT_TESTNET_CLIENT_SECRET", "f10_sec")
    monkeypatch.setattr(mod, "PostgresExecutionLedger", lambda *a, **kw: real_ledger)
    monkeypatch.setattr(mod, "verify_f10_postgres_isolation", lambda l: {"isolated": True})
    monkeypatch.setattr(mod.requests.Session, "get", lambda *a, **kw: None)

    def _fake_cycle(*, ledger, gateway, client, mode, **_kw):
        seen["mode"] = mode
        seen["bound"] = client.execution_gateway is gateway
        seen["same_breaker"] = gateway.coordinator.breaker is client._get_order_breaker()
        return {"ok": True, "mode": mode}

    monkeypatch.setattr(mod, "execute_f10_cycle", _fake_cycle)
    rc = mod.main(["--mode", "live-testnet"])
    assert rc == 0
    assert seen == {"mode": "live-testnet", "bound": True, "same_breaker": True}


def test_f10_reads_equity_from_deribit_snapshot_and_summary() -> None:
    from scripts.run_f10_testnet_live import _read_testnet_equity_usdc

    class _SnapClient:
        def get_risk_capital_snapshot(self):
            return {"risk_equity": 10000.0, "available_funds": 10000.0}

    class _SummaryClient:
        def get_account_summary(self, currency):
            assert currency == "USDC"
            return {"equity": 9985.25}

    assert _read_testnet_equity_usdc(_SnapClient()) == pytest.approx(10000.0)
    assert _read_testnet_equity_usdc(_SummaryClient()) == pytest.approx(9985.25)


def test_f10_spec_matches_pinned_hash_and_refuses_tamper(tmp_path: Path, monkeypatch) -> None:
    import scripts.run_f10_testnet_live as mod

    spec = load_f10_spec()
    assert compute_f10_spec_hash(spec) == PINNED_F10_SPEC_HASH
    assert verify_f10_spec_freeze(spec) == PINNED_F10_SPEC_HASH

    tampered = json.loads(json.dumps(spec))
    tampered["shadow_variants"][0]["trailing_atr_mult"] = 2.5
    with pytest.raises(RuntimeError, match="F10_SPEC_FREEZE_VIOLATION"):
        verify_f10_spec_freeze(tampered)

    ledger = ExecutionLedger(str(tmp_path / "f10_freeze.sqlite3"), require_writer_fence=True)
    try:
        with pytest.raises(RuntimeError, match="F10_SPEC_FREEZE_VIOLATION"):
            execute_f10_cycle(
                ledger=ledger,
                gateway=None,
                client=None,
                mode="shadow-only",
                spec=tampered,
                bars_1d_by_inst={"BTC_USDC-PERPETUAL": _make_1d_bars(100)},
            )
    finally:
        ledger.close()

    monkeypatch.delenv("F10_NEON_DSN", raising=False)
    monkeypatch.setattr(mod, "load_f10_spec", lambda *a, **kw: tampered)
    # verify_f10_spec_freeze in mod reads f10_daily_ensemble.load_f10_spec unless patched cleanly
    import f10_daily_ensemble as f10_mod
    monkeypatch.setattr(f10_mod, "load_f10_spec", lambda *a, **kw: tampered)
    with pytest.raises(RuntimeError, match="F10_SPEC_FREEZE_VIOLATION"):
        mod.main(["--mode", "shadow-only", "--shadow-sqlite-path", str(tmp_path / "cli_freeze.sqlite3")])


def test_f10_live_cycle_halts_on_10r_drawdown_and_protection_breach_until_manual_ack(tmp_path: Path) -> None:
    from scripts.run_f10_testnet_live import _exec_write

    # 1) Prove -10R / -5% halt refuses entries and clears ONLY with explicit MANUAL_RESET_ACK + actor
    db1 = tmp_path / "f10_halt_10r.sqlite3"
    ledger1 = ExecutionLedger(str(db1), require_writer_fence=True)
    ensure_sqlite_f10_tables(ledger1)
    now_dt = datetime(2026, 6, 1, 0, 10, tzinfo=timezone.utc)
    try:
        # Insert 2 closed losses totaling -10.5R (-5.25% at 0.5% risk)
        for idx_s, wr in enumerate((-5.0, -5.5), start=1):
            _exec_write(
                ledger1,
                """
                INSERT INTO f10_shadow_positions
                (shadow_id, variant_id, symbol, side, entry_day_ms, entry_price, initial_stop_price,
                 current_stop_price, risk_distance, weight, state, accrued_funding_r, last_funding_ms,
                 exit_ts_ms, exit_price, exit_reason, gross_r, fee_r, net_r, weighted_r, payload_json, created_at, updated_at)
                VALUES (?, '1D_ENS_20_40_60_ALIGNED', ?, 'BUY', ?, '100', '90', '90', '10', '1.0', 'CLOSED',
                        '0', 0, ?, '50', 'STOP_HIT', ?, '0.02', ?, ?, '{}', 1.0, 1.0)
                """,
                (f"sh_loss_{idx_s}", f"SYM{idx_s}USDT", 1000 + idx_s, 2000 + idx_s, str(wr), str(wr), str(wr)),
            )

        class _NoTradeClient:
            allow_mutations = True

            def get_positions(self):
                return []

            def get_all_open_orders(self):
                return []

            def get_account_balance(self):
                return 8000.0

            def place_market_order(self, *a, **kw):
                raise AssertionError("No live order may be sent while halted on -10R/-5%")

        gw1 = create_deribit_execution_gateway(
            ledger1, CircuitBreaker(), account_id=F10_ACCOUNT_ID, owner_id="halt-test-1", close_ledger=False
        )
        btc = _make_1d_bars(120, start_px=40000.0, breakout_last=True, trend_up=True)
        res_halt = execute_f10_cycle(
            ledger=ledger1,
            gateway=gw1,
            client=_NoTradeClient(),
            mode="live-testnet",
            bars_1d_by_inst={"BTC_USDC-PERPETUAL": btc},
            now_utc=now_dt,
            funding_fetcher=lambda *a, **kw: [],
        )
        assert res_halt["halted"] is True
        assert "DRAWDOWN_R_LIMIT_BREACHED" in str(res_halt["halt_reason"])
        assert res_halt["live_actions"] == []

        with pytest.raises(ValueError):
            clear_f10_manual_halt(ledger1, ack="WRONG_ACK", actor="op")
        with pytest.raises(ValueError):
            clear_f10_manual_halt(ledger1, ack=MANUAL_RESET_ACK, actor="")
        cleared = clear_f10_manual_halt(ledger1, ack=MANUAL_RESET_ACK, actor="mentor_halt_proof")
        assert cleared["halted"] is False
        assert cleared["cleared_by"] == "mentor_halt_proof"
        gw1.close()
    finally:
        ledger1.close()

    # 2) Prove protection_breach (gateway not ready / blockers) trips sticky halt until manual reset
    db2 = tmp_path / "f10_halt_prot.sqlite3"
    ledger2 = ExecutionLedger(str(db2), require_writer_fence=True)
    ensure_sqlite_f10_tables(ledger2)
    try:
        gw2 = create_deribit_execution_gateway(
            ledger2, CircuitBreaker(), account_id=F10_ACCOUNT_ID, owner_id="halt-test-2", close_ledger=False
        )
        # Seed an unexplained open position on exchange with empty ledger -> recover_account_state returns ready=False
        class _UnexplainedPosClient:
            allow_mutations = True

            def get_positions(self):
                return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": 0.1}]

            def position_size_from_record(self, rec):
                return float(rec.get("size") or 0.0)

            def get_all_open_orders(self):
                return []

            def get_account_balance(self):
                return 8000.0

            def place_market_order(self, *a, **kw):
                raise AssertionError("No live order may be sent on protection_breach halt")

        btc = _make_1d_bars(120, start_px=40000.0, breakout_last=True, trend_up=True)
        res_prot = execute_f10_cycle(
            ledger=ledger2,
            gateway=gw2,
            client=_UnexplainedPosClient(),
            mode="live-testnet",
            bars_1d_by_inst={"BTC_USDC-PERPETUAL": btc},
            now_utc=now_dt,
            funding_fetcher=lambda *a, **kw: [],
        )
        assert res_prot["halted"] is True
        assert "PROTECTION_INVARIANT_BREACH" in str(res_prot["halt_reason"])

        # Even when position disappears later, halt remains sticky (manual-restart-only) until clear_f10_manual_halt
        class _CleanClient(_UnexplainedPosClient):
            def get_positions(self):
                return []

        res_sticky = execute_f10_cycle(
            ledger=ledger2,
            gateway=gw2,
            client=_CleanClient(),
            mode="live-testnet",
            bars_1d_by_inst={"BTC_USDC-PERPETUAL": btc},
            now_utc=now_dt + timedelta(hours=4),
            funding_fetcher=lambda *a, **kw: [],
        )
        assert res_sticky["halted"] is True
        assert res_sticky["live_actions"] == []
        gw2.close()
    finally:
        ledger2.close()


def test_f10_audit_summarize_trades_reports_sum_m2_for_kish_eff_n() -> None:
    from research.f10_strategy_audit import summarize_trades

    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    # Day 1: 3 exits; Day 2: 2 exits -> sum_m2 = 9 + 4 = 13, eff_n = 25 / 13 = 1.9
    trades = [
        {"exit_ts": t0, "weighted_r": 1.0},
        {"exit_ts": t0, "weighted_r": 1.0},
        {"exit_ts": t0, "weighted_r": 1.0},
        {"exit_ts": t0 + timedelta(days=1), "weighted_r": -0.5},
        {"exit_ts": t0 + timedelta(days=1), "weighted_r": 0.5},
    ]
    summary = summarize_trades(trades)
    assert summary["trades"] == 5
    assert summary["exit_days"] == 2
    assert summary["sum_m2"] == 13
    assert summary["eff_n_kish"] == pytest.approx(1.9, abs=0.05)


@pytest.mark.skipif(
    not os.getenv("EXECUTION_LEDGER_TEST_DSN", "").strip(),
    reason="Set EXECUTION_LEDGER_TEST_DSN to run real PostgreSQL negative role isolation test",
)
def test_real_postgres_verify_f10_isolation_rejects_excess_privileges_and_accepts_least_privilege() -> None:
    import psycopg
    from psycopg import sql as pg_sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from postgres_execution_ledger import PostgresExecutionLedger
    from scripts.run_f10_testnet_live import verify_f10_postgres_isolation

    admin_dsn = (os.getenv("DB_ADMIN_DSN") or os.getenv("EXECUTION_LEDGER_TEST_DSN") or "").strip()
    sslmode = (os.getenv("EXECUTION_LEDGER_TEST_SSLMODE") or os.getenv("EXECUTION_LEDGER_SSLMODE") or "require").strip().lower()

    # Ensure base ledger tables + F10 migration tables exist in the CI PostgreSQL database
    boot = PostgresExecutionLedger(admin_dsn, sslmode=sslmode, initialize_schema=True)
    try:
        ddl = Path("migrations/012_f10_shadow_and_telemetry.sql").read_text(encoding="utf-8")
        with boot._connect() as conn:
            conn.execute(ddl)
            conn.commit()
    finally:
        boot.close()

    base_info = conninfo_to_dict(admin_dsn)
    tag = uuid.uuid4().hex[:10]
    excess_role = f"f10_ci_excess_{tag}"
    clean_role = f"f10_ci_clean_{tag}"
    role_pw = f"ci_{uuid.uuid4().hex[:16]}"

    with psycopg.connect(admin_dsn, sslmode=sslmode, autocommit=True) as aconn:
        cap = aconn.execute(
            "SELECT rolsuper, rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
        if not cap or not (cap[0] or cap[1]):
            pytest.skip("Current PostgreSQL role lacks SUPERUSER/CREATEROLE needed to provision negative test roles")

        try:
            for rname in (excess_role, clean_role):
                aconn.execute(
                    pg_sql.SQL(
                        "CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT"
                    ).format(pg_sql.Identifier(rname), pg_sql.Literal(role_pw))
                )

            # Excess role: explicitly granted DELETE on order_intents & UPDATE on order_events
            aconn.execute(pg_sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(pg_sql.Identifier(excess_role)))
            aconn.execute(
                pg_sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}").format(
                    pg_sql.Identifier(excess_role)
                )
            )
            aconn.execute(
                pg_sql.SQL("GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO {}").format(pg_sql.Identifier(excess_role))
            )

            # Clean least-privilege role: append-only events + no DELETE on order_intents
            aconn.execute(pg_sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(pg_sql.Identifier(clean_role)))
            aconn.execute(
                pg_sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(pg_sql.Identifier(clean_role))
            )
            aconn.execute(
                pg_sql.SQL("GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO {}").format(pg_sql.Identifier(clean_role))
            )
            for tbl in ("order_intents", "run_leases", "execution_mutations", "execution_protection_links", "execution_exit_links", "f10_forward_cycles", "f10_shadow_positions", "f10_halt_state"):
                aconn.execute(
                    pg_sql.SQL("GRANT INSERT, UPDATE ON TABLE public.{} TO {}").format(
                        pg_sql.Identifier(tbl), pg_sql.Identifier(clean_role)
                    )
                )
            for tbl in ("order_events", "execution_mutation_events", "f10_shadow_decisions"):
                aconn.execute(
                    pg_sql.SQL("GRANT INSERT ON TABLE public.{} TO {}").format(
                        pg_sql.Identifier(tbl), pg_sql.Identifier(clean_role)
                    )
                )

            excess_dsn = make_conninfo(**{**base_info, "user": excess_role, "password": role_pw})
            clean_dsn = make_conninfo(**{**base_info, "user": clean_role, "password": role_pw})

            excess_ledger = PostgresExecutionLedger(excess_dsn, sslmode=sslmode, initialize_schema=False)
            try:
                with pytest.raises(RuntimeError, match="DELETE on order_intents or UPDATE on order_events"):
                    verify_f10_postgres_isolation(excess_ledger)
            finally:
                excess_ledger.close()

            clean_ledger = PostgresExecutionLedger(clean_dsn, sslmode=sslmode, initialize_schema=False)
            try:
                res = verify_f10_postgres_isolation(clean_ledger)
                assert res["isolated"] is True
                assert res["db_user"] == clean_role
            finally:
                clean_ledger.close()
        finally:
            for rname in (excess_role, clean_role):
                try:
                    aconn.execute(pg_sql.SQL("DROP OWNED BY {}").format(pg_sql.Identifier(rname)))
                except Exception:
                    pass
                try:
                    aconn.execute(pg_sql.SQL("DROP ROLE IF EXISTS {}").format(pg_sql.Identifier(rname)))
                except Exception:
                    pass
