"""Tests for the isolated F10 Daily Zarattini ensemble, shadow book, halt & gateway integration."""
from __future__ import annotations

import json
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
    check_manual_halt_required,
    compute_drawdown_r_and_pct,
    compute_f10_spec_hash,
    compute_funding_r_between,
    evaluate_variant_latest_signals,
    load_f10_spec,
    resample_closed_4h_to_1d,
    size_testnet_order_without_clipping,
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
    assert compute_exec_code_hash(".") == "5cc3e0a9ab514e03d0a2a375405c1e7b8964a8777cd0559a8a1bf2900d6a28fe"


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

    def _fake_cycle(*, ledger, gateway, client, mode):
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
