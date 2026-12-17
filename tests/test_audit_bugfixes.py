"""Regression tests for daily_risk_control, gateway recovery/control, dashboard routing/auth, and autopsy."""
from __future__ import annotations

import sys
import typing
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import daily_risk_control
import dashboard
import scripts.ai_trade_autopsy as ai_trade_autopsy
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState


def test_daily_risk_result_type_hints_and_latest_pre_midnight_snapshot(tmp_path: Path) -> None:
    hints = typing.get_type_hints(daily_risk_control.DailyRiskResult)
    assert "baseline_error" in hints

    ledger = ExecutionLedger(tmp_path / "drg_premidnight.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="runner-1",
        lease_key="F09:DRG:PREMIDNIGHT",
        ttl_seconds=60.0,
    )
    seen_starts: list[int] = []

    class _Client:
        execution_gateway = gw
        require_execution_gateway = True

        def get_transaction_log(self, currency, *, start_timestamp, end_timestamp, count=1000, continuation=None):
            seen_starts.append(int(start_timestamp))
            return {
                "logs": [
                    {
                        "type": "deposit",
                        "currency": "USDC",
                        "change": "500.0",
                        "timestamp": int(datetime(2026, 12, 5, 23, 45, tzinfo=timezone.utc).timestamp() * 1000),
                    }
                ],
                "continuation": None,
            }

    try:
        t_old = datetime(2026, 12, 5, 19, 30, tzinfo=timezone.utc).timestamp()
        t_latest = datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc).timestamp()
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
            currency="USDC", observed_at=t_old, equity="7000.00",
        )
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
            currency="USDC", observed_at=t_latest, equity="8000.00",
        )
        now = datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc)
        res = daily_risk_control.evaluate_daily_risk_guard(
            _Client(), current_equity=Decimal("8500.00"), max_daily_loss_fraction=Decimal("0.02"), now=now
        )
        assert res.allowed is True
        assert res.baseline_source == "ROLLING_PRE_MIDNIGHT"
        assert res.baseline_equity == Decimal("8000.00")
        assert res.external_flows == Decimal("500.0")
        assert seen_starts[0] == int(t_latest * 1000)
    finally:
        gw.close()
        ledger.close()


def test_gateway_recover_account_state_updates_ledger_with_readonly_client(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "gw_rec.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="runner-1",
        lease_key="F09:GW:REC",
        ttl_seconds=60.0,
    )
    try:
        intent = ledger.create_intent(
            client_order_id="f09_rec_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="BUY",
            quantity="1.0",
            settlement_currency="USDC",
            reduce_only=False,
            writer_fence=gw.coordinator.writer_fence,
        )
        ledger.transition(intent["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=gw.coordinator.writer_fence)
        ledger.transition(
            intent["intent_id"],
            OrderState.ACKNOWLEDGED,
            event_type="ACK",
            exchange_order_id="ord-123",
            writer_fence=gw.coordinator.writer_fence,
        )

        ro_client = MagicMock()
        ro_client.get_positions.return_value = []
        ro_client.get_all_open_orders.return_value = []
        ro_client.get_order.return_value = {
            "order_id": "ord-123",
            "label": "f09_rec_1",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "direction": "buy",
            "order_state": "cancelled",
            "filled_amount": 0.0,
            "amount": 1.0,
        }
        gw.recover_account_state(ro_client)
        assert ledger.get_intent(intent["intent_id"])["state"] == OrderState.CANCELLED.value
    finally:
        gw.close()
        ledger.close()


def test_dashboard_eye_history_route_and_webhook_fail_closed(monkeypatch) -> None:
    rules = {rule.rule: rule.endpoint for rule in dashboard.app.url_map.iter_rules()}
    assert rules.get("/api/eye-history") == "api_eye_history"
    assert rules.get("/api/analytics/live") == "api_analytics_live"

    monkeypatch.delenv("EYE_WEBHOOK_SECRET", raising=False)
    monkeypatch.setenv("DASHBOARD_READ_ONLY_MODE", "false")
    client = dashboard.app.test_client()
    r1 = client.post("/api/eye-report", json={"verdict": {"severity": "OK"}})
    r2 = client.post("/api/autopsy-report", json={"summary": {"status": "OK"}})
    assert r1.status_code in (401, 503)
    assert r2.status_code in (401, 503)


def test_autopsy_parses_hyphenated_deribit_instrument_for_funding() -> None:
    res = ai_trade_autopsy.classify_trade_deterministic(
        {
            "intent_id": "abcd1234",
            "instrument_id": "BTC-PERPETUAL",
            "side": "BUY",
            "entry_price": 90000.0,
            "exit_price": 89000.0,
            "filled_quantity": "0.01",
            "protection_state": "FLAT_VERIFIED",
            "events": [],
        },
        {"hyperliquid_funding": {"BTC": 0.0005}, "btc_dvol": 50.0},
    )
    assert res["root_cause"] == "CROWDING_OR_FUNDING"


def test_deribit_client_rate_limit_retryable_spread_and_set_leverage_propagation() -> None:
    import pytest
    from deribit_client import DeribitClient, DeribitRateLimitError, DeribitRPCError
    from deribit_execution_gateway import ExecutionGatewayBlocked

    assert DeribitClient._is_read_retryable(DeribitRateLimitError("/public/ticker", 10028, "rate")) is True

    c = DeribitClient.__new__(DeribitClient)
    c._get = MagicMock(side_effect=DeribitRPCError("/public/get_order_book", "10028", "too_many_requests"))
    with pytest.raises(DeribitRateLimitError):
        c.get_order_book_spread("BTCUSDT")

    c.get_instrument_name = MagicMock(return_value="BTC_USDC-PERPETUAL")
    c._post = MagicMock(side_effect=ExecutionGatewayBlocked("blocked"))
    with pytest.raises(ExecutionGatewayBlocked):
        c.set_leverage("BTCUSDT", 3)


def test_portfolio_risk_admit_sums_open_gross_notional() -> None:
    import portfolio_risk

    ok, reason = portfolio_risk.admit(
        open_trades=[{"symbol": "ETHUSDT", "signal": "BUY", "notional_usd": 4000.0}],
        symbol="SOLUSDT",
        side="BUY",
        balance=10000.0,
        notional=1500.0,
        risk_usd=100.0,
    )
    assert ok is False
    assert reason == "MAX_GROSS_NOTIONAL"


def test_record_fill_second_partial_preserves_applied_exits(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "partial_exit_fill.sqlite", require_writer_fence=True)
    try:
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:test", "owner-1", ttl_seconds=60.0)
        parent = ledger.create_intent(
            client_order_id="p_partial_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="BUY",
            quantity="10.0",
            settlement_currency="USDC",
            reduce_only=False,
            writer_fence=fence,
        )
        ledger.transition(parent["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
        ledger.transition(parent["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", writer_fence=fence)
        ledger.record_fill(
            parent["intent_id"], cumulative_filled_quantity="4.0", average_fill_price="2000.0", writer_fence=fence
        )
        exit_ord = ledger.create_intent(
            client_order_id="e_partial_1",
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            instrument_id="ETH_USDC-PERPETUAL",
            side="SELL",
            quantity="2.0",
            settlement_currency="USDC",
            reduce_only=True,
            writer_fence=fence,
        )
        ledger.transition(exit_ord["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
        ledger.transition(exit_ord["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", writer_fence=fence)
        ledger.record_fill(
            exit_ord["intent_id"], cumulative_filled_quantity="2.0", average_fill_price="2100.0", writer_fence=fence
        )
        ledger.link_exit_order(parent["intent_id"], exit_ord["intent_id"], writer_fence=fence)
        ledger.apply_exit_fill(exit_ord["intent_id"], "2.0", writer_fence=fence)

        # Second partial fill arrives on parent (gross=8.0, already exited=2.0 -> remaining required=6.0)
        updated = ledger.record_fill(
            parent["intent_id"], cumulative_filled_quantity="8.0", average_fill_price="2010.0", writer_fence=fence
        )
        assert Decimal(updated["required_protection_quantity"]) == Decimal("6.0")
    finally:
        ledger.close()


def test_paper_shadow_trailing_stop_and_gate_e_effective_n() -> None:
    import numpy as np
    import pandas as pd
    from f09_paper_shadow import simulate_mainnet_paper_shadow
    from f09_graduation_gates import evaluate_gate_e_bayesian_sequential

    ts = np.arange(5, dtype=np.int64) * 14_400_000 + 1_790_000_000_000
    c4 = pd.DataFrame({
        "instrument_name": ["ETH_USDC-PERPETUAL"] * 5,
        "timestamp_ms": ts,
        "open": [100.0, 100.0, 104.0, 102.0, 99.0],
        "high": [101.0, 105.0, 106.0, 103.0, 100.0],
        "low": [99.0, 99.5, 102.0, 99.5, 98.0],
        "close": [100.0, 104.0, 102.5, 100.0, 98.5],
        "volume": [100.0] * 5,
    })
    res = simulate_mainnet_paper_shadow(
        c4,
        [{
            "signal_key": "sig_trail",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "timestamp_ms": int(ts[0]),
            "side": "BUY",
            "stop_price": 96.0,
            "atr": 2.0,
        }],
        cost_bps=0.0,
    )
    assert res["trade_count"] == 1
    assert res["trades"][0]["exit_reason"] == "TRAILING_STOP"
    assert res["trades"][0]["exit_price"] >= 100.0

    r_vals = [0.25 + (1.2 if i % 2 == 0 else -1.2) for i in range(80)]
    raw = evaluate_gate_e_bayesian_sequential(r_vals)
    adj = evaluate_gate_e_bayesian_sequential(r_vals, effective_sample_size=20.0)
    assert adj["prob_positive_expectancy"] < raw["prob_positive_expectancy"]


def test_mutation_search_deduplicates_identical_spec_hash(tmp_path: Path, monkeypatch) -> None:
    import json
    import scripts.ai_mutation_search as ams

    reg_path = tmp_path / "trial_registry.json"
    feat_path = tmp_path / "feature_registry.json"
    feat_path.write_text(json.dumps({"features": []}), encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    assert ams.run_mutation_search(reg_path, feat_path) == 0
    assert ams.run_mutation_search(reg_path, feat_path) == 0
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert reg["total_trials"] == 1
    assert len(reg["trials"]) == 1


def test_postgres_record_fill_avoids_integer_cast_on_decimal_remaining_qty() -> None:
    from contextlib import contextmanager
    from exchange_reliability import OrderState
    from postgres_execution_ledger import PostgresExecutionLedger

    executed: list[tuple[str, tuple]] = []
    exited_values = iter(["0", "0.5"])

    class FakeCursor:
        def __init__(self) -> None:
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None) -> None:
            self._last_sql = " ".join(sql.split())
            executed.append((self._last_sql, tuple(params or ())))

        def fetchone(self):
            if "FROM order_intents" in self._last_sql:
                return {
                    "intent_id": "iid-pg-1",
                    "quantity": "0.5",
                    "filled_quantity": "0",
                    "state": OrderState.ACKNOWLEDGED.value,
                    "reduce_only": False,
                }
            if "FROM execution_exit_links" in self._last_sql:
                return {"exited": next(exited_values)}
            return None

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self):
            return FakeCursor()

    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger.require_writer_fence = False
    ledger._connect = contextmanager(lambda: (yield FakeConn()))
    ledger.get_intent = lambda iid: {"intent_id": str(iid)}

    for expected_rem, expected_prot in [("0.5", "REQUIRED"), ("0", "UNVERIFIED_FLAT")]:
        executed.clear()
        ledger.record_fill(
            "iid-pg-1",
            cumulative_filled_quantity="0.5",
            average_fill_price="50000",
            exchange_order_id="pg_ex_1",
        )
        updates = [(sql, params) for sql, params in executed if sql.startswith("UPDATE order_intents")]
        assert len(updates) == 1
        sql, params = updates[0]
        assert "CASE WHEN %s = 0" not in sql
        assert "protection_state=CASE WHEN reduce_only=FALSE THEN %s ELSE protection_state END" in sql
        assert params[4] == expected_rem
        assert params[5] == expected_prot


def test_unpriced_resolve_flat_unexplained_requires_excluded_from_stats(tmp_path: Path) -> None:
    import json
    import pytest
    from exchange_reliability import ExecutionLedger

    ledger = ExecutionLedger(tmp_path / "unpriced.db", require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:test", "op", ttl_seconds=60.0)
    try:
        parent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_f09",
            client_order_id="f09_unpriced_1", instrument_id="BTC_USDC-PERPETUAL",
            side="BUY", quantity="0.5", settlement_currency="USDC", reduce_only=False,
            enforce_unresolved_gate=False, writer_fence=fence,
        )
        ledger.transition(parent["intent_id"], "SUBMITTING", writer_fence=fence)
        ledger.transition(parent["intent_id"], "ACKNOWLEDGED", exchange_order_id="ex_u1", writer_fence=fence)
        ledger.record_fill(
            parent["intent_id"], cumulative_filled_quantity="0.5",
            average_fill_price="50000", writer_fence=fence,
        )
        ts = 1_790_000_000.0
        ledger.mark_flat_unexplained(
            parent["intent_id"],
            evidence={
                "positions_snapshot_complete": True,
                "open_orders_snapshot_complete": True,
                "signed_position_zero": True,
                "open_order_count": 0,
                "snapshot_timestamps": [ts, ts],
            },
            writer_fence=fence,
        )
        with pytest.raises(ValueError, match="excluded_from_stats=True"):
            ledger.resolve_flat_unexplained(
                parent["intent_id"], exit_price=None, resolved_by="op_test",
                excluded_from_stats=False, writer_fence=fence,
            )
        resolved = ledger.resolve_flat_unexplained(
            parent["intent_id"], exit_price=None, resolved_by="op_test",
            excluded_from_stats=True, writer_fence=fence,
        )
        assert resolved["protection_state"] == "FLAT_VERIFIED"
        ev = [e for e in ledger.events(parent["intent_id"]) if e["event_type"] == "POSITION_FLAT_UNEXPLAINED_RESOLVED"][-1]
        ev_p = json.loads(ev["payload_json"])
        assert ev_p["exit_price"] is None
        assert ev_p["price_status"] == "UNPRICED"
        assert ev_p["excluded_from_stats"] is True
    finally:
        ledger.close()


def test_f09_execution_gateway_snapshot_persist_and_risk_enhancements(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd
    import daily_risk_control
    import portfolio_risk
    import f09_graduation_gates
    import scripts.ai_mutation_search as ams
    from datetime import datetime, timezone
    from decimal import Decimal
    from exchange_reliability import CircuitBreaker, ExecutionLedger
    from deribit_execution_gateway import create_deribit_execution_gateway
    from scripts.run_f09_testnet_live import execute_f09_testnet_cycle, load_f09_spec

    ledger = ExecutionLedger(tmp_path / "f09_snap.db", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_f09",
        owner_id="f09-snap-test", lease_key="F09:SNAP", ttl_seconds=60.0,
    )
    try:
        # Simulate real DeribitClient attribute (execution_gateway, NOT .gateway)
        class _ClientWithExecGw:
            execution_gateway = gw
            require_execution_gateway = True
            allow_mutations = False
            def is_venue_locked(self, currency="USDC", **_kw): return False
            def get_risk_capital_snapshot(self):
                return {"entry_enabled": True, "risk_equity": 8000.0, "available_funds": 8000.0, "margin_mode": "segregated"}
            def get_positions(self): return []
            def get_all_open_orders(self): return []
            def get_tradeable(self): return ["ETHUSDT"]
            def get_transaction_log(self, currency, *, start_timestamp, end_timestamp, count=1000, continuation=None):
                return {"logs": [], "continuation": None}

        step = 4 * 3600 * 1000
        base = int(datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        bars = [
            {
                "instrument_name": "BTC_USDC-PERPETUAL",
                "timestamp_ms": base + i * step,
                "open": 90000.0, "high": 90500.0, "low": 89500.0, "close": 90100.0, "volume": 100.0,
            }
            for i in range(5)
        ]
        c4 = pd.DataFrame(bars)
        fh = pd.DataFrame(columns=["instrument_name", "timestamp_ms", "interest_1h", "interest_8h"])
        now_2005 = datetime(2026, 12, 10, 20, 5, tzinfo=timezone.utc)
        execute_f09_testnet_cycle(
            client=_ClientWithExecGw(), gateway=gw, candles_4h=c4, funding_hourly=fh,
            spec=load_f09_spec(), allow_live_orders=False, enforce_daily_risk_guard=True,
            now_utc=now_2005, telemetry_path=tmp_path / "tel.jsonl",
        )
        assert daily_risk_control.MAX_DAY_START_SNAPSHOT_DELAY_SECONDS == 3600
        # On 00:05 next UTC day, ROLLING_PRE_MIDNIGHT picks up the 20:05 snapshot written via execution_gateway
        dr = daily_risk_control.evaluate_daily_risk_guard(
            _ClientWithExecGw(), current_equity=Decimal("8000.0"),
            now=datetime(2026, 12, 11, 0, 5, tzinfo=timezone.utc),
        )
        assert dr.allowed is True
        assert dr.baseline_source == "ROLLING_PRE_MIDNIGHT"
        assert dr.baseline_lateness_seconds == 0.0
    finally:
        gw.close()
        ledger.close()

    # Aggregate open-risk heat cap & vol targeting
    ok, reason = portfolio_risk.admit(
        [{"symbol": "ETHUSDT", "signal": "BUY", "notional": 1000.0, "risk_usd": 700.0}],
        "SOLUSDT", "SELL", 10000.0, 1000.0, 200.0,
    )
    assert ok is False and reason == "MAX_TOTAL_OPEN_RISK"
    assert portfolio_risk.compute_vol_target_multiplier(0.05) == 0.5

    # Gate E correlation clustering, cadence ETA, implementation shortfall & carry screening
    clust = f09_graduation_gates.cluster_correlated_trades_by_bar([
        {"timestamp_ms": 1_790_000_000_000},
        {"timestamp_ms": 1_790_000_000_000},
        {"timestamp_ms": 1_790_000_000_000},
    ])
    assert clust["clusters"] == 1 and clust["effective_sample_size"] < 3.0
    eta = f09_graduation_gates.estimate_gate_e_time_to_target(10, 20.0, target_trades=80)
    assert eta["trades_per_day"] == 0.5 and eta["estimated_days_remaining"] == 140.0
    ish = f09_graduation_gates.compute_implementation_shortfall_bps(
        [{"signal_key": "k1", "side": "BUY", "entry_price": 100.0}],
        [{"signal_key": "k1", "side": "BUY", "average_fill_price": 100.15}],
    )
    assert ish["mean_shortfall_bps"] == 15.0 and ish["recommend_maker_first"] is True
    carry = f09_graduation_gates.screen_carry_sleeve_opportunities({"hyperliquid_funding": {"BTC": "0.00002"}})
    assert carry["opportunity_count"] == 1 and carry["opportunities"][0]["direction"] == "SHORT_PERP_LONG_SPOT"

    # Pre-registered trial budget & 30-day alt-data guard
    res_alt = ams.evaluate_purged_walk_forward_dsr(
        [[0.02] * 25, [0.015] * 25], num_trials=1, alt_data_archive_days=5
    )
    assert res_alt["promoted"] is False
    assert res_alt["effective_trials"] >= ams.DEFAULT_PRE_REGISTERED_TRIAL_BUDGET


def test_deribit_expansion_universe_sectors_and_dashboard_market_fallback(monkeypatch) -> None:
    import config
    import dashboard
    import portfolio_risk
    from deribit_client import SYMBOL_MAP

    added = ("HYPEUSDT", "FETUSDT", "WLDUSDT", "RENDERUSDT", "ETCUSDT", "JUPUSDT")
    for sym in added:
        assert sym in SYMBOL_MAP
        assert sym in config.DERIBIT_SYMBOLS
        assert portfolio_risk.sector(sym) != "OTHER"
        assert config.get_tier(sym) != "Unknown"

    assert len(config.SYMBOLS) == 26
    assert set(config.DERIBIT_SYMBOLS) == set(SYMBOL_MAP.keys())
    assert len(config.DERIBIT_SYMBOLS) == 32

    cfg = dashboard.get_live_config()
    assert len(cfg["symbols"]) == 32
    assert "deribit_expansion" in cfg["coin_tiers"]

    class _FakeResp:
        def __init__(self, payload):
            self.ok = True
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, *args, **kwargs):
        if "binance.vision" in url:
            return _FakeResp([
                {"symbol": "BTCUSDT", "lastPrice": "44000", "priceChangePercent": "1.2", "quoteVolume": "1000000", "highPrice": "44500", "lowPrice": "43500", "count": 100},
                {"symbol": "FETUSDT", "lastPrice": "0.80", "priceChangePercent": "2.5", "quoteVolume": "500000", "highPrice": "0.82", "lowPrice": "0.78", "count": 50},
            ])
        if "deribit.com/api/v2/public/get_book_summary_by_currency" in url:
            return _FakeResp({
                "result": [
                    {
                        "instrument_name": "HYPE_USDC-PERPETUAL",
                        "last": 62.2,
                        "mark_price": 62.2,
                        "price_change": 0.54,
                        "volume_usd": 8200000.0,
                        "high": 65.2,
                        "low": 60.6,
                    }
                ]
            })
        raise AssertionError(f"Unexpected HTTP call: {url}")

    import base64
    monkeypatch.setattr(dashboard.requests, "get", _fake_get)
    monkeypatch.setattr(dashboard, "_dashboard_auth_settings", lambda: ("admin", "x" * 24, "http://localhost"))
    auth_hdr = "Basic " + base64.b64encode(b"admin:" + b"x" * 24).decode("ascii")
    with dashboard.app.test_client() as client:
        resp = client.get("/api/market", headers={"Authorization": auth_hdr})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["BTCUSDT"]["lastPrice"] == 44000.0
        assert data["FETUSDT"]["lastPrice"] == 0.8
        assert data["HYPEUSDT"]["lastPrice"] == 62.2
        assert data["HYPEUSDT"]["quoteVolume"] == 8200000.0


def test_x01_stop_clamp_and_mark_health_guard() -> None:
    from scripts.run_x01_testnet_exercise import (
        _book_is_healthy_for_mark,
        _clamp_stop_trigger_to_mark,
    )

    class _MockClient:
        def get_instrument_name(self, sym):
            return "BTC_USDC-PERPETUAL"

        def get_tick_size(self, sym):
            return 0.5

        def round_price(self, sym, px):
            return round(px * 2.0) / 2.0

        def _get(self, path, params):
            return {"mark_price": 45000.0, "min_price": 42000.0, "max_price": 47500.0}

    c = _MockClient()
    # Thin Testnet ask near max_price / detached from mark must fail book check
    assert _book_is_healthy_for_mark(c, "BTCUSDT", 47450.0, 47440.0, 47450.0, 0.0002) is False
    # Tight book aligned with mark passes
    assert _book_is_healthy_for_mark(c, "BTCUSDT", 45005.0, 45000.0, 45010.0, 0.00022) is True

    # BUY entry filled high on Testnet -> raw stop 45050 > mark 45000 must clamp strictly < 45000
    clamped_buy = _clamp_stop_trigger_to_mark(c, "BTCUSDT", "BUY", 45050.0)
    assert clamped_buy < 45000.0
    # SELL entry filled low on Testnet -> raw stop 44950 < mark 45000 must clamp strictly > 45000
    clamped_sell = _clamp_stop_trigger_to_mark(c, "BTCUSDT", "SELL", 44950.0)
    assert clamped_sell > 45000.0


def test_gateway_child_reconcile_resolves_triggered_stop_with_rotated_order_id(tmp_path: Path) -> None:
    from decimal import Decimal
    from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
    from deribit_execution_gateway import create_deribit_execution_gateway

    ledger = ExecutionLedger(str(tmp_path / "trig_id_swap.sqlite3"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_x01",
        owner_id="test-x01-trig-owner",
        close_ledger=True,
    )

    class _TrigSwapClient:
        allow_mutations = True
        base = "https://test.deribit.com/api/v2"

        def get_all_open_orders(self):
            return []

        def get_positions(self):
            return []

        def get_order_state(self, oid):
            return None

        def get_user_trades_by_order(self, order_id, historical: bool = False, strict: bool = False):
            if str(order_id) == "NEW-TRIGGERED-ID-999" and not historical:
                return [{
                    "trade_id": "T-NEW-999",
                    "order_id": "NEW-TRIGGERED-ID-999",
                    "instrument_name": "ETH_USDC-PERPETUAL",
                    "direction": "sell",
                    "amount": "0.1",
                    "price": "2000",
                    "fee": "0.1",
                    "fee_currency": "USDC",
                }]
            return []

        def position_size_from_record(self, rec):
            return float(rec.get("size", 0.0))

        def get_open_orders_by_label(self, ccy, label):
            return []

        def get_order_state_by_label(self, ccy, label):
            if label == "x01_stop_swap":
                return [{
                    "order_id": "NEW-TRIGGERED-ID-999",
                    "label": "x01_stop_swap",
                    "instrument_name": "ETH_USDC-PERPETUAL",
                    "order_state": "filled",
                    "amount": "0.1",
                    "filled_amount": "0.1",
                    "average_price": "2000",
                    "direction": "sell",
                }]
            return []

    try:
        client = _TrigSwapClient()
        gw.bind_exchange_client(client)
        fence = gw.coordinator.writer_fence
        parent = gw.coordinator.create_intent(
            client_order_id="x01_parent_swap",
            instrument_id="ETH_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.1"),
            settlement_currency="USDC",
            reduce_only=False,
        )
        gw.coordinator.claim_submission(parent["intent_id"])
        gw.coordinator.record_fill(
            parent["intent_id"],
            cumulative_filled_quantity=Decimal("0.1"),
            average_fill_price=Decimal("2010"),
            exchange_order_id="P-1",
        )
        stop = gw.coordinator.create_intent(
            client_order_id="x01_stop_swap",
            instrument_id="ETH_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.1"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"order_type": "stop_market", "trigger": "mark_price"},
        )
        ledger.link_exit_order(parent["intent_id"], stop["intent_id"], payload={"protective_stop": True}, writer_fence=fence)
        gw.coordinator.claim_submission(stop["intent_id"])
        gw.coordinator.record_acknowledged(stop["intent_id"], exchange_order_id="OLD-STOP-ID-111")
        ledger.link_protection_order(parent["intent_id"], stop["intent_id"], payload={"protective_order_id": "OLD-STOP-ID-111"}, writer_fence=fence)

        resolved, errors = gw._reconcile_non_terminal_exit_children(client, [ledger.get_intent(stop["intent_id"])])
        assert errors == []
        assert any(r["action"] == "RECONCILED_TRIGGERED_CHILD_BY_LABEL" for r in resolved)
        refreshed = ledger.get_intent(stop["intent_id"])
        assert refreshed["state"] == OrderState.FILLED.value
        assert refreshed["exchange_order_id"] == "NEW-TRIGGERED-ID-999"
        assert ledger.active_protection_links(parent["intent_id"]) == []
    finally:
        gw.close()
