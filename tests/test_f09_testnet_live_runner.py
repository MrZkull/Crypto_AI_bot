"""End-to-end tests for Stage 8 F09 live runner: candle guards, trailing ratchets, telemetry & gateway."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

import trade_executor
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger
from scripts import run_f09_testnet_live as f09_live


def test_coordinator_gate_enabled_but_environment_remains_fail_closed(monkeypatch):
    assert trade_executor.ORDER_LIFECYCLE_COORDINATOR_INTEGRATED is True
    monkeypatch.delenv("DERIBIT_TESTNET_MUTATIONS_ENABLED", raising=False)
    monkeypatch.delenv("DERIBIT_TESTNET_MUTATION_ACK", raising=False)
    assert trade_executor._deribit_testnet_mutations_enabled() is False
    assert trade_executor._execution_allows_new_entries() is False
    assert trade_executor._execution_allows_management() is False


def test_sanitize_closed_4h_candles_drops_forming_bar_and_flags_gaps():
    base_ts = 1_700_000_000_000
    step = f09_live.FOUR_HOURS_MS
    # ETH has 3 closed bars + 1 forming bar; XRP has a 2-bar gap
    df = pd.DataFrame([
        {"instrument_name": "ETH_USDC-PERPETUAL", "timestamp_ms": base_ts + 0 * step, "open": 1, "high": 2, "low": 1, "close": 2, "volume": 10},
        {"instrument_name": "ETH_USDC-PERPETUAL", "timestamp_ms": base_ts + 1 * step, "open": 2, "high": 3, "low": 2, "close": 3, "volume": 10},
        {"instrument_name": "ETH_USDC-PERPETUAL", "timestamp_ms": base_ts + 2 * step, "open": 3, "high": 4, "low": 3, "close": 4, "volume": 10},
        {"instrument_name": "ETH_USDC-PERPETUAL", "timestamp_ms": base_ts + 3 * step, "open": 4, "high": 5, "low": 4, "close": 5, "volume": 10},
        {"instrument_name": "XRP_USDC-PERPETUAL", "timestamp_ms": base_ts + 0 * step, "open": 1, "high": 2, "low": 1, "close": 2, "volume": 10},
        {"instrument_name": "XRP_USDC-PERPETUAL", "timestamp_ms": base_ts + 2 * step, "open": 2, "high": 3, "low": 2, "close": 3, "volume": 10},
    ])
    now_ms = base_ts + 3 * step + 60_000  # bar 3 is still forming
    clean, rejected = f09_live.sanitize_closed_4h_candles(df, now_utc_ms=now_ms)
    assert "XRP_USDC-PERPETUAL" in rejected and rejected["XRP_USDC-PERPETUAL"] == "CANDLE_GAP_DETECTED"
    eth = clean[clean["instrument_name"] == "ETH_USDC-PERPETUAL"]
    assert len(eth) == 3
    assert int(eth["timestamp_ms"].max()) == base_ts + 2 * step


def test_f09_trailing_stop_ratchets_monotonically_for_buy_and_sell():
    spec = f09_live.load_f09_spec()
    assert f09_live.compute_f09_trailing_stop_update(
        side="BUY", entry_price=100.0, current_stop_price=96.0, bar_high=102.0, bar_low=99.0, atr=2.0, spec=spec
    ) == 97.0
    assert f09_live.compute_f09_trailing_stop_update(
        side="BUY", entry_price=100.0, current_stop_price=97.0, bar_high=103.5, bar_low=100.0, atr=2.0, spec=spec
    ) == 100.0
    assert f09_live.compute_f09_trailing_stop_update(
        side="BUY", entry_price=100.0, current_stop_price=100.0, bar_high=101.0, bar_low=99.5, atr=2.0, spec=spec
    ) is None


class _FakeTestnetClient:
    def __init__(self, gateway):
        self.gateway = gateway
        self.allow_mutations = True
        self.base = "https://test.deribit.com/api/v2"
        self.orders_placed = []
        self.stops_placed = []
        self.protections = []
        self.stop_edits = []
        self._last_entry_amount = 0.0
        self._positions = []
        self._open_orders = []

    def is_venue_locked(self, currency="USDC"):
        return False

    def get_risk_capital_snapshot(self):
        return {
            "entry_enabled": True,
            "risk_equity": 1000.0,
            "risk_currency": "USDC",
            "available_funds": 1000.0,
            "available_funds_currency": "USDC",
            "margin_mode": "segregated",
        }

    def get_positions(self):
        return list(self._positions)

    def get_all_open_orders(self):
        return list(self._open_orders)

    def get_tradeable(self):
        return ["ETHUSDT"]

    def get_instrument_name(self, symbol):
        return "ETH_USDC-PERPETUAL" if symbol == "ETHUSDT" else "BTC_USDC-PERPETUAL"

    def get_instrument_info(self, symbol):
        return {
            "instrument_name": self.get_instrument_name(symbol),
            "min_trade_amount": 0.001,
            "max_trade_amount": 1000.0,
            "tick_size": 0.05,
            "taker_commission": 0.00035,
        }

    def get_min_trade_amount(self, symbol):
        return 0.001

    def get_tick_size(self, symbol, price=None):
        return 0.05

    def round_price(self, symbol, price):
        return round(round(price / 0.05) * 0.05, 2)

    def get_live_price(self, symbol):
        return 2120.0

    def get_funding_rate(self, symbol):
        return 0.0001

    def get_order_book_spread(self, symbol):
        return {"best_bid": 2119.95, "best_ask": 2120.05, "spread_pct": 0.00005, "is_wide": False}

    def get_user_trades_by_order(self, order_id, *, historical=False, strict=True):
        return [{
            "trade_id": "t_f09_1",
            "order_id": order_id,
            "instrument_name": "ETH_USDC-PERPETUAL",
            "direction": "buy",
            "amount": self._last_entry_amount,
            "price": 2120.42,
            "fee": round(self._last_entry_amount * 2120.42 * 0.00035, 6),
            "fee_currency": "USDC",
        }]

    def place_market_order(self, symbol, side, amount, reduce_only=False, *, client_label=None):
        self._last_entry_amount = amount
        body = {
            "instrument_name": "ETH_USDC-PERPETUAL",
            "amount": amount,
            "type": "limit",
            "price": 2124.0,
            "time_in_force": "immediate_or_cancel",
            "label": client_label,
            "reduce_only": reduce_only,
        }
        res = self.gateway.dispatch_mutation(
            "/private/buy",
            body,
            lambda: {
                "order": {
                    "order_id": "oid_entry_f09_1",
                    "order_state": "filled",
                    "filled_amount": amount,
                    "average_price": 2120.42,
                }
            },
        )
        self.orders_placed.append(res)
        return res

    def place_stop_loss(self, symbol, side, amount, stop_price, *, client_label=None):
        body = {
            "instrument_name": "ETH_USDC-PERPETUAL",
            "amount": amount,
            "type": "stop_market",
            "trigger_price": stop_price,
            "trigger": "mark_price",
            "reduce_only": True,
            "label": client_label,
        }
        res = self.gateway.dispatch_mutation(
            "/private/sell",
            body,
            lambda: {
                "order": {
                    "order_id": "oid_stop_f09_1",
                    "order_state": "untriggered",
                    "filled_amount": 0.0,
                }
            },
        )
        self.stops_placed.append(res)
        return res

    def edit_stop_loss_trigger(self, symbol, order_id, side, stop_price, *, client_label, expected_current_stop_price):
        self.stop_edits.append((symbol, order_id, stop_price))
        return {"order": {"order_id": order_id, "trigger_price": stop_price, "amount": 0.05, "filled_amount": 0.0}}

    def confirm_execution_protection(self, **kwargs):
        self.protections.append(kwargs)
        return self.gateway.confirm_protection(
            entry_client_order_id=kwargs["entry_client_order_id"],
            stop_client_order_id=kwargs["stop_client_order_id"],
            protective_order_id=kwargs["protective_order_id"],
            protected_quantity=kwargs["protected_quantity"],
            live_signed_position=kwargs["protected_quantity"],
            evidence=kwargs.get("evidence"),
        )


def test_execute_f09_testnet_cycle_entries_and_telemetry(tmp_path: Path):
    spec = f09_live.load_f09_spec()
    n = 1150
    ts = np.arange(n, dtype=np.int64) * f09_live.FOUR_HOURS_MS + 1_700_000_000_000
    btc_close = np.linspace(40000.0, 65000.0, n)
    eth_close = np.linspace(2000.0, 2040.0, n)
    eth_close[-1] = 2120.0

    c4 = pd.concat([
        pd.DataFrame({
            "instrument_name": ["BTC_USDC-PERPETUAL"] * n,
            "timestamp_ms": ts,
            "open": btc_close * 0.995,
            "high": btc_close * 1.012,
            "low": btc_close * 0.988,
            "close": btc_close,
            "volume": np.full(n, 1000.0),
        }),
        pd.DataFrame({
            "instrument_name": ["ETH_USDC-PERPETUAL"] * n,
            "timestamp_ms": ts,
            "open": eth_close * 0.995,
            "high": eth_close * 1.012,
            "low": eth_close * 0.988,
            "close": eth_close,
            "volume": np.full(n, 2000.0),
        }),
    ], ignore_index=True)

    fh = pd.concat([
        pd.DataFrame({"instrument_name": ["BTC_USDC-PERPETUAL"] * n, "timestamp_ms": ts, "interest_1h": np.zeros(n), "interest_8h": np.zeros(n)}),
        pd.DataFrame({"instrument_name": ["ETH_USDC-PERPETUAL"] * n, "timestamp_ms": ts, "interest_1h": np.zeros(n), "interest_8h": np.zeros(n)}),
    ], ignore_index=True)

    ledger = ExecutionLedger(":memory:", require_writer_fence=True)
    gateway = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="acct_test", owner_id="owner_test", close_ledger=True
    )
    client = _FakeTestnetClient(gateway)
    gateway.bind_exchange_client(client)
    telemetry_file = tmp_path / "f09_telemetry.jsonl"
    now = datetime.fromtimestamp((int(ts[-1]) + f09_live.FOUR_HOURS_MS + 60_000) / 1000.0, tz=timezone.utc)

    try:
        res = f09_live.execute_f09_testnet_cycle(
            client=client,
            gateway=gateway,
            candles_4h=c4,
            funding_hourly=fh,
            spec=spec,
            tier_cap_usdc=Decimal("500"),
            macro_calendar_events=[],
            allow_live_orders=True,
            now_utc=now,
            telemetry_path=telemetry_file,
        )
        assert res["status"] == "COMPLETED"
        assert len(res["executed_entries"]) == 1
        assert res["executed_entries"][0]["execution_status"] == "PROTECTED_LIVE_TESTNET"
        summary = f09_live.summarize_f09_forward_telemetry(telemetry_file)
        assert summary["cycles"] == 1
        assert summary["executed_entries"] == 1
        assert summary["mean_entry_slippage_bps"] is not None
    finally:
        gateway.close()


def test_ratchet_open_position_stops_edits_and_reverifies():
    spec = f09_live.load_f09_spec()
    class _DummyGateway:
        def __init__(self):
            self.reverified = []
        def reverify_protective_stop_after_edit(self, client, order):
            self.reverified.append(order)

    gw = _DummyGateway()
    client = _FakeTestnetClient(gw)
    client._open_orders = [{
        "order_id": "oid_stop_1",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "order_type": "stop_market",
        "reduce_only": True,
        "direction": "sell",
        "trigger_price": 1960.0,
        "label": "f09s_eth_1",
    }]
    positions = [{
        "instrument_name": "ETH_USDC-PERPETUAL",
        "size": 0.05,
        "direction": "buy",
        "average_price": 2000.0,
    }]
    bars = {"ETH_USDC-PERPETUAL": {"high": 2080.0, "low": 2010.0, "close": 2070.0, "atr": 20.0}}
    updates = f09_live.ratchet_open_position_stops(
        client=client, gateway=gw, positions=positions, latest_bar_by_inst=bars, spec=spec, allow_live_orders=True
    )
    assert len(updates) == 1
    assert updates[0]["status"] == "EDITED_AND_REVERIFIED"
    assert updates[0]["target_stop"] == 2030.0
    assert len(gw.reverified) == 1


def test_ratchet_open_position_stops_reverifies_on_rpc_reject_and_book_lock():
    from deribit_client import DeribitRPCError

    spec = f09_live.load_f09_spec()
    existing_stop = {
        "order_id": "oid_stop_1",
        "instrument_name": "ETH_USDC-PERPETUAL",
        "order_type": "stop_market",
        "reduce_only": True,
        "direction": "sell",
        "trigger_price": 1960.0,
        "amount": 0.05,
        "filled_amount": 0.0,
        "label": "f09s_eth_1",
    }
    positions = [{
        "instrument_name": "ETH_USDC-PERPETUAL",
        "size": 0.05,
        "direction": "buy",
        "average_price": 2000.0,
    }]
    bars = {"ETH_USDC-PERPETUAL": {"high": 2080.0, "low": 2010.0, "close": 2070.0, "atr": 20.0}}

    for exc, expected_status in (
        (DeribitRPCError("private/edit", "10001", "explicit reject"), "EDIT_REJECTED_KEEP_EXISTING_STOP"),
        (RuntimeError("book_closed"), "BOOK_LOCKED_KEEP_EXISTING_STOP"),
    ):
        class _DummyGateway:
            def __init__(self):
                self.reverified = []

            def reverify_protective_stop_after_edit(self, client, order):
                self.reverified.append(dict(order))

        gw = _DummyGateway()
        client = _FakeTestnetClient(gw)
        client._open_orders = [dict(existing_stop)]
        client.get_order = lambda oid, snap=existing_stop: dict(snap) if oid == "oid_stop_1" else {}
        client.edit_stop_loss_trigger = lambda *args, **kwargs: (_ for _ in ()).throw(exc)

        updates = f09_live.ratchet_open_position_stops(
            client=client, gateway=gw, positions=positions, latest_bar_by_inst=bars, spec=spec, allow_live_orders=True
        )
        assert len(updates) == 1
        assert updates[0]["status"] == expected_status
        assert len(gw.reverified) == 1
        assert gw.reverified[0]["order_id"] == "oid_stop_1"
        assert gw.reverified[0]["trigger_price"] == 1960.0


def test_render_config_and_dashboard_fail_closed_auth(monkeypatch):
    render_path = f09_live.REPO / "render.yaml"
    assert render_path.is_file()
    render_text = render_path.read_text(encoding="utf-8")
    assert "0.0.0.0:$PORT" in render_text
    assert "/health" in render_text
    assert 'DASHBOARD_READ_ONLY_MODE' in render_text

    import dashboard
    monkeypatch.delenv("DASHBOARD_AUTH_USERNAME", raising=False)
    monkeypatch.delenv("DASHBOARD_AUTH_PASSWORD", raising=False)
    monkeypatch.delenv("DASHBOARD_PUBLIC_ORIGIN", raising=False)
    client = dashboard.app.test_client()

    health_unauth = client.get("/health")
    assert health_unauth.status_code == 503

    api_unauth = client.get("/api/status")
    assert api_unauth.status_code == 503

    monkeypatch.setenv("DASHBOARD_AUTH_USERNAME", "operator")
    monkeypatch.setenv("DASHBOARD_AUTH_PASSWORD", "x" * 24)
    monkeypatch.setenv("DASHBOARD_PUBLIC_ORIGIN", "https://cryptobot-dashboard.onrender.com")
    assert client.get("/health").status_code == 200
    assert client.get("/api/status").status_code == 401


def test_per_instrument_lock_allows_eth_when_only_hbar_is_locked():
    from deribit_client import DeribitClient
    dummy = object.__new__(DeribitClient)
    dummy.get_platform_status = lambda: {
        "locked": "partial",
        "locked_currencies": [],
        "locked_indices": ["hbar_usdc"],
    }
    assert dummy.is_venue_locked("USDC", instrument_name="HBAR_USDC-PERPETUAL") is True
    assert dummy.is_venue_locked("USDC", instrument_name="ETH_USDC-PERPETUAL") is False
    assert dummy.is_venue_locked("USDC", instrument_name="BTC_USDC-PERPETUAL") is False


def test_attended_harness_preflight_scopes_partial_lock_to_target_symbols():
    from scripts import deribit_testnet_attended_harness as harness
    assert "instrument_name=client.get_instrument_name(sym)" in Path(harness.__file__).read_text(encoding="utf-8")


def test_attended_harness_quarantined_instruments_ignores_locked_legacy_position():
    from scripts import deribit_testnet_attended_harness as harness
    positions = [
        {"instrument_name": "SUI_USDC-PERPETUAL", "size": "21.5", "direction": "buy"},
        {"instrument_name": "ETH_USDC-PERPETUAL", "size": "0.02", "direction": "buy"},
    ]
    assert len(harness._nonzero_position_rows(positions)) == 2
    filtered = harness._nonzero_position_rows(positions, quarantined_instruments={"SUI_USDC-PERPETUAL"})
    assert len(filtered) == 1
    assert filtered[0]["instrument_name"] == "ETH_USDC-PERPETUAL"


def test_platform_status_retries_transient_error_then_succeeds():
    from deribit_client import DeribitClient
    dummy = object.__new__(DeribitClient)
    calls = {"n": 0}
    def flaky_get(path, params=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("10028 too_many_requests")
        return {"locked": "partial", "locked_currencies": [], "locked_indices": ["hbar_usdc"]}
    dummy._get = flaky_get
    assert dummy.is_venue_locked("USDC", instrument_name="BTC_USDC-PERPETUAL") is False
    assert calls["n"] == 2


def test_platform_status_succeeds_even_when_read_breaker_is_open():
    from deribit_client import DeribitClient
    dummy = object.__new__(DeribitClient)
    class OpenBreaker:
        def allow_read(self):
            return False
    dummy._get_read_breaker = lambda: OpenBreaker()
    dummy._rpc_transport = lambda path, params=None, access_token=None: {
        "locked": "partial",
        "locked_currencies": [],
        "locked_indices": ["hbar_usdc"],
    }
    assert dummy.is_venue_locked("USDC", instrument_name="BTC_USDC-PERPETUAL") is False


def test_non_transport_validation_error_does_not_trip_read_breaker():
    import pytest
    from deribit_client import DeribitClient
    dummy = object.__new__(DeribitClient)
    dummy.allow_mutations = False
    dummy.base = "https://test.deribit.com/api/v2"
    def reject_locked(path, params=None, access_token=None):
        raise ValueError("CRITICAL: Instrument ALGO_USDC-PERPETUAL state='locked', expected 'open'.")
    dummy._rpc_transport = reject_locked
    for _ in range(5):
        with pytest.raises(ValueError):
            dummy._get("/public/get_instrument", {"instrument_name": "ALGO_USDC-PERPETUAL"})
    assert dummy._get_read_breaker().allow_read() is True


def test_reverify_protective_stop_after_edit_backfills_missing_parent_link(tmp_path):
    from decimal import Decimal
    from deribit_execution_gateway import create_deribit_execution_gateway
    from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState

    ledger = ExecutionLedger(tmp_path / "backfill.sqlite")
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="test_backfill_owner",
        close_ledger=True,
    )
    try:
        parent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09e_btcusdt_unlinked",
            instrument_id="BTC_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=False,
        )
        ledger.transition(parent["intent_id"], OrderState.SUBMITTING)
        ledger.transition(parent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-EN-1")
        ledger.record_fill(
            parent["intent_id"],
            cumulative_filled_quantity=Decimal("0.0021"),
            average_fill_price=Decimal("51000.0"),
            exchange_order_id="USDC-EN-1",
        )

        stop = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09s_btcusdt_unlinked",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"type": "stop_market", "order_type": "stop_market", "trigger": "mark_price"},
        )
        ledger.transition(stop["intent_id"], OrderState.SUBMITTING)
        ledger.transition(stop["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-SLMB-263620")

        assert ledger.active_protection_parent_ids(stop["intent_id"]) == []

        class _DummyPosClient:
            def get_positions(self):
                return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": -0.0021, "direction": "sell"}]

            def position_size_from_record(self, row):
                return Decimal(str(row["size"]))

        gw.reverify_protective_stop_after_edit(
            _DummyPosClient(),
            {"order_id": "USDC-SLMB-263620", "amount": 0.0021, "filled_amount": 0.0},
        )
        refreshed = ledger.get_intent(parent["intent_id"])
        assert refreshed["protection_state"] == "PROTECTED"
        assert Decimal(refreshed["protected_quantity"]) == Decimal("0.0021")
        assert ledger.active_protection_parent_ids(stop["intent_id"]) == [parent["intent_id"]]
    finally:
        gw.close()


def test_reverify_protective_stop_after_edit_rejects_ambiguous_or_foreign_stop(tmp_path):
    from decimal import Decimal
    import pytest
    from deribit_execution_gateway import ExecutionGatewayBlocked, create_deribit_execution_gateway
    from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState

    ledger = ExecutionLedger(tmp_path / "backfill_neg.sqlite")
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="test_backfill_neg_owner",
        close_ledger=True,
    )
    try:
        for idx in (1, 2):
            p = ledger.create_intent(
                exchange="DERIBIT",
                environment="testnet",
                account_id="deribit_testnet_f09",
                client_order_id=f"f09e_btcusdt_p{idx}",
                instrument_id="BTC_USDC-PERPETUAL",
                side="SELL",
                quantity=Decimal("0.0021"),
                settlement_currency="USDC",
                reduce_only=False,
            )
            ledger.transition(p["intent_id"], OrderState.SUBMITTING)
            ledger.transition(p["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id=f"USDC-EN-{idx}")
            ledger.record_fill(
                p["intent_id"],
                cumulative_filled_quantity=Decimal("0.0021"),
                average_fill_price=Decimal("51000.0"),
                exchange_order_id=f"USDC-EN-{idx}",
            )

        stop = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09s_btcusdt_ambiguous",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"type": "stop_market", "order_type": "stop_market", "trigger": "mark_price"},
        )
        ledger.transition(stop["intent_id"], OrderState.SUBMITTING)
        ledger.transition(stop["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-SLMB-AMB")

        class _DummyPosClient:
            def get_positions(self):
                return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": -0.0042, "direction": "sell"}]

            def position_size_from_record(self, row):
                return Decimal(str(row["size"]))

        with pytest.raises(ExecutionGatewayBlocked):
            gw.reverify_protective_stop_after_edit(
                _DummyPosClient(),
                {"order_id": "USDC-SLMB-AMB", "amount": 0.0021, "filled_amount": 0.0},
            )
        assert ledger.active_protection_parent_ids(stop["intent_id"]) == []
    finally:
        gw.close()


def test_reconcile_orphan_stop_order_gone_transition(tmp_path):
    from decimal import Decimal
    import pytest
    from execution_coordinator import ExecutionCoordinator
    from exchange_reliability import CircuitBreaker, ExecutionLedger, InvalidTransition, OrderState

    ledger = ExecutionLedger(tmp_path / "orphan_stop.sqlite")
    coord = ExecutionCoordinator(
        ledger,
        CircuitBreaker(),
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
    )
    try:
        stop = coord.create_intent(
            client_order_id="x01_orphan_stop_1",
            instrument_id="SOL_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.367"),
            settlement_currency="USDC",
            reduce_only=True,
        )
        coord.mark_submitting(stop["intent_id"])
        coord.record_acknowledged(stop["intent_id"], exchange_order_id="USDC-SLMB-263966")

        res = coord.reconcile_orphan_stop_order_gone(
            stop["intent_id"],
            evidence_ref="deribit_order_history:USDC-SLMB-263966:cancelled",
            details={"open_orders_count": 0},
        )
        assert res["state"] == OrderState.CANCELLED.value

        # Entry (non-reduce-only) intents must be rejected by reconcile_orphan_stop_order_gone
        entry = coord.create_intent(
            client_order_id="x01_entry_not_stop",
            instrument_id="SOL_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.367"),
            settlement_currency="USDC",
            reduce_only=False,
        )
        coord.mark_submitting(entry["intent_id"])
        coord.record_acknowledged(entry["intent_id"], exchange_order_id="USDC-EN-999")
        with pytest.raises(InvalidTransition):
            coord.reconcile_orphan_stop_order_gone(
                entry["intent_id"],
                evidence_ref="deribit_order_history:USDC-EN-999:gone",
            )
    finally:
        ledger.close()


def test_reverify_protective_stop_cannot_link_stop_owned_by_other_intent(tmp_path):
    from decimal import Decimal
    import pytest
    from deribit_execution_gateway import ExecutionGatewayBlocked, create_deribit_execution_gateway
    from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState

    ledger = ExecutionLedger(tmp_path / "backfill_owned.sqlite")
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="test_owned_owner",
        close_ledger=True,
    )
    try:
        owner_parent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09e_btcusdt_owner",
            instrument_id="BTC_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=False,
        )
        ledger.transition(owner_parent["intent_id"], OrderState.SUBMITTING)
        ledger.transition(owner_parent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-EN-OWN")
        ledger.record_fill(
            owner_parent["intent_id"],
            cumulative_filled_quantity=Decimal("0.0021"),
            average_fill_price=Decimal("51000.0"),
            exchange_order_id="USDC-EN-OWN",
        )

        stop = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09s_btcusdt_owned",
            instrument_id="BTC_USDC-PERPETUAL",
            side="BUY",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=True,
            payload={"type": "stop_market", "order_type": "stop_market", "trigger": "mark_price"},
        )
        ledger.transition(stop["intent_id"], OrderState.SUBMITTING)
        ledger.transition(stop["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-SLMB-OWN")
        gw.confirm_protection(
            entry_client_order_id="f09e_btcusdt_owner",
            stop_client_order_id="f09s_btcusdt_owned",
            protective_order_id="USDC-SLMB-OWN",
            protected_quantity=Decimal("0.0021"),
            live_signed_position=Decimal("-0.0021"),
            evidence={"source": "initial_entry"},
        )

        other_parent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09e_btcusdt_other",
            instrument_id="BTC_USDC-PERPETUAL",
            side="SELL",
            quantity=Decimal("0.0021"),
            settlement_currency="USDC",
            reduce_only=False,
        )
        ledger.transition(other_parent["intent_id"], OrderState.SUBMITTING)
        ledger.transition(other_parent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="USDC-EN-OTH")
        ledger.record_fill(
            other_parent["intent_id"],
            cumulative_filled_quantity=Decimal("0.0021"),
            average_fill_price=Decimal("51050.0"),
            exchange_order_id="USDC-EN-OTH",
        )

        class _DummyPosClient:
            def get_positions(self):
                return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": -0.0042, "direction": "sell"}]

            def position_size_from_record(self, row):
                return Decimal(str(row["size"]))

        with pytest.raises(ExecutionGatewayBlocked):
            gw.reverify_protective_stop_after_edit(
                _DummyPosClient(),
                {"order_id": "USDC-SLMB-OWN", "amount": 0.0021, "filled_amount": 0.0},
            )
        assert ledger.active_protection_parent_ids(stop["intent_id"]) == [owner_parent["intent_id"]]
    finally:
        gw.close()


def test_ratchet_open_position_flattens_unprotected_position_spanning_bar():
    from scripts.run_f09_testnet_live import load_f09_spec, ratchet_open_position_stops

    spec = load_f09_spec()
    closed_calls = []

    class _DummyUnprotectedClient:
        def get_all_open_orders(self):
            return []

        def place_reduce_only_market_order(self, sym, side, qty, *, client_label=""):
            closed_calls.append((sym, side, qty, client_label))
            return {"order": {"order_id": "FLAT-1", "order_state": "filled"}}

    positions = [{"instrument_name": "BTC_USDC-PERPETUAL", "size": -0.0021, "direction": "sell", "average_price": 51000.0}]
    latest_bars = {"BTC_USDC-PERPETUAL": {"high": 51200.0, "low": 50800.0, "atr": 400.0}}

    updates = ratchet_open_position_stops(
        client=_DummyUnprotectedClient(),
        gateway=None,
        positions=positions,
        latest_bar_by_inst=latest_bars,
        spec=spec,
        allow_live_orders=True,
    )
    assert len(updates) == 1
    assert updates[0]["status"] == "FLATTENED_UNPROTECTED_SPANNING_BAR"
    assert closed_calls == [("BTCUSDT", "BUY", 0.0021, updates[0]["flatten_label"])]


def test_emergency_flatten_reduce_only_succeeds_without_single_parent(tmp_path):
    from deribit_execution_gateway import create_deribit_execution_gateway
    from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState

    ledger = ExecutionLedger(tmp_path / "emg_flat.sqlite")
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="test_emg_flat_owner",
        close_ledger=True,
    )
    try:
        res = gw.submit_order(
            "/private/buy",
            {
                "instrument_name": "BTC_USDC-PERPETUAL",
                "amount": 0.0021,
                "type": "limit",
                "price": 52000.0,
                "time_in_force": "immediate_or_cancel",
                "label": "f09f_btcusdt_1796379222",
                "reduce_only": True,
            },
            lambda: {
                "order": {
                    "order_id": "USDC-FLAT-99",
                    "order_state": "filled",
                    "filled_amount": 0.0021,
                    "average_price": 51100.0,
                }
            },
        )
        assert res["order"]["order_id"] == "USDC-FLAT-99"
        intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09f_btcusdt_1796379222",
        )
        assert intent is not None
        assert intent["state"] == OrderState.FILLED.value
    finally:
        gw.close()


def test_f09_daily_risk_guard_blocks_new_entries_when_breached(tmp_path: Path, monkeypatch):
    import json
    from datetime import timedelta
    import daily_risk_control
    import scripts.run_f09_testnet_live as runner

    ledger = ExecutionLedger(tmp_path / "drg.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="f09-drg", owner_id="test", lease_key="F09:DRG", ttl_seconds=60.0
    )
    client = _FakeTestnetClient(gw)
    client.execution_gateway = gw
    client.require_execution_gateway = True

    monkeypatch.setattr(
        runner,
        "evaluate_daily_risk_guard",
        lambda *args, **kwargs: daily_risk_control.DailyRiskResult(
            allowed=False,
            reason="MAX_DAILY_LOSS_LIMIT",
            utc_day="2026-12-06",
        ),
    )

    spec = json.loads(Path("config/f09_spec_v1.json").read_text(encoding="utf-8"))
    now = datetime(2026, 12, 6, 12, 2, tzinfo=timezone.utc)
    t0 = int((now - timedelta(hours=4 * 250)).timestamp() * 1000)
    rows = []
    for i in range(250):
        ts = t0 + i * 4 * 3600 * 1000
        close = 100.0 + i * 0.2 if i < 249 else 180.0
        for inst in ("BTC_USDC-PERPETUAL", "ETH_USDC-PERPETUAL"):
            rows.append({
                "instrument_name": inst,
                "timestamp_ms": ts,
                "open": close - 0.5,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 1000.0,
            })
    candles = pd.DataFrame(rows)
    funding = pd.DataFrame(columns=["instrument_name", "timestamp_ms", "interest_8h"])

    try:
        res = runner.execute_f09_testnet_cycle(
            client=client,
            gateway=gw,
            candles_4h=candles,
            funding_hourly=funding,
            spec=spec,
            allow_live_orders=True,
            now_utc=now,
            enforce_daily_risk_guard=True,
        )
        assert res["status"] == "COMPLETED"
        assert res["daily_risk_guard"]["enforced"] is True
        assert res["daily_risk_guard"]["allowed"] is False
        assert res["daily_risk_guard"]["reason"] == "MAX_DAILY_LOSS_LIMIT"
        assert res["executed_entries"] == []
        assert res["planned_orders"] == []
    finally:
        gw.close()
        ledger.close()


def test_f09_auto_quarantines_admin_locked_open_positions(tmp_path: Path):
    import json
    from datetime import timedelta
    import scripts.run_f09_testnet_live as runner

    ledger = ExecutionLedger(tmp_path / "lock.sqlite", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="f09-lock", owner_id="test", lease_key="F09:LOCK", ttl_seconds=60.0
    )

    class _LockedBookClient(_FakeTestnetClient):
        def is_venue_locked(self, currency="USDC", instrument_name=None):
            return instrument_name == "SUI_USDC-PERPETUAL"

        def get_positions(self):
            return [{
                "instrument_name": "SUI_USDC-PERPETUAL",
                "size": 10.0,
                "size_currency": 10.0,
                "direction": "buy",
                "average_price": 3.5,
            }]

    client = _LockedBookClient(gw)
    spec = json.loads(Path("config/f09_spec_v1.json").read_text(encoding="utf-8"))
    now = datetime(2026, 12, 6, 12, 2, tzinfo=timezone.utc)
    t0 = int((now - timedelta(hours=4 * 250)).timestamp() * 1000)
    rows = []
    for i in range(250):
        ts = t0 + i * 4 * 3600 * 1000
        close = 100.0 + i * 0.1
        rows.append({
            "instrument_name": "BTC_USDC-PERPETUAL",
            "timestamp_ms": ts,
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": 1000.0,
        })
    candles = pd.DataFrame(rows)
    funding = pd.DataFrame(columns=["instrument_name", "timestamp_ms", "interest_8h"])

    try:
        res = runner.execute_f09_testnet_cycle(
            client=client,
            gateway=gw,
            candles_4h=candles,
            funding_hourly=funding,
            spec=spec,
            allow_live_orders=False,
            now_utc=now,
        )
        assert res["status"] == "COMPLETED"
        assert "SUI_USDC-PERPETUAL" in res["auto_quarantined_locked_instruments"]
        assert "SUI_USDC-PERPETUAL" in res["quarantined_locked_instruments"]
        assert res["open_positions_count"] == 1
        assert res["trailing_updates"] == []
    finally:
        gw.close()
        ledger.close()
