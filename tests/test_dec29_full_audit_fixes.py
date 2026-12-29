from __future__ import annotations

import inspect
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

import dashboard
import f09_neon_telemetry as fnt
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
from scripts import ai_system_eye as eye
from scripts import run_f09_testnet_live as f09
from scripts import run_f10_testnet_live as f10


def test_dashboard_email_masking_hides_pii() -> None:
    assert dashboard._mask_email_for_api("ikar36405@gmail.com") == "i***5@gmail.com"
    assert dashboard._mask_email_for_api("ab@example.com") == "**@example.com"
    assert dashboard._mask_email_for_api("") == ""


def test_gitignore_excludes_root_email_tracker() -> None:
    gi = Path(".gitignore").read_text(encoding="utf-8")
    assert "/email_tracker.json" in gi.splitlines()


def test_history_estimated_rows_use_win_loss_color_and_dashed_est_badge() -> None:
    html = Path("dashboard_static/index.html").read_text(encoding="utf-8")
    assert "EST · ${win?'WIN':'LOSS'}" in html
    assert "const pnlColor = win ? 'var(--green)' : 'var(--red)';" in html
    assert "title=\"Estimated/unreconciled — excluded from verified KPI totals\"" in html


def test_watchtower_flags_empty_f09_cron_delay_when_f09_ran() -> None:
    bundle = {
        "agent_a_ledger": {
            "status": "OK",
            "admission_gate_blocking_intents": 0,
            "flat_unexplained_count": 0,
            "unprotected_open_entries": 0,
            "schema_parity": {"ok": True, "status": "OK"},
            "schema_parity_heartbeat": {"f09_ran": True, "x01_ran": True, "f10_ran": True, "a01_ran": True},
            "f09_cron_delay": {"n": 0, "p90_alert": False},
        },
        "agent_b_workflows": {"status": "OK", "workflows": []},
        "agent_c_render": {"healthy": True, "http_status": 200},
        "agent_d_neon_quota": {"status": "OK", "projects": [], "alerts": []},
    }
    v = eye.deterministic_judge(bundle)
    assert v["severity"] == "WARN"
    assert any(i["issue_key"] == "ledger:f09_cron_delay_empty" for i in v["structured_issues"])


def test_f10_main_fetches_candles_before_acquiring_lease() -> None:
    src = inspect.getsource(f10.main)
    fetch_pos = src.index("fetch_mainnet_4h_candles_with_errors")
    gw_pos = src.index("create_deribit_execution_gateway")
    assert fetch_pos < gw_pos


def test_f10_fetch_errors_reported_and_btc_missing_skips_live_entry(tmp_path: Path) -> None:
    class BadClient:
        def get_tradingview_chart_data(self, inst, start_ms, end_ms, res):
            return {"status": "no_data", "ticks": []}

    df, errs = f10.fetch_mainnet_4h_candles_with_errors(
        ["BTC_USDC-PERPETUAL"], now_utc_ms=1_800_000_000_000, mainnet_client=BadClient()
    )
    assert df.empty
    assert "BTC_USDC-PERPETUAL" in errs

    ledger = ExecutionLedger(str(tmp_path / "f10.sqlite"), require_writer_fence=True)
    try:
        client = MagicMock()
        client.get_account_summary.return_value = {"equity": 1000.0}
        client.get_positions.return_value = []
        client.get_all_open_orders.return_value = []
        client.get_risk_capital_snapshot.return_value = {"risk_equity": 1000.0}
        res = f10.execute_f10_cycle(
            ledger=ledger,
            gateway=None,
            client=client,
            mode="shadow-only",
            bars_1d_by_inst={},
            now_utc=datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc),
        )
        assert "candle_fetch_errors" in res
    finally:
        ledger.close()


def test_f09_sector_lookup_handles_dict_symbol_map_and_execution_gateway_attr() -> None:
    src = inspect.getsource(f09.execute_f09_testnet_cycle)
    assert 'v.get("instrument") if isinstance(v, Mapping) else v' in src
    assert '_gw_diag = gateway or getattr(client, "execution_gateway", None)' in src
    assert 'res["candle_fetch_errors"]' in inspect.getsource(f09.main)
    assert 'HOLD_MARKET_DATA_INCOMPLETE' in inspect.getsource(f09.main)


def test_f09_funding_low_base_flag_telemetry_present() -> None:
    src = inspect.getsource(f09.evaluate_latest_f09_candidates)
    assert "funding_low_base_flag" in src
    assert "funding_8h_bps" in src


def test_f09_neon_shadow_helpers_safe_without_dsn() -> None:
    assert fnt.load_latest_f09_slippage_drift_state_postgres(dsn="", account_id="deribit_testnet_f09") is None
    ok, cnt, status = fnt.persist_f09_funnel_shadow_entries_postgres(
        dsn="",
        account_id="deribit_testnet_f09",
        bar_timestamp_ms=1798502400000,
        entries=[{"symbol": "LTCUSDT", "side": "SELL"}],
    )
    assert (ok, cnt, status) == (False, 0, "SKIPPED_NO_DSN")


def test_gateway_escalates_missing_stop_child_on_cancelled_partial_fill_when_flat(tmp_path: Path) -> None:
    ledger = ExecutionLedger(str(tmp_path / "gw.sqlite"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="test_owner",
        close_ledger=False,
    )
    try:
        fence = gw.coordinator.writer_fence
        # Simulate NEARUSDT: IOC partial fill (CANCELLED + PROTECTED 23.5) + ACKNOWLEDGED stop child
        parent = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09e_nearusdt_test",
            instrument_id="NEAR_USDC-PERPETUAL",
            side="SELL",
            quantity="40.1",
            settlement_currency="USDC",
            reduce_only=False,
            payload={"order_type": "limit"},
            writer_fence=fence,
        )
        ledger.transition(parent["intent_id"], OrderState.SUBMITTING, event_type="SUBMISSION_CLAIMED", writer_fence=fence)
        ledger.record_fill(
            parent["intent_id"],
            cumulative_filled_quantity="23.5",
            average_fill_price="2.086",
            exchange_order_id="USDC-ENTRY-1",
            writer_fence=fence,
        )
        ledger.transition(parent["intent_id"], OrderState.CANCELLED, event_type="TERMINAL_WITH_PARTIAL_FILL", writer_fence=fence)

        child = ledger.create_intent(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            client_order_id="f09s_nearusdt_test",
            instrument_id="NEAR_USDC-PERPETUAL",
            side="BUY",
            quantity="23.5",
            settlement_currency="USDC",
            reduce_only=True,
            payload={"order_type": "stop_market"},
            writer_fence=fence,
        )
        ledger.link_exit_order(parent["intent_id"], child["intent_id"], payload={}, writer_fence=fence)
        ledger.transition(child["intent_id"], OrderState.SUBMITTING, event_type="SUBMISSION_CLAIMED", writer_fence=fence)
        ledger.transition(
            child["intent_id"],
            OrderState.ACKNOWLEDGED,
            exchange_order_id="USDC-SLMB-999",
            event_type="EXCHANGE_ACKNOWLEDGED",
            writer_fence=fence,
        )
        ledger.link_protection_order(parent["intent_id"], child["intent_id"], payload={}, writer_fence=fence)
        ledger.mark_protected(
            parent["intent_id"],
            protected_quantity="23.5",
            required_quantity="23.5",
            payload={},
            writer_fence=fence,
        )

        class FlatClient:
            def get_order(self, oid):
                return None

            def get_order_history_by_instrument_name(self, inst, count=50):
                return []

            def get_positions(self):
                return []

            def get_all_open_orders(self):
                return []

        gw.reconcile_unresolved_intents(FlatClient(), lane="F09", flat_recheck_delay_s=0.0, dry_run=False)
        p_after = ledger.get_intent(parent["intent_id"])
        c_after = ledger.get_intent(child["intent_id"])
        assert p_after["protection_state"] == "FLAT_UNEXPLAINED"
        assert Decimal(str(p_after["required_protection_quantity"])) == Decimal("0")
        assert c_after["state"] == OrderState.CANCELLED.value
    finally:
        gw.close()
        ledger.close()


def _make_f09_eth_breakout_fixture():
    import numpy as np

    n = 1150
    ts = np.arange(n, dtype=np.int64) * f09.FOUR_HOURS_MS + 1_700_000_000_000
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
    now = datetime.fromtimestamp((int(ts[-1]) + f09.FOUR_HOURS_MS + 60_000) / 1000.0, tz=timezone.utc)
    return c4, fh, now


def test_log_email_attempt_masks_recipient_and_never_calls_gh_push(tmp_path: Path, monkeypatch) -> None:
    import json

    monkeypatch.chdir(tmp_path)
    pushed: list[str] = []
    monkeypatch.setattr(dashboard, "gh_push", lambda fname, data: pushed.append(fname))
    monkeypatch.setattr(dashboard, "_dashboard_read_only_mode", lambda: False)
    monkeypatch.setattr(dashboard, "get", lambda key, default=None: [
        {"timestamp": "2026-12-01 00:00 UTC", "recipient": "olduser@example.com", "scope": "ALL", "total_trades": 1, "net_pnl": 0, "status": "SENT"}
    ])
    dashboard._log_email_attempt("ikar36405@gmail.com", "ALL", {"total_trades": 3, "net_pnl": 10.5}, "SENT")
    assert pushed == []
    for p in (tmp_path / "email_tracker.json", tmp_path / "data" / "email_tracker.json"):
        raw = p.read_text(encoding="utf-8")
        assert "ikar36405@gmail.com" not in raw
        assert "olduser@example.com" not in raw
        rows = json.loads(raw)
        assert rows[0]["recipient"] == "o***r@example.com"
        assert rows[1]["recipient"] == "i***5@gmail.com"


def test_f09_cycle_calls_reconcile_unresolved_intents_and_surfaces_runtime_error(tmp_path: Path) -> None:
    from tests.test_f09_testnet_live_runner import _FakeTestnetClient

    spec = f09.load_f09_spec()
    c4, fh, now = _make_f09_eth_breakout_fixture()
    calls: list[tuple[str, bool]] = []

    class _SpyGateway:
        last_reconcile_still_blocking: list[dict] = []
        last_reconcile_skipped_errors: list[dict] = []

        def __init__(self, should_raise: bool = False):
            self._should_raise = should_raise

        def reconcile_unresolved_intents(self, client, *, lane="X01", dry_run=False):
            calls.append((lane, dry_run))
            if self._should_raise:
                raise RuntimeError("boom")
            return []

    gw_ok = _SpyGateway(should_raise=False)
    client_ok = _FakeTestnetClient(gw_ok)
    res_dry = f09.execute_f09_testnet_cycle(
        client=client_ok, gateway=gw_ok, candles_4h=c4, funding_hourly=fh,
        spec=spec, tier_cap_usdc=Decimal("500"), macro_calendar_events=[],
        allow_live_orders=False, now_utc=now, telemetry_path=tmp_path / "t1.jsonl",
    )
    assert res_dry["status"] == "COMPLETED"
    assert calls == [("F09", True)]

    gw_err = _SpyGateway(should_raise=True)
    client_err = _FakeTestnetClient(gw_err)
    res_err = f09.execute_f09_testnet_cycle(
        client=client_err, gateway=gw_err, candles_4h=c4, funding_hourly=fh,
        spec=spec, tier_cap_usdc=Decimal("500"), macro_calendar_events=[],
        allow_live_orders=False, now_utc=now, telemetry_path=tmp_path / "t2.jsonl",
    )
    assert res_err["status"] == "COMPLETED"
    assert any(e.get("error") == "reconcile_runtime:RuntimeError" for e in res_err["reconcile_skipped_errors"])


def test_f09_empty_and_wide_testnet_books_emit_explicit_codes_and_preserve_shadow_book(tmp_path: Path) -> None:
    from tests.test_f09_testnet_live_runner import _FakeTestnetClient

    spec = f09.load_f09_spec()
    c4, fh, now = _make_f09_eth_breakout_fixture()

    class _EmptyBookClient(_FakeTestnetClient):
        def get_order_book_spread(self, symbol):
            return {"best_bid": 20.0, "best_ask": 0.0, "spread_pct": 999.0, "is_wide": True}

    res_empty = f09.execute_f09_testnet_cycle(
        client=_EmptyBookClient(None), gateway=None, candles_4h=c4, funding_hourly=fh,
        spec=spec, tier_cap_usdc=Decimal("500"), macro_calendar_events=[],
        allow_live_orders=False, now_utc=now, telemetry_path=tmp_path / "empty.jsonl",
    )
    assert res_empty["planned_orders"][0]["admitted"] is False
    assert res_empty["planned_orders"][0]["reasons"] == ["TESTNET_BOOK_EMPTY"]
    assert res_empty["planned_orders"][0]["spread_bps"] is None
    eth_empty = next(d for d in res_empty["symbol_decisions"] if d["instrument_name"] == "ETH_USDC-PERPETUAL")
    assert eth_empty["decision"] == "SKIP"
    assert eth_empty["reason_code"] == "TESTNET_BOOK_EMPTY"
    assert eth_empty["counterfactual_side"] == "BUY"

    class _WideBookClient(_FakeTestnetClient):
        def get_order_book_spread(self, symbol):
            return {"best_bid": 2000.0, "best_ask": 2410.0, "spread_pct": 0.186, "is_wide": True}

    res_wide = f09.execute_f09_testnet_cycle(
        client=_WideBookClient(None), gateway=None, candles_4h=c4, funding_hourly=fh,
        spec=spec, tier_cap_usdc=Decimal("500"), macro_calendar_events=[],
        allow_live_orders=False, now_utc=now, telemetry_path=tmp_path / "wide.jsonl",
    )
    assert res_wide["planned_orders"][0]["admitted"] is False
    assert res_wide["planned_orders"][0]["reasons"] == ["TESTNET_WIDE_SPREAD"]
    assert res_wide["planned_orders"][0]["spread_bps"] == 1860.0
    eth_wide = next(d for d in res_wide["symbol_decisions"] if d["instrument_name"] == "ETH_USDC-PERPETUAL")
    assert eth_wide["decision"] == "SKIP"
    assert eth_wide["reason_code"] == "TESTNET_WIDE_SPREAD"
    assert eth_wide["counterfactual_side"] == "BUY"

    main_src = inspect.getsource(f09.main)
    assert "TESTNET_BOOK_EMPTY" in main_src
    assert "TESTNET_WIDE_SPREAD" in main_src
    assert "_shadow_blockers" in main_src
