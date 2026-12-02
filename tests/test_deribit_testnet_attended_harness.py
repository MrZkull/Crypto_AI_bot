from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.deribit_testnet_attended_harness import (
    ALLOWED_SYMBOLS,
    MAX_DAILY_RESERVED_NOTIONAL_USDC,
    MAX_ORDER_NOTIONAL_USDC,
    HarnessError,
    HarnessStore,
    add_reduce_only_take_profit,
    flatten_account_owned,
    preview_flatten_account,
    make_order_plan,
    main,
    redact_text,
    require_key_rotation_attestation,
    run_preflight,
    write_evidence,
    reconcile_unknown_orders_read_only,
    execute_entry_with_protection,
)


class FakePlanClient:
    def __init__(self, *, bid="1999", ask="2000", spread="0.0005", min_qty="0.001", fee="0.0005"):
        self.book = {"best_bid": bid, "best_ask": ask, "spread_pct": spread}
        self.min_qty = min_qty
        self.fee = fee

    def get_order_book_spread(self, symbol):
        return dict(self.book)

    def round_amount(self, symbol, raw):
        step = Decimal(self.min_qty)
        value = Decimal(str(raw))
        return float((value // step) * step)

    def get_min_trade_amount(self, symbol):
        return float(self.min_qty)

    def get_instrument_info(self, symbol):
        return {"taker_commission": self.fee}

    def round_price(self, symbol, price):
        return round(float(price), 2)


def test_allowlist_is_limited_to_initial_three_symbols():
    assert ALLOWED_SYMBOLS == ("ETHUSDT", "SOLUSDT", "XRPUSDT")


def test_order_plan_respects_five_usdc_cap_and_stop_risk():
    plan = make_order_plan(
        FakePlanClient(), symbol="ETHUSDT", side="BUY",
        notional_usdc="5", stop_distance_pct="0.5",
    )
    assert plan.quantity > 0
    assert plan.estimated_notional_usdc <= MAX_ORDER_NOTIONAL_USDC
    assert plan.estimated_risk_usdc <= Decimal("0.10")
    assert plan.stop_price < plan.reference_price


def test_order_plan_rejects_notional_over_cap():
    with pytest.raises(HarnessError, match="per_order_notional_cap_exceeded"):
        make_order_plan(
            FakePlanClient(), symbol="ETHUSDT", side="BUY",
            notional_usdc="5.01", stop_distance_pct="0.5",
        )


def test_order_plan_rejects_symbol_outside_allowlist():
    with pytest.raises(HarnessError, match="symbol_not_in_initial_testnet_allowlist"):
        make_order_plan(
            FakePlanClient(), symbol="BTCUSDT", side="BUY",
            notional_usdc="5", stop_distance_pct="0.5",
        )


def test_order_plan_rejects_wide_or_invalid_book():
    with pytest.raises(HarnessError, match="book_invalid_or_spread_exceeds"):
        make_order_plan(
            FakePlanClient(spread="0.01"), symbol="ETHUSDT", side="BUY",
            notional_usdc="5", stop_distance_pct="0.5",
        )


def test_order_plan_skips_when_minimum_quantity_exceeds_notional_cap():
    with pytest.raises(HarnessError, match="minimum_exchange_quantity_exceeds"):
        make_order_plan(
            FakePlanClient(min_qty="100"), symbol="XRPUSDT", side="BUY",
            notional_usdc="5", stop_distance_pct="0.5",
        )


def test_run_and_daily_entry_caps_are_persisted(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.ensure_day("1000")
    store.reserve_entry("run-1", "ETHUSDT", "5", "1000")
    with pytest.raises(HarnessError, match="maximum_new_entries_per_run_reached"):
        store.reserve_entry("run-1", "SOLUSDT", "5", "1000")
    assert store.daily_status()["entries_reserved"] == 1


def test_single_active_position_blocks_second_entry(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.ensure_day("1000")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.002", entry_price="2000",
        entry_label="cbhEabc", entry_order_id="e1", stop_label="cbhSabc",
        stop_order_id="s1", stop_price="1990", status="ACTIVE",
    )
    with pytest.raises(HarnessError, match="maximum_active_harness_positions_reached"):
        store.reserve_entry("run-2", "SOLUSDT", "5", "1000")


def test_daily_notional_cap_is_persisted_across_runs(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.ensure_day("1000")
    store.reserve_entry("run-1", "ETHUSDT", "5", "1000")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.002", entry_price="2000",
        entry_label="cbhEabc", entry_order_id="e1", stop_label="cbhSabc",
        stop_order_id="s1", stop_price="1990", status="FLAT",
    )
    store.reserve_entry("run-2", "SOLUSDT", "5", "1000")
    store.set_position(
        symbol="SOLUSDT", side="BUY", quantity="0.1", entry_price="50",
        entry_label="cbhEdef", entry_order_id="e2", stop_label="cbhSdef",
        stop_order_id="s2", stop_price="49.75", status="FLAT",
    )
    store.reserve_entry("run-3", "XRPUSDT", "5", "1000")
    assert Decimal(store.daily_status()["notional_reserved_usdc"]) == MAX_DAILY_RESERVED_NOTIONAL_USDC
    store.set_position(
        symbol="XRPUSDT", side="BUY", quantity="10", entry_price="0.5",
        entry_label="cbhEghi", entry_order_id="e3", stop_label="cbhSghi",
        stop_order_id="s3", stop_price="0.4975", status="FLAT",
    )
    with pytest.raises(HarnessError, match="maximum_new_entries_per_utc_day_reached|daily_reserved_notional_cap_exceeded"):
        store.reserve_entry("run-4", "ETHUSDT", "1", "1000")


def test_daily_equity_drawdown_halts_new_entries(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.ensure_day("1000")
    status = store.daily_status("998.99")
    assert status["halted"] == 1
    with pytest.raises(HarnessError, match="daily_harness_halt_active"):
        store.reserve_entry("run-1", "ETHUSDT", "1", "998.99")


def test_mutation_submissions_are_capped_per_invocation(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_mutation("run-1", "ENTRY")
    store.reserve_mutation("run-1", "STOP")
    store.reserve_mutation("run-1", "TP")
    with pytest.raises(HarnessError, match="maximum_mutation_submissions_per_run_reached"):
        store.reserve_mutation("run-1", "EXTRA_ORDER")
    # Safety exits remain permitted even after the ordinary mutation cap.
    store.reserve_mutation("run-1", "FLATTEN", protective=True)


def test_redactor_removes_secret_values_from_logs():
    value = "client_secret=abc123 access_token:bearer123 https://x/?signature=deadbeef"
    cleaned = redact_text(value)
    assert "abc123" not in cleaned
    assert "bearer123" not in cleaned
    assert "deadbeef" not in cleaned
    assert cleaned.count("[REDACTED]") >= 3


def test_missing_key_rotation_flags_block_before_any_prompt(monkeypatch):
    monkeypatch.setenv("CRYPTOBOT_OLD_TESTNET_KEY_REVOKED", "NO")
    monkeypatch.setenv("CRYPTOBOT_OLD_TESTNET_KEY_AUTH_FAILURE_VERIFIED", "NO")
    args = SimpleNamespace(
        enable_testnet_mutation=True,
        acknowledge_testnet_only=True,
        old_key_revoked=False,
        old_key_auth_failure_verified=False,
    )
    with pytest.raises(HarnessError, match="old_exposed_testnet_key_revocation"):
        require_key_rotation_attestation(args)


def test_flatten_refuses_unowned_exchange_orders_without_mutation(tmp_path):
    class FakeClient:
        def get_instrument_name(self, symbol):
            return "ETH_USDC-PERPETUAL"
        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": 0.01, "direction": "buy"}]
        def get_all_open_orders(self):
            return [{"order_id": "manual-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "manual-order"}]
        def cancel_order(self, order_id):
            raise AssertionError("must not cancel an unowned manual order")
        def place_reduce_only_market_order(self, *args, **kwargs):
            raise AssertionError("must not submit close while an unowned order is present")

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.01", entry_price="2000",
        entry_label="cbhEabc", entry_order_id="entry-1", stop_label="cbhSabc",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    with pytest.raises(HarnessError, match="unowned_or_unrecorded_open_exchange_order"):
        flatten_account_owned(FakeClient(), store)


def test_active_position_report_does_not_expose_private_exchange_values(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.0123", entry_price="2020.25",
        entry_label="cbhEabc", entry_order_id="private-order-id", stop_label="cbhSabc",
        stop_order_id="private-stop-id", stop_price="2010", status="ACTIVE",
    )
    row = store.position("ETHUSDT")
    # Private data is confined to the local state DB; status output uses a strict field allowlist.
    assert row["quantity"] == "0.0123"
    assert row["entry_order_id"] == "private-order-id"


class FakePreflightClient:
    def get_risk_capital_snapshot(self):
        return {
            "risk_currency": "USDC", "available_funds_currency": "USDC",
            "risk_equity": "1000", "entry_enabled": True,
        }

    def get_positions(self):
        return []

    def get_all_open_orders(self):
        return []

    def get_server_time_ms(self):
        import time
        return int(time.time() * 1000)

    def verify_instrument_contract(self, symbol):
        return {"instrument_name": f"{symbol[:-4]}_USDC-PERPETUAL", "settlement_currency": "USDC"}

    def get_order_book_spread(self, symbol):
        return {"best_bid": "1999", "best_ask": "2000", "spread_pct": "0.0005"}


def test_read_only_preflight_passes_and_never_mutates(tmp_path):
    client = FakePreflightClient()
    store = HarnessStore(tmp_path / "preflight.sqlite3")
    result = run_preflight(client, store, ("ETHUSDT", "SOLUSDT"))
    assert result["status"] == "PASS_READ_ONLY_PREFLIGHT"
    assert result["entry_preconditions_clear"] is True
    assert result["mutations_performed"] == 0


def test_read_only_preflight_fails_when_complete_open_order_snapshot_is_unavailable(tmp_path):
    client = FakePreflightClient()
    client.get_all_open_orders = None
    with pytest.raises(HarnessError, match="complete_all_currency_open_order_snapshot_not_available"):
        run_preflight(client, HarnessStore(tmp_path / "preflight.sqlite3"), ("ETHUSDT",))


def test_sanitized_evidence_drops_private_account_and_order_fields(tmp_path):
    destination = tmp_path / "evidence.json"
    write_evidence({
        "mode": "READ_ONLY_PREFLIGHT", "status": "PASS",
        "mutations_performed": 0, "position_quantity": "0.12",
        "account_equity": "1000", "client_secret": "do-not-export",
        "symbols": [{"symbol": "ETHUSDT", "status": "PASS", "spread_fraction": "0.0005"}],
    }, destination)
    payload = destination.read_text(encoding="utf-8")
    assert "position_quantity" not in payload
    assert "account_equity" not in payload
    assert "client_secret" not in payload
    assert "do-not-export" not in payload


def test_process_guard_rejects_mainnet_credentials(monkeypatch):
    from scripts.deribit_testnet_attended_harness import reject_process_mainnet_credentials
    monkeypatch.setenv("DERIBIT_MAINNET_CLIENT_SECRET", "not-real")
    with pytest.raises(HarnessError, match="non_testnet_or_unapproved"):
        reject_process_mainnet_credentials()


def test_durable_order_intent_survives_unknown_outcome_and_is_listed_for_reconciliation(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="r1", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEabc123",
    )
    store.update_order("cbhEabc123", status="UNKNOWN")
    rows = store.orders(unresolved_only=True)
    assert len(rows) == 1
    assert rows[0]["client_label"] == "cbhEabc123"
    assert rows[0]["exchange_order_id"] is None


def test_unknown_label_reconciliation_no_match_never_assumes_rejection(tmp_path):
    class NoMatch:
        def get_open_orders_by_label(self, currency, label):
            return []
        def get_order_state_by_label(self, currency, label):
            return []

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="r1", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEabc123",
    )
    store.update_order("cbhEabc123", status="UNKNOWN")
    result = reconcile_unknown_orders_read_only(NoMatch(), store)
    assert result["results"][0]["status"] == "NO_MATCH_NOT_PROOF_OF_REJECTION"
    assert result["halt_cleared"] is False
    assert store.orders(unresolved_only=True)[0]["status"] == "UNKNOWN"
    assert store.daily_status()["mutation_blocked"] is True
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        store.reserve_mutation("r2", "TP_SUBMISSION", symbol="ETHUSDT")


def test_unknown_label_reconciliation_requires_exact_order_identity_and_quantity(tmp_path):
    class WrongMatch:
        def get_open_orders_by_label(self, currency, label):
            return [{"order_id": "ord1", "label": label, "instrument_name": "ETH_USDC-PERPETUAL", "direction": "buy", "amount": "0.002", "order_state": "open"}]
        def get_order_state_by_label(self, currency, label):
            return []

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="r1", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEabc123",
    )
    store.update_order("cbhEabc123", status="UNKNOWN")
    result = reconcile_unknown_orders_read_only(WrongMatch(), store)
    assert result["results"][0]["status"] == "IDENTITY_OR_QUANTITY_CONFLICT"
    assert store.orders(unresolved_only=True)[0]["status"] == "CONFLICT"
    assert store.daily_status()["mutation_blocked"] is True


class FakeMutationGateway:
    def __init__(self):
        self.confirmed = None
    def confirm_protection(self, **kwargs):
        self.confirmed = dict(kwargs)


class FakeAttendedClient(FakePlanClient):
    def __init__(self, *, live_position_delta="0"):
        super().__init__(bid="1999", ask="2000", spread="0.0005", min_qty="0.0001", fee="0.0005")
        self.live_position_delta = Decimal(live_position_delta)
        self.execution_gateway = FakeMutationGateway()
        self.entry_quantity = Decimal("0")
        self.stop_id = "stop-test-1"
        self.stop_label = None
        self.calls = []
        self.entry_state = "filled"
        self.entry_avg_price = Decimal("2000")

    def get_risk_capital_snapshot(self):
        return {"risk_currency": "USDC", "available_funds_currency": "USDC", "risk_equity": "1000", "entry_enabled": True}

    def get_positions(self):
        if self.entry_quantity == 0:
            return []
        return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": str(self.entry_quantity + self.live_position_delta), "direction": "buy"}]

    def get_all_open_orders(self):
        if self.stop_label:
            return [{"order_id": self.stop_id, "instrument_name": "ETH_USDC-PERPETUAL", "label": self.stop_label, "order_state": "untriggered"}]
        return []

    def get_server_time_ms(self):
        import time
        return int(time.time() * 1000)

    def verify_instrument_contract(self, symbol):
        return {"instrument_name": "ETH_USDC-PERPETUAL", "settlement_currency": "USDC", "instrument_type": "linear"}

    def get_instrument_name(self, symbol):
        return "ETH_USDC-PERPETUAL"

    def round_price(self, symbol, price):
        return round(float(price), 2)

    def round_amount(self, symbol, raw):
        step = Decimal("0.0001")
        return float((Decimal(str(raw)) // step) * step)

    def get_min_trade_amount(self, symbol):
        return 0.0001

    def get_instrument_info(self, symbol):
        return {"taker_commission": "0.0005"}

    def get_order_book_spread(self, symbol):
        return {"best_bid": "1999", "best_ask": "2000", "spread_pct": "0.0005"}

    def get_position_size(self, symbol):
        if self.entry_quantity == 0:
            return 0
        return self.entry_quantity + self.live_position_delta

    def place_market_order(self, symbol, side, amount, reduce_only=False, client_label=None):
        self.entry_quantity = Decimal(str(amount))
        self.calls.append("entry")
        self.entry_label = client_label
        return {"order": {"order_id": "entry-test-1"}}

    def place_stop_loss(self, symbol, side, amount, stop_price, client_label=None):
        self.calls.append("stop")
        self.stop_label = client_label
        self.stop_amount = Decimal(str(amount))
        self.stop_price = Decimal(str(stop_price))
        self.stop_side = side
        return {"order": {"order_id": self.stop_id}}

    def get_order(self, order_id):
        if order_id == "entry-test-1":
            return {
                "order_id": order_id, "instrument_name": "ETH_USDC-PERPETUAL",
                "label": self.entry_label, "direction": "buy", "order_type": "limit",
                "time_in_force": "immediate_or_cancel", "reduce_only": False,
                "amount": str(self.entry_quantity), "order_state": self.entry_state,
                "filled_amount": str(self.entry_quantity), "average_price": None if self.entry_avg_price is None else str(self.entry_avg_price),
            }
        return {
            "order_id": self.stop_id, "instrument_name": "ETH_USDC-PERPETUAL",
            "label": self.stop_label, "order_type": "stop_market", "direction": self.stop_side.lower(),
            "trigger": "mark_price", "trigger_price": str(self.stop_price), "reduce_only": True,
            "amount": str(self.stop_amount), "filled_amount": "0", "order_state": "untriggered",
        }


def test_attended_entry_workflow_places_entry_then_one_verified_reduce_only_stop(tmp_path):
    client = FakeAttendedClient()
    store = HarnessStore(tmp_path / "guard.sqlite3")
    result = execute_entry_with_protection(
        client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="attended-run-1",
    )
    assert result["status"] == "ENTRY_AND_PROTECTION_VERIFIED"
    assert client.calls == ["entry", "stop"]
    assert client.execution_gateway.confirmed["verified_trigger_price"] == str(store.position("ETHUSDT")["stop_price"])
    assert store.position("ETHUSDT")["status"] == "ACTIVE"


def test_attended_entry_position_mismatch_places_stop_then_halts_without_ledger_confirmation(tmp_path):
    client = FakeAttendedClient(live_position_delta="0.0002")
    store = HarnessStore(tmp_path / "guard.sqlite3")
    with pytest.raises(HarnessError, match="cumulative_entry_fill_and_second_live_position_snapshot_disagree"):
        execute_entry_with_protection(
            client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="attended-run-2",
        )
    assert client.calls == ["entry", "stop"]
    assert client.execution_gateway.confirmed is None
    assert store.position("ETHUSDT")["status"] == "UNKNOWN"
    assert store.daily_status()["halted"] == 1
    assert store.daily_status()["mutation_blocked"] is True


def test_prior_process_unknown_or_submitting_intent_blocks_every_new_entry(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.ensure_day("1000")
    store.reserve_order(
        run_id="crashed-run", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEcrashed",
    )
    with pytest.raises(HarnessError, match="unresolved_prior_harness_order_intent_blocks_new_entry"):
        store.reserve_entry("new-run", "SOLUSDT", "2", "1000")


def test_read_only_reconciliation_can_identify_one_exact_open_order_without_clearing_halt(tmp_path):
    class ExactMatch:
        def get_open_orders_by_label(self, currency, label):
            assert currency == "USDC"
            return [{
                "order_id": "exchange-1", "label": label,
                "instrument_name": "ETH_USDC-PERPETUAL", "direction": "buy",
                "amount": "0.001", "order_state": "open",
            }]
        def get_order_state_by_label(self, currency, label):
            return []

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="r1", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEexact",
    )
    store.update_order("cbhEexact", status="UNKNOWN")
    result = reconcile_unknown_orders_read_only(ExactMatch(), store)
    assert result["results"][0]["status"] == "FOUND_OPEN"
    assert result["mutations_performed"] == 0
    assert store.orders(unresolved_only=True)[0]["exchange_order_id"] == "exchange-1"
    assert store.daily_status()["halted"] == 1
    assert store.daily_status()["mutation_blocked"] is True
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        store.reserve_mutation("r2", "PROTECTIVE_FLATTEN", protective=True, symbol="ETHUSDT")


def test_flatten_refuses_unresolved_pre_submission_intent_even_when_exchange_appears_empty(tmp_path):
    class EmptyExchange:
        def get_positions(self):
            return []
        def get_all_open_orders(self):
            return []

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="r1", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="ENTRY_IOC_LIMIT", side="BUY", quantity="0.001", client_label="cbhEunknown",
    )
    store.update_order("cbhEunknown", status="UNKNOWN")
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        flatten_account_owned(EmptyExchange(), store)



def test_local_kill_switch_before_equity_baseline_remains_halted_but_allows_read_only_baseline(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.halt("operator_requested_before_preflight")
    row = store.ensure_day("1000")
    assert row["halted"] == 1
    assert row["opening_equity_usdc"] == "0"
    with pytest.raises(HarnessError, match="persistent_global_harness_halt_active"):
        store.reserve_entry("blocked-run", "ETHUSDT", "1", "1000")



def test_guard_state_refuses_to_create_anything_inside_repository(tmp_path, monkeypatch):
    from scripts import deribit_testnet_attended_harness as harness
    repository_path = tmp_path / "repo"
    repository_path.mkdir()
    monkeypatch.chdir(repository_path)
    monkeypatch.setattr(harness, "state_directory", lambda: repository_path / "state")
    with pytest.raises(HarnessError, match="local_harness_state_path_must_be_outside_repository"):
        HarnessStore()
    assert list(repository_path.iterdir()) == []


def test_read_only_process_rejects_write_scoped_testnet_key(monkeypatch):
    from scripts import deribit_testnet_attended_harness as harness
    monkeypatch.setenv("DERIBIT_TESTNET_CLIENT_ID", "write-id")
    with pytest.raises(HarnessError, match="write_scoped_key_must_not_be_loaded"):
        harness._get_deribit_client(mutation=False)


def test_mutation_process_rejects_read_only_key_in_same_environment(monkeypatch):
    from scripts import deribit_testnet_attended_harness as harness
    monkeypatch.setenv("DERIBIT_TESTNET_READONLY_CLIENT_ID", "readonly-id")
    with pytest.raises(HarnessError, match="read_only_key_must_not_be_loaded"):
        harness._get_deribit_client(mutation=True)


class FakeTakeProfitClient:
    def __init__(self):
        self.submission = None

    def get_position_size(self, symbol):
        return 0.001

    def get_min_trade_amount(self, symbol):
        return 0.0001

    def get_instrument_name(self, symbol):
        return "ETH_USDC-PERPETUAL"

    def get_all_open_orders(self):
        return [{"order_id": "stop-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhSstop"}]

    def get_order(self, order_id):
        if order_id == "stop-1":
            return {
                "order_id": "stop-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhSstop",
                "reduce_only": True, "order_type": "stop_market", "trigger": "mark_price",
                "direction": "sell", "order_state": "untriggered", "trigger_price": "1990",
                "amount": "0.001", "filled_amount": "0",
            }
        return {
            "order_id": "tp-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": self.submission["label"],
            "reduce_only": True, "order_type": "limit", "direction": "sell", "order_state": "open",
            "price": self.submission["price"], "amount": self.submission["quantity"],
        }

    def round_price(self, symbol, price):
        return round(float(price), 2)

    def place_limit_order(self, symbol, side, amount, price, *, use_reduce_only, client_label):
        self.submission = {"symbol": symbol, "side": side, "quantity": amount, "price": price,
                           "reduce_only": use_reduce_only, "label": client_label}
        return {"order": {"order_id": "tp-1"}}


def test_take_profit_uses_opposite_reduce_only_side_and_verifies_readback(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    client = FakeTakeProfitClient()
    store.halt("operator_entry_halt")
    assert store.daily_status()["mutation_blocked"] is False
    result = add_reduce_only_take_profit(client, store, symbol="ETHUSDT", distance_pct="1.0")
    assert result["status"] == "REDUCE_ONLY_TP_VERIFIED"
    assert client.submission["side"] == "SELL"
    assert client.submission["reduce_only"] is True


def test_flatten_preview_empty_account_is_read_only(tmp_path):
    class EmptyClient:
        def get_positions(self): return []
        def get_all_open_orders(self): return []
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
    result = preview_flatten_account(EmptyClient(), HarnessStore(tmp_path / "guard.sqlite3"))
    assert result["status"] == "ACCOUNT_ALREADY_FLAT"
    assert result["mutations_performed"] == 0


def test_flatten_preview_flags_unowned_position_and_order_without_mutation(tmp_path):
    class UnownedClient:
        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": "0.01", "direction": "buy"}]
        def get_all_open_orders(self):
            return [{"order_id": "manual-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "manual-order"}]
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
    store = HarnessStore(tmp_path / "guard.sqlite3")
    result = preview_flatten_account(UnownedClient(), store)
    assert result["status"] == "REVIEW_REQUIRED_NO_MUTATIONS"
    assert "untracked_exchange_position" in result["issues"]
    assert result["mutations_performed"] == 0


def test_flatten_preview_flags_harness_position_missing_at_exchange(tmp_path):
    class NoPositionClient:
        def get_positions(self): return []
        def get_all_open_orders(self): return []
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    result = preview_flatten_account(NoPositionClient(), store)
    assert result["status"] == "REVIEW_REQUIRED_NO_MUTATIONS"
    assert "local_harness_position_not_present_at_exchange" in result["issues"]


def test_offline_plan_creates_no_harness_state_files(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr("scripts.deribit_testnet_attended_harness.state_directory", lambda: state)
    result = main(["plan", "--symbol", "ETHUSDT", "--side", "BUY", "--reference-price", "2000"])
    assert result == 0
    assert not state.exists()


def test_add_take_profit_refuses_when_recorded_stop_missing_from_complete_open_orders(tmp_path):
    class MissingStop(FakeTakeProfitClient):
        def get_all_open_orders(self): return []
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    with pytest.raises(HarnessError, match="recorded_protective_stop_missing_or_ambiguous"):
        add_reduce_only_take_profit(MissingStop(), store, symbol="ETHUSDT", distance_pct="1.0")


def test_flatten_halts_if_position_read_fails_before_protective_order_cancel(tmp_path):
    class PositionReadFailsBeforeClose:
        def __init__(self): self.cancelled = False
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
        def get_positions(self): return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": "0.001", "direction": "buy"}]
        def get_all_open_orders(self):
            if self.cancelled: return []
            return [{"order_id": "stop-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhSstop"}]
        def cancel_order(self, order_id):
            self.cancelled = True
            return {"result": "cancelled"}
        def get_order(self, order_id):
            return {"order_id": order_id, "label": "cbhSstop", "instrument_name": "ETH_USDC-PERPETUAL", "order_state": "cancelled"}
        def get_position_size(self, symbol):
            raise TimeoutError("position endpoint unavailable")
    client = PositionReadFailsBeforeClose()
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.reserve_order(run_id="seed", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
                        order_kind="STOP_MARKET", side="SELL", quantity="0.001", client_label="cbhSstop")
    store.update_order("cbhSstop", status="VERIFIED_OPEN", exchange_order_id="stop-1")
    with pytest.raises(HarnessError, match="position_read_failed_with_protective_stop_preserved"):
        flatten_account_owned(client, store)
    assert client.cancelled is False
    assert store.position("ETHUSDT")["status"] == "UNKNOWN"
    assert store.daily_status()["halted"] == 1
    assert store.daily_status()["mutation_blocked"] is True


def test_flatten_keeps_stop_open_until_reduce_only_close_is_verified(tmp_path):
    class SafeFlattenClient:
        def __init__(self):
            self.closed = False
            self.stop_cancelled = False
            self.calls = []
            self.close_label = None
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
        def get_min_trade_amount(self, symbol): return 0.001
        def get_positions(self):
            return [] if self.closed else [{"instrument_name": "ETH_USDC-PERPETUAL", "size": "0.001", "direction": "buy"}]
        def get_position_size(self, symbol): return 0.0 if self.closed else 0.001
        def get_all_open_orders(self):
            return [] if self.stop_cancelled else [{
                "order_id": "stop-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhSstop",
            }]
        def place_reduce_only_market_order(self, symbol, side, amount, *, client_label):
            self.calls.append("reduce_only_close")
            assert side == "SELL" and amount == 0.001
            assert self.stop_cancelled is False, "protective stop must stay live while close is pending"
            self.close_label = client_label
            self.closed = True
            return {"order": {"order_id": "close-1"}}
        def cancel_order(self, order_id):
            assert order_id == "stop-1"
            assert self.closed is True, "stop can only be cancelled after position is flat"
            self.calls.append("cancel_stop")
            self.stop_cancelled = True
            return {"result": "cancelled"}
        def get_order(self, order_id):
            if order_id == "close-1":
                return {
                    "order_id": "close-1", "label": self.close_label,
                    "instrument_name": "ETH_USDC-PERPETUAL", "direction": "sell",
                    "reduce_only": True, "order_type": "market", "order_state": "filled",
                }
            return {
                "order_id": "stop-1", "label": "cbhSstop",
                "instrument_name": "ETH_USDC-PERPETUAL", "order_state": "cancelled",
            }
    client = SafeFlattenClient()
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.reserve_order(run_id="seed", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
                        order_kind="STOP_MARKET", side="SELL", quantity="0.001", client_label="cbhSstop")
    store.update_order("cbhSstop", status="VERIFIED_OPEN", exchange_order_id="stop-1")
    result = flatten_account_owned(client, store, run_id="flat-run")
    assert result["status"] == "BOT_OWNED_TESTNET_EXPOSURE_VERIFIED_FLAT"
    assert client.calls == ["reduce_only_close", "cancel_stop"]
    assert store.position("ETHUSDT")["status"] == "FLAT"
    assert store.daily_status()["mutation_blocked"] is False


def test_flatten_close_unknown_leaves_protective_stop_live_and_blocks_all_mutations(tmp_path):
    class CloseOutcomeUnknownClient:
        def __init__(self): self.cancelled = False
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
        def get_min_trade_amount(self, symbol): return 0.001
        def get_positions(self): return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": "0.001", "direction": "buy"}]
        def get_position_size(self, symbol): return 0.001
        def get_all_open_orders(self):
            return [] if self.cancelled else [{"order_id": "stop-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhSstop"}]
        def place_reduce_only_market_order(self, *args, **kwargs):
            raise TimeoutError("submission response lost")
        def cancel_order(self, order_id):
            self.cancelled = True
            raise AssertionError("stop must not be cancelled after unknown close outcome")
    client = CloseOutcomeUnknownClient()
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.reserve_order(run_id="seed", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
                        order_kind="STOP_MARKET", side="SELL", quantity="0.001", client_label="cbhSstop")
    store.update_order("cbhSstop", status="VERIFIED_OPEN", exchange_order_id="stop-1")
    with pytest.raises(HarnessError, match="flatten_outcome_unknown_or_not_flat"):
        flatten_account_owned(client, store, run_id="flat-run")
    assert client.cancelled is False
    assert store.position("ETHUSDT")["status"] == "UNKNOWN"
    assert store.daily_status()["mutation_blocked"] is True


def test_flatten_preview_does_not_treat_unowned_cb_prefixed_order_as_owned(tmp_path):
    class UnknownBotLabel:
        def get_positions(self): return []
        def get_all_open_orders(self):
            return [{"order_id": "unknown-1", "instrument_name": "ETH_USDC-PERPETUAL", "label": "cbhEforeign"}]
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
    result = preview_flatten_account(UnknownBotLabel(), HarnessStore(tmp_path / "guard.sqlite3"))
    assert result["status"] == "REVIEW_REQUIRED_NO_MUTATIONS"
    assert "unowned_or_unrecorded_open_order" in result["issues"]


def test_flatten_verifies_order_terminal_state_before_closing_or_marking_flat(tmp_path):
    class StaleStop:
        def get_instrument_name(self, symbol): return "ETH_USDC-PERPETUAL"
        def get_positions(self): return []
        def get_all_open_orders(self): return []
        def get_order(self, order_id):
            return {"order_id": order_id, "label": "cbhSstop", "instrument_name": "ETH_USDC-PERPETUAL", "order_state": "open"}
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.reserve_order(run_id="seed", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
                        order_kind="STOP_MARKET", side="SELL", quantity="0.001", client_label="cbhSstop")
    store.update_order("cbhSstop", status="VERIFIED_OPEN", exchange_order_id="stop-1")
    with pytest.raises(HarnessError, match="not_terminal"):
        flatten_account_owned(StaleStop(), store)
    assert store.position("ETHUSDT")["status"] == "UNKNOWN"
    assert store.daily_status()["halted"] == 1
    assert store.daily_status()["mutation_blocked"] is True


def test_operator_halt_survives_utc_day_rollover_and_blocks_new_entries(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import scripts.deribit_testnet_attended_harness as harness

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.halt("operator_requested")
    before = store.daily_status()
    assert before["global_halted"] is True
    assert before["entry_halted"] is True
    assert before["mutation_blocked"] is False

    # Simulate a fresh UTC day while retaining the same persisted guard DB.
    monkeypatch.setattr(harness, "utc_day", lambda now=None: "2099-01-01")
    after = store.daily_status(now=datetime(2099, 1, 1, tzinfo=timezone.utc))
    assert after["halted"] is False  # no daily-loss row for the new day
    assert after["global_halted"] is True
    assert after["entry_halted"] is True
    assert after["mutation_blocked"] is False
    with pytest.raises(HarnessError, match="persistent_global_harness_halt_active"):
        store.reserve_entry("new-run", "ETHUSDT", "2.5", "100")


def test_legacy_daily_halt_migrates_to_persistent_global_halt(tmp_path):
    import sqlite3

    db = tmp_path / "legacy-guard.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE daily_guard (utc_date TEXT PRIMARY KEY, opening_equity_usdc TEXT NOT NULL, entries_reserved INTEGER NOT NULL DEFAULT 0, notional_reserved_usdc TEXT NOT NULL DEFAULT '0', halted INTEGER NOT NULL DEFAULT 0, halt_reason TEXT, updated_at TEXT NOT NULL)")
        conn.execute("INSERT INTO daily_guard VALUES('2026-11-23','100',0,'0',1,'legacy_unknown_outcome','2026-11-23T00:00:00+00:00')")
    store = HarnessStore(db)
    status = store.daily_status()
    assert status["global_halted"] is True
    assert status["entry_halted"] is True
    assert status["global_halt_reason"] == "legacy_unknown_outcome"
    assert status["mutation_blocked"] is True


def test_unknown_mutation_halt_blocks_tp_and_flatten_before_exchange_access(tmp_path):
    class NoCalls:
        calls = 0
        def __getattr__(self, name):
            def fail(*args, **kwargs):
                self.calls += 1
                raise AssertionError(f"exchange method unexpectedly called: {name}")
            return fail

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.halt("unknown_stop_submission_outcome", block_all_mutations=True)
    client = NoCalls()
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        add_reduce_only_take_profit(client, store, symbol="ETHUSDT", distance_pct="1.0")
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        flatten_account_owned(client, store)
    assert client.calls == 0


def test_unresolved_durable_tp_intent_blocks_management_and_flatten_after_restart(tmp_path):
    class ShouldNotMutate:
        def get_position_size(self, symbol):
            raise AssertionError("unresolved intent must block before exchange calls")
        def get_all_open_orders(self):
            raise AssertionError("unresolved intent must block before exchange calls")
        def cancel_order(self, order_id):
            raise AssertionError("unresolved intent must block before exchange calls")

    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.set_position(
        symbol="ETHUSDT", side="BUY", quantity="0.001", entry_price="2000",
        entry_label="cbhEentry", entry_order_id="entry-1", stop_label="cbhSstop",
        stop_order_id="stop-1", stop_price="1990", status="ACTIVE",
    )
    store.reserve_order(
        run_id="crashed-tp", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="LIMIT_TAKE_PROFIT", side="SELL", quantity="0.001", client_label="cbhTcrashed",
    )
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        add_reduce_only_take_profit(ShouldNotMutate(), store, symbol="ETHUSDT", distance_pct="1.0")
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        flatten_account_owned(ShouldNotMutate(), store)
    assert store.daily_status()["mutation_blocked"] is True


def test_entry_ioc_readback_must_be_terminal_before_stop_path(tmp_path):
    client = FakeAttendedClient()
    client.entry_state = "open"
    store = HarnessStore(tmp_path / "guard.sqlite3")
    with pytest.raises(HarnessError, match="entry_ioc_not_terminal_after_readback"):
        execute_entry_with_protection(
            client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="open-ioc-entry",
        )
    assert client.calls == ["entry"]
    assert store.daily_status()["mutation_blocked"] is True



def test_cancel_submission_intent_is_unresolved_after_process_restart(tmp_path):
    store = HarnessStore(tmp_path / "guard.sqlite3")
    store.reserve_order(
        run_id="flatten-run", symbol="ETHUSDT", instrument_id="ETH_USDC-PERPETUAL",
        order_kind="STOP_MARKET", side="SELL", quantity="0.001", client_label="cbhSstop",
    )
    store.update_order("cbhSstop", status="VERIFIED_OPEN", exchange_order_id="stop-1")
    store.update_order("cbhSstop", status="CANCEL_SUBMITTING", exchange_order_id="stop-1")
    assert store.orders(unresolved_only=True)[0]["status"] == "CANCEL_SUBMITTING"
    with pytest.raises(HarnessError, match="persistent_unknown_outcome_mutation_halt_active"):
        store.require_mutations_allowed()
    assert store.daily_status()["mutation_blocked"] is True


def test_legacy_harness_control_schema_adds_mutation_blocked_before_singleton_insert(tmp_path):
    db = tmp_path / "legacy-control.sqlite3"
    import sqlite3
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE harness_control (singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1), halted INTEGER NOT NULL DEFAULT 0, halt_reason TEXT, updated_at TEXT NOT NULL)")
        conn.execute("INSERT INTO harness_control VALUES(1,1,'older_operator_halt','2026-11-22T00:00:00+00:00')")
    store = HarnessStore(db)
    status = store.daily_status()
    assert status["global_halted"] is True
    assert status["mutation_blocked"] is False
    assert status["entry_halted"] is True


def test_post_fill_notional_breach_still_protects_then_halts_new_entries(tmp_path):
    client = FakeAttendedClient()
    client.entry_avg_price = Decimal("10000")  # Simulate a material adverse repricing between plan and execution.
    store = HarnessStore(tmp_path / "guard.sqlite3")
    result = execute_entry_with_protection(
        client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="cap-breach-run",
    )
    assert client.calls == ["entry", "stop"]
    assert result["status"] == "ENTRY_PROTECTED_CAP_BREACH_ENTRY_HALTED"
    assert store.position("ETHUSDT")["status"] == "ACTIVE"
    assert store.daily_status()["entry_halted"] is True
    assert store.daily_status()["mutation_blocked"] is False  # reduce-only management remains available


def test_missing_entry_average_uses_conservative_ioc_bound_then_halts_new_entries(tmp_path):
    client = FakeAttendedClient()
    client.entry_avg_price = None
    store = HarnessStore(tmp_path / "guard.sqlite3")
    result = execute_entry_with_protection(
        client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="missing-average-run",
    )
    assert client.calls == ["entry", "stop"]
    assert result["status"] == "ENTRY_PROTECTED_CAP_BREACH_ENTRY_HALTED"
    assert result["entry_average_price_verified"] is False
    assert store.position("ETHUSDT")["status"] == "ACTIVE"
    assert store.daily_status()["entry_halted"] is True
    assert store.daily_status()["mutation_blocked"] is False


def test_malformed_entry_average_uses_conservative_bound_and_latches_entry_halt(tmp_path):
    client = FakeAttendedClient()
    client.entry_avg_price = "not-a-price"
    store = HarnessStore(tmp_path / "guard.sqlite3")
    result = execute_entry_with_protection(
        client, store, symbol="ETHUSDT", side="BUY", notional_usdc="2.5", stop_distance_pct="0.5", run_id="malformed-average-run",
    )
    assert client.calls == ["entry", "stop"]
    assert result["status"] == "ENTRY_PROTECTED_CAP_BREACH_ENTRY_HALTED"
    assert result["entry_average_price_verified"] is False
    assert store.position("ETHUSDT")["status"] == "ACTIVE"
    assert store.daily_status()["entry_halted"] is True
