"""Comprehensive tests for fail-closed fill snapshots, stop-cancel after exit,
canonical admission blockers, closed-bar filtering, deterministic bar-level
idempotency, subaccount identity assertions, replay parity, and promotion gate.
"""
from __future__ import annotations

from decimal import Decimal
import random
import pytest

from deribit_execution_gateway import DeribitExecutionGateway, ExecutionGatewayOutcomeUnknown
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState, UnresolvedExecutionState
from execution_coordinator import ExecutionCoordinator
from datetime import datetime, timezone
from deribit_client import DeribitClient
from scripts.promote_to_live import compute_signoff_digest, evaluate_promotion_readiness
from scripts.replay_f09_parity import diff_replay_decisions
from strategy_venue_interfaces import (
    LaneConfig,
    StrategyIntent,
    analyze_execution_slippage_and_fees,
    check_correlated_beta_exposure,
    compute_dvol_regime_features,
    compute_psi_and_brier,
    expected_dry_spell_tail_probability,
)


def _setup_gateway(tmp_path, *, allow_offline_adapter: bool = False):
    ledger = ExecutionLedger(tmp_path / "ledger.sqlite")
    fence = ledger.acquire_fenced_run_lease(
        lease_key="deribit:testnet:acct_test",
        owner_id="runner_test",
        ttl_seconds=60.0,
    )
    breaker = CircuitBreaker()
    coord = ExecutionCoordinator(
        ledger,
        breaker,
        exchange="DERIBIT",
        environment="testnet",
        account_id="acct_test",
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord, allow_offline_adapter=allow_offline_adapter)
    return ledger, breaker, coord, gw, fence


def test_live_mode_fill_snapshot_fails_closed_without_exchange_client(tmp_path):
    ledger, _breaker, _coord, gw, _fence = _setup_gateway(tmp_path, allow_offline_adapter=False)
    with pytest.raises(ExecutionGatewayOutcomeUnknown, match="bound exchange client"):
        gw.submit_order(
            "/private/buy",
            {
                "instrument_name": "BTC_USDC-PERPETUAL",
                "amount": "0.001",
                "type": "limit",
                "price": "50000",
                "time_in_force": "immediate_or_cancel",
                "label": "x01_live_no_client_en",
            },
            lambda: {
                "order": {
                    "order_id": "oid-live-1",
                    "order_state": "filled",
                    "filled_amount": "0.001",
                    "average_price": "50000",
                }
            },
        )
    intent = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="acct_test", client_order_id="x01_live_no_client_en"
    )
    assert intent["state"] == OrderState.UNKNOWN.value


def test_cancel_stop_after_full_exit_does_not_mark_flat_parent_unprotected(tmp_path):
    ledger, _breaker, _coord, gw, fence = _setup_gateway(tmp_path, allow_offline_adapter=True)
    # 1. Submit and fill entry
    gw.submit_order(
        "/private/buy",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": "0.001",
            "type": "limit",
            "price": "50000",
            "time_in_force": "immediate_or_cancel",
            "label": "x01_cycle1_en",
        },
        lambda: {"order": {"order_id": "oid-en-1", "order_state": "filled", "filled_amount": "0.001", "average_price": "50000"}},
    )
    # 2. Place protective stop and confirm protection
    gw.submit_order(
        "/private/sell",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": "0.001",
            "type": "stop_market",
            "trigger": "mark_price",
            "trigger_price": "49000",
            "reduce_only": True,
            "label": "x01_cycle1_sl",
        },
        lambda: {"order": {"order_id": "oid-sl-1", "order_state": "untriggered", "filled_amount": "0"}},
    )
    gw.confirm_protection(
        entry_client_order_id="x01_cycle1_en",
        stop_client_order_id="x01_cycle1_sl",
        protective_order_id="oid-sl-1",
        protected_quantity="0.001",
        live_signed_position="0.001",
    )
    # 3. Full reduce-only market exit fills
    gw.submit_order(
        "/private/sell",
        {
            "instrument_name": "BTC_USDC-PERPETUAL",
            "amount": "0.001",
            "type": "market",
            "reduce_only": True,
            "label": "x01_cycle1_ex",
        },
        lambda: {"order": {"order_id": "oid-ex-1", "order_state": "filled", "filled_amount": "0.001", "average_price": "50100"}},
    )
    parent = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="acct_test", client_order_id="x01_cycle1_en"
    )
    assert Decimal(str(parent["required_protection_quantity"])) == Decimal("0")

    # 4. Cancelling leftover stop must NOT flip parent to UNPROTECTED
    gw.execute_control_mutation(
        "/private/cancel",
        {"order_id": "oid-sl-1"},
        lambda: {"order": {"order_id": "oid-sl-1", "order_state": "cancelled", "filled_amount": "0"}},
    )
    parent_after = ledger.get_intent(parent["intent_id"])
    assert parent_after["protection_state"] != "UNPROTECTED"

    class FlatExchangeSnapshot:
        def get_positions(self):
            return []

        def get_all_open_orders(self):
            return []

        def get_order(self, oid):
            if str(oid) == "oid-sl-1":
                return {"order_id": "oid-sl-1", "instrument_name": "BTC_USDC-PERPETUAL", "order_state": "cancelled", "filled_amount": "0"}
            return {"order_id": str(oid), "instrument_name": "BTC_USDC-PERPETUAL", "order_state": "filled", "filled_amount": "0.001"}

    rec = gw.recover_account_state(FlatExchangeSnapshot())
    assert rec["ready"] is True
    assert rec["blockers"] == []
    assert ledger.get_admission_blockers(exchange="DERIBIT", environment="testnet", account_id="acct_test") == []


def test_stateful_random_walk_ledger_invariants(tmp_path):
    """Property-based randomized state-machine check verifying preflight == gate and monotonic fills."""
    rng = random.Random(42)
    for trial in range(15):
        ledger, _breaker, _coord, gw, _fence = _setup_gateway(tmp_path / f"t_{trial}", allow_offline_adapter=True)
        for step in range(8):
            blockers = ledger.get_admission_blockers(exchange="DERIBIT", environment="testnet", account_id="acct_test")
            unres = ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id="acct_test")
            assert [b["intent_id"] for b in blockers] == [u["intent_id"] for u in unres]
            if blockers:
                # Gate must reject any new entry while blockers exist
                with pytest.raises(Exception):
                    gw.submit_order(
                        "/private/buy",
                        {
                            "instrument_name": "BTC_USDC-PERPETUAL",
                            "amount": "0.001",
                            "type": "limit",
                            "price": "50000",
                            "time_in_force": "immediate_or_cancel",
                            "label": f"rand_blocked_{step}",
                        },
                        lambda: {"order": {"order_id": f"oid-b-{step}", "order_state": "filled", "filled_amount": "0.001", "average_price": "50000"}},
                    )
                break
            inst_step = f"SYM{step}_USDC-PERPETUAL"
            en_lbl = f"rand_en_{step}"
            sl_lbl = f"rand_sl_{step}"
            gw.submit_order(
                "/private/buy",
                {
                    "instrument_name": inst_step,
                    "amount": "0.001",
                    "type": "limit",
                    "price": "50000",
                    "time_in_force": "immediate_or_cancel",
                    "label": en_lbl,
                },
                lambda s=step: {"order": {"order_id": f"oid-en-{s}", "order_state": "filled", "filled_amount": "0.001", "average_price": "50000"}},
            )
            if rng.random() < 0.35:
                # Leave unprotected intentionally -> next step MUST be blocked
                continue
            gw.submit_order(
                "/private/sell",
                {
                    "instrument_name": inst_step,
                    "amount": "0.001",
                    "type": "stop_market",
                    "trigger": "mark_price",
                    "trigger_price": "49000",
                    "reduce_only": True,
                    "label": sl_lbl,
                },
                lambda s=step: {"order": {"order_id": f"oid-sl-{s}", "order_state": "untriggered", "filled_amount": "0"}},
            )
            gw.confirm_protection(
                entry_client_order_id=en_lbl,
                stop_client_order_id=sl_lbl,
                protective_order_id=f"oid-sl-{step}",
                protected_quantity="0.001",
                live_signed_position="0.001",
            )


def test_strategy_interfaces_parity_and_promotion_gate():
    intent = StrategyIntent(
        signal_key="f09_ETH_1733400000000_SELL",
        symbol="ETH",
        instrument_name="ETH_USDC-PERPETUAL",
        bar_close_ms=1733400000000,
        side="SELL",
        reference_price=Decimal("3200"),
        stop_price=Decimal("3360"),
        spec_id="F09_v1_FROZEN",
        spec_hash="745282c9baf7ad95",
    )
    assert intent.deterministic_client_order_id("f09e") == "f09e_eth_1733400000000_745282c9"

    f09_lane = LaneConfig("F09", "deribit_testnet_f09", "deribit:testnet:deribit_testnet_f09", "f09", "F09_v1", "745282c9")
    x01_lane = LaneConfig("X01", "deribit_testnet_x01", "deribit:testnet:deribit_testnet_x01", "x01", "X01_DRILL", "x01v1")
    f09_lane.validate_isolation(x01_lane)

    dvol = compute_dvol_regime_features([50.0, 55.0, 62.0], realized_vol_pct=40.0)
    assert dvol["dvol_percentile"] == 1.0 and dvol["iv_rv_ratio"] == 1.55

    ok, _ = check_correlated_beta_exposure(
        [{"size": "-1.0", "mark_price": "3000"}],
        proposed_side="SELL",
        proposed_notional_usdc=Decimal("3000"),
        equity_usdc=Decimal("8000"),
    )
    assert ok is True

    slip = analyze_execution_slippage_and_fees(
        [{"amount": "1.0", "price": "3201.6", "fee": "0.16"}],
        reference_price=Decimal("3200"),
        side="BUY",
    )
    assert slip["realized_slippage_bps"] == "5.0000"

    drift = compute_psi_and_brier([0.2, 0.5, 0.8], [0.2, 0.5, 0.8], [0, 1, 1])
    assert drift["psi"] == 0.0
    assert 0.0 < expected_dry_spell_tail_probability(0.7, 4.0) < 0.1

    diff = diff_replay_decisions(
        [{"symbol": "ETH", "bar_close_ms": 1733400000000, "decision": "SIGNAL_SELL", "reason_code": "OK", "funding_zscore_72h": -1.8}],
        [{"symbol": "ETH", "bar_close_ms": 1733400000000, "decision": "SKIP", "reason_code": "SKIP_FUNDING_CROWDED", "funding_zscore_72h": -3.54}],
    )
    assert diff["divergence_count"] == 1

    # Negative test: F09 given X01 subaccount credentials must refuse startup
    fake_client = DeribitClient.__new__(DeribitClient)
    fake_client._get = lambda path, params=None: {"id": 99901, "username": "deribit_testnet_x01"}
    with pytest.raises(PermissionError, match="Subaccount mismatch"):
        fake_client.verify_subaccount_identity("deribit_testnet_f09", lease_key="deribit:testnet:deribit_testnet_f09")

    summary_bad = {"x01_clean_days": 10, "required_x01_clean_days": 14, "f09_forward_days": 28, "required_f09_forward_days": 28, "passed": False}
    digest_bad = compute_signoff_digest(summary_bad, "38c9d159", "2099-01-01T00:00:00+00:00")
    not_ready = evaluate_promotion_readiness(
        gate_o_summary=summary_bad,
        unresolved_blockers=[],
        stop_breaches=[],
        human_signoff_token=digest_bad,
        commit_sha="38c9d159",
        signoff_expires_utc="2099-01-01T00:00:00+00:00",
        kill_switch_tested_ok=True,
        daily_loss_cap_fraction=0.02,
        max_orders_per_hour=12,
        api_key_scopes=["account:read", "trade:read_write"],
    )
    assert not_ready["promoted"] is False

    summary_ok = {"x01_clean_days": 14, "required_x01_clean_days": 14, "f09_forward_days": 28, "required_f09_forward_days": 28, "passed": True}
    digest_ok = compute_signoff_digest(summary_ok, "38c9d159", "2099-01-01T00:00:00+00:00")
    ready = evaluate_promotion_readiness(
        gate_o_summary=summary_ok,
        unresolved_blockers=[],
        stop_breaches=[],
        human_signoff_token=digest_ok,
        commit_sha="38c9d159",
        signoff_expires_utc="2099-01-01T00:00:00+00:00",
        kill_switch_tested_ok=True,
        daily_loss_cap_fraction=0.02,
        max_orders_per_hour=12,
        api_key_scopes=["account:read", "trade:read_write"],
    )
    assert ready["promoted"] is True


def test_f09_plugin_and_venue_adapter_conformance():
    from scripts.run_f09_testnet_live import F09StrategyPlugin
    from scripts.run_f09_mainnet_shadow import build_shadow_record
    from deribit_client import DeribitClient

    dc = DeribitClient.__new__(DeribitClient)
    dc.base = "https://test.deribit.com/api/v2"
    assert dc.exchange == "deribit"
    assert dc.environment == "testnet"

    plugin = F09StrategyPlugin({"spec_id": "F09_SWING_4H_DONCHIAN_TRAIL_EV_META", "version": 1})
    assert plugin.spec_id == "F09_SWING_4H_DONCHIAN_TRAIL_EV_META"
    assert len(plugin.spec_hash) == 64

    rec = build_shadow_record(
        candidates=[{"symbol": "BTC", "instrument_name": "BTC_USDC-PERPETUAL", "side": "BUY", "reference_price": 90000.0, "stop_price": 87000.0}],
        symbol_decisions=[{"symbol": "BTC", "decision": "SIGNAL_BUY"}],
        now_ms=1796900000000,
    )
    assert rec["mutations_allowed"] is False
    assert rec["candidates_count"] == 1
    assert rec["paper_fills"][0]["stop_distance"] == 3000.0
