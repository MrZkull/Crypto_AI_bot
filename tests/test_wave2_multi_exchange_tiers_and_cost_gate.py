"""Wave 2A: Multi-exchange isolation, $20->$1,000+ adaptive tiers, cost-to-ATR% gate & derivatives regime."""
from __future__ import annotations

from decimal import Decimal

import pytest

from adaptive_capital_and_cost_gate import (
    evaluate_cost_to_atr_gate,
    evaluate_derivatives_regime_gate,
    filter_feasible_symbols_for_equity,
    rank_cross_sectional_candidates,
    select_equity_tier,
)
from deribit_execution_gateway import create_deribit_execution_gateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, InstrumentSpec, OrderState, RiskCapital
from venue_execution_protocol import (
    ExecutionGatewayProtocol,
    VENUE_FEE_PRESETS,
    make_venue_lease_key,
)


def test_equity_tier_progression_from_20_to_1000_plus():
    with pytest.raises(ValueError, match="minimum tradeable capital"):
        select_equity_tier("19.99")
    assert select_equity_tier("20").name == "T0_MICRO"
    assert select_equity_tier("99.99").name == "T0_MICRO"
    assert select_equity_tier("100").name == "T1_SMALL"
    assert select_equity_tier("500").name == "T2_GROWTH"
    assert select_equity_tier("1500").name == "T3_STANDARD"


def test_20_dollar_micro_account_feasibility_deribit_vs_binance_min_notional():
    deribit_sol = InstrumentSpec(
        exchange="DERIBIT", symbol="SOLUSDT", instrument_id="SOL_USDC-PERPETUAL",
        settlement_currency="USDC", quantity_unit="BASE", contract_value_base=Decimal("1"),
        qty_step=Decimal("0.001"), min_qty=Decimal("0.001"), max_qty=Decimal("50000"),
        tick_size=Decimal("0.01"), min_notional=Decimal("0"),
    )
    binance_sol = InstrumentSpec(
        exchange="BINANCE_USDM", symbol="SOLUSDT", instrument_id="SOLUSDT",
        settlement_currency="USDT", quantity_unit="BASE", contract_value_base=Decimal("1"),
        qty_step=Decimal("0.01"), min_qty=Decimal("0.01"), max_qty=Decimal("50000"),
        tick_size=Decimal("0.01"), min_notional=Decimal("20"),
    )
    cap_usdc = RiskCapital(Decimal("20"), "USDC", Decimal("20"), "segregated", "test")
    cap_usdt = RiskCapital(Decimal("20"), "USDT", Decimal("20"), "segregated", "test")

    res_deribit = filter_feasible_symbols_for_equity(
        cap_usdc, [deribit_sol],
        entry_prices={"SOLUSDT": "150"}, stop_distances={"SOLUSDT": "10"},
        fee_schedule=VENUE_FEE_PRESETS["DERIBIT"],
    )
    res_binance = filter_feasible_symbols_for_equity(
        cap_usdt, [binance_sol],
        entry_prices={"SOLUSDT": "150"}, stop_distances={"SOLUSDT": "10"},
        fee_schedule=VENUE_FEE_PRESETS["BINANCE_USDM"],
    )
    assert res_deribit[0]["feasible"] is True
    assert res_deribit[0]["tier"] == "T0_MICRO"
    assert res_binance[0]["feasible"] is False
    assert res_binance[0]["reason"] == "BELOW_MINIMUM_NOTIONAL"


def test_cost_to_atr_gate_blocks_low_atr_taker_drag_and_recommends_maker_or_skip():
    # Phase 2D Candidate median 15m ATR% was ~0.127% (0.00127) -> taker cost destroys edge
    blocked = evaluate_cost_to_atr_gate(
        atr_pct="0.00127", spread_pct="0.0004",
        fee_schedule=VENUE_FEE_PRESETS["DERIBIT"],
        entry_mode="taker", exit_mode="taker",
    )
    assert blocked.accepted is False
    assert blocked.reason == "COST_TO_ATR_EXCEEDED"
    assert blocked.recommended_execution == "SKIP_LOW_ATR_EDGE"

    # Higher 1h/4h ATR% (0.0080 = 80 bps) with maker entry passes comfortably
    passed = evaluate_cost_to_atr_gate(
        atr_pct="0.0080", spread_pct="0.0004",
        fee_schedule=VENUE_FEE_PRESETS["DERIBIT"],
        entry_mode="maker", exit_mode="taker",
    )
    assert passed.accepted is True
    assert passed.cost_to_atr_ratio <= Decimal("0.20")


def test_derivatives_regime_gate_vetoes_crowding_and_throttles_dvol_whipsaw():
    crowded = evaluate_derivatives_regime_gate(
        side="BUY", funding_rate_8h="0.0008", oi_change_pct_24h="0.09",
    )
    assert crowded.allowed is False
    assert "CROWDED_LONG_FUNDING_OI_VETO" in crowded.reasons

    whipsaw = evaluate_derivatives_regime_gate(
        side="BUY", dvol="90", realized_vol_ann_pct="55",
    )
    assert whipsaw.allowed is True
    assert whipsaw.risk_multiplier == Decimal("0.5")

    extreme_iv = evaluate_derivatives_regime_gate(
        side="SELL", dvol="120", realized_vol_ann_pct="50",
    )
    assert extreme_iv.allowed is False


def test_cross_sectional_ranking_prefers_high_confidence_low_cost_candidates():
    ranked = rank_cross_sectional_candidates([
        {"symbol": "ADAUSDT", "confidence": "60", "btc_rel_strength": "0.0", "cost_to_atr_ratio": "0.35"},
        {"symbol": "SOLUSDT", "confidence": "58", "btc_rel_strength": "0.8", "cost_to_atr_ratio": "0.08"},
        {"symbol": "ETHUSDT", "confidence": "61", "btc_rel_strength": "0.2", "cost_to_atr_ratio": "0.10"},
    ], top_k=2)
    assert [r["symbol"] for r in ranked] == ["SOLUSDT", "ETHUSDT"]


def test_multi_exchange_parallel_isolation_in_single_shared_ledger(tmp_path):
    ledger = ExecutionLedger(tmp_path / "multi_venue.sqlite3", require_writer_fence=True)
    try:
        f_deribit = ledger.acquire_fenced_run_lease(make_venue_lease_key("DERIBIT", "testnet", "acct-1"), "w-deribit")
        f_delta = ledger.acquire_fenced_run_lease(make_venue_lease_key("DELTA", "testnet", "acct-1"), "w-delta")
        f_binance = ledger.acquire_fenced_run_lease(make_venue_lease_key("BINANCE_USDM", "testnet", "acct-1"), "w-binance")
        assert all(f is not None for f in (f_deribit, f_delta, f_binance))

        # Same client_order_id across three different exchanges does not collide
        i1 = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="acct-1",
            client_order_id="sig-001", instrument_id="ETH_USDC-PERPETUAL",
            side="BUY", quantity="0.1", settlement_currency="USDC", writer_fence=f_deribit,
        )
        i2 = ledger.create_intent(
            exchange="DELTA", environment="testnet", account_id="acct-1",
            client_order_id="sig-001", instrument_id="ETHUSD",
            side="BUY", quantity="1", settlement_currency="USD", writer_fence=f_delta,
        )
        i3 = ledger.create_intent(
            exchange="BINANCE_USDM", environment="testnet", account_id="acct-1",
            client_order_id="sig-001", instrument_id="ETHUSDT",
            side="BUY", quantity="0.05", settlement_currency="USDT", writer_fence=f_binance,
        )
        assert len({i1["intent_id"], i2["intent_id"], i3["intent_id"]}) == 3

        gw = create_deribit_execution_gateway(
            ledger, CircuitBreaker(), account_id="acct-1", owner_id="w-deribit-gw",
            lease_key=make_venue_lease_key("DERIBIT", "testnet", "acct-2"), close_ledger=False,
        )
        assert isinstance(gw, ExecutionGatewayProtocol)
        gw.close()
    finally:
        ledger.close()
