import math

from scripts.f09_counterfactual_outcomes import attribute_by_gate, gate_for_row, run, simulate_trade

SPEC = {"exit_rule": {"initial_stop_atr_mult": 2.0, "breakeven_trigger_atr": 1.5, "trailing_stop_atr_mult": 2.5}}


def bar(o, h, l, c, t=0):
    return {"timestamp_ms": t, "open": o, "high": h, "low": l, "close": c}


def test_short_hits_initial_stop_is_minus_one_r_before_costs():
    r = simulate_trade(side="SELL", entry=100.0, atr=2.0, spec=SPEC, round_trip_cost_bps=0.0,
                       bars=[bar(100, 105, 99, 104)])
    assert r["reason"] == "STOP" and math.isclose(r["r"], -1.0, abs_tol=1e-9)


def test_gap_through_stop_fills_at_open_worse_than_stop():
    r = simulate_trade(side="BUY", entry=100.0, atr=2.0, spec=SPEC, round_trip_cost_bps=0.0,
                       bars=[bar(90, 91, 89, 90)])
    assert math.isclose(r["r"], -2.5, abs_tol=1e-9)


def test_winner_trails_and_exits_on_pullback_positive_r():
    bars = [bar(100, 106, 100, 105, 1), bar(105, 112, 104, 111, 2), bar(111, 111, 100, 101, 3)]
    r = simulate_trade(side="BUY", entry=100.0, atr=2.0, spec=SPEC, round_trip_cost_bps=0.0, bars=bars)
    assert r["reason"] == "STOP" and r["r"] > 1.0


def test_gate_attribution_and_end_to_end():
    row = dict(mainnet_close=85.0, donchian_high=110.0, donchian_low=90.0, price_vs_ema200=-0.1, btc_ema200=-0.2,
               funding_zscore_72h=-3.0, atr=2.0, decision="SKIP", reason_code="SKIP_FUNDING_CROWDED:|-3.00|>=2.50",
               instrument_name="ETH_USDC-PERPETUAL", bar_timestamp_ms=1000)
    assert gate_for_row(row, max_fz=2.5) == ("funding_crowded_SELL", "SELL")
    assert gate_for_row({**row, "decision": "SIGNAL_SELL"}, max_fz=2.5) is None
    candles = [dict(instrument_name="ETH_USDC-PERPETUAL", timestamp_ms=2000 + i * 14400000, open=o, high=h, low=l, close=c)
               for i, (o, h, l, c) in enumerate([(85, 85, 78, 79), (79, 80, 70, 71), (71, 80, 70, 79)])]
    out = run([row, row], candles, SPEC, max_fz=2.5, cost_bps=0.0)
    g = out["by_gate"]["funding_crowded_SELL"]
    assert out["trades_simulated"] == 1 and g["n"] == 1 and g["mean_r"] > 0
    assert attribute_by_gate([{"gate": "x", "r": float("nan")}]) == {}
