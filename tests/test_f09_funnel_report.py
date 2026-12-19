from scripts.f09_funnel_report import FOUR_H_MS, compute_funnel, cycle_coverage, infer_max_fz


def _r(**kw):
    base = dict(symbol="ETHUSDT", decision="SKIP", reason_code="", mainnet_close=100.0, donchian_high=110.0, donchian_low=90.0,
                price_vs_ema200=-0.1, btc_ema200=-0.2, atr=2.0, funding_zscore_72h=0.0)
    base.update(kw)
    return base


def test_funnel_attributes_each_loss_to_the_right_gate():
    rows = [
        _r(reason_code="SKIP_YOUNG_COIN:100.0d<180d"),
        _r(mainnet_close=95.0),
        _r(mainnet_close=85.0, price_vs_ema200=0.05),
        _r(mainnet_close=85.0, btc_ema200=0.3),
        _r(mainnet_close=85.0, funding_zscore_72h=-3.1, reason_code="SKIP_FUNDING_CROWDED:|-3.10|>=2.50"),
        _r(mainnet_close=85.0, decision="SIGNAL_SELL", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED"),
        _r(mainnet_close=115.0, price_vs_ema200=0.1, btc_ema200=-0.2),
    ]
    f = compute_funnel(rows)
    s, lost = f["stages"], f["lost_by_gate"]
    assert f["max_fz_used"] == 2.5
    assert s["eligible"] == 6 and s["raw_breakout"] == 5 and s["after_coin_ema"] == 4 and s["after_btc_regime"] == 2 and s["signals"] == 1
    assert lost == {"coin_ema200_SELL": 1, "btc_regime_SELL": 1, "funding_crowded_SELL": 1, "btc_regime_BUY": 1}
    assert f["logged_signals"] == 1


def test_closest_approach_and_threshold_inference():
    f = compute_funnel([_r(mainnet_close=108.0), _r(symbol="SOLUSDT", mainnet_close=95.0)], max_fz=2.0)
    assert f["closest_approach_atr"]["ETHUSDT"] == 1.0 and f["closest_approach_atr"]["SOLUSDT"] == 2.5
    assert infer_max_fz([_r(reason_code="SKIP_FUNDING_CROWDED:|3.0|>=2.00")]) == 2.0
    assert infer_max_fz([_r()]) is None


def test_cycle_coverage_flags_missed_bars():
    t0 = 1_700_000_000_000
    bars = [t0, t0 + FOUR_H_MS, t0 + 4 * FOUR_H_MS]
    c = cycle_coverage(bars, window_days=1)
    assert c["bars_evaluated"] == 3 and c["missed_bars_in_gaps"] == 2 and c["gaps"][0]["missed_bars"] == 2
    assert c["expected_in_observed_span"] == 5 and c["span_coverage_pct"] == 60.0


def test_funnel_dedup_and_post_signal_conversion():
    from scripts.f09_funnel_report import diagnose_post_signal_blockers

    t0 = 1_700_000_000_000
    # Two duplicate runs on the same (ETH_USDC-PERPETUAL, t0) plus one daily-risk blocked signal on SOL
    rows = [
        _r(cycle_id="c1", instrument_name="ETH_USDC-PERPETUAL", bar_timestamp_ms=t0,
           mainnet_close=85.0, decision="SIGNAL_SELL", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED", created_at_utc="2026-12-10T01:00:00Z"),
        _r(cycle_id="c2", instrument_name="ETH_USDC-PERPETUAL", bar_timestamp_ms=t0,
           mainnet_close=85.0, decision="SIGNAL_SELL", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED", created_at_utc="2026-12-10T02:00:00Z"),
        _r(cycle_id="c2", symbol="SOLUSDT", instrument_name="SOL_USDC-PERPETUAL", bar_timestamp_ms=t0,
           mainnet_close=120.0, price_vs_ema200=0.2, btc_ema200=0.3, decision="SKIP", reason_code="MISSED_ENTRY_WINDOW"),
    ]
    f = compute_funnel(rows)
    assert f["raw_rows"] == 3 and f["unique_rows"] == 2 and f["duplicate_rows_removed"] == 1
    assert f["stages"]["signals"] == 2 and f["logged_signals"] == 1

    cycles = {
        "c2": {
            "cycle_id": "c2",
            "status": "HALTED_DAILY_RISK",
            "executed_count": 0,
            "open_positions_count": 0,
            "payload_json": '{"daily_risk":{"blocked":true,"reason":"NO_MIDNIGHT_BASELINE"},"planned":[]}',
        }
    }
    post = diagnose_post_signal_blockers(rows[:1] if False else [rows[1], rows[2]], cycles)
    assert post["signals_total"] == 2
    assert post["signals_executed"] == 0
    assert post["conversion_rate_pct"] == 0.0
    assert post["blocker_histogram"]["DAILY_RISK_BLOCKED:NO_MIDNIGHT_BASELINE"] == 1
    assert post["blocker_histogram"]["MISSED_ENTRY_WINDOW"] == 1


def test_replay_blocked_signals_counterfactual():
    import pandas as pd
    from scripts.f09_funnel_report import replay_blocked_signals_counterfactual

    t0 = 1_700_000_000_000
    decs = [
        _r(symbol="ETHUSDT", bar_timestamp_ms=t0, mainnet_close=100.0, donchian_high=95.0, donchian_low=85.0, atr=2.0, decision="SIGNAL_BUY"),
    ]
    details = [{"symbol": "ETHUSDT", "bar_timestamp_ms": t0, "decision": "SIGNAL_BUY", "post_signal_blocker": "DAILY_RISK_BLOCKED"}]
    df = pd.DataFrame([
        {"timestamp_ms": t0 + 4 * 3600 * 1000, "open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0},
        {"timestamp_ms": t0 + 8 * 3600 * 1000, "open": 104.0, "high": 104.5, "low": 90.0, "close": 91.0},
    ])
    out = replay_blocked_signals_counterfactual(decs, details, bars_by_symbol={"ETHUSDT": df})
    assert len(out) == 1
    assert out[0]["side"] == "BUY"
    assert out[0]["cf_reason"] == "STOP"
    assert out[0]["counterfactual_r"] is not None


def test_dedup_works_without_created_at_utc_column():
    t0 = 1_700_000_000_000
    rows = [
        _r(decision_id=1, cycle_id="f09c_a", instrument_name="BTC_USDC-PERPETUAL", bar_timestamp_ms=t0, decision="SKIP", reason_code="SKIP_NO_BREAKOUT"),
        _r(decision_id=2, cycle_id="f09c_b", instrument_name="BTC_USDC-PERPETUAL", bar_timestamp_ms=t0, mainnet_close=115.0, decision="SIGNAL_BUY", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED"),
    ]
    from scripts.f09_funnel_report import deduplicate_decisions, diagnose_post_signal_blockers, measure_duplicate_disagreements
    ded = deduplicate_decisions(rows)
    assert len(ded) == 1 and ded[0]["decision_id"] == 1 and ded[0]["decision"] == "SKIP"
    dis = measure_duplicate_disagreements(rows)
    assert dis["duplicate_symbol_bars"] == 1 and dis["decision_disagreements"] == 1 and dis["disagreement_rate_pct"] == 100.0

    # Match real run_f09_testnet_live.py payload keys: planned_orders + daily_risk_guard
    sig_row = _r(cycle_id="c_live", symbol="NEARUSDT", instrument_name="NEAR_USDC-PERPETUAL", bar_timestamp_ms=t0, decision="SIGNAL_SELL", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED")
    sig_row2 = _r(cycle_id="c_dr", symbol="BTCUSDT", instrument_name="BTC_USDC-PERPETUAL", bar_timestamp_ms=t0 + FOUR_H_MS, decision="SIGNAL_SELL", reason_code="DONCHIAN_BREAKOUT_REGIME_ALIGNED")
    cycles = {
        "c_live": {
            "cycle_id": "c_live",
            "status": "COMPLETED",
            "executed_count": 0,
            "open_positions_count": 0,
            "payload_json": '{"allow_live_orders": true, "daily_risk_guard": {"enforced": true, "allowed": true}, "planned_orders": [{"symbol": "NEARUSDT", "admitted": false, "reasons": ["FINABSTAIN_CONTRADICTION:LOW_VOL"]}]}',
        },
        "c_dr": {
            "cycle_id": "c_dr",
            "status": "COMPLETED",
            "executed_count": 0,
            "open_positions_count": 0,
            "payload_json": '{"allow_live_orders": true, "daily_risk_guard": {"enforced": true, "allowed": false, "reason": "NO_BASELINE"}, "planned_orders": []}',
        },
    }
    post = diagnose_post_signal_blockers([sig_row, sig_row2], cycles)
    assert post["blocker_histogram"] == {
        "FINABSTAIN_CONTRADICTION:LOW_VOL": 1,
        "DAILY_RISK_BLOCKED:NO_BASELINE": 1,
    }
    assert post["signals_blocked_by_infra"] == 1

    # 5-day baseline streak verification & portfolio-capped cluster counterfactual summary
    from scripts.f09_funnel_report import verify_daily_risk_baseline_streak, summarize_counterfactual_clusters_and_portfolio_cap
    streak_cycles = {
        f"c{i}": {"payload_json": f'{{"daily_risk_guard": {{"utc_day": "2026-12-1{i}", "allowed": true, "baseline_source": "DAY_START_WINDOW"}}}}'}
        for i in range(5, 10)
    }
    st = verify_daily_risk_baseline_streak(streak_cycles, min_consecutive_days=5)
    assert st["trailing_clean_days"] == 5 and st["meets_criterion"] is True

    same_bar_outcomes = [
        {"bar_timestamp_ms": t0, "symbol": sym, "side": "SELL", "counterfactual_r": -1.0, "cf_bars_held": 4, "post_signal_blocker": "DAILY_RISK_BLOCKED:NO_BASELINE"}
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT")
    ] + [
        {"bar_timestamp_ms": t0, "symbol": "NEARUSDT", "side": "SELL", "counterfactual_r": -0.6, "cf_bars_held": 4, "post_signal_blocker": "MISSED_ENTRY_WINDOW"}
    ]
    csum = summarize_counterfactual_clusters_and_portfolio_cap(same_bar_outcomes)
    assert csum["n_clusters"] == 1
    assert csum["excluded_missed_entry_window"] == 1
    assert csum["portfolio_capped_n"] <= 4
    assert csum["portfolio_capped_total_r"] >= -4.0

    sig_win = _r(cycle_id="c_dr", symbol="NEARUSDT", instrument_name="NEAR_USDC-PERPETUAL", bar_timestamp_ms=t0 + 2 * FOUR_H_MS, decision="SKIP", reason_code="MISSED_ENTRY_WINDOW")
    post_win = diagnose_post_signal_blockers([sig_row2, sig_win], cycles)
    assert post_win["signals_blocked_by_infra"] == 1
    assert post_win["signals_missed_entry_window"] == 1


def test_f09_double_run_same_bar_blocked_by_gateway_idempotency(tmp_path):
    import pytest
    from exchange_reliability import CircuitBreaker, ExecutionLedger
    from deribit_execution_gateway import create_deribit_execution_gateway, DuplicateExecutionIntent

    calls = {"orders": 0}

    def _submit_fn():
        calls["orders"] += 1
        return {"order": {"order_id": "ord-1", "order_state": "filled", "filled_amount": 0.1, "average_price": 90000.0}}

    ledger = ExecutionLedger(str(tmp_path / "f09_idem.sqlite3"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger,
        CircuitBreaker(),
        account_id="deribit_testnet_f09",
        owner_id="run-1",
        lease_key="F09:DERIBIT:TESTNET",
        ttl_seconds=60.0,
    )
    label = "f09e_btcusdt_1797422400000_9916bc32"
    body = {
        "instrument_name": "BTC_USDC-PERPETUAL",
        "amount": "0.1",
        "type": "market",
        "label": label,
        "reduce_only": False,
    }
    gw.submit_order("/private/sell", body, _submit_fn)
    assert calls["orders"] == 1

    # Second overlapping run in the same 4H bar using the same deterministic client_order_id fails closed
    with pytest.raises(DuplicateExecutionIntent):
        gw.submit_order("/private/sell", body, _submit_fn)
    assert calls["orders"] == 1
    ledger.close()
