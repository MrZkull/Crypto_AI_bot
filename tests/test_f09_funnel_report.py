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
