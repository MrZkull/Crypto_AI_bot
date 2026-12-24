"""Unit tests covering mentor-feedback hardening (A1-A4, B1-B5, Part C)."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
import random
import sqlite3
import threading
import time

import pandas as pd

import dashboard
from a01_llm_shadow import ModelSpec, evaluate_rolling_behavioral_drift, load_and_verify_a01_spec, run_behavioral_drift_canary
from scripts.archive_decision_inputs import verify_f09_decision_replay
from scripts.check_schema_parity import compute_schema_parity_diff
from scripts.f09_all_pairs_shadow import evaluate_all_pairs_frozen_f09
from scripts.f09_funnel_report import (
    compute_cron_delay_telemetry,
    compute_funding_crowding_diagnostics,
    compute_universe_covariates,
    replay_blocked_signals_counterfactual,
    summarize_execution_sizing_and_spread,
)
from scripts.f10_locked_skip_report import summarize_f10_locked_skips
from scripts.log_bar_close_spreads import append_weekly_spread_snapshot, compute_book_spread_and_depth_10bps

ROOT = Path(__file__).resolve().parent.parent


def test_a01_primary_arm_excludes_gemini_flash_and_model_tags():
    spec = load_and_verify_a01_spec()
    members = spec["primary_hypothesis_arm"]["members"]
    assert "gemini_flash" not in members
    assert members == ["gemini_flash_lite", "groq_gpt_oss"]

    tag_drift, note_drift = dashboard._a01_model_operational_tag("gemini_flash")
    assert tag_drift == "MODEL_DRIFT_OBSERVED"
    assert "gemini-3.6-flash" in note_drift
    for key in ("openrouter_nemotron_free", "openrouter_glm_free", "openrouter_gemma_free"):
        tag, _ = dashboard._a01_model_operational_tag(key)
        assert tag == "EXPLORATORY_DEGRADED"
    assert dashboard._a01_model_operational_tag("gemini_flash_lite")[0] == "PRIMARY_ARM"
    assert dashboard._a01_model_operational_tag("groq_gpt_oss")[0] == "PRIMARY_ARM"


def test_a01_strict_pre_interim_blinding_hides_rows_and_cards(monkeypatch):
    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    assert "Strict Pre-Interim Blinding Active" in html
    assert "if (rep.efficacy_blinded)" in html
    assert "setInterval(() => {\n  if (!document.hidden) refreshAll();\n}, 300000);" in html
    assert "setInterval(refreshAll, 25000);" not in html

    assert dashboard._NEON_READ_CACHE_TTL_SEC >= 60
    dash_src = (ROOT / "dashboard.py").read_text(encoding="utf-8")
    assert "FROM order_intents" in dash_src
    assert "execution_exit_links" in dash_src
    assert "ORDER_INTENTS_EXIT_LINKS" in dash_src

    # Mock isolated A01 payload pre-interim and verify open/history routes expose ZERO trade rows
    monkeypatch.setattr(
        dashboard,
        "_query_a01_readonly",
        lambda: {
            "ok": True,
            "efficacy_blinded": True,
            "effective_clusters": 4,
            "open_evals_count": 18,
            "resolved_evals_count": 54,
            "open_shadow_trades": [],
            "resolved_history": [],
            "decisions": [],
            "model_stats": [{"model_key": "groq_gpt_oss", "parse_failure_pct": 0.0}],
        },
    )
    client = dashboard.app.test_client()
    r_open = client.get("/api/trades/open?lane=A01_SHADOW")
    r_hist = client.get("/api/trades/history?lane=A01_SHADOW")
    if r_open.status_code == 200:
        assert r_open.get_json() == []
    if r_hist.status_code == 200:
        assert r_hist.get_json() == []


def test_a2_realized_pnl_join_open_closed_partial_fees_funding():
    # 1. Open SELL position: short 10 @ 100, no exits, live mark 95, entry fee 0.50, funding +0.20
    # Exchange figure = 10*(100-95) - 0.50 + 0.20 = +49.70
    open_rec = dashboard._compute_live_intent_pnl_record(
        {
            "side": "SELL",
            "filled_quantity": "10",
            "average_fill_price": "100.0",
            "protection_state": "PROTECTED",
            "payload_json": json.dumps({"fee_usdc": 0.50, "funding_usdc": 0.20}),
        },
        [],
        live_price=95.0,
    )
    assert open_rec["closed"] is False
    assert open_rec["remaining_qty"] == 10.0
    assert open_rec["net_unrealized_pnl_usdc"] == 49.70

    # 2. Closed BUY position via 2 partial exits:
    # Entry: BUY 10 @ 100 (fee 0.70, funding -0.30)
    # Exit 1: 4 @ 110 (fee 0.30) -> gross = +40
    # Exit 2: 6 @ 105 (fee 0.45, funding +0.10) -> gross = +30
    # Weighted exit = (4*110 + 6*105)/10 = 107.0; gross = 70.0; fees = 1.45; funding = -0.20; net = 70 - 1.45 - 0.20 = 68.35
    closed_partial = dashboard._compute_live_intent_pnl_record(
        {
            "side": "BUY",
            "filled_quantity": "10",
            "average_fill_price": "100.0",
            "protection_state": "FLAT_VERIFIED",
            "payload_json": json.dumps({"fee_usdc": 0.70, "funding_usdc": -0.30}),
        },
        [
            {
                "applied_filled_quantity": "4",
                "exit_average_fill_price": "110.0",
                "exit_payload_json": json.dumps({"fee_usdc": 0.30}),
                "exit_updated_at": 1000.0,
            },
            {
                "applied_filled_quantity": "6",
                "exit_average_fill_price": "105.0",
                "exit_payload_json": json.dumps({"fee_usdc": 0.45, "funding_usdc": 0.10}),
                "exit_updated_at": 2000.0,
            },
        ],
    )
    assert closed_partial["closed"] is True
    assert closed_partial["avg_exit_price"] == 107.0
    assert closed_partial["realized_gross_pnl_usdc"] == 70.0
    assert closed_partial["fees_usdc"] == 1.45
    assert closed_partial["funding_usdc"] == -0.2
    assert closed_partial["net_realized_pnl_usdc"] == 68.35
    assert closed_partial["exit_fills_count"] == 2
    assert closed_partial["latest_exit_ts"] == 2000.0


def test_a4_singleflight_cache_prevents_concurrent_db_stampede():
    calls = 0
    lock = threading.Lock()

    def slow_loader():
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.05)
        return {"ok": True, "n": calls}

    key = f"test_singleflight_{time.time()}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: dashboard._singleflight_cached(key, 60.0, slow_loader), range(6)))
    assert calls == 1
    assert all(r == {"ok": True, "n": 1} for r in results)


def test_b2_behavioral_drift_canary_separates_alias_from_material_drift():
    sp = ModelSpec("gemini_flash_lite", "gemini", "gemini-3.5-flash-lite", "google_gemini", "GEMINI_API_KEY", False)
    acts_base = ["PASS", "PASS", "VETO", "VETO", "HALF"]
    idx_map = {"i": 0}

    def stable_caller(_sp, _pkt):
        act = acts_base[idx_map["i"] % 5]
        idx_map["i"] += 1
        return {"action": act, "p_win": 0.55 if act == "PASS" else 0.35, "returned_model": "gemini-3.5-flash-lite-002", "parse_failed": False}

    rep_alias = run_behavioral_drift_canary(
        [sp],
        baseline_returned_models={"gemini_flash_lite": "gemini-3.5-flash-lite"},
        baseline_actions={"gemini_flash_lite": acts_base},
        caller=stable_caller,
    )
    assert rep_alias["material_behavioral_drift"] is False
    assert len(rep_alias["alias_changes"]) == 1

    def broken_caller(_sp, _pkt):
        return {"action": "PASS", "p_win": 0.5, "returned_model": "gemini-3.5-flash-lite", "parse_failed": True}

    rep_mat = run_behavioral_drift_canary(
        [sp],
        baseline_actions={"gemini_flash_lite": acts_base},
        prior_daily_history={"gemini_flash_lite": [{"agreement_rate": 0.4, "parse_failure_rate": 0.0}] * 2},
        caller=broken_caller,
    )
    assert rep_mat["material_behavioral_drift"] is True
    assert rep_mat["models"]["gemini_flash_lite"]["agreement_rate"] < 0.80

    # Rolling check: 1 bad day in 7 (<3 days) must NOT trigger material drift; 3 bad days MUST trigger
    single_blip = evaluate_rolling_behavioral_drift([{"agreement_rate": 0.6, "parse_failure_rate": 0.0}])
    assert single_blip["material_behavioral_drift"] is False
    three_bad = evaluate_rolling_behavioral_drift([{"agreement_rate": 0.6, "parse_failure_rate": 0.0}] * 3)
    assert three_bad["material_behavioral_drift"] is True


def test_b3_cron_delay_telemetry_flags_p90_over_10m():
    bar_ms = 1797912000000
    bar_close_s = (bar_ms + 14_400_000) / 1000.0
    from datetime import datetime, timezone

    cycles = {}
    for i, dm in enumerate((1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 14.5)):
        cycles[f"c{i}"] = {
            "bar_timestamp_ms": bar_ms,
            "created_at_utc": datetime.fromtimestamp(bar_close_s + dm * 60.0, tz=timezone.utc),
        }
    rep = compute_cron_delay_telemetry(cycles)
    assert rep["n"] == 10
    assert rep["p90_delay_min"] == 9.0 or rep["p90_delay_min"] > 8.5
    cycles["c9"]["created_at_utc"] = datetime.fromtimestamp(bar_close_s + 22.0 * 60.0, tz=timezone.utc)
    cycles["c8"]["created_at_utc"] = datetime.fromtimestamp(bar_close_s + 15.0 * 60.0, tz=timezone.utc)
    rep_hi = compute_cron_delay_telemetry(cycles)
    assert rep_hi["p90_delay_min"] > 10.0
    assert rep_hi["p90_alert_gt_10m"] is True


def test_b4_counterfactual_uses_next_bar_open():
    # Entry at bar[0].open (104.0) instead of signal bar close (101.0)
    bts = 1700000000000
    df = pd.DataFrame([
        {"timestamp_ms": bts, "open": 99.0, "high": 102.0, "low": 98.0, "close": 101.0},
        {"timestamp_ms": bts + 14_400_000, "open": 104.0, "high": 108.0, "low": 103.0, "close": 107.0},
        {"timestamp_ms": bts + 2 * 14_400_000, "open": 107.0, "high": 107.5, "low": 95.0, "close": 96.0},
    ])
    decs = [{"symbol": "TESTUSDT", "bar_timestamp_ms": bts, "mainnet_close": 101.0, "donchian_high": 100.0, "donchian_low": 90.0, "atr": 2.0, "decision": "SIGNAL_BUY"}]
    sigs = [{"symbol": "TESTUSDT", "bar_timestamp_ms": bts, "decision": "SIGNAL_BUY", "reason_code": "DONCHIAN_BREAKOUT_REGIME_ALIGNED", "post_signal_blocker": "DAILY_RISK_BLOCKED:DAY_START"}]
    out = replay_blocked_signals_counterfactual(decs, sigs, bars_by_symbol={"TESTUSDT": df}, round_trip_cost_bps=21.0)
    assert len(out) == 1
    assert out[0]["entry_assumption"] == "NEXT_BAR_OPEN"
    assert out[0]["entry_ref"] == 104.0
    assert out[0]["signal_bar_close"] == 101.0


def test_funding_crowding_sign_split_and_base_rate():
    rows = [
        {"symbol": "A", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 3.5, "reason_code": "SKIP_FUNDING_CROWDED"},
        {"symbol": "B", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": -3.1, "reason_code": "SKIP_FUNDING_CROWDED"},
        {"symbol": "C", "bar_timestamp_ms": 1000, "mainnet_close": 98, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 0.4, "reason_code": "SKIP_NO_BREAKOUT"},
        {"symbol": "YOUNG", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 4.0, "reason_code": "SKIP_YOUNG_COIN:100d<180d"},
    ]
    diag = compute_funding_crowding_diagnostics(rows, max_fz=2.2)
    assert diag["min_clusters_per_bucket_required"] == 40
    assert diag["sufficient_for_inference"] is False
    assert diag["eligible_rows_with_funding"] == 3
    assert diag["extreme_abs_fz_rows"] == 2
    assert diag["base_rate_extreme_pct"] == 66.67
    assert diag["blocked_breakouts_effective_clusters"] == 1
    assert diag["crowd_with_trade"]["count"] == 1
    assert diag["crowd_against_trade"]["count"] == 1


def test_universe_covariates_sizing_spread_depth_and_all_pairs():
    rows = [
        {"symbol": "BTCUSDT", "bar_timestamp_ms": 1000, "coin_age_days": 900, "liq_rank": 1, "reason_code": "SKIP_NO_BREAKOUT"},
        {"symbol": "NEWUSDT", "bar_timestamp_ms": 1000, "coin_age_days": 100, "liq_rank": 5, "reason_code": "SKIP_YOUNG_COIN:100d<180d"},
        {"symbol": "ALTUSDT", "bar_timestamp_ms": 1000, "coin_age_days": 200, "liq_rank": 12, "reason_code": "SKIP_OUTSIDE_TOP_10:rank=12"},
    ]
    cov = compute_universe_covariates(rows)
    assert cov["eligible_universe_size"] == 1
    assert cov["mature_pairs_count"] == 2
    assert cov["young_in_top10_count"] == 1
    assert len(cov["eligible_symbols_hash"]) == 64

    cycles = {
        "c1": {
            "risk_equity_usdc": 8031.06,
            "payload_json": json.dumps({
                "risk_equity_usdc": 8031.06,
                "planned_orders": [{"symbol": "ETHUSDT", "admitted": False, "reasons": ["HEAT_CAP_6PCT"]}],
                "executed_entries": [
                    {
                        "symbol": "NEARUSDT",
                        "tier_name": "T0_MICRO",
                        "side": "SELL",
                        "quantity": "40.1",
                        "entry_price": 2.0875,
                        "average_fill_price": 2.08608213,
                        "stop_price": 2.2107,
                        "spread_bps": 34.917,
                    }
                ],
            }),
        }
    }
    sz = summarize_execution_sizing_and_spread(cycles)
    assert sz["heat_cap_binding_count"] == 1
    ent = sz["entries"][0]
    assert abs(ent["actual_risk_usdc"] - 4.9972) < 0.01
    assert ent["tier_cap_implied_risk_usdc"] == 5.0
    assert ent["estimated_total_cost_bps"] == 41.917
    assert ent["realized_slippage_r"] is not None

    bk = compute_book_spread_and_depth_10bps({
        "best_bid_price": 99.95,
        "best_ask_price": 100.05,
        "bids": [[99.95, 10], [99.80, 50]],
        "asks": [[100.05, 12], [100.25, 50]],
    })
    assert bk["spread_bps"] == 10.0
    assert bk["depth_10bps_usdc"] == round(99.95 * 10 + 100.05 * 12, 2)

    ap = evaluate_all_pairs_frozen_f09([
        {"symbol": "DOGEUSDT", "instrument_name": "DOGE_USDC-PERPETUAL", "bar_timestamp_ms": 1000, "coin_age_days": 500, "mainnet_close": 0.25, "donchian_high": 0.20, "donchian_low": 0.15, "price_vs_ema200": 0.02, "btc_ema200": 100.0, "funding_zscore_72h": 0.5, "reason_code": "TESTNET_UNAVAILABLE"},
        {"symbol": "YOUNGUSDT", "instrument_name": "YOUNG_USDC-PERPETUAL", "bar_timestamp_ms": 1000, "coin_age_days": 90, "mainnet_close": 1.5, "donchian_high": 1.0, "donchian_low": 0.5, "price_vs_ema200": 0.1, "btc_ema200": 100.0},
    ])
    assert ap["all_mature_signals"] == 1
    assert ap["testnet_locked_extra_signals"] == 1
    assert ap["counts_toward_f09_strategy"] is False
    assert ap["target_table"] == "f09_all_pairs_shadow_decisions"


def test_pnl_join_randomized_property_invariants():
    rng = random.Random(20261223)
    for _ in range(50):
        side = rng.choice(["BUY", "SELL"])
        entry_px = round(rng.uniform(0.5, 5000.0), 4)
        n_exits = rng.randint(1, 4)
        parts = [round(rng.uniform(0.1, 10.0), 4) for _ in range(n_exits)]
        total_qty = round(sum(parts), 4)
        e_fee = round(rng.uniform(0.0, 2.0), 4)
        e_fund = round(rng.uniform(-1.5, 1.5), 4)
        exits = []
        expected_gross = 0.0
        expected_fee = e_fee
        expected_fund = e_fund
        for q in parts:
            x_px = round(entry_px * rng.uniform(0.85, 1.15), 4)
            x_fee = round(rng.uniform(0.0, 1.0), 4)
            x_fund = round(rng.uniform(-0.5, 0.5), 4)
            expected_gross += q * ((x_px - entry_px) if side == "BUY" else (entry_px - x_px))
            expected_fee += x_fee
            expected_fund += x_fund
            exits.append({
                "applied_filled_quantity": str(q),
                "exit_average_fill_price": str(x_px),
                "exit_payload_json": json.dumps({"fee_usdc": x_fee, "funding_usdc": x_fund}),
            })
        rec = dashboard._compute_live_intent_pnl_record(
            {
                "side": side,
                "filled_quantity": str(total_qty),
                "average_fill_price": str(entry_px),
                "protection_state": "FLAT_VERIFIED",
                "payload_json": json.dumps({"fee_usdc": e_fee, "funding_usdc": e_fund}),
            },
            exits,
        )
        assert rec["closed"] is True
        assert abs(rec["net_realized_pnl_usdc"] - (expected_gross - expected_fee + expected_fund)) < 1e-4


def test_deadman_spread_gap_and_input_replay(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    import gzip

    now_iso = datetime.now(timezone.utc).isoformat()
    dashboard._cache.clear()
    dashboard._cache_ts.clear()
    monkeypatch.setattr(dashboard, "_query_all_lanes_readonly", lambda: {
        "lanes": {
            "F09_LIVE_TESTNET": {"freshness_utc": now_iso},
            "F10_LIVE_TESTNET": {"freshness_utc": now_iso},
            "X01_PLUMBING_MONITOR": {"freshness_utc": now_iso},
        }
    })
    monkeypatch.setattr(dashboard, "_query_a01_readonly", lambda: {"cycles": [{"created_at": now_iso}]})
    client = dashboard.app.test_client()
    r_ok = client.get("/api/deadman")
    assert r_ok.status_code == 200
    assert r_ok.get_json()["ok"] is True

    # Stale F09 -> 503
    dashboard._cache.clear()
    dashboard._cache_ts.clear()
    monkeypatch.setattr(dashboard, "_query_all_lanes_readonly", lambda: {
        "lanes": {
            "F09_LIVE_TESTNET": {"freshness_utc": "2020-01-01T00:00:00+00:00"},
            "F10_LIVE_TESTNET": {"freshness_utc": now_iso},
            "X01_PLUMBING_MONITOR": {"freshness_utc": now_iso},
        }
    })
    r_bad = client.get("/api/deadman")
    assert r_bad.status_code == 503
    assert r_bad.get_json()["lanes"]["f09"]["stale"] is True

    # B5 queue-to-capture gap logging
    p = append_weekly_spread_snapshot(
        [{"instrument_name": "BTC_USDC-PERPETUAL"}],
        archive_dir=tmp_path,
        captured_at=datetime(2026, 12, 23, 8, 5, 30, tzinfo=timezone.utc),
        trigger_queued_at_utc="2026-12-23T08:05:00+00:00",
    )
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        snap = json.load(fh)[-1]
    assert snap["queue_to_capture_gap_sec"] == 30.0
    assert snap["capture_vs_bar_close_delay_sec"] == 330.0

    # Input replay determinism check
    inp = [{"symbol": "BTCUSDT", "bar_timestamp_ms": 1000, "coin_age_days": 500, "liq_rank": 1, "volume": 10.0, "mainnet_close": 105.0, "donchian_high": 100.0, "donchian_low": 90.0, "price_vs_ema200": 2.0, "btc_ema200": 2.0, "funding_zscore_72h": 0.1}]
    ok_rep = verify_f09_decision_replay(inp, [{"symbol": "BTCUSDT", "bar_timestamp_ms": 1000, "decision": "SIGNAL_BUY", "reason_code": "DONCHIAN_BREAKOUT_REGIME_ALIGNED"}])
    assert ok_rep["ok"] is True
    bad_rep = verify_f09_decision_replay(inp, [{"symbol": "BTCUSDT", "bar_timestamp_ms": 1000, "decision": "SKIP", "reason_code": "SKIP_NO_BREAKOUT"}])
    assert bad_rep["ok"] is False
    assert bad_rep["mismatches_count"] == 1


def test_f10_locked_skip_summary_and_schema_parity():
    rep = summarize_f10_locked_skips(
        [{"variant_id": "v1", "symbol": "SUIUSDT", "day_bar_ms": 100, "action": "SKIP", "reason_code": "TESTNET_UNAVAILABLE"}],
        [{"variant_id": "v1", "symbol": "SUIUSDT", "entry_day_ms": 100, "weighted_r": 1.25}],
    )
    assert rep["shadow_vs_testnet_locked_skips"] == 1
    assert rep["locked_skip_counterfactual_r"] == 1.25
    assert rep["locked_skip_variant_split"] == {"v1": 1}

    drift = compute_schema_parity_diff(
        {"order_intents": {"intent_id"}},
        {"order_intents": ("intent_id", "filled_quantity"), "f09_decision_audit": ("cycle_id",)},
    )
    assert drift["ok"] is False
    assert drift["status"] == "SCHEMA_DRIFT"
    assert drift["missing_tables"] == ["f09_decision_audit"]
    assert drift["missing_columns"] == {"order_intents": ["filled_quantity"]}


def test_b5_spread_script_entrypoint_and_x01_migration_016():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "log_bar_close_spreads.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "B5 Decision-Time Spread" in proc.stdout

    from scripts.check_schema_parity import EXPECTED_SCHEMA_BY_LANE

    assert "x01_exercise_runs" in EXPECTED_SCHEMA_BY_LANE["x01_extra"]
    assert (ROOT / "migrations" / "016_x01_exercise_runs.sql").is_file()

    sql_011 = (ROOT / "migrations" / "011_daily_risk_tables.sql").read_text(encoding="utf-8")
    for tbl in ("account_risk_snapshots", "daily_risk_halts", "risk_capture_leases"):
        for col in EXPECTED_SCHEMA_BY_LANE["core"][tbl]:
            assert col in sql_011, f"{col} missing from 011_daily_risk_tables.sql for {tbl}"
    sql_016 = (ROOT / "migrations" / "016_x01_exercise_runs.sql").read_text(encoding="utf-8")
    for col in EXPECTED_SCHEMA_BY_LANE["x01_extra"]["x01_exercise_runs"]:
        assert col in sql_016, f"{col} missing from 016_x01_exercise_runs.sql"


def test_eye_sys_import_lifecycle_and_dashboard_fixes(monkeypatch):
    import sys as _sys
    import scripts.ai_system_eye as eye

    assert hasattr(eye, "sys") and eye.sys is _sys
    t1 = eye.reconcile_issue_lifecycle(
        {},
        [{"issue_key": "workflow_failure:X01", "severity": "WARN", "category": "PIPELINES", "message": "run #1"}],
        "2026-12-10T03:22:00+00:00",
    )
    t2 = eye.reconcile_issue_lifecycle(t1, [], "2026-12-11T00:00:00+00:00")
    assert t2["workflow_failure:X01"]["status"] == "RESOLVED"
    assert t2["workflow_failure:X01"]["last_resolved_at_utc"] == "2026-12-11T00:00:00+00:00"
    t3 = eye.reconcile_issue_lifecycle(
        t2,
        [{"issue_key": "workflow_failure:X01", "severity": "WARN", "category": "PIPELINES", "message": "run #828"}],
        "2026-12-23T20:00:00+00:00",
    )
    assert t3["workflow_failure:X01"]["incident_started_at_utc"] == "2026-12-23T20:00:00+00:00"
    assert t3["workflow_failure:X01"]["first_seen_utc"] == "2026-12-10T03:22:00+00:00"

    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    assert "watchtower: 'AI Watchtower'" in html
    assert html.count('id="mT7"') == 1
    assert ".fbtn.fbtn-lane-all.active" in html
    assert "isIssueHistoricalForRun" in html

    monkeypatch.setattr(dashboard, "_fetch_f10_live_prices", lambda syms: {"BTCUSDT": 90000.0})
    with dashboard.app.test_request_context("/api/quotes/live?symbols=BTCUSDT"):
        resp = dashboard.api_live_quotes()
        assert resp.status_code == 200
        assert resp.get_json()["prices"]["BTCUSDT"] == 90000.0

    # Verify history endpoint uses cache and merges F09 + LEGACY when lane=ALL
    monkeypatch.setattr(dashboard, "_cached_lanes_overview", lambda force=False: {
        "ok": True,
        "lanes": {
            "F09_LIVE_TESTNET": {"history": [{"symbol": "NEARUSDT", "signal": "SELL", "entry": 2.086, "close_price": 2.15, "pnl": -2.5, "pnl_unit": "USDC", "opened_at": "2026-12-22T08:06:00+00:00", "closed_at": "2026-12-23T01:00:00+00:00"}]},
            "F10_LIVE_TESTNET": {"history": []},
            "F10_SHADOW_BOOK": {"history": []},
            "LEGACY_SCANNER_ARCHIVED": {"history": [{"symbol": "BTCUSDT", "signal": "BUY", "entry": 60000.0, "close_price": 61000.0, "pnl": 10.0, "opened_at": "2026-10-01T00:00:00+00:00"}]},
        },
    })
    monkeypatch.setattr(dashboard, "_cached_a01_shadow", lambda force=False: {"efficacy_blinded": True, "resolved_history": []})
    with dashboard.app.test_request_context("/api/trades/history?lane=ALL"):
        resp_all = dashboard.api_trade_history()
        assert resp_all.status_code == 200
        rows_all = resp_all.get_json()
        assert len(rows_all) == 2
        assert rows_all[0]["symbol"] == "NEARUSDT"


def test_q3_all_lanes_mix_refusal_and_q5_health_force_stale_quotes(monkeypatch, tmp_path):
    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    assert "Mixed lanes" in html
    assert "isAllLanes ? '—' : wins.length" in html
    assert "QUOTES STALE" in html
    assert "_inferHistoryLaneStatus" in html

    # Q5a: /health is strictly DB-free & returns bar countdowns + cached open_watchtower_incidents
    monkeypatch.setenv("DASHBOARD_AUTH_USERNAME", "admin")
    monkeypatch.setenv("DASHBOARD_AUTH_PASSWORD", "x" * 24)
    monkeypatch.setenv("DASHBOARD_PUBLIC_ORIGIN", "https://dashboard.example.com")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "eye_report.json").write_text(
        json.dumps({"issue_tracker": {"k1": {"status": "OPEN"}, "k2": {"status": "RESOLVED"}}}),
        encoding="utf-8",
    )
    dashboard._cache.pop("health_open_watchtower_incidents", None)
    with dashboard.app.test_request_context("/health"):
        resp_h, code_h = dashboard.health()
        assert code_h == 200
        body_h = resp_h.get_json()
        assert body_h["status"] == "ok"
        assert 1 <= body_h["next_f09_4h_bar_countdown_sec"] <= 14400
        assert 1 <= body_h["next_f10_1d_bar_countdown_sec"] <= 86400
        assert body_h["open_watchtower_incidents"] == 1

    # Q5b: ?force=1 requires EYE_WEBHOOK_SECRET header and enforces global 60s cooldown
    monkeypatch.setenv("EYE_WEBHOOK_SECRET", "super-secret-force-token")
    monkeypatch.setattr(dashboard, "_cached_lanes_overview", lambda force=False: {"ok": True, "lanes": {}})
    dashboard._GLOBAL_FORCE_LAST_TS = 0.0

    with dashboard.app.test_request_context("/api/lanes/overview?force=1"):
        r_no_sec, c_no_sec = dashboard.api_lanes_overview()
        assert c_no_sec == 403
        assert r_no_sec.get_json()["error"] == "force_secret_required"

    with dashboard.app.test_request_context("/api/lanes/overview?force=1", headers={"X-Force-Secret": "super-secret-force-token"}):
        r_ok = dashboard.api_lanes_overview()
        assert r_ok.status_code == 200

    with dashboard.app.test_request_context("/api/trades/open?lane=F09_LIVE_TESTNET&force=1", headers={"X-Eye-Secret": "super-secret-force-token"}):
        r_cool, c_cool = dashboard.api_open_trades()
        assert c_cool == 429
        assert r_cool.get_json()["error"] == "force_cooldown_active"

    # Q5c: stale fallback on rate limit for _fetch_f10_live_prices & /api/quotes/live
    dashboard._cache["f10_live_prices"] = {}
    dashboard._cache_ts["f10_live_prices"] = 0.0
    dashboard._cache["f10_live_prices_last_good"] = {"BTCUSDT": 88000.0}
    dashboard._cache_ts["f10_live_prices_last_good"] = time.time() - 120.0
    dashboard._cache["f10_live_prices_stale"] = False

    def _boom(*_a, **_kw):
        raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(dashboard.requests, "get", _boom)
    px = dashboard._fetch_f10_live_prices(["BTCUSDT"])
    assert px == {"BTCUSDT": 88000.0}
    with dashboard.app.test_request_context("/api/quotes/live?symbols=BTCUSDT"):
        r_q = dashboard.api_live_quotes()
        q_json = r_q.get_json()
        assert q_json["prices"]["BTCUSDT"] == 88000.0
        assert q_json["stale"] is True
        assert q_json["age_sec"] >= 119.0


def test_canonical_bar_key_decision_to_order_join():
    from scripts.f09_funnel_report import canonical_bar_close_ms, join_decision_to_order_intent, parse_f09_client_order_id

    bar_open_ms = 1797912000000  # 2026-12-22 04:00:00Z
    bar_close_ms = canonical_bar_close_ms(bar_open_ms)
    assert bar_close_ms == 1797926400000  # 2026-12-22 08:00:00Z
    parsed = parse_f09_client_order_id("f09e_nearusdt_1797926400000_f09v1")
    assert parsed is not None
    assert parsed["symbol"] == "NEARUSDT"
    assert parsed["bar_open_ms"] == bar_open_ms
    assert parsed["bar_close_ms"] == bar_close_ms

    assert join_decision_to_order_intent(
        {"symbol": "NEARUSDT", "bar_timestamp_ms": bar_open_ms},
        {"client_order_id": "f09e_nearusdt_1797926400000_f09v1"},
    ) is True
    assert join_decision_to_order_intent(
        {"symbol": "NEARUSDT", "bar_timestamp_ms": bar_open_ms + 14_400_000},
        {"client_order_id": "f09e_nearusdt_1797926400000_f09v1"},
    ) is False


def test_f10_holdout_2019_2022_offline_smoke():
    from scripts.f10_holdout_2019_2022 import evaluate_frozen_f10_holdout

    dates = pd.date_range("2019-01-01", "2022-12-31", freq="D", tz="UTC")
    n = len(dates)
    idx = pd.Series(range(n), dtype=float)
    btc_close = (10000.0 + idx * 5.0).values
    eth_close = (200.0 + idx * 0.4).values
    bars = {
        "BTCUSDT": pd.DataFrame({"open": btc_close, "high": btc_close * 1.02, "low": btc_close * 0.98, "close": btc_close, "volume": 1000.0}, index=dates),
        "ETHUSDT": pd.DataFrame({"open": eth_close, "high": eth_close * 1.03, "low": eth_close * 0.97, "close": eth_close, "volume": 2000.0}, index=dates),
    }
    res = evaluate_frozen_f10_holdout(bars)
    assert res["live_variant_id"] == "1D_ENS_20_40_60_ALIGNED"
    assert set(res["variants"].keys()) == {"1D_ENS_20_40_60_ALIGNED", "1D_ENS_10_20_40_ALIGNED", "1D_ENS_10_20_40_COUNTER05"}


def test_deribit_maintenance_banner_auto_detect_and_clear(monkeypatch):
    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    assert "function updateDeribitBanner(" in html
    assert "refreshDeribitHealth()" in html
    assert "isTrailingOnly" in html

    dashboard._cache.pop("deribit_health_probe", None)
    dashboard._cache_ts.pop("deribit_health_probe", None)

    class _Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data
            self.content = b"x"

        def json(self):
            return self._data

    def _fake_maint(url, **_kw):
        if "public/test" in url:
            return _Resp(200, {"result": {"version": "1.2.26"}})
        if "public/status" in url:
            return _Resp(200, {"result": {"locked": "true"}})
        return _Resp(200, {"result": {"state": "open"}})

    monkeypatch.setattr(dashboard.requests, "get", _fake_maint)
    res_m = dashboard._deribit_health_probe()
    assert res_m["status"] == "MAINTENANCE"
    assert res_m["maintenance"] is True

    def _fake_online(url, **_kw):
        if "public/test" in url:
            return _Resp(200, {"result": {"version": "1.2.26"}})
        if "public/status" in url:
            return _Resp(200, {"result": {"locked": "partial", "locked_indices": ["btc_eurr"]}})
        return _Resp(200, {"result": {"state": "open"}})

    monkeypatch.setattr(dashboard.requests, "get", _fake_online)
    res_o = dashboard._deribit_health_probe()
    assert res_o["status"] == "ONLINE"
    assert res_o["maintenance"] is False


def test_open_trades_history_sync_and_light_mode_invariants(monkeypatch):
    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    # Ensure buildTradeProgress does not reference undefined `fmt`
    bp_start = html.index("function buildTradeProgress(")
    bp_end = html.index("const effectiveTp =", bp_start)
    bp_trail = html[bp_start:bp_end]
    assert "fmt(" not in bp_trail
    assert "fmtPx(" in bp_trail
    # History selected-lane indicator + Open Trades KPI updater + Light Theme overrides
    assert 'id="historyLaneTitle"' in html
    assert "ot-count" in html and "getElementById('ot-count')" in html
    assert "body.light-theme .tab-guide-box" in html
    assert "body.light-theme .wt-sev-crit" in html

    # Verify _query_all_lanes_readonly moves an intent to history when latest F09 cycle proves 0 open positions
    class _Cur:
        def __init__(self, rows_seq):
            self._seq = list(rows_seq)
            self._cur = []

        def execute(self, _sql, _params=None):
            self._cur = self._seq.pop(0) if self._seq else []

        def fetchall(self):
            return list(self._cur)

        def fetchone(self):
            return self._cur[0] if self._cur else {}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _Conn:
        def __init__(self, seq):
            self._seq = seq

        def cursor(self):
            return _Cur(self._seq)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    import sys
    import types
    from datetime import datetime, timezone

    cycle_ts = datetime(2026, 12, 24, 12, 6, 0, tzinfo=timezone.utc)
    open_ts = datetime(2026, 12, 22, 8, 6, 0, tzinfo=timezone.utc).timestamp()
    responses = [
        # 1. f09_forward_cycles -> latest says 0 open_positions
        [{
            "cycle_id": "f09c_latest",
            "account_id": "deribit_testnet_f09",
            "spec_id": "F09_SWING_4H_DONCHIAN_TRAIL_EV_META",
            "commit_sha": "0fc46677",
            "mode": "LIVE-TESTNET",
            "status": "COMPLETED",
            "risk_equity_usdc": "8029.0",
            "open_positions_count": 0,
            "quarantined_locked_count": 0,
            "executed_count": 0,
            "trailing_edits_count": 0,
            "is_pre_clock": False,
            "payload_json": {"open_positions": [], "trailing_updates": []},
            "created_at_utc": cycle_ts,
        }],
        # 2. order_intents (NEAR short still PROTECTED in intent row even though closed on exchange)
        [{
            "intent_id": "near-intent-1",
            "client_order_id": "f09e_nearusdt_1797926400000_f09v1",
            "instrument_id": "NEAR_USDC-PERPETUAL",
            "side": "SELL",
            "quantity": "40.1",
            "filled_quantity": "40.1",
            "average_fill_price": "2.0861",
            "state": "FILLED",
            "protection_state": "PROTECTED",
            "payload_json": {},
            "created_at": open_ts,
            "updated_at": open_ts + 3600,
        }],
        [],  # 3. execution_exit_links
        [],  # 4. execution_protection_links
        [],  # 5. f09_funnel_shadow_book
    ]
    fake_psy = types.ModuleType("psycopg")
    fake_psy.connect = lambda _dsn, **_kw: _Conn(responses)
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_psy)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)
    monkeypatch.setenv("EXECUTION_LEDGER_READONLY_DSN", "postgresql://ro:pw@host/neondb")
    monkeypatch.delenv("X01_NEON_DSN", raising=False)
    monkeypatch.delenv("F10_LEDGER_READER_DSN", raising=False)
    monkeypatch.delenv("F10_NEON_DSN", raising=False)
    monkeypatch.setattr(dashboard, "_fetch_f10_live_prices", lambda _syms: {})
    monkeypatch.setattr("scripts.check_f09_gate_status.evaluate_all_gates_readonly", lambda: {"x01_summary": {}})

    ov = dashboard._query_all_lanes_readonly()
    f09_lane = ov["lanes"]["F09_LIVE_TESTNET"]
    assert f09_lane["open_trades"] == []
    assert len(f09_lane["history"]) == 1
    assert f09_lane["history"][0]["symbol"] == "NEARUSDT"
    assert "EXCHANGE_FLAT (estimated)" in f09_lane["history"][0]["close_reason"]
    assert f09_lane["history"][0]["estimated"] is True

    # Verify estimated rows are excluded from _get_live_ledger_summary KPI totals
    dashboard._cache.pop("live_ledger_summary", None)
    dashboard._cache_ts.pop("live_ledger_summary", None)
    monkeypatch.setattr(dashboard, "_singleflight_cached", lambda _k, _t, _fn: ov)
    kpi = dashboard._get_live_ledger_summary()
    assert kpi["total_trades"] == 0
    assert kpi["estimated_count"] == 1
    assert kpi["total_pnl"] == 0.0

    # Verify Archive placement, collapsed Paper KPIs, UI error banner, and F10 wave heartbeat helper
    assert "Paper Sandbox (Frozen)" in html
    assert "uiErrorBanner" in html and "function showUiError(" in html
    import numpy as np
    import pandas as pd
    from f10_daily_ensemble import DAY_MS, compute_f10_wave_heartbeat

    days = [1_700_000_000_000 + i * DAY_MS for i in range(90)]
    closes = np.linspace(100.0, 200.0, 90)
    df_1d = pd.DataFrame({
        "day_ms": days,
        "open": closes,
        "high": closes + 0.2,
        "low": closes - 0.2,
        "close": closes,
        "volume": np.full(90, 1000.0),
    })
    hb = compute_f10_wave_heartbeat(
        {"BTC_USDC-PERPETUAL": df_1d},
        {"variant_id": "1D_ENS_20_40_60_ALIGNED", "lookbacks": [20, 40, 60], "ema_days": 20, "atr_period": 14},
        now_utc_ms=days[-1] + 3_600_000,
    )
    assert hb["symbols_evaluated"] == 1
    assert hb["wave_counts"]["BUY_WAVE"] == 1
    assert hb["data_age_hours"] == 1.0
    assert "BTCUSDT" in hb["days_since_flip_by_symbol"]


def test_api_model_health_uses_live_telemetry_not_hardcoded_100s(monkeypatch):
    monkeypatch.setattr(dashboard, "_cached_f09_telemetry", lambda **_kw: {
        "ok": True,
        "official_cycles": 12,
        "cycles": [{"quarantined_locked_count": 2}],
        "decisions": [{"reason_code": "SKIP_NO_BREAKOUT"} for _ in range(10)] + [{"reason_code": "SKIP_YOUNG_COIN"} for _ in range(22)],
    })
    monkeypatch.setattr(dashboard, "_cached_a01_shadow", lambda **_kw: {
        "ok": True,
        "model_stats": [
            {"model_key": "gemini_flash_lite", "parse_failure_pct": 0.0},
            {"model_key": "gemini_flash", "parse_failure_pct": 61.5},
        ],
        "effective_clusters": 5,
        "open_evals_count": 27,
        "resolved_evals_count": 81,
        "efficacy_blinded": True,
    })
    monkeypatch.setattr(dashboard, "_cached_lanes_overview", lambda **_kw: {"lanes": {}})
    with dashboard.app.test_request_context("/api/model_health"):
        resp = dashboard.api_model_health()
        assert resp.status_code == 200
        body = resp.get_json()
        assert body["ok"] is True
        assert "Rule-Based F09" in body["test_accuracy"]
        assert body["calibration"]["labels"] == ["gemini_flash_lite", "gemini_flash"]
        assert body["calibration"]["live"] == [100.0, 38.5]




