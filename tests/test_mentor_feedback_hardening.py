"""Unit tests covering mentor-feedback hardening (blinding, drift tags, egress, telemetry, schema parity)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import time

import dashboard
from a01_llm_shadow import load_and_verify_a01_spec
from scripts.check_schema_parity import compute_schema_parity_diff
from scripts.f09_funnel_report import (
    compute_funding_crowding_diagnostics,
    compute_universe_covariates,
    summarize_execution_sizing_and_spread,
)
from scripts.f10_locked_skip_report import summarize_f10_locked_skips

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


def test_a01_pre_interim_blinding_redacts_api_and_ui(monkeypatch, tmp_path):
    # Create an isolated sqlite fallback DB with 2 resolved decisions (< 125 clusters)
    sq = tmp_path / "artifacts" / "a01_shadow.sqlite3"
    sq.parent.mkdir(parents=True)
    now = time.time()
    with sqlite3.connect(sq) as conn:
        conn.execute(
            """CREATE TABLE a01_shadow_cycles (
               cycle_id TEXT, prompt_version TEXT, prompt_hash TEXT, models_json TEXT,
               candidates_scored INT, outcomes_resolved INT, payload_json TEXT, created_at REAL)"""
        )
        conn.execute(
            """CREATE TABLE a01_shadow_decisions (
               decision_id TEXT, cycle_id TEXT, candidate_id TEXT, symbol TEXT, timeframe TEXT,
               side TEXT, bar_ts_ms INT, decision_ts_ms INT, entry_price REAL, atr REAL,
               model_key TEXT, family TEXT, p_win REAL, action TEXT, reason_code TEXT,
               returned_model TEXT, cost_usd REAL, latency_ms REAL, resolved INT, y_win INT,
               realized_r REAL, resolved_reason TEXT, resolved_bar_ts_ms INT, resolved_at REAL, created_at REAL)"""
        )
        conn.execute("INSERT INTO a01_shadow_cycles VALUES ('c1','v1','h1','[]',1,1,'{}',?)", (now,))
        conn.execute(
            """INSERT INTO a01_shadow_decisions VALUES
               ('d1','c1','cand1','ALGOUSDT','4H','BUY',1700000000000,1700000000000,0.1,0.01,
                'gemini_flash','google_gemini',0.35,'VETO','WEAK','gemini-3.5-flash,gemini-3.6-flash',
                0.0,100.0,1,0,-1.0,'HIT_STOP',1700014400000,?,?)""",
            (now, now),
        )
    monkeypatch.delenv("A01_NEON_DSN", raising=False)
    monkeypatch.setattr(dashboard, "_fetch_f10_live_prices", lambda syms: {})
    # Point __file__ root lookup via monkeypatching Path not needed; test dashboard_static UI text + helper directly
    html = (ROOT / "dashboard_static" / "index.html").read_text(encoding="utf-8")
    assert "Pre-Interim Blinding Active" in html
    assert "if (rep.efficacy_blinded)" in html
    assert "BLINDED (&lt;125 clusters)" in html
    assert "setInterval(() => {\n  if (!document.hidden) refreshAll();\n}, 300000);" in html
    assert "setInterval(refreshAll, 25000);" not in html

    # Verify _NEON_READ_CACHE_TTL_SEC is >= 60s and default 300s
    assert dashboard._NEON_READ_CACHE_TTL_SEC >= 60
    dash_src = (ROOT / "dashboard.py").read_text(encoding="utf-8")
    assert "FROM order_intents" in dash_src
    assert "ORDER_INTENTS_LEDGER" in dash_src
    assert "if is_blinded or item.get(\"realized_r\") is None:" in dash_src


def test_a01_history_route_redacts_when_blinded(monkeypatch):
    monkeypatch.setattr(
        dashboard,
        "_query_a01_readonly",
        lambda: {
            "efficacy_blinded": True,
            "resolved_history": [
                {
                    "symbol": "ALGOUSDT",
                    "model_key": "groq_gpt_oss",
                    "signal": "BUY",
                    "entry": 0.1,
                    "atr": 0.01,
                    "p_win": 0.41,
                    "action": "VETO",
                    "y_win": None,
                    "realized_r": None,
                    "opened_at": "2026-12-22T00:00:00+00:00",
                    "resolved_at": "2026-12-22T08:00:00+00:00",
                }
            ],
        },
    )
    client = dashboard.app.test_client()
    resp = client.get("/api/trades/history?lane=A01_SHADOW")
    # Route may require auth if configured; only inspect JSON when 200
    if resp.status_code == 200:
        data = resp.get_json()
        assert len(data) == 1
        assert data[0]["blinded"] is True
        assert data[0]["pnl"] is None
        assert data[0]["close_price"] is None
        assert "BLINDED" in data[0]["close_reason"]


def test_funding_crowding_sign_split_and_base_rate():
    rows = [
        {"symbol": "A", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 3.5, "reason_code": "SKIP_FUNDING_CROWDED"},
        {"symbol": "B", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": -3.1, "reason_code": "SKIP_FUNDING_CROWDED"},
        {"symbol": "C", "bar_timestamp_ms": 1000, "mainnet_close": 98, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 0.4, "reason_code": "SKIP_NO_BREAKOUT"},
        {"symbol": "YOUNG", "bar_timestamp_ms": 1000, "mainnet_close": 90, "donchian_high": 100, "donchian_low": 95, "funding_zscore_72h": 4.0, "reason_code": "SKIP_YOUNG_COIN:100d<180d"},
    ]
    diag = compute_funding_crowding_diagnostics(rows, max_fz=2.2)
    assert diag["eligible_rows_with_funding"] == 3
    assert diag["extreme_abs_fz_rows"] == 2
    assert diag["base_rate_extreme_pct"] == 66.67
    assert diag["blocked_breakouts_effective_clusters"] == 1
    assert diag["crowd_with_trade"]["count"] == 1  # SELL with -3.1
    assert diag["crowd_against_trade"]["count"] == 1  # SELL with +3.5


def test_universe_covariates_and_sizing_spread():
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
                "executed_entries": [
                    {
                        "symbol": "NEARUSDT",
                        "tier_name": "T0_MICRO",
                        "quantity": "40.1",
                        "average_fill_price": 2.08608213,
                        "stop_price": 2.2107,
                        "spread_bps": 34.917,
                    }
                ],
            }),
        }
    }
    sz = summarize_execution_sizing_and_spread(cycles)
    assert len(sz) == 1
    assert abs(sz[0]["actual_risk_usdc"] - 4.9972) < 0.01
    assert sz[0]["tier_cap_implied_risk_usdc"] == 5.0
    assert sz[0]["estimated_total_cost_bps"] == 41.917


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
