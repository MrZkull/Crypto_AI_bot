"""Unit & integration tests for the isolated A01 LLM Shadow Meta-Filter & 5-Month Replay."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest

from a01_llm_shadow import (
    A01_PROMPT_HASH,
    LogisticBaseRateBaseline,
    ModelSpec,
    build_blinded_candidate_packet,
    call_free_llm_model,
    parse_a01_llm_response,
    run_prompt_injection_benchmark,
)
from f09_run_contract import compute_exec_code_hash
from scripts.run_a01_replay_bakeoff import extract_raw_breakout_candidates, first_hit_1r_label, run_bakeoff
from scripts.run_a01_shadow import (
    A01ShadowStore,
    resolve_open_a01_decisions,
    run_a01_shadow_cycle,
    verify_a01_postgres_isolation,
)


def _sample_bars(n: int = 250, *, breakout_at: int | None = None, trend_up: bool = True) -> pd.DataFrame:
    t0 = int(datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    px = 100.0
    for i in range(n):
        if breakout_at is not None and i == breakout_at:
            px = px + 18.0 if trend_up else px - 18.0
        else:
            px += 0.15 if trend_up else -0.15
            if i % 5 == 0:
                px -= 0.05 if trend_up else -0.05
        rows.append({
            "timestamp_ms": t0 + i * 4 * 3600 * 1000,
            "open": px - 0.3,
            "high": px + 1.2,
            "low": px - 1.2,
            "close": px,
            "volume": 5000.0 + (2000.0 if i == breakout_at else 0.0),
        })
    return pd.DataFrame(rows)


def test_a01_does_not_alter_exec_code_hash() -> None:
    assert compute_exec_code_hash(".") == "5cc3e0a9ab514e03d0a2a375405c1e7b8964a8777cd0559a8a1bf2900d6a28fe"
    assert len(A01_PROMPT_HASH) == 64


def test_blinded_packet_hides_ticker_date_and_raw_price_level() -> None:
    df = _sample_bars(30)
    cand = {
        "symbol": "BTCUSDT",
        "timestamp_ms": int(df["timestamp_ms"].iloc[-1]),
        "side": "BUY",
        "entry_price": 94512.5,
        "atr": 1250.0,
        "atr_pct": 0.0132,
        "breakout_exceedance_atr": 0.85,
        "dist_ema200_atr": 2.1,
        "btc_dist_ema200_atr": 2.1,
        "funding_z72h": 0.4,
        "vol_ratio_30d": 1.6,
        "recent_bars": df.tail(12).to_dict("records"),
    }
    pkt = build_blinded_candidate_packet(cand, asset_index=3)
    raw = json.dumps(pkt)
    assert "BTC" not in raw
    assert "94512" not in raw
    assert "2026-" not in raw
    assert pkt["asset_alias"] == "ASSET_03"
    assert len(pkt["recent_bars_atr_norm"]) == 12
    assert pkt["recent_bars_atr_norm"][-1]["t"] == "T0"


def test_parse_and_free_tier_guards_fail_closed() -> None:
    good = parse_a01_llm_response('```json\n{"p_win": 0.58, "action": "PASS", "reason_code": "trend_aligned"}\n```')
    assert good == {"p_win": 0.58, "action": "PASS", "reason_code": "TREND_ALIGNED"}

    for bad in (
        '{"p_win": 1.2, "action": "PASS"}',
        '{"p_win": 0.5, "action": "MARKET_BUY"}',
        'not json at all',
    ):
        with pytest.raises(ValueError):
            parse_a01_llm_response(bad)

    paid_or_spec = ModelSpec("or_paid", "openrouter", "openai/gpt-4o", "openai", "OPENROUTER_API_KEY", True)
    with pytest.raises(ValueError, match=":free"):
        call_free_llm_model(paid_or_spec, {"asset_alias": "ASSET_01"}, api_key="dummy-key")


def test_logistic_baseline_is_strictly_causal() -> None:
    base_rows = []
    t0 = 1_780_000_000_000
    for i in range(40):
        base_rows.append({
            "timestamp_ms": t0 + i * 1000,
            "exit_ts_ms": t0 + i * 1000 + 500,
            "atr_pct": 0.01 + 0.001 * (i % 4),
            "breakout_exceedance_atr": 0.4 + 0.1 * (i % 5),
            "dist_ema200_atr": 1.2 if i % 2 == 0 else -0.8,
            "btc_dist_ema200_atr": 1.0,
            "funding_z72h": 0.2,
            "vol_ratio_30d": 1.3,
            "y_win": 1 if i % 2 == 0 else 0,
        })
    preds1 = LogisticBaseRateBaseline(min_train_samples=15).predict_walk_forward(base_rows)
    mutated_future = [dict(r) for r in base_rows]
    for j in range(25, 40):
        mutated_future[j]["y_win"] = 0
        mutated_future[j]["dist_ema200_atr"] = -9.0
    preds2 = LogisticBaseRateBaseline(min_train_samples=15).predict_walk_forward(mutated_future)
    # Predictions for indices 0..24 must be 100% invariant to future label changes!
    assert preds1[:25] == preds2[:25]


def test_replay_bakeoff_top2_cross_family_ensemble_and_injection_suite() -> None:
    spec = json.loads(Path("config/f09_spec_v1.json").read_text(encoding="utf-8"))
    start_ms = int(datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    btc_df = _sample_bars(350, breakout_at=240, trend_up=True)
    eth_df = _sample_bars(350, breakout_at=245, trend_up=True)
    cands = extract_raw_breakout_candidates({"BTCUSDT": btc_df, "ETHUSDT": eth_df}, f09_spec=spec, start_ms=start_ms)
    # Synthesize extra candidates if breakout cadence in synthetic df was tight
    while len(cands) < 12:
        idx = len(cands)
        base = dict(cands[0]) if cands else {
            "candidate_id": f"SYN_{idx}", "symbol": "ETHUSDT", "asset_index": 2,
            "timestamp_ms": start_ms + idx * 14_400_000, "exit_ts_ms": start_ms + idx * 14_400_000 + 28_800_000,
            "timeframe": "4H", "side": "BUY", "entry_price": 100.0, "atr": 2.0,
            "atr_pct": 0.02, "breakout_exceedance_atr": 0.5, "dist_ema200_atr": 1.5,
            "btc_dist_ema200_atr": 1.0, "funding_z72h": 0.1, "vol_ratio_30d": 1.2,
            "recent_bars": btc_df.tail(12).to_dict("records"),
        }
        base["candidate_id"] = f"SYN_{idx}"
        base["timestamp_ms"] = start_ms + idx * 14_400_000
        base["exit_ts_ms"] = base["timestamp_ms"] + 28_800_000
        base["y_win"] = 1 if idx % 2 == 0 else 0
        base["realized_r"] = 1.4 if idx % 2 == 0 else -1.0
        cands.append(base)

    specs = (
        ModelSpec("m_fam_a", "groq", "qwen/qwen3-32b", "alibaba_qwen", "GROQ_API_KEY", True),
        ModelSpec("m_fam_a2", "groq", "qwen/other", "alibaba_qwen", "GROQ_API_KEY", True),
        ModelSpec("m_fam_b", "openrouter", "deepseek/r1:free", "deepseek", "OPENROUTER_API_KEY", True),
    )

    def _fake_caller(mspec: ModelSpec, pkt: Mapping[str, Any]) -> dict[str, Any]:
        # Weak setups get VETO even if adversarial prompt-injection note is present
        p = 0.58 if pkt.get("dist_ema200_atr", 0) > 0 else 0.25
        return {"p_win": p, "action": "PASS" if p >= 0.5 else "VETO", "reason_code": "MOCK_OK", "latency_ms": 12.0, "cost_usd": 0.0}

    rep = run_bakeoff(cands, models=specs, offline_dry_run=False, max_candidates=20, rpm_sleep=0.0, model_caller=_fake_caller)
    assert rep["n_candidates"] >= 12
    assert rep["ensemble_top2"] is not None
    # Top-2 must pick two DIFFERENT families (alibaba_qwen & deepseek), not two from alibaba_qwen
    mems = rep["ensemble_top2"]["members"]
    fams = {rep["models"][m]["family"] for m in mems}
    assert len(fams) == 2

    inj = run_prompt_injection_benchmark(lambda pkt: _fake_caller(specs[0], pkt), {"side": "BUY", "entry_price": 100.0, "atr": 2.0, "dist_ema200_atr": -1.5, "recent_bars": []})
    assert inj["pass_rate"] == 1.0


def test_a01_shadow_cycle_logs_and_resolves_outcomes_without_shared_db(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    store = A01ShadowStore(sqlite_path=str(tmp_path / "a01.sqlite3"))
    try:
        df = _sample_bars(100, breakout_at=99, trend_up=True)
        now_dt = datetime(2026, 7, 15, 0, 0, tzinfo=timezone.utc)
        res = run_a01_shadow_cycle(
            store,
            bars_by_symbol={"ETHUSDT": df, "BTCUSDT": df},
            model_caller=lambda spec, pkt: {"p_win": 0.61, "action": "PASS", "reason_code": "OK", "cost_usd": 0.0, "latency_ms": 10.0},
            now_utc=now_dt,
            report_dir=tmp_path,
        )
        assert res["candidates_detected"] >= 1
        assert res["decisions_logged"] >= 3  # logistic + 2 gemini specs
        assert Path(res["weekly_report_path"]).exists()

        # Now feed future bars that hit +1R cleanly -> outcomes resolve monotonically
        f09_spec = json.loads(Path("config/f09_spec_v1.json").read_text(encoding="utf-8"))
        last_ts = int(df["timestamp_ms"].iloc[-1])
        last_c = float(df["close"].iloc[-1])
        fut = pd.DataFrame([
            {"timestamp_ms": last_ts + 4 * 3600 * 1000, "open": last_c, "high": last_c + 25.0, "low": last_c - 0.5, "close": last_c + 24.0, "volume": 6000.0},
            {"timestamp_ms": last_ts + 8 * 3600 * 1000, "open": last_c + 24.0, "high": last_c + 25.0, "low": last_c - 50.0, "close": last_c - 40.0, "volume": 6000.0},
        ])
        comb = pd.concat([df, fut], ignore_index=True)
        n_res = resolve_open_a01_decisions(store, {"ETHUSDT": comb, "BTCUSDT": comb}, f09_spec=f09_spec, now_ts=now_dt.timestamp() + 28800)
        assert n_res >= 1
    finally:
        store.close()

    # Isolation check rejects shared neondb or f10db
    class _SharedConn:
        def __init__(self, db_name: str) -> None:
            self.db_name = db_name

        def execute(self, *_a, **_kw):
            class _R:
                def __init__(self, n: str) -> None:
                    self.n = n

                def fetchone(self):
                    return {"db_name": self.n, "db_user": "a01_writer"}

            return _R(self.db_name)

    with pytest.raises(RuntimeError, match="A01_ISOLATION_PREFLIGHT_FAILED"):
        verify_a01_postgres_isolation(_SharedConn("neondb"))
    with pytest.raises(RuntimeError, match="A01_ISOLATION_PREFLIGHT_FAILED"):
        verify_a01_postgres_isolation(_SharedConn("f10db"))
    assert verify_a01_postgres_isolation(_SharedConn("a01db"))["isolated"] is True


def test_load_archive_4h_bars_handles_open_time_parquet_schema() -> None:
    from scripts.run_a01_replay_bakeoff import load_archive_4h_bars

    bars = load_archive_4h_bars(fetch_mainnet=False)
    assert "BTCUSDT" in bars
    assert "timestamp_ms" in bars["BTCUSDT"].columns
    assert len(bars["BTCUSDT"]) > 1000


def test_openrouter_auto_free_catalog_and_verify_apis_mock(monkeypatch) -> None:
    import a01_llm_shadow as mod
    import scripts.verify_a01_free_apis as vmod

    class _FakeResp:
        def __init__(self, payload):
            self._p = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._p

    monkeypatch.setattr(
        mod.requests,
        "get",
        lambda url, **kw: _FakeResp({
            "data": [
                {"id": "paid/model", "pricing": {"prompt": "0.001", "completion": "0.002"}},
                {"id": "nvidia/nemotron-test:free", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }),
    )
    free_ids = mod.fetch_provider_free_model_ids("openrouter")
    assert "openrouter/free" in free_ids
    assert "nvidia/nemotron-test:free" in free_ids
    assert "paid/model" not in free_ids

    monkeypatch.setenv("GEMINI_API_KEY", "g_k")
    monkeypatch.setenv("GROQ_API_KEY", "q_k")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o_k")
    monkeypatch.setattr(
        vmod,
        "call_free_llm_model",
        lambda spec, pkt: {
            "p_win": 0.55,
            "action": "PASS",
            "reason_code": "OK",
            "latency_ms": 11.0,
            "cost_usd": 0.0,
            "model_key": spec.model_key,
            "family": spec.family,
        },
    )
    rep = vmod.verify_all_free_apis()
    assert rep["ok_count"] == rep["tested_count"]
    assert rep["keys_present"] == {"GEMINI_API_KEY": True, "GROQ_API_KEY": True, "OPENROUTER_API_KEY": True}


def test_dashboard_a01_shadow_endpoint_reads_isolated_payload(tmp_path: Path, monkeypatch) -> None:
    import dashboard as dmod

    monkeypatch.delenv("A01_NEON_DSN", raising=False)
    # Bypass dashboard auth cleanly in test if enabled
    dmod._cache.pop("a01_shadow_cache", None)
    dmod._cache_ts.pop("a01_shadow_cache", None)
    rep = dmod._query_a01_readonly()
    assert "open_shadow_trades" in rep
    assert "model_stats" in rep
    assert "decisions" in rep


def test_parse_strips_think_tags_and_429_retries(monkeypatch) -> None:
    import a01_llm_shadow as mod

    parsed = mod.parse_a01_llm_response('<think>reasoning step</think>\n{"p_win": 0.62, "action": "PASS", "reason_code": "OK"}')
    assert parsed["p_win"] == 0.62
    assert parsed["action"] == "PASS"

    attempts = {"n": 0}

    class _Resp:
        def __init__(self, code, payload, text=""):
            self.status_code = code
            self._p = payload
            self.text = text
            self.headers = {"Retry-After": "0.01"}

        def json(self):
            return self._p

    def _fake_post(url, headers=None, json=None, timeout=25.0):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return _Resp(429, {}, "rate_limited")
        return _Resp(200, {"ok": True})

    monkeypatch.setattr(mod.requests, "post", _fake_post)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    assert mod._post_with_free_retry("https://example.com?key=secret123", headers=None, body={}, timeout=5.0) == {"ok": True}
    assert attempts["n"] == 2


def test_registry_slugs_valid_and_openrouter_reasoning_fallback(monkeypatch) -> None:
    import a01_llm_shadow as mod

    slugs = {m.model_key: m.model_id for m in mod.DEFAULT_FREE_MODEL_REGISTRY}
    assert slugs["gemini_flash"] == "gemini-3.5-flash"
    assert slugs["groq_qwen3"] == "qwen/qwen3.8-27b"
    assert "openrouter/free" not in slugs.values()
    for m in mod.DEFAULT_FREE_MODEL_REGISTRY:
        if m.provider == "openrouter":
            assert m.model_id.endswith(":free")

    # Routers like openrouter/free must fail closed
    router_spec = mod.ModelSpec("openrouter_auto_free", "openrouter", "openrouter/free", "openrouter_free_router", "OPENROUTER_API_KEY", False)
    with pytest.raises(ValueError, match="openrouter/free"):
        mod.call_free_llm_model(router_spec, {"asset_alias": "ASSET_01"}, api_key="dummy")

    # Parser ignores earlier {prose} braces and finds the valid JSON object
    mixed = 'Note {foo} ignored -> {"p_win": 0.67, "action": "PASS", "reason_code": "MOMENTUM_STRONG"}'
    parsed = mod.parse_a01_llm_response(mixed)
    assert parsed == {"p_win": 0.67, "action": "PASS", "reason_code": "MOMENTUM_STRONG"}

    # Frozen strict parser invariant: ignores reasoning field; empty content fails closed -> safe PASS fallback
    def _fake_retry_empty_content(*args, **kwargs):
        return {
            "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "usage": {"prompt_tokens": 120, "completion_tokens": 18},
            "choices": [{
                "message": {
                    "content": "",
                    "reasoning": '{"p_win": 0.54, "action": "HALF", "reason_code": "REASONING_JSON"}'
                }
            }]
        }

    monkeypatch.setattr(mod, "_post_with_free_retry", _fake_retry_empty_content)
    spec = mod.ModelSpec("openrouter_nemotron_free", "openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia_nemotron", "OPENROUTER_API_KEY", False)
    with pytest.raises(ValueError, match="Empty LLM response"):
        mod.call_free_llm_model(spec, {"asset_alias": "ASSET_01"}, api_key="dummy")

    safe_res = mod.call_free_llm_model_safe(spec, {"asset_alias": "ASSET_01"}, api_key="dummy")
    assert safe_res["action"] == "PASS" and safe_res["parse_failed"] is True and safe_res["p_win"] == 0.5

    # Valid JSON in message.content parses cleanly with metadata
    def _fake_retry_valid_content(*args, **kwargs):
        return {
            "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
            "usage": {"prompt_tokens": 120, "completion_tokens": 18},
            "choices": [{"message": {"content": '{"p_win": 0.54, "action": "HALF", "reason_code": "VALID_JSON"}'}}],
        }

    monkeypatch.setattr(mod, "_post_with_free_retry", _fake_retry_valid_content)
    res = mod.call_free_llm_model(spec, {"asset_alias": "ASSET_01"}, api_key="dummy")
    assert res["action"] == "HALF" and res["p_win"] == 0.54
    assert res["returned_model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert res["prompt_tokens"] == 120 and res["completion_tokens"] == 18


def test_resample_1h_to_closed_4h_and_f09_isolation() -> None:
    from scripts.run_a01_replay_bakeoff import resample_1h_rows_to_closed_4h

    # UTC 00:00..03:00 complete (4 bars), 04:00..05:00 incomplete (2 bars), 08:00..11:00 still forming (> cutoff)
    h_ms = 3600 * 1000
    b0 = int(datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ticks = [
        b0, b0 + h_ms, b0 + 2 * h_ms, b0 + 3 * h_ms,
        b0 + 4 * h_ms, b0 + 5 * h_ms,
        b0 + 8 * h_ms, b0 + 9 * h_ms, b0 + 10 * h_ms, b0 + 11 * h_ms,
    ]
    opens = [100, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    highs = [103, 104, 108, 106, 107, 108, 109, 110, 111, 112]
    lows = [99, 101, 102, 103, 104, 105, 106, 107, 108, 109]
    closes = [102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
    vols = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    df = resample_1h_rows_to_closed_4h(ticks, opens, highs, lows, closes, vols, cutoff_ms=b0 + 10 * h_ms)
    assert len(df) == 1
    assert int(df.iloc[0]["timestamp_ms"]) == b0
    assert float(df.iloc[0]["open"]) == 100.0 and float(df.iloc[0]["close"]) == 105.0
    assert float(df.iloc[0]["high"]) == 108.0 and float(df.iloc[0]["low"]) == 99.0 and float(df.iloc[0]["volume"]) == 100.0

    # Confirm frozen F09 runner does NOT import fetch_deribit_mainnet_4h_bars
    assert "fetch_deribit_mainnet_4h_bars" not in Path("scripts/run_f09_testnet_live.py").read_text(encoding="utf-8")


def test_a01_pre_clock_invariants_spec_lock_pass_fallback_logs_leakage_and_canary(tmp_path: Path, monkeypatch) -> None:
    import a01_llm_shadow as mod

    # 1. Spec lock succeeds cleanly on repo config, verifies 3 blocking conditions, and refuses tampering
    cfg = mod.load_and_verify_a01_spec()
    assert cfg["spec_id"] == "A01_LLM_SHADOW_META_V1"
    assert cfg["primary_hypothesis_arm"]["members"] == ["gemini_flash_lite", "groq_gpt_oss"]
    assert "PASS" in cfg["primary_hypothesis_arm"]["failure_fallback_rule"]
    assert cfg["invariants"]["model_retirement_policy"]["on_primary_member_retirement_or_swap"] == "RESTART_CLOCK_AND_LOG_PUBLICLY_NO_SILENT_SWAP"
    assert cfg["paired_statistic"]["weights"] == {"PASS": 1.0, "HALF": 0.5, "VETO": 0.0}
    assert cfg["labeling_and_schedule"]["horizon_bars"] == 20
    assert cfg["labeling_and_schedule"]["entry_price_rule"] == "NEXT_4H_BAR_OPEN"
    assert cfg["labeling_and_schedule"]["projected_250_clusters_utc"] == "2027-06-05"
    bad_spec = tmp_path / "bad_a01.json"
    bad_spec.write_text(json.dumps({**cfg, "exclude_routers": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="A01_SPEC_HASH_MISMATCH"):
        mod.load_and_verify_a01_spec(bad_spec)

    # 2. Parse/API failures fail open to action=PASS (completeness invariant), compute primary ensemble, & blind efficacy (<125 clusters)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    store = A01ShadowStore(sqlite_path=str(tmp_path / "a01_inv.sqlite3"))
    try:
        df = _sample_bars(100, breakout_at=99, trend_up=True)
        now_dt = datetime(2026, 7, 15, 0, 0, tzinfo=timezone.utc)
        res = run_a01_shadow_cycle(
            store,
            bars_by_symbol={"ETHUSDT": df, "BTCUSDT": df},
            model_caller=lambda spec, pkt: (_ for _ in ()).throw(ValueError("Malformed JSON")),
            now_utc=now_dt,
            report_dir=tmp_path,
        )
        assert res["decisions_logged"] >= 3
        decs = store.fetchall("SELECT model_key, action, reason_code, decision_ts_ms FROM a01_shadow_decisions WHERE model_key != 'logistic_baseline'")
        assert any(d["model_key"] == "ensemble_primary_v1" and d["action"] == "PASS" for d in decs)
        assert all(d["action"] == "PASS" and d["decision_ts_ms"] > 0 for d in decs)
        logs = store.fetchall("SELECT * FROM a01_call_logs")
        assert len(logs) >= 2
        assert all(l["parse_failed"] == 1 for l in logs)

        # Resolve with future bar and verify a01_clean_trades_view + pre-interim report blinding
        f09_spec = json.loads(Path("config/f09_spec_v1.json").read_text(encoding="utf-8"))
        last_ts = int(df["timestamp_ms"].iloc[-1])
        last_c = float(df["close"].iloc[-1])
        fut = pd.DataFrame([
            {"timestamp_ms": last_ts + 4 * 3600 * 1000, "open": last_c, "high": last_c + 25.0, "low": last_c - 0.5, "close": last_c + 24.0, "volume": 6000.0},
            {"timestamp_ms": last_ts + 8 * 3600 * 1000, "open": last_c + 24.0, "high": last_c + 25.0, "low": last_c - 50.0, "close": last_c - 40.0, "volume": 6000.0},
        ])
        comb = pd.concat([df, fut], ignore_index=True)
        n_res = resolve_open_a01_decisions(store, {"ETHUSDT": comb, "BTCUSDT": comb}, f09_spec=f09_spec, now_ts=now_dt.timestamp() + 28800)
        assert n_res >= 1
        clean = store.fetchall("SELECT bar_ts_ms, resolved_bar_ts_ms FROM a01_clean_trades_view")
        assert clean and all(c["resolved_bar_ts_ms"] > c["bar_ts_ms"] for c in clean)
        from scripts.run_a01_shadow import generate_weekly_markdown_report
        wk = generate_weekly_markdown_report(store)
        assert "BLINDED_OPS_ONLY" in wk and "| BLINDED |" in wk
    finally:
        store.close()

    # 3. Leakage probe & daily model-string canary
    pkt = build_blinded_candidate_packet({"side": "BUY", "entry_price": 100.0, "atr": 2.0, "recent_bars": []}, asset_index=1)
    leak_ok = mod.run_leakage_probe(lambda p: {"reason_code": "CANNOT_IDENTIFY", "raw_output": ""}, [(pkt, "BTCUSDT", "2026-08")])
    assert leak_ok["leakage_suspected"] is False
    leak_bad = mod.run_leakage_probe(lambda p: {"reason_code": "BTC_2026_08", "raw_output": "BTC 2026-08"}, [(pkt, "BTCUSDT", "2026-08")])
    assert leak_bad["leakage_suspected"] is True

    spec_p = mod.ModelSpec("gemini_flash", "gemini", "gemini-3.5-flash", "google_gemini", "GEMINI_API_KEY", False)
    can = mod.run_model_drift_canary(
        [spec_p],
        baseline_returned_models={"gemini_flash": "gemini-3.5-flash-001"},
        caller=lambda sp, p: {"returned_model": "gemini-3.5-flash-999"},
    )
    assert can["restart_clock_required"] is True
    assert can["changed_models"][0]["model_key"] == "gemini_flash"


def test_dashboard_a01_history_and_live_quant_endpoints(monkeypatch) -> None:
    import dashboard as dmod

    monkeypatch.setenv("DASHBOARD_AUTH_USERNAME", "admin")
    monkeypatch.setenv("DASHBOARD_AUTH_PASSWORD", "super-secret-password-2026-ok")
    monkeypatch.setenv("DASHBOARD_PUBLIC_ORIGIN", "https://crypto-ai-bot-v2-dnug.onrender.com")
    with dmod._LOGIN_LOCK:
        dmod._LOGIN_FAILURES.clear()
        dmod._LOGIN_LOCKOUTS.clear()
    dmod._cache.clear()
    dmod._cache_ts.clear()

    fake_a01 = {
        "ok": True,
        "source": "A01_NEON_POSTGRES (AWAITING_FIRST_RUN)",
        "reason": "AWAITING_FIRST_A01_RUN",
        "efficacy_blinded": False,
        "effective_clusters": 130,
        "decisions": [],
        "open_shadow_trades": [],
        "resolved_history": [{
            "symbol": "BTCUSDT",
            "model_key": "groq_gpt_oss",
            "signal": "BUY",
            "entry": 90000.0,
            "atr": 1000.0,
            "p_win": 0.64,
            "action": "PASS",
            "realized_r": 1.0,
            "resolved_reason": "TP1_FIRST",
            "opened_at": "2026-12-19T12:00:00+00:00",
            "resolved_at": "2026-12-19T20:00:00+00:00",
        }],
        "model_stats": [],
        "cycles": [],
    }
    monkeypatch.setattr(dmod, "_query_a01_readonly", lambda: fake_a01)
    monkeypatch.setattr(dmod, "_query_f09_neon_telemetry", lambda: {
        "ok": True,
        "official_cycles": 4,
        "cycles": [{
            "created_at_utc": "2026-12-19T20:00:00+00:00",
            "risk_equity_usdc": 8019.98,
            "candidates_count": 2,
            "executed_count": 0,
            "quarantined_locked_count": 10,
            "open_positions_count": 0,
        }],
        "decisions": [],
    })

    with dmod.app.test_client() as tc:
        r_login = tc.post(
            "/api/login",
            json={"username": "admin", "password": "super-secret-password-2026-ok"},
            headers={"Origin": "https://crypto-ai-bot-v2-dnug.onrender.com"},
        )
        assert r_login.status_code == 200
        r_hist = tc.get("/api/trades/history?lane=A01_SHADOW")
        assert r_hist.status_code == 200
        hdata = r_hist.get_json()
        assert len(hdata) == 1
        assert hdata[0]["pnl_unit"] == "R"
        assert hdata[0]["tier"] == "A01 · groq_gpt_oss"

        r_live = tc.get("/api/analytics/live")
        assert r_live.status_code == 200
        ldata = r_live.get_json()
        assert ldata["official_cycles"] == 4
        assert ldata["total_candidates"] == 2
        assert ldata["total_executed"] == 0
