import json
from pathlib import Path
from scripts.ai_system_eye import compute_cusum_drift, deterministic_judge
from scripts.ai_mutation_search import register_trial


def test_cusum_detects_sustained_decay():
    healthy = compute_cusum_drift([0.01, 0.012, 0.008, 0.011, 0.009, 0.013, 0.01, 0.012], target_mean=0.01)
    assert healthy["decay_alert"] is False

    decayed = compute_cusum_drift(
        [0.01, 0.005, -0.015, -0.02, -0.018, -0.022, -0.025, -0.021, -0.019, -0.024],
        target_mean=0.01,
    )
    assert decayed["decay_alert"] is True


def test_deterministic_judge_flags_blocked_admission_gate():
    verdict = deterministic_judge(
        {
            "agent_a_ledger": {
                "status": "OK",
                "admission_gate_blocking_intents": 1,
                "unprotected_open_entries": 0,
                "flat_unexplained_count": 0,
                "cusum_drift": {"decay_alert": False},
            },
            "agent_b_workflows": {"latest_workflow_runs": {}},
            "agent_c_render": {"http_status": 200},
        }
    )
    assert verdict["severity"] == "CRITICAL"
    assert "Admission gate blocked" in verdict["summary"]


def test_trial_registry_increments_monotonically(tmp_path: Path):
    reg_file = tmp_path / "trial_registry.json"
    t1 = register_trial(reg_file, "Test hypothesis 1", {"dvol_max": 80}, "unit_test")
    t2 = register_trial(reg_file, "Test hypothesis 2", {"dvol_max": 75}, "unit_test")
    assert t1["trial_id"] == "TRIAL-0001"
    assert t2["trial_id"] == "TRIAL-0002"
    saved = json.loads(reg_file.read_text(encoding="utf-8-sig"))
    assert saved["total_trials"] == 2


def test_autopsy_classifies_protection_anomaly_and_builds_report():
    from scripts.ai_trade_autopsy import build_autopsy_report, format_autopsy_telegram_html
    sample_trades = [
        {
            "intent_id": "c991f414-90fc-548f-a580-56a089e9d3e5",
            "instrument_id": "SOL_USDC-PERPETUAL",
            "side": "SELL",
            "filled_quantity": "0.367",
            "protection_state": "FLAT_VERIFIED",
            "events": [{"event_type": "PROTECTION_FAILURE"}, {"event_type": "POSITION_FLAT_VERIFIED"}],
        },
        {
            "intent_id": "a1111111-0000-0000-0000-000000000000",
            "instrument_id": "ETH_USDC-PERPETUAL",
            "side": "BUY",
            "filled_quantity": "0.02",
            "protection_state": "FLAT_VERIFIED",
            "entry_price": 2000.0,
            "exit_price": 2040.0,
            "events": [{"event_type": "POSITION_FLAT_VERIFIED"}],
        },
    ]
    rep = build_autopsy_report("OK", sample_trades, {"btc_dvol": 55.0})
    assert rep["summary"]["trades_analyzed"] == 2
    assert rep["summary"]["dominant_failure_mode"] == "PROTECTION_ANOMALY"
    assert rep["summary"]["bucket_counts"]["CLEAN_WIN"] == 1
    msg = format_autopsy_telegram_html(rep)
    assert "POST-TRADE FORENSIC AUTOPSY" in msg
    assert "PROTECTION_ANOMALY" in msg


def test_deterministic_judge_flags_stale_mutations_and_intents_over_30m():
    verdict = deterministic_judge(
        {
            "agent_a_ledger": {
                "status": "OK",
                "admission_gate_blocking_intents": 0,
                "unprotected_open_entries": 0,
                "flat_unexplained_count": 0,
                "cusum_drift": {"decay_alert": False},
                "stale_unresolved_mutations_30m": [
                    {"mutation_id": "mut-1234", "account_id": "deribit_testnet_f09", "operation": "EDIT", "resource_id": "ord-1", "state": "UNKNOWN", "age_min": 42.5}
                ],
                "stale_transient_intents_30m": [
                    {"intent_id": "int-9999", "account_id": "deribit_testnet_f10", "instrument_id": "ETH_USDC-PERPETUAL", "state": "SUBMITTING", "age_min": 35.0}
                ],
            },
            "agent_b_workflows": {"latest_workflow_runs": {}},
            "agent_c_render": {"http_status": 200},
        }
    )
    assert verdict["severity"] == "CRITICAL"
    keys = {s["issue_key"] for s in verdict["structured_issues"]}
    assert "ledger:stale_mutation_30m:mut-1234" in keys
    assert "ledger:stale_intent_30m:int-9999" in keys


def test_watchtower_and_dashboard_schema_guard_readme_and_a01_verdict():
    eye_src = Path("scripts/ai_system_eye.py").read_text(encoding="utf-8")
    assert "information_schema.columns" in eye_src
    assert "d.decision_id DESC" not in eye_src

    dash_src = Path("dashboard.py").read_text(encoding="utf-8")
    assert "ORDER BY instrument_name, bar_timestamp_ms{order_clause}" in dash_src
    assert "decision_id DESC" not in dash_src

    html = Path("dashboard_static/index.html").read_text(encoding="utf-8")
    for tok in ("tabReadmeModal", "openTabReadme", "ALL_LANES_GUIDE_HTML", "AI Verdict", "AVOIDED LOSS", "Interim Cluster Progress"):
        assert tok in html

    wf = Path(".github/workflows/pipeline_x01_testnet_exercise.yml").read_text(encoding="utf-8")
    assert 'cron: "7,37 * * * *"' in wf


def test_a01_card_builder_hoisted_and_f09_exec_dedup_priority():
    html = Path("dashboard_static/index.html").read_text(encoding="utf-8")
    f10_start = html.index("async function fetchF10Telemetry()")
    card_def = html.index("function buildF10OpenTradeCard(t, isShadow)")
    cft_block = html.index("const cft = document.getElementById('f10CounterfactualsTable');")
    # buildF10OpenTradeCard must be defined OUTSIDE (after) fetchF10Telemetry
    assert f10_start < cft_block < card_def
    assert "laneBtn-ALL" in html and "histLaneBtn-ALL" in html

    dash = Path("dashboard.py").read_text(encoding="utf-8")
    assert dash.count("executed_count DESC, created_at_utc ASC") >= 2
    assert 'if lane == "ALL":' in dash
    assert 'ex.get("average_fill_price")' in dash
