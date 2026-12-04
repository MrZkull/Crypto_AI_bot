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
