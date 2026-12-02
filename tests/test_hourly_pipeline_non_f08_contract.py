from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "hourly_research_pipeline.yml"
CANONICAL = ROOT / ".github" / "workflows" / "run_phase2d.yml"


def read_workflow():
    assert WORKFLOW.is_file()
    return WORKFLOW.read_text(encoding="utf-8")


def test_hourly_pipeline_no_longer_owns_phase2d():
    content = read_workflow().lower()
    for token in (
        "phase2d", "phase 2d", "f08", "research_outputs", "phase2d-state",
        "phase2d_prospective_validator.py", "candidate_model.pkl",
        "pro_crypto_ai_model.pkl", "deribit_client",
    ):
        assert token not in content, f"Competing F08 reference remains: {token}"


def test_non_f08_audit_scripts_are_preserved():
    content = read_workflow()
    assert "run: python prediction_auditor.py" in content
    assert "run: python failure_taxonomy.py" in content


def test_non_f08_state_sync_is_preserved():
    content = read_workflow()
    for token in (
        "Snapshot research state", "Sync and Commit Research State",
        "/tmp/cryptobot_research/predictions.json",
        "/tmp/cryptobot_research/coin_dossier.json",
        "/tmp/cryptobot_research/trade_history.json",
        "/tmp/cryptobot_research/adaptation_proposals.json",
        "git add predictions.json", "git add coin_dossier.json",
        "git add trade_history.json", "git add adaptation_proposals.json",
        "git add data/",
    ):
        assert token in content, f"Required non-F08 state sync missing: {token}"


def test_commit_message_scopes_the_sync():
    content = read_workflow()
    assert "chore(research): hourly auxiliary state sync [skip ci]" in content
    assert "hourly audit and Phase 2D sync" not in content


def test_hourly_workflow_does_not_stage_or_upload_f08_state():
    content = read_workflow().lower()
    assert "git add research_outputs/" not in content
    assert "uses: actions/upload-artifact@v4" not in content
    assert "phase2d-state" not in content


def test_canonical_f08_workflow_still_exists():
    assert CANONICAL.is_file()
