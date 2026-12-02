from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "tools" / "phase2d_reporting" / "phase2d_run360_reports.py"
SPEC = importlib.util.spec_from_file_location("phase2d_run360_reports", MODULE)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MOD)


def write_jsonl(path: Path, records: list[dict]) -> str:
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(model="candidate", status="TP", entry=100.0, atr=0.1, gross=3.5, net=3.38, open_time=1790000000000):
    return {"record_type": "observation", "experiment_id": MOD.EXPERIMENT_ID,
            "model": model, "status": status, "entry": entry, "atr": atr,
            "gross_r": gross, "net_r": net, "open_time": open_time,
            "symbol": "TESTUSDT", "signal": "BUY"}


def checkpoint(blocks: int) -> dict:
    return {"event": MOD.CHECKPOINT_EVENT, "experiment_id": MOD.EXPERIMENT_ID,
        "checkpoint_blocks": blocks, "decision": "CHECKPOINT_CONTINUE",
        "timestamp": "2026-10-14T12:00:00+00:00",
        "cutoff_resolved_at": "2026-10-14T11:59:00+00:00",
        "confidence_level": 0.9875, "alpha_spent_this_look": 0.0125,
        "bootstrap_rounds": 10000, "bootstrap_seed": 57 if blocks == 15 else 62,
        "paired_blocks": blocks, "candidate_clean_n": 100, "production_clean_n": 200,
        "candidate_ci": [-0.5, 0.4], "production_ci": [0.1, 0.8],
        "difference_ci": [-0.7, 0.2], "coverage": {"ready": False}}


def test_cost_math_and_input_is_unchanged(tmp_path):
    path = tmp_path / "obs.jsonl"
    digest = write_jsonl(path, [observation(), observation("production", entry=100, atr=1, open_time=1790000086400), {"record_type": "event"}])
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, meta = MOD.load_observations(path, expected_sha256=digest)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    candidate = next(r for r in rows if r["model"] == "candidate")
    assert abs(candidate["fee_only_0_06pct_each_side_cost_atr"] - 1.2) < 1e-10
    assert abs(candidate["fee_only_0_06pct_each_side_net_atr"] - 2.3) < 1e-10
    assert abs(candidate["fee_only_0_06pct_each_side_true_r"] - 0.92) < 1e-10
    assert meta["record_type_counts"]["event"] == 1


def test_wrong_observation_hash_fails_closed(tmp_path):
    path = tmp_path / "obs.jsonl"
    write_jsonl(path, [observation()])
    try:
        MOD.load_observations(path, expected_sha256="0" * 64)
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("Wrong source hash must fail closed")


def test_only_clean_resolved_statuses_are_included(tmp_path):
    path = tmp_path / "obs.jsonl"
    digest = write_jsonl(path, [
        observation(status="TP"),
        observation(status="PENDING"),
        observation(status="AMBIGUOUS", net=None),
    ])
    rows, meta = MOD.load_observations(path, expected_sha256=digest)
    assert len(rows) == 1 and rows[0]["status"] == "TP"
    assert meta["exclusion_counts"]["non_clean_status:candidate:PENDING"] == 1


def test_official_checkpoint_extraction_and_true_r_conversion(tmp_path):
    path = tmp_path / "ledger.jsonl"
    digest = write_jsonl(path, [{"event": "PHASE2D_RUN"}, checkpoint(15), checkpoint(20)])
    events, meta = MOD.load_checkpoints(path, expected_sha256=digest)
    assert [e["checkpoint_blocks"] for e in events] == [15, 20]
    report = MOD.checkpoint_report(events, meta)
    assert abs(report["checkpoints"][0]["intervals"]["candidate"]["ci_true_r"][0] - (-0.2)) < 1e-12


def test_duplicate_checkpoint_fails_closed(tmp_path):
    path = tmp_path / "ledger.jsonl"
    digest = write_jsonl(path, [checkpoint(15), checkpoint(15)])
    try:
        MOD.load_checkpoints(path, expected_sha256=digest)
    except ValueError as exc:
        assert "Duplicate official checkpoint" in str(exc)
    else:
        raise AssertionError("Duplicate checkpoint must fail closed")


def test_wrong_ledger_hash_fails_closed(tmp_path):
    path = tmp_path / "ledger.jsonl"
    write_jsonl(path, [checkpoint(15), checkpoint(20)])
    try:
        MOD.load_checkpoints(path, expected_sha256="0" * 64)
    except ValueError as exc:
        assert "SHA-256 mismatch" in str(exc)
    else:
        raise AssertionError("Wrong ledger hash must fail closed")


def test_report_output_must_be_beneath_reports(tmp_path):
    good = MOD.safe_report_dir(tmp_path, tmp_path / "reports" / "phase2d_run360")
    assert good == (tmp_path / "reports" / "phase2d_run360").resolve()
    try:
        MOD.safe_report_dir(tmp_path, tmp_path / "research_outputs")
    except ValueError as exc:
        assert "under" in str(exc)
    else:
        raise AssertionError("Output outside reports/ must fail")