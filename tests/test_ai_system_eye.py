"""Smoke tests for scripts/ai_system_eye.py (Watchtower Agents A/B/C/D, judge, lifecycle, Telegram)."""
from __future__ import annotations

from datetime import datetime, timezone
import json

import scripts.ai_system_eye as eye


class _FakeCursor:
    def __init__(self, responses):
        self._responses = responses
        self._cur = []

    def execute(self, _sql, _params=None):
        self._cur = self._responses.pop(0) if self._responses else []

    def fetchone(self):
        return self._cur[0] if self._cur else {}

    def fetchall(self):
        return list(self._cur)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeConn:
    def __init__(self, responses):
        self.read_only = False
        self._responses = responses

    def cursor(self):
        return _FakeCursor(self._responses)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_watchtower_agent_a_ledger_auditor_smoke(monkeypatch):
    responses = [
        [{"cnt": 0}],  # admission_gate_blocking_intents
        [{"cnt": 0}],  # flat_unexplained_count
        [],            # unprotected_open_entries
        [{"last_ts": 1798000000, "total_24h": 4}],  # intents_updated_24h
        [{"column_name": "average_fill_price"}],    # order_intents cols
        [{"entry_price": "100", "side": "BUY", "exit_price": "105"}, {"entry_price": "100", "side": "SELL", "exit_price": "98"}],  # cusum
        [],            # stale_transient_intents_30m
        [{"has_tbl": True}],
        [],            # stale_unresolved_mutations_30m
        [{"has_f09": True}],
        [{"column_name": "decision_id"}, {"column_name": "symbol"}],
        [],            # infra_blocked_list
        [{"cycle_id": "c1", "bar_timestamp_ms": 1797912000000, "spec_id": "F09_SWING_4H_DONCHIAN_TRAIL_EV_META",
          "commit_sha": "abc", "created_at_utc": datetime.fromtimestamp(1797926520, tz=timezone.utc)}],
        [],            # f09_open_vs_exchange_flat recent cycles (<2)
    ]

    class _FakePsycopg:
        @staticmethod
        def connect(_dsn, **_kw):
            return _FakeConn(responses)

    import sys
    import types
    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = _FakePsycopg.connect
    fake_rows = types.ModuleType("psycopg.rows")
    fake_rows.dict_row = object()
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)
    monkeypatch.setattr(
        "scripts.check_schema_parity.check_schema_parity_readonly",
        lambda _conn, lane="f09": {"ok": True, "status": "OK", "missing_tables": [], "missing_columns": {}},
    )
    monkeypatch.setenv("EXECUTION_LEDGER_READONLY_DSN", "postgresql://reader:pw@host/neondb?sslmode=require")
    monkeypatch.delenv("EXECUTION_LEDGER_DSN", raising=False)
    monkeypatch.delenv("F10_LEDGER_READER_DSN", raising=False)
    monkeypatch.delenv("F10_NEON_DSN", raising=False)
    monkeypatch.delenv("A01_NEON_DSN", raising=False)

    res = eye.agent_a_ledger_auditor("postgresql://reader:pw@host/neondb?sslmode=require")
    assert res["status"] == "OK", res.get("reason")
    assert res["admission_gate_blocking_intents"] == 0
    assert res["intents_updated_24h"] == 4
    assert res["signals_blocked_by_infra"] == 0
    assert res["schema_parity"]["ok"] is True
    assert res["f09_cron_delay"]["n"] == 1
    assert res["hash_drift"]["ok"] is True

    # Missing EXECUTION_LEDGER_READONLY_DSN must fail visibly (never silently audit X01 as F09)
    responses.extend([
        [{"cnt": 0}], [{"cnt": 0}], [], [{"last_ts": 1798000000, "total_24h": 4}],
        [{"column_name": "average_fill_price"}], [], [], [{"has_tbl": True}], [],
        [{"has_f09": True}], [{"column_name": "decision_id"}], [],
    ])
    monkeypatch.delenv("EXECUTION_LEDGER_READONLY_DSN", raising=False)
    res_missing = eye.agent_a_ledger_auditor("postgresql://reader:pw@host/neondb?sslmode=require")
    assert res_missing["schema_parity"]["lanes"]["f09"]["status"] == "MISSING_F09_DSN"
    assert res_missing["f09_cron_delay"]["error"] == "MISSING_F09_DSN"


def test_watchtower_agent_b_c_d_judge_lifecycle_and_telegram(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scan_status.json").write_text(json.dumps({"phase": "idle"}), encoding="utf-8")
    arch = tmp_path / "data" / "archives"
    arch.mkdir(parents=True)
    today_name = eye._utc_now().strftime("%Y-%m-%d") + ".json.gz"
    (arch / today_name).write_bytes(b"")

    def _fake_http(url, headers=None, payload=None, timeout=15.0):
        if "actions/runs" in url:
            return 200, {
                "workflow_runs": [
                    {"name": "CryptoBot AI - F09 4H", "run_number": 10, "conclusion": "success", "status": "completed", "head_sha": "1234567890"}
                ]
            }
        if "/health" in url:
            return 200, {"status": "ok"}
        if "consumption_history" in url:
            return 200, {
                "projects": [
                    {
                        "project_id": "proj-x01",
                        "periods": [
                            {
                                "consumption": [
                                    {
                                        "metrics": [
                                            {"metric_name": "compute_time_seconds", "value": 85 * 3600},
                                            {"metric_name": "public_network_transfer_bytes", "value": 4_200_000_000},
                                        ]
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        return 0, "unexpected"

    monkeypatch.setattr(eye, "_http_json", _fake_http)

    b = eye.agent_b_workflow_and_telemetry_auditor("MrZkull/Crypto_AI_bot", "tok")
    assert b["alt_data_archive"]["today_present"] is True
    assert b["latest_workflow_runs"]["CryptoBot AI - F09 4H"]["conclusion"] == "success"

    c = eye.agent_c_render_health_probe("https://example.invalid/health")
    assert c["healthy"] is True and c["http_status"] == 200

    skipped_d = eye.collect_neon_consumption(api_key="")
    assert skipped_d["status"] == "SKIPPED"

    crit_d = eye.collect_neon_consumption(api_key="neon_secret", project_ids=["proj-x01"])
    assert crit_d["status"] == "CRITICAL"
    assert crit_d["projects"][0]["compute_pct"] == 85.0
    assert crit_d["projects"][0]["transfer_pct"] == 84.0

    bundle = {
        "timestamp_utc": "2026-12-24T00:00:00+00:00",
        "agent_a_ledger": {"status": "OK", "admission_gate_blocking_intents": 0, "unprotected_open_entries": 0, "flat_unexplained_count": 0},
        "agent_b_workflows": b,
        "agent_c_render": c,
        "agent_d_neon_quota": crit_d,
    }
    verdict = eye.deterministic_judge(bundle)
    assert verdict["severity"] == "CRITICAL"
    assert any(i["issue_key"] == "neon:quota:proj-x01" for i in verdict["structured_issues"])

    tracker = eye.reconcile_issue_lifecycle({}, verdict["structured_issues"], bundle["timestamp_utc"])
    assert tracker["neon:quota:proj-x01"]["status"] == "OPEN"
    tracker_res = eye.reconcile_issue_lifecycle(tracker, [], "2026-12-24T04:00:00+00:00")
    assert tracker_res["neon:quota:proj-x01"]["status"] == "RESOLVED"

    html_msg = eye.format_telegram_html({"verdict": verdict, "telemetry": bundle})
    assert "EYE OF THE PROJECT" in html_msg
    assert "CRITICAL" in html_msg


def test_neon_consumption_v2_org_and_fallback_plus_no_self_loop(monkeypatch):
    calls = []

    def _fake_http(url, headers=None, payload=None, timeout=15.0):
        calls.append(url)
        if "users/me/organizations" in url:
            return 200, {"organizations": [{"id": "org-123"}]}
        if "consumption_history/v2/projects" in url:
            assert "org_id=org-123" in url
            assert "compute_unit_seconds" in url
            return 200, {
                "projects": [
                    {
                        "project_id": "proj-v2",
                        "periods": [
                            {
                                "consumption": [
                                    {
                                        "metrics": [
                                            {"metric_name": "compute_unit_seconds", "value": 10 * 3600},
                                            {"metric_name": "public_network_transfer_bytes", "value": 500_000_000},
                                        ]
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
        if "/health" in url:
            return 200, {"status": "ok", "open_watchtower_incidents": 2}
        if "generativelanguage.googleapis.com" in url:
            return 200, {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "severity": "CRITICAL",
                                "summary": "Neon HTTP 400 + open watchtower incidents count is 2.",
                                "issues": ["Open watchtower incidents count is 2 on Render snippet."],
                                "recommended_action": "Check Render.",
                            })
                        }]
                    }
                }]
            }
        return 400, {"message": "bad request"}

    monkeypatch.setattr(eye, "_http_json", _fake_http)
    res_v2 = eye.collect_neon_consumption(api_key="neon_k", project_ids=["proj-v2"])
    assert res_v2["status"] == "OK"
    assert res_v2["projects"][0]["compute_cu_hours"] == 10.0
    assert res_v2["projects"][0]["transfer_gb"] == 0.5

    # Render probe strips self-referential open_watchtower_incidents
    c_probe = eye.agent_c_render_health_probe("https://example.invalid/health")
    assert "open_watchtower_incidents" not in c_probe["snippet"]

    # Gemini cannot fabricate CRITICAL from OK/WARN deterministic state
    verdict = eye.gemini_judge(
        {
            "timestamp_utc": "2026-12-24T12:00:00+00:00",
            "agent_a_ledger": {"status": "OK"},
            "agent_b_workflows": {"latest_workflow_runs": {}},
            "agent_c_render": c_probe,
            "agent_d_neon_quota": res_v2,
        },
        api_key="gem_k",
    )
    assert verdict["severity"] == "OK"
    assert verdict["judge_mode"].startswith("deterministic+gemini_note:")
    assert "llm_annotation" in verdict
    assert verdict["issues"] == []


def test_watchtower_f09_open_vs_exchange_flat_deterministic_critical():
    verdict = eye.deterministic_judge({
        "agent_a_ledger": {
            "status": "OK",
            "f09_open_vs_exchange_flat": [{
                "intent_id": "near-12345678",
                "client_order_id": "f09e_nearusdt_1797926400000_f09v1",
                "instrument_id": "NEAR_USDC-PERPETUAL",
                "protection_state": "PROTECTED",
                "consecutive_flat_cycles": 2,
            }],
        },
        "agent_b_workflows": {"latest_workflow_runs": {}},
        "agent_c_render": {"http_status": 200},
    })
    assert verdict["severity"] == "CRITICAL"
    assert any(i["issue_key"].startswith("ledger:f09_open_vs_exchange_flat:") for i in verdict["structured_issues"])
