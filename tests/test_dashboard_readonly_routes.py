"""Verify dashboard read-only allowlist permits /api/scan & /api/send_report while blocking kill_switch."""
from __future__ import annotations

import base64
import dashboard


def _auth_headers(monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_USERNAME", "admin")
    monkeypatch.setenv("DASHBOARD_AUTH_PASSWORD", "super-secret-password-2026-ok")
    monkeypatch.setenv("DASHBOARD_PUBLIC_ORIGIN", "https://crypto-ai-bot-v2-dnug.onrender.com")
    monkeypatch.setenv("DASHBOARD_READ_ONLY_MODE", "true")
    token = base64.b64encode(b"admin:super-secret-password-2026-ok").decode("ascii")
    return {
        "Authorization": f"Basic {token}",
        "Origin": "https://crypto-ai-bot-v2-dnug.onrender.com",
    }


def test_read_only_mode_allows_scan_and_send_report_but_blocks_kill_switch(monkeypatch):
    headers = _auth_headers(monkeypatch)
    client = dashboard.app.test_client()

    # /api/send_report passes the read-only guard and reaches email validation (400 INVALID_FORMAT, not 403)
    r_mail = client.post("/api/send_report", json={"email": "not-an-email"}, headers=headers)
    assert r_mail.status_code == 400
    assert r_mail.get_json()["error"] == "INVALID_FORMAT"

    # /api/scan passes the read-only guard (returns 400 if GH_PAT_TOKEN unset in test, never 403)
    monkeypatch.setattr(dashboard, "GH_TOKEN", "")
    r_scan = client.post("/api/scan", json={}, headers=headers)
    assert r_scan.status_code == 400

    # /api/kill_switch remains strictly blocked with 403 in read-only mode
    r_kill = client.post("/api/kill_switch", json={}, headers=headers)
    assert r_kill.status_code == 403
    assert r_kill.get_json()["error"] == "dashboard_read_only"
