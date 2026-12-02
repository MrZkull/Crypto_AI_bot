"""Security & functional tests for custom login page, brute-force lockout, and read-only allowlist."""
from __future__ import annotations

import base64
import dashboard


def _setup_auth_env(monkeypatch):
    monkeypatch.setenv("DASHBOARD_AUTH_USERNAME", "admin")
    monkeypatch.setenv("DASHBOARD_AUTH_PASSWORD", "super-secret-password-2026-ok")
    monkeypatch.setenv("DASHBOARD_PUBLIC_ORIGIN", "https://crypto-ai-bot-v2-dnug.onrender.com")
    monkeypatch.setenv("DASHBOARD_READ_ONLY_MODE", "true")
    with dashboard._LOGIN_LOCK:
        dashboard._LOGIN_FAILURES.clear()
        dashboard._LOGIN_LOCKOUTS.clear()


def test_login_page_and_negative_security_scenarios(monkeypatch):
    _setup_auth_env(monkeypatch)
    client = dashboard.app.test_client()
    origin_hdr = {"Origin": "https://crypto-ai-bot-v2-dnug.onrender.com"}

    # 1. HTML request without session redirects to /login; API request gets 401
    r_html = client.get("/", headers={"Accept": "text/html"})
    assert r_html.status_code == 302
    assert "/login" in r_html.headers["Location"]

    r_api = client.get("/api/status", headers={"Accept": "application/json"})
    assert r_api.status_code == 401

    # 2. Cross-origin login POST fails closed with 403
    r_csrf = client.post(
        "/api/login",
        json={"username": "admin", "password": "super-secret-password-2026-ok"},
        headers={"Origin": "https://evil.example.com"},
    )
    assert r_csrf.status_code == 403

    # 3. Empty/oversized credentials fail with 400
    r_empty = client.post("/api/login", json={"username": "", "password": ""}, headers=origin_hdr)
    assert r_empty.status_code == 400

    # 4. Brute-force lockout after 5 bad attempts -> 429
    for _ in range(4):
        r_bad = client.post("/api/login", json={"username": "admin", "password": "wrong-password-1234567890"}, headers=origin_hdr)
        assert r_bad.status_code == 401
    r_lock = client.post("/api/login", json={"username": "admin", "password": "wrong-password-1234567890"}, headers=origin_hdr)
    assert r_lock.status_code == 429

    # Clear lockout and verify valid login issues HttpOnly cookie + blocks open redirects
    with dashboard._LOGIN_LOCK:
        dashboard._LOGIN_FAILURES.clear()
        dashboard._LOGIN_LOCKOUTS.clear()

    r_ok = client.post(
        "/api/login",
        json={"username": "admin", "password": "super-secret-password-2026-ok", "next": "https://evil.com"},
        headers=origin_hdr,
    )
    assert r_ok.status_code == 200
    body = r_ok.get_json()
    assert body["ok"] is True
    assert body["redirect"] == "/"  # Open redirect sanitized to '/'
    cookies_joined = " ".join(r_ok.headers.getlist("Set-Cookie"))
    assert "cb_dash_session=" in cookies_joined
    assert "HttpOnly" in cookies_joined

    # Authenticated session cookie grants access to protected endpoints
    assert client.get("/api/model_health").status_code == 200

    # Logout clears session cookie
    r_out = client.post("/api/logout", headers=origin_hdr)
    assert r_out.status_code == 200
    assert client.get("/api/status").status_code == 401


def test_read_only_mode_allows_scan_and_send_report_but_blocks_kill_switch(monkeypatch):
    _setup_auth_env(monkeypatch)
    token = base64.b64encode(b"admin:super-secret-password-2026-ok").decode("ascii")
    headers = {
        "Authorization": f"Basic {token}",
        "Origin": "https://crypto-ai-bot-v2-dnug.onrender.com",
    }
    client = dashboard.app.test_client()

    r_mail = client.post("/api/send_report", json={"email": "not-an-email"}, headers=headers)
    assert r_mail.status_code == 400
    assert r_mail.get_json()["error"] == "INVALID_FORMAT"

    monkeypatch.setattr(dashboard, "GH_TOKEN", "")
    r_scan = client.post("/api/scan", json={}, headers=headers)
    assert r_scan.status_code == 400

    r_kill = client.post("/api/kill_switch", json={}, headers=headers)
    assert r_kill.status_code == 403
    assert r_kill.get_json()["error"] == "dashboard_read_only"
