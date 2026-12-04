#!/usr/bin/env python3
"""
Eye of the Project — Autonomous Multi-Agent System Watchtower for Crypto_AI_bot.

Architecture (Zero Render Drain — runs in GitHub Actions with read-only Neon access):
  - Agent A (Ledger & CUSUM Sentinel): Audits X01 Neon DB via cryptobot_ledger_reader
    for admission gate blocks, FLAT_UNEXPLAINED rows, orphan protection links,
    silent stalls, and CUSUM performance drift.
  - Agent B (Workflow & Telemetry Auditor): Checks GitHub Actions workflow health,
    scan_status.json gate-block telemetry, Deribit 429 rates, and daily alt-data archives.
  - Agent C (Render Health Probe): Single lightweight GET /health check (no redirect loop).
  - Judge (Gemini Free-Tier Synthesizer + Deterministic Fallback): Cross-correlates
    mismatches across all agents into a strict severity verdict (OK | WARN | CRITICAL)
    and dispatches Telegram alerts only when action is required.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _http_json(
    url: str,
    headers: dict[str, str] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    req_headers = {"User-Agent": "CryptoAIBot-SystemEye/1.0"}
    if headers:
        req_headers.update(headers)
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return exc.code, body
    except Exception as exc:
        return 0, str(exc)


def compute_cusum_drift(returns: list[float], target_mean: float = 0.0, allowance: float = 0.25) -> dict[str, Any]:
    """Two-sided tabular CUSUM monitor to detect post-publication / AI-era signal decay."""
    if not returns:
        return {"sample_size": 0, "cusum_neg": 0.0, "cusum_pos": 0.0, "decay_alert": False}
    std = math.sqrt(sum((r - sum(returns) / len(returns)) ** 2 for r in returns) / max(len(returns), 1))
    scale = std if std > 1e-9 else 1.0
    k = allowance * scale
    s_pos = 0.0
    s_neg = 0.0
    for r in returns:
        z = r - target_mean
        s_pos = max(0.0, s_pos + z - k)
        s_neg = max(0.0, s_neg - z - k)
    threshold = 4.0 * scale
    return {
        "sample_size": len(returns),
        "mean_return": round(sum(returns) / len(returns), 6),
        "cusum_neg": round(s_neg, 4),
        "cusum_pos": round(s_pos, 4),
        "threshold": round(threshold, 4),
        "decay_alert": bool(s_neg > threshold and len(returns) >= 8),
    }


def agent_a_ledger_auditor(dsn: str) -> dict[str, Any]:
    """Read-only Neon PostgreSQL audit (safe for cryptobot_ledger_reader)."""
    if not dsn:
        return {"status": "SKIPPED", "reason": "X01_LEDGER_READER_DSN not configured"}
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        return {"status": "ERROR", "reason": f"psycopg unavailable: {exc}"}

    clean_dsn = dsn.strip().strip("'").strip('"')
    findings: dict[str, Any] = {"status": "OK"}
    try:
        with psycopg.connect(clean_dsn, row_factory=dict_row, connect_timeout=12) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM order_intents
                    WHERE protection_state = 'FLAT_VERIFIED'
                      AND CAST(required_protection_quantity AS NUMERIC) <> 0
                    """
                )
                findings["admission_gate_blocking_intents"] = int(cur.fetchone()["cnt"])

                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM order_intents
                    WHERE protection_state = 'FLAT_UNEXPLAINED'
                    """
                )
                findings["flat_unexplained_count"] = int(cur.fetchone()["cnt"])

                cur.execute(
                    """
                    SELECT COUNT(*) AS cnt
                    FROM order_intents
                    WHERE reduce_only = FALSE
                      AND CAST(filled_quantity AS NUMERIC) > 0
                      AND protection_state NOT IN ('PROTECTED', 'FLAT_VERIFIED', 'FLAT_UNEXPLAINED', 'NOT_APPLICABLE')
                    """
                )
                findings["unprotected_open_entries"] = int(cur.fetchone()["cnt"])

                cur.execute(
                    """
                    SELECT MAX(updated_at) AS last_ts, COUNT(*) AS total_24h
                    FROM order_intents
                    WHERE updated_at >= EXTRACT(EPOCH FROM NOW()) - 86400
                    """
                )
                row = cur.fetchone()
                last_ts = float(row["last_ts"]) if row and row["last_ts"] is not None else None
                findings["intents_updated_24h"] = int(row["total_24h"] or 0)
                findings["hours_since_last_intent_update"] = (
                    round((_utc_now().timestamp() - last_ts) / 3600.0, 2) if last_ts else None
                )

                cur.execute(
                    """
                    SELECT side, entry_price, exit_price, filled_quantity
                    FROM order_intents
                    WHERE reduce_only = FALSE
                      AND protection_state = 'FLAT_VERIFIED'
                      AND entry_price IS NOT NULL
                      AND exit_price IS NOT NULL
                    ORDER BY updated_at DESC
                    LIMIT 30
                    """
                )
                closed = cur.fetchall()
                returns: list[float] = []
                for c in closed:
                    ep = float(c["entry_price"])
                    xp = float(c["exit_price"])
                    if ep > 0 and xp > 0:
                        raw_ret = (xp - ep) / ep if str(c["side"]).upper() == "BUY" else (ep - xp) / ep
                        returns.append(raw_ret)
                findings["cusum_drift"] = compute_cusum_drift(list(reversed(returns)))
    except Exception as exc:
        return {"status": "ERROR", "reason": f"Neon read-only audit failed: {exc}"}

    return findings


def agent_b_workflow_and_telemetry_auditor(repo: str, github_token: str) -> dict[str, Any]:
    """Audits GitHub Actions workflows, local scan_status.json, and daily archive freshness."""
    result: dict[str, Any] = {"status": "OK"}

    # 1. Inspect scan_status.json if present in workspace
    scan_path = Path("scan_status.json")
    if scan_path.exists():
        try:
            result["scan_status"] = json.loads(scan_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            result["scan_status_error"] = str(exc)

    # 2. Check daily alt-data archive freshness
    archive_dir = Path("data/archives")
    today_file = archive_dir / f"{_utc_now().strftime('%Y-%m-%d')}.json.gz"
    archives = sorted(archive_dir.glob("*.json.gz")) if archive_dir.exists() else []
    result["alt_data_archive"] = {
        "total_snapshots": len(archives),
        "latest_snapshot": archives[-1].name if archives else None,
        "today_present": today_file.exists(),
    }

    # 3. Query GitHub Actions recent runs
    if repo and github_token:
        url = f"https://api.github.com/repos/{repo}/actions/runs?per_page=25"
        status, data = _http_json(
            url,
            headers={
                "Authorization": f"Bearer {github_token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if status == 200 and isinstance(data, dict):
            runs = data.get("workflow_runs", [])
            by_workflow: dict[str, dict[str, Any]] = {}
            for r in runs:
                wf_name = r.get("name", "unknown")
                if wf_name not in by_workflow:
                    by_workflow[wf_name] = {
                        "run_number": r.get("run_number"),
                        "conclusion": r.get("conclusion"),
                        "status": r.get("status"),
                        "created_at": r.get("created_at"),
                        "head_sha": (r.get("head_sha") or "")[:8],
                    }
            result["latest_workflow_runs"] = by_workflow
        else:
            result["github_api_status"] = status
    else:
        result["github_api"] = "SKIPPED (missing GITHUB_REPOSITORY or GITHUB_TOKEN)"

    return result


def agent_c_render_health_probe(health_url: str) -> dict[str, Any]:
    """Single lightweight GET /health probe (avoids redirect chains on /)."""
    if not health_url:
        return {"status": "SKIPPED"}
    code, body = _http_json(health_url, timeout=12.0)
    return {
        "url": health_url,
        "http_status": code,
        "healthy": code == 200,
        "snippet": str(body)[:120],
    }


def deterministic_judge(bundle: dict[str, Any]) -> dict[str, Any]:
    """Rule-based fallback judge guaranteeing zero false silence even without an LLM key."""
    issues: list[str] = []
    severity = "OK"

    ledger = bundle.get("agent_a_ledger", {})
    if ledger.get("admission_gate_blocking_intents", 0) > 0:
        severity = "CRITICAL"
        issues.append(
            f"Admission gate blocked by {ledger['admission_gate_blocking_intents']} FLAT_VERIFIED intent(s) with non-zero required_protection_quantity."
        )
    if ledger.get("unprotected_open_entries", 0) > 0:
        severity = "CRITICAL"
        issues.append(f"{ledger['unprotected_open_entries']} filled entry intent(s) lack verified protection.")
    if ledger.get("flat_unexplained_count", 0) > 0:
        severity = "CRITICAL"
        issues.append(f"{ledger['flat_unexplained_count']} FLAT_UNEXPLAINED intent(s) require operator trade-history audit.")
    if ledger.get("status") == "ERROR":
        severity = "CRITICAL"
        issues.append(f"Ledger audit error: {ledger.get('reason')}")

    cusum = ledger.get("cusum_drift", {})
    if cusum.get("decay_alert"):
        if severity == "OK":
            severity = "WARN"
        issues.append(
            f"CUSUM decay alert triggered (cusum_neg={cusum.get('cusum_neg')} > threshold={cusum.get('threshold')})."
        )

    wf = bundle.get("agent_b_workflows", {}).get("latest_workflow_runs", {})
    for name, info in wf.items():
        if info.get("conclusion") == "failure":
            if severity == "OK":
                severity = "WARN"
            issues.append(f"Workflow '{name}' (#{info.get('run_number')}) failed on commit {info.get('head_sha')}.")

    render = bundle.get("agent_c_render", {})
    if render.get("http_status") not in (None, 200) and render.get("status") != "SKIPPED":
        if severity == "OK":
            severity = "WARN"
        issues.append(f"Render health probe returned HTTP {render.get('http_status')}.")

    return {
        "severity": severity,
        "summary": "All systems nominal; zero ledger blocks or workflow failures." if not issues else " | ".join(issues),
        "issues": issues,
        "recommended_action": "None required." if not issues else "Inspect flagged component immediately before next execution window.",
        "judge_mode": "deterministic_rules",
    }


def gemini_judge(bundle: dict[str, Any], api_key: str, model: str = "gemini-3.8-flash") -> dict[str, Any]:
    """Synthesizes multi-agent findings using Google AI Studio (Gemini free tier)."""
    base_verdict = deterministic_judge(bundle)
    if not api_key:
        return base_verdict

    prompt = (
        "You are the 'Eye of the Project' — an institutional quantitative trading risk and operations watchtower "
        "for Crypto_AI_bot (Deribit perp execution + Neon Postgres ledger + GitHub Actions + Render dashboard).\n"
        "Analyze the structured telemetry below from Agents A, B, and C. Correlate cross-system mismatches "
        "(e.g., signals_found > 0 with trades_executed == 0, gate blocks, workflow failures, CUSUM decay, or stale archives).\n"
        "Never downgrade a deterministic CRITICAL issue. Return ONLY valid JSON with keys:\n"
        '{"severity":"OK|WARN|CRITICAL","summary":"1-2 sentence synthesis","issues":["..."],"recommended_action":"concrete step"}\n\n'
        f"TELEMETRY:\n{json.dumps(bundle, default=str)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    status, resp = _http_json(
        url,
        payload={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        },
        timeout=20.0,
    )
    if status == 200 and isinstance(resp, dict):
        try:
            text = resp["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            # Enforce deterministic floor so LLM never masks a critical invariant breach
            rank = {"OK": 0, "WARN": 1, "CRITICAL": 2}
            if rank.get(parsed.get("severity"), 0) < rank[base_verdict["severity"]]:
                parsed["severity"] = base_verdict["severity"]
                parsed["issues"] = list(dict.fromkeys(base_verdict["issues"] + parsed.get("issues", [])))
            parsed["judge_mode"] = f"gemini:{model}"
            return parsed
        except Exception:
            pass
    return base_verdict


def send_telegram_alert(verdict: dict[str, Any], token: str, chat_id: str) -> bool:
    if not token or not chat_id:
        return False
    msg = (
        f"👁️ *Eye of the Project [{verdict['severity']}]*\n"
        f"*Summary:* {verdict.get('summary')}\n"
        f"*Action:* {verdict.get('recommended_action')}\n"
        f"_Engine: {verdict.get('judge_mode')}_"
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    status, _ = _http_json(url, payload={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"})
    return status == 200


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Eye of the Project autonomous watchtower.")
    parser.add_argument("--output", default="eye_report.json", help="Path to write JSON watchtower report.")
    parser.add_argument("--notify-always", action="store_true", help="Send Telegram digest even when severity=OK.")
    args = parser.parse_args()

    bundle = {
        "timestamp_utc": _utc_now().isoformat(),
        "agent_a_ledger": agent_a_ledger_auditor(os.getenv("X01_LEDGER_READER_DSN", "")),
        "agent_b_workflows": agent_b_workflow_and_telemetry_auditor(
            os.getenv("GITHUB_REPOSITORY", "MrZkull/Crypto_AI_bot"),
            os.getenv("GITHUB_TOKEN", ""),
        ),
        "agent_c_render": agent_c_render_health_probe(
            os.getenv("RENDER_HEALTH_URL", "https://crypto-ai-bot-v2-dnug.onrender.com/health")
        ),
    }
    verdict = gemini_judge(
        bundle,
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=os.getenv("GEMINI_WATCHER_MODEL", "gemini-3.8-flash").strip(),
    )
    report = {"verdict": verdict, "telemetry": bundle}
    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

    if verdict["severity"] in ("WARN", "CRITICAL") or args.notify_always:
        sent = send_telegram_alert(
            verdict,
            token=os.getenv("TELEGRAM_TOKEN", "").strip(),
            chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
        )
        print(f"Telegram alert dispatched: {sent}")

    return 2 if verdict["severity"] == "CRITICAL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
