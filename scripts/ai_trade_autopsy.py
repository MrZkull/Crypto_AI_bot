#!/usr/bin/env python3
"""
Automated Post-Trade Forensic Autopsy (Strictly Read-Only).

Reads closed intents & lifecycle events from Neon Postgres via cryptobot_ledger_reader,
joins with the nearest daily alt-data snapshot (Deribit DVOL / Hyperliquid OI & funding),
classifies root causes, synthesizes findings via Gemini free tier (with deterministic
fallback), and pushes the JSON report to Render (/api/autopsy-report).
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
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
    req_headers = {"User-Agent": "CryptoAIBot-TradeAutopsy/1.0"}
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


def load_latest_alt_data(archive_dir: Path = Path("data/archives")) -> dict[str, Any]:
    if not archive_dir.exists():
        return {}
    files = sorted(archive_dir.glob("*.json.gz"))
    if not files:
        return {}
    try:
        with gzip.open(files[-1], "rt", encoding="utf-8") as gz:
            data = json.load(gz)
        sources = data.get("sources", {})
        dvol = sources.get("deribit_dvol", {})
        hl = sources.get("hyperliquid_perps", {}).get("coins", {})
        return {
            "snapshot_file": files[-1].name,
            "btc_dvol": dvol.get("BTC", {}).get("index_price"),
            "eth_dvol": dvol.get("ETH", {}).get("index_price"),
            "hyperliquid_funding": {k: v.get("funding") for k, v in hl.items() if isinstance(v, dict)},
        }
    except Exception:
        return {}


def classify_trade_deterministic(trade: dict[str, Any], alt_ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic root-cause classifier guaranteeing consistent baseline buckets."""
    events = trade.get("events", [])
    event_types = [str(e.get("event_type", "")) for e in events]
    has_prot_fail = "PROTECTION_FAILURE" in event_types

    ep = trade.get("entry_price")
    xp = trade.get("exit_price")
    side = str(trade.get("side", "")).upper()
    ret_pct: float | None = None
    if ep is not None and xp is not None:
        try:
            ep_f, xp_f = float(ep), float(xp)
            if ep_f > 0 and xp_f > 0:
                raw = (xp_f - ep_f) / ep_f if side == "BUY" else (ep_f - xp_f) / ep_f
                ret_pct = round(raw * 100.0, 4)
        except (TypeError, ValueError):
            ret_pct = None

    inst = str(trade.get("instrument_id", "UNKNOWN"))
    base_coin = inst.split("_")[0].split("-")[0].upper()
    hl_funding_raw = alt_ctx.get("hyperliquid_funding", {}).get(base_coin)
    hl_funding = float(hl_funding_raw) if hl_funding_raw not in (None, "") else None
    btc_dvol = alt_ctx.get("btc_dvol")

    if has_prot_fail:
        bucket = "PROTECTION_ANOMALY"
        note = "PROTECTION_FAILURE logged during lifecycle; inspect stop-edit/cancel sequencing."
    elif ret_pct is None:
        bucket = "FLAT_EXERCISE"
        note = "Closed and verified flat without entry/exit price columns populated."
    elif ret_pct > 0:
        bucket = "CLEAN_WIN"
        note = f"Realized +{ret_pct:.2f}% with clean flat reconciliation."
    else:
        if hl_funding is not None and ((side == "BUY" and hl_funding > 0.0003) or (side == "SELL" and hl_funding < -0.0003)):
            bucket = "CROWDING_OR_FUNDING"
            note = f"Loss ({ret_pct:.2f}%) entered into crowded {base_coin} funding ({hl_funding:.5f})."
        elif btc_dvol is not None and float(btc_dvol) >= 65.0 and abs(ret_pct) <= 1.2:
            bucket = "STOP_HUNT_OR_VOL"
            note = f"Tight stop-out ({ret_pct:.2f}%) during elevated DVOL ({btc_dvol})."
        else:
            bucket = "DIRECTIONAL_MISS"
            note = f"Realized {ret_pct:.2f}% in normal regime without protection faults."

    return {
        "intent_id": str(trade.get("intent_id", ""))[:8],
        "instrument_id": inst,
        "side": side,
        "filled_quantity": str(trade.get("filled_quantity", "0")),
        "protection_state": str(trade.get("protection_state", "")),
        "return_pct": ret_pct,
        "root_cause": bucket,
        "event_count": len(events),
        "note": note,
        "updated_at": trade.get("updated_at"),
    }


def fetch_closed_trades_readonly(dsn: str, limit: int = 15) -> tuple[str, list[dict[str, Any]], str | None]:
    """Read-only Neon query with dynamic column discovery so schema variations never crash."""
    if not dsn:
        return "SKIPPED", [], "X01_LEDGER_READER_DSN not configured"
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        return "ERROR", [], f"psycopg unavailable: {exc}"

    clean_dsn = dsn.strip().strip("'").strip('"')
    try:
        with psycopg.connect(clean_dsn, row_factory=dict_row, connect_timeout=12) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_name = 'order_intents'
                    """
                )
                cols = {r["column_name"] for r in cur.fetchall()}
                wanted = [
                    "intent_id", "instrument_id", "side", "reduce_only", "state",
                    "filled_quantity", "average_fill_price", "protection_state",
                    "payload_json", "updated_at", "entry_price", "exit_price",
                ]
                selected = [c for c in wanted if c in cols]
                if "intent_id" not in selected:
                    return "ERROR", [], "order_intents table missing expected columns"

                order_col = "updated_at" if "updated_at" in selected else "intent_id"
                cur.execute(
                    f"""
                    SELECT {', '.join(selected)}
                    FROM order_intents
                    WHERE reduce_only = FALSE
                      AND protection_state IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED')
                      AND CAST(filled_quantity AS NUMERIC) > 0
                    ORDER BY {order_col} DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
                rows = cur.fetchall()

                cur.execute(
                    """
                    SELECT table_name FROM information_schema.tables
                    WHERE table_schema = current_schema()
                      AND table_name IN ('order_events', 'execution_exit_links', 'execution_protection_links')
                    """
                )
                existing_tables = {r["table_name"] for r in cur.fetchall()}
                has_events = "order_events" in existing_tables
                has_exit_links = "execution_exit_links" in existing_tables
                has_prot_links = "execution_protection_links" in existing_tables

                for r in rows:
                    if has_events:
                        cur.execute(
                            """
                            SELECT event_type, state, payload_json, created_at
                            FROM order_events
                            WHERE intent_id = %s
                            ORDER BY created_at DESC
                            LIMIT 12
                            """,
                            (r["intent_id"],),
                        )
                        r["events"] = cur.fetchall()
                    else:
                        r["events"] = []

                    # Resolve entry_price from average_fill_price if entry_price column absent
                    if r.get("entry_price") is None and r.get("average_fill_price") is not None:
                        r["entry_price"] = r["average_fill_price"]

                    # Resolve exit_price from linked filled child intents or resolved event payload,
                    # excluding synthetic/placeholder backfills (excluded_from_stats=True).
                    if r.get("exit_price") is None:
                        excluded = False
                        try:
                            p_payload = json.loads(r.get("payload_json") or "{}") if isinstance(r.get("payload_json"), str) else (r.get("payload_json") or {})
                            if p_payload.get("excluded_from_stats") is True:
                                excluded = True
                        except Exception:
                            pass

                        for ev in r["events"]:
                            try:
                                ev_p = json.loads(ev.get("payload_json") or "{}") if isinstance(ev.get("payload_json"), str) else (ev.get("payload_json") or {})
                            except Exception:
                                ev_p = {}
                            if ev_p.get("excluded_from_stats") is True or ev_p.get("price_source") == "deribit_public_mark_reference":
                                excluded = True
                            if not excluded and ev_p.get("exit_price") not in (None, ""):
                                r["exit_price"] = ev_p["exit_price"]
                                break

                        if not excluded and r.get("exit_price") is None and (has_exit_links or has_prot_links):
                            child_rows = []
                            if has_exit_links:
                                cur.execute(
                                    """
                                    SELECT c.average_fill_price, c.filled_quantity
                                    FROM execution_exit_links l
                                    JOIN order_intents c ON c.intent_id = l.exit_intent_id
                                    WHERE l.parent_intent_id = %s
                                      AND c.average_fill_price IS NOT NULL
                                      AND CAST(c.filled_quantity AS NUMERIC) > 0
                                    ORDER BY c.updated_at DESC
                                    """,
                                    (r["intent_id"],),
                                )
                                child_rows.extend(cur.fetchall())
                            if not child_rows and has_prot_links:
                                cur.execute(
                                    """
                                    SELECT c.average_fill_price, c.filled_quantity
                                    FROM execution_protection_links l
                                    JOIN order_intents c ON c.intent_id = l.protective_intent_id
                                    WHERE l.parent_intent_id = %s
                                      AND c.average_fill_price IS NOT NULL
                                      AND CAST(c.filled_quantity AS NUMERIC) > 0
                                    ORDER BY c.updated_at DESC
                                    """,
                                    (r["intent_id"],),
                                )
                                child_rows.extend(cur.fetchall())
                            num, den = 0.0, 0.0
                            for cr in child_rows:
                                try:
                                    px_c = float(cr["average_fill_price"])
                                    q_c = float(cr["filled_quantity"])
                                    if px_c > 0 and q_c > 0:
                                        num += px_c * q_c
                                        den += q_c
                                except (TypeError, ValueError):
                                    pass
                            if den > 0:
                                r["exit_price"] = round(num / den, 8)
                return "OK", rows, None
    except Exception as exc:
        return "ERROR", [], f"Neon read-only autopsy query failed: {exc}"


def build_autopsy_report(
    status: str,
    raw_trades: list[dict[str, Any]],
    alt_ctx: dict[str, Any],
    error_reason: str | None = None,
    api_key: str = "",
    model: str = "gemini-3.8-flash",
) -> dict[str, Any]:
    audited = [classify_trade_deterministic(t, alt_ctx) for t in raw_trades]
    buckets: dict[str, int] = {}
    for a in audited:
        b = a["root_cause"]
        buckets[b] = buckets.get(b, 0) + 1

    priced = [a["return_pct"] for a in audited if a["return_pct"] is not None]
    wins = sum(1 for r in priced if r > 0)
    win_rate = round((wins / len(priced)) * 100.0, 1) if priced else None

    loss_buckets = {k: v for k, v in buckets.items() if k not in ("CLEAN_WIN", "FLAT_EXERCISE")}
    dominant = max(loss_buckets.items(), key=lambda kv: kv[1])[0] if loss_buckets else "NONE"

    summary = {
        "status": status,
        "error": error_reason,
        "trades_analyzed": len(audited),
        "priced_trades": len(priced),
        "win_rate_pct": win_rate,
        "dominant_failure_mode": dominant,
        "bucket_counts": buckets,
        "headline": (
            f"Analyzed {len(audited)} closed trades; dominant issue: {dominant}."
            if audited else (error_reason or "No closed trades available for autopsy yet.")
        ),
        "research_recommendation": (
            "Inspect PROTECTION_FAILURE sequences in offline replay before tightening stops."
            if dominant == "PROTECTION_ANOMALY"
            else "Accumulate more priced live fills and test DVOL/funding veto in offline walk-forward."
        ),
        "engine": "deterministic_forensics",
    }

    if api_key and audited:
        prompt = (
            "You are a quantitative post-trade forensic analyst for Crypto_AI_bot (strictly read-only, offline).\n"
            "Review these classified closed trades and alt-data context. Identify the single highest-impact failure mode "
            "and propose ONE falsifiable offline research test (never suggest live execution overrides).\n"
            'Return ONLY valid JSON: {"headline":"1 concise sentence","research_recommendation":"1 concrete offline test"}\n\n'
            f"DATA:\n{json.dumps({'summary': summary, 'alt_data': alt_ctx, 'trades': audited[:10]}, default=str)}"
        )
        last_err = ""
        for cand in list(dict.fromkeys([model, "gemini-3.5-flash-lite"])):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent?key={urllib.parse.quote(api_key)}"
            code, resp = _http_json(
                url,
                payload={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"},
                },
                timeout=20.0,
            )
            if code == 200 and isinstance(resp, dict):
                try:
                    parsed = json.loads(resp["candidates"][0]["content"]["parts"][0]["text"])
                    if parsed.get("headline"):
                        summary["headline"] = str(parsed["headline"])
                    if parsed.get("research_recommendation"):
                        summary["research_recommendation"] = str(parsed["research_recommendation"])
                    summary["engine"] = f"gemini:{cand}"
                    last_err = ""
                    break
                except Exception as exc:
                    last_err = f"{cand}:parse_error:{exc}"
            else:
                last_err = f"{cand}:HTTP_{code}"
        if last_err:
            print(f"Gemini autopsy fallback triggered ({last_err}); using deterministic forensics.")
    return {
        "timestamp_utc": _utc_now().isoformat(),
        "summary": summary,
        "alt_data_context": alt_ctx,
        "trades": audited[:10],
    }


def format_autopsy_telegram_html(report: dict[str, Any]) -> str:
    s = report.get("summary", {})
    now_utc = _utc_now()
    now_ist = now_utc + timedelta(hours=5, minutes=30)
    ts_line = f"{now_ist.strftime('%Y-%m-%d %H:%M IST')} ({now_utc.strftime('%H:%M UTC')})"
    buckets = s.get("bucket_counts", {})
    bucket_str = ", ".join(f"{k}:{v}" for k, v in buckets.items()) if buckets else "none"
    wr = f"{s['win_rate_pct']}%" if s.get("win_rate_pct") is not None else "n/a"

    lines = [
        "\U0001f52c <b>POST-TRADE FORENSIC AUTOPSY</b>",
        f"<b>Time:</b> <code>{ts_line}</code>",
        f"<b>Engine:</b> <code>{html.escape(str(s.get('engine', 'deterministic')))}</code>",
        "",
        f"\u2022 Trades Analyzed: <code>{s.get('trades_analyzed', 0)}</code> | Win Rate: <code>{wr}</code>",
        f"\u2022 Dominant Issue: <code>{html.escape(str(s.get('dominant_failure_mode', 'NONE')))}</code>",
        f"\u2022 Buckets: <code>{html.escape(bucket_str)}</code>",
        "",
        f"\U0001f9e0 <b>Headline:</b> {html.escape(str(s.get('headline', '')))}",
        f"\U0001f3af <b>Offline Research Idea:</b> <code>{html.escape(str(s.get('research_recommendation', '')))}</code>",
    ]
    return "\n".join(lines)




def save_report_to_gist(filename: str, report: dict[str, Any], gist_id: str, token: str) -> tuple[bool, int]:
    """Persist JSON report to a private GitHub Gist so Render survives spin-downs & deploys."""
    if not gist_id or not token:
        return False, 0
    url = f"https://api.github.com/gists/{urllib.parse.quote(gist_id)}"
    body = json.dumps({"files": {filename: {"content": json.dumps(report, indent=2, default=str)}}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
            "User-Agent": "CryptoAIBot-TradeAutopsy/1.1",
        },
        method="PATCH",
    )
    try:
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return resp.status in (200, 201), resp.status
    except urllib.error.HTTPError as exc:
        return False, exc.code
    except Exception:
        return False, 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run read-only Post-Trade Forensic Autopsy.")
    parser.add_argument("--output", default="autopsy_report.json")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--notify", action="store_true", help="Send Telegram autopsy digest.")
    args = parser.parse_args()

    alt_ctx = load_latest_alt_data()
    status, rows, err = fetch_closed_trades_readonly(os.getenv("X01_LEDGER_READER_DSN", ""), limit=args.limit)
    report = build_autopsy_report(
        status=status,
        raw_trades=rows,
        alt_ctx=alt_ctx,
        error_reason=err,
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=os.getenv("GEMINI_WATCHER_MODEL", "gemini-3.8-flash").strip(),
    )
    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))

    push_url = os.getenv("RENDER_AUTOPSY_PUSH_URL", "https://crypto-ai-bot-v2-dnug.onrender.com/api/autopsy-report").strip()
    secret = os.getenv("EYE_WEBHOOK_SECRET", "").strip()
    if push_url:
        headers = {"X-Eye-Secret": secret} if secret else {}
        code, _ = _http_json(push_url, headers=headers, payload=report, timeout=12.0)
        print(f"Autopsy dashboard pushed: {code in (200, 201, 204)} (HTTP {code})")
    gist_ok, gist_code = save_report_to_gist(
        "autopsy_report.json",
        report,
        gist_id=os.getenv("AI_STATE_GIST_ID", "").strip(),
        token=os.getenv("AI_STATE_GIST_TOKEN", "").strip(),
    )
    if os.getenv("AI_STATE_GIST_ID", "").strip():
        print(f"Autopsy Gist persisted: {gist_ok} (HTTP {gist_code})")

    has_anomaly = report["summary"].get("dominant_failure_mode") == "PROTECTION_ANOMALY"
    if args.notify or has_anomaly:
        token = os.getenv("TELEGRAM_TOKEN", "").strip()
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        if token and chat_id:
            code, _ = _http_json(
                f"https://api.telegram.org/bot{token}/sendMessage",
                payload={
                    "chat_id": chat_id,
                    "text": format_autopsy_telegram_html(report),
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
            )
            print(f"Autopsy Telegram dispatched: {code == 200}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
