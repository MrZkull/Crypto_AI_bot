#!/usr/bin/env python3
"""F09 signal-funnel diagnostic: WHY did N days produce 0 trades?  READ-ONLY.

Replays your own logged per-symbol decisions (f09_forward_symbol_decisions) through each gate in the
order the live evaluator applies them and reports how many candidate breakouts each gate removed,
plus how far price was from triggering and whether 4H cycles were missed (the evaluator only looks
at the LATEST closed bar, so a missed cycle is a permanently missed breakout).

Usage (PowerShell):
  $env:X01_LEDGER_READER_DSN = "<read-only dsn>"      # never paste the DSN into chat or logs
  py -3 scripts\\f09_funnel_report.py --days 20
  py -3 scripts\\f09_funnel_report.py --csv decisions.csv --max-fz 2.0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import socket
import time
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

FOUR_H_MS = 4 * 3600 * 1000
PRE_GATE_PREFIXES = ("SKIP_ZERO_VOLUME_BAR", "SKIP_YOUNG_COIN", "SKIP_OUTSIDE_TOP", "SKIP_INDICATORS_NOT_READY")


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def infer_max_fz(rows: Iterable[Mapping[str, Any]]) -> float | None:
    for r in rows:
        m = re.search(r">=\s*([0-9]*\.?[0-9]+)", str(r.get("reason_code") or "")) if str(r.get("reason_code") or "").startswith("SKIP_FUNDING_CROWDED") else None
        if m:
            return float(m.group(1))
    return None


def deduplicate_decisions(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """De-duplicate logged symbol-decisions by (instrument_name/symbol, bar_timestamp_ms), keeping latest row."""
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        inst = str(item.get("instrument_name") or item.get("symbol") or "").strip()
        try:
            bts = int(item.get("bar_timestamp_ms") or 0)
        except (TypeError, ValueError):
            bts = 0
        if not inst or bts <= 0:
            passthrough.append(item)
            continue
        key = (inst, bts)
        prev = seen.get(key)
        cur_ord = (str(item.get("created_at_utc") or ""), int(item.get("decision_id") or 0), str(item.get("cycle_id") or ""))
        prev_ord = (str(prev.get("created_at_utc") or ""), int(prev.get("decision_id") or 0), str(prev.get("cycle_id") or "")) if prev is not None else ()
        if prev is None or cur_ord >= prev_ord:
            seen[key] = item
    out = sorted(seen.values(), key=lambda x: (int(x.get("bar_timestamp_ms") or 0), str(x.get("symbol") or "")))
    return out + passthrough


def diagnose_post_signal_blockers(
    decisions: Sequence[Mapping[str, Any]],
    cycles_by_id: Mapping[str, Mapping[str, Any]],
    *,
    conversion_target_pct: float = 50.0,
) -> dict[str, Any]:
    """Trace every SIGNAL_* or MISSED_ENTRY_WINDOW decision to its cycle payload post-signal blocker."""
    signal_rows: list[dict[str, Any]] = []
    blocker_counts: Counter[str] = Counter()
    executed_total = 0

    for d in decisions:
        dec = str(d.get("decision") or "")
        rc = str(d.get("reason_code") or "")
        if not dec.startswith("SIGNAL_") and rc != "MISSED_ENTRY_WINDOW":
            continue
        cid = str(d.get("cycle_id") or "")
        cyc = cycles_by_id.get(cid) or {}
        c_status = str(cyc.get("status") or "UNKNOWN")
        c_exec = int(cyc.get("executed_count") or 0)
        sym = str(d.get("symbol") or "")
        inst = str(d.get("instrument_name") or "")

        payload_raw = cyc.get("payload_json")
        payload: dict[str, Any] = {}
        if isinstance(payload_raw, Mapping):
            payload = dict(payload_raw)
        elif isinstance(payload_raw, str) and payload_raw.strip():
            try:
                payload = json.loads(payload_raw)
            except Exception:
                payload = {}

        blocker = "UNKNOWN_NOT_IN_CYCLE_PAYLOAD"
        planned = payload.get("planned_orders") or payload.get("planned") or []
        dr = payload.get("daily_risk_guard") or payload.get("daily_risk") or {}
        if rc == "MISSED_ENTRY_WINDOW":
            blocker = "MISSED_ENTRY_WINDOW"
        elif c_exec > 0:
            blocker = "EXECUTED_OR_PARTIAL_CYCLE"
        else:
            matched = next(
                (p for p in planned if isinstance(p, Mapping) and str(p.get("symbol") or "") == sym),
                None,
            )
            if matched is not None:
                if matched.get("admitted") and matched.get("submitted"):
                    blocker = "SUBMITTED"
                else:
                    reasons = matched.get("reasons") or []
                    blocker = "|".join(str(x) for x in reasons) if reasons else "PLANNED_REJECTED_UNSPECIFIED"
            elif payload.get("allow_live_orders") is False:
                blocker = "DRY_RUN_NO_LIVE_ORDERS"
            elif (dr.get("enforced") and dr.get("allowed") is False) or dr.get("blocked") or c_status.startswith("HALT") or "DAILY_RISK" in c_status:
                dr_reason = dr.get("reason") or c_status
                blocker = f"DAILY_RISK_BLOCKED:{dr_reason}"
            elif rc not in {"DONCHIAN_BREAKOUT_REGIME_ALIGNED", ""}:
                blocker = rc
            elif payload and int(payload.get("open_positions_count") or cyc.get("open_positions_count") or 0) >= int(payload.get("max_positions") or 8):
                blocker = "MAX_CONCURRENT_POSITIONS"
            elif cyc:
                blocker = f"CYCLE_NO_ORDER:{c_status}"

        if blocker in {"SUBMITTED", "EXECUTED_OR_PARTIAL_CYCLE"} and c_exec > 0:
            executed_total += 1
        blocker_counts[blocker] += 1
        signal_rows.append({
            "bar_timestamp_ms": int(d.get("bar_timestamp_ms") or 0),
            "symbol": sym,
            "instrument_name": inst,
            "decision": dec,
            "reason_code": rc,
            "cycle_id": cid,
            "cycle_status": c_status,
            "cycle_executed": c_exec,
            "testnet_mark": _f(d.get("testnet_mark")),
            "basis_drift_pct": _f(d.get("basis_drift_pct")),
            "post_signal_blocker": blocker,
        })

    n_sig = len(signal_rows)
    conv_pct = round(100.0 * executed_total / n_sig, 2) if n_sig else None
    return {
        "signals_total": n_sig,
        "signals_executed": executed_total,
        "conversion_rate_pct": conv_pct,
        "conversion_target_pct": conversion_target_pct,
        "conversion_meets_target": (conv_pct >= conversion_target_pct) if conv_pct is not None else None,
        "blocker_histogram": dict(blocker_counts.most_common()),
        "details": signal_rows,
    }


def compute_funnel(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_fz: float | None = None,
    dedup: bool = True,
) -> dict[str, Any]:
    """Pure function: rows are decision dicts. Returns deduplicated stage counts, per-gate losses and closest approaches."""
    raw_count = len(rows)
    work_rows = deduplicate_decisions(rows) if dedup else list(rows)
    max_fz = max_fz if max_fz is not None else infer_max_fz(work_rows)
    stages = Counter()
    lost = Counter()
    reasons = Counter()
    closest: dict[str, float] = {}
    for r in work_rows:
        stages["rows"] += 1
        code = str(r.get("reason_code") or "")
        reasons[code.split(":")[0] or str(r.get("decision"))] += 1
        if code.startswith(PRE_GATE_PREFIXES):
            continue
        stages["eligible"] += 1
        if code.startswith("HOLD_") or ("FUNDING" in code and not code.startswith("SKIP_FUNDING_CROWDED")):
            stages["funding_data_invalid"] += 1
            continue
        close, dh, dl, atr = _f(r.get("mainnet_close")), _f(r.get("donchian_high")), _f(r.get("donchian_low")), _f(r.get("atr"))
        p200, b200, fz = _f(r.get("price_vs_ema200")), _f(r.get("btc_ema200")), _f(r.get("funding_zscore_72h"))
        if None in (close, dh, dl, atr) or atr <= 0:
            continue
        sym = str(r.get("symbol") or r.get("instrument_name") or "?")
        to_long, to_short = (dh - close) / atr, (close - dl) / atr
        d = min(x for x in (to_long, to_short) if x is not None)
        closest[sym] = min(closest.get(sym, math.inf), max(d, 0.0))
        side = "BUY" if close > dh else ("SELL" if close < dl else None)
        if side is None:
            continue
        stages["raw_breakout"] += 1
        stages[f"raw_breakout_{side}"] += 1
        coin_ok = p200 is not None and ((side == "BUY" and p200 > 0) or (side == "SELL" and p200 < 0))
        btc_ok = b200 is not None and ((side == "BUY" and b200 > 0) or (side == "SELL" and b200 < 0))
        if not coin_ok:
            lost[f"coin_ema200_{side}"] += 1
            continue
        stages["after_coin_ema"] += 1
        if not btc_ok:
            lost[f"btc_regime_{side}"] += 1
            continue
        stages["after_btc_regime"] += 1
        if fz is not None and max_fz is not None and abs(fz) >= max_fz:
            lost[f"funding_crowded_{side}"] += 1
            continue
        stages["signals"] += 1
    actual = sum(1 for r in work_rows if str(r.get("decision") or "").startswith("SIGNAL_"))
    return {
        "raw_rows": raw_count,
        "unique_rows": len(work_rows),
        "duplicate_rows_removed": raw_count - len(work_rows),
        "max_fz_used": max_fz,
        "stages": dict(stages),
        "lost_by_gate": dict(lost),
        "reason_histogram": dict(reasons.most_common()),
        "logged_signals": actual,
        "closest_approach_atr": {k: round(v, 2) for k, v in sorted(closest.items(), key=lambda kv: kv[1])},
    }


def cycle_coverage(bar_timestamps_ms: Iterable[int], *, window_days: float) -> dict[str, Any]:
    """Distinct 4H bars evaluated vs expected; reports BOTH window coverage and observed-span coverage."""
    from datetime import datetime, timezone

    bars = sorted({int(t) for t in bar_timestamps_ms if int(t or 0) > 0})
    expected = int(window_days * 6)
    gaps = []
    for a, b in zip(bars, bars[1:]):
        if b - a > FOUR_H_MS:
            gaps.append({"after_bar_ms": a, "missed_bars": int((b - a) // FOUR_H_MS - 1)})
    missed = sum(g["missed_bars"] for g in gaps)
    span_days = round((bars[-1] - bars[0]) / 86_400_000.0, 2) if len(bars) >= 2 else 0.0
    expected_in_span = int((bars[-1] - bars[0]) // FOUR_H_MS) + 1 if len(bars) >= 2 else len(bars)
    first_utc = datetime.fromtimestamp(bars[0] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if bars else None
    last_utc = datetime.fromtimestamp(bars[-1] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if bars else None
    return {
        "bars_evaluated": len(bars),
        "bars_expected_approx": expected,
        "first_bar_utc": first_utc,
        "last_bar_utc": last_utc,
        "observed_span_days": span_days,
        "expected_in_observed_span": expected_in_span,
        "span_coverage_pct": round(100.0 * len(bars) / expected_in_span, 1) if expected_in_span else None,
        "missed_bars_in_gaps": missed,
        "coverage_pct": round(100.0 * len(bars) / expected, 1) if expected else None,
        "gaps": gaps[:20],
    }


def _resolve_ipv4_doh(hostname: str) -> str | None:
    try:
        import requests
        r = requests.get(
            "https://1.1.1.1/dns-query",
            params={"name": hostname, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=10,
        ).json()
        for ans in (r.get("Answer") or []):
            if ans.get("type") == 1 and ans.get("data"):
                return str(ans["data"]).strip()
    except Exception:
        return None
    return None


def _load_db(days: float, account_id: str, dsn_env: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    import psycopg
    from psycopg.rows import dict_row
    dsn = os.getenv(dsn_env, "").strip().strip("'").strip('"')
    if not dsn:
        raise SystemExit(f"env var {dsn_env} is empty")
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full")
    conn_kwargs: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15, "row_factory": dict_row}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            conn_kwargs["sslrootcert"] = certifi.where()
        except Exception:
            pass
    host = urlsplit(dsn).hostname or ""
    if host:
        try:
            socket.getaddrinfo(host, 5432)
        except OSError:
            ip = _resolve_ipv4_doh(host)
            if ip:
                conn_kwargs["hostaddr"] = ip
                print(f"[DNS fallback] Local ISP DNS failed for {host}; connecting via DoH-resolved {ip} (verify-full SNI).", file=__import__("sys").stderr)
    since = int((time.time() - days * 86400) * 1000)
    with psycopg.connect(dsn, **conn_kwargs) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(
                """SELECT *
                   FROM f09_forward_symbol_decisions
                   WHERE account_id = %s AND bar_timestamp_ms >= %s
                   ORDER BY bar_timestamp_ms, cycle_id, symbol""",
                (account_id, since),
            )
            decisions = [dict(r) for r in cur.fetchall()]
            cur.execute(
                """SELECT cycle_id, bar_timestamp_ms, status, open_positions_count, quarantined_locked_count,
                          candidates_count, executed_count, payload_json
                   FROM f09_forward_cycles
                   WHERE account_id = %s AND (bar_timestamp_ms IS NULL OR bar_timestamp_ms >= %s)
                   ORDER BY bar_timestamp_ms NULLS LAST, cycle_id""",
                (account_id, since),
            )
            cycles_by_id = {str(c["cycle_id"]): dict(c) for c in cur.fetchall()}
            return decisions, cycles_by_id


def replay_blocked_signals_counterfactual(
    decisions: Sequence[Mapping[str, Any]],
    signal_details: Sequence[Mapping[str, Any]],
    *,
    bars_by_symbol: Mapping[str, Any] | None = None,
    spec_path: str | None = None,
    max_bars: int = 120,
    round_trip_cost_bps: float = 21.0,
) -> list[dict[str, Any]]:
    """Simulate every aligned/missed-window F09 signal counterfactually on future Mainnet 4H bars for Gate E."""
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.f09_counterfactual_outcomes import simulate_trade
    from scripts.run_a01_replay_bakeoff import fetch_deribit_mainnet_4h_bars

    spec_file = Path(spec_path) if spec_path else (root / "config" / "f09_spec_v1.json")
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    dec_by_key = {
        (str(d.get("symbol") or ""), int(d.get("bar_timestamp_ms") or 0)): d
        for d in decisions
    }
    now_ms = int(time.time() * 1000)
    fetched_cache: dict[str, Any] = dict(bars_by_symbol or {})
    outcomes: list[dict[str, Any]] = []

    for item in signal_details:
        sym = str(item.get("symbol") or "")
        bts = int(item.get("bar_timestamp_ms") or 0)
        raw = dec_by_key.get((sym, bts)) or {}
        close = _f(raw.get("mainnet_close"))
        dh = _f(raw.get("donchian_high"))
        dl = _f(raw.get("donchian_low"))
        atr = _f(raw.get("atr"))
        dec_str = str(item.get("decision") or "")
        side = "BUY" if dec_str == "SIGNAL_BUY" or (close is not None and dh is not None and close > dh) else "SELL"
        if close is None or atr is None or atr <= 0 or bts <= 0:
            continue
        if sym not in fetched_cache:
            try:
                fetched_cache[sym] = fetch_deribit_mainnet_4h_bars(sym, start_ms=bts, end_ms=now_ms)
            except Exception:
                fetched_cache[sym] = None
        df = fetched_cache.get(sym)
        if df is None or getattr(df, "empty", True):
            outcomes.append({**item, "side": side, "counterfactual_r": None, "cf_reason": "NO_BARS"})
            continue
        fut = df[df["timestamp_ms"].astype("int64") > bts].sort_values("timestamp_ms")
        fut_bars = fut[["open", "high", "low", "close"]].to_dict("records") if not fut.empty else []
        sim = simulate_trade(
            side=side,
            entry=close,
            atr=atr,
            bars=fut_bars,
            spec=spec,
            max_bars=max_bars,
            round_trip_cost_bps=round_trip_cost_bps,
        )
        outcomes.append({
            **item,
            "side": side,
            "entry_ref": close,
            "atr": atr,
            "counterfactual_r": round(float(sim["r"]), 4) if sim.get("r") is not None else None,
            "cf_reason": sim.get("reason"),
            "cf_bars_held": sim.get("bars_held"),
        })
    return outcomes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=20.0)
    ap.add_argument("--account-id", default="deribit_testnet_f09")
    ap.add_argument("--dsn-env", default="X01_LEDGER_READER_DSN")
    ap.add_argument("--csv", default="", help="offline: CSV with the same columns")
    ap.add_argument("--max-fz", type=float, default=None, help="funding |z| threshold (inferred from reason codes if omitted)")
    ap.add_argument("--counterfactual", action="store_true", help="Replay blocked/missed F09 signals on Mainnet 4H bars for Gate E")
    ap.add_argument("--shadow-book-out", default="", help="Optional JSON path to record counterfactual F09 shadow book")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cycles_by_id: dict[str, dict[str, Any]] = {}
    if a.csv:
        with open(a.csv, newline="", encoding="utf-8") as fh:
            raw_rows = list(csv.DictReader(fh))
    else:
        raw_rows, cycles_by_id = _load_db(a.days, a.account_id, a.dsn_env)
    rows = deduplicate_decisions(raw_rows)
    funnel = compute_funnel(rows, max_fz=a.max_fz, dedup=False)
    funnel["raw_rows"] = len(raw_rows)
    funnel["unique_rows"] = len(rows)
    funnel["duplicate_rows_removed"] = len(raw_rows) - len(rows)
    post_sig = diagnose_post_signal_blockers(rows, cycles_by_id)
    cf_outcomes: list[dict[str, Any]] = []
    if (a.counterfactual or a.shadow_book_out) and post_sig["details"]:
        cf_outcomes = replay_blocked_signals_counterfactual(rows, post_sig["details"])
        if a.shadow_book_out:
            from pathlib import Path
            out_p = Path(a.shadow_book_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps({"account_id": a.account_id, "outcomes": cf_outcomes}, indent=2, default=str), encoding="utf-8")
    cov = cycle_coverage((int(r["bar_timestamp_ms"]) for r in rows if r.get("bar_timestamp_ms")), window_days=a.days)
    out = {
        "window_days": a.days,
        "funnel": funnel,
        "post_signal_conversion": post_sig,
        "counterfactual_outcomes": cf_outcomes,
        "cycle_coverage": cov,
    }
    if a.json:
        print(json.dumps(out, indent=2, default=str))
        return 0
    s = funnel["stages"]
    print(f"\nF09 funnel (DE-DUPLICATED), last {a.days:g} days  ({len(rows)} unique symbol-bars from {len(raw_rows)} raw rows; {funnel['duplicate_rows_removed']} dupes dropped)")
    for k in ("eligible", "raw_breakout", "after_coin_ema", "after_btc_regime", "signals"):
        print(f"  {k:<22}{s.get(k, 0):>7}")
    print(f"  logged SIGNAL_* rows  {funnel['logged_signals']:>7}   (should equal 'signals' unless the spec/threshold differs)")
    print(f"\nPost-Signal Conversion: {post_sig['signals_executed']} / {post_sig['signals_total']} executed ({post_sig['conversion_rate_pct']}%; target >= {post_sig['conversion_target_pct']}%)")
    for k, v in post_sig["blocker_histogram"].items():
        print(f"  {k:<42}{v:>4}")
    if post_sig["details"]:
        print("\nSignal-by-Signal Post-Signal Attribution:")
        from datetime import datetime, timezone
        for item in post_sig["details"]:
            ts_str = datetime.fromtimestamp(item["bar_timestamp_ms"] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if item["bar_timestamp_ms"] else "?"
            print(f"  {ts_str} | {item['symbol']:<10} | {item['decision']:<11} | {item['reason_code']:<32} | blocker={item['post_signal_blocker']}")
    if cf_outcomes:
        valid_r = [c["counterfactual_r"] for c in cf_outcomes if c.get("counterfactual_r") is not None]
        mean_cf = round(sum(valid_r) / len(valid_r), 3) if valid_r else None
        tot_cf = round(sum(valid_r), 3) if valid_r else 0.0
        print(f"\nCounterfactual Replay of Blocked/Missed Signals: n={len(valid_r)} total_R={tot_cf} mean_R={mean_cf}")
        for c in cf_outcomes:
            ts_str = datetime.fromtimestamp(c["bar_timestamp_ms"] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%MZ") if c["bar_timestamp_ms"] else "?"
            print(f"  {ts_str} | {c['symbol']:<10} | {c['side']:<4} | R={c.get('counterfactual_r')} ({c.get('cf_reason')}, {c.get('cf_bars_held')} bars)")
    print("\nBreakouts removed by gate:")
    for k, v in sorted(funnel["lost_by_gate"].items(), key=lambda kv: -kv[1]) or [("(none)", 0)]:
        print(f"  {k:<28}{v:>5}")
    print("\nTop reason codes:")
    for k, v in list(funnel["reason_histogram"].items())[:12]:
        print(f"  {k:<40}{v:>6}")
    print("\nClosest approach to a trigger (ATRs; 0 = at the level):")
    for k, v in list(funnel["closest_approach_atr"].items())[:10]:
        print(f"  {k:<14}{v:>6}")
    print(
        f"\n4H cycles evaluated: {cov['bars_evaluated']} / ~{cov['bars_expected_approx']} window ({cov['coverage_pct']}%)"
        f" | span {cov['first_bar_utc']} .. {cov['last_bar_utc']} ({cov['observed_span_days']}d, {cov['span_coverage_pct']}% of span)"
        f" | missed in gaps: {cov['missed_bars_in_gaps']}"
    )
    for g in cov["gaps"][:5]:
        print(f"  gap after bar {g['after_bar_ms']}: {g['missed_bars']} bar(s) never evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
