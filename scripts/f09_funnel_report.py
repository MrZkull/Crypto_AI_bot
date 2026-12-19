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


def compute_funnel(rows: Sequence[Mapping[str, Any]], *, max_fz: float | None = None) -> dict[str, Any]:
    """Pure function: rows are decision dicts. Returns stage counts, per-gate losses and closest approaches."""
    max_fz = max_fz if max_fz is not None else infer_max_fz(rows)
    stages = Counter()
    lost = Counter()
    reasons = Counter()
    closest: dict[str, float] = {}
    for r in rows:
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
    actual = sum(1 for r in rows if str(r.get("decision") or "").startswith("SIGNAL_"))
    return {
        "max_fz_used": max_fz,
        "stages": dict(stages),
        "lost_by_gate": dict(lost),
        "reason_histogram": dict(reasons.most_common()),
        "logged_signals": actual,
        "closest_approach_atr": {k: round(v, 2) for k, v in sorted(closest.items(), key=lambda kv: kv[1])},
    }


def cycle_coverage(bar_timestamps_ms: Iterable[int], *, window_days: float) -> dict[str, Any]:
    """Distinct 4H bars evaluated vs expected; lists gaps. A gap = a bar whose breakout could never be seen."""
    bars = sorted({int(t) for t in bar_timestamps_ms})
    expected = int(window_days * 6)
    gaps = []
    for a, b in zip(bars, bars[1:]):
        if b - a > FOUR_H_MS:
            gaps.append({"after_bar_ms": a, "missed_bars": int((b - a) // FOUR_H_MS - 1)})
    missed = sum(g["missed_bars"] for g in gaps)
    return {"bars_evaluated": len(bars), "bars_expected_approx": expected, "missed_bars_in_gaps": missed,
            "coverage_pct": round(100.0 * len(bars) / expected, 1) if expected else None, "gaps": gaps[:20]}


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


def _load_db(days: float, account_id: str, dsn_env: str) -> list[dict[str, Any]]:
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
                """SELECT bar_timestamp_ms, symbol, instrument_name, decision, reason_code, liq_rank, coin_age_days,
                          mainnet_close, donchian_high, donchian_low, price_vs_ema200, btc_ema200, atr, funding_zscore_72h
                   FROM f09_forward_symbol_decisions
                   WHERE account_id = %s AND bar_timestamp_ms >= %s
                   ORDER BY bar_timestamp_ms, symbol""",
                (account_id, since),
            )
            return list(cur.fetchall())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=20.0)
    ap.add_argument("--account-id", default="deribit_testnet_f09")
    ap.add_argument("--dsn-env", default="X01_LEDGER_READER_DSN")
    ap.add_argument("--csv", default="", help="offline: CSV with the same columns")
    ap.add_argument("--max-fz", type=float, default=None, help="funding |z| threshold (inferred from reason codes if omitted)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.csv:
        with open(a.csv, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = _load_db(a.days, a.account_id, a.dsn_env)
    funnel = compute_funnel(rows, max_fz=a.max_fz)
    cov = cycle_coverage((int(r["bar_timestamp_ms"]) for r in rows), window_days=a.days)
    out = {"window_days": a.days, "funnel": funnel, "cycle_coverage": cov}
    if a.json:
        print(json.dumps(out, indent=2, default=str))
        return 0
    s = funnel["stages"]
    print(f"\nF09 funnel, last {a.days:g} days  ({s.get('rows', 0)} symbol-decisions)")
    for k in ("eligible", "raw_breakout", "after_coin_ema", "after_btc_regime", "signals"):
        print(f"  {k:<22}{s.get(k, 0):>7}")
    print(f"  logged SIGNAL_* rows  {funnel['logged_signals']:>7}   (should equal 'signals' unless the spec/threshold differs)")
    print("\nBreakouts removed by gate:")
    for k, v in sorted(funnel["lost_by_gate"].items(), key=lambda kv: -kv[1]) or [("(none)", 0)]:
        print(f"  {k:<28}{v:>5}")
    print("\nTop reason codes:")
    for k, v in list(funnel["reason_histogram"].items())[:12]:
        print(f"  {k:<40}{v:>6}")
    print("\nClosest approach to a trigger (ATRs; 0 = at the level):")
    for k, v in list(funnel["closest_approach_atr"].items())[:10]:
        print(f"  {k:<14}{v:>6}")
    print(f"\n4H cycles evaluated: {cov['bars_evaluated']} / ~{cov['bars_expected_approx']}  ({cov['coverage_pct']}%)  missed in gaps: {cov['missed_bars_in_gaps']}")
    for g in cov["gaps"][:5]:
        print(f"  gap after bar {g['after_bar_ms']}: {g['missed_bars']} bar(s) never evaluated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
