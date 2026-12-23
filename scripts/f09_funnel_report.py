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


def canonical_bar_open_ms(bar_timestamp_ms: int | str) -> int:
    """Return canonical 4H bar open epoch ms (what f09_forward_symbol_decisions.bar_timestamp_ms stores)."""
    return int(bar_timestamp_ms)


def canonical_bar_close_ms(bar_open_ms: int | str, timeframe_ms: int = FOUR_H_MS) -> int:
    """Convert canonical bar open ms (e.g. 04:00Z) to bar close ms (08:00Z, embedded in client_order_id)."""
    return int(bar_open_ms) + int(timeframe_ms)


def parse_f09_client_order_id(client_order_id: str) -> dict[str, Any] | None:
    """Parse `f09e_<sym_lower>_<bar_close_ms>_<spec_tag>` into normalized join keys."""
    m = re.match(r"^f09e_([a-z0-9]+)_(\d{10,16})(?:_([a-z0-9_]+))?$", str(client_order_id or "").strip(), re.I)
    if not m:
        return None
    sym = m.group(1).upper()
    close_ms = int(m.group(2))
    return {
        "symbol": sym,
        "bar_close_ms": close_ms,
        "bar_open_ms": close_ms - FOUR_H_MS,
        "spec_tag": (m.group(3) or "").lower(),
    }


def join_decision_to_order_intent(
    decision_row: Mapping[str, Any],
    order_intent_row: Mapping[str, Any],
) -> bool:
    """Join an F09 decision row (keyed by bar_open_ms) to an order_intent (keyed by bar_close_ms)."""
    dec_sym = str(decision_row.get("symbol") or "").strip().upper()
    try:
        dec_open_ms = canonical_bar_open_ms(decision_row.get("bar_timestamp_ms") or 0)
    except (TypeError, ValueError):
        return False
    if not dec_sym or dec_open_ms <= 0:
        return False
    dec_close_ms = canonical_bar_close_ms(dec_open_ms)

    parsed = parse_f09_client_order_id(
        str(order_intent_row.get("client_order_id") or order_intent_row.get("client_label") or "")
    )
    if parsed is not None:
        return parsed["symbol"] == dec_sym and parsed["bar_close_ms"] == dec_close_ms

    try:
        if order_intent_row.get("bar_close_ms") is not None:
            return str(order_intent_row.get("symbol") or dec_sym).upper() == dec_sym and int(order_intent_row["bar_close_ms"]) == dec_close_ms
    except (TypeError, ValueError):
        pass
    return False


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


def deduplicate_decisions(rows: Sequence[Mapping[str, Any]], *, keep: str = "earliest") -> list[dict[str, Any]]:
    """De-duplicate logged symbol-decisions by (instrument_name/symbol, bar_timestamp_ms), keeping earliest row by default."""
    seen: dict[tuple[str, int], dict[str, Any]] = {}
    passthrough: list[dict[str, Any]] = []
    keep_earliest = str(keep).lower() != "latest"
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
        if prev is None or (cur_ord < prev_ord if keep_earliest else cur_ord >= prev_ord):
            seen[key] = item
    out = sorted(seen.values(), key=lambda x: (int(x.get("bar_timestamp_ms") or 0), str(x.get("symbol") or "")))
    return out + passthrough


def measure_duplicate_disagreements(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count how often duplicate evaluations of the same closed (instrument, bar) disagree on decision/reason."""
    by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        inst = str(r.get("instrument_name") or r.get("symbol") or "").strip()
        try:
            bts = int(r.get("bar_timestamp_ms") or 0)
        except (TypeError, ValueError):
            bts = 0
        if inst and bts > 0:
            by_key.setdefault((inst, bts), []).append(r)

    dup_keys = 0
    dec_disagreements = 0
    rc_disagreements = 0
    for key, grp in by_key.items():
        if len(grp) < 2:
            continue
        dup_keys += 1
        if len({str(g.get("decision") or "") for g in grp}) > 1:
            dec_disagreements += 1
        if len({str(g.get("reason_code") or "") for g in grp}) > 1:
            rc_disagreements += 1
    return {
        "duplicate_symbol_bars": dup_keys,
        "decision_disagreements": dec_disagreements,
        "reason_code_disagreements": rc_disagreements,
        "disagreement_rate_pct": round(100.0 * dec_disagreements / dup_keys, 2) if dup_keys else 0.0,
    }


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
    infra_prefixes = ("DAILY_RISK_BLOCKED", "STALE", "SCHEDULER_GAP", "LEDGER_")
    infra_rows = [
        r for r in signal_rows if str(r.get("post_signal_blocker") or "").startswith(infra_prefixes)
    ]
    window_rows = [
        r for r in signal_rows if str(r.get("post_signal_blocker") or "") == "MISSED_ENTRY_WINDOW"
    ]
    return {
        "signals_total": n_sig,
        "signals_executed": executed_total,
        "signals_blocked_by_infra": len(infra_rows),
        "signals_missed_entry_window": len(window_rows),
        "infra_blockers": dict(Counter(r["post_signal_blocker"] for r in infra_rows).most_common()),
        "conversion_rate_pct": conv_pct,
        "conversion_target_pct": conversion_target_pct,
        "conversion_meets_target": (conv_pct >= conversion_target_pct) if conv_pct is not None else None,
        "blocker_histogram": dict(blocker_counts.most_common()),
        "details": signal_rows,
    }


def verify_daily_risk_baseline_streak(
    cycles_by_id: Mapping[str, Mapping[str, Any]],
    *,
    min_consecutive_days: int = 5,
) -> dict[str, Any]:
    """Check trailing UTC days for consecutive allowed=True & DAY_START_WINDOW baselines."""
    by_day: dict[str, tuple[bool, str]] = {}
    for cid, cyc in sorted(cycles_by_id.items()):
        praw = cyc.get("payload_json")
        payload: dict[str, Any] = {}
        if isinstance(praw, Mapping):
            payload = dict(praw)
        elif isinstance(praw, str) and praw.strip():
            try:
                payload = json.loads(praw)
            except Exception:
                payload = {}
        dr = payload.get("daily_risk_guard") or payload.get("daily_risk") or {}
        day = str(dr.get("utc_day") or "")
        if not day:
            continue
        allowed = bool(dr.get("allowed"))
        bsrc = str(dr.get("baseline_source") or "")
        is_clean = allowed and (not bsrc or "DAY_START" in bsrc or "MIDNIGHT" in bsrc)
        prev = by_day.get(day)
        by_day[day] = (is_clean if prev is None else (prev[0] and is_clean), bsrc)

    ordered_days = sorted(by_day.keys())
    streak = 0
    for d in reversed(ordered_days):
        if by_day[d][0]:
            streak += 1
        else:
            break
    return {
        "days_observed": len(ordered_days),
        "trailing_clean_days": streak,
        "min_required_days": min_consecutive_days,
        "meets_criterion": streak >= min_consecutive_days,
        "by_day": {d: {"clean": v[0], "baseline_source": v[1]} for d, v in sorted(by_day.items())[-10:]},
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


def compute_cron_delay_telemetry(cycles_by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Compute cycle_start_utc - bar_close_utc delay percentiles (in minutes) and flag p90 > 10m."""
    from datetime import datetime, timezone

    delays_min: list[float] = []
    for cyc in cycles_by_id.values():
        bts = cyc.get("bar_timestamp_ms")
        raw_ts = cyc.get("created_at_utc") or cyc.get("timestamp_utc")
        if bts is None or not raw_ts:
            continue
        try:
            bar_close_s = (int(bts) + FOUR_H_MS) / 1000.0
            if isinstance(raw_ts, datetime):
                start_s = raw_ts.astimezone(timezone.utc).timestamp()
            else:
                start_s = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
            diff_min = (start_s - bar_close_s) / 60.0
            if -5.0 <= diff_min <= 720.0:
                delays_min.append(max(0.0, diff_min))
        except Exception:
            continue
    if not delays_min:
        return {"n": 0, "p50_delay_min": None, "p90_delay_min": None, "max_delay_min": None, "p90_alert_gt_10m": False}
    delays_min.sort()
    n = len(delays_min)
    p50 = delays_min[int(0.5 * (n - 1))]
    p90 = delays_min[int(0.9 * (n - 1))]
    return {
        "n": n,
        "p50_delay_min": round(p50, 2),
        "p90_delay_min": round(p90, 2),
        "max_delay_min": round(delays_min[-1], 2),
        "p90_alert_gt_10m": p90 > 10.0,
    }


def compute_funding_crowding_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_fz: float | None = None,
) -> dict[str, Any]:
    """Observation-only Q-A funding z72h diagnostics split by sign alignment vs trade direction.

    Classifies extreme |funding_zscore_72h| >= threshold breakouts as:
    - CROWD_WITH_TRADE: BUY with fz >= +thr, or SELL with fz <= -thr
    - CROWD_AGAINST_TRADE: BUY with fz <= -thr, or SELL with fz >= +thr
    Reports base rate across all eligible rows and bar-clustered effective count (not naive coin count).
    """
    thr = float(max_fz if max_fz is not None else (infer_max_fz(rows) or 2.2))
    eligible_n = 0
    extreme_eligible_n = 0
    crowd_with: list[dict[str, Any]] = []
    crowd_against: list[dict[str, Any]] = []
    clusters_all: set[int] = set()
    clusters_with: set[int] = set()
    clusters_against: set[int] = set()

    for r in rows:
        code = str(r.get("reason_code") or "")
        if code.startswith(PRE_GATE_PREFIXES):
            continue
        fz = _f(r.get("funding_zscore_72h"))
        if fz is None:
            continue
        eligible_n += 1
        if abs(fz) >= thr:
            extreme_eligible_n += 1
        close, dh, dl = _f(r.get("mainnet_close")), _f(r.get("donchian_high")), _f(r.get("donchian_low"))
        if None in (close, dh, dl):
            continue
        side = "BUY" if close > dh else ("SELL" if close < dl else None)
        if side is None or abs(fz) < thr:
            continue
        bts = int(r.get("bar_timestamp_ms") or 0)
        is_with = (side == "BUY" and fz >= thr) or (side == "SELL" and fz <= -thr)
        rec = {
            "symbol": str(r.get("symbol") or r.get("instrument_name") or "?"),
            "bar_timestamp_ms": bts,
            "side": side,
            "funding_zscore_72h": round(fz, 3),
            "alignment": "CROWD_WITH_TRADE" if is_with else "CROWD_AGAINST_TRADE",
            "reason_code": code,
        }
        clusters_all.add(bts)
        if is_with:
            crowd_with.append(rec)
            clusters_with.add(bts)
        else:
            crowd_against.append(rec)
            clusters_against.add(bts)

    return {
        "trial_id": "OBS_FUNDING_SIGN_SPLIT_V1",
        "mode": "OBSERVATION_ONLY",
        "max_abs_fz_threshold": thr,
        "min_clusters_per_bucket_required": 40,
        "sufficient_for_inference": (len(clusters_with) >= 40 and len(clusters_against) >= 40),
        "eligible_rows_with_funding": eligible_n,
        "extreme_abs_fz_rows": extreme_eligible_n,
        "base_rate_extreme_pct": round(100.0 * extreme_eligible_n / eligible_n, 2) if eligible_n else 0.0,
        "blocked_breakouts_total": len(crowd_with) + len(crowd_against),
        "blocked_breakouts_effective_clusters": len(clusters_all),
        "crowd_with_trade": {
            "count": len(crowd_with),
            "effective_clusters": len(clusters_with),
            "samples": crowd_with[:20],
        },
        "crowd_against_trade": {
            "count": len(crowd_against),
            "effective_clusters": len(clusters_against),
            "samples": crowd_against[:20],
        },
    }


def compute_universe_covariates(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize latest-bar eligible universe size, maturity mix, and deterministic symbol-set hash."""
    import hashlib

    latest_by_sym: dict[str, Mapping[str, Any]] = {}
    for r in rows:
        sym = str(r.get("symbol") or r.get("instrument_name") or "").strip().upper()
        if not sym:
            continue
        bts = int(r.get("bar_timestamp_ms") or 0)
        prev = latest_by_sym.get(sym)
        if prev is None or bts >= int(prev.get("bar_timestamp_ms") or 0):
            latest_by_sym[sym] = r

    eligible_syms: list[str] = []
    mature_cnt = 0
    young_top10_cnt = 0
    per_coin: list[dict[str, Any]] = []
    for sym, r in sorted(latest_by_sym.items()):
        age = _f(r.get("coin_age_days"))
        rank = _f(r.get("liq_rank"))
        code = str(r.get("reason_code") or "")
        is_mature = age is not None and age >= 180.0
        if is_mature:
            mature_cnt += 1
        if age is not None and age < 180.0 and rank is not None and rank <= 10.0:
            young_top10_cnt += 1
        if not code.startswith(PRE_GATE_PREFIXES):
            eligible_syms.append(sym)
        per_coin.append({
            "symbol": sym,
            "liq_rank": int(rank) if rank is not None else None,
            "coin_age_days": round(age, 1) if age is not None else None,
            "eligible": not code.startswith(PRE_GATE_PREFIXES),
        })

    sym_hash = hashlib.sha256(",".join(sorted(eligible_syms)).encode("utf-8")).hexdigest()
    return {
        "total_symbols_seen": len(latest_by_sym),
        "eligible_universe_size": len(eligible_syms),
        "mature_pairs_count": mature_cnt,
        "young_in_top10_count": young_top10_cnt,
        "eligible_symbols": sorted(eligible_syms),
        "eligible_symbols_hash": sym_hash,
        "per_coin_covariates": sorted(per_coin, key=lambda x: (x["liq_rank"] if x["liq_rank"] is not None else 9999, x["symbol"])),
    }


def summarize_execution_sizing_and_spread(
    cycles_by_id: Mapping[str, Mapping[str, Any]],
    *,
    intended_risk_fraction: float = 0.01,
    assumed_roundtrip_cost_bps: float = 21.0,
    assumed_taker_roundtrip_fee_bps: float = 7.0,
    default_tier_cap_usdc: float = 500.0,
) -> dict[str, Any]:
    """Extract intended vs actual USDC risk, realized slippage in R, and heat_cap_binding count."""
    entries: list[dict[str, Any]] = []
    heat_cap_binding_count = 0
    for cid, cyc in sorted(cycles_by_id.items()):
        praw = cyc.get("payload_json")
        payload: dict[str, Any] = {}
        if isinstance(praw, Mapping):
            payload = dict(praw)
        elif isinstance(praw, str) and praw.strip():
            try:
                payload = json.loads(praw)
            except Exception:
                payload = {}
        for pl in payload.get("planned_orders") or payload.get("planned") or []:
            if isinstance(pl, Mapping) and not pl.get("admitted"):
                rs = " ".join(str(r) for r in (pl.get("reasons") or []))
                if any(tok in rs for tok in ("HEAT", "MAX_TOTAL_OPEN_RISK", "MAX_CONCURRENT", "MAX_SAME_DIR")):
                    heat_cap_binding_count += 1
        eq = _f(payload.get("risk_equity_usdc")) or _f(cyc.get("risk_equity_usdc"))
        for ex in payload.get("executed_entries") or []:
            if not isinstance(ex, Mapping):
                continue
            qty = _f(ex.get("quantity")) or _f(ex.get("filled_quantity")) or 0.0
            fill_px = _f(ex.get("average_fill_price")) or _f(ex.get("entry_price")) or 0.0
            ref_px = _f(ex.get("entry_price")) or fill_px
            stop_px = _f(ex.get("stop_price")) or 0.0
            side_up = str(ex.get("side") or ex.get("direction") or "BUY").upper()
            spread_bps = _f(ex.get("spread_bps"))
            stop_dist = abs(stop_px - fill_px) if (fill_px > 0 and stop_px > 0) else 0.0
            actual_risk = qty * stop_dist
            intended_risk = (eq * intended_risk_fraction) if eq else None
            capped_risk = (min(eq, default_tier_cap_usdc) * intended_risk_fraction) if eq else None
            slip_raw = ((fill_px - ref_px) if side_up == "BUY" else (ref_px - fill_px)) if (fill_px > 0 and ref_px > 0) else 0.0
            realized_slip_r = round(slip_raw / stop_dist, 5) if stop_dist > 0 else None
            est_rt_cost_bps = (spread_bps + assumed_taker_roundtrip_fee_bps) if spread_bps is not None else None
            entries.append({
                "cycle_id": cid,
                "symbol": str(ex.get("symbol") or ""),
                "tier_name": str(ex.get("tier_name") or ""),
                "risk_equity_usdc": round(eq, 2) if eq is not None else None,
                "intended_risk_usdc": round(intended_risk, 4) if intended_risk is not None else None,
                "tier_cap_implied_risk_usdc": round(capped_risk, 4) if capped_risk is not None else None,
                "actual_risk_usdc": round(actual_risk, 4),
                "actual_risk_pct_of_equity": round(100.0 * actual_risk / eq, 4) if (eq and eq > 0) else None,
                "realized_slippage_r": realized_slip_r,
                "entry_spread_bps": round(spread_bps, 3) if spread_bps is not None else None,
                "taker_fee_roundtrip_bps": assumed_taker_roundtrip_fee_bps,
                "estimated_total_cost_bps": round(est_rt_cost_bps, 3) if est_rt_cost_bps is not None else None,
                "assumed_backtest_cost_bps": assumed_roundtrip_cost_bps,
                "cost_budget_excess_bps": round(est_rt_cost_bps - assumed_roundtrip_cost_bps, 3) if est_rt_cost_bps is not None else None,
            })
    return {"entries": entries, "heat_cap_binding_count": heat_cap_binding_count}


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
                """SELECT cycle_id, bar_timestamp_ms, symbol, instrument_name, decision, reason_code,
                          liq_rank, coin_age_days, mainnet_close, testnet_mark, basis_drift_pct,
                          donchian_high, donchian_low, price_vs_ema200, btc_ema200, atr, funding_zscore_72h
                   FROM f09_forward_symbol_decisions
                   WHERE account_id = %s AND bar_timestamp_ms >= %s
                   ORDER BY bar_timestamp_ms, cycle_id, symbol""",
                (account_id, since),
            )
            decisions = [dict(r) for r in cur.fetchall()]
            cur.execute(
                """SELECT cycle_id, bar_timestamp_ms, status, risk_equity_usdc, open_positions_count,
                          quarantined_locked_count, candidates_count, executed_count, payload_json, created_at_utc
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
        if not fut_bars:
            outcomes.append({**item, "side": side, "entry_assumption": "NEXT_BAR_OPEN", "counterfactual_r": None, "cf_reason": "NO_BARS"})
            continue
        next_open = float(fut_bars[0]["open"])
        if not math.isfinite(next_open) or next_open <= 0.0:
            outcomes.append({**item, "side": side, "entry_assumption": "NEXT_BAR_OPEN", "counterfactual_r": None, "cf_reason": "INVALID_NEXT_OPEN"})
            continue
        sim = simulate_trade(
            side=side,
            entry=next_open,
            atr=atr,
            bars=fut_bars,
            spec=spec,
            max_bars=max_bars,
            round_trip_cost_bps=round_trip_cost_bps,
        )
        import hashlib
        r_val = round(float(sim["r"]), 4) if sim.get("r") is not None else None
        rec = {
            **item,
            "gate_e_label": "SHADOW_ELIGIBLE_NOT_EXECUTED",
            "entry_assumption": "NEXT_BAR_OPEN",
            "superseded_prev_assumption": "SIGNAL_BAR_CLOSE_VS_NEXT_BAR_OPEN_APPROX",
            "signal_bar_close": close,
            "cluster_id": bts,
            "side": side,
            "entry_ref": next_open,
            "atr": atr,
            "counterfactual_r": r_val,
            "cf_reason": sim.get("reason"),
            "cf_bars_held": sim.get("bars_held"),
        }
        rec["record_hash"] = hashlib.sha256(
            json.dumps({k: rec[k] for k in ("symbol", "bar_timestamp_ms", "side", "entry_ref", "counterfactual_r", "gate_e_label")}, sort_keys=True).encode()
        ).hexdigest()
        outcomes.append(rec)
    return outcomes


def summarize_counterfactual_clusters_and_portfolio_cap(
    outcomes: Sequence[Mapping[str, Any]],
    *,
    max_positions: int = 8,
    max_same_direction: int = 4,
    max_sector: int = 3,
    risk_per_trade_frac: float = 0.01,
    max_total_open_risk_frac: float = 0.06,
) -> dict[str, Any]:
    """Summarize outcomes per 4H bar cluster AND under F09 portfolio caps (6% heat / 4 same-dir / 3 sector)."""
    from collections import defaultdict
    try:
        from portfolio_risk import sector as _sec
    except Exception:
        def _sec(s: str) -> str:
            return "OTHER"

    by_cluster: dict[int, list[float]] = defaultdict(list)
    active: list[dict[str, Any]] = []  # {exit_ms, side, sector}
    capped_outcomes: list[float] = []
    rejected_by_cap: dict[str, int] = {}
    excluded_window = 0

    for o in sorted(outcomes, key=lambda x: (int(x.get("bar_timestamp_ms") or 0), str(x.get("symbol") or ""))):
        if str(o.get("post_signal_blocker") or o.get("reason_code") or "") == "MISSED_ENTRY_WINDOW":
            excluded_window += 1
            continue
        r_v = _f(o.get("counterfactual_r"))
        if r_v is None:
            continue
        bts = int(o.get("bar_timestamp_ms") or 0)
        by_cluster[bts].append(r_v)
        active = [a for a in active if a["exit_ms"] > bts]
        sym = str(o.get("symbol") or "")
        side = str(o.get("side") or "SELL").upper()
        sec = _sec(sym)
        same_dir_cnt = sum(1 for a in active if a["side"] == side)
        sec_cnt = sum(1 for a in active if a["sector"] == sec)
        if len(active) >= max_positions:
            rejected_by_cap["MAX_POSITIONS"] = rejected_by_cap.get("MAX_POSITIONS", 0) + 1
            continue
        if (len(active) + 1) * risk_per_trade_frac > (max_total_open_risk_frac + 1e-12):
            rejected_by_cap["HEAT_CAP_6PCT"] = rejected_by_cap.get("HEAT_CAP_6PCT", 0) + 1
            continue
        if same_dir_cnt >= max_same_direction:
            rejected_by_cap["MAX_SAME_DIR"] = rejected_by_cap.get("MAX_SAME_DIR", 0) + 1
            continue
        if sec_cnt >= max_sector:
            rejected_by_cap["MAX_SECTOR"] = rejected_by_cap.get("MAX_SECTOR", 0) + 1
            continue
        bars_held = max(1, int(o.get("cf_bars_held") or 1))
        active.append({"exit_ms": bts + bars_held * FOUR_H_MS, "side": side, "sector": sec})
        capped_outcomes.append(r_v)

    cluster_means = [sum(v) / len(v) for v in by_cluster.values() if v]
    return {
        "n_clusters": len(cluster_means),
        "excluded_missed_entry_window": excluded_window,
        "per_cluster_mean_r": round(sum(cluster_means) / len(cluster_means), 4) if cluster_means else None,
        "per_cluster_total_r": round(sum(cluster_means), 4) if cluster_means else 0.0,
        "portfolio_capped_n": len(capped_outcomes),
        "portfolio_capped_total_r": round(sum(capped_outcomes), 4) if capped_outcomes else 0.0,
        "portfolio_capped_mean_r": round(sum(capped_outcomes) / len(capped_outcomes), 4) if capped_outcomes else None,
        "rejected_by_portfolio_caps": rejected_by_cap,
    }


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
    rows = deduplicate_decisions(raw_rows, keep="earliest")
    dup_disagree = measure_duplicate_disagreements(raw_rows)
    funnel = compute_funnel(rows, max_fz=a.max_fz, dedup=False)
    funnel["raw_rows"] = len(raw_rows)
    funnel["unique_rows"] = len(rows)
    funnel["duplicate_rows_removed"] = len(raw_rows) - len(rows)
    funnel["duplicate_disagreements"] = dup_disagree
    post_sig = diagnose_post_signal_blockers(rows, cycles_by_id)
    baseline_streak = verify_daily_risk_baseline_streak(cycles_by_id)
    cf_outcomes: list[dict[str, Any]] = []
    cf_cluster_summary: dict[str, Any] = {}
    if (a.counterfactual or a.shadow_book_out) and post_sig["details"]:
        cf_outcomes = replay_blocked_signals_counterfactual(rows, post_sig["details"])
        cf_cluster_summary = summarize_counterfactual_clusters_and_portfolio_cap(cf_outcomes)
        if a.shadow_book_out:
            from pathlib import Path
            out_p = Path(a.shadow_book_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps({
                    "account_id": a.account_id,
                    "gate_e_label": "SHADOW_ELIGIBLE_NOT_EXECUTED",
                    "cluster_and_portfolio_summary": cf_cluster_summary,
                    "outcomes": cf_outcomes,
                }, indent=2, default=str),
                encoding="utf-8",
            )
    cov = cycle_coverage((int(r["bar_timestamp_ms"]) for r in rows if r.get("bar_timestamp_ms")), window_days=a.days)
    cron_delay = compute_cron_delay_telemetry(cycles_by_id)
    funding_diag = compute_funding_crowding_diagnostics(rows, max_fz=a.max_fz)
    universe_cov = compute_universe_covariates(rows)
    sizing_spread = summarize_execution_sizing_and_spread(cycles_by_id)
    out = {
        "window_days": a.days,
        "funnel": funnel,
        "post_signal_conversion": post_sig,
        "baseline_streak": baseline_streak,
        "cron_delay_telemetry": cron_delay,
        "funding_crowding_diagnostics": funding_diag,
        "universe_covariates": universe_cov,
        "execution_sizing_and_spread": sizing_spread,
        "counterfactual_outcomes": cf_outcomes,
        "counterfactual_cluster_summary": cf_cluster_summary,
        "cycle_coverage": cov,
    }
    if a.json:
        print(json.dumps(out, indent=2, default=str))
        return 0
    s = funnel["stages"]
    print(f"\nF09 funnel (DE-DUPLICATED keep=earliest), last {a.days:g} days  ({len(rows)} unique symbol-bars from {len(raw_rows)} raw rows; {funnel['duplicate_rows_removed']} dupes dropped; decision_disagreements={dup_disagree['decision_disagreements']}/{dup_disagree['duplicate_symbol_bars']})")
    for k in ("eligible", "raw_breakout", "after_coin_ema", "after_btc_regime", "signals"):
        print(f"  {k:<22}{s.get(k, 0):>7}")
    print(f"  logged SIGNAL_* rows  {funnel['logged_signals']:>7}   (should equal 'signals' unless the spec/threshold differs)")
    print(f"\nPost-Signal Conversion: {post_sig['signals_executed']} / {post_sig['signals_total']} executed ({post_sig['conversion_rate_pct']}%; target >= {post_sig['conversion_target_pct']}%) | signals_blocked_by_infra={post_sig['signals_blocked_by_infra']} | missed_entry_window={post_sig['signals_missed_entry_window']}")
    if post_sig["signals_blocked_by_infra"] > 0:
        print(f"  [INFRA_ALERT] {post_sig['signals_blocked_by_infra']} aligned signal(s) blocked by infrastructure gate: {post_sig['infra_blockers']}")
    print(f"  Daily-Risk Clean Baseline Streak: {baseline_streak['trailing_clean_days']} / {baseline_streak['min_required_days']} days (meets_5d={baseline_streak['meets_criterion']})")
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
        print(f"\nCounterfactual Replay (SHADOW_ELIGIBLE_NOT_EXECUTED): n={len(valid_r)} total_R={tot_cf} mean_R={mean_cf}")
        if cf_cluster_summary:
            print(
                f"  Clustered: {cf_cluster_summary.get('n_clusters')} bar clusters | cluster_total_R={cf_cluster_summary.get('per_cluster_total_r')} mean_per_cluster={cf_cluster_summary.get('per_cluster_mean_r')}"
                f" | Portfolio-Capped (6% heat / 4 same-dir / 3 sector): n={cf_cluster_summary.get('portfolio_capped_n')} capped_total_R={cf_cluster_summary.get('portfolio_capped_total_r')} capped_mean_R={cf_cluster_summary.get('portfolio_capped_mean_r')}"
            )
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
        f"\nCron delay (cycle_start - bar_close): n={cron_delay['n']} p50={cron_delay['p50_delay_min']}m"
        f" p90={cron_delay['p90_delay_min']}m max={cron_delay['max_delay_min']}m (alert>10m={cron_delay['p90_alert_gt_10m']})"
    )
    print(
        f"Universe covariates: eligible={universe_cov['eligible_universe_size']} / {universe_cov['total_symbols_seen']}"
        f" | mature(>=180d)={universe_cov['mature_pairs_count']} | young_in_top10={universe_cov['young_in_top10_count']}"
        f" | hash={universe_cov['eligible_symbols_hash'][:12]}"
    )
    print(
        f"Funding |z|>={funding_diag['max_abs_fz_threshold']} (Q-A OBS_FUNDING_SIGN_SPLIT_V1, min_per_bucket=40):"
        f" base_rate={funding_diag['base_rate_extreme_pct']}% ({funding_diag['extreme_abs_fz_rows']}/{funding_diag['eligible_rows_with_funding']})"
        f" | blocked_breakouts={funding_diag['blocked_breakouts_total']} ({funding_diag['blocked_breakouts_effective_clusters']} clusters)"
        f" | WITH_TRADE={funding_diag['crowd_with_trade']['count']} ({funding_diag['crowd_with_trade']['effective_clusters']}c)"
        f" vs AGAINST_TRADE={funding_diag['crowd_against_trade']['count']} ({funding_diag['crowd_against_trade']['effective_clusters']}c)"
    )
    if sizing_spread.get("entries") or sizing_spread.get("heat_cap_binding_count"):
        print(f"\nExecuted Sizing & Spread Attribution (heat_cap_binding={sizing_spread['heat_cap_binding_count']}):")
        for sx in sizing_spread.get("entries") or []:
            print(
                f"  {sx['symbol']:<10} | tier={sx['tier_name']} | intended=${sx['intended_risk_usdc']} tier_cap=${sx['tier_cap_implied_risk_usdc']}"
                f" actual=${sx['actual_risk_usdc']} ({sx['actual_risk_pct_of_equity']}% eq) slip_r={sx['realized_slippage_r']}"
                f" | spread={sx['entry_spread_bps']}bps + fee={sx['taker_fee_roundtrip_bps']}bps = {sx['estimated_total_cost_bps']}bps (vs {sx['assumed_backtest_cost_bps']}bps)"
            )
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
