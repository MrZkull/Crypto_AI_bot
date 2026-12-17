#!/usr/bin/env python3
"""Counterfactual filter attribution: what WOULD the gated-out breakouts have returned?  OFFLINE / READ-ONLY.

For every breakout that a filter rejected (coin EMA200, BTC regime, funding-crowded) this replays the frozen
F09 exit rule (initial ATR stop -> breakeven trigger -> ATR trail, via compute_f09_trailing_stop_update) on the
4H bars that followed, and reports mean R per rejecting gate. After a few weeks this answers, with data, the
question "is each filter adding or destroying expectancy?" WITHOUT touching the frozen spec or placing any order.
Any change to the spec must still go through pre-registration (trial registry) -- this only produces evidence.

Inputs: --decisions-csv (rows from f09_forward_symbol_decisions) and --candles-csv (instrument_name,timestamp_ms,
open,high,low,close; 4H bars, mainnet public). --spec defaults to config/f09_spec_v1.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FOUR_H_MS = 4 * 3600 * 1000


def simulate_trade(
    *, side: str, entry: float, atr: float, bars: Sequence[Mapping[str, float]], spec: Mapping[str, Any],
    max_bars: int = 120, round_trip_cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Replay one trade bar-by-bar. Conservative intrabar rule: stop is checked BEFORE the trailing update,
    and a gap through the stop fills at the bar open (worse), never at the stop."""
    from scripts.run_f09_testnet_live import compute_f09_trailing_stop_update

    side = side.upper()
    if side not in ("BUY", "SELL") or not (entry > 0 and atr > 0 and math.isfinite(entry + atr)):
        raise ValueError("bad trade inputs")
    risk = float(spec["exit_rule"]["initial_stop_atr_mult"]) * atr
    stop = entry - risk if side == "BUY" else entry + risk
    exit_px, reason, held = None, "TIME_STOP_OPEN", 0
    for i, b in enumerate(bars[:max_bars], start=1):
        o, h, l, c = (float(b[k]) for k in ("open", "high", "low", "close"))
        held = i
        hit = (l <= stop) if side == "BUY" else (h >= stop)
        if hit:
            gap = (o <= stop) if side == "BUY" else (o >= stop)
            exit_px, reason = (o if gap else stop), "STOP"
            break
        upd = compute_f09_trailing_stop_update(side=side, entry_price=entry, current_stop_price=stop,
                                               bar_high=h, bar_low=l, atr=atr, spec=spec)
        if upd is not None:
            stop = upd
        exit_px = c
    if exit_px is None:
        return {"r": None, "reason": "NO_BARS", "bars_held": 0}
    pnl = (exit_px - entry) if side == "BUY" else (entry - exit_px)
    cost = entry * round_trip_cost_bps / 1e4
    return {"r": (pnl - cost) / risk, "reason": reason, "bars_held": held}


def attribute_by_gate(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """outcomes: [{gate, r}] -> per-gate n, mean R, win rate, and a crude 95% interval on the mean."""
    by: dict[str, list[float]] = defaultdict(list)
    for o in outcomes:
        if o.get("r") is not None and math.isfinite(o["r"]):
            by[str(o["gate"])].append(float(o["r"]))
    out = {}
    for g, rs in sorted(by.items()):
        n = len(rs)
        m = statistics.fmean(rs)
        se = (statistics.stdev(rs) / math.sqrt(n)) if n > 1 else float("nan")
        out[g] = {"n": n, "mean_r": round(m, 3), "win_rate": round(sum(r > 0 for r in rs) / n, 3),
                  "ci95_low": round(m - 1.96 * se, 3) if n > 1 else float("nan"),
                  "ci95_high": round(m + 1.96 * se, 3) if n > 1 else float("nan")}
    return out


def gate_for_row(row: Mapping[str, Any], *, max_fz: float) -> tuple[str, str] | None:
    """Return (gate_that_rejected, side) for a rejected breakout, else None (not a breakout / actually traded)."""
    def f(k):
        try:
            x = float(row.get(k))
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None
    close, dh, dl, p200, b200, fz = (f(k) for k in ("mainnet_close", "donchian_high", "donchian_low", "price_vs_ema200", "btc_ema200", "funding_zscore_72h"))
    code = str(row.get("reason_code") or "")
    if None in (close, dh, dl) or code.startswith(("SKIP_ZERO", "SKIP_YOUNG", "SKIP_OUTSIDE", "SKIP_INDICATORS", "HOLD_")):
        return None
    side = "BUY" if close > dh else ("SELL" if close < dl else None)
    if side is None or str(row.get("decision") or "").startswith("SIGNAL_"):
        return None
    if p200 is None or (side == "BUY") != (p200 > 0):
        return f"coin_ema200_{side}", side
    if b200 is None or (side == "BUY") != (b200 > 0):
        return f"btc_regime_{side}", side
    if fz is not None and abs(fz) >= max_fz:
        return f"funding_crowded_{side}", side
    return None


def run(decisions: Sequence[Mapping[str, Any]], candles: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], *,
        max_fz: float, cost_bps: float) -> dict[str, Any]:
    bars_by_inst: dict[str, list[dict[str, float]]] = defaultdict(list)
    for c in candles:
        bars_by_inst[str(c["instrument_name"])].append({k: float(c[k]) for k in ("timestamp_ms", "open", "high", "low", "close")})
    for v in bars_by_inst.values():
        v.sort(key=lambda b: b["timestamp_ms"])
    outcomes, skipped_no_bars = [], 0
    seen = set()
    for d in decisions:
        g = gate_for_row(d, max_fz=max_fz)
        if not g:
            continue
        gate, side = g
        key = (d.get("instrument_name"), d.get("bar_timestamp_ms"))
        if key in seen:
            continue
        seen.add(key)
        t = int(float(d["bar_timestamp_ms"]))
        future = [b for b in bars_by_inst.get(str(d.get("instrument_name")), []) if b["timestamp_ms"] > t]
        atr, entry = float(d["atr"]), float(d["mainnet_close"])
        if not future:
            skipped_no_bars += 1
            continue
        res = simulate_trade(side=side, entry=entry, atr=atr, bars=future, spec=spec, round_trip_cost_bps=cost_bps)
        outcomes.append({"gate": gate, **res})
    return {"by_gate": attribute_by_gate(outcomes), "trades_simulated": len(outcomes), "skipped_no_future_bars": skipped_no_bars,
            "caveat": "Small-n, overlapping, highly correlated samples: treat as hypothesis evidence, never as proof; "
                      "promote nothing without pre-registration and Gate-E-style evidence."}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions-csv", required=True)
    ap.add_argument("--candles-csv", required=True)
    ap.add_argument("--spec", default="config/f09_spec_v1.json")
    ap.add_argument("--max-fz", type=float, required=True, help="funding |z| threshold from the spec")
    ap.add_argument("--cost-bps", type=float, default=10.0, help="round-trip fees+slippage assumption")
    a = ap.parse_args()
    with open(a.decisions_csv, newline="", encoding="utf-8") as fh:
        dec = list(csv.DictReader(fh))
    with open(a.candles_csv, newline="", encoding="utf-8") as fh:
        can = list(csv.DictReader(fh))
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    print(json.dumps(run(dec, can, spec, max_fz=a.max_fz, cost_bps=a.cost_bps), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
