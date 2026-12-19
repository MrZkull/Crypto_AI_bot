"""Drift-removed Block-Bootstrap Path Simulator for F09/F10/A01 risk characterization.

Generates forward synthetic OHLC paths via circular moving-block bootstrap of
empirical relative candle shapes with sample drift removed, preserving short-horizon
volatility clustering and autocorrelation without leaking future trend bias.
Intended strictly as an offline risk descriptor and A01 baseline feature.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Mapping, Sequence

import pandas as pd

from scripts.f09_counterfactual_outcomes import simulate_trade

DEFAULT_SIM_SPEC: dict[str, Any] = {
    "exit_rule": {
        "initial_stop_atr_mult": 2.0,
        "breakeven_trigger_atr": 1.5,
        "trailing_stop_atr_mult": 2.5,
    }
}


def extract_de_drifted_candle_templates(
    bars_df: pd.DataFrame,
    *,
    remove_drift: bool = True,
) -> list[dict[str, float]]:
    """Extract (log_close_ret, open_ratio, high_ratio, low_ratio) templates from OHLC bars."""
    if bars_df is None or len(bars_df) < 3:
        raise ValueError("Need at least 3 historical bars to build bootstrap templates")

    closes = [float(x) for x in bars_df["close"].tolist()]
    opens = [float(x) for x in bars_df["open"].tolist()]
    highs = [float(x) for x in bars_df["high"].tolist()]
    lows = [float(x) for x in bars_df["low"].tolist()]

    raw_log_rets: list[float] = []
    ratios: list[tuple[float, float, float]] = []
    for i in range(1, len(closes)):
        prev_c = closes[i - 1]
        c = closes[i]
        o = opens[i]
        h = max(highs[i], o, c)
        l = min(lows[i], o, c)
        if prev_c <= 0 or c <= 0 or o <= 0 or h <= 0 or l <= 0:
            continue
        raw_log_rets.append(math.log(c / prev_c))
        ratios.append((o / prev_c, h / c, l / c))

    if len(raw_log_rets) < 2:
        raise ValueError("Insufficient valid positive OHLC transitions")

    drift = statistics.fmean(raw_log_rets) if remove_drift else 0.0
    templates: list[dict[str, float]] = []
    for lr, (o_rat, h_rat, l_rat) in zip(raw_log_rets, ratios):
        templates.append({
            "log_ret": lr - drift,
            "open_ratio": o_rat,
            "high_ratio": max(1.0, h_rat),
            "low_ratio": min(1.0, max(1e-6, l_rat)),
        })
    return templates


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _first_hit_1r_from_bars(
    *,
    side: str,
    entry: float,
    risk: float,
    bars: Sequence[Mapping[str, float]],
) -> int:
    side_u = side.upper()
    stop_px = entry - risk if side_u == "BUY" else entry + risk
    tp1_px = entry + risk if side_u == "BUY" else entry - risk
    for b in bars:
        h = float(b["high"])
        l = float(b["low"])
        if side_u == "BUY":
            if l <= stop_px:
                return 0
            if h >= tp1_px:
                return 1
        else:
            if h >= stop_px:
                return 0
            if l <= tp1_px:
                return 1
    if bars:
        last_c = float(bars[-1]["close"])
        return 1 if ((last_c > entry) if side_u == "BUY" else (last_c < entry)) else 0
    return 0


def block_bootstrap_path_risk(
    *,
    side: str,
    entry: float,
    atr: float,
    history_df: pd.DataFrame,
    spec: Mapping[str, Any] | None = None,
    n_paths: int = 500,
    horizon_bars: int = 60,
    block_size: int = 6,
    remove_drift: bool = True,
    round_trip_cost_bps: float = 10.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate drift-removed block-bootstrap paths and return path-risk distribution."""
    side_u = str(side or "").strip().upper()
    if side_u not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported side: {side!r}")
    if entry <= 0 or atr <= 0 or not math.isfinite(entry + atr):
        raise ValueError("entry and atr must be finite positive numbers")
    if n_paths < 1 or horizon_bars < 1 or block_size < 1:
        raise ValueError("n_paths, horizon_bars, and block_size must be positive")

    active_spec = spec if spec is not None else DEFAULT_SIM_SPEC
    templates = extract_de_drifted_candle_templates(history_df, remove_drift=remove_drift)
    m = len(templates)
    risk = float(active_spec["exit_rule"]["initial_stop_atr_mult"]) * atr
    rng = random.Random(seed)

    r_outcomes: list[float] = []
    bars_held_list: list[int] = []
    tp1_hits = 0
    stop_exits = 0

    for _ in range(n_paths):
        synth_bars: list[dict[str, float]] = []
        cur_c = float(entry)
        while len(synth_bars) < horizon_bars:
            start = rng.randrange(m)
            for k in range(block_size):
                if len(synth_bars) >= horizon_bars:
                    break
                tpl = templates[(start + k) % m]
                prev_c = cur_c
                open_px = max(1e-9, prev_c * tpl["open_ratio"])
                cur_c = max(1e-9, prev_c * math.exp(tpl["log_ret"]))
                high_px = max(open_px, cur_c, cur_c * tpl["high_ratio"])
                low_px = min(open_px, cur_c, cur_c * tpl["low_ratio"])
                synth_bars.append({
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": cur_c,
                })

        if _first_hit_1r_from_bars(side=side_u, entry=entry, risk=risk, bars=synth_bars) == 1:
            tp1_hits += 1
        sim = simulate_trade(
            side=side_u,
            entry=entry,
            atr=atr,
            bars=synth_bars,
            spec=active_spec,
            max_bars=horizon_bars,
            round_trip_cost_bps=round_trip_cost_bps,
        )
        if sim.get("r") is not None and math.isfinite(float(sim["r"])):
            r_outcomes.append(float(sim["r"]))
        bars_held_list.append(int(sim.get("bars_held") or 0))
        if sim.get("reason") == "STOP":
            stop_exits += 1

    sorted_r = sorted(r_outcomes)
    sorted_bars = sorted(bars_held_list)
    mean_r = statistics.fmean(sorted_r) if sorted_r else 0.0
    return {
        "n_paths": n_paths,
        "horizon_bars": horizon_bars,
        "block_size": block_size,
        "drift_removed": remove_drift,
        "p_tp1r_before_sl": round(tp1_hits / n_paths, 4),
        "p_stop": round(stop_exits / n_paths, 4),
        "mean_r": round(mean_r, 4),
        "p10_r": round(_percentile(sorted_r, 0.10), 4),
        "p50_r": round(_percentile(sorted_r, 0.50), 4),
        "p90_r": round(_percentile(sorted_r, 0.90), 4),
        "median_bars_held": int(_percentile([float(b) for b in sorted_bars], 0.50)),
    }


def brier_calibration_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    """Compute Brier score across predicted P(+1R before -1R) probabilities and binary outcomes."""
    if len(probs) != len(outcomes) or not probs:
        raise ValueError("probs and outcomes must be equal non-zero length")
    total = 0.0
    for p, y in zip(probs, outcomes):
        total += (max(0.0, min(1.0, float(p))) - (1.0 if int(y) > 0 else 0.0)) ** 2
    return round(total / len(probs), 6)
