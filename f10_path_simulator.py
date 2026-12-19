"""Politis-White Stationary Bootstrap Path Simulator with Full-History Volatility Scaling.

Models the explicit drift-removed NO-EDGE NULL BASELINE:
1. Uses full available historical OHLC bars (never truncates to a short recent slice).
2. Divides empirical log-returns by rolling volatility (sigma_t) so quiet and crisis
   regimes share standardized shocks without throwing away data.
3. Removes sample drift from standardized residuals and labels all outputs explicitly as
   the drift-free zero-edge null baseline (edge = realized outcome minus null baseline;
   Brier calibration vs realized outcomes is labeled as brier_vs_null_baseline).
4. Resamples standardized shocks via circular Politis-White stationary bootstrap
   (geometric random block lengths with mean block length chosen automatically from
   empirical autocorrelation, plus sensitivity across [5, 10, 20, 40]) and rescales by
   current rolling volatility (sigma_now).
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


def estimate_politis_white_block_len(series: Sequence[float], *, min_len: int = 2, max_len: int | None = None) -> int:
    """Estimate optimal expected block length using Politis-White autocorrelation heuristic."""
    n = len(series)
    cap = max_len if max_len is not None else max(min_len, min(60, n // 4))
    if n < 12:
        return max(min_len, min(6, cap))

    abs_s = [abs(x) for x in series]
    mean_a = statistics.fmean(abs_s)
    centered = [x - mean_a for x in abs_s]
    var = sum(x * x for x in centered)
    if var <= 1e-18:
        return max(min_len, min(6, cap))

    max_k = min(30, n // 4)
    gamma0 = var / n
    g_sum = 0.0
    d_sum = 0.0
    # Flat-top trapezoidal kernel weighting of sample autocorrelations of |r_t|
    for k in range(1, max_k + 1):
        cov = sum(centered[i] * centered[i - k] for k in [k] for i in range(k, n)) / n
        rho = cov / gamma0
        wt = 1.0 if k <= max_k / 2 else max(0.0, 2.0 * (1.0 - k / max_k))
        g_sum += 2.0 * wt * abs(k) * abs(rho)
        d_sum += wt * (1.0 + 2.0 * abs(rho))

    if d_sum <= 1e-12 or g_sum <= 1e-12:
        return max(min_len, min(6, cap))
    l_opt = round(((2.0 * g_sum * g_sum / d_sum) * n) ** (1.0 / 3.0))
    return int(max(min_len, min(cap, l_opt)))


def extract_vol_standardized_templates(
    bars_df: pd.DataFrame,
    *,
    vol_window: int = 20,
    remove_drift: bool = True,
) -> tuple[list[dict[str, float]], float]:
    """Standardize full-history OHLC returns by rolling volatility and subtract drift."""
    if bars_df is None or len(bars_df) < 6:
        raise ValueError("Need at least 6 historical bars to build volatility-standardized templates")

    closes = [float(x) for x in bars_df["close"].tolist()]
    opens = [float(x) for x in bars_df["open"].tolist()]
    highs = [float(x) for x in bars_df["high"].tolist()]
    lows = [float(x) for x in bars_df["low"].tolist()]

    transitions: list[tuple[float, float, float, float]] = []
    for i in range(1, len(closes)):
        prev_c = closes[i - 1]
        c = closes[i]
        o = opens[i]
        h = max(highs[i], o, c)
        l = min(lows[i], o, c)
        if prev_c <= 0 or c <= 0 or o <= 0 or h <= 0 or l <= 0:
            continue
        transitions.append((math.log(c / prev_c), math.log(o / prev_c), math.log(h / c), math.log(l / c)))

    if len(transitions) < 4:
        raise ValueError("Insufficient valid positive OHLC transitions")

    log_rets = [t[0] for t in transitions]
    raw_vols: list[float] = []
    w = max(3, int(vol_window))
    for i in range(len(log_rets)):
        lo = max(0, i - w + 1)
        win = log_rets[lo:i + 1]
        sd = statistics.stdev(win) if len(win) >= 2 else abs(win[0])
        raw_vols.append(sd)

    sigma_series: list[float] = []
    pos_so_far: list[float] = []
    for v in raw_vols:
        if v > 1e-8:
            pos_so_far.append(v)
        trailing_med = statistics.median(pos_so_far) if pos_so_far else 0.01
        floor_vol = max(1e-6, trailing_med * 0.25)
        sigma_series.append(max(floor_vol, v))
    sigma_now = sigma_series[-1]

    z_rets = [lr / sig for lr, sig in zip(log_rets, sigma_series)]
    z_drift = statistics.fmean(z_rets) if remove_drift else 0.0

    templates: list[dict[str, float]] = []
    for z_lr, (_, lr_o, lr_h, lr_l), sig in zip(z_rets, transitions, sigma_series):
        templates.append({
            "z_ret": z_lr - z_drift,
            "z_open": lr_o / sig,
            "z_high": max(0.0, lr_h / sig),
            "z_low": min(0.0, lr_l / sig),
            "sigma_t": sig,
        })
    return templates, sigma_now


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * max(0.0, min(1.0, q))
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _first_hit_1r_from_bars(*, side: str, entry: float, risk: float, bars: Sequence[Mapping[str, float]]) -> int:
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


def stationary_bootstrap_path_risk(
    *,
    side: str,
    entry: float,
    atr: float,
    history_df: pd.DataFrame,
    spec: Mapping[str, Any] | None = None,
    n_paths: int = 500,
    horizon_bars: int = 60,
    mean_block_len: int | None = None,
    vol_window: int = 20,
    remove_drift: bool = True,
    round_trip_cost_bps: float = 10.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Politis-White stationary bootstrap on volatility-standardized full-history returns."""
    side_u = str(side or "").strip().upper()
    if side_u not in {"BUY", "SELL"}:
        raise ValueError(f"Unsupported side: {side!r}")
    if entry <= 0 or atr <= 0 or not math.isfinite(entry + atr):
        raise ValueError("entry and atr must be finite positive numbers")
    if n_paths < 1 or horizon_bars < 1:
        raise ValueError("n_paths and horizon_bars must be positive")

    active_spec = spec if spec is not None else DEFAULT_SIM_SPEC
    templates, sigma_now = extract_vol_standardized_templates(
        history_df, vol_window=vol_window, remove_drift=remove_drift
    )
    m = len(templates)
    pw_len = estimate_politis_white_block_len([t["z_ret"] for t in templates])
    used_block_len = max(2, int(mean_block_len)) if mean_block_len is not None else pw_len
    p_new_block = min(1.0, 1.0 / used_block_len)

    risk = float(active_spec["exit_rule"]["initial_stop_atr_mult"]) * atr
    rng = random.Random(seed)

    r_outcomes: list[float] = []
    bars_held_list: list[int] = []
    tp1_hits = 0
    stop_exits = 0

    for _ in range(n_paths):
        synth_bars: list[dict[str, float]] = []
        cur_c = float(entry)
        idx = rng.randrange(m)
        for step in range(horizon_bars):
            if step > 0 and rng.random() < p_new_block:
                idx = rng.randrange(m)
            elif step > 0:
                idx = (idx + 1) % m

            tpl = templates[idx]
            prev_c = cur_c
            open_px = max(1e-9, prev_c * math.exp(max(-0.5, min(0.5, tpl["z_open"] * sigma_now))))
            cur_c = max(1e-9, prev_c * math.exp(max(-0.5, min(0.5, tpl["z_ret"] * sigma_now))))
            high_px = max(open_px, cur_c, cur_c * math.exp(min(0.5, tpl["z_high"] * sigma_now)))
            low_px = min(open_px, cur_c, cur_c * math.exp(max(-0.5, tpl["z_low"] * sigma_now)))
            synth_bars.append({"open": open_px, "high": high_px, "low": low_px, "close": cur_c})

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
        "model_role": "NO_EDGE_NULL_BASELINE" if remove_drift else "UNADJUSTED_DRIFT_BOOTSTRAP",
        "bootstrap_method": "POLITIS_WHITE_STATIONARY_VOL_SCALED",
        "n_paths": n_paths,
        "horizon_bars": horizon_bars,
        "politis_white_block_len": pw_len,
        "mean_block_len": used_block_len,
        "history_bars_used": len(history_df),
        "sigma_now": round(sigma_now, 6),
        "sigma_series_trailing_only": True,
        "drift_removed": remove_drift,
        "p_tp1r_before_sl": round(tp1_hits / n_paths, 4),
        "p_stop": round(stop_exits / n_paths, 4),
        "mean_r": round(mean_r, 4),
        "p10_r": round(_percentile(sorted_r, 0.10), 4),
        "p50_r": round(_percentile(sorted_r, 0.50), 4),
        "p90_r": round(_percentile(sorted_r, 0.90), 4),
        "median_bars_held": int(_percentile([float(b) for b in sorted_bars], 0.50)),
    }


def block_bootstrap_sensitivity(
    *,
    side: str,
    entry: float,
    atr: float,
    history_df: pd.DataFrame,
    block_lengths: Sequence[int] = (5, 10, 20, 40),
    spec: Mapping[str, Any] | None = None,
    n_paths: int = 300,
    horizon_bars: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Report stationary bootstrap risk metrics across Politis-White optimal length and [5, 10, 20, 40]."""
    pw = stationary_bootstrap_path_risk(
        side=side, entry=entry, atr=atr, history_df=history_df, spec=spec,
        n_paths=n_paths, horizon_bars=horizon_bars, mean_block_len=None, seed=seed,
    )
    sweep = {
        f"L_{bl}": stationary_bootstrap_path_risk(
            side=side, entry=entry, atr=atr, history_df=history_df, spec=spec,
            n_paths=n_paths, horizon_bars=horizon_bars, mean_block_len=int(bl), seed=seed,
        )
        for bl in block_lengths
    }
    p_vals = [v["p_tp1r_before_sl"] for v in sweep.values()]
    m_vals = [v["mean_r"] for v in sweep.values()]
    p10_vals = [v["p10_r"] for v in sweep.values()]
    band = {
        "selected_best_l": None,
        "block_lengths": list(block_lengths),
        "p_tp1r_band": [min(p_vals), max(p_vals)],
        "mean_r_band": [min(m_vals), max(m_vals)],
        "p10_r_band": [min(p10_vals), max(p10_vals)],
    }
    return {"politis_white": pw, "sensitivity": sweep, "sensitivity_band": band}


def block_bootstrap_path_risk(
    *,
    side: str,
    entry: float,
    atr: float,
    history_df: pd.DataFrame,
    spec: Mapping[str, Any] | None = None,
    n_paths: int = 500,
    horizon_bars: int = 60,
    block_size: int | None = None,
    remove_drift: bool = True,
    round_trip_cost_bps: float = 10.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Backward-compatible wrapper delegating to Politis-White vol-scaled stationary bootstrap."""
    return stationary_bootstrap_path_risk(
        side=side,
        entry=entry,
        atr=atr,
        history_df=history_df,
        spec=spec,
        n_paths=n_paths,
        horizon_bars=horizon_bars,
        mean_block_len=block_size,
        remove_drift=remove_drift,
        round_trip_cost_bps=round_trip_cost_bps,
        seed=seed,
    )


def brier_vs_null_baseline(null_probs: Sequence[float], outcomes: Sequence[int]) -> float:
    """Brier score of the zero-edge null baseline against realized binary outcomes (miscalibration => edge signal)."""
    if len(null_probs) != len(outcomes) or not null_probs:
        raise ValueError("probs and outcomes must be equal non-zero length")
    total = 0.0
    for p, y in zip(null_probs, outcomes):
        total += (max(0.0, min(1.0, float(p))) - (1.0 if int(y) > 0 else 0.0)) ** 2
    return round(total / len(null_probs), 6)


def brier_calibration_score(probs: Sequence[float], outcomes: Sequence[int]) -> float:
    """Alias for brier_vs_null_baseline."""
    return brier_vs_null_baseline(probs, outcomes)
