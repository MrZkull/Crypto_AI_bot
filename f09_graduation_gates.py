"""Pre-registered Gate O (Operations) and Gate E (Bayesian Sequential Edge) evaluator for F09."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def evaluate_gate_o_operations(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Gate O (Operations) required to unlock a loss-capped Mainnet canary."""
    checks = {
        "x01_clean_days_gte_14": float(metrics.get("x01_clean_days", 0)) >= 14.0,
        "f09_forward_days_gte_28": float(metrics.get("f09_forward_days", 0)) >= 28.0,
        "zero_unprotected_positions": int(metrics.get("unprotected_positions", 1)) == 0,
        "zero_unreconciled_positions": int(metrics.get("unreconciled_positions", 1)) == 0,
        "slot_realization_gte_99pct": float(metrics.get("slot_realization_pct", 0.0)) >= 99.0,
        "shadow_costs_within_budget": bool(metrics.get("shadow_costs_within_budget", False)),
        "kill_switch_drills_passed": bool(metrics.get("kill_switch_drills_passed", False)),
        "legal_and_tax_checks_done": bool(metrics.get("legal_and_tax_checks_done", False)),
    }
    passed = all(checks.values())
    return {
        "gate": "GATE_O_OPERATIONS",
        "passed": passed,
        "verdict": "UNLOCK_LOSS_CAPPED_CANARY" if passed else "BLOCKED",
        "checks": checks,
        "missing": [k for k, ok in checks.items() if not ok],
    }


def evaluate_gate_e_bayesian_sequential(
    prospective_shadow_r_multiples: Sequence[float],
    *,
    prior_mean_r: float = 0.0,
    prior_sd_r: float = 0.15,
    assumed_obs_sd_r: float = 1.20,
    tier_thresholds: tuple[float, float, float] = (0.80, 0.90, 0.95),
    min_prospective_trades: int = 80,
    effective_sample_size: float | None = None,
) -> dict[str, Any]:
    """Evaluate Gate E (Edge) using prospective Mainnet paper-shadow R-multiples only.

    Uses a conjugate Normal-Normal sequential update with a skeptical prior centered at 0.0R.
    Never pools Testnet fills or in-sample backtest trades.
    """
    vals = [float(x) for x in prospective_shadow_r_multiples if math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        return {
            "gate": "GATE_E_BAYESIAN_SEQUENTIAL",
            "prospective_trades": 0,
            "effective_sample_size": 0.0,
            "sample_mean_r": None,
            "sample_sd_r": None,
            "posterior_mean_r": round(prior_mean_r, 6),
            "posterior_sd_r": round(prior_sd_r, 6),
            "prob_positive_expectancy": 0.5,
            "unlocked_tier": 0,
            "verdict": "CANARY_ONLY_NO_PROSPECTIVE_TRADES",
        }

    arr = np.asarray(vals, dtype=np.float64)
    sample_mean = float(np.mean(arr))
    sample_sd = float(np.std(arr, ddof=1)) if n >= 2 else float(assumed_obs_sd_r)
    obs_var = max(float(sample_sd if n >= 10 else assumed_obs_sd_r) ** 2, 1e-6)
    n_eff = float(n) if effective_sample_size is None else max(1.0, min(float(n), float(effective_sample_size)))
    prior_prec = 1.0 / (float(prior_sd_r) ** 2)
    data_prec = n_eff / obs_var

    post_var = 1.0 / (prior_prec + data_prec)
    post_sd = math.sqrt(post_var)
    post_mean = post_var * (prior_prec * float(prior_mean_r) + data_prec * sample_mean)
    z = post_mean / post_sd if post_sd > 1e-12 else 0.0
    prob_pos = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    t1, t2, t3 = tier_thresholds
    if n < int(min_prospective_trades):
        tier, verdict = 0, "INSUFFICIENT_PROSPECTIVE_TRADES"
    elif prob_pos >= t3:
        tier, verdict = 3, "TIER_3_FULL_SCALE"
    elif prob_pos >= t2:
        tier, verdict = 2, "TIER_2_MEDIUM_SCALE"
    elif prob_pos >= t1:
        tier, verdict = 1, "TIER_1_INITIAL_SCALE"
    else:
        tier, verdict = 0, "HOLD_AT_CANARY_CAP"

    return {
        "gate": "GATE_E_BAYESIAN_SEQUENTIAL",
        "prospective_trades": n,
        "effective_sample_size": round(n_eff, 3),
        "min_prospective_trades_required": int(min_prospective_trades),
        "sample_mean_r": round(sample_mean, 5),
        "sample_sd_r": round(sample_sd, 5),
        "posterior_mean_r": round(post_mean, 5),
        "posterior_sd_r": round(post_sd, 5),
        "prob_positive_expectancy": round(float(prob_pos), 5),
        "tier_thresholds": {"tier_1": t1, "tier_2": t2, "tier_3": t3},
        "unlocked_tier": tier,
        "verdict": verdict,
    }


def build_per_symbol_cost_table_bps(
    screen_rows: Sequence[Mapping[str, Any]],
    *,
    taker_fee_bps_per_side: float = 5.0,
    min_impact_bps_per_side: float = 1.5,
    reference_order_usd: float = 2500.0,
) -> dict[str, float]:
    """Compute realistic round-trip bps cost per instrument from live orderbook spread and depth."""
    table: dict[str, float] = {}
    for row in screen_rows:
        inst = str(row.get("instrument_name") or "").strip()
        if not inst:
            continue
        spread_bps = float(row.get("spread_bps") or 10.0)
        depth_10bps = max(float(row.get("depth_10bps_usdc") or 0.0), 1.0)
        # Linear market-impact proxy scaled to +/-10 bps book depth
        impact_per_side = max(min_impact_bps_per_side, (reference_order_usd / depth_10bps) * 10.0)
        round_trip_bps = (2.0 * taker_fee_bps_per_side) + spread_bps + (2.0 * impact_per_side)
        table[inst] = round(float(round_trip_bps), 2)
    return table


def apply_mainnet_correlation_overlay(
    planned_entries: Sequence[Mapping[str, Any]],
    open_positions: Sequence[Mapping[str, Any]],
    *,
    max_same_dir_cluster: int = 2,
    risk_per_trade_pct: float = 0.35,
    daily_loss_halt_pct: float = 1.5,
    weekly_loss_halt_pct: float = 3.0,
    total_dd_halt_pct: float = 8.0,
    current_daily_dd_pct: float = 0.0,
    current_weekly_dd_pct: float = 0.0,
    current_total_dd_pct: float = 0.0,
) -> dict[str, Any]:
    """Apply Mainnet capital-ramp overlay outside the frozen F09 strategy spec."""
    if (
        current_daily_dd_pct >= daily_loss_halt_pct
        or current_weekly_dd_pct >= weekly_loss_halt_pct
        or current_total_dd_pct >= total_dd_halt_pct
    ):
        return {
            "halted": True,
            "reason": "EXTERNAL_DRAWDOWN_CIRCUIT_BREAKER",
            "approved_entries": [],
            "blocked_entries": list(planned_entries),
        }

    open_counts = {"BUY": 0, "SELL": 0}
    for pos in open_positions:
        side = str(pos.get("side") or pos.get("direction") or "").upper()
        if side in open_counts:
            open_counts[side] += 1

    approved: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for entry in planned_entries:
        side = str(entry.get("side") or "").upper()
        if side in open_counts and open_counts[side] >= int(max_same_dir_cluster):
            blocked.append({**dict(entry), "overlay_reason": f"CLUSTER_CAP_{max_same_dir_cluster}"})
        else:
            if side in open_counts:
                open_counts[side] += 1
            approved.append({**dict(entry), "overlay_risk_pct": float(risk_per_trade_pct)})

    return {
        "halted": False,
        "approved_entries": approved,
        "blocked_entries": blocked,
    }


def evaluate_gate_o_split(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Split Gate O into Plumbing Health (flat F09 heartbeat counts) vs F09 Entry-Path Canary."""
    plumbing_checks = {
        "x01_clean_days_gte_14": float(metrics.get("x01_clean_days", 0)) >= 14.0,
        "f09_heartbeat_days_gte_28": float(metrics.get("f09_forward_days", 0)) >= 28.0,
        "zero_unprotected_positions": int(metrics.get("unprotected_positions", 1)) == 0,
        "zero_unreconciled_positions": int(metrics.get("unreconciled_positions", 1)) == 0,
        "slot_realization_gte_99pct": float(metrics.get("slot_realization_pct", 0.0)) >= 99.0,
        "kill_switch_drills_passed": bool(metrics.get("kill_switch_drills_passed", False)),
    }
    canary_checks = {
        "f09_canary_entry_fill_verified": int(metrics.get("f09_canary_fills_verified", 0)) >= 1,
        "f09_canary_trailing_stop_edit_verified": bool(metrics.get("f09_canary_trailing_edit_verified", False)),
        "f09_canary_reconcile_verified": bool(metrics.get("f09_canary_reconcile_verified", False)),
    }
    plumbing_ok = all(plumbing_checks.values())
    canary_ok = all(canary_checks.values())
    return {
        "gate": "GATE_O_SPLIT",
        "plumbing_health_passed": plumbing_ok,
        "f09_path_canary_passed": canary_ok,
        "all_gate_o_passed": plumbing_ok and canary_ok,
        "plumbing_checks": plumbing_checks,
        "canary_checks": canary_checks,
        "note": "Strategy edge (SPRT / Gate E) is evaluated separately from Gate O plumbing & canary checks.",
    }


def cluster_correlated_trades_by_bar(
    trades: Sequence[Mapping[str, Any]],
    *,
    intra_cluster_rho: float = 0.65,
    bucket_ms: int = 4 * 3600 * 1000,
) -> dict[str, Any]:
    """Compute Kish effective sample size across same-bar correlated crypto breakouts."""
    rho = max(0.0, min(0.99, float(intra_cluster_rho)))
    clusters: dict[int, list[Mapping[str, Any]]] = {}
    for idx, t in enumerate(trades):
        ts_raw = t.get("timestamp_ms") or t.get("entry_ts_ms")
        bucket = (int(ts_raw) // int(bucket_ms)) if ts_raw is not None else -(idx + 1)
        clusters.setdefault(bucket, []).append(t)

    n_eff = 0.0
    for grp in clusters.values():
        k = len(grp)
        n_eff += float(k) / (1.0 + max(0, k - 1) * rho)
    return {
        "raw_trades": len(trades),
        "clusters": len(clusters),
        "intra_cluster_rho": rho,
        "effective_sample_size": round(n_eff, 3),
    }


def estimate_gate_e_time_to_target(
    n_trades: int,
    elapsed_days: float,
    *,
    target_trades: int = 80,
) -> dict[str, Any]:
    """Estimate calendar days required to hit Gate E sample target from observed signal cadence."""
    remaining = max(0, int(target_trades) - int(n_trades))
    rate = float(n_trades) / max(float(elapsed_days), 1e-6) if n_trades > 0 and elapsed_days > 0 else 0.0
    est_days = (remaining / rate) if rate > 1e-9 else None
    return {
        "observed_trades": int(n_trades),
        "target_trades": int(target_trades),
        "remaining_trades": remaining,
        "trades_per_day": round(rate, 4),
        "estimated_days_remaining": round(est_days, 1) if est_days is not None else None,
        "status": "TARGET_REACHED" if remaining == 0 else ("ACTIVE_CADENCE" if rate > 0 else "ZERO_CADENCE"),
    }


def compute_implementation_shortfall_bps(
    shadow_trades: Sequence[Mapping[str, Any]],
    live_trades: Sequence[Mapping[str, Any]],
    *,
    maker_switch_threshold_bps: float = 10.0,
) -> dict[str, Any]:
    """Measure execution shortfall (bps) comparing live fills vs paper-shadow reference price."""
    by_key: dict[str, Mapping[str, Any]] = {}
    for s in shadow_trades:
        key = str(s.get("signal_key") or f"{s.get('instrument_name')}:{s.get('timestamp_ms')}")
        by_key[key] = s

    shortfalls: list[float] = []
    for lv in live_trades:
        key = str(lv.get("signal_key") or f"{lv.get('instrument_name')}:{lv.get('timestamp_ms')}")
        sh = by_key.get(key)
        if not sh:
            continue
        ref_px = float(sh.get("entry_price") or sh.get("reference_price") or 0.0)
        fill_px = float(lv.get("average_fill_price") or lv.get("entry_price") or 0.0)
        side = str(lv.get("side") or sh.get("side") or "BUY").upper()
        if ref_px > 0 and fill_px > 0:
            sign = 1.0 if side == "BUY" else -1.0
            shortfalls.append(((fill_px - ref_px) / ref_px) * 10000.0 * sign)

    if not shortfalls:
        return {"matched_trades": 0, "mean_shortfall_bps": None, "median_shortfall_bps": None, "recommend_maker_first": False}
    arr = np.asarray(shortfalls, dtype=np.float64)
    mean_bps = float(np.mean(arr))
    return {
        "matched_trades": len(shortfalls),
        "mean_shortfall_bps": round(mean_bps, 3),
        "median_shortfall_bps": round(float(np.median(arr)), 3),
        "p90_shortfall_bps": round(float(np.percentile(arr, 90)), 3),
        "recommend_maker_first": mean_bps > float(maker_switch_threshold_bps),
    }


def screen_carry_sleeve_opportunities(
    alt_features: Mapping[str, Any],
    *,
    min_annualized_carry_pct: float = 8.0,
) -> dict[str, Any]:
    """Screen market-neutral perpetual funding & basis carry opportunities uncorrelated with trend."""
    opportunities: list[dict[str, Any]] = []
    hl_funding = alt_features.get("hyperliquid_funding")
    if isinstance(hl_funding, Mapping):
        for coin, raw_rate in hl_funding.items():
            try:
                rate_1h = float(raw_rate)
            except (TypeError, ValueError):
                continue
            ann_pct = abs(rate_1h) * 24.0 * 365.0 * 100.0
            if math.isfinite(ann_pct) and ann_pct >= float(min_annualized_carry_pct):
                opportunities.append({
                    "coin": str(coin).upper(),
                    "hourly_funding_rate": rate_1h,
                    "annualized_carry_pct": round(ann_pct, 2),
                    "direction": "SHORT_PERP_LONG_SPOT" if rate_1h > 0 else "LONG_PERP_SHORT_SPOT",
                })
    opportunities.sort(key=lambda r: r["annualized_carry_pct"], reverse=True)
    return {
        "sleeve": "MARKET_NEUTRAL_FUNDING_BASIS_CARRY",
        "min_annualized_carry_pct": float(min_annualized_carry_pct),
        "opportunity_count": len(opportunities),
        "opportunities": opportunities[:10],
    }
