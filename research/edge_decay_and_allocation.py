"""Quarantined edge-decay monitor (bootstrapped CUSUM/SPRT), trial registry & DSR, and lane allocator."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

EULER_MASCHERONI = 0.5772156649015329


def compute_deflated_sharpe_ratio(
    returns: Sequence[float],
    *,
    num_trials: int,
    periods_per_year: float = 2190.0,
) -> dict[str, float]:
    """Compute Bailey & Lopez de Prado Deflated Sharpe Ratio (DSR) adjusted for honest trial count."""
    arr = np.asarray([float(x) for x in returns if math.isfinite(float(x))], dtype=np.float64)
    n = int(arr.size)
    trials = max(1, int(num_trials))
    if n < 3:
        return {"sr_annual": 0.0, "sr0_benchmark_annual": 0.0, "dsr": 0.0, "num_trials": float(trials)}
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return {"sr_annual": 0.0, "sr0_benchmark_annual": 0.0, "dsr": 0.0, "num_trials": float(trials)}

    sr_bar = float(np.mean(arr)) / std
    sr_ann = sr_bar * math.sqrt(float(periods_per_year))

    centered = arr - float(np.mean(arr))
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skew = m3 / (m2 ** 1.5) if m2 > 0 else 0.0
    kurt = m4 / (m2 ** 2) if m2 > 0 else 3.0

    if trials <= 1:
        sr0_bar = 0.0
    else:
        z1 = math.sqrt(2.0 * math.log(trials))
        z2 = (math.log(math.log(trials)) + math.log(4.0 * math.pi)) / (2.0 * z1)
        expected_max_z = (1.0 - EULER_MASCHERONI) * (z1 - z2) + EULER_MASCHERONI * math.sqrt(2.0 * math.log(trials * math.e))
        sr0_bar = expected_max_z / math.sqrt(max(1.0, float(n - 1)))

    denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)
    if denom_sq <= 1e-12:
        dsr = 0.0
    else:
        z = ((sr_bar - sr0_bar) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
        dsr = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    return {
        "sr_annual": round(float(sr_ann), 4),
        "sr0_benchmark_annual": round(float(sr0_bar * math.sqrt(float(periods_per_year))), 4),
        "dsr": round(max(0.0, min(1.0, float(dsr))), 6),
        "num_trials": float(trials),
    }


def append_trial_record(
    registry_path: str | Path,
    *,
    hypothesis: str,
    candidate_params: Mapping[str, Any],
    spec_hash: str,
    status: str,
    out_of_sample_metrics: Mapping[str, Any] | None = None,
    source: str = "quarantined_shadow_research",
) -> dict[str, Any]:
    """Append every tested variant (pass or fail) to trial_registry.json so trial counts stay honest."""
    path = Path(registry_path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": "1.0.0", "total_trials": 0, "trials": []}

    trials = list(data.get("trials") or [])
    next_idx = len(trials) + 1
    entry = {
        "trial_id": f"TRIAL-{next_idx:04d}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "hypothesis": str(hypothesis),
        "candidate_params": dict(candidate_params),
        "spec_hash": str(spec_hash),
        "status": str(status),
        "out_of_sample_metrics": dict(out_of_sample_metrics) if out_of_sample_metrics is not None else None,
    }
    trials.append(entry)
    data["total_trials"] = len(trials)
    data["trials"] = trials
    path.write_text(json.dumps(data, indent=2) + chr(10), encoding="utf-8")
    return entry


def evaluate_edge_decay_cusum_sprt(
    live_trade_returns: Sequence[float],
    *,
    expected_mean_return: float,
    expected_std_return: float,
    degraded_mean_return: float = 0.0,
    historical_reference_returns: Sequence[float] | None = None,
    cusum_slack_sigma: float = 0.25,
    cusum_shrink_threshold: float = 2.5,
    cusum_retire_threshold: float = 4.0,
    alpha_false_alarm: float = 0.05,
    beta_missed_decay: float = 0.10,
    bootstrap_draws: int = 400,
    seed: int = 42,
    log_only: bool = True,
) -> dict[str, Any]:
    """Run downward CUSUM & SPRT with optional empirical bootstrap thresholds for fat-tailed R-multiples.

    SHRINK_LANE_50PCT acts automatically; RETIRE_OR_HALT_LANE is flagged for human decision.
    """
    rets = [float(r) for r in live_trade_returns if math.isfinite(float(r))]
    sigma = max(float(expected_std_return), 1e-6)
    mu0 = float(expected_mean_return)
    mu1 = float(degraded_mean_return)
    if mu1 >= mu0:
        mu1 = mu0 - 0.5 * sigma

    def _cusum_path(seq: Sequence[float]) -> tuple[float, float]:
        s_val = 0.0
        peak = 0.0
        for r in seq:
            z = (mu0 - float(r)) / sigma
            s_val = max(0.0, s_val + z - float(cusum_slack_sigma))
            if s_val > peak:
                peak = s_val
        return s_val, peak

    s_neg, max_s_neg = _cusum_path(rets)

    # Empirical bootstrap thresholds when historical fat-tailed R-multiples are supplied
    eff_shrink_thr = float(cusum_shrink_threshold)
    eff_retire_thr = float(cusum_retire_threshold)
    threshold_mode = "PARAMETRIC_DEFAULT"
    if historical_reference_returns and len(historical_reference_returns) >= 20 and len(rets) >= 5:
        ref = np.asarray([float(x) for x in historical_reference_returns if math.isfinite(float(x))], dtype=np.float64)
        rng = np.random.default_rng(seed)
        peaks = []
        n_sim = max(10, len(rets))
        for _ in range(int(bootstrap_draws)):
            sample = rng.choice(ref, size=n_sim, replace=True)
            _, pk = _cusum_path(sample)
            peaks.append(pk)
        eff_shrink_thr = max(eff_shrink_thr, float(np.quantile(peaks, 0.90)))
        eff_retire_thr = max(eff_retire_thr, float(np.quantile(peaks, 0.98)))
        threshold_mode = "EMPIRICAL_BOOTSTRAP"

    llr = 0.0
    for r in rets:
        llr += ((mu1 - mu0) / (sigma ** 2)) * (r - 0.5 * (mu0 + mu1))

    upper_bound = math.log((1.0 - beta_missed_decay) / max(alpha_false_alarm, 1e-9))
    lower_bound = math.log(max(beta_missed_decay, 1e-9) / (1.0 - alpha_false_alarm))

    human_decision_required = False
    if s_neg >= eff_retire_thr or llr >= upper_bound:
        action = "RETIRE_OR_HALT_LANE"
        auto_action = "SHRINK_LANE_50PCT_AWAITING_HUMAN_RETIRE_APPROVAL"
        size_multiplier = 0.5
        human_decision_required = True
    elif s_neg >= eff_shrink_thr or llr >= 0.5 * upper_bound:
        action = "SHRINK_LANE_50PCT"
        auto_action = "SHRINK_LANE_50PCT"
        size_multiplier = 0.5
    elif llr <= lower_bound and len(rets) >= 15:
        action = "HEALTHY_CONFIRMED"
        auto_action = "KEEP_100PCT"
        size_multiplier = 1.0
    else:
        action = "MONITOR_CONTINUE"
        auto_action = "KEEP_100PCT"
        size_multiplier = 1.0

    effective_size_multiplier = 1.0 if log_only else size_multiplier
    return {
        "log_only": bool(log_only),
        "trade_count": len(rets),
        "threshold_mode": threshold_mode,
        "live_mean_return": round(float(np.mean(rets)), 6) if rets else 0.0,
        "expected_mean_return": round(mu0, 6),
        "degraded_mean_return": round(mu1, 6),
        "cusum_downward_sigma": round(s_neg, 4),
        "cusum_peak_sigma": round(max_s_neg, 4),
        "cusum_shrink_threshold": round(eff_shrink_thr, 4),
        "cusum_retire_threshold": round(eff_retire_thr, 4),
        "sprt_log_likelihood_ratio": round(llr, 4),
        "sprt_retire_bound": round(upper_bound, 4),
        "action": action,
        "auto_action": auto_action,
        "human_decision_required": human_decision_required,
        "recommended_size_multiplier": size_multiplier,
        "effective_size_multiplier": effective_size_multiplier,
    }


def compute_lane_capital_allocation(
    lanes: Sequence[Mapping[str, Any]],
    *,
    total_equity_usdc: float,
    portfolio_drawdown_pct: float,
    daily_loss_pct: float,
    max_daily_loss_pct: float = 0.02,
    constitution_risk_floor: float = 0.0025,
    constitution_risk_cap: float = 0.015,
    fixed_fractional_risk: float = 0.01,
    fractional_kelly: float = 0.25,
    min_trades_for_kelly: int = 100,
) -> dict[str, Any]:
    """Allocate per-lane risk: fixed fractional until N>=100 trades, then vol-targeted fractional-Kelly."""
    if daily_loss_pct >= max_daily_loss_pct:
        return {
            "halted": True,
            "halt_reason": "DAILY_EQUITY_LOSS_CAP_BREACHED",
            "portfolio_dd_multiplier": 0.0,
            "allocations": [],
        }

    if portfolio_drawdown_pct >= 0.20:
        dd_mult = 0.25
    elif portfolio_drawdown_pct >= 0.12:
        dd_mult = 0.50
    elif portfolio_drawdown_pct >= 0.06:
        dd_mult = 0.75
    else:
        dd_mult = 1.0

    allocations = []
    for lane in lanes:
        lane_id = str(lane.get("lane_id") or "UNKNOWN")
        sample_trades = int(lane.get("sample_trades") or 0)
        mu = float(lane.get("expected_return_per_trade") or 0.0)
        var = max(float(lane.get("return_variance") or 0.0), 1e-8)
        realized_vol_ann = max(float(lane.get("realized_vol_annual") or 0.30), 1e-4)
        target_vol_ann = max(float(lane.get("target_vol_annual") or 0.15), 1e-4)
        decay_mult = float(lane.get("decay_size_multiplier", 1.0))

        full_kelly = max(0.0, mu / var)
        frac_kelly_risk = full_kelly * float(fractional_kelly)
        vol_target_risk = constitution_risk_cap * min(1.5, target_vol_ann / realized_vol_ann)

        if sample_trades < int(min_trades_for_kelly):
            sizing_regime = "FIXED_FRACTIONAL_SMALL_SAMPLE"
            base_risk = float(fixed_fractional_risk)
        else:
            sizing_regime = "VOL_TARGET_FRACTIONAL_KELLY"
            base_risk = min(frac_kelly_risk, vol_target_risk)

        raw_risk = base_risk * dd_mult * decay_mult
        if decay_mult <= 0.0 or (sample_trades >= int(min_trades_for_kelly) and mu <= 0.0):
            bounded_risk = 0.0
        else:
            bounded_risk = max(constitution_risk_floor, min(constitution_risk_cap, raw_risk))

        allocations.append({
            "lane_id": lane_id,
            "sizing_regime": sizing_regime,
            "sample_trades": sample_trades,
            "full_kelly_fraction": round(full_kelly, 6),
            "fractional_kelly_cap": round(frac_kelly_risk, 6),
            "vol_target_risk": round(vol_target_risk, 6),
            "portfolio_dd_multiplier": dd_mult,
            "decay_size_multiplier": decay_mult,
            "approved_risk_per_trade": round(bounded_risk, 6),
            "approved_risk_usdc": round(float(total_equity_usdc) * bounded_risk, 2),
        })

    return {
        "halted": False,
        "portfolio_dd_multiplier": dd_mult,
        "allocations": allocations,
    }


def enforce_feature_availability_guard(
    feature_rows: Sequence[Mapping[str, Any]],
    *,
    decision_timestamp_sec: float,
) -> list[dict[str, Any]]:
    """Generalized anti-lookahead guard: reject any feature row whose availability_timestamp > decision_time."""
    valid: list[dict[str, Any]] = []
    for row in feature_rows:
        avail_ts = row.get("availability_timestamp_sec")
        if avail_ts is None:
            bar_ts = float(row.get("bar_close_timestamp_sec") or 0.0)
            lag_sec = float(row.get("availability_lag_sec") or 0.0)
            avail_ts = bar_ts + lag_sec
        if float(avail_ts) > float(decision_timestamp_sec):
            raise ValueError(
                f"Lookahead violation on feature {row.get('feature_id')}: "
                f"availability_timestamp_sec={avail_ts} > decision_timestamp_sec={decision_timestamp_sec}"
            )
        valid.append({**dict(row), "availability_timestamp_sec": float(avail_ts)})
    return valid
