"""Quarantined Effective-N correlation breadth analyzer & funding/basis carry shadow model."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def compute_effective_number_of_bets(
    returns_matrix: pd.DataFrame,
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute Effective N from correlation eigenvalues and portfolio diversification ratio."""
    clean = returns_matrix.dropna(axis=1, how="all").fillna(0.0)
    n_assets = int(clean.shape[1])
    if n_assets < 2 or len(clean) < 5:
        return {
            "num_assets": n_assets,
            "effective_n_eigenvalue": float(n_assets),
            "top1_eigenvalue_share_pct": 100.0 if n_assets == 1 else 0.0,
            "diversification_ratio": 1.0,
            "verdict": "INSUFFICIENT_DATA",
        }

    vals = clean.to_numpy(dtype=np.float64)
    stds = np.std(vals, axis=0, ddof=1)
    valid_mask = stds > 1e-12
    vals = vals[:, valid_mask]
    stds = stds[valid_mask]
    k = int(vals.shape[1])
    if k < 2:
        return {
            "num_assets": k,
            "effective_n_eigenvalue": float(k),
            "top1_eigenvalue_share_pct": 100.0,
            "diversification_ratio": 1.0,
            "verdict": "SINGLE_FACTOR_DOMINATED",
        }

    from sklearn.covariance import LedoitWolf

    def _eff_n_from_matrix(mat: np.ndarray) -> tuple[float, float, np.ndarray]:
        lw = LedoitWolf().fit(mat)
        cov_lw = lw.covariance_
        d = np.sqrt(np.clip(np.diag(cov_lw), 1e-16, None))
        corr_lw = cov_lw / np.outer(d, d)
        corr_lw = np.clip(np.nan_to_num(corr_lw, nan=0.0), -1.0, 1.0)
        np.fill_diagonal(corr_lw, 1.0)
        eigs = np.clip(np.linalg.eigvalsh(corr_lw), 0.0, None)
        s1 = float(np.sum(eigs))
        s2 = float(np.sum(eigs ** 2))
        en = (s1 ** 2) / s2 if s2 > 0 else 1.0
        t1 = (float(np.max(eigs)) / s1) * 100.0 if s1 > 0 else 100.0
        return en, t1, cov_lw

    eff_n, top1_share, cov = _eff_n_from_matrix(vals)

    # Stress-window Effective-N: top 20% absolute cross-sectional market moves (tail correlation regime)
    mkt_abs = np.mean(np.abs(vals), axis=1)
    stress_mask = mkt_abs >= float(np.quantile(mkt_abs, 0.80))
    if int(np.sum(stress_mask)) >= max(10, k):
        stress_eff_n, stress_top1_share, _ = _eff_n_from_matrix(vals[stress_mask])
    else:
        stress_eff_n, stress_top1_share = eff_n, top1_share

    w = np.ones(k, dtype=np.float64) / k if weights is None else np.asarray(weights, dtype=np.float64)[:k]
    w = w / np.sum(w)
    port_vol = math.sqrt(max(float(w @ cov @ w), 1e-16))
    weighted_vol = float(w @ stds)
    div_ratio = weighted_vol / port_vol

    return {
        "num_assets": k,
        "estimator": "LEDOIT_WOLF_SHRINKAGE",
        "effective_n_eigenvalue": round(float(eff_n), 3),
        "stress_window_effective_n": round(float(stress_eff_n), 3),
        "breadth_efficiency_pct": round((float(eff_n) / k) * 100.0, 2),
        "top1_eigenvalue_share_pct": round(top1_share, 2),
        "stress_top1_eigenvalue_share_pct": round(stress_top1_share, 2),
        "diversification_ratio": round(float(div_ratio), 3),
        "verdict": "HIGH_BTC_BETA_CONCENTRATION" if eff_n < max(3.0, 0.25 * k) else "MEANINGFUL_BREADTH",
    }


def simulate_funding_basis_carry_shadow(
    *,
    annualized_funding_rate: float,
    spot_perp_basis_bps: float,
    holding_days: float = 30.0,
    entry_exit_roundtrip_fees_bps: float = 10.0,
    margin_borrow_apr: float = 0.05,
    leverage: float = 2.0,
    adverse_squeeze_move_pct: float = 0.25,
    funding_flip_apr: float = -0.15,
) -> dict[str, Any]:
    """Model net carry yield after two-leg fees/margin and stress-test tail failure modes."""
    hold_frac = max(float(holding_days), 0.1) / 365.0
    gross_funding_bps = float(annualized_funding_rate) * hold_frac * 10_000.0
    gross_carry_bps = gross_funding_bps + float(spot_perp_basis_bps)
    # Two legs (spot/dated future + perp) incur round-trip entry/exit fees plus margin financing on idle collateral
    margin_cost_bps = float(margin_borrow_apr) * (1.0 / max(float(leverage), 1.0)) * hold_frac * 10_000.0
    net_yield_bps = gross_carry_bps - float(entry_exit_roundtrip_fees_bps) - margin_cost_bps
    net_apr_pct = ((net_yield_bps / 10_000.0) / hold_frac) * 100.0

    # Stress 1: Funding flips negative for 7 days
    flip_7d_loss_bps = abs(min(0.0, float(funding_flip_apr))) * (7.0 / 365.0) * 10_000.0
    # Stress 2: Short-perp squeeze liquidation risk
    liquidation_buffer_pct = (1.0 / max(float(leverage), 1.0)) * 0.85
    squeeze_survives = float(adverse_squeeze_move_pct) < liquidation_buffer_pct

    return {
        "gross_carry_bps": round(gross_carry_bps, 2),
        "roundtrip_two_leg_fees_bps": round(float(entry_exit_roundtrip_fees_bps), 2),
        "margin_cost_bps": round(margin_cost_bps, 2),
        "net_yield_bps": round(net_yield_bps, 2),
        "net_annualized_apr_pct": round(net_apr_pct, 2),
        "stress_tests": {
            "funding_flip_7d_drawdown_bps": round(flip_7d_loss_bps, 2),
            "liquidation_buffer_pct": round(liquidation_buffer_pct * 100.0, 2),
            "adverse_squeeze_move_pct": round(float(adverse_squeeze_move_pct) * 100.0, 2),
            "survives_squeeze_without_leg_liquidation": squeeze_survives,
            "tail_deleveraging_warning": "Carry correlates with trend drawdowns during forced market deleveraging.",
        },
        "shadow_viable": net_yield_bps > 0.0 and squeeze_survives,
    }


def main() -> int:
    sample_carry = simulate_funding_basis_carry_shadow(
        annualized_funding_rate=0.14,
        spot_perp_basis_bps=18.0,
        holding_days=30.0,
    )
    print(json.dumps({"carry_shadow_example": sample_carry}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
