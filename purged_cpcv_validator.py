"""Stage P-B.4.2 / P-C: Purged Walk-Forward, Combinatorial Purged Cross-Validation (CPCV),
Deflated Sharpe Ratio (DSR), and Probability of Backtest Overfitting (PBO).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PurgedSplit:
    split_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    purge_bars: int
    embargo_bars: int


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must be strictly between 0 and 1")
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_purged_walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    purge_bars: int = 12,
    embargo_bars: int = 6,
    min_train_fraction: float = 0.35,
) -> list[PurgedSplit]:
    """Expanding-window walk-forward with strict pre-test purging."""
    if n_samples < 30 or n_splits < 2:
        raise ValueError("n_samples must be >= 30 and n_splits >= 2")
    if purge_bars < 0 or embargo_bars < 0:
        raise ValueError("purge_bars and embargo_bars must be non-negative")

    first_test_start = max(purge_bars + 10, int(n_samples * min_train_fraction))
    remaining = n_samples - first_test_start
    block_size = remaining // n_splits
    if block_size < 5:
        raise ValueError("Not enough samples for requested walk-forward splits")

    splits: list[PurgedSplit] = []
    for s in range(n_splits):
        test_start = first_test_start + s * block_size
        test_end = n_samples if s == n_splits - 1 else (test_start + block_size)
        train_end = max(0, test_start - purge_bars)
        train_idx = np.arange(0, train_end, dtype=int)
        test_idx = np.arange(test_start, test_end, dtype=int)
        if train_idx.size > 0 and test_idx.size > 0:
            splits.append(PurgedSplit(s, train_idx, test_idx, purge_bars, embargo_bars))
    return splits


def generate_purged_cpcv_splits(
    n_samples: int,
    *,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge_bars: int = 12,
    embargo_bars: int = 6,
) -> list[PurgedSplit]:
    """Combinatorial Purged Cross-Validation (CPCV) with strict purge & embargo boundaries."""
    if n_groups < 3 or not (1 <= k_test_groups < n_groups):
        raise ValueError("Invalid n_groups or k_test_groups")
    if purge_bars < 0 or embargo_bars < 0:
        raise ValueError("purge_bars and embargo_bars must be non-negative")

    edges = np.linspace(0, n_samples, n_groups + 1, dtype=int)
    groups = [(int(edges[g]), int(edges[g + 1])) for g in range(n_groups)]

    splits: list[PurgedSplit] = []
    for split_id, test_combo in enumerate(itertools.combinations(range(n_groups), k_test_groups)):
        test_mask = np.zeros(n_samples, dtype=bool)
        blocked_mask = np.zeros(n_samples, dtype=bool)
        for g in test_combo:
            start, end = groups[g]
            test_mask[start:end] = True
            p_start = max(0, start - purge_bars)
            e_end = min(n_samples, end + embargo_bars)
            blocked_mask[p_start:e_end] = True

        train_idx = np.flatnonzero(~blocked_mask)
        test_idx = np.flatnonzero(test_mask)
        if train_idx.size > 0 and test_idx.size > 0:
            splits.append(PurgedSplit(split_id, train_idx, test_idx, purge_bars, embargo_bars))
    return splits


def compute_deflated_sharpe_ratio(
    observed_sr: float,
    *,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    n_trials: int = 1,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado) in [0, 1]."""
    if n_obs < 3 or not math.isfinite(observed_sr):
        return 0.0
    n_trials = max(1, int(n_trials))
    euler_gamma = 0.5772156649015329
    if n_trials == 1:
        sr_benchmark = 0.0
    else:
        p1 = max(1e-9, min(1.0 - 1e-9, 1.0 - (1.0 / n_trials)))
        p2 = max(1e-9, min(1.0 - 1e-9, 1.0 - (1.0 / (n_trials * math.e))))
        sr_benchmark = ((1.0 - euler_gamma) * _norm_ppf(p1) + euler_gamma * _norm_ppf(p2)) / math.sqrt(max(1, n_obs - 1))

    denom_sq = 1.0 - (skewness * observed_sr) + (((kurtosis - 1.0) / 4.0) * (observed_sr ** 2))
    denom = math.sqrt(max(1e-9, denom_sq))
    z = ((observed_sr - sr_benchmark) * math.sqrt(n_obs - 1)) / denom
    return float(max(0.0, min(1.0, _norm_cdf(z))))


def compute_performance_metrics(
    net_returns: Sequence[float],
    *,
    trades_per_year: float = 365.0,
    n_trials: int = 1,
) -> dict:
    arr = np.asarray(net_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "trades": 0, "win_rate": 0.0, "expectancy_bps": 0.0,
            "profit_factor": 0.0, "total_return_pct": 0.0, "max_drawdown_pct": 0.0,
            "sharpe_per_trade": 0.0, "sharpe_annualized": 0.0, "deflated_sharpe_ratio": 0.0,
        }
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sr_trade = (mean_r / std_r) if std_r > 1e-12 else 0.0
    sr_ann = sr_trade * math.sqrt(max(1.0, float(trades_per_year)))

    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    pf = (gross_win / gross_loss) if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)

    equity = np.cumprod(1.0 + np.clip(arr, -0.95, 5.0))
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / np.where(peak > 0.0, peak, 1.0)
    max_dd = float(np.max(dd)) if dd.size else 0.0

    skew = float(np.mean(((arr - mean_r) / std_r) ** 3)) if (n > 2 and std_r > 1e-12) else 0.0
    kurt = float(np.mean(((arr - mean_r) / std_r) ** 4)) if (n > 3 and std_r > 1e-12) else 3.0
    dsr = compute_deflated_sharpe_ratio(sr_trade, n_obs=n, skewness=skew, kurtosis=kurt, n_trials=n_trials)

    return {
        "trades": n,
        "win_rate": round(float(np.mean(arr > 0.0)), 4),
        "expectancy_bps": round(mean_r * 10000.0, 2),
        "profit_factor": round(pf, 4),
        "total_return_pct": round((float(equity[-1]) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "sharpe_per_trade": round(sr_trade, 4),
        "sharpe_annualized": round(sr_ann, 4),
        "deflated_sharpe_ratio": round(dsr, 4),
    }


def compute_pbo_from_fold_matrix(is_matrix: np.ndarray, oos_matrix: np.ndarray) -> float:
    """Probability of Backtest Overfitting (PBO): fraction of splits where best IS model is below OOS median."""
    if is_matrix.shape != oos_matrix.shape or is_matrix.ndim != 2 or is_matrix.shape[0] == 0:
        raise ValueError("is_matrix and oos_matrix must be non-empty 2D arrays of identical shape")
    below_median = 0
    for row in range(is_matrix.shape[0]):
        best_col = int(np.argmax(is_matrix[row]))
        oos_val = float(oos_matrix[row, best_col])
        oos_med = float(np.median(oos_matrix[row]))
        if oos_val < oos_med:
            below_median += 1
    return round(below_median / float(is_matrix.shape[0]), 4)
