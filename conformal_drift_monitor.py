"""
Conformal Prediction Abstention, Venn-ABERS-Style Interval Calibration & Online Alpha-Decay Monitor.

Implements:
  1. SplitConformalBinaryGate: finite-sample distribution-free conformal prediction sets
     C(x) subset {0, 1} with user-specified miscoverage alpha, plus calibrated probability
     bounds [p_lower, p_upper]. Abstains whenever C(x) is ambiguous ({0, 1}) or negative ({0}).
  2. PageHinkleyDriftDetector: sequential two-sided change-point detector over realized R-multiples
     and slippage residuals to flag alpha decay before static drawdown limits are hit.
  3. FeatureShiftMonitor: permutation/two-sample Kolmogorov-Smirnov exchangeability check
     comparing live 4H feature batches against calibration baseline windows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ConformalDecision:
    admit: bool
    abstain: bool
    prediction_set: tuple[int, ...]
    raw_prob: float
    prob_lower: float
    prob_upper: float
    alpha: float
    reason: str


class SplitConformalBinaryGate:
    """Distribution-free split conformal classifier with bounded false-admit rate."""

    def __init__(self, alpha: float = 0.15) -> None:
        if not (0.01 <= alpha <= 0.50):
            raise ValueError("alpha must be within [0.01, 0.50]")
        self.alpha = float(alpha)
        self._scores_pos: np.ndarray | None = None
        self._scores_neg: np.ndarray | None = None
        self._q_pos: float = 1.0
        self._q_neg: float = 1.0
        self._calibrated: bool = False

    def fit(self, probs_pos: Sequence[float], y_true: Sequence[int]) -> "SplitConformalBinaryGate":
        p = np.asarray(probs_pos, dtype=float)
        y = np.asarray(y_true, dtype=int)
        if p.ndim != 1 or y.ndim != 1 or len(p) != len(y) or len(p) < 10:
            raise ValueError("Need at least 10 1D calibration samples")
        p = np.clip(p, 1e-6, 1.0 - 1e-6)

        # Class-conditional (Mondrian) nonconformity scores: s_i = 1 - P(Y = y_i | X_i)
        pos_mask = y == 1
        neg_mask = y == 0
        if pos_mask.sum() < 3 or neg_mask.sum() < 3:
            raise ValueError("Need at least 3 positive and 3 negative calibration samples")

        s_pos = np.sort(1.0 - p[pos_mask])
        s_neg = np.sort(p[neg_mask])  # 1 - (1 - p) = p

        def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
            n = len(scores)
            k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
            return float(scores[k - 1])

        self._scores_pos = s_pos
        self._scores_neg = s_neg
        self._q_pos = _conformal_quantile(s_pos, self.alpha)
        self._q_neg = _conformal_quantile(s_neg, self.alpha)
        self._calibrated = True
        return self

    def evaluate(self, prob_pos: float) -> ConformalDecision:
        if not self._calibrated or self._scores_pos is None or self._scores_neg is None:
            raise RuntimeError("SplitConformalBinaryGate must be calibrated via fit() before evaluate()")
        p = float(np.clip(prob_pos, 1e-6, 1.0 - 1e-6))

        # Conformal p-values for y=1 and y=0
        pval_1 = (np.sum(self._scores_pos >= (1.0 - p)) + 1.0) / (len(self._scores_pos) + 1.0)
        pval_0 = (np.sum(self._scores_neg >= p) + 1.0) / (len(self._scores_neg) + 1.0)

        pred_set: list[int] = []
        if pval_0 > self.alpha:
            pred_set.append(0)
        if pval_1 > self.alpha:
            pred_set.append(1)

        # Venn-ABERS-inspired empirical bracket around raw probability
        emp_pos_rate = float(np.mean((1.0 - self._scores_pos) >= p)) if len(self._scores_pos) else p
        spread = 0.5 * abs(pval_1 - pval_0)
        p_low = max(0.0, min(p, 0.5 * (p + (1.0 - emp_pos_rate)) - 0.15 * spread))
        p_high = min(1.0, max(p, p + 0.15 * spread))

        pset = tuple(pred_set)
        if pset == (1,):
            return ConformalDecision(
                admit=True,
                abstain=False,
                prediction_set=pset,
                raw_prob=round(p, 6),
                prob_lower=round(p_low, 6),
                prob_upper=round(p_high, 6),
                alpha=self.alpha,
                reason="CONFORMAL_SINGLETON_POSITIVE",
            )
        if pset == (0,):
            return ConformalDecision(
                admit=False,
                abstain=False,
                prediction_set=pset,
                raw_prob=round(p, 6),
                prob_lower=round(p_low, 6),
                prob_upper=round(p_high, 6),
                alpha=self.alpha,
                reason="CONFORMAL_SINGLETON_REJECT",
            )
        return ConformalDecision(
            admit=False,
            abstain=True,
            prediction_set=pset,
            raw_prob=round(p, 6),
            prob_lower=round(p_low, 6),
            prob_upper=round(p_high, 6),
            alpha=self.alpha,
            reason="CONFORMAL_UNCERTAIN_ABSTAIN" if len(pset) == 2 else "CONFORMAL_OOD_EMPTY_SET_ABSTAIN",
        )


@dataclass
class PageHinkleyDriftDetector:
    """Online Page-Hinkley change-point detector for downward alpha decay or upward slippage drift."""

    delta: float = 0.005
    threshold: float = 0.15
    min_instances: int = 20
    direction: str = "down"  # "down" detects mean drop (R-multiples); "up" detects mean rise (slippage)
    n: int = 0
    mean: float = 0.0
    cum_sum: float = 0.0
    ext_sum: float = 0.0
    drift_detected: bool = False
    history: list[float] = field(default_factory=list)

    def update(self, value: float) -> bool:
        x = float(value)
        self.n += 1
        self.history.append(x)
        self.mean = self.mean + (x - self.mean) / self.n

        if self.direction == "down":
            self.cum_sum += (self.mean - x - self.delta)
        elif self.direction == "up":
            self.cum_sum += (x - self.mean - self.delta)
        else:
            raise ValueError("direction must be 'down' or 'up'")

        if self.cum_sum < self.ext_sum:
            self.ext_sum = self.cum_sum

        ph_stat = self.cum_sum - self.ext_sum
        if self.n >= self.min_instances and ph_stat > self.threshold:
            self.drift_detected = True
        return self.drift_detected

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.ext_sum = 0.0
        self.drift_detected = False
        self.history.clear()


def check_feature_exchangeability(
    reference_batch: Sequence[float],
    live_batch: Sequence[float],
    p_threshold: float = 0.01,
) -> dict[str, float | bool]:
    """Two-sample Kolmogorov-Smirnov test for covariate distribution shift."""
    ref = np.sort(np.asarray(reference_batch, dtype=float))
    cur = np.sort(np.asarray(live_batch, dtype=float))
    if len(ref) < 5 or len(cur) < 5:
        raise ValueError("Need at least 5 observations in both reference and live batches")

    all_vals = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, all_vals, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, all_vals, side="right") / len(cur)
    ks_stat = float(np.max(np.abs(cdf_ref - cdf_cur)))

    n1, n2 = float(len(ref)), float(len(cur))
    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * ks_stat
    # Asymptotic Kolmogorov distribution tail approximation
    p_val = 0.0
    for k in range(1, 20):
        p_val += 2.0 * ((-1.0) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
    p_val = float(np.clip(p_val, 0.0, 1.0))
    return {
        "ks_statistic": round(ks_stat, 6),
        "p_value": round(p_val, 6),
        "drift_alert": bool(p_val < p_threshold),
    }
