"""Fail-closed quantitative promotion gate for Stage P-B.4.2 / P-D strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class PromotionGateResult:
    promoted: bool
    verdict: str
    failed_checks: tuple[str, ...]
    metrics_checked: dict


def evaluate_strategy_promotion_gate(
    oos_portfolio: Mapping[str, Any],
    *,
    positive_fold_fraction: float,
    min_trades: int = 80,
    min_profit_factor: float = 1.15,
    min_sharpe_annualized: float = 0.80,
    min_deflated_sharpe_ratio: float = 0.50,
    max_drawdown_pct: float = 25.0,
    min_positive_fold_fraction: float = 0.60,
) -> PromotionGateResult:
    """Enforce strict OOS statistical & risk-adjusted promotion thresholds."""
    trades = int(oos_portfolio.get("trades_taken", 0) or 0)
    pf = float(oos_portfolio.get("profit_factor", 0.0) or 0.0)
    sharpe = float(oos_portfolio.get("sharpe_annualized", 0.0) or 0.0)
    dsr = float(oos_portfolio.get("deflated_sharpe_ratio", 0.0) or 0.0)
    max_dd = float(oos_portfolio.get("max_drawdown_pct", 100.0) or 100.0)
    pos_folds = float(positive_fold_fraction)

    failures: list[str] = []
    if trades < min_trades:
        failures.append(f"INSUFFICIENT_OOS_TRADES:{trades}<{min_trades}")
    if pf < min_profit_factor:
        failures.append(f"LOW_PROFIT_FACTOR:{pf:.3f}<{min_profit_factor:.2f}")
    if sharpe < min_sharpe_annualized:
        failures.append(f"LOW_SHARPE:{sharpe:.3f}<{min_sharpe_annualized:.2f}")
    if dsr < min_deflated_sharpe_ratio:
        failures.append(f"LOW_DSR:{dsr:.3f}<{min_deflated_sharpe_ratio:.2f}")
    if max_dd > max_drawdown_pct:
        failures.append(f"EXCESSIVE_MAX_DD:{max_dd:.2f}%>{max_drawdown_pct:.1f}%")
    if pos_folds < min_positive_fold_fraction:
        failures.append(f"UNSTABLE_FOLDS:{pos_folds:.2f}<{min_positive_fold_fraction:.2f}")

    promoted = len(failures) == 0
    return PromotionGateResult(
        promoted=promoted,
        verdict="PROMOTE_TO_STAGE7D_SHADOW" if promoted else "REJECT_INSUFFICIENT_EDGE",
        failed_checks=tuple(failures),
        metrics_checked={
            "trades_taken": trades,
            "profit_factor": pf,
            "sharpe_annualized": sharpe,
            "deflated_sharpe_ratio": dsr,
            "max_drawdown_pct": max_dd,
            "positive_fold_fraction": round(pos_folds, 4),
        },
    )
