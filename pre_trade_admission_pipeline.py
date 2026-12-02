"""Unified fail-closed pre-trade admission pipeline chaining all Stage 6/7/8 safety & alpha gates."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

from adaptive_capital_and_cost_gate import (
    evaluate_cost_to_atr_gate,
    evaluate_derivatives_regime_gate,
    evaluate_liquidation_and_funding_guard,
    evaluate_macro_calendar_gate,
    rank_cross_sectional_candidates,
    resolve_configured_tier,
)
from dust_residual_policy import DEFAULT_MAX_TOTAL_DUST_RESERVE_USDC
from venue_execution_protocol import VENUE_FEE_PRESETS, VenueFeeSchedule


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reasons: tuple[str, ...]
    effective_risk_multiplier: Decimal
    tier_name: str
    effective_equity_usdc: Decimal
    recommended_execution: str


def build_tick_retry_client_label(base_label: str, attempt: int = 1) -> str:
    """Mint a deterministic, Deribit-compliant (<=32 char) retry label after a tick-size rejection.

    Never reuses the rejected label (prevents DuplicateExecutionIntent) and caps retries at 1.
    """
    base = str(base_label or "").strip()
    if not base:
        raise ValueError("base_label is required")
    if int(attempt) != 1:
        raise ValueError("Tick-size retry is strictly capped at 1 attempt")
    suffix = "_tr1"
    trimmed = base[: 32 - len(suffix)]
    return f"{trimmed}{suffix}"


def evaluate_pre_trade_admission(
    *,
    symbol: str,
    side: str,
    underlying_type: str,
    venue_locked: bool,
    now_utc_ms: int,
    macro_calendar_events: Sequence[Mapping[str, Any]],
    equity_usdc: Any,
    configured_tier_name: str,
    active_dust_reserve_usdc: Any = Decimal("0"),
    atr_pct: Any,
    spread_pct: Any,
    entry_price: Any,
    stop_price: Any,
    liquidation_price: Any,
    expected_hold_hours: Any = Decimal("12"),
    funding_rate_8h: Any = Decimal("0"),
    oi_change_pct_24h: Any = None,
    dvol: Any = None,
    realized_vol_ann_pct: Any = None,
    fee_schedule: Optional[VenueFeeSchedule] = None,
    entry_mode: str = "taker",
    max_cost_to_atr_ratio: Any = Decimal("0.20"),
) -> AdmissionDecision:
    """Fail-closed unified pre-trade gate. Any failure or malformed input denies admission."""
    sched = fee_schedule or VENUE_FEE_PRESETS["DERIBIT"]
    reasons: list[str] = []
    risk_mult = Decimal("1.0")

    # 1. Explicit crypto-only asset-class allowlist (blocks RWA equity/commodity perps)
    if str(underlying_type or "").strip().lower() != "crypto":
        return AdmissionDecision(False, ("NON_CRYPTO_UNDERLYING_BLOCKED",), Decimal("0"), configured_tier_name, Decimal("0"), "SKIP")

    # 2. Venue-halt / locked-book fail-closed check
    if venue_locked is not False:
        return AdmissionDecision(False, ("VENUE_LOCKED_OR_HALTED",), Decimal("0"), configured_tier_name, Decimal("0"), "SKIP")

    # 3. Static macro calendar blackout gate
    macro = evaluate_macro_calendar_gate(now_utc_ms=now_utc_ms, calendar_events=macro_calendar_events)
    if not macro.allowed:
        return AdmissionDecision(False, ("MACRO_BLACKOUT:" + ",".join(macro.active_events),), Decimal("0"), configured_tier_name, Decimal("0"), "SKIP")
    risk_mult = min(risk_mult, macro.risk_multiplier)

    # 4. Dust reserve ceiling & manual-only tier resolution (never auto-upgrades)
    dust_res = Decimal(str(active_dust_reserve_usdc))
    if dust_res < 0 or dust_res > DEFAULT_MAX_TOTAL_DUST_RESERVE_USDC:
        return AdmissionDecision(False, ("DUST_RESERVE_LIMIT_EXCEEDED",), Decimal("0"), configured_tier_name, Decimal("0"), "SKIP")
    effective_equity = Decimal(str(equity_usdc)) - dust_res
    try:
        tier = resolve_configured_tier(effective_equity, configured_tier_name=configured_tier_name)
    except ValueError as exc:
        return AdmissionDecision(False, (f"TIER_OR_CAPITAL_REJECTED:{exc}",), Decimal("0"), configured_tier_name, max(Decimal("0"), effective_equity), "SKIP")

    # 5. Cost-to-ATR% gate
    cost_dec = evaluate_cost_to_atr_gate(
        atr_pct=atr_pct, spread_pct=spread_pct, fee_schedule=sched,
        entry_mode=entry_mode, exit_mode="taker", max_cost_to_atr_ratio=max_cost_to_atr_ratio,
    )
    if not cost_dec.accepted:
        reasons.append(f"COST_GATE:{cost_dec.reason}:{cost_dec.recommended_execution}")

    # 6. Derivatives crowding / DVOL regime gate
    deriv_dec = evaluate_derivatives_regime_gate(
        side=side, funding_rate_8h=funding_rate_8h, oi_change_pct_24h=oi_change_pct_24h,
        dvol=dvol, realized_vol_ann_pct=realized_vol_ann_pct,
    )
    if not deriv_dec.allowed:
        reasons.extend(deriv_dec.reasons)
    else:
        risk_mult = min(risk_mult, deriv_dec.risk_multiplier)

    # 7. Liquidation-buffer (>=2x stop) & adverse funding horizon cap
    liq_dec = evaluate_liquidation_and_funding_guard(
        side=side, entry_price=entry_price, stop_price=stop_price,
        liquidation_price=liquidation_price, expected_hold_hours=expected_hold_hours,
        funding_rate_8h=funding_rate_8h,
    )
    if not liq_dec.allowed:
        reasons.extend(liq_dec.reasons)

    if reasons:
        return AdmissionDecision(False, tuple(reasons), Decimal("0"), tier.name, effective_equity, cost_dec.recommended_execution)
    return AdmissionDecision(True, ("OK",), risk_mult, tier.name, effective_equity, cost_dec.recommended_execution)
