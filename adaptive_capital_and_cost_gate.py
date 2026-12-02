"""Adaptive capital-tier scaling ($20 -> $1,000+), Cost-to-ATR% entry gate,
derivatives-native crowding/DVOL regime gate, and cross-sectional ranking.

Pure offline decision primitives: zero exchange/database/filesystem I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

from capital_feasibility import CapitalTier
from exchange_reliability import InstrumentSpec, RiskCapital, RiskLimits, calculate_position_size
from venue_execution_protocol import VenueFeeSchedule


def _dec(value: Any, name: str, *, allow_negative: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} is missing or invalid")
    try:
        out = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{name} is invalid") from None
    if not out.is_finite() or (not allow_negative and out < 0):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class EquityTierBracket:
    name: str
    min_equity: Decimal
    max_equity: Decimal | None
    capital_cap: Decimal | None
    max_positions: int
    max_same_direction: int
    risk_fraction: Decimal
    max_notional_fraction: Decimal
    max_daily_loss_fraction: Decimal


DEFAULT_EQUITY_TIERS: tuple[EquityTierBracket, ...] = (
    EquityTierBracket(
        name="T0_MICRO",
        min_equity=Decimal("20"),
        max_equity=Decimal("100"),
        capital_cap=Decimal("100"),
        max_positions=2,
        max_same_direction=1,
        risk_fraction=Decimal("0.020"),
        max_notional_fraction=Decimal("0.35"),
        max_daily_loss_fraction=Decimal("0.04"),
    ),
    EquityTierBracket(
        name="T1_SMALL",
        min_equity=Decimal("100"),
        max_equity=Decimal("500"),
        capital_cap=Decimal("500"),
        max_positions=4,
        max_same_direction=2,
        risk_fraction=Decimal("0.020"),
        max_notional_fraction=Decimal("0.25"),
        max_daily_loss_fraction=Decimal("0.03"),
    ),
    EquityTierBracket(
        name="T2_GROWTH",
        min_equity=Decimal("500"),
        max_equity=Decimal("1000"),
        capital_cap=Decimal("1000"),
        max_positions=6,
        max_same_direction=3,
        risk_fraction=Decimal("0.015"),
        max_notional_fraction=Decimal("0.15"),
        max_daily_loss_fraction=Decimal("0.025"),
    ),
    EquityTierBracket(
        name="T3_STANDARD",
        min_equity=Decimal("1000"),
        max_equity=None,
        capital_cap=None,
        max_positions=8,
        max_same_direction=4,
        risk_fraction=Decimal("0.010"),
        max_notional_fraction=Decimal("0.10"),
        max_daily_loss_fraction=Decimal("0.02"),
    ),
)


def select_equity_tier(equity: Any, tiers: Sequence[EquityTierBracket] = DEFAULT_EQUITY_TIERS) -> EquityTierBracket:
    eq = _dec(equity, "equity")
    if eq < Decimal("20"):
        raise ValueError(f"Equity {eq} is below the $20 minimum tradeable capital floor")
    for bracket in tiers:
        if eq >= bracket.min_equity and (bracket.max_equity is None or eq < bracket.max_equity):
            return bracket
    return tiers[-1]


def filter_feasible_symbols_for_equity(
    capital: RiskCapital,
    instruments: Sequence[InstrumentSpec],
    *,
    entry_prices: Mapping[str, Any],
    stop_distances: Mapping[str, Any],
    fee_schedule: VenueFeeSchedule,
    tiers: Sequence[EquityTierBracket] = DEFAULT_EQUITY_TIERS,
) -> list[dict]:
    """Dynamically determine which symbols on a venue are safely tradeable at current equity."""
    bracket = select_equity_tier(capital.equity, tiers)
    limits = RiskLimits(
        risk_fraction=bracket.risk_fraction,
        max_notional_fraction=bracket.max_notional_fraction,
        tier_cap=bracket.capital_cap,
        taker_fee_rate=fee_schedule.taker_fee_rate,
    )
    rows = []
    for spec in instruments:
        if spec.symbol not in entry_prices or spec.symbol not in stop_distances:
            rows.append({"symbol": spec.symbol, "exchange": spec.exchange, "tier": bracket.name, "feasible": False, "reason": "MISSING_MARKET_INPUT"})
            continue
        entry = _dec(entry_prices[spec.symbol], "entry_price")
        dist = _dec(stop_distances[spec.symbol], "stop_distance")
        stop = entry - dist if entry > dist else entry + dist
        sized = calculate_position_size(capital, spec, entry_price=entry, stop_price=stop, limits=limits)
        rows.append({
            "symbol": spec.symbol,
            "exchange": spec.exchange,
            "tier": bracket.name,
            "feasible": sized.accepted,
            "reason": sized.reason,
            "quantity": str(sized.quantity),
            "notional": str(sized.notional),
            "total_risk": str(sized.total_risk),
        })
    return rows


@dataclass(frozen=True)
class CostGateDecision:
    accepted: bool
    reason: str
    estimated_round_trip_cost_bps: Decimal
    atr_bps: Decimal
    cost_to_atr_ratio: Decimal
    recommended_execution: str


def evaluate_cost_to_atr_gate(
    *,
    atr_pct: Any,
    spread_pct: Any,
    fee_schedule: VenueFeeSchedule,
    entry_mode: str = "taker",
    exit_mode: str = "taker",
    slippage_bps_per_taker_leg: Any = Decimal("5.0"),
    max_cost_to_atr_ratio: Any = Decimal("0.20"),
) -> CostGateDecision:
    """Reject trades where round-trip fees + spread + slippage consume too much of 1 ATR.

    atr_pct and spread_pct are fractional (e.g., 0.0025 = 0.25% = 25 bps).
    """
    atr_frac = _dec(atr_pct, "atr_pct")
    spread_frac = _dec(spread_pct, "spread_pct")
    slip_bps = _dec(slippage_bps_per_taker_leg, "slippage_bps_per_taker_leg")
    max_ratio = _dec(max_cost_to_atr_ratio, "max_cost_to_atr_ratio")
    if atr_frac <= 0:
        return CostGateDecision(False, "INVALID_OR_ZERO_ATR", Decimal("0"), Decimal("0"), Decimal("999"), "SKIP")

    bps_scale = Decimal("10000")
    atr_bps = atr_frac * bps_scale
    spread_bps = spread_frac * bps_scale

    def leg_cost_bps(mode: str) -> Decimal:
        m = str(mode or "taker").strip().lower()
        if m == "maker":
            return fee_schedule.maker_fee_rate * bps_scale
        if m == "taker":
            return (fee_schedule.taker_fee_rate * bps_scale) + (spread_bps / Decimal("2")) + slip_bps
        raise ValueError(f"Unsupported execution mode: {mode}")

    total_cost_bps = leg_cost_bps(entry_mode) + leg_cost_bps(exit_mode)
    ratio = total_cost_bps / atr_bps
    if ratio > max_ratio:
        # Check if maker-entry + taker-exit would rescue the setup
        maker_cost_bps = leg_cost_bps("maker") + leg_cost_bps("taker")
        rec = "POST_ONLY_MAKER" if (maker_cost_bps / atr_bps) <= max_ratio else "SKIP_LOW_ATR_EDGE"
        return CostGateDecision(False, "COST_TO_ATR_EXCEEDED", total_cost_bps, atr_bps, ratio, rec)
    return CostGateDecision(True, "OK", total_cost_bps, atr_bps, ratio, str(entry_mode).upper())


@dataclass(frozen=True)
class DerivativesRegimeDecision:
    allowed: bool
    risk_multiplier: Decimal
    reasons: tuple[str, ...]


def evaluate_derivatives_regime_gate(
    *,
    side: str,
    funding_rate_8h: Any = None,
    oi_change_pct_24h: Any = None,
    dvol: Any = None,
    realized_vol_ann_pct: Any = None,
    basis_velocity_bps: Any = None,
) -> DerivativesRegimeDecision:
    """Derivatives-native crowding veto and IV/RV whipsaw throttle."""
    direction = str(side or "").strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError("side must be BUY or SELL")

    reasons: list[str] = []
    mult = Decimal("1.0")

    if funding_rate_8h is not None and oi_change_pct_24h is not None:
        fr = _dec(funding_rate_8h, "funding_rate_8h", allow_negative=True)
        oi = _dec(oi_change_pct_24h, "oi_change_pct_24h", allow_negative=True)
        if direction == "BUY" and fr >= Decimal("0.0005") and oi >= Decimal("0.05"):
            return DerivativesRegimeDecision(False, Decimal("0"), ("CROWDED_LONG_FUNDING_OI_VETO",))
        if direction == "SELL" and fr <= Decimal("-0.0005") and oi >= Decimal("0.05"):
            return DerivativesRegimeDecision(False, Decimal("0"), ("CROWDED_SHORT_FUNDING_OI_VETO",))

    if dvol is not None and realized_vol_ann_pct is not None:
        iv = _dec(dvol, "dvol")
        rv = _dec(realized_vol_ann_pct, "realized_vol_ann_pct")
        if rv > 0:
            iv_rv_ratio = iv / rv
            if iv_rv_ratio >= Decimal("2.0"):
                return DerivativesRegimeDecision(False, Decimal("0"), ("EXTREME_DVOL_WHIPSAW_VETO",))
            if iv_rv_ratio >= Decimal("1.5"):
                mult = min(mult, Decimal("0.5"))
                reasons.append("ELEVATED_DVOL_RISK_HALVED")

    if basis_velocity_bps is not None:
        bv = _dec(basis_velocity_bps, "basis_velocity_bps", allow_negative=True)
        if direction == "BUY" and bv <= Decimal("-25"):
            mult = min(mult, Decimal("0.5"))
            reasons.append("ADVERSE_PERP_BASIS_VELOCITY")
        elif direction == "SELL" and bv >= Decimal("25"):
            mult = min(mult, Decimal("0.5"))
            reasons.append("ADVERSE_PERP_BASIS_VELOCITY")

    return DerivativesRegimeDecision(True, mult, tuple(reasons) or ("OK",))


def rank_cross_sectional_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    top_k: int,
) -> list[dict]:
    """Deterministically rank multi-symbol signals by confidence, relative strength, and cost efficiency."""
    if top_k < 1:
        return []
    scored = []
    for item in candidates:
        conf = _dec(item.get("confidence", "0"), "confidence")
        rel_str = _dec(item.get("btc_rel_strength", "0"), "btc_rel_strength", allow_negative=True)
        cost_ratio = _dec(item.get("cost_to_atr_ratio", "0"), "cost_to_atr_ratio")
        composite = conf + (rel_str * Decimal("10")) - (cost_ratio * Decimal("50"))
        scored.append((composite, str(item.get("symbol", "")), dict(item, cross_sectional_score=str(composite))))
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [row[2] for row in scored[:top_k]]


def resolve_configured_tier(
    equity: Any,
    *,
    configured_tier_name: str,
    tiers: Sequence[EquityTierBracket] = DEFAULT_EQUITY_TIERS,
) -> EquityTierBracket:
    """Resolve an explicitly configured capital tier without automatic upgrades.

    Equity growth never auto-upgrades risk caps or max positions; tier promotions
    must be reviewed config changes. Fails closed if equity is below $20 or if
    the configured tier name is unknown.
    """
    eq = _dec(equity, "equity")
    if eq < Decimal("20"):
        raise ValueError(f"Equity {eq} is below the $20 minimum tradeable capital floor")
    target = str(configured_tier_name or "").strip().upper()
    by_name = {b.name.upper(): b for b in tiers}
    if target not in by_name:
        raise ValueError(f"Unknown configured tier: {configured_tier_name!r}")
    return by_name[target]


@dataclass(frozen=True)
class LiquidationFundingDecision:
    allowed: bool
    reasons: tuple[str, ...]
    stop_distance: Decimal
    liquidation_distance: Decimal
    liq_to_stop_ratio: Decimal
    projected_adverse_funding_pct: Decimal


def evaluate_liquidation_and_funding_guard(
    *,
    side: str,
    entry_price: Any,
    stop_price: Any,
    liquidation_price: Any,
    expected_hold_hours: Any = Decimal("12"),
    funding_rate_8h: Any = Decimal("0"),
    min_liq_to_stop_ratio: Any = Decimal("2.0"),
    liquidation_fee_rate: Any = Decimal("0.01"),
    max_projected_funding_pct: Any = Decimal("0.0020"),
) -> LiquidationFundingDecision:
    """Enforce liquidation distance >= 2x stop distance and cap adverse funding drag.

    Positive funding_rate_8h means BUY pays and SELL receives; negative means
    SELL pays and BUY receives. Only adverse funding drag is capped.
    """
    direction = str(side or "").strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError("side must be BUY or SELL")
    entry = _dec(entry_price, "entry_price")
    stop = _dec(stop_price, "stop_price")
    liq = _dec(liquidation_price, "liquidation_price")
    hold_h = _dec(expected_hold_hours, "expected_hold_hours")
    fr = _dec(funding_rate_8h, "funding_rate_8h", allow_negative=True)
    min_ratio = _dec(min_liq_to_stop_ratio, "min_liq_to_stop_ratio")
    liq_fee = _dec(liquidation_fee_rate, "liquidation_fee_rate")
    max_fund = _dec(max_projected_funding_pct, "max_projected_funding_pct")

    if entry <= 0 or stop <= 0 or liq <= 0:
        raise ValueError("entry_price, stop_price, and liquidation_price must be positive")

    if direction == "BUY":
        stop_dist = entry - stop
        raw_liq_dist = entry - liq
        adverse_rate = fr if fr > 0 else Decimal("0")
    else:
        stop_dist = stop - entry
        raw_liq_dist = liq - entry
        adverse_rate = (-fr) if fr < 0 else Decimal("0")

    if stop_dist <= 0:
        raise ValueError("Stop price is on the wrong side of entry")

    # Deduct the exchange liquidation fee buffer (1% on Deribit) from effective distance
    effective_liq_dist = raw_liq_dist - (entry * liq_fee)
    projected_funding = adverse_rate * (hold_h / Decimal("8"))

    reasons: list[str] = []
    if raw_liq_dist <= stop_dist or effective_liq_dist <= 0:
        reasons.append("LIQUIDATION_INSIDE_STOP")
        ratio = Decimal("0")
    else:
        ratio = effective_liq_dist / stop_dist
        if ratio < min_ratio:
            reasons.append("INSUFFICIENT_LIQUIDATION_BUFFER")

    if projected_funding > max_fund:
        reasons.append("PROJECTED_FUNDING_CAP_EXCEEDED")

    return LiquidationFundingDecision(
        allowed=(not reasons),
        reasons=tuple(reasons) or ("OK",),
        stop_distance=stop_dist,
        liquidation_distance=max(Decimal("0"), effective_liq_dist),
        liq_to_stop_ratio=ratio,
        projected_adverse_funding_pct=projected_funding,
    )


@dataclass(frozen=True)
class MacroCalendarDecision:
    allowed: bool
    risk_multiplier: Decimal
    active_events: tuple[str, ...]


def evaluate_macro_calendar_gate(
    *,
    now_utc_ms: int,
    calendar_events: Sequence[Mapping[str, Any]],
) -> MacroCalendarDecision:
    """Deterministic static-JSON macro blackout gate (e.g., FOMC/CPI +/- 30m).

    Overlapping events apply the strictest (minimum) risk_multiplier.
    Malformed event entries fail closed (risk_multiplier=0).
    """
    if isinstance(now_utc_ms, bool) or not isinstance(now_utc_ms, int) or now_utc_ms <= 0:
        return MacroCalendarDecision(False, Decimal("0"), ("INVALID_CLOCK_FAIL_CLOSED",))

    mult = Decimal("1.0")
    active: list[str] = []
    for raw in calendar_events or ():
        if not isinstance(raw, Mapping):
            return MacroCalendarDecision(False, Decimal("0"), ("MALFORMED_EVENT_FAIL_CLOSED",))
        name = str(raw.get("event") or "").strip()
        ts = raw.get("timestamp_utc_ms")
        half_min = raw.get("half_window_minutes", 30)
        ev_mult = raw.get("risk_multiplier", "0")
        if (
            not name
            or isinstance(ts, bool) or not isinstance(ts, int) or ts <= 0
            or isinstance(half_min, bool) or not isinstance(half_min, (int, float)) or half_min < 0
        ):
            return MacroCalendarDecision(False, Decimal("0"), ("MALFORMED_EVENT_FAIL_CLOSED",))
        try:
            ev_mult_dec = _dec(ev_mult, "risk_multiplier")
        except ValueError:
            return MacroCalendarDecision(False, Decimal("0"), ("MALFORMED_EVENT_FAIL_CLOSED",))
        if ev_mult_dec > Decimal("1"):
            return MacroCalendarDecision(False, Decimal("0"), ("MALFORMED_EVENT_FAIL_CLOSED",))
        window_ms = int(half_min * 60 * 1000)
        if abs(now_utc_ms - ts) <= window_ms:
            active.append(name)
            if ev_mult_dec < mult:
                mult = ev_mult_dec

    return MacroCalendarDecision(
        allowed=(mult > 0),
        risk_multiplier=mult,
        active_events=tuple(active),
    )
