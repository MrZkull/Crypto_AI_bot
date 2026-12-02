"""Capital-tier feasibility evaluation using exchange-verified instrument specs."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Sequence

from exchange_reliability import (
    InstrumentSpec, RiskCapital, RiskLimits, SizeResult, calculate_position_size,
)


@dataclass(frozen=True)
class CapitalTier:
    name: str
    capital_cap: Decimal
    max_positions: int
    allowed_symbols: tuple[str, ...]
    risk_fraction: Decimal = Decimal("0.005")
    max_notional_fraction: Decimal = Decimal("0.05")
    max_daily_loss_fraction: Decimal = Decimal("0.02")

    def __post_init__(self):
        if not self.name or Decimal(str(self.capital_cap)) <= 0 or self.max_positions < 1:
            raise ValueError("Invalid capital tier")
        for name in ("risk_fraction", "max_notional_fraction", "max_daily_loss_fraction"):
            value = Decimal(str(getattr(self, name)))
            if value <= 0 or value > 1:
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, value)


def build_feasibility_matrix(
    instruments: Sequence[InstrumentSpec],
    tiers: Sequence[CapitalTier],
    *,
    entry_prices: dict[str, Decimal | str | float],
    stop_distances: dict[str, Decimal | str | float],
    settlement_currency: str,
    available_funds_by_tier: dict[str, Decimal | str | float] | None = None,
    taker_fee_rate: Decimal = Decimal("0.0005"),
) -> list[dict]:
    """Return symbol-by-tier executable sizing, never forcing a minimum lot.

    Prices/stop distances and account capital must use the instrument's exact
    settlement currency. Missing prices or settlement mismatches are explicit
    rejections rather than guessed values.
    """
    matrix = []
    available_funds_by_tier = available_funds_by_tier or {}
    for tier in tiers:
        tier_symbols = {s.upper() for s in tier.allowed_symbols}
        for spec in instruments:
            row = {
                "tier": tier.name,
                "exchange": spec.exchange,
                "symbol": spec.symbol,
                "instrument_id": spec.instrument_id,
                "settlement_currency": spec.settlement_currency,
                "allowed_by_tier": spec.symbol.upper() in tier_symbols,
                "feasible": False,
                "reason": "NOT_ALLOWED_BY_TIER",
                "quantity": "0",
                "notional": "0",
                "stop_risk": "0",
                "estimated_round_trip_fees": "0",
                "total_risk": "0",
                "risk_currency": spec.settlement_currency,
            }
            if not row["allowed_by_tier"]:
                matrix.append(row)
                continue
            if spec.settlement_currency.upper() != settlement_currency.upper():
                row["reason"] = "SETTLEMENT_CURRENCY_MISMATCH"
                matrix.append(row)
                continue
            if spec.symbol not in entry_prices or spec.symbol not in stop_distances:
                row["reason"] = "MISSING_PRICE_OR_STOP_DISTANCE"
                matrix.append(row)
                continue
            equity = Decimal(str(tier.capital_cap))
            available = Decimal(str(available_funds_by_tier.get(tier.name, equity)))
            capital = RiskCapital(
                equity=equity,
                currency=settlement_currency,
                available_funds=available,
                margin_mode="segregated",
                source="feasibility_input",
            )
            entry = Decimal(str(entry_prices[spec.symbol]))
            distance = Decimal(str(stop_distances[spec.symbol]))
            stop = entry - distance if entry > distance else entry + distance
            limits = RiskLimits(
                risk_fraction=tier.risk_fraction,
                max_notional_fraction=tier.max_notional_fraction,
                tier_cap=tier.capital_cap,
                taker_fee_rate=taker_fee_rate,
            )
            result: SizeResult = calculate_position_size(
                capital, spec, entry_price=entry, stop_price=stop, limits=limits
            )
            row.update({
                "feasible": result.accepted,
                "reason": result.reason,
                "quantity": str(result.quantity),
                "notional": str(result.notional),
                "stop_risk": str(result.stop_risk),
                "estimated_round_trip_fees": str(result.estimated_round_trip_fees),
                "total_risk": str(result.total_risk),
            })
            matrix.append(row)
    return matrix
