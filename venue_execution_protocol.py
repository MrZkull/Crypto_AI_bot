"""Exchange-agnostic venue adapter, gateway protocol, and 2026 fee schedules.

Allows Deribit, Delta Exchange, and Binance USD-M Futures to share one
ExecutionCoordinator, WriterFence, and canonical PostgreSQL/SQLite ledger
either sequentially (switchable) or in parallel.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable


def _dec(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} is missing or invalid")
    try:
        out = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{name} is invalid") from None
    if not out.is_finite() or out < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return out


@dataclass(frozen=True)
class VenueFeeSchedule:
    exchange: str
    tier: str
    maker_fee_rate: Decimal
    taker_fee_rate: Decimal
    settlement_currency: str

    def __post_init__(self) -> None:
        if not str(self.exchange or "").strip() or not str(self.settlement_currency or "").strip():
            raise ValueError("exchange and settlement_currency are required")
        object.__setattr__(self, "exchange", str(self.exchange).upper())
        object.__setattr__(self, "settlement_currency", str(self.settlement_currency).upper())
        object.__setattr__(self, "maker_fee_rate", _dec(self.maker_fee_rate, "maker_fee_rate"))
        object.__setattr__(self, "taker_fee_rate", _dec(self.taker_fee_rate, "taker_fee_rate"))


VENUE_FEE_PRESETS: dict[str, VenueFeeSchedule] = {
    # Deribit 2026 Standard perpetual fee tier: 1.5 bps maker / 3.5 bps taker
    "DERIBIT": VenueFeeSchedule("DERIBIT", "standard_2026", Decimal("0.00015"), Decimal("0.00035"), "USDC"),
    # Delta Exchange standard perpetual tier: 2.0 bps maker / 5.0 bps taker
    "DELTA": VenueFeeSchedule("DELTA", "standard", Decimal("0.00020"), Decimal("0.00050"), "USD"),
    # Binance USD-M Futures VIP0 tier: 2.0 bps maker / 5.0 bps taker
    "BINANCE_USDM": VenueFeeSchedule("BINANCE_USDM", "vip0", Decimal("0.00020"), Decimal("0.00050"), "USDT"),
}


@runtime_checkable
class ExecutionVenueAdapter(Protocol):
    exchange: str
    environment: str

    def is_venue_locked(self, currency: str = "USDC") -> bool: ...
    def get_positions(self) -> list: ...
    def get_all_open_orders(self) -> list: ...
    def get_user_trades_by_order(self, order_id: str, *, historical: bool = False, strict: bool = True) -> list: ...


@runtime_checkable
class ExecutionGatewayProtocol(Protocol):
    exchange: str
    environment: str
    account_id: str

    def dispatch_mutation(self, path: str, body: Mapping[str, Any], submit: Callable[[], Any]) -> Any: ...
    def recover_account_state(self, client: Any) -> dict: ...
    def close(self) -> None: ...


def make_venue_lease_key(exchange: str, environment: str, account_id: str) -> str:
    ex = str(exchange or "").strip().upper()
    env = str(environment or "").strip().lower()
    acct = str(account_id or "").strip()
    if not ex or not env or not acct:
        raise ValueError("exchange, environment, and account_id are required")
    return f"{ex}:{env.upper()}:{acct}"
