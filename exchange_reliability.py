"""Exchange-independent reliability primitives for CryptoBot AI.

This module deliberately contains no order-submission code. It provides the
contracts, policy decisions, persistent order-intent ledger, and risk sizing
primitives that exchange-specific adapters and the coordinator can share.
"""
from __future__ import annotations

import json
import math
import random
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from decimal import Decimal, ROUND_DOWN, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence

from fill_lifecycle import parse_signed_fee


class ReliabilityError(RuntimeError):
    """Base class for explicit reliability failures."""


class SnapshotUnavailable(ReliabilityError):
    """An exchange read failed or was incomplete; it must not be treated as empty."""


class IdempotencyConflict(ReliabilityError):
    """A reused idempotency key refers to a different order intent."""


class InvalidTransition(ReliabilityError):
    """An order lifecycle transition is not allowed."""


class ProtectionInvariantError(ReliabilityError):
    """Verified protective quantity does not fully cover confirmed filled quantity."""


class UnresolvedExecutionState(ReliabilityError):
    """A prior order or filled position remains unresolved in the durable ledger."""


class StaleWriterFence(ReliabilityError):
    """A writer no longer owns the current, unexpired lease generation."""


@dataclass(frozen=True)
class WriterFence:
    """Monotonic fencing token granted by the shared run-lease record."""

    lease_key: str
    owner_id: str
    generation: int

    def __post_init__(self) -> None:
        if not str(self.lease_key).strip() or not str(self.owner_id).strip():
            raise ValueError("Writer fence lease_key and owner_id must be non-empty")
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 1:
            raise ValueError("Writer fence generation must be a positive integer")


class FailurePolicy(str, Enum):
    RETRY = "RETRY"
    HOLD = "HOLD"
    DEGRADE = "DEGRADE"
    HALT = "HALT"
    FLATTEN = "FLATTEN"


class FailureClass(str, Enum):
    READ_TIMEOUT = "READ_TIMEOUT"
    RATE_LIMIT = "RATE_LIMIT"
    AUTHENTICATION = "AUTHENTICATION"
    CANDLE_GAP = "CANDLE_GAP"
    FORMING_CANDLE = "FORMING_CANDLE"
    DUPLICATE_OR_OUT_OF_ORDER_CANDLES = "DUPLICATE_OR_OUT_OF_ORDER_CANDLES"
    PRICE_SOURCE_DISAGREEMENT = "PRICE_SOURCE_DISAGREEMENT"
    STALE_MARKET_DATA = "STALE_MARKET_DATA"
    INVALID_MARKET_DATA = "INVALID_MARKET_DATA"
    FEATURE_MISSING = "FEATURE_MISSING"
    MODEL_VERSION_DRIFT = "MODEL_VERSION_DRIFT"
    MODEL_CONTRACT = "MODEL_CONTRACT"
    INVALID_PROBABILITY = "INVALID_PROBABILITY"
    STALE_SIGNAL = "STALE_SIGNAL"
    CONCURRENT_RUN = "CONCURRENT_RUN"
    ORDER_OUTCOME_UNKNOWN = "ORDER_OUTCOME_UNKNOWN"
    ORDER_REJECTED = "ORDER_REJECTED"
    PARTIAL_FILL = "PARTIAL_FILL"
    PROTECTION_MISSING = "PROTECTION_MISSING"
    STOP_VERIFICATION_FAILED = "STOP_VERIFICATION_FAILED"
    POSITION_SNAPSHOT_FAILED = "POSITION_SNAPSHOT_FAILED"
    STATE_CORRUPT = "STATE_CORRUPT"
    STATE_WRITE_CONFLICT = "STATE_WRITE_CONFLICT"
    SCHEDULE_MISSED = "SCHEDULE_MISSED"
    RUNNER_INTERRUPTED = "RUNNER_INTERRUPTED"
    DEPOSIT_WITHDRAWAL_DETECTED = "DEPOSIT_WITHDRAWAL_DETECTED"
    FEE_CURRENCY_UNKNOWN = "FEE_CURRENCY_UNKNOWN"
    FUNDING_RECONCILIATION_FAILED = "FUNDING_RECONCILIATION_FAILED"
    MARGIN_EMERGENCY = "MARGIN_EMERGENCY"
    FAILURE_BUDGET_EXCEEDED = "FAILURE_BUDGET_EXCEEDED"
    CLOCK_SKEW = "CLOCK_SKEW"
    VENUE_HALTED = "VENUE_HALTED"
    BOOK_LOCKED = "BOOK_LOCKED"


_FAILURE_POLICIES = {
    FailureClass.READ_TIMEOUT: FailurePolicy.RETRY,
    FailureClass.RATE_LIMIT: FailurePolicy.RETRY,
    FailureClass.AUTHENTICATION: FailurePolicy.HALT,
    FailureClass.CANDLE_GAP: FailurePolicy.HOLD,
    FailureClass.FORMING_CANDLE: FailurePolicy.HOLD,
    FailureClass.DUPLICATE_OR_OUT_OF_ORDER_CANDLES: FailurePolicy.HOLD,
    FailureClass.PRICE_SOURCE_DISAGREEMENT: FailurePolicy.HOLD,
    FailureClass.STALE_MARKET_DATA: FailurePolicy.HOLD,
    FailureClass.INVALID_MARKET_DATA: FailurePolicy.HOLD,
    FailureClass.FEATURE_MISSING: FailurePolicy.HALT,
    FailureClass.MODEL_VERSION_DRIFT: FailurePolicy.HALT,
    FailureClass.MODEL_CONTRACT: FailurePolicy.HALT,
    FailureClass.INVALID_PROBABILITY: FailurePolicy.HALT,
    FailureClass.STALE_SIGNAL: FailurePolicy.HOLD,
    FailureClass.CONCURRENT_RUN: FailurePolicy.HOLD,
    FailureClass.ORDER_OUTCOME_UNKNOWN: FailurePolicy.DEGRADE,
    FailureClass.ORDER_REJECTED: FailurePolicy.HOLD,
    FailureClass.PARTIAL_FILL: FailurePolicy.DEGRADE,
    FailureClass.PROTECTION_MISSING: FailurePolicy.FLATTEN,
    FailureClass.STOP_VERIFICATION_FAILED: FailurePolicy.FLATTEN,
    FailureClass.POSITION_SNAPSHOT_FAILED: FailurePolicy.DEGRADE,
    FailureClass.STATE_CORRUPT: FailurePolicy.HALT,
    FailureClass.STATE_WRITE_CONFLICT: FailurePolicy.HOLD,
    FailureClass.SCHEDULE_MISSED: FailurePolicy.HOLD,
    FailureClass.RUNNER_INTERRUPTED: FailurePolicy.HOLD,
    FailureClass.DEPOSIT_WITHDRAWAL_DETECTED: FailurePolicy.HOLD,
    FailureClass.FEE_CURRENCY_UNKNOWN: FailurePolicy.HALT,
    FailureClass.FUNDING_RECONCILIATION_FAILED: FailurePolicy.HOLD,
    FailureClass.MARGIN_EMERGENCY: FailurePolicy.FLATTEN,
    FailureClass.FAILURE_BUDGET_EXCEEDED: FailurePolicy.DEGRADE,
    FailureClass.CLOCK_SKEW: FailurePolicy.HALT,
    FailureClass.VENUE_HALTED: FailurePolicy.HOLD,
    FailureClass.BOOK_LOCKED: FailurePolicy.HOLD,
}


def policy_for(failure: FailureClass) -> FailurePolicy:
    return _FAILURE_POLICIES[failure]


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"
    HALTED = "HALTED"


class CircuitBreaker:
    """Small circuit breaker with an irreversible-until-acknowledged order latch."""

    def __init__(self, failure_threshold: int = 3, reset_after_seconds: float = 30.0):
        if failure_threshold < 1 or reset_after_seconds <= 0:
            raise ValueError("Invalid circuit-breaker configuration")
        self.failure_threshold = int(failure_threshold)
        self.reset_after_seconds = float(reset_after_seconds)
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._state = BreakerState.CLOSED
        self._manual_ack_required = False
        self._latch_incidents: dict[str, str] = {}
        self._unattributed_latch_reasons: list[str] = []
        self._lock = threading.RLock()

    @property
    def state(self) -> BreakerState:
        with self._lock:
            self._advance_time()
            return self._state

    @property
    def manual_ack_required(self) -> bool:
        with self._lock:
            return self._manual_ack_required

    def _advance_time(self) -> None:
        if (
            self._state == BreakerState.OPEN
            and not self._manual_ack_required
            and self._opened_at is not None
            and time.monotonic() - self._opened_at >= self.reset_after_seconds
        ):
            self._state = BreakerState.HALF_OPEN

    def allow_read(self) -> bool:
        with self._lock:
            self._advance_time()
            return self._state in {BreakerState.CLOSED, BreakerState.HALF_OPEN}

    def allow_new_entries(self) -> bool:
        with self._lock:
            self._advance_time()
            return self._state == BreakerState.CLOSED and not self._manual_ack_required

    def allow_protective_actions(self) -> bool:
        """Allow verified reduce-only protection/closure unless manually HALTED.

        OPEN/HALF_OPEN breakers stop new exposure but should not prevent safe
        risk-reducing actions. An order-path failure latches HALTED and blocks
        all further mutations until an operator acknowledges and resets it.
        """
        with self._lock:
            self._advance_time()
            return self._state != BreakerState.HALTED and not self._manual_ack_required

    def record_success(self) -> None:
        with self._lock:
            if self._manual_ack_required or self._state == BreakerState.HALTED:
                return
            if self._state == BreakerState.HALF_OPEN:
                self._state = BreakerState.CLOSED
                self._failures = 0
                self._opened_at = None
            elif self._state == BreakerState.CLOSED:
                self._failures = 0

    def record_failure(
        self,
        *,
        order_path: bool = False,
        incident_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        with self._lock:
            if order_path:
                self._manual_ack_required = True
                self._state = BreakerState.HALTED
                self._opened_at = time.monotonic()
                why = str(reason or "order_path_failure")
                if incident_id:
                    self._latch_incidents[str(incident_id)] = why
                else:
                    self._unattributed_latch_reasons.append(why)
                return
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()

    def latch_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._advance_time()
            return {
                "state": self._state.value,
                "manual_ack_required": bool(self._manual_ack_required),
                "latch_incidents": dict(self._latch_incidents),
                "unattributed_latch_reasons": list(self._unattributed_latch_reasons),
            }

    def resolve_latch_incident(
        self,
        incident_id: str,
        *,
        allow_auto_release: bool = False,
        verified_zero_exposure: bool = False,
    ) -> bool:
        with self._lock:
            self._latch_incidents.pop(str(incident_id), None)
            if (
                allow_auto_release
                and verified_zero_exposure
                and self._state == BreakerState.HALTED
                and not self._latch_incidents
                and not self._unattributed_latch_reasons
            ):
                self._manual_ack_required = False
                self._state = BreakerState.CLOSED
                self._failures = 0
                self._opened_at = None
                return True
            return False

    def manual_reset(self, *, acknowledged_by: str) -> None:
        if not str(acknowledged_by or "").strip():
            raise ValueError("Manual reset requires an acknowledging operator identity")
        with self._lock:
            self._manual_ack_required = False
            self._state = BreakerState.CLOSED
            self._failures = 0
            self._opened_at = None
            self._latch_incidents.clear()
            self._unattributed_latch_reasons.clear()


def retry_read(
    operation: Callable[[], Any],
    *,
    attempts: int = 3,
    deadline_seconds: float = 8.0,
    base_delay_seconds: float = 0.15,
    max_delay_seconds: float = 1.5,
    retry_if: Optional[Callable[[BaseException], bool]] = None,
    sleeper: Callable[[float], None] = time.sleep,
    random_value: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
) -> Any:
    """Retry a read-only callable within a total deadline, then raise.

    Do not wrap an order placement or any side-effecting operation with this.
    The caller owns classification and must pass a retry predicate for errors
    that are not transient.
    """
    if attempts < 1 or deadline_seconds <= 0:
        raise ValueError("attempts and deadline_seconds must be positive")
    deadline = clock() + deadline_seconds
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return operation()
        except Exception as exc:
            last_error = exc
            if retry_if is not None and not retry_if(exc):
                raise
            if attempt + 1 >= attempts:
                raise
            remaining = deadline - clock()
            if remaining <= 0:
                raise
            exponential = min(max_delay_seconds, base_delay_seconds * (2 ** attempt))
            # Respect a server-provided Retry-After value when available. The
            # wait is still bounded by the caller's total deadline; a server
            # request longer than the remaining budget ends retries instead
            # of being shortened into an early retry.
            retry_after = getattr(exc, "retry_after_seconds", None)
            try:
                retry_after_value = float(retry_after) if retry_after is not None else None
            except (TypeError, ValueError, OverflowError):
                retry_after_value = None
            if retry_after_value is not None and math.isfinite(retry_after_value):
                requested_delay = max(exponential * (0.5 + 0.5 * random_value()), retry_after_value)
                if requested_delay > remaining:
                    raise last_error
                delay = requested_delay
            else:
                # Full-ish jitter, bounded by the remaining deadline.
                delay = min(remaining, exponential * (0.5 + 0.5 * random_value()))
            if delay > 0:
                sleeper(delay)
            if clock() >= deadline:
                raise last_error
    assert last_error is not None
    raise last_error


@dataclass(frozen=True)
class RiskCapital:
    equity: Decimal
    currency: str
    available_funds: Decimal
    margin_mode: str
    source: str

    def __post_init__(self) -> None:
        equity = _decimal(self.equity, "equity")
        available = _decimal(self.available_funds, "available_funds")
        currency = str(self.currency or "").upper()
        mode = str(self.margin_mode or "").lower()
        if equity <= 0 or available < 0:
            raise ValueError("Risk equity must be positive and available funds non-negative")
        if not currency or len(currency) > 12:
            raise ValueError("A valid risk currency is required")
        if mode not in {"segregated", "cross_collateral", "portfolio_margin"}:
            raise ValueError("Unsupported margin mode")
        object.__setattr__(self, "equity", equity)
        object.__setattr__(self, "available_funds", available)
        object.__setattr__(self, "currency", currency)


def _decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} is missing or invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{name} is invalid") from None
    if not result.is_finite():
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class InstrumentSpec:
    exchange: str
    symbol: str
    instrument_id: str
    settlement_currency: str
    quantity_unit: str  # BASE or CONTRACTS
    contract_value_base: Decimal
    qty_step: Decimal
    min_qty: Decimal
    max_qty: Optional[Decimal]
    tick_size: Decimal
    min_notional: Decimal = Decimal("0")
    linear: bool = True

    def __post_init__(self) -> None:
        for key in ("exchange", "symbol", "instrument_id", "settlement_currency"):
            if not str(getattr(self, key) or "").strip():
                raise ValueError(f"{key} is required")
        unit = str(self.quantity_unit).upper()
        if unit not in {"BASE", "CONTRACTS"}:
            raise ValueError("quantity_unit must be BASE or CONTRACTS")
        object.__setattr__(self, "quantity_unit", unit)
        for key in ("contract_value_base", "qty_step", "min_qty", "tick_size", "min_notional"):
            value = _decimal(getattr(self, key), key)
            if key != "min_notional" and value <= 0:
                raise ValueError(f"{key} must be positive")
            if key == "min_notional" and value < 0:
                raise ValueError("min_notional cannot be negative")
            object.__setattr__(self, key, value)
        if self.max_qty is not None:
            max_qty = _decimal(self.max_qty, "max_qty")
            if max_qty < self.min_qty:
                raise ValueError("max_qty must be >= min_qty")
            object.__setattr__(self, "max_qty", max_qty)
        if not self.linear:
            raise ValueError("Inverse/non-linear contracts require a separate sizing model")


@dataclass(frozen=True)
class RiskLimits:
    risk_fraction: Decimal = Decimal("0.01")
    max_notional_fraction: Decimal = Decimal("0.05")
    tier_cap: Optional[Decimal] = None
    taker_fee_rate: Decimal = Decimal("0.0005")

    def __post_init__(self) -> None:
        for key in ("risk_fraction", "max_notional_fraction", "taker_fee_rate"):
            value = _decimal(getattr(self, key), key)
            if value < 0:
                raise ValueError(f"{key} cannot be negative")
            object.__setattr__(self, key, value)
        if not (Decimal("0") < self.risk_fraction <= Decimal("0.05")):
            raise ValueError("risk_fraction must be in (0, 0.05]")
        if not (Decimal("0") < self.max_notional_fraction <= Decimal("1")):
            raise ValueError("max_notional_fraction must be in (0, 1]")
        if self.tier_cap is not None:
            cap = _decimal(self.tier_cap, "tier_cap")
            if cap <= 0:
                raise ValueError("tier_cap must be positive")
            object.__setattr__(self, "tier_cap", cap)


@dataclass(frozen=True)
class SizeResult:
    accepted: bool
    quantity: Decimal
    notional: Decimal
    stop_risk: Decimal
    estimated_round_trip_fees: Decimal
    total_risk: Decimal
    risk_currency: str
    reason: str


def calculate_position_size(
    capital: RiskCapital,
    instrument: InstrumentSpec,
    *,
    entry_price: Any,
    stop_price: Any,
    limits: RiskLimits,
    risk_multiplier: Any = Decimal("1"),
) -> SizeResult:
    """Calculate linear-contract quantity, rejecting minimum-lot risk overruns.

    Risk and notional are expressed in the instrument settlement currency.
    No FX parity is assumed and no quantity is rounded upward to meet a lot.
    """
    if capital.currency != instrument.settlement_currency.upper():
        raise ValueError(
            f"Risk currency {capital.currency} does not match instrument settlement "
            f"{instrument.settlement_currency.upper()}"
        )
    entry = _decimal(entry_price, "entry_price")
    stop = _decimal(stop_price, "stop_price")
    multiplier = _decimal(risk_multiplier, "risk_multiplier")
    if entry <= 0 or stop <= 0 or multiplier <= 0 or entry == stop:
        raise ValueError("Entry, stop and risk multiplier must define valid geometry")
    if capital.available_funds <= 0:
        return SizeResult(False, Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), capital.currency, "NO_AVAILABLE_MARGIN")

    sizing_equity = min(capital.equity, limits.tier_cap) if limits.tier_cap else capital.equity
    risk_budget = sizing_equity * limits.risk_fraction * multiplier
    # Do not assume leverage: bound notional by both the strategy ceiling and
    # exchange-reported available collateral.
    max_notional = min(
        sizing_equity * limits.max_notional_fraction,
        capital.available_funds,
    )
    move = abs(entry - stop)
    contract_value = instrument.contract_value_base
    fee_rate = limits.taker_fee_rate

    # Worst-case stop movement plus conservative entry+exit taker fees per unit.
    risk_per_unit = (move * contract_value) + (Decimal("2") * entry * contract_value * fee_rate)
    if risk_per_unit <= 0 or risk_budget <= 0:
        return SizeResult(False, Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), capital.currency, "ZERO_RISK_BUDGET")

    qty_by_risk = risk_budget / risk_per_unit
    qty_by_notional = max_notional / (entry * contract_value)
    raw_qty = min(qty_by_risk, qty_by_notional)
    if instrument.max_qty is not None:
        raw_qty = min(raw_qty, instrument.max_qty)

    steps = (raw_qty / instrument.qty_step).to_integral_value(rounding=ROUND_DOWN)
    qty = steps * instrument.qty_step
    if qty < instrument.min_qty:
        return SizeResult(False, Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0"), capital.currency, "BELOW_MINIMUM_WITHIN_RISK")

    notional = qty * contract_value * entry
    stop_risk = qty * contract_value * move
    fees = qty * contract_value * entry * fee_rate * Decimal("2")
    total_risk = stop_risk + fees

    if instrument.min_notional and notional < instrument.min_notional:
        return SizeResult(False, Decimal("0"), notional, stop_risk, fees, total_risk, capital.currency, "BELOW_MINIMUM_NOTIONAL")
    if total_risk > risk_budget or notional > max_notional:
        return SizeResult(False, Decimal("0"), notional, stop_risk, fees, total_risk, capital.currency, "RISK_OR_NOTIONAL_CAP")

    return SizeResult(True, qty, notional, stop_risk, fees, total_risk, capital.currency, "OK")


class OrderState(str, Enum):
    INTENT_CREATED = "INTENT_CREATED"
    SUBMITTING = "SUBMITTING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"
    RECONCILING = "RECONCILING"


_UNRESOLVED_ORDER_STATES = (
    "INTENT_CREATED", "SUBMITTING", "ACKNOWLEDGED",
    "PARTIALLY_FILLED", "UNKNOWN", "RECONCILING",
)


_ALLOWED_TRANSITIONS = {
    OrderState.INTENT_CREATED: {OrderState.SUBMITTING, OrderState.CANCELLED},
    OrderState.SUBMITTING: {
        OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED, OrderState.FILLED,
        OrderState.REJECTED, OrderState.UNKNOWN,
    },
    OrderState.ACKNOWLEDGED: {
        OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELLED,
        OrderState.UNKNOWN,
    },
    OrderState.PARTIALLY_FILLED: {
        OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELLED,
        OrderState.UNKNOWN,
    },
    OrderState.UNKNOWN: {OrderState.RECONCILING},
    OrderState.RECONCILING: {
        OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED, OrderState.FILLED,
        OrderState.CANCELLED, OrderState.REJECTED, OrderState.UNKNOWN,
    },
    OrderState.FILLED: set(),
    OrderState.CANCELLED: set(),
    OrderState.REJECTED: set(),
}


class ExecutionLedger:
    """SQLite-backed per-exchange order-intent/event ledger.

    It records intent before submission. It deliberately does not submit orders.
    Use one database per durable deployment/environment and protect the file
    with a single-writer process lock or transactional database in multi-host use.
    """

    def __init__(self, path: str | Path, *, require_writer_fence: bool = False):
        self.path = str(path)
        self.require_writer_fence = bool(require_writer_fence)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=10000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._initialize()

    def _ensure_daily_risk_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS account_risk_snapshots (
                exchange TEXT NOT NULL,
                environment TEXT NOT NULL,
                account_id TEXT NOT NULL,
                currency TEXT NOT NULL,
                observed_at REAL NOT NULL,
                equity TEXT NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY (exchange, environment, account_id, currency, observed_at)
            );
            CREATE TABLE IF NOT EXISTS daily_risk_halts (
                exchange TEXT NOT NULL,
                environment TEXT NOT NULL,
                account_id TEXT NOT NULL,
                utc_day TEXT NOT NULL,
                reason TEXT NOT NULL,
                baseline_equity TEXT NOT NULL,
                current_equity TEXT NOT NULL,
                loss_fraction TEXT NOT NULL,
                observed_at REAL NOT NULL,
                PRIMARY KEY (exchange, environment, account_id, utc_day)
            );
            """
        )

    def record_account_risk_snapshot(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        observed_at: float,
        equity: Any,
        source: str = "deribit_readonly_baseline",
    ) -> dict:
        ex = str(exchange).upper()
        env = str(environment).lower()
        acct = str(account_id)
        ccy = str(currency).upper()
        with self._lock:
            self._ensure_daily_risk_tables()
            self._conn.execute(
                """INSERT OR IGNORE INTO account_risk_snapshots
                   (exchange, environment, account_id, currency, observed_at, equity, source)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (ex, env, acct, ccy, float(observed_at), str(equity), str(source)),
            )
            self._conn.commit()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, currency, observed_at, equity, source
                   FROM account_risk_snapshots
                   WHERE exchange=? AND environment=? AND account_id=? AND currency=? AND observed_at=?""",
                (ex, env, acct, ccy, float(observed_at)),
            ).fetchone()
        return dict(row)

    def first_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        with self._lock:
            self._ensure_daily_risk_tables()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, currency, observed_at, equity, source
                   FROM account_risk_snapshots
                   WHERE exchange=? AND environment=? AND account_id=? AND currency=?
                     AND observed_at >= ? AND observed_at <= ?
                   ORDER BY observed_at ASC LIMIT 1""",
                (str(exchange).upper(), str(environment).lower(), str(account_id), str(currency).upper(), float(start), float(end)),
            ).fetchone()
        return dict(row) if row else None

    def last_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        with self._lock:
            self._ensure_daily_risk_tables()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, currency, observed_at, equity, source
                   FROM account_risk_snapshots
                   WHERE exchange=? AND environment=? AND account_id=? AND currency=?
                     AND observed_at >= ? AND observed_at <= ?
                   ORDER BY observed_at DESC LIMIT 1""",
                (str(exchange).upper(), str(environment).lower(), str(account_id), str(currency).upper(), float(start), float(end)),
            ).fetchone()
        return dict(row) if row else None

    def get_daily_risk_halt(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        utc_day: str,
    ) -> Optional[dict]:
        with self._lock:
            self._ensure_daily_risk_tables()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, utc_day, reason,
                          baseline_equity, current_equity, loss_fraction, observed_at
                   FROM daily_risk_halts
                   WHERE exchange=? AND environment=? AND account_id=? AND utc_day=?""",
                (str(exchange).upper(), str(environment).lower(), str(account_id), str(utc_day)),
            ).fetchone()
        return dict(row) if row else None

    def last_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        with self._lock:
            self._ensure_daily_risk_tables()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, currency, observed_at, equity, source
                   FROM account_risk_snapshots
                   WHERE exchange=? AND environment=? AND account_id=? AND currency=?
                     AND observed_at >= ? AND observed_at <= ?
                   ORDER BY observed_at DESC LIMIT 1""",
                (str(exchange).upper(), str(environment).lower(), str(account_id), str(currency).upper(), float(start), float(end)),
            ).fetchone()
        return dict(row) if row else None

    def latch_daily_risk_halt(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        utc_day: str,
        reason: str,
        baseline_equity: Any,
        current_equity: Any,
        loss_fraction: Any,
        observed_at: float,
        **_extra: Any,
    ) -> dict:
        ex = str(exchange).upper()
        env = str(environment).lower()
        acct = str(account_id)
        day = str(utc_day)
        with self._lock:
            self._ensure_daily_risk_tables()
            self._conn.execute(
                """INSERT OR IGNORE INTO daily_risk_halts
                   (exchange, environment, account_id, utc_day, reason,
                    baseline_equity, current_equity, loss_fraction, observed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ex, env, acct, day, str(reason), str(baseline_equity), str(current_equity), str(loss_fraction), float(observed_at)),
            )
            self._conn.commit()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, utc_day, reason,
                          baseline_equity, current_equity, loss_fraction, observed_at
                   FROM daily_risk_halts
                   WHERE exchange=? AND environment=? AND account_id=? AND utc_day=?""",
                (ex, env, acct, day),
            ).fetchone()
        return dict(row)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _initialize(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS order_intents (
                    intent_id TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    client_order_id TEXT NOT NULL,
                    instrument_id TEXT NOT NULL,
                    side TEXT NOT NULL CHECK(side IN ('BUY','SELL')),
                    quantity TEXT NOT NULL,
                    settlement_currency TEXT NOT NULL,
                    reduce_only INTEGER NOT NULL CHECK(reduce_only IN (0,1)),
                    state TEXT NOT NULL,
                    exchange_order_id TEXT,
                    filled_quantity TEXT NOT NULL DEFAULT '0',
                    average_fill_price TEXT,
                    protected_quantity TEXT NOT NULL DEFAULT '0',
                    protection_state TEXT NOT NULL DEFAULT 'NOT_APPLICABLE',
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(exchange, environment, account_id, client_order_id)
                );
                CREATE TABLE IF NOT EXISTS order_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
                    state TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_order_events_intent
                    ON order_events(intent_id, event_id);
                CREATE INDEX IF NOT EXISTS idx_order_intents_recovery
                    ON order_intents(exchange, environment, state, updated_at);
                CREATE TABLE IF NOT EXISTS run_leases (
                    lease_key TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            # Backward-compatible local schema upgrade. Existing lease rows
            # start at generation 1; future ownership changes increment it.
            lease_columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(run_leases)").fetchall()
            }
            if "generation" not in lease_columns:
                self._conn.execute(
                    "ALTER TABLE run_leases ADD COLUMN generation INTEGER NOT NULL DEFAULT 1"
                )
            intent_columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(order_intents)").fetchall()}
            if "required_protection_quantity" not in intent_columns:
                self._conn.execute("ALTER TABLE order_intents ADD COLUMN required_protection_quantity TEXT NOT NULL DEFAULT '0'")
                self._conn.execute("UPDATE order_intents SET required_protection_quantity=filled_quantity WHERE CAST(filled_quantity AS NUMERIC)>0 AND reduce_only=0")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS execution_mutations (
                    mutation_id TEXT PRIMARY KEY, exchange TEXT NOT NULL, environment TEXT NOT NULL,
                    account_id TEXT NOT NULL, operation TEXT NOT NULL, resource_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL, payload_json TEXT NOT NULL, state TEXT NOT NULL,
                    response_id TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_execution_mutations_scope ON execution_mutations(exchange,environment,account_id,created_at);
                CREATE INDEX IF NOT EXISTS idx_execution_mutations_unresolved ON execution_mutations(exchange,environment,account_id,state) WHERE state IN ('SUBMITTING','UNKNOWN');
                CREATE TABLE IF NOT EXISTS execution_mutation_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT, mutation_id TEXT NOT NULL REFERENCES execution_mutations(mutation_id),
                    event_type TEXT NOT NULL, state TEXT NOT NULL, payload_json TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_execution_mutation_events_mutation ON execution_mutation_events(mutation_id,event_id);
                CREATE TABLE IF NOT EXISTS execution_protection_links (
                    parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id), protective_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
                    active INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0,1)), payload_json TEXT NOT NULL, created_at REAL NOT NULL,
                    updated_at REAL NOT NULL, PRIMARY KEY(parent_intent_id,protective_intent_id)
                );
                CREATE INDEX IF NOT EXISTS idx_execution_protection_active ON execution_protection_links(protective_intent_id,active);
                CREATE TABLE IF NOT EXISTS execution_exit_links (
                    parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id), exit_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
                    applied_filled_quantity TEXT NOT NULL DEFAULT '0', payload_json TEXT NOT NULL, created_at REAL NOT NULL,
                    updated_at REAL NOT NULL, PRIMARY KEY(parent_intent_id,exit_intent_id), UNIQUE(exit_intent_id)
                );
                CREATE INDEX IF NOT EXISTS idx_execution_exit_parent ON execution_exit_links(parent_intent_id,updated_at);
                """
            )
            self._conn.commit()

    def _assert_writer_fence(self, cur, writer_fence: Optional[WriterFence], *, now: float) -> None:
        if writer_fence is None:
            if self.require_writer_fence:
                raise StaleWriterFence("A current writer-generation fence is required for ledger writes")
            return
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        row = cur.execute(
            "SELECT owner_id,generation,expires_at FROM run_leases WHERE lease_key=?",
            (writer_fence.lease_key,),
        ).fetchone()
        if (
            row is None
            or str(row["owner_id"]) != writer_fence.owner_id
            or int(row["generation"]) != writer_fence.generation
            or float(row["expires_at"]) <= now
        ):
            raise StaleWriterFence("Writer lease is missing, expired, or superseded by a newer generation")

    @staticmethod
    def _json(payload: Optional[Mapping[str, Any]]) -> str:
        return json.dumps(dict(payload or {}), sort_keys=True, separators=(",", ":"), default=str)

    def create_intent(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        client_order_id: str,
        instrument_id: str,
        side: str,
        quantity: Any,
        settlement_currency: str,
        reduce_only: bool = False,
        payload: Optional[Mapping[str, Any]] = None,
        enforce_unresolved_gate: bool = False,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        values = {
            "exchange": str(exchange).upper(),
            "environment": str(environment).lower(),
            "account_id": str(account_id),
            "client_order_id": str(client_order_id),
            "instrument_id": str(instrument_id),
            "side": str(side).upper(),
            "quantity": str(_decimal(quantity, "quantity")),
            "settlement_currency": str(settlement_currency).upper(),
            "reduce_only": bool(reduce_only),
        }
        if values["side"] not in {"BUY", "SELL"} or _decimal(values["quantity"], "quantity") <= 0:
            raise ValueError("Intent side or quantity is invalid")
        if not all(values[k] for k in ("exchange", "environment", "account_id", "client_order_id", "instrument_id", "settlement_currency")):
            raise ValueError("Intent identity fields must be non-empty")
        intent_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "|".join(values[k] for k in ("exchange", "environment", "account_id", "client_order_id"))))
        payload_json = self._json(payload)
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                existing = cur.execute(
                    "SELECT intent_id FROM order_intents WHERE exchange=? AND environment=? AND account_id=? AND client_order_id=?",
                    tuple(values[key] for key in ("exchange", "environment", "account_id", "client_order_id")),
                ).fetchone()
                if enforce_unresolved_gate and not values["reduce_only"] and existing is None:
                    unresolved = cur.execute(
                        """SELECT intent_id FROM order_intents
                        WHERE exchange=? AND environment=? AND account_id=?
                          AND (state IN ('INTENT_CREATED','SUBMITTING','PARTIALLY_FILLED','UNKNOWN','RECONCILING')
                               OR (state = 'ACKNOWLEDGED' AND reduce_only = 0)
                               OR (reduce_only = 0
                                   AND CAST(filled_quantity AS NUMERIC) > 0
                                   AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED','FLAT_UNEXPLAINED')
                                        OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                                        OR (protection_state IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED') AND CAST(required_protection_quantity AS NUMERIC) <> 0))))
                        ORDER BY created_at LIMIT 1""",
                        (values["exchange"], values["environment"], values["account_id"]),
                    ).fetchone()
                    if unresolved is not None:
                        raise UnresolvedExecutionState(
                            "New entry blocked by unresolved order/position intent " + str(unresolved["intent_id"])
                        )
                cur.execute(
                    """INSERT OR IGNORE INTO order_intents
                    (intent_id,exchange,environment,account_id,client_order_id,
                     instrument_id,side,quantity,settlement_currency,reduce_only,
                     state,payload_json,created_at,updated_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (intent_id, values["exchange"], values["environment"], values["account_id"],
                     values["client_order_id"], values["instrument_id"], values["side"],
                     values["quantity"], values["settlement_currency"], int(values["reduce_only"]),
                     OrderState.INTENT_CREATED.value, payload_json, now, now),
                )
                inserted = cur.rowcount == 1
                row = cur.execute("SELECT * FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
                if row is None:
                    raise ReliabilityError("Intent insert failed")
                for key, column in (("instrument_id", "instrument_id"), ("side", "side"), ("quantity", "quantity"), ("settlement_currency", "settlement_currency"), ("reduce_only", "reduce_only")):
                    expected = int(values[key]) if key == "reduce_only" else values[key]
                    if row[column] != expected:
                        raise IdempotencyConflict(f"Client order id reused with different {key}")
                if inserted:
                    cur.execute(
                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                        (intent_id, OrderState.INTENT_CREATED.value, "INTENT_CREATED", payload_json, now),
                    )
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def get_intent(self, intent_id: str) -> dict:
        with self._lock:
            row = self._conn.execute("SELECT * FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
            if row is None:
                raise KeyError(intent_id)
            result = dict(row)
            result["payload"] = json.loads(result.pop("payload_json"))
            return result

    def transition(
        self,
        intent_id: str,
        new_state: OrderState,
        *,
        event_type: Optional[str] = None,
        exchange_order_id: Optional[str] = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        if not isinstance(new_state, OrderState):
            new_state = OrderState(str(new_state))
        now = time.time()
        payload_json = self._json(payload)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute("SELECT state FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
                if row is None:
                    raise KeyError(intent_id)
                current = OrderState(row["state"])
                if new_state == current:
                    self._assert_writer_fence(cur, writer_fence, now=time.time())
                    self._conn.commit()
                    return self.get_intent(intent_id)
                if new_state not in _ALLOWED_TRANSITIONS[current]:
                    raise InvalidTransition(f"{current.value} -> {new_state.value} is not allowed")
                cur.execute(
                    "UPDATE order_intents SET state=?, exchange_order_id=COALESCE(?,exchange_order_id), updated_at=? WHERE intent_id=?",
                    (new_state.value, exchange_order_id, now, intent_id),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, new_state.value, event_type or new_state.value, payload_json, now),
                )
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def record_fill(
        self,
        intent_id: str,
        *,
        cumulative_filled_quantity: Any,
        average_fill_price: Any,
        exchange_order_id: Optional[str] = None,
        fee: Optional[Any] = None,
        fee_currency: Optional[str] = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        filled = _decimal(cumulative_filled_quantity, "cumulative_filled_quantity")
        price = _decimal(average_fill_price, "average_fill_price")
        if filled < 0 or (filled > 0 and price <= 0):
            raise ValueError("Invalid fill quantity or price")
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute("SELECT * FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
                if row is None:
                    raise KeyError(intent_id)
                requested = Decimal(row["quantity"])
                previous = Decimal(row["filled_quantity"])
                state = OrderState(row["state"])
                if filled < previous or filled > requested:
                    raise ValueError("Cumulative filled quantity must be monotonic and <= requested quantity")
                if state not in {OrderState.SUBMITTING, OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED, OrderState.UNKNOWN, OrderState.RECONCILING}:
                    raise InvalidTransition(f"Cannot record a fill while order state is {state.value}")
                new_state = OrderState.FILLED if filled == requested else OrderState.PARTIALLY_FILLED
                if filled == 0:
                    raise ValueError("A fill event must have positive cumulative filled quantity")
                if new_state not in _ALLOWED_TRANSITIONS[state] and new_state != state:
                    raise InvalidTransition(f"{state.value} -> {new_state.value} is not allowed")
                if new_state == state and filled == previous:
                    self._assert_writer_fence(cur, writer_fence, now=time.time())
                    self._conn.commit()
                    return self.get_intent(intent_id)
                merged = dict(payload or {})
                if fee is not None:
                    if not str(fee_currency or "").strip():
                        raise ValueError("fee_currency is required when a fee is recorded")
                    merged["fee"] = str(_decimal(fee, "fee"))
                    merged["fee_currency"] = str(fee_currency).upper()
                exited_qty = Decimal("0")
                if not bool(row["reduce_only"]):
                    ex_rows = cur.execute(
                        "SELECT applied_filled_quantity FROM execution_exit_links WHERE parent_intent_id=?",
                        (intent_id,),
                    ).fetchall()
                    exited_qty = sum((Decimal(str(r["applied_filled_quantity"] or "0")) for r in ex_rows), Decimal("0"))
                rem_required = max(Decimal("0"), filled - exited_qty)
                cur.execute(
                    """UPDATE order_intents SET state=?, exchange_order_id=COALESCE(?,exchange_order_id),
                    filled_quantity=?, average_fill_price=?,
                    required_protection_quantity=CASE WHEN reduce_only=0 THEN ? ELSE required_protection_quantity END,
                    protection_state=CASE WHEN reduce_only=0 THEN (CASE WHEN CAST(? AS NUMERIC)=0 THEN 'UNVERIFIED_FLAT' ELSE 'REQUIRED' END) ELSE protection_state END, updated_at=?
                    WHERE intent_id=?""",
                    (new_state.value, exchange_order_id, str(filled), str(price), str(rem_required), str(rem_required), now, intent_id),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, new_state.value, "FILL_UPDATE", self._json(merged), now),
                )
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def mark_protected(
        self, intent_id: str, protected_quantity: Any, *,
        required_quantity: Any = None,
        payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        protected = _decimal(protected_quantity, "protected_quantity")
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute("SELECT filled_quantity,state,required_protection_quantity,reduce_only FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
                if row is None:
                    raise KeyError(intent_id)
                filled = Decimal(row["filled_quantity"])
                required = Decimal(row["required_protection_quantity"] or "0") if required_quantity is None else _decimal(required_quantity, "required_quantity")
                if bool(row["reduce_only"]) or filled <= 0 or required <= 0 or required > filled or protected < required:
                    raise ProtectionInvariantError(
                        f"Protective quantity {protected} does not cover remaining required quantity {required} (gross fill {filled})"
                    )
                if OrderState(row["state"]) not in {
                    OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELLED
                }:
                    raise InvalidTransition("Protection cannot be confirmed before an exchange fill")
                cur.execute(
                    "UPDATE order_intents SET protected_quantity=?, required_protection_quantity=?, protection_state='PROTECTED', updated_at=? WHERE intent_id=?",
                    (str(protected), str(required), now, intent_id),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, row["state"], "PROTECTION_VERIFIED", self._json(payload), now),
                )
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def mark_unprotected(
        self, intent_id: str, *, payload: Optional[Mapping[str, Any]] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(self._conn, writer_fence, now=now)
                row = self._conn.execute("SELECT filled_quantity FROM order_intents WHERE intent_id=?", (intent_id,)).fetchone()
                if row is None:
                    raise KeyError(intent_id)
                if Decimal(row["filled_quantity"]) <= 0:
                    raise ProtectionInvariantError("No confirmed filled quantity to protect")
                self._conn.execute(
                    "UPDATE order_intents SET protection_state='UNPROTECTED', updated_at=? WHERE intent_id=?",
                    (now, intent_id),
                )
                self._conn.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, "UNPROTECTED", "PROTECTION_FAILURE", self._json(payload), now),
                )
                self._assert_writer_fence(self._conn, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def get_admission_blockers(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        """Single canonical blocker predicate shared by preflight diagnostics and admission gate."""
        return self.unresolved_intents(exchange=exchange, environment=environment, account_id=account_id)

    def unresolved_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        """Return order intents or filled positions that still block new entries."""
        query = """SELECT * FROM order_intents
            WHERE exchange=? AND environment=? AND account_id=?
              AND ((reduce_only=0 AND state IN ('INTENT_CREATED','SUBMITTING','ACKNOWLEDGED','PARTIALLY_FILLED','UNKNOWN','RECONCILING'))
                   OR (reduce_only=1 AND state IN ('INTENT_CREATED','SUBMITTING','UNKNOWN','RECONCILING'))
                   OR (reduce_only=0 AND CAST(filled_quantity AS NUMERIC) > 0
                       AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED')
                            OR (protection_state='PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                            OR (protection_state='FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0))))
            ORDER BY created_at"""
        with self._lock:
            rows = self._conn.execute(
                query, (str(exchange).upper(), str(environment).lower(), str(account_id))
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            results.append(item)
        return results

    def has_unresolved_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> bool:
        return bool(self.unresolved_intents(
            exchange=exchange, environment=environment, account_id=account_id
        ))

    def pending_reconciliation(self, *, exchange: Optional[str] = None, environment: Optional[str] = None) -> list[dict]:
        clauses = ["state IN ('UNKNOWN','RECONCILING')"]
        params: list[Any] = []
        if exchange:
            clauses.append("exchange=?")
            params.append(exchange.upper())
        if environment:
            clauses.append("environment=?")
            params.append(environment.lower())
        sql = "SELECT * FROM order_intents WHERE " + " AND ".join(clauses) + " ORDER BY created_at"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def acquire_fenced_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> Optional[WriterFence]:
        """Acquire an atomic lease and return its monotonic fencing generation.

        A live lease held by another owner cannot be stolen. Re-acquisition by
        the same still-live owner preserves its generation; taking an absent or
        expired lease advances the generation so stale writers are rejected.
        """
        key = str(lease_key or "").strip()
        owner = str(owner_id or "").strip()
        ttl = float(ttl_seconds)
        if not key or not owner or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("lease_key, owner_id and finite positive ttl_seconds are required")
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                row = cur.execute(
                    "SELECT owner_id,generation,expires_at FROM run_leases WHERE lease_key=?",
                    (key,),
                ).fetchone()
                if row is not None and float(row["expires_at"]) > now and row["owner_id"] != owner:
                    self._conn.rollback()
                    return None
                if row is None:
                    generation = 1
                elif row["owner_id"] == owner and float(row["expires_at"]) > now:
                    generation = int(row["generation"])
                else:
                    generation = int(row["generation"]) + 1
                cur.execute(
                    "INSERT INTO run_leases(lease_key,owner_id,expires_at,updated_at,generation) VALUES(?,?,?,?,?) "
                    "ON CONFLICT(lease_key) DO UPDATE SET owner_id=excluded.owner_id, "
                    "expires_at=excluded.expires_at, updated_at=excluded.updated_at, generation=excluded.generation",
                    (key, owner, now + ttl, now, generation),
                )
                self._conn.commit()
                return WriterFence(key, owner, generation)
            except Exception:
                self._conn.rollback()
                raise

    def acquire_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> bool:
        """Compatibility API; new writers should retain the returned fence."""
        return self.acquire_fenced_run_lease(
            lease_key, owner_id, ttl_seconds=ttl_seconds
        ) is not None

    def renew_fenced_run_lease(
        self, writer_fence: WriterFence, *, ttl_seconds: float = 120.0
    ) -> bool:
        ttl = float(ttl_seconds)
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE run_leases SET expires_at=?, updated_at=? "
                "WHERE lease_key=? AND owner_id=? AND generation=? AND expires_at>?",
                (now + ttl, now, writer_fence.lease_key, writer_fence.owner_id,
                 writer_fence.generation, now),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def renew_run_lease(
        self, lease_key: str, owner_id: str, *, ttl_seconds: float = 120.0
    ) -> bool:
        ttl = float(ttl_seconds)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("ttl_seconds must be finite and positive")
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE run_leases SET expires_at=?, updated_at=? "
                "WHERE lease_key=? AND owner_id=? AND expires_at>?",
                (now + ttl, now, str(lease_key), str(owner_id), now),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def release_fenced_run_lease(self, writer_fence: WriterFence) -> bool:
        if not isinstance(writer_fence, WriterFence):
            raise TypeError("writer_fence must be a WriterFence")
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE run_leases SET expires_at=?,updated_at=? "
                "WHERE lease_key=? AND owner_id=? AND generation=?",
                (now - 1.0, now, writer_fence.lease_key, writer_fence.owner_id,
                 writer_fence.generation),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def release_run_lease(self, lease_key: str, owner_id: str) -> bool:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE run_leases SET expires_at=?,updated_at=? WHERE lease_key=? AND owner_id=?",
                (now - 1.0, now, str(lease_key), str(owner_id)),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def get_intent_by_client_order_id(self, *, exchange: str, environment: str, account_id: str, client_order_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute('SELECT * FROM order_intents WHERE exchange=? AND environment=?\n                AND account_id=? AND client_order_id=?', (str(exchange).upper(), str(environment).lower(), str(account_id), str(client_order_id))).fetchone()
        if row is None:
            return None
        result = dict(row)
        result['reduce_only'] = bool(result['reduce_only'])
        result['payload'] = json.loads(result.pop('payload_json'))
        return result

    def get_intent_by_exchange_order_id(self, exchange_order_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute('SELECT * FROM order_intents WHERE exchange_order_id=? ORDER BY updated_at DESC LIMIT 1', (str(exchange_order_id),)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result['reduce_only'] = bool(result['reduce_only'])
        result['payload'] = json.loads(result.pop('payload_json'))
        return result

    def claim_submission(self, intent_id: str, *, writer_fence: Optional[WriterFence]=None) -> bool:
        """Atomically claim the only right to send a previously created intent."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                cur.execute('UPDATE order_intents SET state=?, updated_at=? WHERE intent_id=? AND state=?', (OrderState.SUBMITTING.value, now, str(intent_id), OrderState.INTENT_CREATED.value))
                claimed = cur.rowcount == 1
                if claimed:
                    cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)', (str(intent_id), OrderState.SUBMITTING.value, 'SUBMISSION_CLAIMED', '{}', now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
                return claimed
            except Exception:
                self._conn.rollback()
                raise

    def active_protection_parent_ids(self, protective_intent_id: Optional[str]=None) -> list[str]:
        sql = 'SELECT DISTINCT parent_intent_id FROM execution_protection_links WHERE active=1'
        params: tuple = ()
        if protective_intent_id is not None:
            sql += ' AND protective_intent_id=?'
            params = (str(protective_intent_id),)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [str(row['parent_intent_id']) for row in rows]

    def begin_mutation(self, *, mutation_id: str, exchange: str, environment: str, account_id: str, operation: str, resource_id: str, request_hash: str, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        now = time.time()
        values = (str(mutation_id), str(exchange).upper(), str(environment).lower(), str(account_id), str(operation), str(resource_id), str(request_hash), self._json(payload), 'SUBMITTING', now, now)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                unresolved = cur.execute("SELECT mutation_id,state,operation,resource_id FROM execution_mutations\n                    WHERE exchange=? AND environment=? AND account_id=?\n                      AND state IN ('SUBMITTING','UNKNOWN')\n                    ORDER BY created_at LIMIT 1", (str(exchange).upper(), str(environment).lower(), str(account_id))).fetchone()
                if unresolved is not None:
                    raise UnresolvedExecutionState('Prior exchange control mutation remains unresolved: ' + str(unresolved['mutation_id']) + ' (' + str(unresolved['state']) + ')')
                cur.execute('INSERT INTO execution_mutations\n                    (mutation_id,exchange,environment,account_id,operation,resource_id,request_hash,\n                     payload_json,state,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)', values)
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(?,?,?,?,?)', (str(mutation_id), 'SUBMISSION_STARTED', 'SUBMITTING', self._json(payload), now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_mutation(mutation_id)

    def finish_mutation(self, mutation_id: str, *, state: str, response_id: Optional[str]=None, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        state = str(state).upper()
        if state not in {'ACKNOWLEDGED', 'REJECTED', 'UNKNOWN'}:
            raise ValueError('Invalid execution mutation terminal state')
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                row = cur.execute('SELECT state,payload_json FROM execution_mutations WHERE mutation_id=?', (str(mutation_id),)).fetchone()
                if row is None:
                    raise KeyError(mutation_id)
                if row['state'] != 'SUBMITTING':
                    raise ReliabilityError('Execution mutation is no longer submitting')
                cur.execute('UPDATE execution_mutations SET state=?,response_id=?,payload_json=?,updated_at=? WHERE mutation_id=?', (state, response_id, self._json(payload), now, str(mutation_id)))
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(?,?,?,?,?)', (str(mutation_id), 'EXCHANGE_RESPONSE_RECORDED', state, self._json(payload), now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_mutation(mutation_id)

    def get_mutation(self, mutation_id: str) -> dict:
        with self._lock:
            row = self._conn.execute('SELECT * FROM execution_mutations WHERE mutation_id=?', (str(mutation_id),)).fetchone()
        if row is None:
            raise KeyError(mutation_id)
        result = dict(row)
        result['payload'] = json.loads(result.pop('payload_json'))
        return result

    def resolve_mutation(self, mutation_id: str, *, state: str, evidence: Mapping[str, Any], resolved_by: str, writer_fence: Optional[WriterFence]=None) -> dict:
        state = str(state).upper()
        if state not in {'ACKNOWLEDGED', 'REJECTED'}:
            raise ValueError('A reconciled mutation must resolve to ACKNOWLEDGED or REJECTED')
        if not isinstance(evidence, Mapping) or evidence.get('verified') is not True:
            raise ValueError('Read-only reconciliation evidence must explicitly set verified=True')
        required = ('verification_method', 'observed_status', 'observed_at', 'resource_id')
        if any((not str(evidence.get(key) or '').strip() for key in required)):
            raise ValueError('Reconciliation evidence requires method, status, timestamp and resource identity')
        operator = str(resolved_by or '').strip()
        if not operator:
            raise ValueError('resolved_by operator identity is required')
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                row = cur.execute('SELECT state,payload_json,resource_id FROM execution_mutations WHERE mutation_id=?', (str(mutation_id),)).fetchone()
                if row is None:
                    raise KeyError(mutation_id)
                if row['state'] != 'UNKNOWN':
                    raise ReliabilityError('Only UNKNOWN control mutations require explicit reconciliation')
                if str(evidence.get('resource_id')) != str(row['resource_id']):
                    raise ReliabilityError('Reconciliation evidence resource does not match the mutation')
                payload = json.loads(row['payload_json'])
                payload['reconciliation'] = dict(evidence)
                payload['reconciled_by'] = operator
                cur.execute("UPDATE execution_mutations SET state=?,payload_json=?,updated_at=? WHERE mutation_id=? AND state='UNKNOWN'", (state, self._json(payload), now, str(mutation_id)))
                if cur.rowcount != 1:
                    raise ReliabilityError('Control mutation reconciliation lost its state race')
                cur.execute('INSERT INTO execution_mutation_events(mutation_id,event_type,state,payload_json,created_at) VALUES(?,?,?,?,?)', (str(mutation_id), 'READ_ONLY_RECONCILIATION_CONFIRMED', state, self._json({'reconciliation': dict(evidence), 'resolved_by': operator}), now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_mutation(mutation_id)

    def mutation_events(self, mutation_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute('SELECT * FROM execution_mutation_events WHERE mutation_id=? ORDER BY event_id', (str(mutation_id),)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def unresolved_mutations(self, *, exchange: Optional[str]=None, environment: Optional[str]=None, account_id: Optional[str]=None) -> list[dict]:
        clauses = ["state IN ('SUBMITTING','UNKNOWN')"]
        params = []
        for column, value, normalizer in (('exchange', exchange, str.upper), ('environment', environment, str.lower), ('account_id', account_id, str)):
            if value is not None:
                clauses.append(f'{column}=?')
                params.append(normalizer(str(value)))
        sql = 'SELECT * FROM execution_mutations WHERE ' + ' AND '.join(clauses) + ' ORDER BY created_at'
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def account_intents(self, *, exchange: str, environment: str, account_id: str) -> list[dict]:
        """Return every durable intent for one account, including terminal records."""
        with self._lock:
            rows = self._conn.execute('SELECT * FROM order_intents\n                WHERE exchange=? AND environment=? AND account_id=?\n                ORDER BY created_at, intent_id', (str(exchange).upper(), str(environment).lower(), str(account_id))).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['reduce_only'] = bool(item['reduce_only'])
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def find_parent_intents_for_instrument(self, *, exchange: str, environment: str, account_id: str, instrument_id: str, side: Optional[str]=None) -> list[dict]:
        """Find non-flat filled entry intents for an exact instrument."""
        clauses = ['exchange=?', 'environment=?', 'account_id=?', 'instrument_id=?', 'reduce_only=0', 'CAST(filled_quantity AS NUMERIC)>0', "protection_state!='FLAT_VERIFIED'", 'CAST(required_protection_quantity AS NUMERIC)>0']
        params: list[Any] = [str(exchange).upper(), str(environment).lower(), str(account_id), str(instrument_id)]
        if side:
            clauses.append('side=?')
            params.append(str(side).upper())
        with self._lock:
            rows = self._conn.execute('SELECT * FROM order_intents WHERE ' + ' AND '.join(clauses) + ' ORDER BY created_at', tuple(params)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item['reduce_only'] = bool(item['reduce_only'])
            item['payload'] = json.loads(item.pop('payload_json'))
            result.append(item)
        return result

    def link_exit_order(self, parent_intent_id: str, exit_intent_id: str, *, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> dict:
        """Durably associate one reduce-only exit intent with its entry parent."""
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                parent = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(parent_intent_id),)).fetchone()
                child = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(exit_intent_id),)).fetchone()
                if parent is None or child is None:
                    raise KeyError('parent or exit intent missing')
                if bool(parent['reduce_only']) or not bool(child['reduce_only']):
                    raise ReliabilityError('Exit link must connect a non-reduce-only parent to a reduce-only child')
                for key in ('exchange', 'environment', 'account_id', 'instrument_id'):
                    if str(parent[key]) != str(child[key]):
                        raise ReliabilityError(f'Exit link {key} mismatch')
                if str(parent['side']).upper() == str(child['side']).upper():
                    raise ReliabilityError('Exit order side must oppose its parent entry side')
                if Decimal(parent['filled_quantity']) <= 0:
                    raise ProtectionInvariantError('Exit link requires a confirmed parent fill')
                existing = cur.execute('SELECT parent_intent_id FROM execution_exit_links WHERE exit_intent_id=?', (str(exit_intent_id),)).fetchone()
                if existing and str(existing['parent_intent_id']) != str(parent_intent_id):
                    raise IdempotencyConflict('Exit intent is already linked to another parent')
                cur.execute("INSERT OR IGNORE INTO execution_exit_links\n                    (parent_intent_id,exit_intent_id,applied_filled_quantity,payload_json,created_at,updated_at)\n                    VALUES(?,?, '0', ?, ?, ?)", (str(parent_intent_id), str(exit_intent_id), self._json(payload), now, now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_exit_link(exit_intent_id)

    def get_exit_link(self, exit_intent_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute('SELECT * FROM execution_exit_links WHERE exit_intent_id=?', (str(exit_intent_id),)).fetchone()
        return dict(row) if row else None

    def last_account_risk_snapshot_between(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        currency: str,
        start: float,
        end: float,
    ) -> Optional[dict]:
        with self._lock:
            self._ensure_daily_risk_tables()
            row = self._conn.execute(
                """SELECT exchange, environment, account_id, currency, observed_at, equity, source
                   FROM account_risk_snapshots
                   WHERE exchange=? AND environment=? AND account_id=? AND currency=?
                     AND observed_at >= ? AND observed_at <= ?
                   ORDER BY observed_at DESC LIMIT 1""",
                (str(exchange).upper(), str(environment).lower(), str(account_id), str(currency).upper(), float(start), float(end)),
            ).fetchone()
        return dict(row) if row else None

    def apply_exit_fill(self, exit_intent_id: str, cumulative_filled_quantity: Any, *, payload: Optional[Mapping[str, Any]]=None, writer_fence: Optional[WriterFence]=None) -> Optional[dict]:
        """Idempotently allocate a reduce-only fill against its parent exposure."""
        cumulative = _decimal(cumulative_filled_quantity, 'cumulative_exit_fill')
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                link = cur.execute('SELECT * FROM execution_exit_links WHERE exit_intent_id=?', (str(exit_intent_id),)).fetchone()
                if link is None:
                    prot_link = cur.execute(
                        'SELECT * FROM execution_protection_links WHERE protective_intent_id=? AND active=1',
                        (str(exit_intent_id),),
                    ).fetchone()
                    if prot_link is None:
                        self._assert_writer_fence(cur, writer_fence, now=time.time())
                        self._conn.commit()
                        return None
                    child = cur.execute('SELECT filled_quantity FROM order_intents WHERE intent_id=?', (str(exit_intent_id),)).fetchone()
                    parent = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(prot_link['parent_intent_id']),)).fetchone()
                    if child is None or parent is None:
                        raise ReliabilityError('Protective stop allocation references a missing durable intent')
                    if cumulative > Decimal(child['filled_quantity']):
                        raise ProtectionInvariantError('Allocated protective fill exceeds durable stop fill')
                    p_meta = json.loads(prot_link['payload_json'] or '{}')
                    applied = Decimal(str(p_meta.get('applied_filled_quantity', '0')))
                    if cumulative < applied:
                        raise ProtectionInvariantError('Cumulative protective stop fill regressed')
                    delta = cumulative - applied
                    if delta == 0:
                        self._assert_writer_fence(cur, writer_fence, now=time.time())
                        self._conn.commit()
                        return dict(parent)
                    required = Decimal(parent['required_protection_quantity'])
                    if required <= 0 or delta > required:
                        raise ProtectionInvariantError('Protective stop fill exceeds remaining parent exposure')
                    remaining = required - delta
                    next_state = 'UNVERIFIED_FLAT' if remaining == 0 else 'PROTECTED'
                    next_active = 0 if remaining == 0 else 1
                    p_meta['applied_filled_quantity'] = str(cumulative)
                    cur.execute(
                        'UPDATE execution_protection_links SET active=?, payload_json=?, updated_at=? WHERE parent_intent_id=? AND protective_intent_id=?',
                        (next_active, json.dumps(p_meta), now, str(prot_link['parent_intent_id']), str(exit_intent_id)),
                    )
                    cur.execute(
                        'UPDATE order_intents SET required_protection_quantity=?, protection_state=?, updated_at=? WHERE intent_id=?',
                        (str(remaining), next_state, now, str(prot_link['parent_intent_id'])),
                    )
                    ev_payload = dict(payload or {})
                    ev_payload.update({
                        'protective_intent_id': str(exit_intent_id),
                        'fill_delta': str(delta),
                        'cumulative_protective_fill': str(cumulative),
                        'remaining_protection_quantity': str(remaining),
                        'protection_state': next_state,
                    })
                    cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)', (str(prot_link['parent_intent_id']), parent['state'], 'PROTECTIVE_STOP_FILL_APPLIED', json.dumps(ev_payload), now))
                    updated_parent = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(prot_link['parent_intent_id']),)).fetchone()
                    self._assert_writer_fence(cur, writer_fence, now=time.time())
                    self._conn.commit()
                    return dict(updated_parent)
                child = cur.execute('SELECT filled_quantity FROM order_intents WHERE intent_id=?', (str(exit_intent_id),)).fetchone()
                parent = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(link['parent_intent_id']),)).fetchone()
                if child is None or parent is None:
                    raise ReliabilityError('Exit allocation references a missing durable intent')
                if cumulative > Decimal(child['filled_quantity']):
                    raise ProtectionInvariantError('Allocated exit fill exceeds the durable child fill')
                applied = Decimal(link['applied_filled_quantity'])
                if cumulative < applied:
                    raise ProtectionInvariantError('Cumulative exit fill regressed')
                delta = cumulative - applied
                if delta == 0:
                    self._assert_writer_fence(cur, writer_fence, now=time.time())
                    self._conn.commit()
                    return dict(parent)
                required = Decimal(parent['required_protection_quantity'])
                if required <= 0 or delta > required:
                    raise ProtectionInvariantError('Exit fill exceeds remaining parent exposure')
                remaining = required - delta
                next_state = 'UNVERIFIED_FLAT' if remaining == 0 else 'REQUIRED'
                cur.execute('UPDATE execution_exit_links SET applied_filled_quantity=?,updated_at=?\n                    WHERE exit_intent_id=?', (str(cumulative), now, str(exit_intent_id)))
                cur.execute("UPDATE order_intents SET required_protection_quantity=?,\n                    protected_quantity='0',protection_state=?,updated_at=? WHERE intent_id=?", (str(remaining), next_state, now, str(link['parent_intent_id'])))
                event_payload = {'exit_intent_id': str(exit_intent_id), 'cumulative_exit_fill': str(cumulative), 'incremental_exit_fill': str(delta), 'remaining_required_protection_quantity': str(remaining), **dict(payload or {})}
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)', (str(link['parent_intent_id']), parent['state'], 'EXIT_FILL_APPLIED', self._json(event_payload), now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(str(link['parent_intent_id']))

    def record_fill_details(
        self, intent_id: str, trades: list[Mapping[str, Any]], *,
        complete_snapshot: bool = True, writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Persist order-scoped trade IDs and native-currency fees exactly once.

        The parent intent row is locked for the duration of the append so two
        fresh runners cannot both persist the same trade observation.
        """
        if not isinstance(trades, list) or not trades:
            raise ValueError("A non-empty trade detail list is required")
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                intent = cur.execute("SELECT * FROM order_intents WHERE intent_id=?", (str(intent_id),)).fetchone()
                if intent is None:
                    raise KeyError(intent_id)
                order_id = str(intent["exchange_order_id"] or "")
                instrument = str(intent["instrument_id"] or "")
                side = str(intent["side"] or "").upper()
                if not order_id or Decimal(intent["filled_quantity"]) <= 0:
                    raise ProtectionInvariantError("Fill details require an acknowledged order with a durable fill")
                prior_rows = cur.execute(
                    "SELECT payload_json FROM order_events WHERE intent_id=? AND event_type='FILL_TRADE_DETAILS' ORDER BY event_id",
                    (str(intent_id),),
                ).fetchall()
                by_id: dict[str, dict[str, Any]] = {}
                for prior in prior_rows:
                    payload = json.loads(prior["payload_json"] or "{}")
                    for item in payload.get("new_trades", []):
                        tid = str(item.get("trade_id") or "")
                        if tid:
                            by_id[tid] = dict(item)
                incoming: dict[str, dict[str, Any]] = {}
                for raw in trades:
                    if not isinstance(raw, Mapping):
                        raise ValueError("Trade detail is not a mapping")
                    item = dict(raw)
                    tid = str(item.get("trade_id") or "").strip()
                    if not tid or str(item.get("order_id") or "") != order_id or str(item.get("instrument_id") or "") != instrument or str(item.get("side") or "").upper() != side:
                        raise ProtectionInvariantError("Trade detail identity differs from its durable order")
                    amount = _decimal(item.get("amount"), "trade_amount")
                    price = _decimal(item.get("price"), "trade_price")
                    item["trade_id"] = tid
                    item["amount"] = str(amount)
                    item["price"] = str(price)
                    if item.get("fee") is None or not str(item.get("fee_currency") or "").strip():
                        raise ValueError("Complete trade detail requires fee and native fee currency")
                    fee = parse_signed_fee(item.get("fee"))
                    currency = str(item.get("fee_currency") or "").strip().upper()
                    item["fee"] = str(fee)
                    item["fee_currency"] = currency
                    previous = incoming.get(tid) or by_id.get(tid)
                    if previous is not None and previous != item:
                        raise IdempotencyConflict("A previously recorded exchange trade ID changed its values")
                    incoming[tid] = item
                new_rows = [item for tid, item in incoming.items() if tid not in by_id]
                all_rows = list(by_id.values()) + new_rows
                total_qty = sum((_decimal(item["amount"], "trade_amount") for item in all_rows), Decimal("0"))
                filled_qty = Decimal(intent["filled_quantity"])
                if total_qty > filled_qty:
                    raise ProtectionInvariantError("Recorded trade details exceed durable cumulative fill")
                if complete_snapshot and total_qty != filled_qty:
                    raise ProtectionInvariantError("Complete trade detail snapshot does not equal durable cumulative fill")
                fee_totals: dict[str, Decimal] = {}
                total_value = Decimal("0")
                for item in all_rows:
                    qty = _decimal(item["amount"], "trade_amount")
                    total_value += qty * _decimal(item["price"], "trade_price")
                    if item.get("fee") is not None:
                        currency = str(item["fee_currency"]).upper()
                        fee_totals[currency] = fee_totals.get(currency, Decimal("0")) + parse_signed_fee(item["fee"])
                weighted_average = (total_value / total_qty) if total_qty else Decimal("0")
                summary = {
                    "trade_count": len(all_rows),
                    "cumulative_filled_quantity": str(total_qty),
                    "weighted_average_price": str(weighted_average),
                    "fees_by_currency": {key: str(value) for key, value in sorted(fee_totals.items())},
                    "new_trade_count": len(new_rows),
                }
                if new_rows:
                    payload = {"new_trades": new_rows, "complete_snapshot": bool(complete_snapshot), "summary": summary}
                    cur.execute(
                        "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                        (str(intent_id), str(intent["state"]), "FILL_TRADE_DETAILS", self._json(payload), now),
                    )
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
                return summary
            except Exception:
                self._conn.rollback()
                raise

    def protected_entry_intents(
        self, *, exchange: str, environment: str, account_id: str
    ) -> list[dict]:
        """Return active PROTECTED non-reduce-only entry intents with open protection requirements."""
        query = """SELECT * FROM order_intents
            WHERE exchange=? AND environment=? AND account_id=?
              AND reduce_only=0
              AND protection_state='PROTECTED'
              AND CAST(required_protection_quantity AS NUMERIC) > 0
            ORDER BY created_at"""
        with self._lock:
            rows = self._conn.execute(
                query, (str(exchange).upper(), str(environment).lower(), str(account_id))
            ).fetchall()
        return [dict(row) for row in rows]

    def active_protection_links(self, parent_intent_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute('SELECT * FROM execution_protection_links\n                WHERE parent_intent_id=? AND active=1 ORDER BY created_at', (str(parent_intent_id),)).fetchall()
        return [dict(row) for row in rows]

    def claimed_trade_and_order_ids(
        self,
        *,
        exchange: str,
        environment: str,
        account_id: str,
        instrument_id: str,
    ) -> tuple[set[str], set[str], set[str]]:
        """Return (trade_ids, order_ids, labels) already recorded in ledger intents/events."""
        tids: set[str] = set()
        oids: set[str] = set()
        labels: set[str] = set()
        with self._lock:
            rows = self._conn.execute(
                "SELECT intent_id, client_order_id, exchange_order_id, payload_json "
                "FROM order_intents WHERE exchange=? AND environment=? AND account_id=? AND instrument_id=?",
                (str(exchange), str(environment), str(account_id), str(instrument_id)),
            ).fetchall()
            iids = []
            for r in rows:
                iids.append(str(r["intent_id"]))
                if r["client_order_id"]:
                    labels.add(str(r["client_order_id"]))
                if r["exchange_order_id"]:
                    oids.add(str(r["exchange_order_id"]))
                try:
                    p = json.loads(r["payload_json"] or "{}")
                except Exception:
                    p = {}
                for k in ("trade_ids", "matched_trade_ids"):
                    for t in (p.get(k) or []):
                        if t:
                            tids.add(str(t))
                if p.get("order_id"):
                    oids.add(str(p["order_id"]))
            if iids:
                q = ",".join("?" for _ in iids)
                ev_rows = self._conn.execute(
                    f"SELECT payload_json FROM order_events WHERE intent_id IN ({q})", iids
                ).fetchall()
                for er in ev_rows:
                    try:
                        p = json.loads(er["payload_json"] or "{}")
                    except Exception:
                        p = {}
                    for k in ("trade_ids", "matched_trade_ids"):
                        for t in (p.get(k) or []):
                            if t:
                                tids.add(str(t))
                    for nt in (p.get("new_trades") or []):
                        if isinstance(nt, Mapping) and nt.get("trade_id"):
                            tids.add(str(nt["trade_id"]))
                    if p.get("order_id"):
                        oids.add(str(p["order_id"]))
        return tids, oids, labels

    def attach_exit_evidence(
        self,
        intent_id: str,
        *,
        trade_ids: list[str],
        reviewed_by: str,
        approved_for_stats: bool = False,
        note: str = "",
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Append-only audit event attaching reviewed exit trade IDs without mutating exit_price."""
        actor = str(reviewed_by or "").strip()
        if not actor:
            raise ValueError("reviewed_by is required")
        clean_tids = [str(t).strip() for t in (trade_ids or []) if str(t).strip()]
        if not clean_tids:
            raise ValueError("At least one trade_id is required")
        now = time.time()
        payload = {
            "trade_ids": clean_tids,
            "reviewed_by": actor,
            "approved_for_stats": bool(approved_for_stats),
            "note": str(note or ""),
            "attached_at_utc": now,
        }
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute(
                    "SELECT state, protection_state FROM order_intents WHERE intent_id=?",
                    (str(intent_id),),
                ).fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (str(intent_id), str(row["state"]), "EXIT_EVIDENCE_ATTACHED", self._json(payload), now),
                )
                self._conn.commit()
                return self.get_intent(str(intent_id))
            except Exception:
                self._conn.rollback()
                raise

    def mark_flat_unexplained(
        self,
        intent_id: str,
        *,
        evidence: Mapping[str, Any],
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Mark a non-terminal filled entry intent FLAT_UNEXPLAINED only with complete flat evidence."""
        if not isinstance(evidence, Mapping):
            raise ValueError("FLAT_UNEXPLAINED evidence must be a mapping")
        if (
            evidence.get("positions_snapshot_complete") is not True
            or evidence.get("open_orders_snapshot_complete") is not True
            or evidence.get("signed_position_zero") is not True
            or evidence.get("open_order_count") != 0
            or not evidence.get("snapshot_timestamps")
        ):
            raise ProtectionInvariantError(
                "FLAT_UNEXPLAINED requires complete zero-position, zero-open-orders, and timestamped evidence"
            )
        payload = dict(evidence)
        payload["exit_price"] = None
        payload["excluded_from_stats"] = True
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute(
                    "SELECT state, reduce_only, filled_quantity, protection_state FROM order_intents WHERE intent_id=?",
                    (intent_id,),
                ).fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                if int(row["reduce_only"]) or Decimal(str(row["filled_quantity"] or "0")) <= 0:
                    raise ProtectionInvariantError("FLAT_UNEXPLAINED applies only to filled entry intents")
                if str(row["protection_state"] or "") in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}:
                    raise ProtectionInvariantError(
                        f"Intent {intent_id} is already in terminal protection_state {row['protection_state']}"
                    )
                cur.execute(
                    "UPDATE order_intents SET protected_quantity='0', required_protection_quantity='0', "
                    "protection_state='FLAT_UNEXPLAINED', updated_at=? WHERE intent_id=?",
                    (now, intent_id),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, str(row["state"]), "POSITION_FLAT_UNEXPLAINED", self._json(payload), now),
                )
                self._conn.commit()
                return self.get_intent(intent_id)
            except Exception:
                self._conn.rollback()
                raise

    def resolve_flat_unexplained(
        self,
        intent_id: str,
        *,
        exit_price: Any,
        resolved_by: str,
        fee: Any = "0",
        fee_currency: str = "USDC",
        evidence: Optional[Mapping[str, Any]] = None,
        excluded_from_stats: bool = False,
        writer_fence: Optional[WriterFence] = None,
    ) -> dict:
        """Operator backfill: attach verified exit evidence to a FLAT_UNEXPLAINED intent."""
        actor = str(resolved_by or "").strip()
        if not actor:
            raise ValueError("resolved_by is required")
        is_unpriced = exit_price is None or str(exit_price).strip().upper() in {"", "NONE", "UNPRICED"}
        if is_unpriced:
            if not bool(excluded_from_stats):
                raise ValueError("exit_price=None/'UNPRICED' requires excluded_from_stats=True")
            px_val: Optional[str] = None
        else:
            px = Decimal(str(exit_price))
            if not px.is_finite() or px <= 0:
                raise ValueError("exit_price must be a finite positive decimal")
            px_val = str(px)
        fee_dec = Decimal(str(fee))
        if not fee_dec.is_finite() or fee_dec < 0:
            raise ValueError("fee must be a finite non-negative decimal")
        payload = dict(evidence or {})
        payload.update({
            "exit_price": px_val,
            "price_status": "UNPRICED" if px_val is None else "PRICED",
            "fee": str(fee_dec),
            "fee_currency": str(fee_currency or "USDC").upper(),
            "resolved_by": actor,
            "excluded_from_stats": bool(excluded_from_stats),
        })
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=now)
                row = cur.execute(
                    "SELECT state, reduce_only, protection_state FROM order_intents WHERE intent_id=?",
                    (intent_id,),
                ).fetchone()
                if row is None:
                    raise InvalidTransition(f"Unknown intent_id {intent_id}")
                if str(row["protection_state"]) != "FLAT_UNEXPLAINED":
                    raise ProtectionInvariantError(
                        f"Intent {intent_id} is {row['protection_state']}, not FLAT_UNEXPLAINED"
                    )
                cur.execute(
                    "UPDATE order_intents SET protected_quantity='0', required_protection_quantity='0', "
                    "protection_state='FLAT_VERIFIED', updated_at=? WHERE intent_id=?",
                    (now, intent_id),
                )
                cur.execute(
                    "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                    (intent_id, str(row["state"]), "POSITION_FLAT_UNEXPLAINED_RESOLVED", self._json(payload), now),
                )
                self._conn.commit()
                return self.get_intent(intent_id)
            except Exception:
                self._conn.rollback()
                raise

    def mark_flat_verified(self, intent_id: str, *, evidence: Mapping[str, Any], writer_fence: Optional[WriterFence]=None) -> dict:
        """Record flat exposure only with complete explicit read-only evidence."""
        if not isinstance(evidence, Mapping):
            raise ValueError('Flat verification evidence must be a mapping')
        flags = ('positions_snapshot_complete', 'open_orders_snapshot_complete', 'unresolved_order_intents_empty', 'signed_position_zero')
        if any((evidence.get(flag) is not True for flag in flags)):
            raise ProtectionInvariantError('Flat verification requires complete zero-position and order evidence')
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute('BEGIN IMMEDIATE')
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                row = cur.execute('SELECT * FROM order_intents WHERE intent_id=?', (str(intent_id),)).fetchone()
                if row is None:
                    raise KeyError(intent_id)
                if bool(row['reduce_only']) or Decimal(row['filled_quantity']) <= 0:
                    raise ProtectionInvariantError('Only a filled entry parent can be marked flat')
                if row['state'] not in {OrderState.FILLED.value, OrderState.CANCELLED.value, OrderState.REJECTED.value}:
                    raise ProtectionInvariantError('Parent order is not in a terminal state')
                if Decimal(row['required_protection_quantity']) != 0:
                    raise ProtectionInvariantError('Flat verification requires all entry exposure to be allocated to exits')
                if evidence.get('open_order_count') != 0 or evidence.get('unresolved_child_intents_empty') is not True:
                    raise ProtectionInvariantError('Flat verification requires zero open orders and resolved child intents')
                children = cur.execute('SELECT child.state FROM execution_exit_links link\n                    JOIN order_intents child ON child.intent_id=link.exit_intent_id\n                    WHERE link.parent_intent_id=?', (str(intent_id),)).fetchall()
                if any((child['state'] not in {OrderState.FILLED.value, OrderState.CANCELLED.value, OrderState.REJECTED.value} for child in children)):
                    raise ProtectionInvariantError('A linked exit order remains non-terminal')
                links = cur.execute('SELECT 1 FROM execution_protection_links WHERE parent_intent_id=? AND active=1 LIMIT 1', (str(intent_id),)).fetchone()
                if links:
                    raise ProtectionInvariantError('An active protective order link remains')
                cur.execute("UPDATE order_intents SET protected_quantity='0',\n                    required_protection_quantity='0',protection_state='FLAT_VERIFIED',updated_at=?\n                    WHERE intent_id=?", (now, str(intent_id)))
                cur.execute('INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)', (str(intent_id), row['state'], 'POSITION_FLAT_VERIFIED', self._json(evidence), now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return self.get_intent(intent_id)

    def link_protection_order(self, parent_intent_id: str, protective_intent_id: str, *, payload: Optional[Mapping[str, Any]] = None, writer_fence: Optional[WriterFence] = None) -> None:
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                parent = cur.execute("SELECT * FROM order_intents WHERE intent_id=?", (str(parent_intent_id),)).fetchone()
                protective = cur.execute("SELECT * FROM order_intents WHERE intent_id=?", (str(protective_intent_id),)).fetchone()
                if parent is None or protective is None:
                    raise KeyError("parent or protective intent missing")
                if not bool(protective["reduce_only"]) or parent["instrument_id"] != protective["instrument_id"]:
                    raise ReliabilityError("Protective link must reference a same-instrument reduce-only order")
                if parent["reduce_only"]:
                    raise ReliabilityError("A protective order cannot protect another reduce-only order")
                foreign = cur.execute(
                    "SELECT parent_intent_id FROM execution_protection_links WHERE protective_intent_id=? AND active=1 AND parent_intent_id<>?",
                    (str(protective_intent_id), str(parent_intent_id)),
                ).fetchone()
                if foreign is not None:
                    raise ProtectionInvariantError(
                        f"Protective intent {protective_intent_id} already linked to parent {foreign['parent_intent_id']}"
                    )
                cur.execute("""INSERT INTO execution_protection_links
                    (parent_intent_id,protective_intent_id,active,payload_json,created_at,updated_at)
                    VALUES(?,?,1,?,?,?) ON CONFLICT(parent_intent_id,protective_intent_id)
                    DO UPDATE SET active=1,payload_json=excluded.payload_json,updated_at=excluded.updated_at""",
                    (str(parent_intent_id), str(protective_intent_id), self._json(payload), now, now))
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def deactivate_protection_links(
        self,
        protective_intent_id: Optional[str] = None,
        *,
        parent_intent_id: Optional[str] = None,
        exchange: Optional[str] = None,
        environment: Optional[str] = None,
        account_id: Optional[str] = None,
        writer_fence: Optional[WriterFence] = None,
    ) -> int:
        if protective_intent_id is None and parent_intent_id is None and not (exchange and environment and account_id):
            raise ValueError(
                "deactivate_protection_links requires protective_intent_id, parent_intent_id, "
                "or (exchange, environment, account_id) scope"
            )
        now = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                if protective_intent_id is not None:
                    cur.execute("UPDATE execution_protection_links SET active=0,updated_at=? WHERE active=1 AND protective_intent_id=?", (now, str(protective_intent_id)))
                elif parent_intent_id is not None:
                    cur.execute("UPDATE execution_protection_links SET active=0,updated_at=? WHERE active=1 AND parent_intent_id=?", (now, str(parent_intent_id)))
                else:
                    cur.execute(
                        "UPDATE execution_protection_links SET active=0,updated_at=? "
                        "WHERE active=1 AND parent_intent_id IN ("
                        "SELECT intent_id FROM order_intents WHERE exchange=? AND environment=? AND account_id=?)",
                        (now, str(exchange).upper(), str(environment).lower(), str(account_id)),
                    )
                count = int(cur.rowcount)
                self._assert_writer_fence(cur, writer_fence, now=time.time())
                self._conn.commit()
                return count
            except Exception:
                self._conn.rollback()
                raise

    def events(self, intent_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM order_events WHERE intent_id=? ORDER BY event_id", (intent_id,)
            ).fetchall()
        return [dict(row) for row in rows]


class ReadOnlyExchangeAdapter(Protocol):
    exchange: str
    environment: str

    def read_account(self) -> dict: ...
    def read_positions(self) -> list[dict]: ...
    def read_open_orders(self, instrument_id: Optional[str] = None) -> list[dict]: ...
    def read_recent_fills(self, instrument_id: str, *, limit: int = 50) -> list[dict]: ...
