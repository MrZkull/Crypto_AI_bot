"""Execution resilience primitives for F09 live/testnet runtime (Batch B & D)."""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, TypeVar

T = TypeVar("T")


class RateLimitedError(RuntimeError):
    """Transient exchange/API rate limit (HTTP 429 / Deribit 10028 too_many_requests)."""
    code = 10028


class EmptyBookError(RuntimeError):
    """Fatal order-book anomaly: empty bid/ask book (must NOT be retried as rate limit)."""
    code = 10029


class StaleBookError(RuntimeError):
    """Fatal order-book anomaly: stale order-book timestamp (must NOT be retried as rate limit)."""
    code = 10030


class TokenBucketRateLimiter:
    """Thread-safe monotonic token bucket for read-only API call pacing."""

    def __init__(self, rate_per_sec: float = 8.0, burst: int = 12) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        self.rate_per_sec = float(rate_per_sec)
        self.capacity = float(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, sleep_fn: Callable[[float], None] = time.sleep) -> float:
        """Consume tokens, sleeping only if the bucket is temporarily depleted. Returns total wait seconds."""
        if tokens <= 0:
            return 0.0
        if tokens > self.capacity:
            raise ValueError(f"Requested {tokens} tokens exceeds bucket capacity {self.capacity}")

        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                delay = deficit / self.rate_per_sec
            sleep_fn(delay)
            waited += delay


def is_transient_resilience_error(exc: BaseException) -> bool:
    """Return True only for transient rate-limit, timeout, or lease-contention errors."""
    if isinstance(exc, (EmptyBookError, StaleBookError)):
        return False
    if isinstance(exc, RateLimitedError):
        return True
    code = getattr(exc, "code", None)
    if code in (10028, 10040, 10041, 429, 502, 503, 504):
        return True
    name = type(exc).__name__
    if name in ("TimeoutError", "ConnectionError", "RunLeaseConflict", "WriterLeaseContention"):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "10028",
            "too_many_requests",
            "too many requests",
            "rate limit",
            "lease",
            "deadlock detected",
            "could not serialize access",
            "temporarily unavailable",
        )
    )


def retry_with_jitter(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.25,
    max_delay_s: float = 4.0,
    retry_if: Callable[[BaseException], bool] = is_transient_resilience_error,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Execute an idempotent read/lease operation with bounded exponential backoff + jitter."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    rand = rng or random.Random()
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except BaseException as exc:
            last_exc = exc
            if attempt >= max_attempts or not retry_if(exc):
                raise
            cap = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            delay = rand.uniform(0.05 * cap, cap)
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


@dataclass(frozen=True)
class ProtectionAuditItem:
    instrument_name: str
    position_size: float
    protected_size: float
    status: str  # PROTECTED | UNPROTECTED_NO_STOP | UNDER_PROTECTED | ORPHAN_STOP
    stop_order_ids: tuple[str, ...]


def extract_position_size(record: Mapping[str, Any]) -> float:
    """Canonical position-size extractor (single allow-listed reader for size/size_currency)."""
    val = record.get("size_currency")
    if val is None:
        val = record.get("size")
    return float(val or 0.0)


def reconcile_protected_positions(
    positions: Sequence[Mapping[str, Any]],
    open_orders: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-8,
) -> list[ProtectionAuditItem]:
    """Audit open perpetual positions against reduce-only stop orders."""
    pos_by_inst: dict[str, float] = {}
    for pos in positions:
        inst = str(pos.get("instrument_name") or "").strip()
        size = extract_position_size(pos)
        if inst and abs(size) > tol:
            pos_by_inst[inst] = pos_by_inst.get(inst, 0.0) + size

    stops_by_inst: dict[str, list[tuple[str, str, float]]] = {}
    for order in open_orders:
        inst = str(order.get("instrument_name") or "").strip()
        if not inst:
            continue
        otype = str(order.get("order_type") or order.get("type") or "").lower()
        reduce_only = bool(order.get("reduce_only", False))
        state = str(order.get("order_state") or order.get("state") or "open").lower()
        if state in ("filled", "cancelled", "rejected", "archive"):
            continue
        if reduce_only and "stop" in otype:
            oid = str(order.get("order_id") or "")
            direction = str(order.get("direction") or order.get("side") or "").lower()
            amt = abs(float(order.get("amount") or order.get("quantity") or 0.0))
            stops_by_inst.setdefault(inst, []).append((oid, direction, amt))

    all_instruments = sorted(set(pos_by_inst) | set(stops_by_inst))
    results: list[ProtectionAuditItem] = []
    for inst in all_instruments:
        net_pos = pos_by_inst.get(inst, 0.0)
        raw_stops = stops_by_inst.get(inst, [])
        if abs(net_pos) <= tol:
            if raw_stops:
                results.append(
                    ProtectionAuditItem(
                        instrument_name=inst,
                        position_size=0.0,
                        protected_size=0.0,
                        status="ORPHAN_STOP",
                        stop_order_ids=tuple(oid for oid, _, _ in raw_stops),
                    )
                )
            continue

        expected_exit_dir = "sell" if net_pos > 0 else "buy"
        matching = [(oid, amt) for oid, direction, amt in raw_stops if direction == expected_exit_dir]
        protected_qty = sum(amt for _, amt in matching)
        stop_ids = tuple(oid for oid, _ in matching)
        if protected_qty <= tol:
            status = "UNPROTECTED_NO_STOP"
        elif protected_qty + tol < abs(net_pos):
            status = "UNDER_PROTECTED"
        else:
            status = "PROTECTED"

        results.append(
            ProtectionAuditItem(
                instrument_name=inst,
                position_size=net_pos,
                protected_size=protected_qty,
                status=status,
                stop_order_ids=stop_ids,
            )
        )
    return results
