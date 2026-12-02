"""Strict Deribit fill-snapshot normalization for the durable execution ledger.

Only complete, order-scoped trade snapshots are accepted. Trade identifiers are
stable idempotency keys; fees are retained in native currencies without
converting or netting unlike currencies.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any, Mapping


class FillSnapshotError(ValueError):
    """A read-only exchange trade snapshot is incomplete or contradictory."""


def _decimal(value: Any, field: str, *, signed: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise FillSnapshotError(f"{field} is missing or invalid")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise FillSnapshotError(f"{field} is invalid") from None
    if not parsed.is_finite() or (not signed and parsed <= 0):
        raise FillSnapshotError(f"{field} must be finite and positive")
    return parsed


def parse_signed_fee(value: Any) -> Decimal:
    """Parse finite signed exchange fees/rebates without imposing a sign."""
    if isinstance(value, bool) or value is None:
        raise FillSnapshotError("trade.fee is missing or invalid")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise FillSnapshotError("trade.fee is invalid") from None
    if not parsed.is_finite():
        raise FillSnapshotError("trade.fee must be finite")
    return parsed


def normalize_trade_snapshot(
    rows: Any,
    *,
    expected_order_id: str,
    expected_instrument_id: str,
    expected_side: str,
    expected_cumulative_quantity: Any,
) -> list[dict[str, Any]]:
    """Validate and normalize one complete trades-by-order response.

    Requiring quantity equality is intentional: a partial page must not be
    represented as complete fee/fill evidence. Duplicate trade IDs with
    conflicting fields fail closed; identical duplicate rows are collapsed.
    """
    if not isinstance(rows, list) or not rows:
        raise FillSnapshotError("A non-empty complete trades-by-order snapshot is required")
    order_id = str(expected_order_id or "").strip()
    instrument = str(expected_instrument_id or "").strip()
    side = str(expected_side or "").strip().upper()
    if not order_id or not instrument or side not in {"BUY", "SELL"}:
        raise FillSnapshotError("Expected order identity is incomplete")
    expected_qty = _decimal(expected_cumulative_quantity, "expected_cumulative_quantity")

    normalized: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise FillSnapshotError("Trade row is not an object")
        trade_id = str(row.get("trade_id") or "").strip()
        row_order_id = str(row.get("order_id") or "").strip()
        row_instrument = str(row.get("instrument_name") or "").strip()
        row_side = str(row.get("direction") or "").strip().upper()
        if not trade_id or row_order_id != order_id or row_instrument != instrument or row_side != side:
            raise FillSnapshotError("Trade row identity does not match its durable order")
        amount = _decimal(row.get("amount"), "trade.amount")
        price = _decimal(row.get("price"), "trade.price")
        item: dict[str, Any] = {
            "trade_id": trade_id,
            "order_id": order_id,
            "instrument_id": instrument,
            "side": side,
            "amount": str(amount),
            "price": str(price),
        }
        fee = row.get("fee")
        fee_currency = row.get("fee_currency")
        if fee is None or not str(fee_currency or "").strip():
            raise FillSnapshotError("Trade fee and native fee currency are required for complete cost evidence")
        item["fee"] = str(parse_signed_fee(fee))
        item["fee_currency"] = str(fee_currency).upper()
        timestamp = row.get("timestamp")
        if timestamp is not None:
            if isinstance(timestamp, bool):
                raise FillSnapshotError("Trade timestamp is invalid")
            try:
                ts = int(timestamp)
            except (TypeError, ValueError, OverflowError):
                raise FillSnapshotError("Trade timestamp is invalid") from None
            if ts < 0:
                raise FillSnapshotError("Trade timestamp is negative")
            item["timestamp"] = ts
        liquidity = row.get("liquidity")
        if liquidity is not None:
            item["liquidity"] = str(liquidity).lower()
        prior = normalized.get(trade_id)
        if prior is not None and prior != item:
            raise FillSnapshotError("Duplicate trade ID has conflicting values")
        normalized[trade_id] = item

    trades = sorted(normalized.values(), key=lambda item: (item.get("timestamp", 0), item["trade_id"]))
    total = sum((_decimal(item["amount"], "trade.amount") for item in trades), Decimal("0"))
    if total != expected_qty:
        raise FillSnapshotError("Trade amounts do not exactly equal the exchange cumulative fill")
    return trades


def summarize_trade_snapshot(trades: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not trades:
        raise FillSnapshotError("Trade snapshot is empty")
    total_qty = Decimal("0")
    total_value = Decimal("0")
    fees: dict[str, Decimal] = {}
    for trade in trades:
        qty = _decimal(trade.get("amount"), "trade.amount")
        price = _decimal(trade.get("price"), "trade.price")
        total_qty += qty
        total_value += qty * price
        if trade.get("fee") is not None:
            currency = str(trade.get("fee_currency") or "").upper()
            if not currency:
                raise FillSnapshotError("Trade fee currency is missing")
            fees[currency] = fees.get(currency, Decimal("0")) + parse_signed_fee(trade["fee"])
    if total_qty <= 0:
        raise FillSnapshotError("Trade snapshot has no positive quantity")
    return {
        "cumulative_filled_quantity": str(total_qty),
        "weighted_average_price": str(total_value / total_qty),
        "fees_by_currency": {key: str(value) for key, value in sorted(fees.items())},
        "trade_count": len(trades),
    }
