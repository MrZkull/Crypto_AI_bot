"""Persist-first, single-owner Deribit Testnet mutation gateway.

All private mutation RPCs are routed through this boundary when required by
DeribitClient. It does not switch the execution gate on and does not retry
unknown outcomes.
"""
from __future__ import annotations
import time

import atexit
import logging
import hashlib
import json
import os
import re
import uuid
import threading
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Mapping, Optional

from execution_coordinator import ExecutionCoordinator
from exchange_reliability import CircuitBreaker, OrderState
from fill_lifecycle import FillSnapshotError, normalize_trade_snapshot, summarize_trade_snapshot


class ExecutionGatewayError(RuntimeError):
    pass


class ExecutionGatewayBlocked(ExecutionGatewayError):
    """Mutation blocked before the exchange call."""


class ExecutionGatewayOutcomeUnknown(ExecutionGatewayError):
    """Exchange may have processed the mutation; reconcile and never retry blindly."""


class DuplicateExecutionIntent(ExecutionGatewayBlocked):
    pass


_ORDER_MUTATIONS = {"/private/buy", "/private/sell"}
_CONTROL_MUTATIONS = {"/private/cancel", "/private/cancel_all", "/private/edit", "/private/set_leverage"}
_CURRENCY_RE = re.compile(r"_([A-Z]{3,5})-PERPETUAL$")


def _decimal(value: Any, name: str, *, zero_ok: bool = False) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} is missing or invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{name} is invalid") from None
    if not result.is_finite() or result < 0 or (not zero_ok and result <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if zero_ok else 'positive'}")
    return result


def _signed_decimal(value: Any, name: str, *, zero_ok: bool = False) -> Decimal:
    """Parse a finite signed position without weakening non-negative order fields."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} is missing or invalid")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"{name} is invalid") from None
    if not result.is_finite() or (result == 0 and not zero_ok):
        raise ValueError(f"{name} must be finite and {'any signed value' if zero_ok else 'non-zero'}")
    return result


def _currency(instrument: str) -> str:
    m = _CURRENCY_RE.search(str(instrument or "").strip().upper())
    if not m or m.group(1) != "USDC":
        raise ExecutionGatewayBlocked("Gateway currently permits only explicitly classified USDC perpetuals")
    return m.group(1)


def _avg_price(order: Mapping[str, Any], response: Mapping[str, Any]) -> Optional[Decimal]:
    for key in ("average_price", "average_fill_price"):
        if order.get(key) is not None:
            try:
                return _decimal(order[key], key)
            except ValueError:
                return None
    trades = response.get("trades")
    if isinstance(trades, list) and trades:
        total_qty = Decimal("0")
        total_value = Decimal("0")
        for row in trades:
            if not isinstance(row, Mapping):
                return None
            try:
                qty = _decimal(row.get("amount"), "trade.amount")
                price = _decimal(row.get("price"), "trade.price")
            except ValueError:
                return None
            total_qty += qty
            total_value += qty * price
        return total_value / total_qty if total_qty > 0 else None
    return None


def _response_id(response: Any) -> Optional[str]:
    if isinstance(response, Mapping):
        order = response.get("order", response)
        if isinstance(order, Mapping):
            value = order.get("order_id")
            return str(value).strip() if value is not None and str(value).strip() else None
    return None


log = logging.getLogger(__name__)


class DeribitExecutionGateway:
    def __init__(
        self,
        coordinator: ExecutionCoordinator,
        *,
        lease_renew: Optional[Callable[[], bool]] = None,
        lease_release: Optional[Callable[[], bool]] = None,
        ledger_close: Optional[Callable[[], None]] = None,
        register_atexit: bool = False,
        allow_offline_adapter: bool = True,
    ) -> None:
        if not isinstance(coordinator, ExecutionCoordinator):
            raise TypeError("A configured ExecutionCoordinator is required")
        self.coordinator = coordinator
        self.ledger = coordinator.ledger
        self.exchange = coordinator.exchange
        self.environment = coordinator.environment
        self.account_id = coordinator.account_id
        self._renew_cb = lease_renew
        self._release_cb = lease_release
        self._close_cb = ledger_close
        self._closed = False
        self._mutation_lock = threading.RLock()
        self._exchange_client = None
        self.allow_offline_adapter = bool(allow_offline_adapter)
        if coordinator.writer_fence is None:
            raise ExecutionGatewayBlocked("A current WriterFence generation is required")
        if str(self.exchange).upper() != "DERIBIT" or str(self.environment).lower() != "testnet":
            raise ExecutionGatewayBlocked("Execution gateway is restricted to Deribit Testnet")
        if register_atexit:
            atexit.register(self.close)

    def bind_exchange_client(self, client: Any) -> None:
        """Attach the already gateway-bound Testnet client for read-only fill lookups."""
        if getattr(client, "allow_mutations", False) is not True:
            raise ExecutionGatewayBlocked("Fill lookup client must be the explicitly write-enabled Testnet client")
        if not callable(getattr(client, "get_user_trades_by_order", None)):
            raise ExecutionGatewayBlocked("Client lacks the exact-order read-only trade history API")
        if str(getattr(client, "base", "")) != "https://test.deribit.com/api/v2":
            raise ExecutionGatewayBlocked("Fill lookup client must be scoped to Deribit Testnet")
        if self._exchange_client is not None and self._exchange_client is not client:
            raise ExecutionGatewayBlocked("A different exchange client is already bound to this gateway")
        self._exchange_client = client

    def _fill_snapshot(self, intent: Mapping[str, Any], order_id: str, cumulative: Decimal, *, client: Any = None) -> Optional[list[dict[str, Any]]]:
        if cumulative <= 0:
            return None
        source = client or self._exchange_client
        if source is None:
            if not getattr(self, "allow_offline_adapter", True):
                current = self.ledger.get_intent(str(intent["intent_id"]))
                if current and current.get("state") not in {OrderState.UNKNOWN.value, OrderState.REJECTED.value, OrderState.CANCELLED.value}:
                    try:
                        self.coordinator.mark_unknown(str(intent["intent_id"]), reason="live_fill_missing_exchange_client")
                    except Exception:
                        self.coordinator.breaker.record_failure(order_path=True)
                raise ExecutionGatewayOutcomeUnknown(
                    "Live fill verification requires a bound exchange client for exact-order trade/fee snapshots"
                )
            return None
        getter = getattr(source, "get_user_trades_by_order", None)
        if not callable(getter):
            raise ExecutionGatewayOutcomeUnknown("Exact-order trade history is unavailable; fill detail cannot be verified")
        try:
            # Deribit separates recent trades (historical=False; the last 24h)
            # from indexed historical trades (historical=True; older records and
            # not the recent window). First accept a complete recent-only snapshot.
            # If that valid snapshot is short, merge recent + historical rows and
            # deduplicate by trade_id. This is required for orders whose fills span
            # the 24-hour boundary. Historical indexing may lag, so an incomplete
            # merged result fails closed rather than inventing missing fills/fees.
            import time as _snap_time
            recent_rows = []
            for _attempt in range(3):
                recent_rows = getter(str(order_id), historical=False, strict=True)
                if recent_rows:
                    break
                if _attempt < 2:
                    _snap_time.sleep(1.5 * (_attempt + 1))
            if recent_rows:
                try:
                    return normalize_trade_snapshot(
                        recent_rows, expected_order_id=str(order_id),
                        expected_instrument_id=str(intent.get("instrument_id") or ""),
                        expected_side=str(intent.get("side") or ""),
                        expected_cumulative_quantity=str(cumulative),
                    )
                except ValueError as recent_exc:
                    if "do not exactly equal" not in str(recent_exc):
                        raise
                    historical_rows = getter(str(order_id), historical=True, strict=True)
                    rows = list(recent_rows) + list(historical_rows or [])
            else:
                rows = getter(str(order_id), historical=True, strict=True)
            normalized = normalize_trade_snapshot(
                rows, expected_order_id=str(order_id),
                expected_instrument_id=str(intent.get("instrument_id") or ""),
                expected_side=str(intent.get("side") or ""),
                expected_cumulative_quantity=str(cumulative),
            )
            return normalized
        except Exception as exc:
            current = self.ledger.get_intent(str(intent["intent_id"]))
            if current and current.get("state") not in {OrderState.UNKNOWN.value, OrderState.REJECTED.value, OrderState.CANCELLED.value, OrderState.FILLED.value}:
                try:
                    self.coordinator.mark_unknown(str(intent["intent_id"]), reason=f"fill_trade_snapshot_unverified:{type(exc).__name__}")
                except Exception:
                    self.coordinator.breaker.record_failure(order_path=True)
            else:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                f"Complete order-scoped fill/fee evidence could not be verified ({type(exc).__name__}); reconcile before further mutations"
            ) from None

    def _persist_fill_snapshot(self, intent_id: str, trades: Optional[list[dict[str, Any]]]) -> None:
        if not trades:
            return
        recorder = getattr(self.ledger, "record_fill_details", None)
        if not callable(recorder):
            self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown("Ledger does not support idempotent trade-detail persistence")
        try:
            recorder(intent_id, trades, complete_snapshot=True, **self._lease_kwargs())
        except Exception as exc:
            current = self.ledger.get_intent(intent_id)
            if current and current.get("state") not in {OrderState.UNKNOWN.value, OrderState.REJECTED.value, OrderState.CANCELLED.value, OrderState.FILLED.value}:
                try:
                    self.coordinator.mark_unknown(intent_id, reason=f"fill_trade_persist_failed:{type(exc).__name__}")
                except Exception:
                    self.coordinator.breaker.record_failure(order_path=True)
            else:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                f"Verified fill details could not be durably recorded ({type(exc).__name__}); account remains held"
            ) from None

    def _lease_kwargs(self) -> dict:
        return self.coordinator._lease_kwargs()

    def _renew(self) -> None:
        if self._closed:
            raise ExecutionGatewayBlocked("Execution gateway is closed")
        if self._renew_cb is not None:
            try:
                valid = bool(self._renew_cb())
            except Exception:
                valid = False
            if not valid:
                raise ExecutionGatewayBlocked("Execution ownership lease is lost or expired")

    @staticmethod
    def _label(value: Any) -> str:
        label = str(value or "").strip()
        if not label or len(label) > 64 or any(ord(c) < 33 or ord(c) > 126 for c in label):
            raise ExecutionGatewayBlocked("A stable valid Deribit client label is required")
        return label

    def dispatch_mutation(self, path: str, body: Mapping[str, Any], submit: Callable[[], Any]) -> Any:
        """Single mutation boundary used by DeribitClient._post."""
        if path in _ORDER_MUTATIONS:
            return self.submit_order(path, body, submit)
        if path in _CONTROL_MUTATIONS:
            return self.execute_control_mutation(path, body, submit)
        raise ExecutionGatewayBlocked("Deribit mutation endpoint is not classified by the execution gateway")

    def reverify_protective_stop_after_edit(self, client: Any, order: Mapping[str, Any]) -> None:
        """Restore parent protection only after exact stop readback and a complete live-position snapshot."""
        order_id = str(order.get("order_id") or "").strip()
        stop = self.ledger.get_intent_by_exchange_order_id(order_id)
        if stop is None:
            raise ExecutionGatewayBlocked("Edited stop is absent from the durable execution ledger")
        parents = self.ledger.active_protection_parent_ids(stop["intent_id"])
        if not parents:
            if not bool(stop.get("reduce_only")):
                return
            opposite_side = "BUY" if str(stop.get("side") or "").upper() == "SELL" else "SELL"
            candidates = self.ledger.find_parent_intents_for_instrument(
                exchange=str(stop["exchange"]),
                environment=str(stop["environment"]),
                account_id=str(stop["account_id"]),
                instrument_id=str(stop["instrument_id"]),
                side=opposite_side,
            )
            stop_lbl = str(stop.get("client_order_id") or "")
            has_valid_prefix = stop_lbl.startswith(("x01_", "f09_", "f09e_", "f09s_"))
            edited_remaining = _decimal(order.get("amount"), "edited_stop_amount") - _decimal(order.get("filled_amount", "0"), "edited_stop_filled", zero_ok=True)
            exact_candidates = []
            for cand in candidates:
                cand_qty = Decimal(str(cand.get("filled_quantity") or cand.get("quantity") or "0"))
                if edited_remaining >= cand_qty > Decimal("0"):
                    exact_candidates.append(cand)
            if not has_valid_prefix or len(candidates) != 1 or len(exact_candidates) != 1:
                raise ExecutionGatewayBlocked("Edited protective stop lacks unambiguous matching parent intent or valid prefix")
            parents = [str(exact_candidates[0]["intent_id"])]
        positions = client.get_positions()
        if not isinstance(positions, list):
            raise ExecutionGatewayBlocked("Complete live-position snapshot is required after protective-stop edit")
        for parent_id in parents:
            parent = self.ledger.get_intent(parent_id)
            rows = [row for row in positions if str(row.get("instrument_name") or "") == str(parent.get("instrument_id"))]
            if len(rows) != 1:
                raise ExecutionGatewayBlocked("Edited protective stop position readback is missing or ambiguous")
            signed = client.position_size_from_record(rows[0])
            if not signed:
                raise ExecutionGatewayBlocked("Edited stop has no matching non-zero live position")
            remaining = _decimal(order.get("amount"), "edited_stop_amount") - _decimal(order.get("filled_amount", "0"), "edited_stop_filled", zero_ok=True)
            self.confirm_protection(
                entry_client_order_id=str(parent["client_order_id"]),
                stop_client_order_id=str(stop["client_order_id"]),
                protective_order_id=order_id,
                protected_quantity=remaining,
                live_signed_position=signed,
                evidence={"source": "in_place_stop_edit_readback", "order_id": order_id},
            )

    def submit_order(self, path: str, body: Mapping[str, Any], submit: Callable[[], Any]) -> Any:
        if path not in _ORDER_MUTATIONS or not isinstance(body, Mapping):
            raise ExecutionGatewayBlocked("Invalid order mutation request")
        try:
            label = self._label(body.get("label"))
            instrument = str(body.get("instrument_name") or "").strip()
            settlement = _currency(instrument)
            side = "BUY" if path == "/private/buy" else "SELL"
            quantity = _decimal(body.get("amount"), "amount")
            reduce_only = body.get("reduce_only", False)
            if isinstance(reduce_only, str):
                token = reduce_only.strip().lower()
                if token not in {"true", "false", "1", "0"}:
                    raise ValueError("reduce_only must be a strict boolean")
                reduce_only = token in {"true", "1"}
            elif isinstance(reduce_only, int) and not isinstance(reduce_only, bool):
                if reduce_only not in {0, 1}:
                    raise ValueError("reduce_only must be a strict boolean")
                reduce_only = bool(reduce_only)
            elif not isinstance(reduce_only, bool):
                raise ValueError("reduce_only must be a strict boolean")
            order_type = str(body.get("type") or "").strip().lower()
            trigger = str(body.get("trigger") or "").strip().lower()
            if reduce_only and order_type == "stop_market" and trigger != "mark_price":
                raise ValueError("Reduce-only protective stops must use mark_price trigger")
        except (TypeError, ValueError) as exc:
            raise ExecutionGatewayBlocked(str(exc)) from None

        self._renew()
        existing = self.ledger.get_intent_by_client_order_id(
            exchange=self.exchange, environment=self.environment,
            account_id=self.account_id, client_order_id=label,
        )
        if existing is not None:
            raise DuplicateExecutionIntent("Client label already exists in execution ledger; reconcile before another submit")

        if not reduce_only and self._exchange_client is not None and callable(getattr(self._exchange_client, "get_all_open_orders", None)):
            live_open_orders = None
            try:
                live_open_orders = self._exchange_client.get_all_open_orders()
            except Exception as open_exc:
                if type(open_exc).__name__ == "OpenOrdersQueryError":
                    live_open_orders = None
                else:
                    raise ExecutionGatewayBlocked(
                        f"Pre-entry open-order snapshot unavailable ({type(open_exc).__name__}); no exchange request sent"
                    ) from None
            if isinstance(live_open_orders, list):
                for open_ord in live_open_orders:
                    if not isinstance(open_ord, Mapping):
                        continue
                    if str(open_ord.get("instrument_name") or "") != instrument:
                        continue
                    if not bool(open_ord.get("reduce_only")):
                        continue
                    oid = str(open_ord.get("order_id") or "").strip()
                    child_row = self.ledger.get_intent_by_exchange_order_id(oid) if oid else None
                    active_parents = (
                        self.ledger.active_protection_parent_ids(child_row["intent_id"])
                        if child_row is not None
                        else []
                    )
                    if not active_parents:
                        raise ExecutionGatewayBlocked(
                            f"Unlinked open reduce-only order {oid or 'unknown'} exists on {instrument}; reconcile or cancel before new entry"
                        )

        # Resolve reduce-only parent identity before creating a child intent, so
        # an ambiguous/missing parent cannot leave a permanently unresolved row.
        parent_intent = None
        if not reduce_only:
            opposite_side = "SELL" if side == "BUY" else "BUY"
            opposing_parents = self.ledger.find_parent_intents_for_instrument(
                exchange=self.exchange, environment=self.environment,
                account_id=self.account_id, instrument_id=instrument, side=opposite_side,
            )
            if opposing_parents:
                raise ExecutionGatewayBlocked(
                    f"Opposite-direction non-reduce-only order blocked for {instrument}; "
                    f"close existing {opposite_side} position first"
                )
        if reduce_only:
            parent_side = "SELL" if side == "BUY" else "BUY"
            parents = self.ledger.find_parent_intents_for_instrument(
                exchange=self.exchange, environment=self.environment,
                account_id=self.account_id, instrument_id=instrument, side=parent_side,
            )
            is_emergency_flatten = label.startswith(("f09f_", "x01_flatten_", "emg_flat_"))
            if len(parents) == 1:
                parent_intent = parents[0]
                req_prot = Decimal(str(parent_intent.get("required_protection_quantity") or "0"))
                if req_prot > Decimal("0") and quantity > req_prot:
                    raise ExecutionGatewayBlocked(
                        f"Reduce-only exit quantity {quantity} exceeds parent remaining exposure {req_prot}"
                    )
            elif not is_emergency_flatten:
                raise ExecutionGatewayBlocked(
                    "Reduce-only order requires exactly one durable filled parent with opposite side"
                )

        intent = None
        try:
            intent = self.coordinator.create_intent(
                client_order_id=label,
                instrument_id=instrument,
                side=side,
                quantity=quantity,
                settlement_currency=settlement,
                reduce_only=reduce_only,
                payload={
                    "rpc_method": path,
                    "order_type": order_type,
                    "price": body.get("price"),
                    "trigger_price": body.get("trigger_price"),
                    "trigger": body.get("trigger"),
                    "time_in_force": body.get("time_in_force"),
                    "label": label,
                },
            )
            if parent_intent is not None:
                self.ledger.link_exit_order(
                    parent_intent["intent_id"], intent["intent_id"],
                    payload={"client_order_id": label, "instrument_id": instrument,
                             "protective_stop": order_type == "stop_market"},
                    **self._lease_kwargs(),
                )
            self._renew()
            if not self.coordinator.claim_submission(intent["intent_id"]):
                raise DuplicateExecutionIntent("Order intent was already claimed; no second request sent")
        except ExecutionGatewayError:
            if intent is not None:
                try:
                    current = self.ledger.get_intent(intent["intent_id"])
                    if current.get("state") == OrderState.INTENT_CREATED.value:
                        self.ledger.transition(
                            intent["intent_id"], OrderState.CANCELLED,
                            event_type="LOCAL_ADMISSION_REJECTED",
                            payload={"reason": "local_admission_rejected_before_exchange_dispatch"},
                            **self._lease_kwargs(),
                        )
                except Exception:
                    self.coordinator.breaker.record_failure(order_path=True)
            raise
        except Exception as exc:
            if intent is not None:
                try:
                    current = self.ledger.get_intent(intent["intent_id"])
                    if current.get("state") == OrderState.INTENT_CREATED.value:
                        self.ledger.transition(
                            intent["intent_id"], OrderState.CANCELLED,
                            event_type="LOCAL_ADMISSION_REJECTED",
                            payload={"reason": f"local_admission_failed:{type(exc).__name__}"},
                            **self._lease_kwargs(),
                        )
                except Exception:
                    self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayBlocked(
                f"Intent persistence/admission failed ({type(exc).__name__}: {exc}); no exchange request sent"
            ) from None

        try:
            response = submit()
        except Exception as exc:
            if type(exc).__name__ == "DeribitRPCError":
                try:
                    self.coordinator.record_rejected(
                        intent["intent_id"], reason=f"DeribitRPCError:{getattr(exc, 'code', 'unknown')}"
                    )
                except Exception:
                    self.coordinator.breaker.record_failure(order_path=True)
                    raise ExecutionGatewayOutcomeUnknown("Known rejection could not be durably recorded") from None
                raise
            try:
                self.coordinator.mark_unknown(
                    intent["intent_id"], reason=f"{type(exc).__name__}:transport_or_response_ambiguous"
                )
            except Exception:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                "Order outcome unknown; reconcile exact label, instrument, orders, trades and positions; never retry blindly"
            ) from None

        try:
            self._renew()
            self._record_order_response(
                intent["intent_id"], response, quantity,
                require_terminal=str(body.get("time_in_force") or "").lower() == "immediate_or_cancel",
            )
        except ExecutionGatewayOutcomeUnknown:
            raise
        except Exception as exc:
            try:
                current = self.ledger.get_intent(intent["intent_id"])
                if current.get("state") not in {OrderState.UNKNOWN.value, OrderState.REJECTED.value}:
                    self.coordinator.mark_unknown(
                        intent["intent_id"], reason=f"acknowledgement_commit_failed:{type(exc).__name__}"
                    )
            except Exception:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                "Exchange response received but lifecycle record could not be committed; reconcile before another mutation"
            ) from None
        return response

    def _apply_exit_fill_if_linked(self, intent_id: str) -> None:
        """Allocate cumulative reduce-only child fills to their durable entry parent."""
        intent = self.ledger.get_intent(intent_id)
        if not intent or not intent.get("reduce_only"):
            return
        try:
            self.ledger.apply_exit_fill(
                intent_id,
                intent.get("filled_quantity", "0"),
                payload={"source": "gateway_order_observation"},
                **self._lease_kwargs(),
            )
        except Exception as exc:
            link_getter = getattr(self.ledger, "get_exit_link", None)
            link = link_getter(intent_id) if callable(link_getter) else None
            try:
                if link:
                    self.ledger.mark_unprotected(
                        link["parent_intent_id"],
                        payload={"reason": "exit_fill_allocation_failed",
                                 "exit_intent_id": str(intent_id),
                                 "error_type": type(exc).__name__},
                        **self._lease_kwargs(),
                    )
            finally:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                f"Reduce-only fill could not be allocated to its parent ({type(exc).__name__})"
            ) from None

    def _record_order_response(
        self, intent_id: str, response: Any, requested: Decimal, *, require_terminal: bool = False,
    ) -> None:
        if not isinstance(response, Mapping):
            self.coordinator.mark_unknown(intent_id, reason="malformed_response")
            raise ExecutionGatewayOutcomeUnknown("Malformed order response")
        order = response.get("order", response)
        if not isinstance(order, Mapping):
            self.coordinator.mark_unknown(intent_id, reason="missing_order_object")
            raise ExecutionGatewayOutcomeUnknown("Order response omitted order object")
        order_id = str(order.get("order_id") or "").strip()
        if not order_id:
            self.coordinator.mark_unknown(intent_id, reason="missing_order_id")
            raise ExecutionGatewayOutcomeUnknown("Order response omitted exchange order ID")
        state = str(order.get("order_state") or "").strip().lower()
        valid_states = {
            "open", "new", "untriggered", "partially_filled", "filled",
            "cancelled", "canceled", "expired", "closed", "rejected", "failed",
        }
        if state not in valid_states:
            self.coordinator.mark_unknown(intent_id, reason=f"unrecognized_exchange_order_state:{state or 'missing'}")
            raise ExecutionGatewayOutcomeUnknown("Order response has an unrecognized or missing state")
        try:
            filled = _decimal(order.get("filled_amount", "0"), "filled_amount", zero_ok=True)
        except ValueError:
            self.coordinator.mark_unknown(intent_id, reason="invalid_filled_amount")
            raise ExecutionGatewayOutcomeUnknown("Invalid filled_amount") from None
        if filled > requested:
            self.coordinator.mark_unknown(intent_id, reason="filled_amount_exceeds_requested")
            raise ExecutionGatewayOutcomeUnknown("Fill exceeds requested amount")
        if state in {"rejected", "failed"} and filled > 0:
            self.coordinator.mark_unknown(intent_id, reason="rejected_state_conflicts_with_fill")
            raise ExecutionGatewayOutcomeUnknown("Rejected order response conflicts with a reported fill")
        if state == "filled" and filled != requested:
            self.coordinator.mark_unknown(intent_id, reason="filled_status_quantity_mismatch")
            raise ExecutionGatewayOutcomeUnknown("Filled state conflicts with cumulative fill")
        if state == "partially_filled" and not (Decimal("0") < filled < requested):
            self.coordinator.mark_unknown(intent_id, reason="partial_status_quantity_mismatch")
            raise ExecutionGatewayOutcomeUnknown("Partially-filled state conflicts with cumulative fill")
        if state in {"open", "new", "untriggered"} and filled == requested:
            self.coordinator.mark_unknown(intent_id, reason="open_state_conflicts_with_full_fill")
            raise ExecutionGatewayOutcomeUnknown("Open order state conflicts with full cumulative fill")
        if state in {"rejected", "failed"}:
            self.coordinator.record_rejected(intent_id, reason=f"exchange_state:{state}", exchange_order_id=order_id)
            return
        if filled > 0:
            intent = self.ledger.get_intent(intent_id)
            trade_snapshot = self._fill_snapshot(intent, order_id, filled)
            average = _avg_price(order, response)
            if trade_snapshot:
                average = Decimal(summarize_trade_snapshot(trade_snapshot)["weighted_average_price"])
            if average is None:
                self.coordinator.mark_unknown(intent_id, reason="fill_price_missing_or_invalid")
                raise ExecutionGatewayOutcomeUnknown("Fill has no independently usable average price")
            self.coordinator.record_fill(
                intent_id, cumulative_filled_quantity=filled,
                average_fill_price=average, exchange_order_id=order_id,
                payload={"exchange_order_state": state, "trade_detail_snapshot": "VERIFIED" if trade_snapshot else "NOT_ATTACHED_IN_OFFLINE_ADAPTER"},
            )
            self._persist_fill_snapshot(intent_id, trade_snapshot)
        else:
            self.coordinator.record_acknowledged(
                intent_id, exchange_order_id=order_id,
                payload={"exchange_order_state": state},
            )
        if state in {"cancelled", "canceled", "expired", "closed"}:
            self.ledger.transition(
                intent_id, OrderState.CANCELLED, exchange_order_id=order_id,
                event_type="TERMINAL_WITH_PARTIAL_FILL" if filled > 0 else "TERMINAL_ZERO_FILL",
                payload={"exchange_order_state": state}, **self._lease_kwargs(),
            )
        if filled > 0:
            self._apply_exit_fill_if_linked(intent_id)
        if require_terminal and state in {"open", "new", "untriggered", "partially_filled"}:
            # The IOC caller requires a terminal acknowledgement. Preserve any
            # observed cumulative fill, then latch UNKNOWN because a resting or
            # nonterminal order cannot be treated as a completed IOC disposition.
            self.coordinator.mark_unknown(
                intent_id, reason="immediate_or_cancel_response_was_not_terminal"
            )
            raise ExecutionGatewayOutcomeUnknown(
                "IOC response was nonterminal; reconcile order and signed position before any retry"
            )

    def _invalidate_protection_before_mutation(self, path: str, body: Mapping[str, Any]) -> list[str]:
        protective_intent = None
        if path in {"/private/cancel", "/private/edit"}:
            order_id = str(body.get("order_id") or "").strip()
            if order_id:
                protective_intent = self.ledger.get_intent_by_exchange_order_id(order_id)
        if protective_intent is not None:
            parents = self.ledger.active_protection_parent_ids(
                protective_intent["intent_id"]
            )
        elif path == "/private/cancel_all":
            try:
                parents = self.ledger.active_protection_parent_ids(
                    exchange=self.coordinator.exchange,
                    environment=self.coordinator.environment,
                    account_id=self.coordinator.account_id,
                )
            except TypeError:
                parents = self.ledger.active_protection_parent_ids()
        else:
            parents = []
        for parent_id in parents:
            parent = self.ledger.get_intent(parent_id)
            rem_qty = Decimal(str(parent.get("required_protection_quantity") or "0"))
            prot_state = str(parent.get("protection_state") or "")
            if rem_qty <= 0 or prot_state in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}:
                continue
            self.ledger.mark_unprotected(
                parent_id,
                payload={"reason": "protective_order_mutation_requested", "rpc_method": path},
                **self._lease_kwargs(),
            )
        return parents

    def observe_order_state(self, order: Mapping[str, Any], *, client: Any = None) -> None:
        """Merge a verified read-only order snapshot into its durable intent."""
        if not isinstance(order, Mapping):
            return
        order_id = str(order.get("order_id") or "").strip()
        if not order_id:
            return
        self._renew()
        intent = self.ledger.get_intent_by_exchange_order_id(order_id)
        if intent is None:
            return
        state = str(order.get("order_state") or "").strip().lower()
        state_map = {
            "open": "open", "new": "open", "untriggered": "open", "speed_bumped": "open",
            "partially_filled": "partially_filled", "filled": "filled",
            "cancelled": "cancelled", "canceled": "cancelled",
            "expired": "cancelled", "closed": "cancelled",
            "rejected": "rejected", "failed": "rejected",
        }
        status = state_map.get(state)
        if status is None:
            if intent["state"] not in {OrderState.UNKNOWN.value, OrderState.RECONCILING.value}:
                self.coordinator.mark_unknown(intent["intent_id"], reason="unrecognized_read_only_order_state")
            raise ExecutionGatewayOutcomeUnknown("Read-only order snapshot has an unrecognized state")
        filled = _decimal(order.get("filled_amount", intent.get("filled_quantity", "0")), "filled_amount", zero_ok=True)
        requested = _decimal(intent.get("quantity"), "requested_quantity")
        if filled > requested:
            self.coordinator.mark_unknown(intent["intent_id"], reason="observed_fill_exceeds_requested")
            raise ExecutionGatewayOutcomeUnknown("Observed fill exceeds requested quantity")
        if status == "filled" and filled != requested:
            self.coordinator.mark_unknown(intent["intent_id"], reason="observed_filled_quantity_mismatch")
            raise ExecutionGatewayOutcomeUnknown("Observed filled state conflicts with cumulative quantity")
        if status == "partially_filled" and not (Decimal("0") < filled < requested):
            self.coordinator.mark_unknown(intent["intent_id"], reason="observed_partial_quantity_mismatch")
            raise ExecutionGatewayOutcomeUnknown("Observed partial state conflicts with cumulative quantity")
        average = _avg_price(order, {"trades": order.get("trades", [])}) if filled > 0 else None
        current_state = intent["state"]
        trade_snapshot = self._fill_snapshot(intent, order_id, filled, client=client) if filled > 0 else None
        if trade_snapshot:
            average = Decimal(summarize_trade_snapshot(trade_snapshot)["weighted_average_price"])
        if current_state == OrderState.UNKNOWN.value:
            observed = {
                "status": status,
                "exchange_order_id": order_id,
                "cumulative_filled_quantity": str(filled),
            }
            if average is not None:
                observed["average_fill_price"] = str(average)
            elif filled > 0:
                observed["average_fill_price"] = order.get("average_price") or order.get("average_fill_price")
            self.coordinator.reconcile_unknown(intent["intent_id"], lambda _: observed)
            intent = self.ledger.get_intent(intent["intent_id"])
            self._persist_fill_snapshot(intent["intent_id"], trade_snapshot)
        else:
            prior = _decimal(intent.get("filled_quantity", "0"), "prior_filled", zero_ok=True)
            if filled < prior:
                raise ExecutionGatewayBlocked("Exchange order snapshot regressed cumulative filled quantity")
            if filled > prior:
                if average is None:
                    self.coordinator.mark_unknown(intent["intent_id"], reason="observed_fill_missing_average_price")
                    raise ExecutionGatewayOutcomeUnknown("Observed fill has no verifiable average price")
                self.coordinator.record_fill(
                    intent["intent_id"], cumulative_filled_quantity=filled,
                    average_fill_price=average, exchange_order_id=order_id,
                    payload={"observed_read_only_order_state": state, "trade_detail_snapshot": "VERIFIED" if trade_snapshot else "NOT_ATTACHED_IN_OFFLINE_ADAPTER"},
                )
                intent = self.ledger.get_intent(intent["intent_id"])
                self._persist_fill_snapshot(intent["intent_id"], trade_snapshot)
            if filled > 0 and trade_snapshot and not (filled > prior):
                self._persist_fill_snapshot(intent["intent_id"], trade_snapshot)
            if status == "rejected" and intent["state"] not in {OrderState.REJECTED.value}:
                if filled > 0:
                    self.coordinator.mark_unknown(intent["intent_id"], reason="observed_rejected_state_conflicts_with_fill")
                    raise ExecutionGatewayOutcomeUnknown("Rejected snapshot conflicts with previously observed fill")
                self.coordinator.record_rejected(intent["intent_id"], reason="read_only_exchange_state_rejected", exchange_order_id=order_id)
                intent = self.ledger.get_intent(intent["intent_id"])
            if status == "cancelled" and intent["state"] in {
                OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value,
            }:
                self.ledger.transition(
                    intent["intent_id"], OrderState.CANCELLED,
                    exchange_order_id=order_id, event_type="READ_ONLY_ORDER_STATE_TERMINAL",
                    payload={"exchange_order_state": state}, **self._lease_kwargs(),
                )
                intent = self.ledger.get_intent(intent["intent_id"])
        refreshed = self.ledger.get_intent(intent["intent_id"])
        if Decimal(str(refreshed.get("filled_quantity", "0"))) > 0:
            self._apply_exit_fill_if_linked(intent["intent_id"])
        if status in {"filled", "cancelled", "rejected"}:
            parents = self.ledger.active_protection_parent_ids(
                intent["intent_id"]
            )
            for parent_id in parents:
                p_cur = self.ledger.get_intent(parent_id)
                if p_cur and Decimal(str(p_cur.get("required_protection_quantity") or "0")) <= 0:
                    self.ledger.deactivate_protection_links(intent["intent_id"], **self._lease_kwargs())
                    continue
                self.ledger.mark_unprotected(
                    parent_id,
                    payload={"reason": "protective_order_no_longer_resting", "protective_order_id": order_id, "exchange_order_state": state},
                    **self._lease_kwargs(),
                )
                self.ledger.deactivate_protection_links(intent["intent_id"], **self._lease_kwargs())


    def _cancel_resting_stops_for_flat_instrument(self, client: Any, instrument_id: str) -> None:
        """Cancel any resting stop_market order on instrument_id once exchange position is verified flat."""
        if not instrument_id or client is None or not hasattr(client, "cancel_order"):
            return
        try:
            open_ords = (
                list(client.get_open_orders_by_instrument(instrument_id) or [])
                if hasattr(client, "get_open_orders_by_instrument")
                else [
                    o for o in (list(client.get_all_open_orders() or []) if hasattr(client, "get_all_open_orders") else [])
                    if str(o.get("instrument_name") or "") == instrument_id
                ]
            )
        except Exception:
            return
        for o in open_ords:
            if str(o.get("order_type") or "").lower() == "stop_market":
                oid = str(o.get("order_id") or "").strip()
                if oid:
                    try:
                        client.cancel_order(oid)
                    except Exception:
                        pass

    def _reconcile_non_terminal_exit_children(self, client: Any, child_rows: list[dict], *, dry_run: bool = False) -> tuple[list[dict], list[dict]]:
        """Pass 1: Reconcile non-terminal reduce-only children with read-only evidence before parent evaluation."""
        resolved_children: list[dict] = []
        child_errors: list[dict] = []
        if dry_run or not child_rows:
            return resolved_children, child_errors
        open_orders = client.get_all_open_orders() if callable(getattr(client, "get_all_open_orders", None)) else []
        positions_rows = client.get_positions() if callable(getattr(client, "get_positions", None)) else []
        open_order_ids = {str(o.get("order_id") or "").strip() for o in (open_orders or []) if isinstance(o, Mapping)}
        open_positions_by_inst: dict[str, float] = {}
        for p in (positions_rows or []):
            if isinstance(p, Mapping):
                iname = str(p.get("instrument_name") or "")
                sz = abs(float(client.position_size_from_record(p))) if callable(getattr(client, "position_size_from_record", None)) else abs(float(p.get("size_currency") or p.get("size") or 0.0))
                if iname:
                    open_positions_by_inst[iname] = sz
        for child in child_rows:
            cid = str(child.get("intent_id") or "")
            oid = str(child.get("exchange_order_id") or "").strip()
            inst = str(child.get("instrument_id") or "")
            if not oid:
                lbl = str(child.get("client_order_id") or "").strip()
                if lbl and callable(getattr(client, "get_open_orders_by_label", None)) and callable(getattr(client, "get_order_state_by_label", None)):
                    try:
                        ccy = _currency(inst)
                        lbl_rows = list(client.get_open_orders_by_label(ccy, lbl) or []) + list(client.get_order_state_by_label(ccy, lbl) or [])
                        if lbl_rows:
                            rec = self.reconcile_order_label(lbl, lbl_rows, queries_complete=True)
                            resolved_children.append({"intent_id": cid, "action": "RECONCILED_IDLESS_CHILD_BY_LABEL", "state": rec.get("state")})
                        elif open_positions_by_inst.get(inst, 0.0) <= 1e-8:
                            self.coordinator.reconcile_orphan_stop_order_gone(
                                cid,
                                evidence_ref=f"child_first_idless_flat:{lbl}",
                                details={"source": "child_first_idless_flat", "client_order_id": lbl, "instrument_id": inst},
                            )
                            resolved_children.append({"intent_id": cid, "action": "IDLESS_CHILD_FLAT_CANCELLED"})
                    except Exception as idless_exc:
                        child_errors.append({"intent_id": cid, "order_id": "", "error": f"{type(idless_exc).__name__}: {idless_exc}"})
                continue
            if oid in open_order_ids:
                continue
            try:
                ord_snap = None
                if callable(getattr(client, "get_order_state", None)):
                    try:
                        ord_snap = client.get_order_state(oid)
                    except Exception:
                        ord_snap = None
                elif callable(getattr(client, "get_order", None)):
                    try:
                        raw_snap = client.get_order(oid)
                        ord_snap = raw_snap.get("order", raw_snap) if isinstance(raw_snap, Mapping) and isinstance(raw_snap.get("order"), Mapping) else raw_snap
                    except Exception:
                        ord_snap = None
                if isinstance(ord_snap, Mapping) and ord_snap.get("order_id") and str(ord_snap.get("order_state") or "").lower() != "not_found":
                    st = str(ord_snap.get("order_state") or "").lower()
                    filled_amt = _decimal(ord_snap.get("filled_amount", "0"), "child_filled", zero_ok=True)
                    if filled_amt > 0 or st == "filled":
                        self.observe_order_state(ord_snap, client=client)
                        resolved_children.append({"intent_id": cid, "action": "OBSERVED_CHILD_FILL", "order_id": oid})
                        continue
                    if st in {"cancelled", "canceled", "expired", "rejected"}:
                        self.coordinator.reconcile_orphan_stop_order_gone(
                            cid,
                            evidence_ref=f"child_first_reconcile:{oid}:{st}",
                            exchange_order_id=oid,
                            details={"source": "child_first_reconcile", "order_id": oid, "order_state": st, "filled_amount": "0"},
                        )
                        if hasattr(self.ledger, "deactivate_protection_links"):
                            self.ledger.deactivate_protection_links(cid, **self._lease_kwargs())
                        resolved_children.append({"intent_id": cid, "action": "CHILD_TERMINAL_CANCELLED", "order_id": oid})
                        continue
                if open_positions_by_inst.get(inst, 0.0) > 1e-8:
                    continue
                if callable(getattr(client, "get_user_trades_by_order", None)):
                    def _fetch_order_trades(is_hist: bool) -> list:
                        try:
                            return list(client.get_user_trades_by_order(oid, historical=is_hist) or [])
                        except TypeError:
                            return list(client.get_user_trades_by_order(oid) or []) if not is_hist else []
                        except Exception as tr_exc:
                            err_txt = f"{getattr(tr_exc, 'code', '')} {tr_exc}".lower()
                            if type(tr_exc).__name__ == "DeribitRPCError" and (
                                "not_found" in err_txt
                                or "order_not_found" in err_txt
                                or "invalid params" in err_txt
                                or "-32602" in err_txt
                                or "10004" in err_txt
                                or "11044" in err_txt
                            ):
                                return []
                            raise

                    recent_trades = _fetch_order_trades(False)
                    hist_trades = _fetch_order_trades(True)
                    if len(recent_trades) == 0 and len(hist_trades) == 0:
                        lbl = str(child.get("client_order_id") or "").strip()
                        if (
                            lbl
                            and callable(getattr(client, "get_order_state_by_label", None))
                            and callable(getattr(client, "get_open_orders_by_label", None))
                        ):
                            try:
                                ccy = _currency(inst)
                                lbl_rows = list(client.get_open_orders_by_label(ccy, lbl) or []) + list(
                                    client.get_order_state_by_label(ccy, lbl) or []
                                )
                                if lbl_rows:
                                    rec = self.reconcile_order_label(lbl, lbl_rows, queries_complete=True)
                                    if rec.get("state") in {
                                        OrderState.FILLED.value,
                                        OrderState.CANCELLED.value,
                                        OrderState.REJECTED.value,
                                    } and hasattr(self.ledger, "deactivate_protection_links"):
                                        self.ledger.deactivate_protection_links(cid, **self._lease_kwargs())
                                    resolved_children.append(
                                        {"intent_id": cid, "action": "RECONCILED_TRIGGERED_CHILD_BY_LABEL", "state": rec.get("state")}
                                    )
                                    continue
                            except Exception as lbl_exc:
                                log.warning(
                                    "Child-first label lookup fallback skipped intent=%s label=%s (%s): %s",
                                    cid, lbl, type(lbl_exc).__name__, lbl_exc,
                                )
                        self.coordinator.reconcile_orphan_stop_order_gone(
                            cid,
                            evidence_ref=f"child_first_reconcile_zero_trades:{oid}",
                            exchange_order_id=oid,
                            details={
                                "source": "child_first_reconcile_zero_trades",
                                "order_id": oid,
                                "recent_trades": 0,
                                "historical_trades": 0,
                                "instrument_flat": True,
                            },
                        )
                        if hasattr(self.ledger, "deactivate_protection_links"):
                            self.ledger.deactivate_protection_links(cid, **self._lease_kwargs())
                        resolved_children.append({"intent_id": cid, "action": "CHILD_CANCELLED_ZERO_TRADES", "order_id": oid})
            except Exception as c_exc:
                log.warning(
                    "Child-first reconcile skipped intent=%s order=%s (%s): %s",
                    cid, oid, type(c_exc).__name__, c_exc,
                )
                child_errors.append({
                    "intent_id": cid,
                    "instrument_id": inst,
                    "error_type": type(c_exc).__name__,
                    "detail": str(c_exc)[:240],
                })
        return resolved_children, child_errors

    def reconcile_unresolved_intents(
        self,
        client: Any,
        *,
        lane: str = "X01",
        flat_recheck_delay_s: float = 0.25,
        dry_run: bool = False,
    ) -> list[dict]:
        """Reconcile all unresolved intents for this account against live read-only client state."""
        if not dry_run:
            self._renew()
        lane_norm = str(lane or "X01").strip().upper()
        if not hasattr(self, "halted_instruments"):
            self.halted_instruments: set[str] = set()
        snap1_ts = time.time()
        # Stage 2 Batch A: Poll linked protective children of active PROTECTED parents first
        # so native stop/TP fills ingest verified trades and close the parent to FLAT_VERIFIED.
        prot_parents: list[dict] = []
        if hasattr(self.ledger, "protected_entry_intents") and hasattr(self.ledger, "active_protection_links"):
            try:
                prot_parents = list(
                    self.ledger.protected_entry_intents(
                        exchange=self.exchange,
                        environment=self.environment,
                        account_id=self.account_id,
                    )
                    or []
                )
            except Exception as _pp_exc:
                log.warning("protected_entry_intents query skipped (%s): %s", type(_pp_exc).__name__, _pp_exc)
                prot_parents = []
            for p_ent in prot_parents:
                pid = str(p_ent.get("intent_id") or "")
                if not pid:
                    continue
                try:
                    links = list(self.ledger.active_protection_links(pid) or [])
                except Exception as _lnk_exc:
                    log.warning("active_protection_links query skipped parent=%s (%s): %s", pid, type(_lnk_exc).__name__, _lnk_exc)
                    links = []
                for lnk in links:
                    child_iid = str(lnk.get("protective_intent_id") or lnk.get("child_intent_id") or "")
                    if not child_iid:
                        continue
                    child_intent = self.ledger.get_intent(child_iid)
                    child_oid = str((child_intent or {}).get("exchange_order_id") or "").strip()
                    if not child_oid or not hasattr(client, "get_order"):
                        continue
                    try:
                        if not dry_run:
                            self._renew()
                        raw_snap = client.get_order(child_oid)
                        snap = raw_snap.get("order", raw_snap) if isinstance(raw_snap, Mapping) and isinstance(raw_snap.get("order"), Mapping) else raw_snap
                        if isinstance(snap, Mapping) and str(snap.get("order_state") or "").lower() != "not_found":
                            self.observe_order_state(snap, client=client)
                        elif snap is None or (isinstance(snap, Mapping) and str(snap.get("order_state") or "").lower() == "not_found"):
                            # Triggered stop ID disappeared (or purged on Testnet). Recover by label immediately
                            # BEFORE Testnet history expires; if exchange is verified flat twice with zero open
                            # orders, escalate parent to FLAT_UNEXPLAINED instead of staying silently PROTECTED.
                            p_inst = str(p_ent.get("instrument_id") or "")
                            child_lbl = str((child_intent or {}).get("client_order_id") or "").strip()
                            lbl_recovered = False
                            if p_inst and child_lbl:
                                hist_rows: list[dict] = []
                                if hasattr(client, "get_order_history_by_instrument_name"):
                                    try:
                                        hist_rows = list(client.get_order_history_by_instrument_name(p_inst, count=50) or [])
                                    except Exception:
                                        hist_rows = []
                                elif hasattr(client, "get_order_history_by_instrument"):
                                    try:
                                        hist_rows = list(client.get_order_history_by_instrument(p_inst, count=50) or [])
                                    except Exception:
                                        hist_rows = []
                                lbl_matches = [o for o in hist_rows if isinstance(o, Mapping) and str(o.get("label") or "") == child_lbl]
                                if lbl_matches:
                                    self.reconcile_order_label(child_lbl, lbl_matches, queries_complete=True)
                                    lbl_recovered = True
                            if (
                                not lbl_recovered
                                and not dry_run
                                and p_inst
                                and hasattr(client, "get_positions")
                                and hasattr(client, "get_all_open_orders")
                                and hasattr(self.ledger, "mark_flat_unexplained")
                            ):
                                t_chk1 = time.time()
                                pos1 = list(client.get_positions() or [])
                                ord1 = list(client.get_all_open_orders() or [])
                                inst_pos1 = [p for p in pos1 if isinstance(p, Mapping) and str(p.get("instrument_name") or "") == p_inst and float(p.get("size") or 0.0) != 0.0]
                                inst_ord1 = [o for o in ord1 if isinstance(o, Mapping) and str(o.get("instrument_name") or "") == p_inst]
                                if not inst_pos1 and not inst_ord1:
                                    if flat_recheck_delay_s > 0:
                                        time.sleep(min(float(flat_recheck_delay_s), 1.0))
                                    t_chk2 = time.time()
                                    pos2 = list(client.get_positions() or [])
                                    ord2 = list(client.get_all_open_orders() or [])
                                    inst_pos2 = [p for p in pos2 if isinstance(p, Mapping) and str(p.get("instrument_name") or "") == p_inst and float(p.get("size") or 0.0) != 0.0]
                                    inst_ord2 = [o for o in ord2 if isinstance(o, Mapping) and str(o.get("instrument_name") or "") == p_inst]
                                    if not inst_pos2 and not inst_ord2:
                                        ev_missing = {
                                            "positions_snapshot_complete": True,
                                            "open_orders_snapshot_complete": True,
                                            "signed_position_zero": True,
                                            "open_order_count": 0,
                                            "positions_verified_flat_reads": 2,
                                            "snapshot_timestamps": [t_chk1, t_chk2],
                                            "lane": lane_norm,
                                            "missing_child_order_id": child_oid,
                                            "missing_child_label": child_lbl,
                                            "reason": "PROTECTED_CHILD_NOT_FOUND_EXCHANGE_FLAT",
                                        }
                                        child_state_now = str((child_intent or {}).get("state") or "")
                                        child_fill_now = Decimal(str((child_intent or {}).get("filled_quantity") or "0"))
                                        if child_fill_now == 0 and child_state_now in {
                                            OrderState.ACKNOWLEDGED.value,
                                            OrderState.RECONCILING.value,
                                            OrderState.UNKNOWN.value,
                                        }:
                                            self.coordinator.reconcile_orphan_stop_order_gone(
                                                child_iid,
                                                evidence_ref=f"missing_child_exchange_flat:{child_oid}",
                                                exchange_order_id=child_oid,
                                                details={"source": "protected_child_not_found_flat_recheck"},
                                            )
                                        if hasattr(self.ledger, "deactivate_protection_links"):
                                            self.ledger.deactivate_protection_links(
                                                parent_intent_id=pid,
                                                **self._lease_kwargs(),
                                            )
                                        self.ledger.mark_flat_unexplained(
                                            pid,
                                            evidence=ev_missing,
                                            **self._lease_kwargs(),
                                        )
                                        log.critical(
                                            "%s FLAT_UNEXPLAINED (missing stop child %s, exchange flat): parent=%s inst=%s",
                                            lane_norm, child_oid, pid, p_inst,
                                        )
                    except Exception as exc:
                        log.warning("PROTECTED child poll skipped for %s (%s)", child_oid, type(exc).__name__)

        self.last_reconcile_skipped_errors = []
        self.last_reconcile_still_blocking = []
        _child_res: list[dict] = []
        if hasattr(self.ledger, "get_attention_set"):
            _attn = self.ledger.get_attention_set(
                exchange=self.exchange,
                environment=self.environment,
                account_id=self.account_id,
            )
            _child_res, _child_errs = self._reconcile_non_terminal_exit_children(
                client, _attn.get("NEEDS_CHILD_RESOLUTION", []), dry_run=dry_run
            )
            self.last_reconcile_skipped_errors.extend(_child_errs)
            _attn = self.ledger.get_attention_set(
                exchange=self.exchange,
                environment=self.environment,
                account_id=self.account_id,
            )
            unresolved = [
                r for r in _attn.get("RECONCILER_VISIT_SET", [])
                if not (bool(r.get("reduce_only")) and str(r.get("state") or "") == "ACKNOWLEDGED")
            ]
        else:
            unresolved = list(
                self.ledger.unresolved_intents(
                    exchange=self.exchange,
                    environment=self.environment,
                    account_id=self.account_id,
                )
                or []
            )
        seen_ids = {str(u.get("intent_id") or "") for u in unresolved}
        for p_ent in prot_parents:
            pid = str(p_ent.get("intent_id") or "")
            if not pid or pid in seen_ids:
                continue
            fresh_p = self.ledger.get_intent(pid)
            if (
                fresh_p
                and str(fresh_p.get("protection_state") or "") not in {"FLAT_VERIFIED", "FLAT_UNEXPLAINED"}
                and Decimal(str(fresh_p.get("required_protection_quantity") or "0")) <= 0
            ):
                unresolved.append(fresh_p)
                seen_ids.add(pid)
        if not unresolved:
            return []
        try:
            open_orders = list(client.get_all_open_orders() or []) if hasattr(client, "get_all_open_orders") else []
            positions = list(client.get_positions() or []) if hasattr(client, "get_positions") else []
        except Exception as exc:
            log.warning("Startup reconcile HOLD: initial exchange snapshot failed (%s)", type(exc).__name__)
            return []

        consumed_trade_ids: set[str] = set()
        results: list[dict] = []
        for intent in unresolved:
            try:
                cid = str(intent.get("client_order_id") or "")
                inst = str(intent.get("instrument_id") or "")
                if not cid:
                    continue
                if (
                    str(intent.get("protection_state") or "") == "FLAT_UNEXPLAINED"
                    and Decimal(str(intent.get("required_protection_quantity") or "0")) <= 0
                ):
                    # Never silently launder FLAT_UNEXPLAINED into FLAT_VERIFIED without real exit evidence.
                    self.last_reconcile_still_blocking.append({
                        "intent_id": str(intent.get("intent_id") or ""),
                        "instrument_id": inst,
                        "protection_state": "FLAT_UNEXPLAINED",
                    })
                    continue
                rows = [o for o in open_orders if str(o.get("label") or "") == cid]
                hist_ok = False
                if not rows and inst:
                    if hasattr(client, "get_order_history_by_instrument_name"):
                        try:
                            hist = client.get_order_history_by_instrument_name(inst, count=50) or []
                            hist_ok = True
                            rows = [o for o in hist if str(o.get("label") or "") == cid]
                        except Exception:
                            hist_ok = False
                    elif hasattr(client, "get_order_history_by_instrument"):
                        try:
                            hist = client.get_order_history_by_instrument(inst, count=50) or []
                            hist_ok = True
                            rows = [o for o in hist if str(o.get("label") or "") == cid]
                        except Exception:
                            hist_ok = False
                res = self.reconcile_order_label(cid, rows, queries_complete=True)
                if res is not None:
                    state_now = str(res.get("state") or "")
                    inst_open = [o for o in open_orders if str(o.get("instrument_name") or "") == inst]
                    inst_pos = [p for p in positions if str(p.get("instrument_name") or "") == inst and float(p.get("size") or 0.0) != 0.0]
                    if not rows and hist_ok and not inst_open and not inst_pos and state_now not in {
                        OrderState.FILLED.value,
                        OrderState.CANCELLED.value,
                        OrderState.REJECTED.value,
                    }:
                        if state_now in {
                            OrderState.SUBMITTING.value,
                            OrderState.ACKNOWLEDGED.value,
                            OrderState.PARTIALLY_FILLED.value,
                        }:
                            res = self.coordinator.mark_unknown(intent["intent_id"], reason="startup_reconcile_absent_on_exchange")
                            state_now = str(res.get("state") or "")
                        if state_now == OrderState.UNKNOWN.value and Decimal(str(res.get("filled_quantity") or "0")) == 0:
                            res = self.coordinator.reconcile_unknown(
                                intent["intent_id"],
                                lambda _: {"status": "cancelled", "exchange_order_id": res.get("exchange_order_id") or f"absent_{cid[:24]}"},
                            )
                        elif state_now in {OrderState.INTENT_CREATED.value, OrderState.RECONCILING.value}:
                            res = self.ledger.transition(
                                intent["intent_id"],
                                OrderState.CANCELLED,
                                event_type="STARTUP_RECONCILE_ABSENT_INTENT",
                                payload={"reason": "absent_in_exchange_history_and_flat"},
                                **self._lease_kwargs(),
                            )
                    if (
                        not bool(res.get("reduce_only"))
                        and str(res.get("state") or "") in {OrderState.FILLED.value, OrderState.CANCELLED.value}
                        and Decimal(str(res.get("filled_quantity") or "0")) > 0
                        and (str(res.get("protection_state") or "") not in {"PROTECTED", "FLAT_VERIFIED", "FLAT_UNEXPLAINED"} or Decimal(str(res.get("required_protection_quantity") or "0")) <= 0)
                        and not inst_open
                        and not inst_pos
                    ):
                        # Item 5: Delayed second independent read (positions + open orders) with timestamps
                        if flat_recheck_delay_s > 0:
                            time.sleep(float(flat_recheck_delay_s))
                        try:
                            positions_recheck = list(client.get_positions() or []) if hasattr(client, "get_positions") else []
                            open_orders_recheck = list(client.get_all_open_orders() or []) if hasattr(client, "get_all_open_orders") else []
                        except Exception as exc:
                            log.warning("Startup reconcile HOLD %s: second flat-read failed (%s)", inst, type(exc).__name__)
                            results.append(res)
                            continue
                        snap2_ts = time.time()
                        inst_pos_recheck = [
                            p for p in positions_recheck
                            if str(p.get("instrument_name") or "") == inst and float(p.get("size") or 0.0) != 0.0
                        ]
                        inst_open_recheck = [
                            o for o in open_orders_recheck if str(o.get("instrument_name") or "") == inst
                        ]
                        if inst_pos_recheck or inst_open_recheck:
                            results.append(res)
                            continue

                        base_flat_evidence = {
                            "positions_snapshot_complete": True,
                            "open_orders_snapshot_complete": True,
                            "signed_position_zero": True,
                            "open_order_count": 0,
                            "positions_verified_flat_reads": 2,
                            "snapshot_timestamps": [snap1_ts, snap2_ts],
                            "lane": lane_norm,
                        }

                        def _handle_flat_unexplained(reason_str: str, extra: dict) -> dict:
                            ev = dict(base_flat_evidence)
                            ev.update(extra)
                            ev["reason"] = reason_str
                            if lane_norm == "F09":
                                self.halted_instruments.add(inst)
                                ev["f09_instrument_halted"] = True
                                ev["deviation_recorded"] = True
                                log.critical(
                                    "F09 FLAT_UNEXPLAINED HALT: intent=%s instrument=%s reason=%s",
                                    intent["intent_id"], inst, reason_str,
                                )
                            else:
                                log.warning(
                                    "X01 FLAT_UNEXPLAINED alert: intent=%s instrument=%s reason=%s",
                                    intent["intent_id"], inst, reason_str,
                                )
                            if dry_run:
                                return {"intent_id": intent["intent_id"], "instrument_id": inst, "proposed_state": "FLAT_UNEXPLAINED", "evidence": ev}
                            if self.ledger.active_protection_links(intent["intent_id"]):
                                self.ledger.deactivate_protection_links(
                                    parent_intent_id=intent["intent_id"],
                                    **self._lease_kwargs(),
                                )
                            return self.ledger.mark_flat_unexplained(
                                intent["intent_id"],
                                evidence=ev,
                                **self._lease_kwargs(),
                            )

                        req_qty = Decimal(str(res.get("required_protection_quantity") or "0"))
                        if req_qty <= 0 and str(res.get("protection_state") or "") == "UNVERIFIED_FLAT":
                            ev = dict(base_flat_evidence)
                            ev.update({
                                "unresolved_order_intents_empty": True,
                                "unresolved_child_intents_empty": True,
                                "reason": "linked_protective_or_exit_fill_verified",
                            })
                            self._cancel_resting_stops_for_flat_instrument(client, inst)
                            res = self.ledger.mark_flat_verified(
                                intent["intent_id"],
                                evidence=ev,
                                **self._lease_kwargs(),
                            )
                            results.append(res)
                            continue
                        if req_qty > 0 and callable(getattr(client, "get_user_trades_by_instrument_and_time", None)):
                            created_raw = float(res.get("created_at") or intent.get("created_at") or 0.0)
                            start_ms = max(0, (int(created_raw * 1000) if created_raw < 1e11 else int(created_raw)) - 5000)
                            try:
                                raw_trades = list(
                                    client.get_user_trades_by_instrument_and_time(
                                        inst, start_timestamp_ms=start_ms, count=100, strict=True
                                    ) or []
                                )
                            except PermissionError:
                                res = _handle_flat_unexplained(
                                    "user_trade_history_permission_denied",
                                    {"required_quantity": str(req_qty), "matched_trade_quantity": "0", "matched_trade_ids": []},
                                )
                                results.append(res)
                                continue
                            except Exception as exc:
                                log.warning("Startup reconcile HOLD %s: user-trade history failed (%s)", inst, type(exc).__name__)
                                results.append(res)
                                continue

                            # Item 1: Exclude trades/orders/labels already claimed in ledger across runs
                            claimed_tids, claimed_oids, claimed_labels = (set(), set(), set())
                            if hasattr(self.ledger, "claimed_trade_and_order_ids"):
                                claimed_tids, claimed_oids, claimed_labels = self.ledger.claimed_trade_and_order_ids(
                                    exchange=self.exchange,
                                    environment=self.environment,
                                    account_id=self.account_id,
                                    instrument_id=inst,
                                )
                            all_claimed_tids = claimed_tids | consumed_trade_ids
                            entry_side = str(res.get("side") or "").upper()
                            opp_side = "SELL" if entry_side == "BUY" else "BUY"
                            entry_signed = req_qty if entry_side == "BUY" else -req_qty

                            # Stage 2 Batch A: Count fills from exit/stop orders linked to THIS parent
                            # as closing evidence instead of dropping them as claimed by the ledger.
                            linked_exit_oids: set[str] = set()
                            linked_exit_labels: set[str] = set()
                            if hasattr(self.ledger, "active_protection_links"):
                                try:
                                    for _lnk in (self.ledger.active_protection_links(str(res.get("intent_id") or "")) or []):
                                        _ciid = str(_lnk.get("protective_intent_id") or _lnk.get("child_intent_id") or "")
                                        _cint = self.ledger.get_intent(_ciid) if _ciid else None
                                        if _cint:
                                            if _cint.get("exchange_order_id"):
                                                linked_exit_oids.add(str(_cint["exchange_order_id"]))
                                            if _cint.get("client_order_id"):
                                                linked_exit_labels.add(str(_cint["client_order_id"]))
                                except Exception:
                                    pass
                            # Also observe linked reduce-only children on the exchange if present
                            for _loid in list(linked_exit_oids):
                                if hasattr(client, "get_order"):
                                    try:
                                        _rs = client.get_order(_loid)
                                        _sn = _rs.get("order", _rs) if isinstance(_rs, Mapping) and isinstance(_rs.get("order"), Mapping) else _rs
                                        if isinstance(_sn, Mapping) and str(_sn.get("order_state") or "").lower() != "not_found":
                                            self.observe_order_state(_sn, client=client)
                                    except Exception:
                                        pass
                            refreshed_parent = self.ledger.get_intent(str(res.get("intent_id") or ""))
                            if refreshed_parent and str(refreshed_parent.get("protection_state") or "") == "FLAT_VERIFIED":
                                results.append(refreshed_parent)
                                continue

                            entry_oid = str(res.get("exchange_order_id") or "").strip()
                            entry_lbl = str(res.get("client_order_id") or "").strip()
                            unclaimed_trades = []
                            for tr in raw_trades:
                                tid = str(tr.get("trade_id") or "").strip()
                                oid = str(tr.get("order_id") or "").strip()
                                lbl = str(tr.get("label") or "").strip()
                                if not tid or tid in consumed_trade_ids:
                                    continue
                                # Never double-count the parent's own entry order fills
                                if (entry_oid and oid == entry_oid) or (entry_lbl and lbl == entry_lbl):
                                    continue
                                is_linked_exit = (oid and oid in linked_exit_oids) or (lbl and lbl in linked_exit_labels)
                                if not is_linked_exit:
                                    if tid in all_claimed_tids:
                                        continue
                                    if oid and oid in claimed_oids:
                                        continue
                                    if lbl and lbl in claimed_labels:
                                        continue
                                unclaimed_trades.append(tr)

                            # Item 1: Signed net-position check on unclaimed trades since entry
                            unclaimed_signed = Decimal("0")
                            for tr in unclaimed_trades:
                                tr_dir = str(tr.get("direction") or tr.get("side") or "").upper()
                                tr_amt = Decimal(str(tr.get("amount") or "0"))
                                if tr_dir == "BUY":
                                    unclaimed_signed += tr_amt
                                elif tr_dir == "SELL":
                                    unclaimed_signed -= tr_amt
                            if abs(entry_signed + unclaimed_signed) > Decimal("1e-9"):
                                res = _handle_flat_unexplained(
                                    "signed_trades_do_not_net_to_zero",
                                    {
                                        "required_quantity": str(req_qty),
                                        "entry_signed": str(entry_signed),
                                        "unclaimed_signed_sum": str(unclaimed_signed),
                                        "matched_trade_ids": [str(t.get("trade_id") or "") for t in unclaimed_trades],
                                    },
                                )
                                results.append(res)
                                continue

                            # Item 3: Accumulate closing trades with exact pro-rating on overshoot
                            closing_allocs: list[tuple[dict, Decimal, Decimal]] = []
                            matched_qty = Decimal("0")
                            prorated_last = False
                            for tr in unclaimed_trades:
                                tr_dir = str(tr.get("direction") or tr.get("side") or "").upper()
                                if tr_dir != opp_side:
                                    continue
                                tr_amt = Decimal(str(tr.get("amount") or "0"))
                                tr_px = Decimal(str(tr.get("price") or "0"))
                                tr_fee = Decimal(str(tr.get("fee") or "0"))
                                if tr_amt <= 0 or tr_px <= 0:
                                    continue
                                remaining = req_qty - matched_qty
                                if tr_amt > remaining:
                                    ratio = remaining / tr_amt
                                    closing_allocs.append((tr, remaining, tr_fee * ratio))
                                    matched_qty += remaining
                                    prorated_last = True
                                    break
                                closing_allocs.append((tr, tr_amt, tr_fee))
                                matched_qty += tr_amt
                                if matched_qty >= req_qty:
                                    break

                            if matched_qty < req_qty:
                                fu_reason = "no_matching_trade_history" if matched_qty == 0 else "partial_trade_history"
                                res = _handle_flat_unexplained(
                                    fu_reason,
                                    {
                                        "required_quantity": str(req_qty),
                                        "matched_trade_quantity": str(matched_qty),
                                        "matched_trade_ids": [str(t.get("trade_id") or "") for t, _, _ in closing_allocs],
                                    },
                                )
                                results.append(res)
                                continue

                            # Items 3, 7, 8: Pro-rated VWAP, fee, and reconstructed=True marker
                            total_notional = Decimal("0")
                            total_amt = Decimal("0")
                            total_fee = Decimal("0")
                            used_tids = []
                            first_order_id = ""
                            for tr, alloc_amt, alloc_fee in closing_allocs:
                                tid = str(tr.get("trade_id") or "")
                                consumed_trade_ids.add(tid)
                                used_tids.append(tid)
                                if not first_order_id and tr.get("order_id"):
                                    first_order_id = str(tr["order_id"])
                                px = Decimal(str(tr.get("price") or "0"))
                                total_notional += alloc_amt * px
                                total_amt += alloc_amt
                                total_fee += alloc_fee
                            vwap_px = total_notional / total_amt
                            flat_cid = f"reconcile_trd_{str(intent['intent_id'])[:24]}"
                            ex_order_id = first_order_id or f"trade_{used_tids[0][:24]}"
                            trade_meta = {
                                "source": "startup_reconcile_trade_history",
                                "reconstructed": True,
                                "prorated_last_trade": prorated_last,
                                "trade_ids": used_tids,
                                "vwap_exit_price": str(vwap_px),
                                "total_fee": str(total_fee),
                                "matched_trade_quantity": str(total_amt),
                            }
                            if dry_run:
                                results.append({"intent_id": intent["intent_id"], "instrument_id": inst, "proposed_state": "FLAT_VERIFIED", "trade_meta": trade_meta})
                                continue
                            exit_intent = self.ledger.create_intent(
                                exchange=self.exchange,
                                environment=self.environment,
                                account_id=self.account_id,
                                client_order_id=flat_cid,
                                instrument_id=inst,
                                side=opp_side,
                                quantity=str(req_qty),
                                settlement_currency=str(res.get("settlement_currency") or "USDC"),
                                reduce_only=True,
                                payload=trade_meta,
                                enforce_unresolved_gate=False,
                                **self._lease_kwargs(),
                            )
                            eid = exit_intent["intent_id"]
                            if exit_intent["state"] == OrderState.INTENT_CREATED.value:
                                exit_intent = self.ledger.transition(
                                    eid, OrderState.SUBMITTING, event_type="RECONCILE_EXIT_SUBMITTING", **self._lease_kwargs()
                                )
                            if exit_intent["state"] == OrderState.SUBMITTING.value:
                                exit_intent = self.ledger.transition(
                                    eid,
                                    OrderState.ACKNOWLEDGED,
                                    exchange_order_id=ex_order_id,
                                    event_type="RECONCILE_EXIT_ACK",
                                    **self._lease_kwargs(),
                                )
                            if exit_intent["state"] in {OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value}:
                                self.ledger.record_fill(
                                    eid,
                                    cumulative_filled_quantity=str(req_qty),
                                    average_fill_price=str(vwap_px),
                                    exchange_order_id=ex_order_id,
                                    payload=trade_meta,
                                    **self._lease_kwargs(),
                                )
                            self.ledger.link_exit_order(
                                intent["intent_id"],
                                eid,
                                payload=trade_meta,
                                **self._lease_kwargs(),
                            )
                            self.ledger.apply_exit_fill(
                                eid,
                                str(req_qty),
                                payload=trade_meta,
                                **self._lease_kwargs(),
                            )
                        if self.ledger.active_protection_links(intent["intent_id"]):
                            self.ledger.deactivate_protection_links(
                                parent_intent_id=intent["intent_id"],
                                **self._lease_kwargs(),
                            )
                        res = self.ledger.mark_flat_verified(
                            intent["intent_id"],
                            evidence={
                                "positions_snapshot_complete": True,
                                "positions_verified_flat_reads": 2,
                                "open_orders_snapshot_complete": True,
                                "unresolved_order_intents_empty": True,
                                "signed_position_zero": True,
                                "open_order_count": 0,
                                "unresolved_child_intents_empty": True,
                            },
                            **self._lease_kwargs(),
                        )
                    results.append(res)
            except Exception as rec_item_exc:
                self.last_reconcile_skipped_errors.append({
                    "intent_id": str(intent.get("intent_id") or ""),
                    "instrument_id": str(intent.get("instrument_id") or ""),
                    "error_type": type(rec_item_exc).__name__,
                    "detail": str(rec_item_exc)[:240],
                })
                log.warning(
                    'Startup reconcile skipped intent=%s (%s): %s',
                    intent.get('intent_id'),
                    type(rec_item_exc).__name__,
                    rec_item_exc,
                )
                continue
        now_ep = time.time()
        if hasattr(self.ledger, "get_admission_blockers"):
            rem_blockers = self.ledger.get_admission_blockers(
                exchange=self.exchange, environment=self.environment, account_id=self.account_id
            )
            self.last_reconcile_still_blocking = [
                {
                    "intent_id": str(b.get("intent_id") or ""),
                    "client_order_id": str(b.get("client_order_id") or ""),
                    "instrument_id": str(b.get("instrument_id") or ""),
                    "state": str(b.get("state") or ""),
                    "protection_state": str(b.get("protection_state") or ""),
                    "age_sec": round(max(0.0, now_ep - float(b.get("created_at") or now_ep)), 1),
                }
                for b in rem_blockers
            ]
        return _child_res + results

    def reconcile_order_label(
        self, client_order_id: str, rows: list[Mapping[str, Any]], *, queries_complete: bool,
    ) -> Optional[dict]:
        """Reconcile a claimed order using exact-label read-only exchange results.

        Empty or incomplete label windows never prove rejection. A single
        complete, identity-matching row can resolve the durable order intent;
        multiple or contradictory matches remain UNKNOWN.
        """
        self._renew()
        label = self._label(client_order_id)
        intent = self.ledger.get_intent_by_client_order_id(
            exchange=self.exchange, environment=self.environment,
            account_id=self.account_id, client_order_id=label,
        )
        if intent is None:
            return None

        def latch_unknown(reason: str) -> None:
            current = self.ledger.get_intent(intent["intent_id"])
            state_now = current.get("state")
            if state_now in {
                OrderState.INTENT_CREATED.value, OrderState.SUBMITTING.value,
                OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value,
                OrderState.RECONCILING.value,
            }:
                self.coordinator.mark_unknown(intent["intent_id"], reason=reason)
            else:
                # UNKNOWN can be encountered after a process restart; terminal
                # conflicts cannot be reopened by an ordinary transition.
                self.coordinator.breaker.record_failure(order_path=True)
        if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
            if intent["state"] in {OrderState.INTENT_CREATED.value, OrderState.SUBMITTING.value}:
                latch_unknown("malformed_label_reconciliation_snapshot")
            raise ExecutionGatewayOutcomeUnknown("Malformed order-label reconciliation evidence")
        if not queries_complete:
            if intent["state"] == OrderState.SUBMITTING.value:
                latch_unknown("label_reconciliation_incomplete")
            return self.ledger.get_intent(intent["intent_id"])

        candidates = []
        seen = {}
        for row in rows:
            if str(row.get("label") or "") != label:
                continue
            oid = str(row.get("order_id") or "").strip()
            if not oid:
                continue
            # Every field used to connect the exchange row to an intent is
            # independently checked; a same-label row on another instrument
            # or side is a conflict, not a match to ignore.
            if str(row.get("instrument_name") or "") != str(intent["instrument_id"]):
                latch_unknown("label_match_instrument_mismatch")
                raise ExecutionGatewayOutcomeUnknown("Label match instrument differs from durable intent")
            if str(row.get("direction") or "").upper() != str(intent["side"]).upper():
                latch_unknown("label_match_side_mismatch")
                raise ExecutionGatewayOutcomeUnknown("Label match side differs from durable intent")
            try:
                amount = _decimal(row.get("amount"), "observed_amount")
                expected = _decimal(intent.get("quantity"), "requested_quantity")
            except ValueError:
                latch_unknown("label_match_amount_invalid")
                raise ExecutionGatewayOutcomeUnknown("Label match has invalid quantity") from None
            if amount != expected:
                latch_unknown("label_match_amount_mismatch")
                raise ExecutionGatewayOutcomeUnknown("Label match quantity differs from durable intent")
            normalized = dict(row)
            if oid in seen:
                previous = seen[oid]
                for key in ("instrument_name", "direction", "amount", "filled_amount", "order_state", "average_price"):
                    if str(previous.get(key)) != str(normalized.get(key)):
                        latch_unknown("contradictory_duplicate_label_rows")
                        raise ExecutionGatewayOutcomeUnknown("Duplicate label rows contain conflicting exchange state")
                continue
            seen[oid] = normalized
            candidates.append(normalized)
        if len(candidates) > 1:
            latch_unknown("multiple_exchange_orders_for_client_label")
            raise ExecutionGatewayOutcomeUnknown("Multiple exchange orders match one durable client label")
        if not candidates:
            if intent["state"] == OrderState.SUBMITTING.value:
                latch_unknown("label_lookup_no_match_or_history_window_incomplete")
            return self.ledger.get_intent(intent["intent_id"])

        row = candidates[0]
        exchange_state = str(row.get("order_state") or "").strip().lower()
        status_map = {
            "open": "open", "new": "open", "untriggered": "open", "speed_bumped": "open",
            "partially_filled": "partially_filled", "filled": "filled",
            "cancelled": "cancelled", "canceled": "cancelled",
            "expired": "cancelled", "closed": "cancelled",
            "rejected": "rejected", "failed": "rejected",
        }
        status = status_map.get(exchange_state)
        if status is None:
            latch_unknown("unrecognized_label_order_state")
            raise ExecutionGatewayOutcomeUnknown("Label match has an unrecognized order state")
        if intent["state"] == OrderState.FILLED.value:
            self._apply_exit_fill_if_linked(intent["intent_id"])
            return self.ledger.get_intent(intent["intent_id"])
        if intent["state"] not in {OrderState.UNKNOWN.value, OrderState.RECONCILING.value}:
            self.coordinator.mark_unknown(intent["intent_id"], reason="reconciling_order_from_exact_label")
        cumulative = _decimal(row.get("filled_amount", "0"), "observed_filled_amount", zero_ok=True)
        trade_snapshot = self._fill_snapshot(intent, str(row["order_id"]), cumulative) if cumulative > 0 else None
        observed = {
            "status": status,
            "exchange_order_id": str(row["order_id"]),
            "cumulative_filled_quantity": str(cumulative),
        }
        avg = row.get("average_price", row.get("average_fill_price"))
        if trade_snapshot:
            avg = summarize_trade_snapshot(trade_snapshot)["weighted_average_price"]
        if avg is not None:
            observed["average_fill_price"] = avg
        reconciled = self.coordinator.reconcile_unknown(intent["intent_id"], lambda _: observed)
        self._persist_fill_snapshot(intent["intent_id"], trade_snapshot)
        self._apply_exit_fill_if_linked(intent["intent_id"])
        return reconciled

    def execute_control_mutation(self, path: str, body: Mapping[str, Any], submit: Callable[[], Any]) -> Any:
        if path not in _CONTROL_MUTATIONS or not isinstance(body, Mapping):
            raise ExecutionGatewayBlocked("Unclassified or malformed control mutation")
        self._renew()
        safe_body = {
            str(k): v for k, v in body.items()
            if str(k).lower() not in {"client_secret", "access_token", "refresh_token", "authorization"}
        }
        canonical = json.dumps(safe_body, sort_keys=True, separators=(",", ":"), default=str)
        mutation_id = str(uuid.uuid4())
        resource_id = str(body.get("order_id") or body.get("instrument_name") or "ACCOUNT")
        try:
            self.ledger.begin_mutation(
                mutation_id=mutation_id, exchange=self.exchange,
                environment=self.environment, account_id=self.account_id,
                operation=path.rsplit("/", 1)[-1].upper(), resource_id=resource_id,
                request_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                payload={"request": safe_body}, **self._lease_kwargs(),
            )
        except Exception as exc:
            raise ExecutionGatewayBlocked(
                f"Could not journal {path} ({type(exc).__name__}); no exchange request sent"
            ) from None
        try:
            affected_protection_parents = self._invalidate_protection_before_mutation(path, body)
        except Exception as exc:
            raise ExecutionGatewayBlocked(
                f"Could not safely invalidate linked protection before {path} ({type(exc).__name__}); no exchange request sent"
            ) from None
        try:
            response = submit()
        except Exception as exc:
            err_txt = f"{getattr(exc, 'code', '')} {exc}".lower()
            exc_code = getattr(exc, "code", None)
            is_11044 = (
                path == "/private/cancel"
                and isinstance(exc, Exception)
                and (str(exc_code) == '11044' or "not_open_order" in err_txt)
            )
            is_edit_11030 = (
                path == "/private/edit"
                and (str(exc_code) == '11030' or "other_reject" in err_txt or "speed_bumped" in err_txt)
                and bool(body.get("order_id"))
            )
            if is_edit_11030:
                oid_str = str(body["order_id"])
                client_ref = getattr(self, "_exchange_client", None) or getattr(self, "_client", None)
                if client_ref is not None and hasattr(client_ref, "get_order"):
                    try:
                        raw_snap = client_ref.get_order(oid_str)
                        order_snap = raw_snap.get("order", raw_snap) if isinstance(raw_snap, Mapping) and isinstance(raw_snap.get("order"), Mapping) else raw_snap
                        if (
                            isinstance(order_snap, Mapping)
                            and str(order_snap.get("order_state") or "").lower() in {"open", "untriggered"}
                            and float(order_snap.get("trigger_price") or 0.0) > 0.0
                            and float(order_snap.get("amount") or 0.0) > 0.0
                        ):
                            self.observe_order_state(order_snap, client=client_ref)
                            self.reverify_protective_stop_after_edit(client_ref, order_snap)
                    except Exception:
                        pass
            if is_11044 and body.get("order_id"):
                oid_str = str(body["order_id"])
                resolved_payload: dict[str, Any] = {"resolved_via_11044": True, "order_id": oid_str}
                order_snap: Mapping[str, Any] | None = None
                client_ref = getattr(self, "_exchange_client", None) or getattr(self, "_client", None)
                if client_ref is not None and hasattr(client_ref, "get_order"):
                    try:
                        raw_snap = client_ref.get_order(oid_str)
                        if isinstance(raw_snap, Mapping):
                            order_snap = raw_snap.get("order", raw_snap) if isinstance(raw_snap.get("order"), Mapping) else raw_snap
                    except Exception:
                        order_snap = None
                if order_snap is not None and hasattr(self, "observe_order_state"):
                    try:
                        self.observe_order_state(order_snap)
                        resolved_payload["observed_order_state"] = str(order_snap.get("order_state") or "")
                    except Exception:
                        pass
                protective = self.ledger.get_intent_by_exchange_order_id(oid_str)
                if protective is not None:
                    self.ledger.deactivate_protection_links(
                        protective["intent_id"], **self._lease_kwargs()
                    )
                    cur_state = str(protective.get("state") or "")
                    if cur_state not in {
                        OrderState.FILLED.value,
                        OrderState.CANCELLED.value,
                        OrderState.REJECTED.value,
                    }:
                        self.ledger.transition(
                            protective["intent_id"],
                            OrderState.CANCELLED,
                            event_type="CONTROL_CANCEL_ALREADY_CLOSED_11044",
                            payload=resolved_payload,
                            writer_fence=self.coordinator.writer_fence,
                        )
                self._renew()
                self.ledger.finish_mutation(
                    mutation_id,
                    state="ACKNOWLEDGED",
                    response_id=oid_str,
                    payload=resolved_payload,
                    **self._lease_kwargs(),
                )
                return {"order_id": oid_str, "order_state": "already_closed_11044"}

            status = "REJECTED" if type(exc).__name__ == "DeribitRPCError" else "UNKNOWN"
            try:
                self._renew()
                self.ledger.finish_mutation(
                    mutation_id, state=status, payload={"error_type": type(exc).__name__},
                    **self._lease_kwargs(),
                )
            except Exception:
                self.coordinator.breaker.record_failure(order_path=True)
                raise ExecutionGatewayOutcomeUnknown(f"{path} outcome and journal state are unknown") from None
            if status == "UNKNOWN":
                self.coordinator.breaker.record_failure(order_path=True)
                raise ExecutionGatewayOutcomeUnknown(f"{path} outcome unknown; reconcile before repeating") from None
            raise
        try:
            self._renew()
            response_id = _response_id(response)
            self.ledger.finish_mutation(
                mutation_id, state="ACKNOWLEDGED", response_id=response_id,
                payload={"response_type": type(response).__name__}, **self._lease_kwargs(),
            )
            if path == "/private/cancel" and body.get("order_id"):
                oid_str = str(body["order_id"])
                client_ref = getattr(self, "_exchange_client", None) or getattr(self, "_client", None)
                post_cancel_snap = None
                if client_ref is not None and hasattr(client_ref, "get_order"):
                    try:
                        raw_snap = client_ref.get_order(oid_str)
                        post_cancel_snap = raw_snap.get("order", raw_snap) if isinstance(raw_snap, Mapping) and isinstance(raw_snap.get("order"), Mapping) else raw_snap
                        if isinstance(post_cancel_snap, Mapping) and str(post_cancel_snap.get("order_state") or "").lower() != "not_found":
                            self.observe_order_state(post_cancel_snap, client=client_ref)
                    except Exception:
                        post_cancel_snap = None
                protective = self.ledger.get_intent_by_exchange_order_id(oid_str)
                if protective is not None:
                    self.ledger.deactivate_protection_links(
                        protective["intent_id"], **self._lease_kwargs()
                    )
                    resp_order = post_cancel_snap if isinstance(post_cancel_snap, Mapping) else (response.get("order", response) if isinstance(response, Mapping) else {})
                    resp_state = str((resp_order or {}).get("order_state") or "").strip().lower()
                    cur_state = str(protective.get("state") or "")
                    if resp_state != "filled" and cur_state not in {
                        OrderState.FILLED.value,
                        OrderState.CANCELLED.value,
                        OrderState.REJECTED.value,
                    }:
                        self.ledger.transition(
                            protective["intent_id"],
                            OrderState.CANCELLED,
                            event_type="CONTROL_CANCEL_ACKNOWLEDGED",
                            payload={"rpc_method": path, "order_id": oid_str},
                            writer_fence=self.coordinator.writer_fence,
                        )
            elif path == "/private/cancel_all":
                self.ledger.deactivate_protection_links(
                    exchange=self.coordinator.exchange,
                    environment=self.coordinator.environment,
                    account_id=self.coordinator.account_id,
                    **self._lease_kwargs(),
                )
        except Exception:
            self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayOutcomeUnknown(
                f"{path} response received but journal commit failed; reconcile before repeating"
            ) from None
        return response

    def confirm_protection(
        self, *, entry_client_order_id: str, stop_client_order_id: str,
        protective_order_id: str, protected_quantity: Any,
        live_signed_position: Any,
        verified_trigger_price: Optional[Any] = None,
        verified_order_direction: Optional[str] = None,
        evidence: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        """Link a resting stop only when it covers the current signed position."""
        self._renew()
        entry = self.ledger.get_intent_by_client_order_id(
            exchange=self.exchange, environment=self.environment,
            account_id=self.account_id, client_order_id=entry_client_order_id,
        )
        stop = self.ledger.get_intent_by_client_order_id(
            exchange=self.exchange, environment=self.environment,
            account_id=self.account_id, client_order_id=stop_client_order_id,
        )
        if not entry:
            self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayBlocked("Durable entry intent is missing")

        def reject(reason: str) -> None:
            try:
                self.ledger.mark_unprotected(
                    entry["intent_id"],
                    payload={"reason": "protection_verification_rejected", "detail": reason},
                    **self._lease_kwargs(),
                )
            finally:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayBlocked(reason)

        if not stop:
            reject("Durable protective-stop intent is missing")
        enriched_evidence = dict(evidence or {})
        if verified_trigger_price is not None:
            try:
                trig_dec = _decimal(verified_trigger_price, "verified_trigger_price")
            except ValueError:
                reject("Protective stop trigger price is invalid")
            if trig_dec <= 0:
                reject("Protective stop trigger price must be positive")
            enriched_evidence["verified_trigger_price"] = str(trig_dec)
        if verified_order_direction is not None:
            norm_dir = str(verified_order_direction or "").strip().upper()
            expected_close = "SELL" if str(entry.get("side") or "").strip().upper() == "BUY" else "BUY"
            if norm_dir != expected_close:
                reject("Protective stop direction must oppose entry direction")
            enriched_evidence["verified_order_direction"] = norm_dir
        evidence = enriched_evidence
        if str(stop.get("exchange_order_id") or "") != str(protective_order_id):
            reject("Stop order ID does not match the durable stop intent")
        if not stop.get("reduce_only") or stop.get("instrument_id") != entry.get("instrument_id"):
            reject("Stop must be reduce-only on the entry instrument")
        if stop.get("state") not in {OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value}:
            reject("Protective stop must be acknowledged or partially filled and still resting")
        stop_payload = stop.get("payload") if isinstance(stop.get("payload"), Mapping) else {}
        if str(stop_payload.get("order_type") or "").lower() != "stop_market":
            reject("Protective order must be a stop_market intent")
        if str(stop_payload.get("trigger") or "").lower() != "mark_price":
            reject("Protective stop must use the verified mark_price trigger")

        entry_side = str(entry.get("side") or "").upper()
        if str(stop.get("side") or "").upper() == entry_side:
            reject("Protective stop side must oppose the entry side")
        try:
            protected = _decimal(protected_quantity, "protected_quantity")
            stop_requested = _decimal(stop.get("quantity"), "stop_quantity")
            stop_filled = _decimal(stop.get("filled_quantity", "0"), "stop_filled", zero_ok=True)
            stop_quantity = stop_requested - stop_filled
            entry_filled = _decimal(entry.get("filled_quantity", "0"), "entry_filled", zero_ok=True)
            signed_position = _signed_decimal(live_signed_position, "live_signed_position")
        except ValueError as exc:
            reject(str(exc))

        live_quantity = abs(signed_position)
        expected_sign = 1 if entry_side == "BUY" else -1 if entry_side == "SELL" else 0
        if signed_position == 0 or expected_sign == 0 or (signed_position > 0) != (expected_sign > 0):
            reject("Verified live position must be non-zero and match the durable entry side")
        if stop_quantity <= 0 or protected != stop_quantity:
            reject("Protected quantity must exactly match the remaining durable stop order quantity")

        if entry_filled <= 0 or live_quantity > entry_filled:
            reject("Live position exceeds durable confirmed entry fill; manual reconciliation required")

        if protected < live_quantity:
            reject("Protective stop does not cover the remaining live position")

        link_payload = {
            "protective_order_id": str(protective_order_id),
            "protective_client_order_id": str(stop_client_order_id),
            "live_signed_position": str(signed_position),
            "live_position_quantity": str(live_quantity),
            "gross_entry_fill_quantity": str(entry_filled),
            **dict(evidence or {}),
        }
        try:
            self.ledger.link_protection_order(
                entry["intent_id"], stop["intent_id"], payload=link_payload,
                **self._lease_kwargs(),
            )
        except Exception as exc:
            try:
                self.ledger.mark_unprotected(
                    entry["intent_id"],
                    payload={"reason": "protection_link_failed", "error_type": type(exc).__name__},
                    **self._lease_kwargs(),
                )
            finally:
                self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayBlocked(
                f"Protection link failed ({type(exc).__name__})"
            ) from None
        try:
            return self.coordinator.verify_protection(
                entry["intent_id"], protected_quantity=protected,
                required_quantity=live_quantity,
                payload={"protective_intent_id": stop["intent_id"], **link_payload},
            )
        except Exception as exc:
            # ProtectionInvariantError is already latched by the coordinator;
            # don't double-count the same failure. Other persistence errors
            # must explicitly fail closed here.
            from exchange_reliability import ProtectionInvariantError
            if not isinstance(exc, ProtectionInvariantError):
                try:
                    self.ledger.mark_unprotected(
                        entry["intent_id"],
                        payload={"reason": "protection_verification_storage_failed",
                                 "error_type": type(exc).__name__},
                        **self._lease_kwargs(),
                    )
                finally:
                    self.coordinator.breaker.record_failure(order_path=True)
            raise ExecutionGatewayBlocked(
                f"Protection verification failed ({type(exc).__name__})"
            ) from None

    def recover_account_state(self, client: Any) -> dict:
        """Reconcile durable intents against complete read-only account snapshots.

        This routine never submits, edits, cancels, or replaces an exchange
        order. Any incomplete snapshot, orphan order, unknown intent, unmatched
        position, ambiguous parent, or unresolved mutation keeps the account
        blocked. A flat parent is marked flat only after a fully allocated exit
        and complete account/child evidence.
        """
        self._renew()
        blockers: list[str] = []
        reconciled: list[str] = []
        try:
            if not callable(getattr(client, "get_positions", None)):
                raise ExecutionGatewayBlocked("Client has no complete position snapshot API")
            if not callable(getattr(client, "get_all_open_orders", None)):
                raise ExecutionGatewayBlocked("Client has no complete account open-order snapshot API")
            positions_rows = client.get_positions()
            if not isinstance(positions_rows, list):
                raise ValueError("position snapshot is malformed")
            open_orders = client.get_all_open_orders()
            if not isinstance(open_orders, list) or any(not isinstance(row, Mapping) for row in open_orders):
                raise ValueError("open-order snapshot is malformed")
        except Exception as exc:
            reason = f"complete_exchange_snapshot_unavailable:{type(exc).__name__}"
            self.coordinator.breaker.record_failure(order_path=True)
            return {"ready": False, "blockers": [reason], "reconciled_intents": [],
                    "position_count": None, "open_order_count": None}

        try:
            positions: dict[str, tuple[Decimal, Mapping[str, Any]]] = {}
            for row in positions_rows:
                instrument = str(row.get("instrument_name") or "").strip()
                if not instrument or instrument in positions:
                    raise ValueError("position instrument identity is missing or duplicated")
                signed = Decimal(str(client.position_size_from_record(row)))
                if not signed.is_finite():
                    raise ValueError("position quantity is non-finite")
                if signed != 0:
                    positions[instrument] = (signed, row)

            open_by_id: dict[str, Mapping[str, Any]] = {}
            open_by_instrument: dict[str, list[Mapping[str, Any]]] = {}
            for row in open_orders:
                order_id = str(row.get("order_id") or "").strip()
                instrument = str(row.get("instrument_name") or "").strip()
                label = str(row.get("label") or "").strip()
                if not order_id or not instrument or not label or order_id in open_by_id:
                    raise ValueError("open-order identity is missing or duplicated")
                open_by_id[order_id] = row
                open_by_instrument.setdefault(instrument, []).append(row)
        except Exception as exc:
            reason = f"exchange_snapshot_identity_invalid:{type(exc).__name__}"
            self.coordinator.breaker.record_failure(order_path=True)
            return {"ready": False, "blockers": [reason], "reconciled_intents": [],
                    "position_count": len(positions_rows), "open_order_count": len(open_orders)}

        intents = self.ledger.account_intents(
            exchange=self.exchange, environment=self.environment, account_id=self.account_id,
        )
        terminal = {OrderState.FILLED.value, OrderState.CANCELLED.value, OrderState.REJECTED.value}
        pending = {
            OrderState.INTENT_CREATED.value, OrderState.SUBMITTING.value,
            OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value,
            OrderState.UNKNOWN.value, OrderState.RECONCILING.value,
        }

        # Backfill legacy durable reduce-only orders that predate parent/exit
        # linkage. The link is created only when one exact opposite-side parent
        # is identifiable; otherwise recovery remains blocked. Existing
        # cumulative fills are then allocated idempotently from the ledger.
        for child in intents:
            if not child.get("reduce_only") or self.ledger.get_exit_link(str(child["intent_id"])):
                continue
            if child.get("state") in terminal and Decimal(str(child.get("filled_quantity", "0"))) == 0:
                continue
            instrument = str(child.get("instrument_id") or "")
            parent_side = "SELL" if str(child.get("side") or "").upper() == "BUY" else "BUY"
            parents = self.ledger.find_parent_intents_for_instrument(
                exchange=self.exchange, environment=self.environment,
                account_id=self.account_id, instrument_id=instrument, side=parent_side,
            )
            if len(parents) != 1:
                blockers.append(f"legacy_reduce_only_parent_ambiguous:{child['intent_id']}:{len(parents)}")
                continue
            try:
                self.ledger.link_exit_order(
                    parents[0]["intent_id"], child["intent_id"],
                    payload={"recovery_backfill": True, "instrument_id": instrument},
                    **self._lease_kwargs(),
                )
                if Decimal(str(child.get("filled_quantity", "0"))) > 0:
                    self.ledger.apply_exit_fill(
                        child["intent_id"], child["filled_quantity"],
                        payload={"source": "restart_recovery_backfill"}, **self._lease_kwargs(),
                    )
                reconciled.append(str(child["intent_id"]))
            except Exception as exc:
                blockers.append(f"legacy_reduce_only_link_failed:{child['intent_id']}:{type(exc).__name__}")

        # Refresh every non-terminal durable order from its exact exchange ID;
        # ID-less ambiguous submissions use both recent label endpoints. Empty
        # results are never treated as proof that the request was rejected.
        currency_by_instrument: dict[str, str] = {}
        for intent in intents:
            instrument = str(intent.get("instrument_id") or "")
            try:
                currency = _currency(instrument)
            except ValueError:
                blockers.append(f"unsupported_durable_instrument:{intent.get('intent_id')}")
                continue
            currency_by_instrument[instrument] = currency
            if intent.get("state") not in pending:
                continue
            order_id = str(intent.get("exchange_order_id") or "").strip()
            try:
                if order_id:
                    observed = client.get_order(order_id)
                    if str(observed.get("order_state") or "").lower() == "not_found":
                        blockers.append(f"order_id_not_found:{intent['intent_id']}")
                    else:
                        if isinstance(observed, Mapping) and hasattr(self, "observe_order_state"):
                            obs_filled = Decimal(str(observed.get("filled_amount") or "0"))
                            if obs_filled <= 0 or callable(getattr(client, "get_user_trades_by_order", None)):
                                self.observe_order_state(observed, client=client)
                        reconciled.append(str(intent["intent_id"]))
                else:
                    label = str(intent.get("client_order_id") or "")
                    currency = currency_by_instrument[instrument]
                    opens = client.get_open_orders_by_label(currency, label)
                    recent = client.get_order_state_by_label(currency, label)
                    self.reconcile_order_label(label, list(opens) + list(recent), queries_complete=True)
                    reconciled.append(str(intent["intent_id"]))
            except Exception as exc:
                blockers.append(f"intent_reconciliation_failed:{intent['intent_id']}:{type(exc).__name__}")

        intents = self.ledger.account_intents(
            exchange=self.exchange, environment=self.environment, account_id=self.account_id,
        )
        intent_by_id = {str(item["intent_id"]): item for item in intents}
        intent_by_label = {str(item["client_order_id"]): item for item in intents}
        for order_id, order in open_by_id.items():
            label = str(order.get("label") or "")
            intent = intent_by_label.get(label)
            if intent is None or (intent.get("exchange_order_id") and str(intent["exchange_order_id"]) != order_id):
                blockers.append(f"orphan_or_conflicting_exchange_order:{order_id}")
                continue
            try:
                amount = _decimal(order.get("amount"), "exchange_open_order_amount")
                expected_amount = _decimal(intent.get("quantity"), "durable_order_quantity")
                direction = str(order.get("direction") or "").upper()
                raw_reduce = order.get("reduce_only")
                if isinstance(raw_reduce, str):
                    token = raw_reduce.strip().lower()
                    if token not in {"true", "false", "1", "0"}:
                        raise ValueError("invalid reduce_only")
                    reduce_only = token in {"true", "1"}
                elif isinstance(raw_reduce, bool):
                    reduce_only = raw_reduce
                else:
                    raise ValueError("missing reduce_only")
                observed_type = str(order.get("order_type") or order.get("type") or "").lower()
                expected_type = str((intent.get("payload") or {}).get("order_type") or "").lower()
                if (
                    str(order.get("instrument_name") or "") != str(intent.get("instrument_id"))
                    or direction != str(intent.get("side") or "").upper()
                    or amount != expected_amount
                    or reduce_only != bool(intent.get("reduce_only"))
                    or not observed_type
                    or observed_type != expected_type
                ):
                    raise ValueError("exchange order fields differ from durable intent")
                expected_trigger = str((intent.get("payload") or {}).get("trigger") or "").lower()
                if expected_trigger and str(order.get("trigger") or "").lower() != expected_trigger:
                    raise ValueError("exchange trigger differs from durable intent")
            except Exception as exc:
                blockers.append(f"exchange_order_identity_mismatch:{order_id}:{type(exc).__name__}")

        # Every observed live position must map to exactly one durable entry
        # parent with matching side and an active, acknowledged reduce-only stop.
        live_parent_ids: set[str] = set()
        for instrument, (signed, _row) in positions.items():
            side = "BUY" if signed > 0 else "SELL"
            parents = self.ledger.find_parent_intents_for_instrument(
                exchange=self.exchange, environment=self.environment,
                account_id=self.account_id, instrument_id=instrument, side=side,
            )
            parents = [p for p in parents if p.get("state") in terminal and Decimal(str(p.get("filled_quantity", "0"))) > 0]
            if len(parents) != 1:
                blockers.append(f"live_position_parent_ambiguous:{instrument}:{len(parents)}")
                continue
            parent = parents[0]
            parent_id = str(parent["intent_id"])
            live_parent_ids.add(parent_id)
            required = Decimal(str(parent.get("required_protection_quantity", "0")))
            live_quantity = abs(signed)
            if required <= 0 or abs(required - live_quantity) > Decimal("0.000000000001"):
                blockers.append(f"live_position_quantity_mismatch:{instrument}")
                continue
            links = self.ledger.active_protection_links(parent_id)
            if len(links) != 1:
                blockers.append(f"active_protection_link_ambiguous:{instrument}:{len(links)}")
                continue
            stop = intent_by_id.get(str(links[0].get("protective_intent_id")))
            if not stop or stop.get("state") not in {
                OrderState.ACKNOWLEDGED.value, OrderState.PARTIALLY_FILLED.value,
            }:
                blockers.append(f"protective_stop_not_resting:{instrument}")
                continue
            stop_id = str(stop.get("exchange_order_id") or "")
            exchange_stop = open_by_id.get(stop_id)
            if not stop_id or exchange_stop is None:
                blockers.append(f"protective_stop_not_resting:{instrument}")
                continue
            try:
                self.confirm_protection(
                    entry_client_order_id=str(parent["client_order_id"]),
                    stop_client_order_id=str(stop["client_order_id"]),
                    protective_order_id=stop_id,
                    protected_quantity=str(
                        Decimal(str(stop.get("quantity", "0")))
                        - Decimal(str(stop.get("filled_quantity", "0")))
                    ),
                    live_signed_position=str(signed),
                    evidence={"recovery_snapshot": True, "open_orders_complete": True},
                )
                reconciled.append(parent_id)
            except Exception as exc:
                blockers.append(f"protection_reverification_failed:{instrument}:{type(exc).__name__}")

        # A zero position is not enough on its own: durable exit fills must have
        # allocated the entire entry quantity and every child order must be
        # terminal, with no open order or active protective link remaining.
        exit_children: dict[str, list[dict]] = {}
        for child in intents:
            if not child.get("reduce_only"):
                continue
            link = self.ledger.get_exit_link(str(child["intent_id"]))
            if link:
                exit_children.setdefault(str(link["parent_intent_id"]), []).append(child)
        for parent in intents:
            if parent.get("reduce_only") or Decimal(str(parent.get("filled_quantity", "0"))) <= 0:
                continue
            parent_id = str(parent["intent_id"])
            if parent_id in live_parent_ids or parent.get("protection_state") == "FLAT_VERIFIED":
                continue
            if parent.get("state") not in terminal:
                continue
            if Decimal(str(parent.get("required_protection_quantity", "0"))) != 0:
                blockers.append(f"unattributed_or_unallocated_flat_parent:{parent_id}")
                continue
            instrument = str(parent.get("instrument_id") or "")
            if open_by_instrument.get(instrument):
                blockers.append(f"orders_remain_after_exit:{instrument}")
                continue
            children = exit_children.get(parent_id, [])
            if not children or any(child.get("state") not in terminal for child in children):
                blockers.append(f"exit_children_not_terminal:{parent_id}")
                continue
            active_links = list(self.ledger.active_protection_links(parent_id) or [])
            if active_links:
                all_stops_terminal = True
                for _lnk in active_links:
                    _p_intent = intent_by_id.get(str(_lnk.get("protective_intent_id") or ""))
                    if not _p_intent or _p_intent.get("state") not in terminal:
                        all_stops_terminal = False
                        break
                if all_stops_terminal and hasattr(self.ledger, "deactivate_protection_links"):
                    for _lnk in active_links:
                        self.ledger.deactivate_protection_links(
                            protective_intent_id=str(_lnk.get("protective_intent_id")),
                            **self._lease_kwargs(),
                        )
                    active_links = list(self.ledger.active_protection_links(parent_id) or [])
            if active_links:
                blockers.append(f"protective_links_still_active:{parent_id}")
                continue
            evidence = {
                "positions_snapshot_complete": True,
                "open_orders_snapshot_complete": True,
                "unresolved_order_intents_empty": True,
                "signed_position_zero": instrument not in positions,
                "open_order_count": 0,
                "unresolved_child_intents_empty": True,
                "instrument_id": instrument,
                "exit_child_intent_ids": [str(child["intent_id"]) for child in children],
                "recovery_snapshot": True,
            }
            try:
                self.ledger.mark_flat_verified(parent_id, evidence=evidence, **self._lease_kwargs())
                reconciled.append(parent_id)
            except Exception as exc:
                blockers.append(f"flat_verification_failed:{parent_id}:{type(exc).__name__}")

        unresolved = self.ledger.unresolved_intents(
            exchange=self.exchange, environment=self.environment, account_id=self.account_id,
        )
        mutations = self.ledger.unresolved_mutations(
            exchange=self.exchange, environment=self.environment, account_id=self.account_id,
        )
        if unresolved:
            blockers.append(f"unresolved_durable_intents:{len(unresolved)}")
        if mutations:
            blockers.append(f"unresolved_control_mutations:{len(mutations)}")
        blockers = list(dict.fromkeys(blockers))
        if blockers:
            self.coordinator.breaker.record_failure(order_path=True)
        return {
            "ready": not blockers,
            "blockers": blockers,
            "reconciled_intents": sorted(set(reconciled)),
            "position_count": len(positions),
            "open_order_count": len(open_orders),
            "unresolved_intent_count": len(unresolved),
            "unresolved_mutation_count": len(mutations),
        }

    def resolve_control_mutation(
        self, mutation_id: str, *, state: str, evidence: Mapping[str, Any], resolved_by: str,
    ) -> dict:
        """Resolve an UNKNOWN control call only from explicit read-only evidence.

        The order-path circuit breaker is deliberately not reset here; callers
        must separately acknowledge the incident after examining the evidence.
        """
        self._renew()
        resolver = getattr(self.ledger, "resolve_mutation", None)
        if not callable(resolver):
            raise ExecutionGatewayBlocked("Execution ledger does not support audited mutation reconciliation")
        return resolver(
            mutation_id, state=state, evidence=evidence, resolved_by=resolved_by,
            **self._lease_kwargs(),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._release_cb is not None:
            try:
                self._release_cb()
            except Exception:
                pass
        if self._close_cb is not None:
            try:
                self._close_cb()
            except Exception:
                pass




def create_deribit_execution_gateway(ledger, breaker: CircuitBreaker, *, account_id: str, owner_id: str, lease_key: Optional[str] = None, ttl_seconds: float = 120.0, close_ledger: bool = False) -> DeribitExecutionGateway:
    """Acquire a monotonic WriterFence and create an explicit Testnet-only gateway.

    The caller owns ledger construction and must choose the dedicated local or
    shared backend deliberately. This factory performs no implicit DSN lookup.
    """
    account = str(account_id or "").strip()
    owner = str(owner_id or "").strip()
    key = str(lease_key or f"DERIBIT:TESTNET:{account}").strip()
    if not account or not owner or not key:
        raise ValueError("account_id, owner_id and lease_key are required")
    fence = ledger.acquire_fenced_run_lease(key, owner, ttl_seconds=ttl_seconds)
    if fence is None:
        raise ExecutionGatewayBlocked("Another execution owner currently holds the writer lease")
    coordinator = ExecutionCoordinator(ledger, breaker, exchange="DERIBIT", environment="testnet", account_id=account, writer_fence=fence)
    renew = lambda: ledger.renew_fenced_run_lease(fence, ttl_seconds=ttl_seconds)
    release = lambda: ledger.release_fenced_run_lease(fence)
    is_live_postgres = "Postgres" in type(ledger).__name__
    return DeribitExecutionGateway(
        coordinator,
        lease_renew=renew,
        lease_release=release,
        ledger_close=(ledger.close if close_ledger else None),
        allow_offline_adapter=(not is_live_postgres),
    )
