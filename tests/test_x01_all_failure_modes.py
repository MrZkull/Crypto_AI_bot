"""Regression tests covering all 4 X01 workflow failure modes & strict safety guards."""
from __future__ import annotations

import pytest

from scripts.run_x01_testnet_exercise import (
    _heal_stale_protected_parents_if_flat,
    _safe_reduce_only_exit,
)


def test_safe_reduce_only_exit_skips_when_already_flat() -> None:
    called = []

    class FlatClient:
        def get_positions(self):
            return []

        def place_reduce_only_market_order(self, *args, **kwargs):
            called.append(args)
            raise AssertionError("Should not submit reduce-only order when already flat")

    res = _safe_reduce_only_exit(
        FlatClient(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=1
    )
    assert res["already_flat"] is True
    assert called == []


def test_safe_reduce_only_exit_handles_exact_invalid_reduce_only_when_flat() -> None:
    class RaceClient:
        def __init__(self) -> None:
            self.checks = 0

        def get_positions(self):
            self.checks += 1
            if self.checks == 1:
                return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.0005}]
            return []

        def place_reduce_only_market_order(self, *args, **kwargs):
            raise RuntimeError("Deribit RPC private/sell failed (code=11030): other_reject invalid_reduce_only_order")

    res = _safe_reduce_only_exit(
        RaceClient(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=2
    )
    assert res["already_flat"] is True


def test_safe_reduce_only_exit_does_not_swallow_generic_11030_when_position_open() -> None:
    class Generic11030Client:
        def get_positions(self):
            return [{"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.0005}]

        def place_reduce_only_market_order(self, *args, **kwargs):
            raise RuntimeError("Deribit RPC private/sell failed (code=11030): other_reject price_band")

    with pytest.raises(RuntimeError, match="price_band"):
        _safe_reduce_only_exit(
            Generic11030Client(), "BTC", "BTC_USDC-PERPETUAL", "SELL", 0.0005, client_label="x01_ex", cycle_index=3
        )


def test_heal_stale_protected_parents_is_fail_closed_and_x01_only() -> None:
    marked = []

    class StubClient:
        def get_positions(self):
            return [{"instrument_name": "ETH_USDC-PERPETUAL", "size": -0.0172}]

        def get_all_open_orders(self):
            return []

    class StubLedger:
        def find_parent_intents_for_instrument(self, *, exchange, environment, account_id, instrument_id):
            if instrument_id == "BTC_USDC-PERPETUAL":
                return [{"intent_id": "btc-stale", "client_order_id": "x01_123_en", "protection_state": "PROTECTED"}]
            if instrument_id == "ETH_USDC-PERPETUAL":
                return [{"intent_id": "eth-live", "client_order_id": "x01_456_en", "protection_state": "PROTECTED"}]
            return []

        def mark_flat_verified(self, intent_id, *, evidence=None, **kwargs):
            marked.append((intent_id, evidence))

    with pytest.raises(PermissionError):
        _heal_stale_protected_parents_if_flat(StubClient(), None, StubLedger(), "deribit_testnet_f09", lane="F09")

    healed = _heal_stale_protected_parents_if_flat(StubClient(), None, StubLedger(), "deribit_testnet_x01", lane="X01")
    assert [h["intent_id"] for h in healed] == ["btc-stale"]
    assert len(marked) == 1
