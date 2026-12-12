"""Regression tests for Stage 2 Batch B execution resilience & telemetry parity."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from f09_resilience import (
    TokenBucketRateLimiter,
    reconcile_protected_positions,
    retry_with_jitter,
)


def test_token_bucket_rate_limiter_paces_bursts() -> None:
    sleeps: list[float] = []
    limiter = TokenBucketRateLimiter(rate_per_sec=10.0, burst=2)
    assert limiter.acquire(1.0, sleep_fn=sleeps.append) == 0.0
    assert limiter.acquire(1.0, sleep_fn=sleeps.append) == 0.0
    # Third call hits empty bucket; fake sleep advances wall clock? Instead test deterministic sleep trigger:
    calls = {"n": 0}

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        calls["n"] += 1
        # Simulate token refill after sleep
        limiter._tokens += dt * limiter.rate_per_sec

    wait = limiter.acquire(1.0, sleep_fn=fake_sleep)
    assert calls["n"] == 1
    assert wait > 0.0


def test_retry_with_jitter_retries_transient_10028_and_fails_fast_on_fatal() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    class Transient10028(RuntimeError):
        code = 10028

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise Transient10028("too_many_requests")
        return "ok"

    out = retry_with_jitter(flaky, max_attempts=3, sleep_fn=sleeps.append, rng=random.Random(42))
    assert out == "ok"
    assert attempts["count"] == 3
    assert len(sleeps) == 2

    fatal_attempts = {"count": 0}

    def fatal() -> str:
        fatal_attempts["count"] += 1
        raise ValueError("invalid instrument specification")

    with pytest.raises(ValueError):
        retry_with_jitter(fatal, max_attempts=3, sleep_fn=sleeps.append)
    assert fatal_attempts["count"] == 1


def test_reconcile_protected_positions_detects_all_four_states() -> None:
    positions = [
        {"instrument_name": "BTC_USDC-PERPETUAL", "size": 0.5},
        {"instrument_name": "ETH_USDC-PERPETUAL", "size": -2.0},
        {"instrument_name": "SOL_USDC-PERPETUAL", "size": 10.0},
    ]
    orders = [
        {
            "order_id": "stop-btc-1",
            "instrument_name": "BTC_USDC-PERPETUAL",
            "order_type": "stop_market",
            "reduce_only": True,
            "direction": "sell",
            "amount": 0.5,
            "order_state": "open",
        },
        {
            "order_id": "stop-eth-partial",
            "instrument_name": "ETH_USDC-PERPETUAL",
            "order_type": "stop_market",
            "reduce_only": True,
            "direction": "buy",
            "amount": 1.0,
            "order_state": "open",
        },
        {
            "order_id": "stop-ada-orphan",
            "instrument_name": "ADA_USDC-PERPETUAL",
            "order_type": "stop_market",
            "reduce_only": True,
            "direction": "sell",
            "amount": 100.0,
            "order_state": "open",
        },
    ]
    audit = {item.instrument_name: item for item in reconcile_protected_positions(positions, orders)}
    assert audit["BTC_USDC-PERPETUAL"].status == "PROTECTED"
    assert audit["ETH_USDC-PERPETUAL"].status == "UNDER_PROTECTED"
    assert audit["SOL_USDC-PERPETUAL"].status == "UNPROTECTED_NO_STOP"
    assert audit["ADA_USDC-PERPETUAL"].status == "ORPHAN_STOP"


def test_no_pandas4_inplace_drop_regression_in_live_runner() -> None:
    src = Path("scripts/run_f09_testnet_live.py").read_text(encoding="utf-8")
    assert 'drop(columns=["_eligible_dollar_vol_30d"], inplace=True)' not in src
