"""Tests for mentor review items: typed book/rate errors, rolling baseline, run contract, canary & AST lint."""
from __future__ import annotations

import ast
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest

from f09_resilience import (
    EmptyBookError,
    RateLimitedError,
    StaleBookError,
    retry_with_jitter,
)
from f09_run_contract import (
    audit_exchange_to_ledger,
    build_run_contract,
    check_lane_kill_switch,
    evaluate_rolling_daily_baseline,
)
from scripts.run_f09_canary import make_canary_label, verify_post_canary_invariants


def test_empty_and_stale_book_errors_fail_fast_while_rate_limit_retries() -> None:
    calls = {"n": 0}

    def empty_book() -> None:
        calls["n"] += 1
        raise EmptyBookError("empty order book")

    with pytest.raises(EmptyBookError):
        retry_with_jitter(empty_book, max_attempts=3, sleep_fn=lambda _: None)
    assert calls["n"] == 1

    stale_calls = {"n": 0}

    def stale_book() -> None:
        stale_calls["n"] += 1
        raise StaleBookError("stale book")

    with pytest.raises(StaleBookError):
        retry_with_jitter(stale_book, max_attempts=3, sleep_fn=lambda _: None)
    assert stale_calls["n"] == 1

    rl_calls = {"n": 0}

    def rate_limited() -> str:
        rl_calls["n"] += 1
        if rl_calls["n"] < 2:
            raise RateLimitedError("10028 too_many_requests")
        return "ok"

    assert retry_with_jitter(rate_limited, max_attempts=3, sleep_fn=lambda _: None, rng=random.Random(1)) == "ok"
    assert rl_calls["n"] == 2


def test_rolling_daily_baseline_and_late_recovery() -> None:
    now = datetime(2026, 12, 13, 1, 35, tzinfo=timezone.utc)
    midnight = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc).timestamp()

    ok_res = evaluate_rolling_daily_baseline(
        now_utc=now,
        snapshots=[{"ts": midnight - 3600, "equity": 8019.64}],
    )
    assert ok_res.allowed is True
    assert ok_res.status == "OK"
    assert ok_res.baseline_equity == 8019.64

    stale_res = evaluate_rolling_daily_baseline(
        now_utc=now,
        snapshots=[{"ts": midnight - 6 * 3600, "equity": 8019.64}],
    )
    assert stale_res.allowed is False
    assert stale_res.status == "FAIL_CLOSED_STALE"

    rec_res = evaluate_rolling_daily_baseline(
        now_utc=now,
        snapshots=[{"ts": midnight + 1800, "equity": 8005.0}],
        tx_log_since_midnight=[{"ts": midnight + 900, "type": "realized_pnl", "change": -14.64}],
    )
    assert rec_res.allowed is True
    assert rec_res.status == "LATE_RECOVERED"
    assert rec_res.baseline_equity == 8019.64

    xfer_res = evaluate_rolling_daily_baseline(
        now_utc=now,
        snapshots=[{"ts": midnight + 1800, "equity": 8500.0}],
        tx_log_since_midnight=[{"ts": midnight + 900, "type": "transfer", "change": 480.36}],
    )
    assert xfer_res.allowed is False
    assert xfer_res.status == "FAIL_CLOSED_TRANSFER_DETECTED"


def test_run_contract_kill_switch_and_exchange_to_ledger_audit() -> None:
    halted, reason = check_lane_kill_switch("F09", env={"F09_LANE_KILL_SWITCH": "true"})
    assert halted is True
    assert reason == "F09_LANE_KILL_SWITCH_ACTIVE"

    bad_contract = build_run_contract(
        commit_sha="28925a55",
        spec_hash="9916bc32",
        ledger_backend="postgres",
        db_role="neondb_owner",
        is_owner_role=True,
        db_missing=[],
        account_id="deribit_testnet_f09",
        expected_account_id="deribit_testnet_f09",
        baseline_status="OK",
        breaker_state="CLOSED",
        unresolved_count=0,
        clock_skew_s=0.1,
    )
    assert bad_contract["status"] == "FAIL_CLOSED"
    assert "INVALID_DB_ROLE:neondb_owner" in bad_contract["failures"]

    audit = audit_exchange_to_ledger(
        exchange_positions=[{"instrument_name": "SUI_USDC-PERPETUAL", "size": 32.0}],
        exchange_orders_and_trades=[{"label": "f09f_suiusdt_untracked"}],
        ledger_intents=[],
    )
    assert audit["status"] == "ANOMALIES_DETECTED"
    assert audit["anomaly_count"] == 2


def test_canary_labels_and_post_canary_invariants() -> None:
    lbl = make_canary_label("entry", "long", "abc123")
    assert lbl == "f09e_canary_long_abc123"

    ok = verify_post_canary_invariants(
        ledger_parent={"state": "FLAT_VERIFIED", "protection_state": "FLAT"},
        exchange_positions_read_1=[],
        exchange_positions_read_2=[],
        exchange_orders_read_1=[],
        exchange_orders_read_2=[],
        breaker_state="CLOSED",
        counts_toward_f09_strategy=False,
    )
    assert ok["passed"] is True

    bad = verify_post_canary_invariants(
        ledger_parent={"state": "PROTECTED", "protection_state": "FLAT_UNEXPLAINED"},
        exchange_positions_read_1=[],
        exchange_positions_read_2=[],
        exchange_orders_read_1=[],
        exchange_orders_read_2=[],
        breaker_state="CLOSED",
        counts_toward_f09_strategy=True,
    )
    assert bad["passed"] is False
    assert len(bad["failures"]) == 3


def test_extended_ast_lint_no_bare_size_access_in_execution_modules() -> None:
    """Forbid bare ['size'] or .get('size') outside explicit zero-flatness comparisons."""
    target_files = [
        p for p in [
            Path("f09_resilience.py"),
            Path("f09_run_contract.py"),
            Path("scripts/run_f09_canary.py"),
        ] if p.exists()
    ]
    for path in target_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        zero_check_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("extract_position_size", "position_size_from_record"):
                for sub in ast.walk(node):
                    zero_check_nodes.add(id(sub))
            elif isinstance(node, ast.Compare):
                has_zero = any(
                    isinstance(c, ast.Constant) and c.value in (0, 0.0, 1e-8)
                    for c in [node.left, *node.comparators]
                )
                if has_zero:
                    for sub in ast.walk(node):
                        zero_check_nodes.add(id(sub))

        for node in ast.walk(tree):
            if id(node) in zero_check_nodes:
                continue
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value == "size":
                pytest.fail(f"{path}:{node.lineno} bare ['size'] subscript outside zero check")
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "size"
            ):
                pytest.fail(f"{path}:{node.lineno} bare .get('size') outside zero check")
